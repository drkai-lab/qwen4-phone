package jp.kai.qwenvoice

/** Host tests: kotlinc Logic.kt LogicTest.kt -include-runtime -d t.jar && java -jar t.jar */
fun main() {
    var failures = 0
    fun check(name: String, cond: Boolean) {
        if (!cond) { failures++; println("FAIL: $name") } else println("ok: $name")
    }

    // Sentence splitter: first sentence out before stream ends
    val sp = SentenceSplitter()
    check("no sentence yet", sp.feed("こんにちは").isEmpty())
    check("first sentence", sp.feed("。今日は").equals(listOf("こんにちは。")))
    check("second sentence", sp.feed("いい天気ですね！次は").equals(listOf("今日はいい天気ですね！")))
    check("finish flush", sp.finish().equals(listOf("次は")))
    check("finish empty", sp.finish().isEmpty())

    // Short fragments merge after the first sentence
    val sp2 = SentenceSplitter(minChars = 8)
    check("sp2 first", sp2.feed("はい、承知しました。").size == 1)
    val merged = sp2.feed("うん。では次の説明を始めますね。")
    check("short merged", merged.equals(listOf("うん。では次の説明を始めますね。")))

    // Newline split + ascii punctuation
    val sp3 = SentenceSplitter()
    check("newline", sp3.feed("一行目です\n二行目").equals(listOf("一行目です")))
    check("question", sp3.feed("ですか？").equals(listOf("二行目ですか？")))

    // Barge-in machine: happy path
    val m = BargeInMachine()
    m.on(VoiceEvent.SPEECH_START); check("listening", m.state == VoiceState.LISTENING)
    val a1 = m.on(VoiceEvent.SPEECH_END)
    check("thinking+asr", m.state == VoiceState.THINKING && a1.contains(BargeInMachine.Action.START_ASR))
    check("start llm", m.on(VoiceEvent.ASR_FINAL).contains(BargeInMachine.Action.START_LLM))
    m.on(VoiceEvent.FIRST_TTS_AUDIO); check("speaking", m.state == VoiceState.SPEAKING)
    // barge-in while speaking cancels everything
    val a2 = m.on(VoiceEvent.BARGE_IN)
    check("barge-in cancels", m.state == VoiceState.LISTENING &&
        a2.contains(BargeInMachine.Action.CANCEL_LLM) && a2.contains(BargeInMachine.Action.STOP_TTS))
    // barge-in while thinking too
    m.on(VoiceEvent.SPEECH_END); check("thinking again", m.state == VoiceState.THINKING)
    val a3 = m.on(VoiceEvent.SPEECH_START)
    check("barge-in thinking", m.state == VoiceState.LISTENING && a3.contains(BargeInMachine.Action.CANCEL_LLM))
    // normal completion returns to idle and resumes listening
    m.on(VoiceEvent.SPEECH_END); m.on(VoiceEvent.ASR_FINAL); m.on(VoiceEvent.FIRST_TTS_AUDIO)
    val a4 = m.on(VoiceEvent.TTS_DONE)
    check("done->idle", m.state == VoiceState.IDLE && a4.contains(BargeInMachine.Action.RESUME_LISTEN))
    // stop from speaking
    m.on(VoiceEvent.SPEECH_START); m.on(VoiceEvent.SPEECH_END); m.on(VoiceEvent.FIRST_TTS_AUDIO)
    val a5 = m.on(VoiceEvent.STOP)
    check("stop", m.state == VoiceState.IDLE && a5.contains(BargeInMachine.Action.STOP_TTS))

    // Latency log with fake clock
    var t = 1000L
    val log = LatencyLog { t }
    log.markVadEnd(); t = 1400; log.markAsrFinal(); t = 2900; log.markFirstToken()
    t = 3400; log.markFirstTts(); t = 9999; log.markFirstTts() // idempotent
    val s = log.summary()
    check("latency summary", s.contains("ASR 400ms") && s.contains("first-token 1500ms") && s.contains("first-TTS 2400ms"))

    if (failures > 0) { println("$failures failures"); kotlin.system.exitProcess(1) }
    println("ALL PASS")
}
