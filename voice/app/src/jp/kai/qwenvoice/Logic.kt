package jp.kai.qwenvoice

/** Pure pipeline logic, host-testable (voice/tests/LogicTest.kt). */

/**
 * Streaming sentence splitter for TTS: feed LLM token deltas, get back
 * complete sentences as soon as a sentence-final mark arrives, so the
 * first sentence can be spoken while the rest is still generating.
 * Splits on 。！？!? and newlines; a trailing fragment is flushed by
 * [finish]. Very short fragments (< [minChars]) are merged into the next
 * sentence to avoid choppy TTS, except the first one (latency first).
 */
class SentenceSplitter(private val minChars: Int = 8) {
    private val buf = StringBuilder()
    private var emitted = 0

    fun feed(delta: String): List<String> {
        buf.append(delta)
        val out = mutableListOf<String>()
        while (true) {
            val idx = indexOfSentenceEnd(buf)
            if (idx < 0) break
            val sentence = buf.substring(0, idx + 1).trim()
            if (emitted > 0 && sentence.length < minChars && buf.length > idx + 1) {
                // merge short fragment with what follows: wait for more text
                val next = indexOfSentenceEnd(buf, idx + 1)
                if (next < 0) break
                val merged = buf.substring(0, next + 1).trim()
                buf.delete(0, next + 1)
                if (merged.isNotEmpty()) { out.add(merged); emitted++ }
            } else {
                buf.delete(0, idx + 1)
                if (sentence.isNotEmpty()) { out.add(sentence); emitted++ }
            }
        }
        return out
    }

    fun finish(): List<String> {
        val rest = buf.toString().trim()
        buf.setLength(0)
        return if (rest.isEmpty()) emptyList() else listOf(rest)
    }

    fun reset() { buf.setLength(0); emitted = 0 }

    private fun indexOfSentenceEnd(s: CharSequence, from: Int = 0): Int {
        for (i in from until s.length) {
            val c = s[i]
            if (c == '。' || c == '！' || c == '？' || c == '!' || c == '?' || c == '\n') return i
        }
        return -1
    }
}

enum class VoiceState { IDLE, LISTENING, THINKING, SPEAKING }

enum class VoiceEvent {
    SPEECH_START,      // VAD: user started talking
    SPEECH_END,        // VAD: silence ~300ms, utterance complete
    ASR_FINAL,         // transcript ready, LLM request starts
    FIRST_TTS_AUDIO,   // first sentence handed to TTS
    TTS_DONE,          // playback queue drained, generation finished
    BARGE_IN,          // user speech while SPEAKING/THINKING
    STOP,              // user pressed stop / error
}

/**
 * Conversation state machine. Barge-in: speech detected while THINKING or
 * SPEAKING cancels generation + TTS and goes straight to LISTENING.
 * Returns the actions the caller must perform.
 */
class BargeInMachine {
    var state: VoiceState = VoiceState.IDLE
        private set

    enum class Action { NONE, START_ASR, START_LLM, CANCEL_LLM, STOP_TTS, RESUME_LISTEN }

    fun on(event: VoiceEvent): List<Action> {
        return when (state) {
            VoiceState.IDLE -> when (event) {
                VoiceEvent.SPEECH_START -> { state = VoiceState.LISTENING; listOf(Action.NONE) }
                else -> listOf(Action.NONE)
            }
            VoiceState.LISTENING -> when (event) {
                VoiceEvent.SPEECH_END -> { state = VoiceState.THINKING; listOf(Action.START_ASR) }
                VoiceEvent.STOP -> { state = VoiceState.IDLE; listOf(Action.NONE) }
                else -> listOf(Action.NONE)
            }
            VoiceState.THINKING -> when (event) {
                VoiceEvent.ASR_FINAL -> listOf(Action.START_LLM)
                VoiceEvent.FIRST_TTS_AUDIO -> { state = VoiceState.SPEAKING; listOf(Action.NONE) }
                VoiceEvent.BARGE_IN, VoiceEvent.SPEECH_START -> {
                    state = VoiceState.LISTENING
                    listOf(Action.CANCEL_LLM, Action.STOP_TTS)
                }
                VoiceEvent.TTS_DONE -> { state = VoiceState.IDLE; listOf(Action.RESUME_LISTEN) }
                VoiceEvent.STOP -> { state = VoiceState.IDLE; listOf(Action.CANCEL_LLM, Action.STOP_TTS) }
                else -> listOf(Action.NONE)
            }
            VoiceState.SPEAKING -> when (event) {
                VoiceEvent.BARGE_IN, VoiceEvent.SPEECH_START -> {
                    state = VoiceState.LISTENING
                    listOf(Action.CANCEL_LLM, Action.STOP_TTS)
                }
                VoiceEvent.TTS_DONE -> { state = VoiceState.IDLE; listOf(Action.RESUME_LISTEN) }
                VoiceEvent.STOP -> { state = VoiceState.IDLE; listOf(Action.CANCEL_LLM, Action.STOP_TTS) }
                else -> listOf(Action.NONE)
            }
        }
    }
}

/** Per-turn latency marks: VAD end -> ASR final -> first token -> first TTS audio. */
class LatencyLog(private val nowMs: () -> Long) {
    var vadEndMs: Long = -1; private set
    var asrFinalMs: Long = -1; private set
    var firstTokenMs: Long = -1; private set
    var firstTtsMs: Long = -1; private set

    fun markVadEnd() { vadEndMs = nowMs(); asrFinalMs = -1; firstTokenMs = -1; firstTtsMs = -1 }
    fun markAsrFinal() { if (asrFinalMs < 0) asrFinalMs = nowMs() }
    fun markFirstToken() { if (firstTokenMs < 0) firstTokenMs = nowMs() }
    fun markFirstTts() { if (firstTtsMs < 0) firstTtsMs = nowMs() }

    fun summary(): String {
        fun d(a: Long, b: Long) = if (a < 0 || b < 0) "?" else "${b - a}ms"
        return "ASR ${d(vadEndMs, asrFinalMs)} / first-token ${d(asrFinalMs, firstTokenMs)}" +
            " / first-TTS ${d(vadEndMs, firstTtsMs)} (from speech end)"
    }
}
