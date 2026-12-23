package jp.kai.qwenvoice

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Bundle
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Voice conversation prototype: mic -> Silero VAD -> Japanese ASR
 * (ReazonSpeech Zipformer / SenseVoice) -> nordchat (Qwen4-Phone, local)
 * -> sentence-unit Android TTS -> speaker, with barge-in.
 * Pi (pi.dev) stays the conversation controller premise; this app is the
 * on-phone voice I/O front-end talking to the same nordchat backend.
 */
class MainActivity : Activity() {
    companion object { const val VERSION = "0.1.0" }

    private lateinit var statusView: TextView
    private lateinit var logView: TextView
    private lateinit var urlField: EditText
    private lateinit var startButton: Button

    private val prefs by lazy { getSharedPreferences("voice", Context.MODE_PRIVATE) }
    private val modelsDir by lazy { File(filesDir, "models") }
    private val io = Executors.newCachedThreadPool()

    private val machine = BargeInMachine()
    private val latency = LatencyLog { SystemClock.elapsedRealtime() }
    private val running = AtomicBoolean(false)
    private var audioThread: Thread? = null
    private var vad: Vad? = null
    private var recognizer: OfflineRecognizer? = null
    private var tts: TextToSpeech? = null
    private var llm: LlmClient? = null
    private val history = mutableListOf(
        "system" to "あなたは音声で会話するアシスタントです。短く自然な日本語で答えてください。" +
            "箇条書きや記号は使わず、話し言葉で2〜3文以内にしてください。"
    )
    private val ttsPending = AtomicInteger(0)
    @Volatile private var generationDone = true
    @Volatile private var useSenseVoice = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32, 32, 32, 32) }
        root.addView(TextView(this).apply { text = "Qwen4 Voice v$VERSION"; textSize = 20f })
        statusView = TextView(this).apply { text = "モデル未確認" }
        root.addView(statusView)
        urlField = EditText(this).apply {
            hint = "nordchat URL (例 http://127.0.0.1:8080)"
            setText(prefs.getString("url", "http://127.0.0.1:8080"))
        }
        root.addView(urlField)
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(Button(this).apply {
            text = "モデル取得"
            setOnClickListener { downloadModels() }
        })
        row.addView(Button(this).apply {
            text = "ASR切替"
            setOnClickListener {
                useSenseVoice = !useSenseVoice
                recognizer?.release(); recognizer = null
                log("ASR: " + if (useSenseVoice) "SenseVoice" else "ReazonSpeech")
            }
        })
        startButton = Button(this).apply {
            text = "会話開始"
            setOnClickListener { if (running.get()) stopConversation() else startConversation() }
        }
        row.addView(startButton)
        root.addView(row)
        logView = TextView(this).apply { textSize = 15f }
        root.addView(ScrollView(this).apply { addView(logView) })
        setContentView(root)

        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val r = tts?.setLanguage(Locale.JAPANESE)
                if (r == TextToSpeech.LANG_MISSING_DATA || r == TextToSpeech.LANG_NOT_SUPPORTED) {
                    log("警告: 日本語TTSデータがありません。設定で音声データを追加してください")
                }
            }
        }
        tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String?) {}
            override fun onDone(id: String?) { onTtsUtteranceDone() }
            @Deprecated("deprecated") override fun onError(id: String?) { onTtsUtteranceDone() }
        })
        refreshModelStatus()
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        }
    }

    private fun log(s: String) = runOnUiThread {
        logView.append(s + "\n")
        (logView.parent as? ScrollView)?.post { (logView.parent as ScrollView).fullScroll(ScrollView.FOCUS_DOWN) }
    }

    private fun status(s: String) = runOnUiThread { statusView.text = s }

    private fun refreshModelStatus() {
        val v = Models.installed(modelsDir, Models.vad)
        val r = Models.installed(modelsDir, Models.reazon)
        val sv = Models.installed(modelsDir, Models.senseVoice)
        status("VAD:${if (v) "OK" else "未"} Reazon:${if (r) "OK" else "未"} SenseVoice:${if (sv) "OK" else "未"}")
    }

    private fun downloadModels() {
        io.execute {
            try {
                for (pack in listOf(Models.vad, Models.reazon, Models.senseVoice)) {
                    if (Models.installed(modelsDir, pack)) { log("${pack.name}: 済"); continue }
                    log("${pack.name}: 取得中 (${pack.sizeBytes / 1_000_000}MB)")
                    Models.install(modelsDir, pack) { pct ->
                        status(if (pct < 0) "${pack.name}: 展開中" else "${pack.name}: $pct%")
                    }
                    log("${pack.name}: OK (sha256一致)")
                }
            } catch (e: Exception) {
                log("モデル取得失敗: ${e.message}")
            }
            refreshModelStatus()
        }
    }

    private fun ensureEngines(): Boolean {
        if (!Models.installed(modelsDir, Models.vad)) { log("VADモデルがありません"); return false }
        val asrPack = if (useSenseVoice) Models.senseVoice else Models.reazon
        if (!Models.installed(modelsDir, asrPack)) { log("${asrPack.name}がありません"); return false }
        if (vad == null) {
            vad = Vad(null, VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = File(modelsDir, "silero_vad.onnx").absolutePath,
                    threshold = 0.5f,
                    minSilenceDuration = 0.3f,   // end-of-speech: ~300ms silence
                    minSpeechDuration = 0.25f,
                    windowSize = 512,
                    maxSpeechDuration = 30f,
                ),
                sampleRate = 16000, numThreads = 1, provider = "cpu",
            ))
        }
        if (recognizer == null) {
            val modelConfig = if (useSenseVoice) {
                val d = File(modelsDir, "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
                OfflineModelConfig(
                    senseVoice = OfflineSenseVoiceModelConfig(
                        model = File(d, "model.int8.onnx").absolutePath,
                        language = "ja", useInverseTextNormalization = true,
                    ),
                    tokens = File(d, "tokens.txt").absolutePath,
                    numThreads = 2, provider = "cpu",
                )
            } else {
                val d = File(modelsDir, "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01")
                OfflineModelConfig(
                    transducer = OfflineTransducerModelConfig(
                        encoder = File(d, "encoder-epoch-99-avg-1.int8.onnx").absolutePath,
                        decoder = File(d, "decoder-epoch-99-avg-1.int8.onnx").absolutePath,
                        joiner = File(d, "joiner-epoch-99-avg-1.int8.onnx").absolutePath,
                    ),
                    tokens = File(d, "tokens.txt").absolutePath,
                    numThreads = 2, provider = "cpu",
                )
            }
            recognizer = OfflineRecognizer(null, OfflineRecognizerConfig(
                featConfig = FeatureConfig(sampleRate = 16000, featureDim = 80),
                modelConfig = modelConfig,
                decodingMethod = "greedy_search",
            ))
        }
        return true
    }

    private fun startConversation() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1); return
        }
        prefs.edit().putString("url", urlField.text.toString()).apply()
        io.execute {
            if (!ensureEngines()) return@execute
            running.set(true)
            runOnUiThread { startButton.text = "停止" }
            status("聞き取り中…話してください")
            audioLoop()
        }
    }

    private fun stopConversation() {
        running.set(false)
        applyActions(machine.on(VoiceEvent.STOP))
        runOnUiThread { startButton.text = "会話開始" }
        status("停止")
    }

    private fun applyActions(actions: List<BargeInMachine.Action>) {
        for (a in actions) when (a) {
            BargeInMachine.Action.CANCEL_LLM -> llm?.cancel()
            BargeInMachine.Action.STOP_TTS -> { tts?.stop(); ttsPending.set(0) }
            else -> {}
        }
    }

    private fun audioLoop() {
        val audioManager = getSystemService(AudioManager::class.java)
        audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
        val minBuf = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val record = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION, 16000,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
            maxOf(minBuf, 512 * 2 * 8),
        )
        if (AcousticEchoCanceler.isAvailable()) {
            AcousticEchoCanceler.create(record.audioSessionId)?.enabled = true
        }
        if (NoiseSuppressor.isAvailable()) {
            NoiseSuppressor.create(record.audioSessionId)?.enabled = true
        }
        record.startRecording()
        val window = ShortArray(512)
        var speechWindows = 0
        try {
            while (running.get()) {
                var filled = 0
                while (filled < 512 && running.get()) {
                    val n = record.read(window, filled, 512 - filled)
                    if (n <= 0) break
                    filled += n
                }
                if (filled < 512) continue
                val samples = FloatArray(512) { window[it] / 32768f }
                val v = vad ?: break
                v.acceptWaveform(samples)

                // Barge-in: sustained speech while thinking/speaking.
                // AEC (VOICE_COMMUNICATION) should keep TTS echo out of VAD.
                if (machine.state == VoiceState.THINKING || machine.state == VoiceState.SPEAKING) {
                    if (v.isSpeechDetected()) {
                        if (++speechWindows >= 6) { // ~192ms of speech
                            speechWindows = 0
                            log("（割り込み）")
                            applyActions(machine.on(VoiceEvent.BARGE_IN))
                            status("聞き取り中…")
                        }
                    } else speechWindows = 0
                }

                while (!v.empty()) {
                    val segment = v.front(); v.pop()
                    if (machine.state == VoiceState.IDLE) machine.on(VoiceEvent.SPEECH_START)
                    if (machine.state == VoiceState.LISTENING) {
                        latency.markVadEnd()
                        val actions = machine.on(VoiceEvent.SPEECH_END)
                        if (actions.contains(BargeInMachine.Action.START_ASR)) {
                            val audio = segment.samples
                            io.execute { handleUtterance(audio) }
                        }
                    }
                    // segments arriving during THINKING/SPEAKING are the
                    // barge-in utterance head; the next segment after the
                    // state flips to LISTENING is handled normally.
                }
            }
        } finally {
            record.stop(); record.release()
            audioManager.mode = AudioManager.MODE_NORMAL
        }
    }

    private fun handleUtterance(samples: FloatArray) {
        val rec = recognizer ?: return
        val stream = rec.createStream()
        stream.acceptWaveform(samples, 16000)
        rec.decode(stream)
        val text = rec.getResult(stream).text.trim()
        stream.release()
        latency.markAsrFinal()
        if (text.isEmpty()) {
            machine.on(VoiceEvent.TTS_DONE)
            status("聞き取り中…話してください")
            return
        }
        log("あなた: $text")
        status("考え中…")
        applyActions(machine.on(VoiceEvent.ASR_FINAL))
        history.add("user" to text)
        val client = LlmClient(urlField.text.toString().ifBlank { "http://127.0.0.1:8080" })
        llm = client
        generationDone = false
        val splitter = SentenceSplitter()
        try {
            val reply = client.streamChat(history, onFirstToken = { latency.markFirstToken() }) { delta ->
                for (sentence in splitter.feed(delta)) speak(sentence)
            }
            for (sentence in splitter.finish()) speak(sentence)
            if (reply.isNotBlank()) {
                history.add("assistant" to reply)
                log("Qwen4: $reply")
            }
        } catch (e: Exception) {
            log("LLMエラー: ${e.message} (nordchat起動とURLを確認)")
        } finally {
            generationDone = true
            log("遅延: " + latency.summary())
            maybeFinishTurn()
        }
    }

    private fun speak(sentence: String) {
        val clean = sentence.replace(Regex("[*#`>_~]"), "").trim()
        if (clean.isEmpty()) return
        if (machine.state == VoiceState.THINKING) {
            latency.markFirstTts()
            machine.on(VoiceEvent.FIRST_TTS_AUDIO)
            status("話し中…（割り込み可）")
        }
        ttsPending.incrementAndGet()
        val params = Bundle().apply {
            putInt(TextToSpeech.Engine.KEY_PARAM_STREAM, AudioManager.STREAM_VOICE_CALL)
        }
        tts?.speak(clean, TextToSpeech.QUEUE_ADD, params, "u${SystemClock.elapsedRealtime()}")
    }

    private fun onTtsUtteranceDone() {
        if (ttsPending.decrementAndGet() <= 0) maybeFinishTurn()
    }

    private fun maybeFinishTurn() {
        if (generationDone && ttsPending.get() <= 0 &&
            (machine.state == VoiceState.SPEAKING || machine.state == VoiceState.THINKING)) {
            machine.on(VoiceEvent.TTS_DONE)
            if (running.get()) status("聞き取り中…話してください")
        }
    }

    override fun onDestroy() {
        running.set(false)
        llm?.cancel()
        tts?.shutdown()
        vad?.release(); recognizer?.release()
        super.onDestroy()
    }
}
