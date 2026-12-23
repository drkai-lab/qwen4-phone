package jp.kai.qwenvoice

import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/** First-run model download with sha256 verification. Models are not bundled. */
data class ModelPack(
    val name: String,
    val url: String,
    val sha256: String,
    val sizeBytes: Long,
    val isTarBz2: Boolean,
    /** Files (relative to models dir) that must exist after install. */
    val required: List<String>,
)

object Models {
    private const val BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

    val vad = ModelPack(
        "silero_vad.onnx", "$BASE/silero_vad.onnx",
        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        643854, false, listOf("silero_vad.onnx")
    )
    val reazon = ModelPack(
        "ReazonSpeech Zipformer (ja)",
        "$BASE/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2",
        "e0981d0d5d7b446d41010831b59091ebf57d2aa7b79980f67ca37af460b5842d",
        713097333, true,
        listOf(
            "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/encoder-epoch-99-avg-1.int8.onnx",
            "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/decoder-epoch-99-avg-1.int8.onnx",
            "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/joiner-epoch-99-avg-1.int8.onnx",
            "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt",
        )
    )
    val senseVoice = ModelPack(
        "SenseVoice int8 (ja fallback)",
        "$BASE/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e",
        163002883, true,
        listOf(
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx",
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt",
        )
    )

    fun installed(dir: File, pack: ModelPack): Boolean =
        pack.required.all { File(dir, it).length() > 0 }

    /** Blocking; call off the UI thread. progress: 0..100 or -1 for extract phase. */
    fun install(dir: File, pack: ModelPack, progress: (Int) -> Unit) {
        dir.mkdirs()
        val tmp = File(dir, pack.name.replace(Regex("[^A-Za-z0-9._-]"), "_") + ".part")
        val conn = URL(pack.url).openConnection() as HttpURLConnection
        conn.instanceFollowRedirects = true
        conn.connectTimeout = 30000; conn.readTimeout = 60000
        conn.inputStream.use { input ->
            FileOutputStream(tmp).use { out ->
                val buf = ByteArray(1 shl 20); var done = 0L; var lastPct = -1
                while (true) {
                    val n = input.read(buf); if (n < 0) break
                    out.write(buf, 0, n); done += n
                    val pct = if (pack.sizeBytes > 0) (done * 100 / pack.sizeBytes).toInt() else -1
                    if (pct != lastPct) { lastPct = pct; progress(pct) }
                }
            }
        }
        val digest = sha256(tmp)
        if (digest != pack.sha256) {
            tmp.delete()
            throw IllegalStateException("sha256 mismatch for ${pack.name}: $digest")
        }
        progress(-1)
        if (pack.isTarBz2) {
            extractTarBz2(tmp, dir)
            tmp.delete()
        } else {
            val dest = File(dir, pack.required[0])
            if (!tmp.renameTo(dest)) { tmp.copyTo(dest, overwrite = true); tmp.delete() }
        }
        if (!installed(dir, pack)) throw IllegalStateException("install incomplete: ${pack.name}")
    }

    private fun extractTarBz2(archive: File, dir: File) {
        val canonDir = dir.canonicalPath
        TarArchiveInputStream(BZip2CompressorInputStream(BufferedInputStream(FileInputStream(archive)))).use { tar ->
            var entry = tar.nextEntry
            while (entry != null) {
                val dest = File(dir, entry.name)
                // zip-slip guard
                if (!dest.canonicalPath.startsWith(canonDir)) throw IllegalStateException("bad tar entry ${entry.name}")
                if (entry.isDirectory) dest.mkdirs()
                else {
                    dest.parentFile?.mkdirs()
                    FileOutputStream(dest).use { out -> tar.copyTo(out, 1 shl 20) }
                }
                entry = tar.nextEntry
            }
        }
    }

    fun sha256(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        FileInputStream(f).use { input ->
            val buf = ByteArray(1 shl 20)
            while (true) { val n = input.read(buf); if (n < 0) break; md.update(buf, 0, n) }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
