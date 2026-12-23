package jp.kai.qwenvoice

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Streaming client for nordchat (OpenAI-compatible, POST /v1/chat/completions).
 * Runs blocking on the caller's thread; cancel() disconnects, which makes
 * nordchat drop the generation (client disconnect leaves the queue / aborts).
 */
class LlmClient(private val baseUrl: String) {
    @Volatile private var conn: HttpURLConnection? = null
    private val cancelled = AtomicBoolean(false)

    fun cancel() {
        cancelled.set(true)
        try { conn?.disconnect() } catch (_: Exception) {}
    }

    /**
     * @param history (role, content) pairs, oldest first, including system.
     * @param onDelta called per streamed text delta.
     * @return full reply text.
     */
    fun streamChat(
        history: List<Pair<String, String>>,
        maxTokens: Int = 512,
        onFirstToken: () -> Unit = {},
        onDelta: (String) -> Unit,
    ): String {
        cancelled.set(false)
        val msgs = JSONArray()
        for ((role, content) in history) {
            msgs.put(JSONObject().put("role", role).put("content", content))
        }
        val body = JSONObject()
            .put("model", "qwen4-35b-a3b-nord")
            .put("messages", msgs)
            .put("stream", true)
            .put("max_tokens", maxTokens)
            .toString()
        val url = URL(baseUrl.trimEnd('/') + "/v1/chat/completions")
        val c = url.openConnection() as HttpURLConnection
        conn = c
        c.requestMethod = "POST"
        c.doOutput = true
        c.connectTimeout = 10000
        c.readTimeout = 0 // generation can pause; barge-in cancels via disconnect
        c.setRequestProperty("Content-Type", "application/json")
        c.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
        if (c.responseCode != 200) {
            val err = try { c.errorStream?.bufferedReader()?.readText() } catch (_: Exception) { null }
            throw IllegalStateException("nordchat HTTP ${c.responseCode}: $err")
        }
        val full = StringBuilder()
        var first = true
        BufferedReader(InputStreamReader(c.inputStream, Charsets.UTF_8)).use { reader ->
            while (!cancelled.get()) {
                val line = reader.readLine() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.substring(5).trim()
                if (data == "[DONE]") break
                val delta = try {
                    JSONObject(data).getJSONArray("choices").getJSONObject(0)
                        .optJSONObject("delta")?.optString("content", "") ?: ""
                } catch (_: Exception) { "" }
                if (delta.isNotEmpty()) {
                    if (first) { first = false; onFirstToken() }
                    full.append(delta)
                    onDelta(delta)
                }
            }
        }
        return full.toString()
    }
}
