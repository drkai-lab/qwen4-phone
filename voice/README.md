# Qwen4 Voice — voice conversation front-end (prototype v0.1.0)

On-phone voice I/O for Qwen4-Phone on the Galaxy Note10+ (SCV45).
Pi ([pi.dev](https://pi.dev/)) remains the conversation-controller premise;
this app is the phone-side voice front-end talking to the same `nordchat`
backend (OpenAI-compatible, default `http://127.0.0.1:8080`).

## Pipeline

```
mic (VOICE_COMMUNICATION + AEC/NS)
  -> Silero VAD (sherpa-onnx, end-of-speech = ~300ms silence)
  -> Japanese ASR (ReazonSpeech Zipformer int8; SenseVoice int8 fallback)
  -> nordchat streaming (POST /v1/chat/completions, SSE)
  -> sentence splitter (first sentence to TTS while still generating)
  -> Android TTS (ja) -> speaker
Barge-in: sustained VAD speech while thinking/speaking cancels the LLM
request (disconnect) and stops TTS, back to listening.
```

Per-turn latency is shown in the UI: speech-end -> ASR final ->
first token -> first TTS audio.

## Build (no Gradle)

`./build.sh` — Kotlin + manual aapt2/d8/apksigner (android-ggml-app recipe).
Toolchain under `~/workspace/android-tools` (JDK 17, build-tools 35,
platform 35, kotlinc, extracted sherpa-onnx AAR v1.13.8
sha256 `633c2432…`, commons-compress 1.26.2 for tar.bz2 model extraction).
Signed with a fixed keystore (`~/workspace/qwen4-note10plus/voice-signing.keystore`,
not in git) so updates overwrite. Version is shown in the UI title.

## Models (first-run download, sha256-verified, not bundled)

| model | size | sha256 (prefix) |
|---|---|---|
| silero_vad.onnx | 0.6 MB | `9e2449e1…` |
| sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2 | 713 MB | `e0981d0d…` |
| sherpa-onnx-sense-voice-…-int8-2024-07-17.tar.bz2 | 163 MB | `7d1efa21…` |

Source: k2-fsa/sherpa-onnx `asr-models` release. Full hashes are in
`app/src/jp/kai/qwenvoice/Models.kt`; a mismatch aborts the install.

## Host validation (2026-12-23)

- `tests/LogicTest.kt`: sentence splitter, barge-in state machine,
  latency log — all pass on host.
- APK badging: `jp.kai.qwenvoice` v0.1.0, minSdk 26, targetSdk 35,
  RECORD_AUDIO/INTERNET/MODIFY_AUDIO_SETTINGS, launchable MainActivity.
- All bundled `.so` are aarch64; NEEDED entries are system libs or
  bundled libs only (build fails otherwise).

## Not verified on device

Everything runtime: install, mic/AEC behavior on SCV45, VAD endpointing,
ASR accuracy/speed, TTS voice availability (Japanese voice data may need
installing), barge-in against real echo, latency numbers, and the
conversation itself (needs nordchat running — device sweep pending USB).
Android TTS is the first cut; Piper is a later option (Kokoro RTF>1 is
not conversational).

---

## 日本語メモ

Note10+上の音声会話プロトタイプ。マイク→Silero VAD（無音約300msで発話終了）
→日本語ASR（ReazonSpeech主、SenseVoice副）→nordchatストリーミング
→文単位でAndroid TTS。割り込み（バージイン）で生成と読み上げを止める。
モデルは初回ダウンロード＋sha256照合。実機動作は未検証。
