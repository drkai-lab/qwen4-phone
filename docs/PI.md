# Qwen4-Phone as a Pi backend

Premise (2026-12-20): at runtime Qwen4-Phone is used exclusively with
[Pi](https://pi.dev/), the TypeScript coding-agent harness. The phone is
the model backend; Pi agents (one main session plus subagents) talk to
`nordchat` over the LAN/Tailscale. Fine-tuning may happen elsewhere;
nothing else serves the model at runtime.

## What Pi needs (checked 2026-12-20)

- Custom OpenAI-compatible providers go in `~/.pi/agent/models.json`
  (agent dir overridable via `PI_CODING_AGENT_DIR`). A provider needs
  `baseUrl` and `api: "openai-completions"`; a dummy `apiKey` makes the
  model selectable. Model fields: `id` (sent to the API),
  `contextWindow` (default 128000 — must be set to the real context or
  Pi's compaction will overrun the phone), `maxTokens` (default 16384),
  `input`, `reasoning`, `compat`, `samplingParams`.
  Sources: <https://pi.dev/>,
  <https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md>,
  <https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models-configuration.md>,
  <https://docs.pi.dev/latest/configuration>
- Tool calling is the OpenAI shape: `tools[]` in the request,
  `tool_calls` deltas/`finish_reason: "tool_calls"` in the reply, tool
  results replayed as `role: "tool"` messages. Streaming is SSE
  `chat.completion.chunk` deltas ending in `[DONE]`; Pi asks for
  `stream_options.include_usage` unless
  `compat.supportsUsageInStreaming` is false. Compat switches that
  matter here: `maxTokensField`, `supportsDeveloperRole`,
  `thinkingFormat` (`"qwen-chat-template"` sends
  `chat_template_kwargs.enable_thinking`, which nordchat reads).
- The default system prompt is small. From
  `packages/coding-agent/src/core/system-prompt.ts` (preamble, tool
  list, rules, a Pi-docs section, model, cwd) it is a few hundred
  tokens — under 1,000 before AGENTS.md, skills, and the tool schemas,
  which travel separately as `tools[]` (estimate, not a token count).
- Subagents are not built in. The example extension runs each subagent
  as a separate `pi` process with an isolated context; parallel mode
  allows up to 8 tasks, 4 concurrent, and a subagent inherits the
  dispatching session's model unless its definition names another.
  So several Pi processes will hit this one provider at once.
  Source: <https://github.com/earendil-works/pi/tree/main/packages/coding-agent/examples/extensions/subagent/>

## Provider config

Save as `~/.pi/agent/models.json` on the machine running Pi (merge into
an existing file rather than replacing it). Replace the host with the
phone's Tailscale IP and set `contextWindow` to the `CTX=` value in the
phone's `engine.args` — the example assumes 16384.

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "qwen4-phone": {
      "name": "Qwen4-Phone (Note10+)",
      "baseUrl": "http://<phone-tailscale-ip>:8080/v1",
      "api": "openai-completions",
      "apiKey": "nordchat-ignores-this",
      "models": [
        {
          "id": "qwen4-35b-a3b-nord",
          "name": "Qwen4 35B-A3B (nord, on-device)",
          "input": ["text", "image"],
          "reasoning": false,
          "contextWindow": 16384,
          "maxTokens": 4096,
          "compat": {
            "supportsUsageInStreaming": true,
            "supportsDeveloperRole": false,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "qwen-chat-template"
          }
        }
      ]
    }
  }
}
```

Notes: `reasoning: false` for now — with thinking on, nordchat splits
`reasoning_content` only in non-streaming replies; streamed think text
arrives as plain content (see gaps). The server ignores the API key
and the request's `model` field, so the id above is for Pi's benefit;
keep it matching `/v1/models` anyway. Start the phone server in LAN
mode (`chat.sh start lan`) or it only listens on 127.0.0.1.

## Server audit vs Pi (engine/chat/nordchat.c)

Already there, and better than expected:

- `POST /v1/chat/completions` + `GET /v1/models` (with
  `context_length`), streaming SSE deltas, `[DONE]`, finish reasons
  `stop`/`length`/`tool_calls`, usage + llama.cpp-style `timings`.
- Real tool support, not ignored: `tools[]` is rendered into the Qwen4
  template (`tools_text`, nordchat.c:437), model `<tool_call>` XML is
  parsed back into OpenAI `tool_calls` with index/id/name/arguments
  (`parse_calls`, nordchat.c:472), and replayed assistant `tool_calls`
  plus `role: "tool"` results are rendered back into history
  (nordchat.c:525). `developer` maps to `system` (nordchat.c:519).
  Streamed text is held back once a `<tool_call>` starts, then the
  calls arrive as one complete delta at the end — valid OpenAI shape,
  just not incremental argument streaming.
- Context: prompt + `max_tokens` is clamped to the engine context;
  an over-long conversation gets a 400. Exact prefix reuse: a system
  snapshot (≤2048 tokens) and the previous prompt snapshot
  (engine/nord/main.c:242).

Gaps, in the order Pi will hit them:

1. **Concurrency was reject, not queue.** One engine mutex;
   a second request got an instant 503 "busy" — with 4 concurrent
   subagents that is 3 failures per round. Fixed in this change:
   requests now queue up to `NORD_QUEUE_S` seconds (default 1800,
   0 restores fail-fast), streaming requests get headers plus an SSE
   comment immediately so the wait is not silence, and a queued
   client that disconnects drops out. Still fully serial — batching
   is the engine work below.
2. **Prefix cache thrashes across agents.** Only two snapshots exist
   (system turn, previous prompt). Alternating agents keep the shared
   system+tools prefix but lose each other's history snapshot, so
   every turn re-prefills the divergent history. A per-agent snapshot
   slot (or shared-prefix + per-agent tail) is the fix; prefill cost
   per turn, not decode, may dominate multi-agent latency.
3. **Ignored request fields:** `temperature`/`top_p` (greedy exact
   decode by design), `stop` sequences (never applied — a stop string
   in the output is returned as content), `tool_choice` (advertised
   in `/v1/models` `supported_parameters` but not enforced), `model`
   (any id accepted), auth (any key accepted; LAN mode is open to the
   network — Tailscale only). Pi does not need most of these, but
   `tool_choice: "none"`/forced-call turns would silently misbehave.
4. **Streaming details:** usage rides on the finish chunk rather than
   a separate usage-only chunk (most clients accept this; Pi's
   `supportsUsageInStreaming` path is the thing to verify on first
   contact). No periodic SSE keepalive during a long prefill after
   the initial comment. Think text streams as content (above).
   `prompt_tokens_details.cached_tokens` is now reported from the
   prefix-reuse count so Pi's cache stats are not always zero.
5. **Errors** are OpenAI-shaped (`error.message/type`) but mostly
   without `code`/`param`; busy and context-overflow now carry codes
   (`busy`, `context_length_exceeded`). No `Retry-After`.

Not verified: an actual Pi session against nordchat. The first real
check is one Pi turn with tools, then a parallel-subagent round.

## Continuous batching: what B agents could get (estimates)

`tools/batch_sim.py` models one verify pass serving B sequences at
once: dense weight unpack paid once per pass, routed cost growing
with the expert union U(N) = 8·N^0.76 per layer (N = B·T rows), the
rest per-row. Calibrated to the single-stream estimate (196 ms/pass,
T = 2.25 tok/pass, 11.48 tok/s; dense 40% / routed 38% / other 22%).
Two scenarios bracket how much of each part is fixed-per-pass vs
per-row. No batched engine exists yet — these are estimates.

Aggregate / per-agent tok/s at T = 2.25:

| B | central agg | central per-agent | optimistic agg | optimistic per-agent |
|---|---|---|---|---|
| 1 | 11.48 | 11.48 | 11.48 | 11.48 |
| 2 | 14.11 | 7.06 | 16.02 | 8.01 |
| 3 | 15.45 | 5.15 | 18.76 | 6.25 |
| 4 | 16.31 | 4.08 | 20.69 | 5.17 |
| 6 | 17.38 | 2.90 | 23.32 | 3.89 |
| 8 | 18.06 | 2.26 | 25.12 | 3.14 |

Against today's serial queue (aggregate capped at 11.48, fair-share
per-agent 11.48/B), batching at B=4 is +42% aggregate central,
+80% optimistic. Better drafting helps every B: at T = 3, B=4 gives
17.08 central / 22.57 optimistic; no speculation (T = 1) gives
13.69 / 15.22.

**Aggregate 20 tok/s:** optimistic scenario at B=4 (per-agent 5.17),
or B=3 if T reaches 3 (per-agent 6.90). Central scenario does not
reach 20 until B≈22 (per-agent 0.91) — not a real operating point.
So "20 near" as an aggregate is plausible only if unpack really
dominates the pass; per-agent speed still falls to ~5 tok/s, which
is the number a Pi user feels. Batching is a throughput feature for
parallel subagents, not a latency feature for the main session —
keep B=1 fast path priority (e.g. batch only queued subagent work,
or cap B at 4, Pi's own parallel limit).

Memory is the harder cap. Context costs 27,796 B/token
(pack/manifest.json), so one agent at 8k/16k/32k ctx is
0.23/0.46/0.91 GB of KV pool; B=4 at 16k is 1.82 GB, B=8 at 16k is
3.64 GB. After fixed RAM (4.96 GB) and hot experts (192/layer =
6.48 GB) only ~20k context tokens fit in total on 12 GB — today's
single-agent budget. B=4 × 16k needs hot cut to ~160/layer (pool
~59k tokens) and B=8 × 8k about the same; fewer hot experts means
more cold-expert flash reads, a speed cost this simulator does not
model. A shared system+tools prefix snapshot (2048 tokens) saves
0.17 GB at B=4, 0.40 GB at B=8 versus per-agent copies — worth
having, not decisive. Per-agent GDN/recurrent state is on top of
the KV numbers and not yet accounted.

## Optional: Raspberry Pi 5 8GB

Nothing in the Pi premise needs it: Pi itself runs wherever the user
codes, the phone serves the model. A Pi 5 could host Pi sessions
(always-on subagent box) but adds a hop and its own maintenance; it
cannot help inference. Prepare one only if an always-on agent host
is wanted for its own sake.

Status (2026-12-20, user-reported): the hardware is already on hand —
Pi 5 8GB with HAT+SSD (NVMe), cooler, power supply, and wired Ethernet.
Setup is pending; nothing above depends on it.
