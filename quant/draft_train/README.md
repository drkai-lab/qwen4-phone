# Draft training: MTP-head LoRA first, DFlash block drafter second

Scaffolding for training a better drafter for the nord engine. Nothing here
has been trained yet: this directory is the pipeline, the data contract, the
VRAM arithmetic, and the eval gate, ready for the day the pack and GPU time
on thx (RTX 3060 12GB) are available. All time/VRAM figures are **estimates**
unless marked measured. Context: Note10+ SD855, strict 8 experts, ~11.5
tok/s estimated, wall = unpack instructions + draft acceptance
(`docs/REVOLUTION.md`). Tokens/pass is the multiplier: 2.25 → 3.0 is worth
~18% speed with no kernel change, and it is bought with per-token acceptance
~56% → ~67%.

## Verdict up front

**おすすめ (recommendation): LoRA-adapt the existing MTP head first; DFlash
only if LoRA plateaus.** Three reasons, all measured or structural:

1. **Upstream already ran the comparison** (`results/spec/dflash/`, GPU
   server, greedy): DFlash2 block-8 AL_all = 2.868 (incoai variant 2.957),
   block-16 = 2.774, vs MTP-7 AL_all = 3.800 and MTP-3 = 2.901. At equal
   draft width 8 the block drafter's accepted length is *worse* than the
   MTP head we already ship. DFlash's theoretical win is draft cost (one
   forward per block vs a sequential chain), but MTP drafting is only ~9%
   of token time, so even free drafting cannot repay AL 2.87 vs 3.80.
   (Caveat: those ALs are against a GPU-server target, not the phone pack;
   the ranking is what transfers, not the absolute numbers.)
2. **Integration cost is asymmetric.** A merged LoRA is a drop-in
   `nord-mtp-*.gguf` with identical tensor names — zero engine changes,
   same draft cost, exactness untouched. DFlash needs a new `Drafter`
   implementation (block forward, mask embedding, confidence head, KV
   semantics), a new gguf namespace, and a from-scratch training run.
3. **Data cost is asymmetric.** LoRA adapts a pretrained head: order
   0.2–2M supervised tokens (estimate) of the user's own domain. A block
   drafter trained from scratch needs one to two orders more (estimate
   50–200M tokens) to reach competitive acceptance, and upstream's result
   suggests the ceiling for this model may still sit below MTP.

What LoRA cannot do: raise the *structural* ceiling. The MTP chain is
autoregressive with depth-decaying acceptance; domain adaptation shifts the
curve, it does not change its shape. If adapted acceptance saturates below
~67% on the user's real traffic, DFlash (or retrieval stacking, already
built) is the next lever, and this pipeline's data/hidden-dump machinery
carries over unchanged.

## What data, exactly

A drafter training example is **(committed tokens, target hidden rows,
supervised mask)**. Tokens alone are not enough: the MTP head's input is
`eh_proj([enorm(emb(tok_p)) | hnorm(H_{p-1})])` per hc stream
(`engine/nord/forward.c` `mtp_forward`), where `H` is the target's final
hc-wide residual (`hc*embd` = 4×2048 floats, the 32KB row of
`engine/nord/draft.c`). The head pairs token `p` with hidden row `p-1` and
predicts token `p+1`; the chain then feeds its own draft token and its own
`h_out`. Any faithful training must reproduce that pairing.

**Dump hook: implemented.** `observe()` already receives exactly the
committed tokens and their hidden rows, in order, for prefill chunks and
verify passes alike, so the hook is a second consumer of that tuple
(`engine/nord/dump_hidden.c`, format contract in `HIDDEN_DUMP.md`):

```
NORD_DUMP_HIDDEN=/path/to/dir   # enable; one file per conversation
```

Semantics: wherever `dm->observe(...)` is called, the dump appends the same
tuple; plain bench and `--ref` teacher forcing feed it from their forwards
directly. Serve mode disables the prompt cache while dumping (a cached
prefix has no rows), and a sweep dumps only its first config. Format per
conversation `<id>.nhd`:

- header: magic `NHD1`, u32 `embd` (2048), u32 `hc` (4), u32 `n_tokens`,
  u32 flags (bit0: fp16 rows; bit1: top-k logits present)
- `token_ids`: i32 × n_tokens (the committed sequence, prompt included)
- `hidden`: fp16 × n_tokens × hc × embd, row `i` = `H_i` (residual after
  the last layer at position `i`, before head mixer — i.e. `st->h_out`)
- optional `topk`: per position, 8×(i32 id, f32 logprob) of the target —
  only worth dumping if we later want KL distillation instead of hard CE;
  off by default (it doubles dump size for a maybe)
- sidecar `manifest.json`: `{"format", "row_bytes", "embd", "hc",
  "entries": [{id, domain, file, n_tokens, sha256, …stamps}]}` — the object
  form `train_mtp_lora.py --hidden-manifest` already expected. Stamps
  (model/experts/dense basenames, expert count, ctx) make a dump taken
  against a different pack detectable instead of silently wrong. The top-k
  block stays reserved-but-unwritten; `NORD_DUMP_ID` / `NORD_DUMP_DOMAIN`
  name the conversation and its domain. Details and failure behaviour:
  `HIDDEN_DUMP.md`; validation: `read_hidden.py`.

Size: fp16 row = 16KB/token. 200k tokens ≈ 3.2GB, 1M ≈ 16GB. That is the
real data budget driver — not GPU time. (int8 rows with per-row scale would
halve it; add only if dump volume hurts, and validate acceptance impact on
a held-out slice first.)

**Which tokens? On-policy first.** Acceptance is `draft argmax == target
argmax`, so the ideal supervised targets are the target's own greedy
continuations on prompts from the user's domain (Japanese chat, code, the
user's writing). Pipeline: collect prompts → run engine greedy with
`NORD_DUMP_HIDDEN` (phone, or thx CPU — the engine is the same; thx is
faster and plugged in) → assistant spans are supervised. Human chat logs
(`prepare_data.py` input) are the cold-start substitute: CE on human text
teaches the head the domain distribution, but some of that probability mass
sits on tokens the target itself would never emit, which is wasted or
harmful for acceptance. Mix ratio is an experiment; start on-policy-heavy.

**Hidden states from where? The pack, not BF16.** A GPU teacher (original
weights via llama.cpp/HF) could produce hidden rows far faster, but the
phone target is NVQ2-quantized at 8 experts; its hidden rows drift from
BF16 rows, and the head must match the phone's rows at inference. BF16
hidden is acceptable for a warm-start/augmentation phase only, with the
final phase always on engine dumps. Note the target config matters too:
dump with the same expert count (8) and draft config as deployment, or the
rows describe a different model.

## Data format (this directory)

`prepare_data.py` turns chat logs / token-id jsonl into training sequences:

```json
{"id": "...", "domain": "ja|code|chat", "input_ids": [...],
 "train_mask": [0|1, ...], "n_train": 123}
```

`train_mask[i]=1` means token `i` is a supervised target (predicted from
anchor `i-1` at depth 1, anchor `i-d` at depth `d`). Assistant tokens are
supervised by default; system/user are context. Long conversations window
at `--max-len` with `--overlap` unsupervised context carried over.
`--heldout-frac` splits deterministically by id hash. Text input needs
`--tokenizer-cmd` (no model tokenizer in this repo; vocab is in the pack);
`--tokenizer byte` is a smoke-test fallback and must never be trained on.
The hidden dump joins on conversation `id` + position; windowed records
(`id#w1`) slice the same dump.

## Training objective

Acceptance-oriented, not perplexity-oriented:

- **MTP LoRA**: teacher-forced chain unroll to depth `D=4` (train deeper
  than the typical chain so depth-3/4 acceptance, where the curve decays,
  actually gets gradient). At each depth `d`, CE against the true token at
  that position, over supervised anchors only, weight `w_d ∝ 0.85^(d-1)`.
  The unroll feeds true tokens but the head's *own* `h_out` and KV —
  matching inference chain semantics (`draft.c` `mt_draft`), so the head
  learns to draft from its own hidden states, not only the target's.
  Adapted matrices: attention q/k/v/o, `nextn.eh_proj` (the token/hidden
  fusion, most domain-sensitive), shared expert. **Not** the 256 routed
  experts (each sees ~1/32 of tokens; per-expert LoRA is deferred in
  REVOLUTION.md for good reason) and **not** `draft_out` (copied target
  output rows; moving them fights target geometry). Rank 16 default,
  32 if data >1M supervised tokens.
- **Confidence head** (both modes, optional, `--conf-weight 0.1`): small
  MLP on the head's hidden output predicting P(this draft token is
  accepted), BCE against realized acceptance on held-out-style rollouts.
  This feeds the existing adaptive-stop machinery (`NORD_ADAPT_DRAFT`)
  with a learned signal instead of raw softmax `pmax`, which is
  miscalibrated at depth ≥2. Export adds one small tensor + a `draft.c`
  read; keep it optional so the zero-engine-change LoRA path stays clean.
- **DFlash block drafter** (mode `dflash`): block size 8, conditioned on
  target hidden rows of the context (projected `hc*embd → embd`), mask
  tokens for block positions, CE at every block position against target
  tokens with the same depth-decay weights, plus the confidence head per
  position (block drafters live or die by knowing where to truncate).
  Architecture in the scaffold: 5 layers at embd 2048, tied embedding/head
  over full vocab (~0.72B params estimated — the tied 248320×2048
  embedding is most of it; a reduced draft vocab trades acceptance cap for
  size, MTP already pays that).

## VRAM on RTX 3060 12GB (estimates)

The enabling fact: **with hidden rows pre-dumped, the 35B target is never
resident.** Only the MTP head (~0.90B params estimated: 256 experts ×
3×2048×512 dominates; `train_mtp_lora.py --dry-run` prints the breakdown)
or the block drafter is on GPU. End-to-end training with the target resident
does not fit 12GB at any precision (pack alone is ~24GB) and is not
offered.

| config | frozen/base | trainable+optim | activations | logits | total est. |
|---|---|---|---|---|---|
| MTP LoRA r16, seq1024, batch4, depth4 | ~1.9GB bf16 head | ~0.01GB (0.48M params fp32+AdamW) | ~1.1GB | ~0.2GB | **~3.2GB** |
| MTP LoRA r32, seq2048, batch8, depth4 | ~1.9GB | ~0.2GB | ~4.6GB | ~0.7GB | **~7.4GB** |
| DFlash 5L, seq1024, batch4, block8 | — | ~4.3GB (0.72B, bf16+8bit Adam) | ~1.4GB | ~0.5GB chunked | **~6.3GB** |

Logits assume supervised anchors are gathered *before* `draft_out`/head and
CE is chunked; naive full-sequence logits over the draft vocab would add
gigabytes and is the first thing to check in the real loop. `n_draft`
(reduced draft vocab size) is not in `pack/manifest.json` — it is
`filesize(nord-draft-vocab.bin)/4` once the pack is present; the scaffold
defaults to a 32768 placeholder (`--n-draft`). All three configs fit with
headroom; LoRA could run batch 16+ or seq 4096 if data volume justifies it.

**Time (estimates, RTX 3060):** LoRA epoch over 500k supervised tokens
(~1.4M total tokens at 35% supervised) at seq1024/batch4: the head-only
forward/backward is ~1-layer compute; expect roughly 20–60 min/epoch,
3 epochs ≈ 1–3 h per adaptation run. Hidden dumping is the slower half:
target forward over ~1.4M tokens on thx CPU at prefill speed — measure on
first dump; budget hours, not minutes, and dump once, reuse across runs.
DFlash from scratch at 50M+ tokens: days of 3060 time (estimate), which is
another reason it goes second.

## Eval gate

Held-out set: Japanese + code + chat, disjoint conversations, on-policy
target continuations, never trained on. Report per domain:

- conditional acceptance by depth (depth `d` given depths `<d` accepted),
- simulated tokens/pass `1 + Σ_d Π_{j≤d} a_j` at the deployment chain cap,
- same numbers for the **base head** on identical prompts (the delta is
  the result; absolute AL against a different target config is not).

Gate to ship an adapted head (proposed): tokens/pass **+0.15 absolute**
over base on the pooled held-out set, no domain regressing more than 0.05,
and on-device sweep confirms draft ms/token unchanged (merged LoRA) and
greedy output identical (`GENIDS` equality vs base config — exactness is
automatic by verify construction, but the regression check is cheap and
catches export/requant bugs, which are the realistic failure mode).
`train_mtp_lora.py --eval-predictions` computes the report from
`{domain, depth_accepted}` jsonl today, no torch needed.

## Export and engine integration

- **LoRA**: merge into base matrices, requantize adapted matrices back to
  their original gguf types, write `nord-mtp-lora.gguf` with the exact
  tensor names `model_load_mtp` reads (`blk.40.*`, `blk.40.nextn.*` —
  listed in `train_mtp_lora.py` `MTP_TENSORS`). `draft_out` is rebuilt by
  the engine from `output.weight` + `nord-draft-vocab.bin`, unchanged.
  Experts file `mtp2-exp-q2r.gguf` untouched. **Engine changes: none.**
  Ship as a pack file swap; rollback is swapping back.
- **Confidence head** (if trained): one extra tensor in the same gguf +
  `draft.c` reads it to gate chain continuation. Small, optional, separate.
- **DFlash**: new `nord-dflash.gguf`, new `model_load_dflash`, new
  `Drafter` in `draft.c` (block forward, KV for context hidden rows,
  confidence truncation). Verify path, `observe()` contract, and exactness
  unchanged — the `Drafter` interface in `draft.h` already isolates this.

## Files

- `prepare_data.py` — chat/token jsonl → masked training sequences.
  Runs anywhere; tested on synthetic input (`tests/test_wave3_draft.py`).
- `train_mtp_lora.py` — config, parameter/VRAM estimates, data validation,
  acceptance eval, export manifest; `--dry-run`/`--help` run without
  torch/GPU/pack. The torch loop is a stub with TODOs (torch is not on the
  dev VM; training runs on thx).
- `engine/nord/tools/lut_bench.c` — companion microbenchmark for the other
  wall (unpack): Q4-unpack+SDOT vs codebook-dot LUT vs pre-expanded int8.
- `HIDDEN_DUMP.md` + `read_hidden.py` — the `NORD_DUMP_HIDDEN` format
  contract and its reader/validator (manifest and join checks included);
  engine side is `engine/nord/dump_hidden.c`, tests in
  `tests/test_dump_hidden.py`.

## Open gaps before a real run

1. A first real dump (pack + prompts) run through `read_hidden.py`, and a
   torch-side check that dumped rows reproduce the engine head's draft
   argmax — the hook exists now; it has only seen synthetic rows.
2. Pack on thx (MTP gguf tensors + draft vocab for `n_draft`), torch+CUDA
   install, gguf tensor reader/writer in the trainer (mirror
   `mtp_forward` exactly; validate by reproducing base-head draft argmax
   on dumped rows before any training — if the torch head cannot reproduce
   the engine head, nothing downstream means anything).
3. Prompt corpus from the user's real traffic (privacy: stays on thx/phone;
   the adapted head is a per-user artifact, not a publishable pack file
   without explicit decision).
4. Requantization path for merged matrices (reuse `quant/` tooling;
   validate with the GENIDS gate).

## 日本語メモ

おすすめは、まずMTPヘッドのLoRA適応です。上流の実測（results/spec/dflash/）
ではDFlash2のALはMTPに届いておらず、LoRAはエンジン変更なしで差し替え
可能なggufになるのに対し、DFlashは新規ドラフタ実装＋ゼロからの学習が
要ります。学習にはトークンだけでなくターゲットの隠れ状態（H行）が必要で、
`NORD_DUMP_HIDDEN` ダンプは実装済みです（仕様は上記と `HIDDEN_DUMP.md`、
ただし実パックでのダンプはまだです）。隠れ状態を事前にダンプすれば35B本体をGPUに載せずに済み、
RTX 3060 12GBで十分収まる見積もりです。正確さは検証（verify）で自動的に
保たれ、合否は held-out（日本語+コード+チャット）の tokens/pass 改善で
判定します。

## Pi-trace pipeline (2026-12-20)

`gen_pi_traces.py` builds synthetic Pi (pi.dev) tool-use conversations —
read/write/edit/bash calls, Japanese and English tasks — rendered exactly
as nordchat renders them (system + tool schemas, `<tool_call>` XML,
thinking-off), tokenized with the pack vocab. 48 conversations, 48,339
tokens, 8,668 supervised; held-out split by id hash. The traces are
synthetic and off-policy: they teach the Pi surface, not the target's own
continuations, so acceptance gains here are a cold-start signal only.

`mtp_torch.py` is the torch mirror of `mtp_forward` (eh_proj fusion,
hc_mix/combine, gated attention with RoPE-64, MoE top-8 + shared expert,
hc head + draft_out). Weights load from `nord-mtp-h4s300.gguf`;
`extract_aux()` pulls token embeddings and draft_out rows out of
`trunk-slim.gguf` into an npz so training never needs the whole pack.
`train_pi_lora.py` joins corpus + `.nhd` dumps, reports offline
acceptance before/after on held-out conversations, and trains LoRA
(rank 16) on attention q/k/v/o, eh_proj and the shared expert with
depth-1 CE plus a sampled depth-2 chain term.

Measured on thx (Ryzen 5 3600, WSL2, pack trunk+experts copied to the
WSL ext4 on SSD): teacher-forced prefill at 8 experts runs 1.61 tok/s
(batch 64, 12 threads, hot 192); from the USB HDD over 9p it was
~1.1 tok/s. The full 48k-token corpus would take ~8.3 h to dump, so the
first tranche is 12 conversations (9 train + 3 held-out, 12,082 tokens,
~2.1 h, ~198 MB of dumps). Dump cost, not training, is the bottleneck;
the torch head trains on CPU at this scale. Note thx's RTX 3060 is mostly
occupied by another resident service, which is why this run is CPU.

日本語メモ: Pi形式トレース48会話（48,339トークン）を生成し、第一
トランシェ12会話（12,082トークン）のhidden dumpをthxで実行中です。
dump速度は実測1.61 tok/sで、全量は約8.3時間かかるため分割しています。
合成トレースはoff-policyなので、受理率の改善は冷間始動の目安に過ぎません。

First-tranche results (2026-12-20): 12 conversations dumped at 8 experts,
12,082 tokens, 198,000,056 bytes, `read_hidden.py` OK. Prefill ran
1.66-1.90 tok/s per conversation. Held-out offline acceptance (3 convs,
458 supervised anchors), base head: depth-1 accept 0.806, conditional
accept [0.806, 0.838, 0.859, 0.863], tokens/pass 3.562. These numbers are
high because synthetic tool-call XML is predictable; they are not phone
chat numbers.

LoRA training on thx CPU (RTX 3060 mostly occupied by a resident
service; torch here is CPU-only anyway), rank 16, 9 train conversations,
1,475 supervised tokens:

- Depth-1 CE only, lr 1e-3, 3 epochs: depth-1 accept rose to 0.913 but
  chain acceptance collapsed (depth-2 conditional 0.838 -> 0.620) and
  tokens/pass fell to 3.19. Training the head's logits without its
  h_out chain drifts the residual stream the chain feeds on.
- Depth-1 + sampled depth-2 chain CE (weight 1.0), lr 3e-4: epoch 1
  tokens/pass 3.618, epoch 2 tokens/pass 3.703. A 4-epoch rerun reached
  tokens/pass 3.736 (depth-1 accept 0.908, conditionals
  [0.908, 0.805, 0.828, 0.810]), +4.9% over base on held-out synthetic
  Pi traces. The saved adapter is that 4-epoch run.

Caveats: 3 held-out conversations is small, the corpus is synthetic and
off-policy, and the merged head has not been requantized to gguf or run
in the engine. Next steps are the remaining 36 conversations of dumps
(~6 h at measured rate), requantization, and the on-device sweep gate.

日本語メモ: 第一トランシェ12会話（12,082トークン、約198MB）のdumpと
検証が完了し、held-out受理率は tokens/pass 3.562→3.736（+4.9%、4エポック）まで
改善しました。ただし合成トレース3会話の評価であり、実機・実Piでの
改善は未検証です。depth-1のみの学習は連鎖受理を壊すため、depth-2
連鎖項が必須でした。
