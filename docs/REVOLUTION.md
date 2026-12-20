# Revolutionary track: what the literature says, what we built, what stays closed

The incremental work (docs/NOTE10PLUS.md) gets the Note10+ to an estimated 10.0–13.2 tok/s,
center ~11.5, at exactly 8 experts. This document is the step beyond tuning: a survey of
2024–2026 papers mapped onto this codebase, the prototypes that survived contact with the
upstream experiment log, and the ideas that stay closed with their evidence. Nothing here is
measured on a Note10+ yet — there is no device. Host and synthetic numbers are labeled as such.

First, the audit. Upstream already closed more than most forks would guess, and re-trying
closed ideas is how time dies. Dynamic expert count by cumulative router mass was measured
properly: quality follows the *average* number of experts, and fixed-k at the same average
gives the same KL (docs/EXPERIMENTS.md, 14 Dec). Hadamard rotation before NVQ2 made MoE
output error 3–5% worse. Mixed bit-widths cut per-layer error ~40% and then lost whole-model
(mixB/mixC): per-cell sensitivity does not predict whole-model KL because the live blobs are
co-adapted with their neighbours and the router. Draft trees lost to the plain MTP chain at
equal mean verify width. Expert pruning plus distillation reversed on benchmarks. GPU qkv
offload on Adreno 620 and Hexagon v66 dense matmuls both lost to shared DRAM. Any "revolution"
has to start from those facts, not from paper abstracts.

## What we implemented

**Adaptive draft length** (`NORD_ADAPT_DRAFT="cum_min:surv_min:rate"`, default off, exact).
Cascade's core observation (arXiv:2506.20675) is that in MoE models speculation can *slow
things down*, because draft tokens collectively activate more expert weights and verification
gets expensive; the fix is a utility rule — token gains over verification cost — that tunes
the draft length dynamically instead of fixing it. AdaSpec (doi:10.1145/3772052.3772239)
makes the same point from confidence. Our verify passes are compute-bound at N≥4, so every
wasted verify row is real money, and the current engine stops the MTP chain on one fixed
per-token probability (pth 0.9) plus a crude acceptance EMA. The new controller
(`engine/nord/adapt.h`, wired in `draft.c`) tracks per-depth survival with an EMA and stops
when cumulative draft confidence or learned survival says the next row won't pay. Speculative
decoding is lossless whatever length we choose, so this cannot change answers. Expected gain
is modest and honest: 0–3%, mostly on the worst prompts — which is exactly where the
minimum-over-prompts gate is decided. The sweep tests it as stage 6 and keeps it only if it
beats the running winner's minimum.

**Cross-layer expert prefetch** (`NORD_XPREFETCH=cap`, default off, exact). Fate
(arXiv:2502.12224) predicts next-layer experts from adjacent-layer gate inputs and reports
99% cache hit rates; EdgeMoE (arXiv:2308.14352) preloads experts from routing statistics.
Their headline speedups (up to 4.1× decode) come from PCIe-bound offloading setups where
experts live on the far side of a bus. Here 200 of 256 experts per layer are already in RAM
and cold reads are a minority cost, so the transferable part is smaller: an online transition
table (previous-layer expert → this-layer expert, learned as we go) predicts this layer's
cold experts before the router runs and issues `MADV_WILLNEED` for them, overlapping flash
reads with the router and attention tail. Prefetch only — answers cannot change. Expected
0–2% at hot=200, more if RAM pressure forces hot down. The engine logs predicted/used/cold
counts at exit, so the first device run tells us the real hit rate instead of us guessing.
SP-MoE (arXiv:2510.10302) is the same family with a separate draft model; our drafter is a
head, not a MoE model, so the transition table is the applicable version.

**Dynamic expert count, aggressive only** (`NORD_DYNK="mass:min_k"`, default off,
quality-changing). MoDES (arXiv:2511.15690) skips experts dynamically with per-layer
importance from KL calibration and reports large retention on a multimodal model — but
vision tokens are redundant in a way text decode tokens are not, and upstream already
measured this exact idea here: at cumulative mass 0.8 the average keep is 6.23 experts with
KL 0.172 vs 0.156 at fixed 8. That is roughly 8% less expert compute (experts are ~38% of
the token) for a real quality step down. It is implemented anyway, clearly labeled, with
MoDES-style per-layer importance scaling (`NORD_DYNK_ALPHA`), because if the device lands at
10.5 tok/s the user may *choose* that trade with eyes open. The sweep measures it in a
separate aggressive stage and `sweep_verdict.py` reports it on its own line; it can never
win the default-profile verdict. `NORD_ROUTER_STATS=file` dumps router-mass histograms
(average keep at mass 0.5–0.95, per-rank average weight) so the trade can be priced from
real routing data on the first device run instead of from upstream's calibration set.

**Mixed-precision planner** (`quant/rev_mixplan.py`). AQLM (arXiv:2401.06118), QuIP#
(arXiv:2402.04396) and their successors (PocketLLM arXiv:2511.17637, GLVQ arXiv:2510.20984)
all say better codebooks exist below 3 bits. They are also all dense-Llama PTQ results with
unknown A76 decode cost, and NVQ2 here is already learned 2-D codebooks with
activation-weighted fitting plus GPTQ/KD co-adaptation — the gap to AQLM-style additive
quantization is a requantization project, not a patch. What we can build now is the
allocation tooling with the upstream lesson baked in: an exact knapsack planner over
per-cell sensitivity that prints, in its own output, that per-cell sensitivity does not
predict whole-model KL and every plan needs a whole-model ho60-clean run before it is
trusted. The recovery fine-tune that would make a requant stick — LoRA/distillation against
teacher logits on thx's RTX 3060 12GB — needs the model pack and teacher data that are not
in this repo; the exact run is: generate calibration logits for the ho60 prompts plus a
code/chat mix, requantize candidate cells, short-distill (upstream used 200 steps), gate on
ho60-clean same-top/KLD against the live build's 90.97%/0.208, and only then write kernels
for any new tier. Until that run happens, quantization quality at the same bytes is a
research project with a known gate, not a claim.

## Deferred, with reasons

A **block drafter** (DFlash, arXiv:2602.06036) is the most interesting deferred idea.
Upstream explicitly listed it as not tried: the serial MTP chain was 37ms of a 305ms step on
the Nord, and a block-diffusion drafter proposes several tokens in one forward pass. The
paper claims >6× lossless acceleration in its conditions, but it needs a drafter trained for
these exact phone weights plus engine integration — a pack+GPU training project on thx, not
an env flag. EAGLE-3 (arXiv:2503.01840) is the same shape: the transferable lesson today is
acceptance-length economics (already in the adaptive controller); training a new head with
training-time test is the follow-up if drafting turns out to be the binding constraint on
device. **Persistent prefix snapshots** across sessions would cut first-token latency after
restarts — the in-session exact snapshot already exists; serializing the system-turn snapshot
(≤2048 tokens, GDN/conv/PLE state, KV, MTP KV, with checksum and dimension validation) to
disk is designed but not implemented, because it does nothing for decode tok/s and the gate
comes first. Gated DeltaNet (arXiv:2412.06464) is the architecture Qwen4 already ships;
nothing in it is a drop-in inference optimization for existing weights, and its recurrent
state is precisely why exact snapshots are valuable and rollback is not free.

## Closed, and why Adreno 640 doesn't reopen it

HeteroInfer (arXiv:2501.14794, SOSP 2025) gets 1.34–6.02× from GPU–NPU co-execution on
Snapdragon 8 Gen 3 / 8 Elite with billion-parameter high-precision models. The SD855's
Adreno 640 and Hexagon 690 are two generations older, this engine is 2-bit MoE and
CPU-unpack-bound, and both GPU and DSP paths on the Nord lost to the same shared DRAM the
CPU was already saturating. Nothing about the 640 changes the shared-bandwidth arithmetic;
the existing `NORD_GPU` path can be A/B'd on device if curiosity demands, with an exactness
check, but the prior is negative. Tree drafting (Medusa arXiv:2401.10774, EAGLE-2
arXiv:2406.16858) stays closed on upstream's own harness. Rotation methods stay closed on
the Hadamard measurement. Expert merging/pruning stays closed on the benchmark reversal.

## Estimate and the next experiment

The ceiling estimate does not move: 10.0–13.2 tok/s, center ~11.5, minimum ≥11 plausible
but not guaranteed. What the prototypes buy is insurance on the minimum — adaptive drafting
and prefetch target exactly the worst-prompt tail the gate measures, at zero quality risk,
and dynamic-k is a priced, labeled fallback if the silicon lands low. The single most
important experiment once the device arrives is still the sweep itself, but with one
addition: run the first gate pass with `NORD_ROUTER_STATS` and `NORD_XPREFETCH=24` logging
on, so one run prices the aggressive trade and the prefetch hit rate from real data while
the exact stages decide the default config.

## Wave 2: first principles before papers

Wave 1 tuned knobs. Wave 2 starts from arithmetic, because the arithmetic decides which
papers can possibly matter. All inputs below are from this repo: the Nord profile in
`phone/prof/` (128 tokens, 57 passes, 2.25 tokens/pass, verify 109–125 ms/pass on
Snapdragon 765G), the pack manifest (expert blob 843,264 B, 40 layers, 256 experts,
top-8, expert FFN 512, embd 2048, vocab 248,320), and the kernel source.

**Bytes.** One verify pass at 2.25 tokens/pass reads ~1.88 GB of weights: dense/shared
~1.29 GB (hc 195 + lin_proj 570 + attn_proj 153 + router 84 + head 286 MB, read once and
reused across verify rows), routed experts ~0.58 GB, PLE ~12 MB. That is ~0.84 GB per
generated token. At 11 tok/s that is 9.2 GB/s; at 15 tok/s, 12.6 GB/s; at 20 tok/s,
16.7 GB/s. SD855 DRAM peak is ~34 GB/s. **Bandwidth is not the wall** — even 20 tok/s
needs only half of peak, and the Nord profile already shows per-kernel effective rates of
5–12 GB/s, i.e. kernels stall on instruction issue, not on DRAM. Any technique whose
only effect is fewer bytes (sub-2-bit experts, KV compression at short context) moves a
term that is not binding. Conversely, techniques that *spend* bytes to save instructions
are rational here, which inverts the usual edge-LLM instinct.

**Expert union.** Routed bytes grow sub-linearly with verify width because draft tokens
share experts: 8 experts/layer for 1 row (270 MB/pass), ~17.3 measured at 2.75 rows
(584 MB), extrapolating U(N) ≈ 8·N^0.76 gives ~23 at 4 rows, ~31 at 6, ~39 at 8.
Union sharing is real but diminishing: each extra draft row still drags in ~5 new
experts/layer at N=4, ~4 at N=8. This is Cascade's warning in numbers — speculation
taxes the routed term — and it caps how far "just draft longer" can go.

**Unpack vs MAC.** Pure dot-product throughput is not the wall either: A76 SDOT does
16 int8 MACs/instruction, ~2/cycle, so 4 big cores + 4 little at nominal clocks offer
~440 GMAC/s against ~3.0 GMAC/token of active weights (routed 1.01 G + shared 0.13 G +
dense ~1.9 G) — a ~7 ms/token floor, ~140 tok/s if MACs were free of everything else.
The tax is unpack: the Q4/IQ4 lane kernel pays 8 tbl/shift ops per 128-weight block
before the first SDOT, the NVQ2 kernel 6 tbl/and/shr per 64-weight chunk. At verify
tile NT=3, unpack is ~25% (dense) to ~33% (NVQ2) of NEON instructions; at NT=1 it is
half. Two consequences. First, wider verify tiles amortize unpack — larger-N verify is
cheaper per token than the naive model, *if* acceptance fills the tile. Second, deleting
unpack entirely (pre-expanded int8 weights, or packed-domain computation) has a hard
ceiling of roughly that 25–33% of kernel instructions, and only on the fraction of time
those kernels occupy.

**Tokens/pass is the multiplier.** Speed = tokens/pass ÷ pass time. Pass time grows with
rows (per-row compute + union growth) but sub-linearly (shared dense reads, amortized
unpack). Normalizing to the current estimate (11.5 tok/s at 2.25 tokens/pass = 196 ms
pass, 55% fixed / 45% per-row), raising tokens/pass to 3.0 gives ~13.6 tok/s, 3.5 gives
~14.8, 4.0 gives ~15.9 — *without any kernel improvement*. But tokens/pass is bought
with acceptance: T=2.25 needs ~56% per-token acceptance, T=3.0 needs ~67%, T=3.5 ~72%,
T=4.0 ~76% (geometric model, chain length barely matters past K=7). The MTP head's
measured acceptance (70% of drafted, depth-decaying) is what pins T at 2.25. So the
binding constraint for 15 tok/s is not silicon, it is draft quality: a drafter that
holds ~72% per-token acceptance (block drafter, retrieval on copy-heavy text, or a
domain-adapted head) is worth more than any kernel rewrite. For 20 tok/s the arithmetic
turns hostile: T=4 at 20 tok/s means a 200 ms pass with 4.5 rows — faster per row than
today's estimated pass — *and* 76% acceptance, *and* no thermal derating. Each is
individually unlikely; jointly they are out of reach on SD855 at strict 8 experts.

**Thermal is the sustained wall.** Burst clocks are the estimate's assumption. A 10%
clock derate takes 11.5 → 10.3 tok/s, 20% → 9.2. External cooling and charge management
do not raise the ceiling; they decide whether the ceiling is a burst number or a
sustained one. Any tier below that does not state burst vs sustained is marketing.

### Stretch tiers, with assumptions

1. **Strict 8-expert exact ceiling: ~13–13.5 tok/s burst, ~11–12 sustained.** Assumes
   the 10.0–13.2 estimate's upper half, wave-2 exact prototypes (suffix/stack/phrase
   drafting, dense-Q8) winning their sweep stages for a combined 0–5%, and cooling
   holding clocks within ~10% of burst. This is the defensible ceiling without new
   draft quality.
2. **Aggressive ceiling: ~14–15 tok/s burst.** Dynamic-k at mass 0.8 (avg 6.23 experts)
   cuts routed compute ~22% of its ~38% share ≈ 8% of pass time; stacked with tier 1
   and the max profile (hot 216, debloat) it plausibly reaches the mid-14s. Quality cost
   is measured, not guessed: KL 0.172 vs 0.156 at fixed 8 (upstream), benchmark cost
   unmeasured and probably visible on maths/code. It is a priced trade, never a default.
3. **15 tok/s exact** requires tokens/pass ≥3.5 (acceptance ~72%) *or* a ~30% kernel
   speedup at current acceptance, plus sustained clocks. The plausible path is draft
   quality (DFlash-class block drafter trained for these weights, retrieval stacking on
   code/copy workloads, domain-adapted MTP), not kernels. Possible, not scheduled:
   it needs the pack and GPU training time on thx.
4. **20 tok/s exact is out of reach on SD855.** It needs T≈4, 76% acceptance, a pass
   faster per row than today's estimate, and zero thermal derate simultaneously.
   20 tok/s is reachable only by breaking strictness (4-expert fast mode is already
   ~22% faster than 8 on the Nord, and dynamic-k stacks on that) or by moving compute
   off the phone. Saying otherwise would be hype.

## Wave 2: what we implemented

**Suffix retrieval drafting + MTP stacking** (`NORD_SUFFIX="3:16"`, `NORD_DRAFT_STACK=1`,
default off, exact). The engine already had prompt-lookup, but it was dead code in
practice: every shipped draft config sets K=0, so retrieval never ran, and when it did
run it preempted MTP entirely. Wave 2 makes retrieval a longest-suffix match with
extension past the copied segment (`engine/nord/suffix.h`, linear scan — at 10k context
that is ~1e5 int compares/pass, noise next to a 196 ms pass; a suffix automaton is
deferred until profiling says otherwise), and stacking runs MTP first, then extends the
MTP draft by retrieval to K total. That targets exactly the tokens/pass term: on
code/copy-heavy text where MTP acceptance dies early but the continuation is literally
in the context, retrieval fills the verify tile for free. Expected gain is workload
dependent: ~0% on open chat, potentially large on code editing; the sweep measures it
on code prompts, which is the gate that matters.

**Dense Q4→Q8 expansion at load** (`NORD_DENSE_Q8=1`, default off, exact-ish). The
first-principles inversion above, implemented: dense 4-bit weights are expanded to
int8 Q8X4 in the arena (`engine/nord/dense_q8.h`), spending 1.89x dense bytes and RAM
to delete tbl/shift unpack from the dense kernels that occupy ~40% of token time. The
conversion is arithmetically exact (q=16·s, d8=d/256 for Q4_0; q=kv[idx], d8=d/16 for
IQ4_NL) up to fp16 subnormal rounding of the scale. The honest risk is RAM: dense
weights grow by roughly a gigabyte, which may force hot experts down and give the gain
back through flash reads. The sweep stage measures the net; if it OOMs or loses, it
stays off and the measurement is the result.

**Phrase memoization** (`NORD_PHRASE=1`, default off, exact) — see assumption-breaking
below.

## Assumption-breaking: discard the common sense, keep the physics

The user asked to throw out common sense and theorems and start a reform. Physics and
measurement stay; everything else is negotiable. Each assumption below is attacked with a
mechanism, a falsification test, and an honest novelty label. Ranked by
(expected gain × probability) / cost at the end.

**"Drafting memory dies with the request."** Attacked and prototyped: phrase
memoization (`NORD_PHRASE=1`, `engine/nord/phrase.h`). The server remembers committed
token phrases across requests — key = last 4 tokens, value = the continuation the target
actually produced — and drafts from memory before asking the MTP head. Verification
keeps it exact; the worst case is a wasted verify row. Novelty: recombination
(prompt-lookup × persistent cross-request cache), not a new algorithm. Falsification:
on repeated real chat traffic, if tokens/pass does not beat MTP-only by >2% once warm,
delete it. The sweep stage runs it last with repeated prompts for exactly this reason.

**"The phone computes alone."** Cooperative speculation: the phone drafts, a bigger
machine (thx over tailnet/LAN) verifies, or vice versa. Latency math is unforgiving:
a verify pass is ~196 ms of phone compute; thx's RTX 3060 verifies a 35B-A3B pass in
roughly an order of magnitude less, but every pass then pays LAN RTT (1–5 ms wired,
10–50 ms tailnet/Wi-Fi jitter) plus hidden-state or token transfer. Tokens are tiny;
hidden states are not (2048 floats × rows). Token-only verification (send draft tokens,
get accept count + next token) is ~100 bytes/pass, so RTT is the whole cost: at 5 ms
RTT and 30 ms remote verify, a pass is ~35 ms vs 196 — a 5x ceiling *when thx is
awake and reachable*. But then the phone is a terminal, not an offline LLM, and the
offline fallback is exactly today's engine. Verdict: real reform for home use, dishonest
to count toward the on-device ceiling. Prototype cost is a protocol + server mode;
deferred until the device numbers exist, because it changes the product, not the kernel.

**"Weights are static; read them from RAM every token."** Two attacks. (a) Spend RAM to
change the weights' *form*: dense-Q8 expansion (implemented above) and, further,
pre-unpacked hot experts — RAM arithmetic kills the expert version (200 hot × 40 layers
× 3.15 MB int8 = 25 GB), which is itself a useful theorem. (b) Weight-delta streaming:
ship only the delta between pack versions, or between the phone build and a
domain-adapted build, so adaptation updates are megabytes not gigabytes. Prior art:
delta compression is standard; applying it to per-user adapted packs is recombination.

**"Exactness means bit-identical logits."** Perceptual-lossless contract: quality is
task outcome (benchmark points, user acceptance), not KL. Upstream data already shows
the trade is real: 4 experts costs 8–29 benchmark points, dynamic-k's KL step is
smaller and unpriced in points. The reform is contractual, not technical: publish the
price list (tok/s vs benchmark delta per profile) and let the user choose per task —
chat at aggressive, code review at strict. Falsification is the benchmark suite itself.
This is the cheapest "speed" available and the easiest to abuse; the sweep's separate
aggressive verdict line is the guardrail.

**"One token at a time is the unit."** Chunk-level generation: draft and verify in
phrases, not tokens — phrase memoization is the primitive version. The stronger version
is semantic caching of expert outputs keyed by quantized hidden states: if two tokens'
layer inputs quantize to the same key, reuse the FFN output. Prior art exists
(activation caching / Deja Vu-style sparsity); the open question is hit rate at 8-expert
MoE granularity, where router choices already discretize the computation. Instrumentation
first: hash quantized per-layer inputs during a real run and count collisions before
building any cache. If collision rate <5%, the idea dies by measurement.

**"The model answers from weights, not memory."** Online adaptation to the user's
domain: every committed token is free training signal for the *drafter*. A LoRA on the
MTP head, fine-tuned nightly on the user's own chat history (on thx, or on-device at
idle), raises acceptance where it matters — this user's vocabulary, code style,
Japanese register. Acceptance 56% → 67% is worth ~18% speed by the tokens/pass math,
more than any kernel. Prior art: draft-model adaptation is known; per-user on-device
drafter adaptation with privacy staying on the phone is the recombination that fits
this product. Needs pack + training pipeline; the phrase table is the zero-training
down payment on the same idea.

**"Batch = 1."** The user waits for one answer, but the phone could speculate on
*itself*: precompute during idle/charging for predictable prompts (morning briefing,
the system prompt's likely continuations, yesterday's unfinished thread), and run
background self-distillation or cache warming while plugged in. Perceived latency drops
without decode getting faster. Falsification: hit rate of predicted prompts in real use.

**"Android must stay."** A minimal-OS inference partition (the user's llm-os work
points this way): boot a bare-metal or minimal-Linux environment whose only job is the
engine — no OneUI, no background services, full control of clocks, memory, and thermal
policy. Gains are the OneUI tax (RAM for hot experts, background interrupts, governor
fights) plus sustained-clock control. Costs are everything else a phone does. This is
a product decision disguised as an optimization; the debloat profile is the cheap
approximation and its sweep result prices the full version.

**"Idle silicon is idle."** ISP/DSP/GPU in unconventional roles: DSP as a permanent
draft engine while CPU verifies (pipelining across silicon instead of clusters), GPU
for the head matmul only (286 MB/pass, the single biggest dense read, embarrassingly
parallel), ISP for nothing we can defend. Wave 1 closed GPU/DSP *offload* on shared
DRAM arithmetic; pipelining changes the question from "faster per matmul" to "overlap
draft with verify", which the arithmetic does not immediately kill. Still speculative;
needs the device to measure overlap vs contention.

**Ranking** (gain × probability / cost): (1) phrase memoization + suffix stacking —
implemented, exact, measured by sweep; (2) per-user drafter adaptation — biggest exact
lever via tokens/pass, needs pack+training; (3) perceptual-lossless price list —
free, contractual, guardrailed; (4) cooperative verification with thx — huge ceiling,
changes the product; (5) semantic expert-output caching — instrumentation first;
(6) minimal-OS partition — priced by debloat sweep; (7) idle-silicon pipelining —
speculative. **The single most promising reform bet is drafter adaptation to the user**
(phrase memory now, LoRA head later): the math says tokens/pass is the multiplier,
acceptance is the binding constraint, and the user's own traffic is the one training
set no paper can ship.

## References

- Fate: Fast Edge Inference of MoE Models via Cross-Layer Gate, arXiv:2502.12224 — adjacent-layer
  gate inputs predict next-layer experts. **Adopted** as transition-table prefetch; headline
  gains are PCIe-offloading numbers and do not transfer.
- EdgeMoE, arXiv:2308.14352 — routing-statistics expert preloading, per-expert bitwidth.
  **Adopted** (preloading half); bitwidth half overlaps upstream mixed-bit work that lost.
- Cascade / Utility-Driven Speculative Decoding for MoE, arXiv:2506.20675 — speculation can
  slow MoE down; tune draft length by utility. **Adopted** as the adaptive controller's rule.
- AdaSpec, doi:10.1145/3772052.3772239 — confidence-driven adaptive draft length. **Adopted**
  (cumulative-confidence stop); load/SLO adaptation doesn't apply to a single-user phone.
- SP-MoE, arXiv:2510.10302 — speculative-decoding-aware expert prefetch. **Deferred**: needs a
  MoE draft model; ours is a head.
- MoDES, arXiv:2511.15690 — dynamic expert skipping with layer-importance calibration.
  **Adopted for the aggressive profile only**; multimodal retention numbers don't transfer
  to text decode, and upstream measured the quality cost here directly.
- EAGLE-3, arXiv:2503.01840; EAGLE-2, arXiv:2406.16858; Medusa, arXiv:2401.10774 — draft-head
  and tree advances. **Deferred/closed**: trees lost on upstream's harness; a retrained head
  is a pack+GPU project.
- DFlash, arXiv:2602.06036 — block-diffusion drafter, one forward per block. **Deferred**:
  most promising speed idea not yet tried; needs drafter training for these weights.
- AQLM, arXiv:2401.06118; QuIP#, arXiv:2402.04396; PocketLLM, arXiv:2511.17637; GLVQ,
  arXiv:2510.20984 — extreme-quantization quality. **Deferred**: dense-Llama PTQ, unknown A76
  decode cost; planner tooling built, requant gated on whole-model ho60.
- HeteroInfer, arXiv:2501.14794 — GPU–NPU co-execution on Snapdragon 8 Gen 3/Elite.
  **Rejected for SD855**: older GPU/DSP, shared DRAM already measured negative here.
- Gated Delta Networks, arXiv:2412.06464 — the hybrid linear-attention architecture Qwen4
  ships. **Background**: explains snapshot value; no drop-in inference win for shipped weights.

### Wave 2 references (27 papers surveyed; transfer discount = batch-1, compute-bound verify on SD855)

Low-bit kernels and MoE quantization:

- T-MAC, arXiv:2407.00088 (EuroSys 2025) — LUT-based low-bit CPU GEMM, up to 4x vs
  llama.cpp, but the baseline dequantizes FP16; against our SDOT path the ceiling is the
  unpack share (25-33% of NEON instructions at tile 3). **Adopt parts only**: offline
  interleaved repack, activation-side codebook-dot LUT as a device microbenchmark.
- Vec-LUT, arXiv:2512.06443 (MobiSys 2026) — vector LUT for parallel tokens.
  **Defer to verify-pass (N>=4) evaluation; reject for batch-1.**
- FLUTE, arXiv:2407.10960 — GPU LUT kernel. **Reject kernel, adopt offline-repack principle.**
- LUT-GEMM, arXiv:2206.09557 (ICLR 2024) — prior art only. **Background.**
- QServe, arXiv:2405.04532 (MLSys 2025) — W4A8 serving system. **Reject system;**
  activation-quantization audit only.
- QMoE, arXiv:2310.16795 — sub-1-bit MoE compression. **Reject**: quality risk at 35B scale.
- MoEQuant, arXiv:2505.03804 (ICML 2025) — expert-balanced calibration sampling +
  affinity-guided quantization. **Adopt for the next requant** (offline calibration);
  this is what the literature does instead of cell-sensitivity bit allocation.
- MC-MoE, arXiv:2410.06270 — **Reject** ODP (violates strict top-8); PMQ **deferred**.
- MoQa, arXiv:2503.21135 (preprint) — **Reject** for now. Router/gate stays FP16/INT8.

Retrieval drafting, sparsity, low-rank:

- SuffixDecoding, arXiv:2411.04975 (NeurIPS 2025) — suffix trees over prompt+outputs,
  adaptive K by match length, up to 5.3x on repetitive agentic workloads (GPU).
  **Adopted** as `NORD_SUFFIX` + `NORD_DRAFT_STACK`; single-session chat gains will be far
  smaller and concentrated in copy-heavy turns.
- SAM Decoding, arXiv:2411.10666 (ACL 2025) — suffix automaton; stacking with EAGLE-2
  gives +3.28-11.13%. **Adopt structure/switching rule**; skip static corpus automaton.
- RASD, arXiv:2503.03434 (Findings of ACL 2025) — retrieval+neural tree fusion, +5% code
  to +27% copy-heavy DocQA over EAGLE-2. **Adopt gating/extension logic; reject trees.**
- PLD+, arXiv:2412.01447 (Findings of NAACL 2025) — candidate ranking by induction-head
  attention/hidden similarity. **Adopt ranking principle** (match length/uniqueness/recency);
  defer artifact-based ranking (GDN hybrid may not expose the signal).
- REST, arXiv:2311.08252 (NAACL 2024) — external datastore + tree verify, 1.62-2.36x.
  **Reject**: corpus-scale datastore does not fit beside a 35B MoE on a phone.
- TEAL, arXiv:2408.14690 (ICLR 2025); CATS, arXiv:2404.08763 (COLM 2024) — activation
  sparsity. **Reject for verify**: per-row masks union toward dense across draft rows.
- LayerSkip, arXiv:2404.16710 (ACL 2024) — early-exit self-speculation. **Reject**:
  needs retraining; MTP head already occupies the slot more cheaply.
- FR-Spec, arXiv:2502.14856 (ACL 2025); VocabTrim, arXiv:2506.22694 — frequency-ranked
  draft vocab, exactness preserved. **Adopt as draft-side tuning sweep only** (ceiling
  ~2% given MTP's 9% share); restricted target vocab **rejected** in exact mode.
- SVD-LLM, arXiv:2403.07378 (ICLR 2025); SliceGPT, arXiv:2401.15024 (ICLR 2024) —
  low-rank dense compression. **Reject**: quality cost per percent saved is far worse
  than dynamic-k; 20% dense cut is at most 8% total before overhead.

KV/GDN, on-device systems, quality recovery:

- KIVI, arXiv:2402.02750 (ICML 2024) — asymmetric 2-bit KV. **Adopt 4-bit style when
  context/RAM demands** (capacity from ~16-32k ctx); defer 2-bit. KVQuant,
  arXiv:2401.18079 (NeurIPS 2024): steal pre-RoPE idea only. GEAR, arXiv:2403.05527:
  **reject** (correction overhead at batch 1).
- LeapQuant, arXiv:2609.38166 (2026 preprint) — 8-bit GDN state quantization.
  **Defer**: ceiling a few percent inside the 9% GDN/attention bucket; note the
  draft-window writeback synergy if state precision is ever cut.
- PowerInfer-2, arXiv:2406.06282 — smartphone neuron-cluster scheduling, 47B at
  11.68 tok/s on SD 8 Gen 3. **Adopt scheduling shape, reject engine/headline**
  (sparsified model, newer SoC).
- LLM in a Flash, arXiv:2312.11514 (ACL 2024) — windowing + row-column bundling.
  **Adopt layout** (contiguous expert reads, hot cache sized for draft width);
  reject neuron predictor (router already gives sparsity).
- Rethinking DVFS for Mobile LLMs (CORE), MLSys 2026 — coordinated CPU/GPU/memory
  governor, time-per-token -27.8-39.6% (Pixel 7, non-throttling profiles).
  **Adopt as root experiment**: pin memory bus, cap big cores at perf/W knee, measure
  sustained >=10 min. MELTing Point, arXiv:2403.12844 (MobiCom 2024): corroborates
  rapid DVFS throttling; 3-bit slower than 4-bit on phones (dequant tax warning).
- MNN-LLM, arXiv:2506.10443 — mobile engine, DRAM/flash hybrid. **Adopt two ideas**:
  PLE tables to flash/mmap, asymmetric multicore load balancing. Reject port.
- Beyond 4 Bits, arXiv:2610.28537 (2026 preprint) — data-centric PTQ recovery; joint
  calibration+recovery data choice dominates. **Adopt data recipe** (Japanese+code+math+
  chat mixture); defer vector-codebook representation pending NEON kernel cost.
- EfficientQAT, arXiv:2407.11062 (ACL 2025) — block-wise then scales-only QAT.
  **Adopt staged**: scales-only E2E-QP first. BitDistiller, arXiv:2402.10631 (ACL 2024):
  steal confidence-aware KL loss for code/math recovery.
- Recover-LoRA, arXiv:2606.04238 (2026 preprint) — LoRA recovery after aggressive
  quantization. **Adopt narrowly** for dense/shared projections; defer per-expert LoRA
  (taxes the 38% routed bucket). No surveyed paper measures Japanese quality after
  2-bit quantization; a held-out Japanese+code eval is the missing instrument.


## Wave 3: break 11.5, aim near 20, exactness non-negotiable — under the Pi premise

Premise, confirmed by the user 2026-12-20: at runtime Qwen4-Phone is used
exclusively with [Pi](https://pi.dev/), the multi-agent coding-agent
framework; the phone is Pi's model backend (docs/PI.md). Fine-tuning on thx
or Geekom is allowed; runtime cooperation with thx is out. A Raspberry Pi 5
8GB may be prepared if it contributes. Exactness means the output
distribution of the 8-expert target model; dynamic-k and friends are out of
this wave. Everything below is estimate or simulation, labeled as such —
still no device.

### The math for 20, single stream, phone alone

`tools/accept_sim.py` fits pass time to the upstream Nord logs
(combined n=57, R²=0.93, RMSE 15.5 ms; the fixed/per-row split is weakly
identified — rows co-vary with workload — so the simulator calibrates the
shape to wave 2's normalization: 196 ms/pass at T=2.25, 11.5 tok/s) and
models tokens/pass from per-token acceptance p and draft cap K. Required p
at optimal K (boundary K=16; with realistic draft waste/depth decay the
numbers worsen — the tool has `--draft-waste`/`--decay`):

| target | base | kernel ×1.2 | kernel ×1.3 | kernel ×1.2 + thermal 0.9 |
|---|---|---|---|---|
| 15 | p=0.72 | 0.61 | 0.56 | 0.67 |
| 17 | p=0.78 | 0.69 | 0.64 | 0.74 |
| 18 | p=0.80 | 0.72 | 0.67 | 0.77 |
| 20 | p=0.85 | 0.77 | 0.73 | 0.82 |

Read it plainly: acceptance alone needs p≈0.85 (T≈6.2) for 20 — no known
drafter holds that on open text; upstream's own GPU bench has MTP-7 at
AL 3.80 overall (code 5.89, chat 2.57) and DFlash2 *worse* at 2.87, ahead
on no task. A ×1.3 kernel (deleting essentially all unpack, the wave-2
bound) plus p≈0.73 also reaches 20 on paper, but ×1.3 is the ceiling of
the unpack term, not a plan: `engine/nord/tools/lut_bench.c` shows LUT
gather costs more ops per weight-token than Q4 unpack+SDOT at every tile
on host (analytic NEON proxy; device microbench still owed), and dense-Q8
expansion spends ~1 GB RAM against hot experts. Realistic kernel stack
(dense-Q8 if RAM allows, interleave repack, DVFS knee capping for sustained
clocks) is ×1.05–1.15, not ×1.3.

Stacked scenarios, phone alone, exact, burst (sustained ≈ ×0.9):

- **Conservative** (p 0.56→0.60 via suffix/phrase/adapt stacking, kernel
  ×1.05): ~12.5–13 tok/s.
- **Plausible** (p→0.67 via MTP-head LoRA on the user's Pi tool-use traces
  + retrieval stacking, kernel ×1.1, cooling holds clocks): ~15–16.
- **Heroic** (p→0.76 — domain adaptation works beyond literature norms —
  kernel ×1.2, no thermal derate): ~19–20. Every factor at its optimistic
  edge simultaneously; treat as a bound, not a forecast.

So single-stream 20 exact on SD855 alone remains not credible as a plan;
15–16 is the honest stretch, and it is bought mostly with draft quality.
That is why the training pipeline (`quant/draft_train/`, MTP LoRA first —
drop-in head, ~3.2 GB VRAM estimate, fits thx's 3060 and Geekom-class
machines; DFlash second only if LoRA plateaus, given upstream AL) is the
highest-leverage buildable thing. Its data must include Pi-style tool-use
traces (read/write/edit/bash), because that is the traffic whose acceptance
pays. The engine hook for that data is `NORD_DUMP_HIDDEN`
(`engine/nord/dump_hidden.c`, format in quant/draft_train/HIDDEN_DUMP.md);
it is implemented, and a first real dump against the pack was taken and
validated on thx on 2026-12-20 (23-token smoke, `read_hidden.py` OK — see
NOTE10PLUS.md). What does not exist yet is a training-scale dump: that
needs Pi-style traces first.

### Where 20 is credible: Pi multi-agent aggregate, and the Pi 5 question

Pi subagents run as parallel processes against one provider (docs/PI.md).
Today nordchat serializes them — wave 3 fixes the queue (requests wait up
to `NORD_QUEUE_S` instead of instant 503; streaming headers go out
immediately). Continuous batching is the exact throughput lever:
`tools/batch_sim.py` (dense unpack paid once per pass, routed cost by
expert union U(N)=8·N^0.76) gives, at T=2.25, aggregate 14.1/15.5/16.3/
18.1 tok/s at B=2/3/4/8 central, 16.0/18.8/20.7/25.1 optimistic — with
per-agent speed falling to 7.1/5.2/4.1/2.3 central. **Aggregate 20 is
credible at B=4 only in the optimistic unpack-dominated scenario (or B=3
if T reaches 3); central scenario needs B≈22, which is not an operating
point.** Memory caps B before compute does: 27,796 B/token of context,
~20k context tokens total fit beside hot 192; B=4×16k forces hot ≈160.
Batching is a subagent-throughput feature; the main session's per-agent
latency is still the single-stream number above. No batched engine exists
yet — this is the simulator and the queue fix, not the batcher.

Partner-node splits (`tools/pi_split_sim.py`, `tools/coop_verify.py`
protocol+mock with exact greedy/rejection-sampling acceptance, tested):
phone-drafts/partner-verifies reaches 20 at T=2.25 iff partner verify
≤ ~93 ms at 10 ms RTT (≤53 ms at 50 ms RTT) — a fast desktop-class
partner qualifies, but the only runtime partner in premise is Pi's host
plus optionally a Pi 5. **Pi 5 8GB verdict: prepare it as Pi framework
host / tool executor / always-on phrase-prefix-RAG memory, not as a
compute partner.** Its A76×4 at ~0.85× phone speed and 8 GB RAM (pack is
24 GB; NVMe streaming adds ~556 ms/pass uncached) make verify (~210 ms
compute lower bound → ~10 tok/s), layer split (serial ≤11.1 at any f),
and cold-expert streaming over GbE (≤6.2 tok/s) all slower than the phone
alone. What it does buy: Pi framework + tools off the phone (restores up
to ~20% if they would otherwise steal phone CPU; ~0 if Pi already lives
elsewhere), always-on retrieval/phrase drafting memory (value = acceptance
uplift, p 0.56→0.72 would be 12.5→16.5 tok/s in the model), prefix/RAG
cache for accuracy and TTFT, and a batching coordinator. AI HAT+
(Hailo) does not help LLM decode — it is a vision/inference accelerator
without the memory system for 35B MoE; skip it. If prepared: active
cooler, official 27W PSU, NVMe HAT + SSD, wired Ethernet; spend the same
money on phone cooling first if sustained clocks are the binding term.

### What wave 3 implemented

`tools/accept_sim.py` (log-fitted acceptance simulator), `tools/batch_sim.py`
(multi-agent batching), `tools/pi_split_sim.py` (partner splits incl. Pi 5
preset), `tools/coop_verify.py` (exact cooperative-verify protocol + mock,
greedy and rejection sampling, context-hash pinning), `quant/draft_train/`
(MTP-LoRA-first training scaffolding + data contract), `engine/nord/tools/lut_bench.c`
(LUT vs unpack vs int8 microbench; host numbers labeled), nordchat request
queue + cached-token usage, docs/PI.md (provider config, server audit,
batching table), sweep stage 9 (K=16 draft cap + full exact stack).
Tests: test_wave3_{sim,coop,draft,pi,pi_batch}.py, all passing with the
existing suites; Nord output unchanged.

**Single highest-leverage next step:** fetch the pack, implement
`NORD_DUMP_HIDDEN`, generate on-policy Pi tool-use traces, and LoRA-adapt
the MTP head on thx/Geekom — acceptance is the multiplier, every other
lever is a percentage. In parallel, the device sweep (stage 8/9) prices
suffix/phrase/dense-Q8 on real silicon.

## 日本語メモ

おすすめは、まず正確な2つ（適応ドラフト長 `NORD_ADAPT_DRAFT` と cross-layer prefetch
`NORD_XPREFETCH`）をsweepで実測し、勝った方だけ既定に入れることです。どちらも答えは
変わりません。dynamic-k（`NORD_DYNK`）は品質が落ちる攻め設定なので既定にはせず、
実機が11 tok/sに届かない場合の、値段の分かっている選択肢として分けて測ります。
論文の見出し数字はPCIeオフロードや新しいSoC前提のものが多く、そのままは移りません。
天井の見積もり（10.0–13.2、中心約11.5）は変えていません。実機が来たら最初のsweepで
`NORD_ROUTER_STATS` とprefetchのヒット率も一緒に取るのがおすすめです。

Wave 2の結論も同じ形です。帯域は壁ではなく（11 tok/sでも約9 GB/s）、壁はunpack命令と
ドラフト受理率です。おすすめは、suffix retrieval＋MTPスタック（`NORD_SUFFIX` /
`NORD_DRAFT_STACK`）、フレーズ記憶（`NORD_PHRASE`）、dense Q8展開（`NORD_DENSE_Q8`）を
sweep stage 8で実測し、勝ったものだけ既定に入れることです。厳密8 Expertの天井は
バースト約13–13.5、持続約11–12 tok/s、攻め設定で約14–15、15はドラフト品質
（受理率約72%）が要り、20はSD855では物理的に届きません。いちばん有望な改革の賭けは、
本人の文章に適応するドラフタ（今はフレーズ記憶、次はMTPヘッドのLoRA）です。


Wave 3の前提は、実行時はPi（pi.devのマルチエージェント基盤）との併用だけ、学習はthx/Geekom可、Raspberry Pi 5 8GBは寄与するなら準備可、です。算数は `tools/accept_sim.py` で、単独20 tok/s exactは受理率p≈0.85か、カーネル×1.3＋p≈0.73が必要で、計画としては信用できません。現実的な伸びはp→0.67（MTPヘッドLoRA＋検索スタック）＋カーネル×1.1で15〜16です。おすすめは、pack取得→`NORD_DUMP_HIDDEN`実装→Piのツール使用トレースでMTP LoRA、の順です。Piマルチエージェントの集計20 tok/sは、バッチング楽観シナリオでB=4（1エージェントあたり約5.2）なら届く見積もりです。Pi 5 8GBは計算パートナーとしては遅く（verify約10 tok/s、層分割・expertストリーミングも単独以下）、おすすめはPi基盤ホスト＋ツール実行＋常時フレーズ/プレフィックス/RAG記憶として準備することです。AI HAT+はLLM decodeに効きません。
