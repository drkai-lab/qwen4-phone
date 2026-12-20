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

## 日本語メモ

おすすめは、まず正確な2つ（適応ドラフト長 `NORD_ADAPT_DRAFT` と cross-layer prefetch
`NORD_XPREFETCH`）をsweepで実測し、勝った方だけ既定に入れることです。どちらも答えは
変わりません。dynamic-k（`NORD_DYNK`）は品質が落ちる攻め設定なので既定にはせず、
実機が11 tok/sに届かない場合の、値段の分かっている選択肢として分けて測ります。
論文の見出し数字はPCIeオフロードや新しいSoC前提のものが多く、そのままは移りません。
天井の見積もり（10.0–13.2、中心約11.5）は変えていません。実機が来たら最初のsweepで
`NORD_ROUTER_STATS` とprefetchのヒット率も一緒に取るのがおすすめです。
