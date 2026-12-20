#!/usr/bin/env python3
"""Train a drafter for the nord engine: (a) MTP-head LoRA adaptation,
(b) DFlash-style block drafter. Scaffolding: config, VRAM estimate, data
validation, acceptance eval, and export manifest run anywhere (no GPU, no
pack, no torch). The torch training loop itself is a stub with TODOs --
torch is not installed on the dev VM, and the loop needs the pack's MTP
tensors plus a hidden-state dump (NORD_DUMP_HIDDEN, see HIDDEN_DUMP.md;
no real dump exists here yet).
Run with --dry-run (the default when torch or data is missing) to print the
full plan and estimates; see README.md for the design and the verdicts.

Key structural fact the estimates rest on: with hidden states pre-dumped by
the target (NORD_DUMP_HIDDEN, see HIDDEN_DUMP.md), training never loads
the 35B target. Only the MTP head (one layer, ~0.90B params, mostly its
256 experts) or the small block drafter is resident, which is what makes an
RTX 3060 12GB sufficient. End-to-end training with the target resident is
not possible on 12GB at any useful precision (35B params; even the phone
pack is ~24GB) and is not offered.
"""
import argparse
import json
import math
import os
import sys

# Model dims, from docs/REVOLUTION.md (embd 2048, vocab 248320, 40 layers,
# 256 experts, expert FFN 512) and engine/nord/draft.c (hidden row = 32KB of
# f32 = hc*embd with hc=4). n_draft (reduced draft vocab) is NOT in
# pack/manifest.json: it is filesize(nord-draft-vocab.bin)/4 once the pack is
# present. The default below is a placeholder for estimation only.
DIMS = dict(embd=2048, hc=4, vocab=248320, layers=40, experts=256,
            expert_ffn=512, n_draft=32768)


def mtp_head_params(d=DIMS):
    """Rough parameter count of the MTP head (blk.40 + nextn.* + draft_out)."""
    e, ff, ne = d["embd"], d["expert_ffn"], d["experts"]
    experts = ne * 3 * e * ff            # gate+up+down per expert
    shared = 3 * e * ff                 # shared expert (ffn width assumed = expert)
    attn = 4 * e * e                    # q,k,v,o (head split unknown; order-of-mag)
    eh = e * 2 * e                      # nextn.eh_proj [E x 2E]
    hc_mix = 6 * (d["hc"] * e) * 64     # hc down/inject/up, low-rank; small
    draft_out = d["n_draft"] * e         # reduced-vocab head rows (tied copy)
    return dict(experts=experts, shared=shared, attn=attn, eh_proj=eh,
                hc_mix=hc_mix, draft_out=draft_out,
                total=experts + shared + attn + eh + hc_mix + draft_out)


def lora_params(rank, d=DIMS, targets=("attn", "eh_proj", "shared")):
    """Trainable LoRA params: rank*(in+out) per adapted matrix.

    Experts are deliberately NOT adapted by default: 256 experts x 3 matrices
    would dwarf everything else, each expert sees ~1/32 of tokens (top-8 of
    256), and per-expert LoRA is exactly what docs/REVOLUTION.md defers.
    draft_out is not adapted either: it is a copy of target output rows, and
    moving it fights the target's own geometry. Adapt attn (4x E x E),
    eh_proj (2E -> E, the hidden/token fusion -- the most domain-sensitive
    part), and the shared expert (always active, unlike routed experts).
    """
    e, ff = d["embd"], d["expert_ffn"]
    per = {"attn": 4 * rank * 2 * e,
           "eh_proj": rank * (2 * e + e),
           "shared": 2 * rank * (e + ff) + rank * (ff + e),
           "experts": d["experts"] * (2 * rank * (e + ff) + rank * (ff + e)),
           "draft_out": rank * (e + d["n_draft"])}
    return sum(per[t] for t in targets), {t: per[t] for t in targets}


def dflash_params(layers=5, d=DIMS, width=None):
    """Block drafter from scratch: `layers` transformer layers at target
    width (so it can consume target hidden rows directly), tied embedding /
    output head over the full vocab (a reduced draft vocab is possible but
    caps acceptance on out-of-vocab tokens; MTP already pays that price)."""
    e = width or d["embd"]
    per_layer = 4 * e * e + 3 * e * (4 * e) // 2  # attn + SwiGLU-ish FFN
    embed = d["vocab"] * e
    return dict(per_layer=per_layer, layers=layers, embed_tied=embed,
                total=layers * per_layer + embed)


def vram_estimate(mode, rank, seq, batch, sup_frac, depth, block, d=DIMS):
    """Bytes by component for an RTX 3060 12GB. Estimates, labeled as such.

    Frozen weights bf16; trainable in fp32 master + AdamW (param+grad+m+v =
    16 B/param) for LoRA, bf16 params + 8-bit Adam (2+2+1+1=6 B/param) for
    the from-scratch drafter. Activations: crude 34 bytes/token/layer/embd
    element with gradient checkpointing off for the head-only graph (the
    head is one layer; the chain unroll multiplies it by `depth` for MTP,
    the block forward is one pass of `layers` for DFlash). Logits are the
    sleeper term: only supervised anchors go through draft_out (gather
    before the head), and CE is chunked, so logits ~= batch*seq*sup_frac*
    n_draft*4 bytes for one fp32 copy.
    """
    gb = 1e9
    out = {}
    if mode == "mtp-lora":
        head = mtp_head_params(d)
        out["frozen MTP head bf16"] = head["total"] * 2 / gb
        train, _ = lora_params(rank, d)
        out[f"LoRA r={rank} fp32+AdamW"] = train * 16 / gb
        out["activations (1 layer x depth unroll)"] = \
            batch * seq * d["embd"] * 34 * depth / gb
        out["logits (supervised anchors only, fp32)"] = \
            batch * seq * sup_frac * d["n_draft"] * 4 / gb
        out["hidden dump batch (fp16 rows)"] = \
            batch * seq * d["hc"] * d["embd"] * 2 / gb
    else:
        df = dflash_params(d=d)
        out["drafter bf16 + 8bit Adam"] = df["total"] * 6 / gb
        out["activations (5 layers)"] = batch * seq * d["embd"] * 34 * 5 / gb
        out["logits (block positions, full vocab, fp32)"] = \
            batch * (seq // block) * block * d["vocab"] * 4 / gb / 8  # chunked CE /8
        out["hidden dump batch (fp16 rows)"] = \
            batch * seq * d["hc"] * d["embd"] * 2 / gb
    out["TOTAL"] = sum(out.values())
    return out


def depth_weights(depth, decay=0.85):
    """Loss weight per chain depth / block position. Acceptance is a product
    over depths, so early depths matter most; mild decay keeps deep positions
    trained without letting their (harder, noisier) CE dominate."""
    w = [decay ** i for i in range(depth)]
    s = sum(w)
    return [x / s for x in w]


def validate_data(path, hidden_manifest=None):
    """Check prepared jsonl (prepare_data.py output) and, if given, that a
    hidden dump manifest covers the same ids. Returns stats dict."""
    n = toks = sup = 0
    domains = {}
    ids = set()
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            assert len(r["input_ids"]) == len(r["train_mask"]), r["id"]
            assert r["n_train"] == sum(r["train_mask"]), r["id"]
            n += 1
            toks += len(r["input_ids"])
            sup += r["n_train"]
            ids.add(r["id"].split("#")[0])
            domains[r.get("domain", "?")] = domains.get(r.get("domain", "?"), 0) + 1
    stats = dict(seqs=n, tokens=toks, supervised=sup, domains=domains,
                 conversations=len(ids))
    if hidden_manifest:
        with open(hidden_manifest) as f:
            man = json.load(f)
        covered = {e["id"] for e in man["entries"]}
        stats["hidden_covered"] = len(ids & covered)
        stats["hidden_missing"] = len(ids - covered)
        stats["hidden_row_bytes"] = man.get("row_bytes")
    return stats


def acceptance_report(rows):
    """rows: [{domain, depth_accepted: [bool per depth reached], drafted}]
    or per-pass records {domain, accepted, drafted}. Returns per-domain
    conditional acceptance by depth and simulated tokens/pass.

    tokens/pass simulation: with conditional acceptance a_i at depth i
    (given depths <i accepted) and chain cap K, E[tokens] = 1 + sum_i
    prod_{j<=i} a_j. This is the quantity the speed model consumes
    (docs/REVOLUTION.md: 2.25 tok/pass at ~56% per-token acceptance)."""
    by = {}
    for r in rows:
        by.setdefault(r.get("domain", "?"), []).append(r)
    report = {}
    for domain, rs in sorted(by.items()):
        reached, accepted = {}, {}
        for r in rs:
            for i, ok in enumerate(r["depth_accepted"]):
                reached[i] = reached.get(i, 0) + 1
                accepted[i] = accepted.get(i, 0) + (1 if ok else 0)
        cond = [accepted[i] / reached[i] if reached.get(i) else 0.0
                for i in sorted(reached)]
        surv, tok_pass = 1.0, 1.0
        for a in cond:
            surv *= a
            tok_pass += surv
        report[domain] = dict(passes=len(rs), cond_accept=cond,
                              tokens_per_pass=tok_pass)
    return report


# Tensor names the export must produce, from engine/nord/model.c
# model_load_mtp (il = n_layer = 40). A merged LoRA export is a drop-in
# replacement nord-mtp-*.gguf with these names/shapes/types; the engine
# needs no change. draft_out is NOT in the gguf: model.c rebuilds it from
# output.weight rows listed in nord-draft-vocab.bin.
MTP_TENSORS = [
    "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_up.weight",
    "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_up.weight",
    "blk.40.hc_attn_norm.weight", "blk.40.hc_ffn_norm.weight",
    "blk.40.attn_q.weight", "blk.40.attn_k.weight", "blk.40.attn_v.weight",
    "blk.40.attn_output.weight", "blk.40.attn_q_norm.weight",
    "blk.40.attn_k_norm.weight", "blk.40.ffn_gate_inp.weight",
    "blk.40.ffn_gate_inp_shexp.weight", "blk.40.ffn_gate_shexp.weight",
    "blk.40.ffn_up_shexp.weight", "blk.40.ffn_down_shexp.weight",
    "blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight",
    "blk.40.ffn_down_exps.weight", "blk.40.nextn.eh_proj.weight",
    "blk.40.nextn.enorm.weight", "blk.40.nextn.hnorm.weight",
    "blk.40.nextn.hc_head_norm.weight", "blk.40.nextn.hc_head_down.weight",
    "blk.40.nextn.hc_head_up.weight",
]


def export_manifest(mode, out_dir):
    if mode == "mtp-lora":
        return {"mode": mode, "artifact": "nord-mtp-lora.gguf",
                "drop_in_replacement_for": "nord-mtp-h4s300.gguf",
                "engine_changes": "none (merged LoRA, same tensors)",
                "tensors": MTP_TENSORS,
                "requantize": "adapted matrices back to their original gguf "
                              "types; experts file mtp2-exp-q2r.gguf untouched "
                              "unless experts were adapted",
                "also_ship": "nord-draft-vocab.bin unchanged"}
    return {"mode": mode, "artifact": "nord-dflash.gguf (new)",
            "drop_in_replacement_for": None,
            "engine_changes": "new Drafter implementation in draft.c "
                              "(block forward, mask embedding, confidence "
                              "head, KV semantics) + model_load_dflash; "
                              "verify path unchanged",
            "tensors": ["dflash.* (new namespace, shapes TBD by trainer)"]}


def train(args):
    """Real training. Stubbed: needs torch + pack tensors + hidden dump."""
    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit(
            "torch is not installed in this environment; training runs on "
            "thx (RTX 3060 12GB). Use --dry-run here for config/VRAM/eval. "
            "TODO(thx): pip install torch (cu121+), fetch pack, dump hidden.")
    raise NotImplementedError(
        "TODO: implement the torch loop. Outline (README.md has details):\n"
        " 1. Load MTP tensors from nord-mtp-h4s300.gguf (+ mtp2-exp-q2r.gguf "
        "experts) into a torch module mirroring forward.c mtp_forward "
        "(eh_proj fusion, hc mixers, 1 attn layer, MoE FFN top-8, hc head, "
        "draft_out rows from output.weight via nord-draft-vocab.bin).\n"
        " 2. Freeze all; inject LoRA (attn, eh_proj, shared expert).\n"
        " 3. Batch = (input_ids, train_mask, hidden fp16 rows) joined on id; "
        "teacher-forced chain unroll to --depth feeding true tokens and the "
        "head's own h_out (inference chain semantics, draft.c mt_draft).\n"
        " 4. Loss = sum_d w_d * CE_d(target token) over supervised anchors "
        "+ conf_weight * BCE(confidence head, accepted?) if enabled; "
        "gather supervised anchors before draft_out; chunked CE.\n"
        " 5. Eval each epoch: greedy draft vs held-out target tokens, "
        "acceptance_report() by domain/depth; keep best tokens/pass.\n"
        " 6. Merge LoRA, requantize adapted matrices to original gguf "
        "types, write export_manifest() artifact; gate on device sweep.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["mtp-lora", "dflash"], default="mtp-lora")
    ap.add_argument("--data", help="prepared train jsonl (prepare_data.py)")
    ap.add_argument("--heldout", help="prepared held-out jsonl")
    ap.add_argument("--hidden-manifest", help="NORD_DUMP_HIDDEN manifest.json")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--depth", type=int, default=4,
                    help="MTP chain unroll depth for training loss")
    ap.add_argument("--block", type=int, default=8, help="DFlash block size")
    ap.add_argument("--sup-frac", type=float, default=0.35,
                    help="supervised-token fraction (for logits estimate)")
    ap.add_argument("--n-draft", type=int, default=DIMS["n_draft"],
                    help="draft vocab size; placeholder until pack present "
                         "(= filesize(nord-draft-vocab.bin)/4)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--conf-weight", type=float, default=0.1,
                    help="confidence-head BCE weight (0 disables)")
    ap.add_argument("--out-dir", default="draft_train_out")
    ap.add_argument("--dry-run", action="store_true",
                    help="print config/VRAM/eval plan and exit (no torch)")
    ap.add_argument("--eval-predictions",
                    help="jsonl of {domain, depth_accepted:[bool..]} -> "
                         "acceptance report (pure python, no torch)")
    args = ap.parse_args(argv)
    dims = dict(DIMS, n_draft=args.n_draft)

    if args.eval_predictions:
        rows = [json.loads(l) for l in open(args.eval_predictions) if l.strip()]
        print(json.dumps(acceptance_report(rows), indent=1))
        return 0

    print(f"mode={args.mode} rank={args.rank} seq={args.seq} batch={args.batch} "
          f"depth={args.depth} block={args.block} epochs={args.epochs} lr={args.lr}")
    if args.mode == "mtp-lora":
        head = mtp_head_params(dims)
        print("MTP head params (est): " +
              ", ".join(f"{k}={v/1e6:.0f}M" for k, v in head.items()))
        train_n, per = lora_params(args.rank, dims)
        print(f"LoRA trainable: {train_n/1e6:.2f}M " +
              ", ".join(f"{k}={v/1e6:.2f}M" for k, v in per.items()))
    else:
        df = dflash_params(d=dims)
        print(f"DFlash drafter params (est): total={df['total']/1e6:.0f}M "
              f"(tied embed/head={df['embed_tied']/1e6:.0f}M)")
    print("depth loss weights:", [round(w, 3) for w in depth_weights(
        args.depth if args.mode == "mtp-lora" else args.block)])
    print("VRAM estimate for RTX 3060 12GB (estimate, not measured):")
    for k, v in vram_estimate(args.mode, args.rank, args.seq, args.batch,
                              args.sup_frac, args.depth, args.block,
                              dims).items():
        print(f"  {k}: {v:.2f} GB")
    if args.data:
        print("data:", json.dumps(validate_data(args.data,
                                                args.hidden_manifest)))
    if args.heldout:
        print("heldout:", json.dumps(validate_data(args.heldout)))
    print("export:", json.dumps(export_manifest(args.mode, args.out_dir),
                                 indent=1)[:600], "...")
    if args.dry_run:
        print("dry-run: no training performed")
        return 0
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
