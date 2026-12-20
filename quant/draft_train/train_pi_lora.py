#!/usr/bin/env python3
"""Train/evaluate MTP-head LoRA on Pi-trace hidden dumps.

Data: gen_pi_traces.py jsonl (ids+mask) joined with NORD_DUMP_HIDDEN
output dir (.nhd per conversation id). Loss: depth-1 CE on supervised
anchors (draft argmax == target token is the acceptance event; CE is the
trainable surrogate), optionally depth-2 chain CE feeding the head's own
h_out with true tokens (draft.c chain semantics). Targets outside the
draft vocab are skipped for CE (the head can never draft them; they count
as automatic rejections in acceptance eval).

Eval: mtp_torch.acceptance() before/after on held-out conversations.
Export: LoRA weights npz + merged eh/attn/shared matrices npz (requantize
to gguf is a separate step; see README).
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_torch import MTPHead, acceptance, HC, E  # noqa: E402


def load_dump(dump_dir, cid):
    path = os.path.join(dump_dir, cid + ".nhd")
    with open(path, "rb") as f:
        head = f.read(20)
        magic, embd, hc, n, flags = struct.unpack("<4sIIII", head)
        assert magic == b"NHD1", path
        ids = np.fromfile(f, dtype=np.int32, count=n)
        hidden = np.fromfile(f, dtype=np.float16, count=n * hc * embd)
    return ids, hidden.reshape(n, hc, embd)


def load_convs(jsonl, dump_dir):
    convs, missing = [], []
    for line in open(jsonl, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        try:
            dids, hidden = load_dump(dump_dir, r["id"])
        except FileNotFoundError:
            missing.append(r["id"])
            continue
        assert list(dids) == r["input_ids"][:len(dids)], \
            f"{r['id']}: dump ids diverge from corpus"
        convs.append({"id": r["id"], "domain": r["domain"],
                      "ids": r["input_ids"], "mask": r["train_mask"],
                      "hidden": hidden})
    return convs, missing


def train_step(model, conv, device, depth2_weight=0.5):
    ids, mask, hid = conv["ids"], conv["mask"], conv["hidden"]
    n = min(len(ids), len(hid) + 1)
    toks = torch.tensor(ids[1:n], device=device)
    rows = torch.tensor(hid[:n - 1], device=device).float().view(-1, HC, E)
    h_out, logits, kv = model(toks, rows, pos0=1)
    # logits[i] predicts ids[i+2]; supervised where mask[i+2] and in vocab
    tgt = torch.tensor(ids[2:n + 1] if n < len(ids) else ids[2:n],
                       device=device)
    lg = logits[:len(tgt)]
    m = torch.tensor(mask[2:2 + len(tgt)], device=device, dtype=torch.bool)
    pos = model.draft_pos[tgt]
    m = m & (pos >= 0)
    if m.sum() == 0:
        return None, 0
    loss = F.cross_entropy(lg[m], pos[m])
    nsup = int(m.sum())
    if depth2_weight > 0:
        # chain: feed true token p+1 + own h_out at p, predict p+2.
        # Anchors p where mask[p+2] (depth-2 target supervised). KV from
        # prefill truncated per anchor is expensive; use full KV with
        # causal mask by position -- positions > p in cache would leak,
        # so run anchors in one block with pos0 and rely on mask only if
        # anchors are consecutive. Instead: sample up to 16 anchors.
        anchors = [p for p in range(1, n - 2) if mask[p + 2]
                   and model.draft_pos[ids[p + 2]] >= 0]
        if anchors:
            rng = np.random.default_rng()
            anchors = list(rng.choice(anchors, size=min(16, len(anchors)),
                                       replace=False))
            l2 = 0.0
            for p in anchors:
                _, lg2, _ = model(
                    torch.tensor([ids[p + 1]], device=device),
                    h_out[p - 1:p].detach(), pos0=p + 1,
                    kv=(kv[0][:p + 1].detach(), kv[1][:p + 1].detach()))
                l2 = l2 + F.cross_entropy(
                    lg2, model.draft_pos[torch.tensor([ids[p + 2]],
                                                       device=device)])
            loss = loss + depth2_weight * l2 / len(anchors)
    return loss, nsup


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mtp", required=True, help="nord-mtp-h4s300.gguf")
    ap.add_argument("--aux", required=True, help="mtp_aux.npz (extract_aux)")
    ap.add_argument("--train", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--depth2-weight", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--out", default="pi_lora_out.npz")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args(argv)
    device = args.device
    print(f"device {device}, torch {torch.__version__}", flush=True)
    train_convs, miss = load_convs(args.train, args.dump_dir)
    held_convs, miss_h = load_convs(args.heldout, args.dump_dir)
    print(f"train convs {len(train_convs)} (missing dump {len(miss)}), "
          f"heldout {len(held_convs)} (missing {len(miss_h)})", flush=True)
    if not held_convs:
        raise SystemExit("no held-out dumps; cannot eval")
    model = MTPHead(args.mtp, args.aux, rank=args.rank).to(device)
    base = acceptance(model, held_convs, device)
    print("baseline heldout:", json.dumps(base), flush=True)
    if args.eval_only:
        return 0
    if not train_convs:
        raise SystemExit("no train dumps")
    params = [p for n, p in model.named_parameters() if "lora" in n]
    print(f"LoRA params {sum(p.numel() for p in params)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    for epoch in range(args.epochs):
        model.train()
        t0, tot, nsup = time.time(), 0.0, 0
        order = np.random.default_rng(epoch).permutation(len(train_convs))
        for i in order:
            loss, ns = train_step(model, train_convs[i], device,
                                  args.depth2_weight)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss) * ns
            nsup += ns
        ev = acceptance(model, held_convs, device)
        print(f"epoch {epoch}: loss {tot/max(nsup,1):.4f} sup {nsup} "
              f"{time.time()-t0:.0f}s heldout {json.dumps(ev)}", flush=True)
    out = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_a"):
            out[name + ".lora_a"] = mod.lora_a.detach().cpu().numpy()
            out[name + ".lora_b"] = mod.lora_b.detach().cpu().numpy()
            out[name + ".merged"] = mod.merged().detach().cpu().numpy()
    out["baseline_json"] = np.array(json.dumps(base))
    np.savez(args.out, **out)
    print(f"saved {args.out}: {sorted(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
