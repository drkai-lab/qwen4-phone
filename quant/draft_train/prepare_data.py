#!/usr/bin/env python3
"""Convert chat logs / token-id jsonl into drafter-training sequences.

The drafter (MTP head or DFlash-style block head) is trained to predict the
*target model's* next tokens, so a training record is just a token sequence
plus a mask saying which positions are supervised targets. Hidden states are
NOT produced here: they come from a separate target forward dump
(NORD_DUMP_HIDDEN, see README.md) joined on `id` + position. Keeping the two
apart means re-tokenizing or re-masking never invalidates a hidden dump, and
a hidden dump can be re-joined after the mask policy changes.

Input jsonl, one conversation per line, any of:

  {"id": "...", "domain": "ja|code|chat|...",
   "messages": [{"role": "system|user|assistant", "token_ids": [..]}, ...]}
  {"id": "...", "domain": "...", "token_ids": [..],
   "spans": [{"role": "assistant", "start": 10, "end": 42}, ...]}   # end excl.
  {"id": "...", "domain": "...",
   "messages": [{"role": "user", "content": "..."}, ...]}            # text

Text input needs a tokenizer. There is no model tokenizer in this repo (the
vocab lives in the pack's vocab-qwen4.gguf), so text mode requires
--tokenizer-cmd, a command that reads UTF-8 text on stdin and writes
whitespace-separated token ids on stdout, OR --tokenizer byte, a smoke-test
fallback whose ids are UTF-8 bytes and are NOT model tokens. Byte mode exists
so the pipeline can be exercised end to end without the pack; never train on
its output.

Output jsonl, one sequence per line:

  {"id": str, "domain": str, "input_ids": [int, ...],
   "train_mask": [0|1, ...],   # train_mask[i]=1: token i is a supervised
                                # target (predicted from anchor i-1 at depth 1)
   "n_train": int}

Mask policy: assistant tokens are supervised; system/user tokens are context
only (the drafter must still *run* over them for its KV, it just gets no loss
there). --train-roles overrides. Sequences longer than --max-len are split
into non-overlapping windows of --max-len with --overlap context tokens
carried into the next window as unsupervised prefix, so a supervised token
never loses all of its left context at a seam. Windows with fewer than
--min-train supervised tokens are dropped. Splitting is deterministic:
--heldout-frac of conversations (hashed by id, so reruns agree) go to the
held-out file instead of the train file.

On-policy note: for acceptance, the best targets are the target model's own
greedy continuations, not human text (acceptance = draft argmax equals
target argmax). Feed this script target-generated conversations (assistant
token_ids = what the engine actually emitted, e.g. from GENIDS) whenever
possible; human logs are the cold-start substitute. See README.md.
"""
import argparse
import hashlib
import json
import shlex
import subprocess
import sys


def tokenize_text(text, mode, cmd):
    if mode == "byte":
        return list(text.encode("utf-8"))
    if mode == "cmd":
        r = subprocess.run(shlex.split(cmd), input=text.encode("utf-8"),
                           capture_output=True, check=True)
        return [int(x) for x in r.stdout.decode().split()]
    raise ValueError("text input requires --tokenizer byte or --tokenizer-cmd")


def record_to_sequence(rec, args):
    """Return (input_ids, train_mask) for one input record."""
    train_roles = set(args.train_roles.split(","))
    ids, mask = [], []
    if "messages" in rec:
        for msg in rec["messages"]:
            role = msg.get("role", "user")
            if "token_ids" in msg:
                toks = [int(t) for t in msg["token_ids"]]
            elif "content" in msg:
                toks = tokenize_text(msg["content"], args.tokenizer,
                                     args.tokenizer_cmd)
            else:
                raise ValueError(f"message with neither token_ids nor content: {msg!r}")
            ids.extend(toks)
            mask.extend([1 if role in train_roles else 0] * len(toks))
    elif "token_ids" in rec:
        ids = [int(t) for t in rec["token_ids"]]
        mask = [0] * len(ids)
        for span in rec.get("spans", []):
            if span.get("role", "assistant") in train_roles:
                for i in range(max(0, span["start"]), min(len(ids), span["end"])):
                    mask[i] = 1
        if "train_mask" in rec:  # already masked: trust it, check the shape
            m = [1 if x else 0 for x in rec["train_mask"]]
            if len(m) != len(ids):
                raise ValueError("train_mask length != token_ids length")
            mask = m
    else:
        raise ValueError(f"record {rec.get('id')!r} has neither messages nor token_ids")
    if any(t < 0 for t in ids):
        raise ValueError(f"record {rec.get('id')!r} has negative token id")
    return ids, mask


def windows(ids, mask, max_len, overlap):
    """Yield (ids, mask) windows; overlap tokens repeat as unsupervised prefix."""
    if max_len <= 0 or len(ids) <= max_len:
        yield ids, mask
        return
    if not 0 <= overlap < max_len:
        raise ValueError("--overlap must be in [0, --max-len)")
    step = max_len - overlap
    for start in range(0, len(ids), step):
        w_ids = ids[start:start + max_len]
        w_mask = list(mask[start:start + max_len])
        if start > 0:
            for i in range(min(overlap, len(w_mask))):
                w_mask[i] = 0  # carried context: context only, no double loss
        yield w_ids, w_mask
        if start + max_len >= len(ids):
            break


def is_heldout(rec_id, frac):
    if frac <= 0:
        return False
    h = int(hashlib.sha256(str(rec_id).encode()).hexdigest()[:8], 16)
    return (h % 10000) < frac * 10000


def convert(records, args):
    """Yield (split, out_record); split is 'train' or 'heldout'."""
    for idx, rec in enumerate(records):
        rec_id = rec.get("id", f"rec{idx}")
        domain = rec.get("domain", "chat")
        ids, mask = record_to_sequence(rec, args)
        split = "heldout" if is_heldout(rec_id, args.heldout_frac) else "train"
        for w, (w_ids, w_mask) in enumerate(
                windows(ids, mask, args.max_len, args.overlap)):
            n_train = sum(w_mask)
            if n_train < args.min_train or len(w_ids) < 2:
                continue
            yield split, {
                "id": rec_id if w == 0 else f"{rec_id}#w{w}",
                "domain": domain,
                "input_ids": w_ids,
                "train_mask": w_mask,
                "n_train": n_train,
            }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="input jsonl ('-' for stdin)")
    ap.add_argument("--out", required=True, help="train output jsonl")
    ap.add_argument("--heldout-out", help="held-out output jsonl "
                    "(required if --heldout-frac > 0)")
    ap.add_argument("--heldout-frac", type=float, default=0.0)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--min-train", type=int, default=8,
                    help="drop windows with fewer supervised tokens")
    ap.add_argument("--train-roles", default="assistant")
    ap.add_argument("--tokenizer", choices=["none", "byte"], default="none",
                    help="byte = UTF-8 byte ids, smoke test only, NOT model tokens")
    ap.add_argument("--tokenizer-cmd",
                    help="command: text on stdin -> token ids on stdout")
    args = ap.parse_args(argv)
    if args.tokenizer_cmd:
        args.tokenizer = "cmd"
    if args.heldout_frac > 0 and not args.heldout_out:
        ap.error("--heldout-frac > 0 requires --heldout-out")

    src = sys.stdin if args.input == "-" else open(args.input)
    records = [json.loads(line) for line in src if line.strip()]
    if args.tokenizer == "byte":
        print("WARNING: byte tokenizer: ids are UTF-8 bytes, not model "
              "tokens; smoke test only", file=sys.stderr)

    stats = {}
    outs = {"train": open(args.out, "w")}
    if args.heldout_out:
        outs["heldout"] = open(args.heldout_out, "w")
    try:
        for split, out in convert(records, args):
            outs[split].write(json.dumps(out, ensure_ascii=False) + "\n")
            s = stats.setdefault((split, out["domain"]), [0, 0, 0])
            s[0] += 1
            s[1] += len(out["input_ids"])
            s[2] += out["n_train"]
    finally:
        for f in outs.values():
            f.close()
    for (split, domain), (n, toks, train) in sorted(stats.items()):
        print(f"{split} domain={domain} seqs={n} tokens={toks} "
              f"supervised={train} ({train / max(toks,1):.1%})")
    if not stats:
        print("no sequences written (check --min-train / mask policy)",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
