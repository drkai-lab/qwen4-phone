#!/usr/bin/env python3
"""Host tests for quant/draft_train (prepare_data + train scaffolding).
Synthetic inputs only; no GPU, pack, torch, or device numbers claimed."""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "quant", "draft_train"))
import prepare_data as pd  # noqa: E402
import train_mtp_lora as tr  # noqa: E402


class Args:
    train_roles = "assistant"
    tokenizer = "none"
    tokenizer_cmd = None
    max_len = 1024
    overlap = 128
    min_train = 1
    heldout_frac = 0.0


def test_masking_messages():
    rec = {"id": "a", "domain": "ja", "messages": [
        {"role": "system", "token_ids": [1, 2]},
        {"role": "user", "token_ids": [3, 4, 5]},
        {"role": "assistant", "token_ids": [6, 7, 8, 9]},
        {"role": "user", "token_ids": [10]},
        {"role": "assistant", "token_ids": [11, 12]}]}
    ids, mask = pd.record_to_sequence(rec, Args())
    assert ids == list(range(1, 13)), ids
    assert mask == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1], mask
    print("masking messages OK")


def test_masking_spans_and_premasked():
    rec = {"id": "b", "token_ids": list(range(10)),
           "spans": [{"role": "assistant", "start": 4, "end": 7},
                     {"role": "user", "start": 0, "end": 4}]}
    ids, mask = pd.record_to_sequence(rec, Args())
    assert mask == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0], mask
    rec2 = {"id": "c", "token_ids": [5, 6, 7], "train_mask": [0, 1, 1]}
    assert pd.record_to_sequence(rec2, Args())[1] == [0, 1, 1]
    try:
        pd.record_to_sequence({"id": "d", "token_ids": [1],
                               "train_mask": [0, 1]}, Args())
        raise AssertionError("length mismatch not caught")
    except ValueError:
        pass
    print("masking spans OK")


def test_windowing_overlap_no_double_loss():
    ids = list(range(100))
    mask = [1] * 100
    ws = list(pd.windows(ids, mask, max_len=40, overlap=10))
    assert [len(w[0]) for w in ws] == [40, 40, 40], ws
    # supervised tokens across windows: first window 40, later windows lose
    # the 10-token overlap prefix each -> no token supervised twice
    assert [sum(w[1]) for w in ws] == [40, 30, 30], [sum(w[1]) for w in ws]
    assert ws[1][0][:10] == ids[30:40] and ws[1][1][:10] == [0] * 10
    print("windowing OK")


def test_convert_heldout_deterministic_and_min_train():
    args = Args()
    args.min_train = 4
    args.heldout_frac = 0.5
    recs = [{"id": f"r{i}", "domain": "code", "messages": [
        {"role": "user", "token_ids": [1, 2]},
        {"role": "assistant", "token_ids": [3, 4, 5, 6, 7]}]}
        for i in range(40)]
    recs.append({"id": "tiny", "messages": [
        {"role": "assistant", "token_ids": [1, 2]}]})  # below min_train
    out1 = list(pd.convert(recs, args))
    out2 = list(pd.convert(recs, args))
    assert out1 == out2, "heldout split not deterministic"
    assert all(o["id"] != "tiny" for _, o in out1)
    splits = {s for s, _ in out1}
    assert splits == {"train", "heldout"}, splits
    for _, o in out1:
        assert o["n_train"] == sum(o["train_mask"]) == 5
    print("convert/heldout OK", len(out1))


def test_byte_tokenizer_smoke():
    args = Args()
    args.tokenizer = "byte"
    rec = {"id": "e", "messages": [{"role": "user", "content": "ab"},
                                   {"role": "assistant", "content": "cd"}]}
    ids, mask = pd.record_to_sequence(rec, args)
    assert ids == [97, 98, 99, 100] and mask == [0, 0, 1, 1], (ids, mask)
    print("byte tokenizer OK")


def test_cli_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "in.jsonl")
        with open(inp, "w") as f:
            for i in range(6):
                f.write(json.dumps({"id": f"c{i}", "domain": "chat",
                                    "messages": [
                                        {"role": "user",
                                         "token_ids": [1, 2, 3]},
                                        {"role": "assistant",
                                         "token_ids": list(range(10, 30))}]})
                        + "\n")
        out, ho = os.path.join(d, "train.jsonl"), os.path.join(d, "ho.jsonl")
        r = subprocess.run([sys.executable,
                            os.path.join(ROOT, "quant/draft_train/prepare_data.py"),
                            inp, "--out", out, "--heldout-out", ho,
                            "--heldout-frac", "0.34", "--min-train", "8"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rows = [json.loads(l) for l in open(out)] + \
               [json.loads(l) for l in open(ho)]
        assert len(rows) == 6 and all(r_["n_train"] == 20 for r_ in rows)
        stats = tr.validate_data(out)
        assert stats["supervised"] == 20 * stats["seqs"], stats
    print("cli end-to-end OK")


def test_train_scaffolding():
    # VRAM: LoRA route must fit 12GB with room; estimates, not measurements
    v = tr.vram_estimate("mtp-lora", rank=16, seq=1024, batch=4,
                         sup_frac=0.35, depth=4, block=8)
    assert 0 < v["TOTAL"] < 10, v
    v2 = tr.vram_estimate("mtp-lora", rank=64, seq=2048, batch=8,
                          sup_frac=0.35, depth=4, block=8)
    assert v2["TOTAL"] > v["TOTAL"]
    train_n, per = tr.lora_params(16)
    assert 1e5 < train_n < 20e6, per
    assert abs(sum(tr.depth_weights(4)) - 1) < 1e-9
    # acceptance: perfect depth-1..2 then dead -> tokens/pass = 1+1+1 = 3
    rep = tr.acceptance_report(
        [{"domain": "ja", "depth_accepted": [True, True, False]}] * 10 +
        [{"domain": "code", "depth_accepted": [False]}] * 10)
    assert abs(rep["ja"]["tokens_per_pass"] - 3.0) < 1e-9, rep
    assert abs(rep["code"]["tokens_per_pass"] - 1.0) < 1e-9, rep
    man = tr.export_manifest("mtp-lora", "x")
    assert "blk.40.nextn.eh_proj.weight" in man["tensors"]
    assert man["engine_changes"].startswith("none")
    # dry-run CLI without torch/pack
    r = subprocess.run([sys.executable,
                        os.path.join(ROOT, "quant/draft_train/train_mtp_lora.py"),
                        "--dry-run"], capture_output=True, text=True)
    assert r.returncode == 0 and "VRAM estimate" in r.stdout, r.stdout + r.stderr
    r = subprocess.run([sys.executable,
                        os.path.join(ROOT, "quant/draft_train/train_mtp_lora.py"),
                        "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--mode" in r.stdout
    print("train scaffolding OK", {k: round(x, 2) for k, x in v.items()})


if __name__ == "__main__":
    test_masking_messages()
    test_masking_spans_and_premasked()
    test_windowing_overlap_no_double_loss()
    test_convert_heldout_deterministic_and_min_train()
    test_byte_tokenizer_smoke()
    test_cli_end_to_end()
    test_train_scaffolding()
    print("ALL PASS")
