#!/usr/bin/env python3
"""Host tests for NORD_DUMP_HIDDEN: quant/draft_train/read_hidden.py plus the
engine module engine/nord/dump_hidden.c compiled into a small harness.
Synthetic shapes only (embd 8, hc 2); no pack, GPU, or device numbers."""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "quant", "draft_train"))
import read_hidden as rh  # noqa: E402
import train_mtp_lora as tr  # noqa: E402

EMBD, HC, HE = 8, 2, 16


def synth_rows(n, base=0.0):
    return [[base + i + j / 16.0 - 0.5 for j in range(HE)] for i in range(n)]


def test_write_read_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.nhd")
        toks = [10, 20, 30, 40]
        rows = synth_rows(4)
        rh.write_nhd(p, toks, rows, EMBD, HC)
        assert os.path.getsize(p) == 20 + 4 * 4 + 2 * 4 * HE
        with rh.HiddenDump(p) as dump:
            assert (dump.embd, dump.hc, dump.n_tokens, dump.flags) == \
                (EMBD, HC, 4, rh.FLAG_FP16)
            assert list(dump.token_ids) == toks
            assert dump.topk(0) is None
            for i in range(4):
                got = dump.row(i)
                assert len(got) == HE
                for g, want in zip(got, rows[i]):
                    assert abs(g - want) < 0.01, (i, g, want)  # fp16 rounding
        rep = rh.validate(p, vocab=1000)
        assert rep["ok"], rep
        assert rep["stats"]["row_bytes"] == 2 * HE
    print("write/read roundtrip OK")


def test_validator_rejects():
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, "good.nhd")
        rh.write_nhd(good, [1, 2], synth_rows(2), EMBD, HC)
        raw = open(good, "rb").read()

        def variant(name, data):
            p = os.path.join(d, name)
            open(p, "wb").write(data)
            return rh.validate(p)

        assert not variant("trunc.nhd", raw[:-4])["ok"]
        assert not variant("extra.nhd", raw + b"\0\0")["ok"]
        assert not variant("magic.nhd", b"XXXX" + raw[4:])["ok"]
        # unknown flag bit
        bad = bytearray(raw)
        struct.pack_into("<I", bad, 16, rh.FLAG_FP16 | 0x40)
        assert not variant("flags.nhd", bytes(bad))["ok"]
        # NaN hidden value
        rows = synth_rows(2)
        rows[1][3] = float("nan")
        p = os.path.join(d, "nan.nhd")
        rh.write_nhd(p, [1, 2], rows, EMBD, HC)
        assert not rh.validate(p)["ok"]
        # token id past vocab
        assert not rh.validate(good, vocab=2)["ok"]
        assert rh.validate(good, vocab=3)["ok"]
        # all-zero rows warn but pass
        p = os.path.join(d, "zero.nhd")
        rh.write_nhd(p, [1], [[0.0] * HE], EMBD, HC)
        rep = rh.validate(p)
        assert rep["ok"] and rep["warnings"], rep
    print("validator rejects OK")


HARNESS = r"""
#include "dump_hidden.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
const char *nord_experts_path, *nord_dense_path;   // normally model.c
static void obs(int pos0, int n, int tok0, float base) {
    int toks[8]; float h[8 * 16];
    for (int i = 0; i < n; i++) {
        toks[i] = tok0 + i;
        for (int j = 0; j < 16; j++) h[i * 16 + j] = base + i + j / 16.0f - 0.5f;
    }
    nord_dump_observe(toks, h, pos0, n);
}
int main(int argc, char **argv) {
    Model m; memset(&m, 0, sizeof m);
    m.n_embd = 8; m.hc = 2; m.n_layer = 40; m.n_expert_used = 8; m.n_vocab = 1000;
    if (nord_dump_precheck()) return 2;
    if (nord_dump_init(&m, "/pack/nord-model.gguf", 4096)) return 3;
    if (!strcmp(argv[1], "off")) {
        if (nord_dump_on) return 4;
        nord_dump_begin(); obs(0, 2, 10, 0); nord_dump_end();
        return 0;
    }
    if (!nord_dump_on) return 5;
    if (!strcmp(argv[1], "two")) {
        nord_dump_begin(); obs(0, 3, 10, 0); obs(3, 2, 13, 3); nord_dump_end();
        nord_dump_begin(); obs(0, 2, 50, 10); nord_dump_end();
    } else if (!strcmp(argv[1], "gap")) {
        nord_dump_begin(); obs(0, 2, 10, 0); obs(5, 1, 15, 5); nord_dump_end();
        nord_dump_begin(); obs(0, 1, 77, 20); nord_dump_end();
    }
    return 0;
}
"""


def build_harness(d):
    src = os.path.join(d, "harness.c")
    exe = os.path.join(d, "harness")
    open(src, "w").write(HARNESS)
    nord = os.path.join(ROOT, "engine", "nord")
    r = subprocess.run(
        ["gcc", "-O2", "-Wall", "-Wextra", "-I", nord, src,
         os.path.join(nord, "dump_hidden.c"),
         os.path.join(nord, "quant.c"), "-lm", "-o", exe],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return exe


def run_harness(exe, mode, dump_dir=None, extra_env=None):
    env = dict(os.environ)
    env.pop("NORD_DUMP_HIDDEN", None)
    if dump_dir:
        env["NORD_DUMP_HIDDEN"] = dump_dir
    env.update(extra_env or {})
    return subprocess.run([exe, mode], capture_output=True, text=True, env=env)


def test_engine_module():
    with tempfile.TemporaryDirectory() as d:
        exe = build_harness(d)
        dump_dir = os.path.join(d, "dump")
        env = {"NORD_DUMP_ID": "chat", "NORD_DUMP_DOMAIN": "ja"}

        # off: no directory, no files, no behaviour
        r = run_harness(exe, "off")
        assert r.returncode == 0, r.stderr
        assert not os.path.exists(dump_dir)

        # two conversations in one process
        r = run_harness(exe, "two", dump_dir, env)
        assert r.returncode == 0, r.stderr
        assert sorted(os.listdir(dump_dir)) == \
            ["chat-1.nhd", "chat.nhd", "manifest.json"], os.listdir(dump_dir)
        rep = rh.validate_dir(dump_dir, vocab=1000, full=True)
        assert rep["ok"], rep
        assert rep["stats"]["conversations"] == 2
        assert rep["stats"]["total_tokens"] == 7
        entries, meta = rh.load_manifest(dump_dir)
        assert meta["row_bytes"] == 2 * HE and meta["embd"] == EMBD
        e0 = entries[0]
        assert e0["id"] == "chat" and e0["domain"] == "ja"
        assert e0["n_tokens"] == 5 and e0["model"] == "nord-model.gguf"
        assert e0["n_expert_used"] == 8 and e0["ctx"] == 4096
        assert e0["sha256"] == hashlib.sha256(
            open(os.path.join(dump_dir, "chat.nhd"), "rb").read()).hexdigest()
        with rh.HiddenDump(os.path.join(dump_dir, "chat.nhd")) as dump:
            assert list(dump.token_ids) == [10, 11, 12, 13, 14]
            for i, want_row in enumerate(synth_rows(5)):
                for g, want in zip(dump.row(i), want_row):
                    assert abs(g - want) < 0.01, (i, g, want)

        # second process, same directory and base id: nothing overwritten,
        # manifest merged
        r = run_harness(exe, "two", dump_dir, env)
        assert r.returncode == 0, r.stderr
        entries, _ = rh.load_manifest(dump_dir)
        assert [e["id"] for e in entries] == \
            ["chat", "chat-1", "chat-2", "chat-3"], entries
        assert rh.validate_dir(dump_dir, vocab=1000)["ok"]

        # gap in positions: that conversation is discarded, the next is fine
        gap_dir = os.path.join(d, "gap")
        r = run_harness(exe, "gap", gap_dir, env)
        assert r.returncode == 0, r.stderr
        assert "non-contiguous" in r.stderr, r.stderr
        entries, _ = rh.load_manifest(gap_dir)
        assert len(entries) == 1 and entries[0]["n_tokens"] == 1, entries
        assert rh.validate_dir(gap_dir)["ok"]
        assert not [f for f in os.listdir(gap_dir) if f.endswith(".part")]

        # unrecognized manifest: fail fast, leave the file untouched
        bad_dir = os.path.join(d, "bad")
        os.makedirs(bad_dir)
        open(os.path.join(bad_dir, "manifest.json"), "w").write("not json\n")
        r = run_harness(exe, "two", bad_dir, env)
        assert r.returncode != 0, r.stdout + r.stderr
        assert open(os.path.join(bad_dir, "manifest.json")).read() == "not json\n"
    print("engine module OK")


def test_join_and_trainer_contract():
    with tempfile.TemporaryDirectory() as d:
        exe = build_harness(d)
        dump_dir = os.path.join(d, "dump")
        r = run_harness(exe, "two", dump_dir,
                        {"NORD_DUMP_ID": "chat", "NORD_DUMP_DOMAIN": "ja"})
        assert r.returncode == 0, r.stderr

        # prepared data: dump tokens + the final generated token (no row)
        data = os.path.join(d, "train.jsonl")
        with open(data, "w") as f:
            f.write(json.dumps({"id": "chat", "domain": "ja",
                                "input_ids": [10, 11, 12, 13, 14, 15],
                                "train_mask": [0, 0, 1, 1, 1, 1],
                                "n_train": 4}) + "\n")
        join = rh.check_join(dump_dir, data)
        assert join["ok"] and join["checked"] == 1, join

        # trainer scaffold reads the same manifest
        stats = tr.validate_data(data, os.path.join(dump_dir, "manifest.json"))
        assert stats["hidden_covered"] == 1 and stats["hidden_missing"] == 0
        assert stats["hidden_row_bytes"] == 2 * HE, stats

        # token mismatch is caught
        with open(data, "w") as f:
            f.write(json.dumps({"id": "chat", "domain": "ja",
                                "input_ids": [10, 11, 99],
                                "train_mask": [0, 1, 1], "n_train": 2}) + "\n")
        assert not rh.check_join(dump_dir, data)["ok"]

        # rebuild-from-files agrees with the engine manifest on ids/sha
        rebuilt = rh.rebuild_entries(dump_dir)
        entries, _ = rh.load_manifest(dump_dir)
        assert [(e["id"], e["sha256"]) for e in rebuilt] == \
            [(e["id"], e["sha256"]) for e in entries]

        # CLI: directory validates, corruption fails
        cli = os.path.join(ROOT, "quant", "draft_train", "read_hidden.py")
        r = subprocess.run([sys.executable, cli, dump_dir, "--vocab", "1000"],
                           capture_output=True, text=True)
        assert r.returncode == 0 and "OK" in r.stdout, r.stdout + r.stderr
        with open(os.path.join(dump_dir, "chat.nhd"), "ab") as f:
            f.write(b"\0")
        r = subprocess.run([sys.executable, cli, dump_dir],
                           capture_output=True, text=True)
        assert r.returncode == 1, r.stdout + r.stderr
    print("join + trainer contract OK")


if __name__ == "__main__":
    test_write_read_roundtrip()
    test_validator_rejects()
    test_engine_module()
    test_join_and_trainer_contract()
    print("ALL PASS")
