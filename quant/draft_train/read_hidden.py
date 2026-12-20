#!/usr/bin/env python3
"""Reader / validator for NORD_DUMP_HIDDEN dumps (<id>.nhd + manifest.json).

Format (quant/draft_train/HIDDEN_DUMP.md): 20-byte header "NHD1" + u32 embd,
hc, n_tokens, flags (bit0 fp16 rows, bit1 top-k logits present), then
i32 token_ids[n_tokens], then fp16 hidden rows [n_tokens][hc*embd] (row i =
target residual at position i, before the head mixer), then, only if bit1,
top-k [n_tokens][8](i32 id, f32 logprob). All little-endian.

Stdlib only, so it runs on the phone host, thx, or anywhere prepare_data.py
does. As a library: HiddenDump(path).row(i) / .token_ids, validate(path),
validate_dir(dir), load_manifest(dir). As a CLI it validates files or a whole
dump directory (manifest sha256 / counts / stamps against the files) and
exits nonzero on any error:

    read_hidden.py DUMP_DIR [--vocab N] [--full] [--data train.jsonl]
    read_hidden.py conv.nhd [more.nhd ...]
    read_hidden.py --rebuild-manifest DUMP_DIR   # print entries for .nhd files
"""
import argparse
import array
import hashlib
import json
import math
import mmap
import os
import struct
import sys

MAGIC = b"NHD1"
HEADER = struct.Struct("<4sIIII")
FLAG_FP16 = 1
FLAG_TOPK = 2
TOPK = 8
KNOWN_FLAGS = FLAG_FP16 | FLAG_TOPK


class NhdError(ValueError):
    pass


def expected_size(embd, hc, n_tokens, flags):
    size = HEADER.size + 4 * n_tokens + 2 * n_tokens * hc * embd
    if flags & FLAG_TOPK:
        size += n_tokens * TOPK * 8
    return size


class HiddenDump:
    """One .nhd file, memory-mapped. Rows decode on demand."""

    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        size = os.fstat(self._f.fileno()).st_size
        if size < HEADER.size:
            raise NhdError(f"{path}: {size} bytes, shorter than the "
                           f"{HEADER.size}-byte header")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, self.embd, self.hc, self.n_tokens, self.flags = \
            HEADER.unpack_from(self._mm, 0)
        if magic != MAGIC:
            raise NhdError(f"{path}: bad magic {magic!r}, expected {MAGIC!r}")
        if self.embd <= 0 or self.hc <= 0:
            raise NhdError(f"{path}: embd={self.embd} hc={self.hc}")
        want = expected_size(self.embd, self.hc, self.n_tokens, self.flags)
        if size != want:
            raise NhdError(f"{path}: {size} bytes, header implies {want} "
                           f"(embd={self.embd} hc={self.hc} "
                           f"n_tokens={self.n_tokens} flags={self.flags})")
        self.he = self.hc * self.embd
        self.row_bytes = 2 * self.he
        toks = array.array("i")
        toks.frombytes(self._mm[HEADER.size:HEADER.size + 4 * self.n_tokens])
        if sys.byteorder == "big":
            toks.byteswap()
        self.token_ids = toks
        self._hidden_off = HEADER.size + 4 * self.n_tokens
        self._row_struct = struct.Struct(f"<{self.he}e")

    def row(self, i):
        """Hidden row i as a tuple of hc*embd floats."""
        if not 0 <= i < self.n_tokens:
            raise IndexError(i)
        return self._row_struct.unpack_from(
            self._mm, self._hidden_off + i * self.row_bytes)

    def rows(self, start=0, stop=None):
        stop = self.n_tokens if stop is None else min(stop, self.n_tokens)
        for i in range(start, stop):
            yield self.row(i)

    def topk(self, i):
        """[(token_id, logprob)] x8 at position i, or None if not dumped."""
        if not self.flags & FLAG_TOPK:
            return None
        off = self._hidden_off + self.n_tokens * self.row_bytes + i * TOPK * 8
        return [struct.unpack_from("<if", self._mm, off + k * 8)
                for k in range(TOPK)]

    def close(self):
        self._mm.close()
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_nhd(path, token_ids, rows, embd, hc):
    """Write a synthetic .nhd (tests, format experiments). rows[i] is a
    sequence of hc*embd floats for token_ids[i]."""
    token_ids = list(token_ids)
    rows = [list(r) for r in rows]
    assert len(token_ids) == len(rows), (len(token_ids), len(rows))
    for r in rows:
        assert len(r) == hc * embd, (len(r), hc * embd)
    with open(path, "wb") as f:
        f.write(HEADER.pack(MAGIC, embd, hc, len(token_ids), FLAG_FP16))
        f.write(struct.pack(f"<{len(token_ids)}i", *token_ids))
        fmt = struct.Struct(f"<{hc * embd}e")
        for r in rows:
            f.write(fmt.pack(*r))


def _sample_indices(n, sample_rows, full):
    if full or n <= sample_rows:
        return range(n)
    step = (n - 1) / (sample_rows - 1)
    return sorted({round(i * step) for i in range(sample_rows)})


def validate(path, vocab=None, sample_rows=64, full=False):
    """Validate one .nhd. Returns a report dict; report["ok"] is the verdict.
    Hidden values are checked on sampled rows unless full=True (a full scan
    is 8192 values a token -- fine for a spot check, slow for a corpus)."""
    rep = {"file": os.path.basename(path), "path": path, "ok": False,
           "errors": [], "warnings": [], "stats": {}}
    try:
        d = HiddenDump(path)
    except (NhdError, OSError) as e:
        rep["errors"].append(str(e))
        return rep
    with d:
        rep["stats"].update(embd=d.embd, hc=d.hc, n_tokens=d.n_tokens,
                            flags=d.flags, row_bytes=d.row_bytes,
                            bytes=os.path.getsize(path))
        if d.flags & ~KNOWN_FLAGS:
            rep["errors"].append(f"unknown flag bits set: {d.flags:#x}")
        if not d.flags & FLAG_FP16:
            rep["errors"].append("bit0 (fp16 rows) not set; row dtype unknown")
        if d.n_tokens == 0:
            rep["warnings"].append("zero tokens")
        bad = [t for t in d.token_ids if t < 0 or (vocab and t >= vocab)]
        if bad:
            rep["errors"].append(
                f"{len(bad)} token ids out of range (first {bad[0]}"
                + (f", vocab {vocab}" if vocab else "") + ")")
        idx = list(_sample_indices(d.n_tokens, sample_rows, full))
        n_nonfinite = n_zero_rows = count = 0
        lo, hi, total, total_sq = math.inf, -math.inf, 0.0, 0.0
        for i in idx:
            row = d.row(i)
            if not any(row):
                n_zero_rows += 1
            for v in row:
                if not math.isfinite(v):
                    n_nonfinite += 1
                    continue
                count += 1
                total += v
                total_sq += v * v
                lo = min(lo, v)
                hi = max(hi, v)
        if n_nonfinite:
            rep["errors"].append(
                f"{n_nonfinite} non-finite hidden values in "
                f"{len(idx)} sampled rows")
        if n_zero_rows:
            rep["warnings"].append(
                f"{n_zero_rows}/{len(idx)} sampled rows are all zero "
                "(uninitialized rows?)")
        if count:
            mean = total / count
            var = max(total_sq / count - mean * mean, 0.0)
            rep["stats"].update(sampled_rows=len(idx), hidden_mean=mean,
                                hidden_std=math.sqrt(var),
                                hidden_min=lo, hidden_max=hi)
        if d.flags & FLAG_TOPK:
            for i in idx:
                for tid, lp in d.topk(i):
                    if tid < 0 or (vocab and tid >= vocab) \
                            or not math.isfinite(lp) or lp > 0:
                        rep["errors"].append(
                            f"bad top-k entry at {i}: ({tid}, {lp})")
                        break
    rep["ok"] = not rep["errors"]
    return rep


def load_manifest(dir_or_file):
    """(entries, meta). Accepts the engine's object form
    {"format":..., "row_bytes":..., "entries":[...]} and a bare entry list."""
    path = dir_or_file
    if os.path.isdir(path):
        path = os.path.join(path, "manifest.json")
    with open(path) as f:
        man = json.load(f)
    if isinstance(man, list):
        return man, {}
    return man.get("entries", []), {k: v for k, v in man.items()
                                     if k != "entries"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dir(dirpath, vocab=None, sample_rows=64, full=False):
    """Validate a dump directory: manifest against files, then each file."""
    rep = {"dir": dirpath, "ok": False, "errors": [], "warnings": [],
           "files": [], "stats": {}}
    try:
        entries, meta = load_manifest(dirpath)
    except (OSError, ValueError) as e:
        rep["errors"].append(f"manifest: {e}")
        return rep
    rep["stats"]["manifest_meta"] = meta
    seen_ids, seen_files = set(), set()
    total_tokens = 0
    for e in entries:
        for field in ("id", "file", "n_tokens", "sha256"):
            if field not in e:
                rep["errors"].append(f"manifest entry missing {field}: {e}")
        if e.get("id") in seen_ids:
            rep["errors"].append(f"duplicate manifest id {e.get('id')!r}")
        seen_ids.add(e.get("id"))
        fname = e.get("file", "")
        seen_files.add(fname)
        fpath = os.path.join(dirpath, fname)
        if not os.path.isfile(fpath):
            rep["errors"].append(f"{fname}: in manifest but not on disk")
            continue
        if e.get("sha256") and sha256_file(fpath) != e["sha256"]:
            rep["errors"].append(f"{fname}: sha256 mismatch with manifest")
        frep = validate(fpath, vocab=vocab, sample_rows=sample_rows,
                        full=full)
        rep["files"].append(frep)
        if frep["stats"].get("n_tokens") != e.get("n_tokens"):
            rep["errors"].append(
                f"{fname}: manifest n_tokens={e.get('n_tokens')} but header "
                f"says {frep['stats'].get('n_tokens')}")
        for field in ("embd", "hc"):
            if field in e and frep["stats"].get(field) != e[field]:
                rep["errors"].append(
                    f"{fname}: manifest {field}={e[field]} but header says "
                    f"{frep['stats'].get(field)}")
        total_tokens += frep["stats"].get("n_tokens", 0)
    for fname in sorted(os.listdir(dirpath)):
        if fname.endswith(".nhd") and fname not in seen_files:
            rep["warnings"].append(f"{fname}: on disk but not in manifest")
        if fname.endswith(".nhd.part"):
            rep["warnings"].append(
                f"{fname}: partial dump left behind (interrupted run?)")
    shapes = {(f["stats"].get("embd"), f["stats"].get("hc"))
              for f in rep["files"]}
    if len(shapes) > 1:
        rep["warnings"].append(
            f"mixed row shapes in one directory: {sorted(shapes)} "
            "(dumps from different packs?)")
    stamps = {(e.get("model"), e.get("n_expert_used")) for e in entries}
    if len(stamps) > 1:
        rep["warnings"].append(
            f"mixed model stamps in one directory: {sorted(map(str, stamps))}")
    rep["stats"].update(conversations=len(entries),
                        total_tokens=total_tokens)
    rep["ok"] = not rep["errors"] and all(f["ok"] for f in rep["files"])
    return rep


def rebuild_entries(dirpath, domain="unknown"):
    """Manifest entries rebuilt from the .nhd files alone (crash recovery:
    the engine writes the file before the manifest). Stamps that only the
    engine knew (model, experts) come back absent, not invented."""
    entries = []
    for fname in sorted(os.listdir(dirpath)):
        if not fname.endswith(".nhd"):
            continue
        fpath = os.path.join(dirpath, fname)
        with HiddenDump(fpath) as d:
            entries.append({
                "id": fname[:-len(".nhd")], "domain": domain, "file": fname,
                "n_tokens": d.n_tokens, "sha256": sha256_file(fpath),
                "embd": d.embd, "hc": d.hc, "rebuilt": True})
    return sorted(entries, key=lambda e: e["id"])


def check_join(dirpath, data_path):
    """Check prepared training jsonl (prepare_data.py) against the dump:
    every conversation id covered, and dump tokens a prefix of input_ids
    (the dump may miss the final generated token, which was never forwarded;
    windowed records id#wN slice the same dump, only the first is checked)."""
    entries, _ = load_manifest(dirpath)
    by_id = {e["id"]: e for e in entries}
    errors, warnings, checked = [], [], 0
    with open(data_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            base, _, win = r["id"].partition("#")
            if base not in by_id:
                errors.append(f"{r['id']}: no dump for conversation {base!r}")
                continue
            if win and win not in ("w0", "w1"):
                continue
            with HiddenDump(os.path.join(dirpath, by_id[base]["file"])) as d:
                dump_toks = list(d.token_ids)
            ids = r["input_ids"]
            n = min(len(dump_toks), len(ids))
            if dump_toks[:n] != ids[:n]:
                k = next(i for i in range(n) if dump_toks[i] != ids[i])
                errors.append(
                    f"{r['id']}: token mismatch at position {k} "
                    f"(dump {dump_toks[k]}, data {ids[k]})")
            elif len(ids) > len(dump_toks) + 1:
                warnings.append(
                    f"{r['id']}: data has {len(ids)} tokens, dump "
                    f"{len(dump_toks)}; supervised targets past the dump "
                    "have no hidden rows")
            checked += 1
    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "checked": checked}


def _print_report(rep, indent=""):
    status = "OK " if rep["ok"] else "FAIL"
    name = rep.get("dir") or rep.get("file")
    stats = rep.get("stats", {})
    bits = []
    if "conversations" in stats:
        bits.append(f"{stats['conversations']} conversations, "
                    f"{stats['total_tokens']} tokens")
    if "n_tokens" in stats:
        bits.append(f"{stats['n_tokens']} tokens, embd {stats.get('embd')} "
                    f"hc {stats.get('hc')}, {stats.get('bytes', 0) / 1e6:.1f} MB")
        if "hidden_std" in stats:
            bits.append(f"hidden mean {stats['hidden_mean']:.4f} "
                        f"std {stats['hidden_std']:.4f} "
                        f"[{stats['hidden_min']:.3f}, {stats['hidden_max']:.3f}]")
    print(f"{indent}{status} {name}" + (f"  ({'; '.join(bits)})" if bits else ""))
    for w in rep.get("warnings", []):
        print(f"{indent}  warning: {w}")
    for e in rep.get("errors", []):
        print(f"{indent}  error: {e}")
    for frep in rep.get("files", []):
        _print_report(frep, indent + "  ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", help="dump directory or .nhd files")
    ap.add_argument("--vocab", type=int, help="reject token ids >= vocab")
    ap.add_argument("--sample-rows", type=int, default=64)
    ap.add_argument("--full", action="store_true",
                    help="check every hidden value, not sampled rows")
    ap.add_argument("--data", help="prepared jsonl to check the join against "
                                   "(with a single dump directory)")
    ap.add_argument("--rebuild-manifest", metavar="DIR",
                    help="print manifest entries rebuilt from DIR/*.nhd")
    ap.add_argument("--json", action="store_true", help="machine-readable report")
    args = ap.parse_args(argv)

    if args.rebuild_manifest:
        print(json.dumps(rebuild_entries(args.rebuild_manifest), indent=1))
        return 0
    if not args.paths:
        ap.error("give a dump directory or .nhd files")

    reports, ok = [], True
    for path in args.paths:
        if os.path.isdir(path):
            rep = validate_dir(path, vocab=args.vocab,
                               sample_rows=args.sample_rows, full=args.full)
            if args.data:
                join = check_join(path, args.data)
                rep["join"] = join
                rep["ok"] = rep["ok"] and join["ok"]
        else:
            rep = validate(path, vocab=args.vocab,
                           sample_rows=args.sample_rows, full=args.full)
        reports.append(rep)
        ok = ok and rep["ok"]

    if args.json:
        print(json.dumps(reports, indent=1, default=str))
    else:
        for rep in reports:
            _print_report(rep)
            join = rep.get("join")
            if join:
                print(f"  join: {'OK' if join['ok'] else 'FAIL'} "
                      f"({join['checked']} records checked)")
                for w in join["warnings"]:
                    print(f"    warning: {w}")
                for e in join["errors"]:
                    print(f"    error: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
