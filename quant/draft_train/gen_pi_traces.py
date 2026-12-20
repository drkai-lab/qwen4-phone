#!/usr/bin/env python3
"""Generate a synthetic Pi-style tool-use trace corpus for drafter training.

Pi (pi.dev) talks to nordchat over the OpenAI shape; nordchat renders that
into the Qwen4 chat template (engine/chat/nordchat.c build_prompt/tools_text/
render_calls). This generator produces conversations in exactly that rendered
form -- system turn with the Pi tool schemas, user task (Japanese/English),
assistant turns mixing short prose with <tool_call> XML for read/write/edit/
bash, tool results, final answer -- and tokenizes them with the pack's own
vocab (vocab-qwen4.gguf tokenizer metadata, BPE ported from nordchat.c).

Output jsonl, one conversation per line:
  {"id", "domain": "pi-ja|pi-en|pi-code", "input_ids", "train_mask",
   "n_train", "text"}   (text only with --keep-text)
train_mask=1 on assistant tokens (prose + tool calls + closing im_end),
0 elsewhere, matching prepare_data.py's contract. Held-out split is by id
hash (--heldout-frac), same scheme as prepare_data.py.

These traces are synthetic and off-policy: they teach the drafter the Pi
surface (tool XML, file paths, code, Japanese task phrasing), not the
target's own greedy continuations. README.md's on-policy warning applies;
mix with engine-generated continuations when they exist.

Sizing: hidden dump costs 16,388 B/token and, on thx's scalar x86 build,
roughly 0.6-3 tok/s depending on RAM/page-cache (measure, don't trust).
Default corpus is ~48 conversations; --count scales it. Token budget is
printed at the end; size the tranche to the dump window you actually have.
"""
import argparse
import hashlib
import json
import random
import struct
import sys

IM_START, IM_END, NL = 248045, 248046, 198
THINK, THINK_END, T271 = 248068, 248069, 271
TOOL_CALL, TOOL_CALL_END = 248058, 248059
SPECIALS = [("<tool_call>", TOOL_CALL), ("</tool_call>", TOOL_CALL_END),
            ("<think>", THINK), ("</think>", THINK_END)]

# ---------------------------------------------------------------- tokenizer
# Port of nordchat.c encode()/bpe_piece() (qwen35 regex approximation,
# ignore_merges byte-level BPE). Vocab/merges come from the gguf metadata.

def load_gguf_tokenizer(path):
    d = open(path, "rb").read()
    magic, ver, nt, nkv = struct.unpack_from("<IIQQ", d, 0)
    assert magic == 0x46554747, "not a gguf file"
    off = 24

    def s(off):
        n, = struct.unpack_from("<Q", d, off)
        return d[off + 8:off + 8 + n].decode("utf-8", "replace"), off + 8 + n

    types = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    kv = {}
    for _ in range(nkv):
        k, off = s(off)
        t, = struct.unpack_from("<I", d, off)
        off += 4
        if t == 8:
            v, off = s(off)
            kv[k] = v
        elif t == 9:
            et, n = struct.unpack_from("<IQ", d, off)
            off += 12
            if et == 8:
                arr = []
                for _ in range(n):
                    v, off = s(off)
                    arr.append(v)
                kv[k] = arr
            else:
                off += types[et] * n
        else:
            off += types[t]
    return kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.merges"]


class Tokenizer:
    def __init__(self, vocab_path):
        toks, merges = load_gguf_tokenizer(vocab_path)
        self.vocab = {t: i for i, t in enumerate(toks)}
        self.ranks = {}
        for r, m in enumerate(merges):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = r
        self.b2u = {}
        n = 0
        for b in range(256):
            if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
                cp = b
            else:
                cp = 256 + n
                n += 1
            self.b2u[b] = chr(cp)
        self.cache = {}

    def _bpe(self, piece):
        hit = self.cache.get(piece)
        if hit is not None:
            return hit
        w = "".join(self.b2u[b] for b in piece.encode("utf-8"))
        if w in self.vocab:
            out = [self.vocab[w]]
            self.cache[piece] = out
            return out
        syms = list(w)
        while len(syms) > 1:
            best, br = -1, 1 << 30
            for i in range(len(syms) - 1):
                r = self.ranks.get((syms[i], syms[i + 1]))
                if r is not None and r < br:
                    best, br = i, r
            if best < 0:
                break
            syms[best:best + 2] = [syms[best] + syms[best + 1]]
        out = [self.vocab[s] for s in syms if s in self.vocab]
        self.cache[piece] = out
        return out

    @staticmethod
    def _is_sp(c):
        return c in " \t\n\r\x0b\x0c\x85\xa0\u1680\u2028\u2029\u202f\u205f\u3000" \
            or "\u2000" <= c <= "\u200a"

    @staticmethod
    def _is_n(c):
        return c.isdigit() and ord(c) < 0x10000 and c in \
            "0123456789０１２３４５６７８９" or ("٠" <= c <= "٩")

    @staticmethod
    def _is_l(c):
        if ord(c) < 128:
            return c.isalpha()
        return not Tokenizer._is_sp(c) and not Tokenizer._is_n(c) \
            and not (0x80 <= ord(c) <= 0xBF or 0x2000 <= ord(c) <= 0x2BFF
                     or 0x3000 <= ord(c) <= 0x303F or 0xFE30 <= ord(c) <= 0xFE4F
                     or 0xFF00 <= ord(c) <= 0xFF65 or ord(c) >= 0x1F000)

    def encode(self, text):
        """Plain text -> ids (never emits control tokens), nordchat rules."""
        out, i, m = [], 0, len(text)
        while i < m:
            c, e = text[i], i
            if c == "'" and i + 1 < m:
                a = text[i + 1].lower()
                b = text[i + 2].lower() if i + 2 < m else ""
                if a in "stmd":
                    e = i + 2
                elif (a == "r" and b == "e") or (a == "v" and b == "e") \
                        or (a == "l" and b == "l"):
                    e = i + 3
            if e == i and self._is_l(c):
                e = i + 1
                while e < m and self._is_l(text[e]):
                    e += 1
            elif e == i and c not in "\n\r" and not self._is_n(c) \
                    and i + 1 < m and self._is_l(text[i + 1]):
                e = i + 2
                while e < m and self._is_l(text[e]):
                    e += 1
            if e == i and self._is_n(c):
                e = i + 1
            if e == i:
                j = i + (c == " ")
                k = j
                while k < m and not self._is_sp(text[k]) \
                        and not self._is_l(text[k]) and not self._is_n(text[k]):
                    k += 1
                if k > j:
                    while k < m and text[k] in "\n\r":
                        k += 1
                    e = k
            if e == i and self._is_sp(c):
                r = i
                while r < m and self._is_sp(text[r]):
                    r += 1
                lastnl = max([k for k in range(i, r) if text[k] in "\n\r"],
                             default=-1)
                if lastnl >= 0:
                    e = lastnl + 1
                elif r == m or r - i == 1:
                    e = r
                else:
                    e = r - 1
            if e == i:
                e = i + 1
            out.extend(self._bpe(text[i:e]))
            i = e
        return out

    def push_text(self, text):
        """nordchat push_text: special-token strings become single ids."""
        out = []
        while text:
            best, bi = None, None
            for t, tid in SPECIALS:
                f = text.find(t)
                if f >= 0 and (best is None or f < best):
                    best, bi = f, (t, tid)
            if best is None:
                out.extend(self.encode(text))
                break
            if best > 0:
                out.extend(self.encode(text[:best]))
            out.append(bi[1])
            text = text[best + len(bi[0]):]
        return out

# ---------------------------------------------------------------- Pi surface

TOOLS = [
    {"type": "function", "function": {
        "name": "read", "description": "Read the contents of a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path to the file to read"},
            "offset": {"type": "number", "description": "Line number to start reading from"},
            "limit": {"type": "number", "description": "Maximum number of lines to read"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write", "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path to the file to write"},
            "content": {"type": "string", "description": "Content to write to the file"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit", "description": "Edit a file by replacing exact text. oldText must match exactly.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path to the file to edit"},
            "oldText": {"type": "string", "description": "Exact text to find and replace"},
            "newText": {"type": "string", "description": "Replacement text"}},
            "required": ["path", "oldText", "newText"]}}},
    {"type": "function", "function": {
        "name": "bash", "description": "Execute a bash command in the current working directory.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Bash command to execute"},
            "timeout": {"type": "number", "description": "Timeout in seconds (optional)"}},
            "required": ["command"]}}},
]

SYSTEM = (
    "You are an expert coding assistant operating inside pi, a coding agent "
    "harness. You help users by reading files, executing commands, editing "
    "code, and writing new files.\n\n"
    "Available tools:\n"
    "- read: Read file contents\n"
    "- bash: Execute bash commands (ls, grep, find, etc.)\n"
    "- edit: Make precise file edits with exact text replacement\n"
    "- write: Create or overwrite files\n\n"
    "Guidelines:\n"
    "- Use bash for file operations like ls, rg, find\n"
    "- Use read to examine files instead of cat or sed\n"
    "- Use edit for precise changes (oldText must match exactly)\n"
    "- Use write only for new files or complete rewrites\n"
    "- Be concise in your responses\n"
    "- Show file paths clearly when working with files\n\n"
    "Current date: 2026-12-20\n"
    "Current working directory: {cwd}"
)


def tools_text():
    parts = ["# Tools\n\nYou may call one or more functions to assist with the "
             "user query.\n\nYou are provided with function signatures within "
             "<tools></tools> XML tags:\n<tools>\n"]
    for t in TOOLS:
        parts.append(json.dumps(t, ensure_ascii=False, separators=(", ", ": ")))
        parts.append("\n")
    parts.append("</tools>\n\nIf you choose to call a function, use exactly "
                 "this format:\n<tool_call>\n<function={function-name}>\n"
                 "<parameter={parameter-name}>\n{parameter-value}\n"
                 "</parameter>\n</function>\n</tool_call>")
    return "".join(parts)


def render_call(name, args):
    s = f"<tool_call>\n<function={name}>\n"
    for k, v in args.items():
        val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        s += f"<parameter={k}>\n{val}\n</parameter>\n"
    return s + "</function>\n</tool_call>"


def render_conversation(tok, cwd, turns):
    """turns: [(role, text)] with assistant text already containing any
    <tool_call> XML. Returns (ids, mask, text) as nordchat build_prompt
    renders it, thinking off. Mask=1 on assistant content + its im_end."""
    ids, mask, texts = [], [], []

    def add(new_ids, supervised, text=""):
        ids.extend(new_ids)
        mask.extend([1 if supervised else 0] * len(new_ids))
        texts.append(text)

    sys_text = SYSTEM.format(cwd=cwd) + "\n\n" + tools_text()
    add([IM_START] + tok.push_text("system") + [NL], False, "<|im_start|>system\n")
    add(tok.push_text(sys_text), False, sys_text)
    add([IM_END, NL], False, "<|im_end|>\n")
    for role, text in turns:
        add([IM_START] + tok.push_text(role) + [NL], False, f"<|im_start|>{role}\n")
        if role == "assistant":
            add([THINK, T271, THINK_END, T271], False, "<think>\n\n</think>\n\n")
            add(tok.push_text(text), True, text)
            add([IM_END], True, "<|im_end|>")
            add([NL], False, "\n")
        elif role == "tool":
            add(tok.push_text(text + "\n"), False, text + "\n")
            add([IM_END, NL], False, "<|im_end|>\n")
        else:
            add(tok.push_text(text), False, text)
            add([IM_END, NL], False, "<|im_end|>\n")
    return ids, mask, "".join(texts)

# ---------------------------------------------------------------- trace bank
# Each scenario: (domain, cwd, turns) with {slots} filled per seed. Assistant
# turns are prose + tool call, tool turns are plausible results. Keep them
# short: dump cost is per token, and the drafter mostly needs the surface.

FILES = ["src/main.py", "src/server.ts", "lib/util.js", "app/config.py",
         "src/engine.c", "tests/test_api.py", "README.md", "src/store.rs",
         "scripts/build.sh", "src/parser.go", "docs/NOTES.md", "src/ui.tsx"]
FUNCS = ["parse_args", "load_config", "handle_request", "render_list",
         "compute_hash", "fetch_rows", "validate_input", "merge_state"]
VARS = ["timeout_ms", "max_retries", "buffer_size", "cache_ttl", "batch_limit",
        "port", "log_level", "chunk_size"]
ERRS = ["TypeError: 'NoneType' object is not subscriptable",
        "error[E0308]: mismatched types",
        "AssertionError: expected 200, got 503",
        "Segmentation fault (core dumped)",
        "KeyError: 'content-type'",
        "undefined: mergeState"]


def code_snippet(rng, lang):
    f, v = rng.choice(FUNCS), rng.choice(VARS)
    if lang == "py":
        return (f"def {f}(cfg):\n    {v} = cfg.get(\"{v}\", {rng.randint(2, 900)})\n"
                f"    if {v} <= 0:\n        raise ValueError(\"{v} must be positive\")\n"
                f"    return {v}\n")
    if lang == "ts":
        return (f"export function {f}(cfg: Config): number {{\n"
                f"  const {v} = cfg.{v} ?? {rng.randint(2, 900)};\n"
                f"  if ({v} <= 0) throw new Error(\"{v} must be positive\");\n"
                f"  return {v};\n}}\n")
    if lang == "c":
        return (f"static int {f}(const Config *cfg) {{\n"
                f"    int {v} = cfg->{v} > 0 ? cfg->{v} : {rng.randint(2, 900)};\n"
                f"    return {v};\n}}\n")
    return (f"func {f}(cfg Config) int {{\n\t{v} := cfg.{v.title().replace('_', '')}\n"
            f"\tif {v} <= 0 {{\n\t\t{v} = {rng.randint(2, 900)}\n\t}}\n\treturn {v}\n}}\n")


def scenario(rng, idx):
    kind = idx % 6
    path = rng.choice(FILES)
    lang = {"py": "py", "ts": "ts", "tsx": "ts", "js": "ts", "c": "c",
            "rs": "c", "go": "go", "sh": "c", "md": "py"}[path.rsplit(".", 1)[-1]]
    cwd = rng.choice(["/home/kai/project", "/home/kai/work/api",
                      "C:/Users/thx/project", "/srv/app"])
    snip = code_snippet(rng, lang)
    var = rng.choice(VARS)
    if kind == 0:  # ja: read -> edit -> test
        turns = [
            ("user", f"{path} の {var} のデフォルト値を倍にして。テストも回して。"),
            ("assistant", f"まず {path} を確認します。\n" + render_call("read", {"path": path})),
            ("tool", snip),
            ("assistant", "デフォルト値を倍にします。\n" + render_call("edit", {
                "path": path, "oldText": snip.splitlines()[1].strip(),
                "newText": snip.splitlines()[1].strip().replace(
                    str(rng.randint(2, 900)), "1024", 1)})),
            ("tool", f"Successfully replaced text in {path}."),
            ("assistant", "テストを実行します。\n" + render_call(
                "bash", {"command": "python -m pytest tests/ -q", "timeout": 120})),
            ("tool", f"{rng.randint(8, 60)} passed in {rng.uniform(0.4, 9):.2f}s"),
            ("assistant", f"完了しました。{path} の {var} を倍にし、テストは全て通過しています。"),
        ]
        return "pi-ja", cwd, turns
    if kind == 1:  # en: grep -> read -> explain
        fn = rng.choice(FUNCS)
        turns = [
            ("user", f"Where is {fn} defined and who calls it?"),
            ("assistant", "Searching the tree first.\n" + render_call(
                "bash", {"command": f"rg -n '{fn}' --type-add 'code:*.{{py,ts,c,go}}' -tcode"})),
            ("tool", f"{path}:{rng.randint(3, 200)}:def {fn}(cfg):\n"
                     f"src/app.py:{rng.randint(3, 200)}:    value = {fn}(config)\n"
                     f"tests/test_api.py:{rng.randint(3, 90)}:    assert {fn}({{}}) > 0"),
            ("assistant", f"Reading the definition in {path}.\n" + render_call(
                "read", {"path": path, "offset": rng.randint(1, 40), "limit": 40})),
            ("tool", snip),
            ("assistant", f"`{fn}` is defined in {path} and called from src/app.py; "
                          f"tests/test_api.py covers the default branch. It reads "
                          f"`{var}` from the config and validates it is positive."),
        ]
        return "pi-en", cwd, turns
    if kind == 2:  # ja: error -> bash -> fix
        err = rng.choice(ERRS)
        turns = [
            ("user", f"ビルドが落ちる。{err} って出てる。直して。"),
            ("assistant", "再現します。\n" + render_call(
                "bash", {"command": "make test 2>&1 | tail -30", "timeout": 180})),
            ("tool", f"{path}:{rng.randint(10, 300)}: {err}\nmake: *** [test] Error 1"),
            ("assistant", f"{path} の該当箇所を見ます。\n" + render_call(
                "read", {"path": path, "offset": rng.randint(1, 60), "limit": 30})),
            ("tool", snip),
            ("assistant", "未設定時の扱いが原因でした。ガードを入れます。\n" + render_call(
                "edit", {"path": path, "oldText": snip.splitlines()[0],
                         "newText": snip.splitlines()[0] + "  # guard added"})),
            ("tool", f"Successfully replaced text in {path}."),
            ("assistant", "再実行します。\n" + render_call(
                "bash", {"command": "make test 2>&1 | tail -5", "timeout": 180})),
            ("tool", f"{rng.randint(8, 80)} passed"),
            ("assistant", "直りました。原因は未設定値の未処理で、ガード追加後はテスト通過です。"),
        ]
        return "pi-ja", cwd, turns
    if kind == 3:  # en: write new file
        new = rng.choice(["src/retry.py", "lib/cache.ts", "src/health.go",
                          "scripts/deploy.sh", "tests/test_retry.py"])
        body = code_snippet(rng, "py" if new.endswith(".py") else "ts")
        turns = [
            ("user", f"Create {new} with a small helper for {var} handling, "
                     f"then run the linter on it."),
            ("assistant", f"Writing {new}.\n" + render_call(
                "write", {"path": new, "content": body})),
            ("tool", f"Successfully wrote {len(body)} bytes to {new}."),
            ("assistant", "Linting it.\n" + render_call(
                "bash", {"command": f"ruff check {new} || npx eslint {new}"})),
            ("tool", "All checks passed."),
            ("assistant", f"Done. {new} is in place and lint-clean."),
        ]
        return "pi-en", cwd, turns
    if kind == 4:  # code-heavy: multi read + summary ja
        turns = [
            ("user", "このリポジトリの構成をざっと把握して、入口を教えて。"),
            ("assistant", "ファイル一覧と README を見ます。\n" + render_call(
                "bash", {"command": "ls -la && find src -maxdepth 2 -type f | head -40"})),
            ("tool", "total 48\ndrwxr-xr-x 5 kai kai 4096 Dec 20 14:00 .\n"
                     "-rw-r--r-- 1 kai kai 2130 Dec 20 13:58 README.md\n"
                     "src/main.py\nsrc/server.ts\nsrc/engine.c\ntests/test_api.py"),
            ("assistant", render_call("read", {"path": "README.md"})),
            ("tool", "# project\n\nLocal agent backend. Run `make serve`, "
                     "then open http://127.0.0.1:8080.\n"),
            ("assistant", "入口は src/main.py で、make serve から起動します。"
                          "サーバー実装は src/server.ts、エンジンは src/engine.c、"
                          "テストは tests/test_api.py です。"),
        ]
        return "pi-code", cwd, turns
    # kind 5: en chat + small edit, no test
    turns = [
        ("user", f"Rename {var} to {var}_limit in {path} and update the docs mention."),
        ("assistant", "Checking current uses.\n" + render_call(
            "bash", {"command": f"rg -n '{var}' {path} docs/"})),
        ("tool", f"{path}:{rng.randint(3, 120)}:    {var} = {rng.randint(2, 900)}\n"
                 f"docs/NOTES.md:{rng.randint(3, 40)}:Set {var} before starting."),
        ("assistant", render_call("edit", {"path": path, "oldText": f"{var} =",
                                           "newText": f"{var}_limit ="})),
        ("tool", f"Successfully replaced text in {path}."),
        ("assistant", render_call("edit", {"path": "docs/NOTES.md",
                                           "oldText": f"Set {var} before",
                                           "newText": f"Set {var}_limit before"})),
        ("tool", "Successfully replaced text in docs/NOTES.md."),
        ("assistant", f"Renamed to `{var}_limit` in {path} and docs/NOTES.md."),
    ]
    return "pi-en", cwd, turns


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab", required=True, help="vocab-qwen4.gguf from the pack")
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out", default="pi_traces.jsonl")
    ap.add_argument("--heldout", default="pi_traces_heldout.jsonl")
    ap.add_argument("--heldout-frac", type=float, default=0.2)
    ap.add_argument("--keep-text", action="store_true")
    args = ap.parse_args(argv)
    tok = Tokenizer(args.vocab)
    rng = random.Random(args.seed)
    stats = {"convs": 0, "tokens": 0, "supervised": 0, "heldout": 0}
    with open(args.out, "w") as fo, open(args.heldout, "w") as fh:
        for i in range(args.count):
            domain, cwd, turns = scenario(rng, i)
            ids, mask, text = render_conversation(tok, cwd, turns)
            cid = f"pi-{i:04d}"
            rec = {"id": cid, "domain": domain, "input_ids": ids,
                   "train_mask": mask, "n_train": sum(mask)}
            if args.keep_text:
                rec["text"] = text
            held = int(hashlib.sha256(cid.encode()).hexdigest(), 16) % 1000 \
                < args.heldout_frac * 1000
            (fh if held else fo).write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["convs"] += 1
            stats["tokens"] += len(ids)
            stats["supervised"] += sum(mask)
            stats["heldout"] += held
    stats["dump_bytes"] = stats["tokens"] * 16388
    print(json.dumps(stats, indent=1))
    print(f"dump size {stats['dump_bytes']/1e9:.2f} GB; at 0.6/1.5/3 tok/s "
          f"dump takes {stats['tokens']/0.6/3600:.1f}/"
          f"{stats['tokens']/1.5/3600:.1f}/{stats['tokens']/3/3600:.1f} h "
          f"(measure the real rate on the first tranche)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
