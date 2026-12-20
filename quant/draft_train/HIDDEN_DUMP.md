# Hidden-state dump format (`NORD_DUMP_HIDDEN`)

This is the data contract between the nord engine and drafter training
(`README.md` in this directory explains why the MTP head needs target hidden
rows at all). The engine side is `engine/nord/dump_hidden.c`; the reader and
validator is `read_hidden.py` next to this file. Everything here describes
what the code does today, including the places where it deliberately does
less than the original sketch.

## Turning it on

```bash
NORD_DUMP_HIDDEN=/path/to/dir nord -m MODEL --bench 256 --prompt ids.txt
```

| variable | meaning |
|---|---|
| `NORD_DUMP_HIDDEN` | output directory, created if needed. Unset, empty, or `0` means off |
| `NORD_DUMP_ID` | conversation id base (default `conv`). Later conversations in the same process get `-1`, `-2`, …; names already on disk are skipped, never overwritten |
| `NORD_DUMP_DOMAIN` | domain stamp for the manifest (default `unknown`), e.g. `ja`, `code`, `chat`. One domain per process |

Off is the default and costs one branch check at each observe site: no
files, no allocations, no behaviour change. A bad directory or an
unrecognizable existing `manifest.json` is a fatal error *before* the model
loads, because a dump run that silently dumps nothing wastes hours. A disk
failure mid-run is softer: dumping stops, generation continues, and the
reason goes to stderr.

Which runs dump what:

- `--serve`: one file per request. The prompt cache is disabled while
  dumping, since a cached prefix is never re-run and would leave a hole in
  the rows. Expect slower first tokens than a normal serve run.
- `--bench N --prompt a.txt,b.txt`: one file per prompt file, prompt plus
  the decode of the *first* sweep config. Later configs replay the same
  positions, so they are not dumped again.
- `--bench N` without `--prompt`, and `--ref` teacher forcing: one file for
  the run. Teacher forcing is the way to dump rows for existing text.
- `KLDBASE`, `NBENCH`, `POOLTEST`, `KBENCH`: no dump. Those are scoring
  and microbenchmark paths, not conversations.

The last generated token is usually missing from the file. It was produced
by the head but never run through the target, so it has no hidden row, and
the format keeps `token_ids` and rows the same length. For training that
costs nothing: the head pairs token *p* with row *p−1* to predict *p+1*, so
a token without a row can still be a supervised target as long as the
prepared data carries it (`read_hidden.py --data` checks exactly this join).

## File format: `<id>.nhd`

All integers little-endian. One file per conversation, prompt included.

| offset | type | content |
|---|---|---|
| 0 | char[4] | magic `NHD1` |
| 4 | u32 | `embd` (2048 in the pack) |
| 8 | u32 | `hc` (4 in the pack) |
| 12 | u32 | `n_tokens` |
| 16 | u32 | flags: bit0 = fp16 rows, bit1 = top-k block present |
| 20 | i32 × n_tokens | `token_ids`, the committed sequence in order |
| 20 + 4·n | fp16 × n_tokens × hc × embd | hidden rows |
| after rows, only if bit1 | per position 8 × (i32 id, f32 logprob) | target top-k |

Row *i* is `st->h_out` at position *i*: the hc-wide residual after the last
layer, before the head mixer — the same row `Drafter.observe` hands the MTP
head, which pairs it with token *i+1*. Rows are stored stream-major as the
engine holds them (`hc` streams of `embd` each), converted fp32 → fp16 with
round-to-nearest-even.

At the pack shape a row is 4 × 2048 × 2 = 16,384 bytes, so a file is
20 + n_tokens × 16,388 bytes. Budget-wise that is the whole story:
200k tokens ≈ 3.3 GB, 1M ≈ 16.4 GB.

The top-k block is reserved but not written. The original sketch made it
optional and off by default (it doubles the size for a maybe-KL-distillation
later), and the observe sites do not all have logits, so writing it
faithfully would mean forcing all-position logits through prefill. The flag
bit and the reader support exist; the engine always writes flags = 1.

While a conversation runs, rows stream to `<id>.nhd.part` and token ids
accumulate in RAM (4 bytes a token), so memory stays bounded at any `--ctx`.
Finalizing assembles `<id>.nhd` through a rename, so a crash leaves a
`.part` file, never a truncated `.nhd`. Positions must arrive contiguously
from 0; a gap or overlap (cached state, replayed sweep) discards that
conversation with a stderr note instead of writing a file with a hole.

## Manifest: `manifest.json`

Written next to the `.nhd` files, updated after each conversation:

```json
{"format": "nhd-manifest-1", "row_bytes": 16384, "embd": 2048, "hc": 4,
 "entries": [
  {"id": "chat", "domain": "ja", "file": "chat.nhd", "n_tokens": 512,
   "sha256": "…", "embd": 2048, "hc": 4, "n_layer": 40,
   "n_expert_used": 8, "n_vocab": 248320, "ctx": 8192,
   "model": "nord-….gguf", "experts": "…", "dense": "…"}]}
```

`experts` / `dense` appear only when those side files were given. The
stamps are there so a dump taken against a different pack or expert count
is detectable instead of silently wrong — dump with the deployment config
(8 experts) or the rows describe a different model. An existing manifest is
merged, never overwritten; a manifest the engine cannot recognize stops the
run. Two processes dumping into one directory at the same time is not
supported.

One deviation from the original sketch, on purpose: the sketch showed the
manifest as a bare array of entries. The trainer scaffold
(`train_mtp_lora.py --hidden-manifest`) already expected an object with
`entries` and `row_bytes`, so the object form is what the engine writes.
The reader accepts both.

## Checking a dump

```bash
python3 quant/draft_train/read_hidden.py /path/to/dir --vocab 248320
python3 quant/draft_train/read_hidden.py /path/to/dir --data train.jsonl
```

The validator checks file sizes against headers, token id range, sampled
hidden rows for NaN/Inf and all-zero rows, manifest sha256 and counts
against the files, mixed shapes or model stamps in one directory, and
leftover `.part` files. `--full` scans every hidden value instead of
sampled rows. `--data` additionally checks that prepared training records
join onto the dump: ids covered, dump tokens a prefix of `input_ids`.
`--rebuild-manifest DIR` prints entries rebuilt from the `.nhd` files alone,
for the crash window between writing a file and updating the manifest.

As a library, `HiddenDump(path)` memory-maps a file and decodes rows on
demand (`.token_ids`, `.row(i)`, `.rows()`), which is the shape the trainer
wants. No numpy needed.

## Treat dumps as the text itself

Hidden rows are a near-lossless shadow of the prompt and reply. A dump of
personal chat is personal data in a less readable form, not an anonymized
one. Keep dump directories wherever the original logs are allowed to live,
and think before copying one to another machine.

## 日本語メモ

`NORD_DUMP_HIDDEN=/path/to/dir` で有効化し、会話ごとに `<id>.nhd`
（ヘッダ `NHD1` + embd/hc/n_tokens/flags、i32 トークン列、fp16 の隠れ行
`[n_tokens][hc×embd]`）と `manifest.json`（id・domain・sha256・モデル刻印）
を書きます。行 *i* は位置 *i* の最終残差で、MTPヘッドがトークン *i+1* と
組にする行そのものです。1トークン 16,388 バイト（パック形状）なので、
容量計画がそのままデータ計画になります。既定はOFFで、OFF時は分岐チェック
1回以外のコストも挙動変化もありません。serve時はプロンプトキャッシュを
切ります（再実行されない接頭辞には行が無いため）。最後の生成トークンは
ターゲットを通っていないので行が無く、ファイルには入りませんが、学習の
組付けには影響しません。top-k ブロックは予約のみで未実装です（元の仕様
でも任意・既定OFF）。検証は `read_hidden.py` で、manifestとの照合や
学習データとの join チェックまでできます。ダンプは原文と同等の個人情報
として扱ってください。
