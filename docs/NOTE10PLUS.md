# Galaxy Note10+ at 8 experts: the plan, and what is not measured yet

The OnePlus Nord runs the full 8 experts at 7.7–8.8 tok/s on code. This branch is about getting a
Galaxy Note10+ past 10 tok/s without dropping to the 4-expert fast mode, because 4 experts is where
the quality goes (see [BENCHMARKS.md](BENCHMARKS.md)). Nothing here is measured on a real Note10+ yet.
The phone has not been bought, so this page is a ready-to-run kit plus an honest estimate, and the
headline numbers in the README stay Nord numbers until a Note10+ actually produces some.

## Which Note10+ to buy

The Note10+ came in two chips. The one to get is the Snapdragon 855 version, and only in a variant
whose bootloader can be unlocked:

- **Buy:** Japanese carrier models SC-01M (docomo) and SCV45 (au), or the Hong Kong/China SM-N9750.
  A Japanese-model rooting guide (XDA, Nov 2026, Odin + Magisk) reports the OEM-unlocking toggle is
  present on the JP models, so they appear unlockable, unlike the US Snapdragon variants. Verify the
  toggle exists on the actual unit before paying (Settings → Developer options → OEM unlocking);
  a greyed-out or missing toggle means walk away.
- **Avoid:** US SM-N975U / SM-N975U1. Same chip, locked bootloader, no root, and root is where most
  of the tuning below lives.
- 12 GB RAM / 256 GB storage. The model pack is about 24 GB, so want at least 30 GB free.
- It is a 2019 phone that will decode at full tilt for minutes at a time. Check the battery: no
  swelling, no lifted back glass, and ask about health if the seller can show it. A tired battery
  throttles and heats exactly when we need it not to.

Unlocking wipes the phone and trips Knox permanently. That is accepted for this project, but it is
still worth saying out loud before the first flash.

The Exynos 9825 variant (SM-N975F) has a profile template here too, as a secondary target. Its
Mongoose M4 big cores run hot under sustained load, so the Snapdragon is the primary bet.

## Why 10 tok/s looks reachable (estimate, not a measurement)

Start from the Nord at 8 experts: 7.7–8.8 tok/s on code, 192 hot experts per layer, decode pinned to
2 big cores and 4 little ones. Per token the router picks 8 experts in each of 40 layers, so about
270 MB of expert weights are read, plus the dense part. At 8 tok/s that is a little over 2 GB/s of
expert traffic, well under what either phone's memory can stream. Decode here is not purely
bandwidth-bound; core speed, how the work splits across big and little cores, and cold experts coming
off flash all matter. At 192 hot, roughly 19 MB per token still comes from flash, which on the Nord's
UFS 2.1 (827 MB/s measured) is around 23 ms of the ~125 ms a token takes.

Against that, the Snapdragon 855 Note10+ brings:

- **Twice the big cores.** 1×2.84 GHz + 3×2.42 GHz Kryo 485 (A76-class) against the Nord's
  2.4 + 2.2 GHz pair, so decode threads sit on 4 big + 2 little instead of 2 big + 4 little.
  `phone/mkargs.py` already picks cores fastest-first, so the SD855 profile emits `7,4,5,6,0,1`
  with no code change.
- **Twice the memory bandwidth on paper.** LPDDR4X at 34.1 GB/s theoretical against the Nord's
  17 GB/s. Decode will not use all of that, but the headroom is real.
- **Faster flash.** UFS 3.0 against UFS 2.1, so the cold-expert reads that cost ~23 ms/token on the
  Nord should roughly halve, if the probe's storage number confirms it.

Scaling the Nord's 7.7–8.8 by a cautious 1.25–1.45× for those three together gives roughly
**9.6–12.8 tok/s, centred near 11**. That clears 10 on paper and does not guarantee it on glass.
The sweep below exists because the honest answer is "measure it", and the acceptance bar is the
*minimum* over runs, not the mean: min ≥ 10 tok/s on the gate code prompts, 256 tokens, 3 runs,
with the engine log showing `experts 8/256`.

## What could break it

- **Heat.** A glass sandwich from 2019, four big cores pinned at performance governor. The sweep
  pauses above 42 °C skin and stops above 46 °C, same as the existing gate, and records start/end
  temperature and cluster frequency so throttling is visible rather than guessed at.
- **No 1 GB hugepages.** The Nord reserves a pool of 1 GB pages at boot and the engine keeps most of
  its ~8 GB arena there. Samsung stock kernels generally reserve no such pool. The engine already
  handles that: it falls back to normal memory with `MADV_HUGEPAGE` and logs the split
  (`arena: need … GB, hugetlb 1G pages 0 GB, normal … GB`). What that costs in TLB misses on random
  expert access is unknown until measured; it is one of the first lines to read in the log.
- **OneUI's RAM appetite.** `fixed_gb` in the pack manifest (4.96 GB for the pack's fixed part plus
  Android) was calibrated on the Nord's LineageOS. OneUI is heavier, so 192 hot experts may not fit
  the same way. `mkargs.py` now accepts a `fixed_gb:` override in the device profile; measure
  MemAvailable with the server up, set it, and let hot experts or context give way — not topk.
- **A locked unit.** See the buying list. An SM-N975U looks identical and cannot be rooted.
- **The manifest's quiet 4.** `pack/manifest.json` ships `NORD_TOPK=4` in its env even though the
  README calls 8 the default. The Note10+ profiles carry `topk: 8` and `mkargs.py` lets the profile
  (or `--topk`) override the manifest, printing a comment in `engine.args` when it does, so the fast
  mode cannot sneak back in.

## First day, in order

1. **Probe.** USB debugging on, then `probe/probe.sh`. Replace the template profile
   (`devices/galaxy-note10plus-sd855.yaml`) with the probed one, keeping its `topk: 8` line. Check
   `isa` includes dotprod, note `ram_kb`, `hugepages`, `storage_read_mbs` and the skin sensor.
2. **Unlock and root.** Confirm the OEM-unlocking toggle, unlock (this wipes), then Odin + Magisk
   with a boot image patched from the *exact* firmware build on the phone. Mismatched builds are
   how these phones bootloop; match the build number first, flash second.
3. **Fetch the pack** (`pack/fetch.sh`, about 24 GB, sha256 checked) — not before the phone exists.
4. **Push.** `phone/push.sh devices/galaxy-note10plus-sd855.yaml <pack dir>`, then replace the pack's
   engine binary with the Note10+ build (`make -C engine/nord android-note10plus`, tuned for
   cortex-a76 instead of the Nord's cortex-a55) and check the top of `engine.args`: 192 hot,
   cores `7,4,5,6,0,1`, `export NORD_TOPK=8`.
5. **Tune.** `adb shell su -c 'sh /data/local/tmp/nord/tune.sh'`. It now detects clusters instead of
   assuming the Nord: performance governor on every cpufreq policy, core_ctl `min_cpus` set to each
   cluster's size (4+4 on the SD855), Qualcomm/Samsung devfreq nodes guarded, zram swap off. It
   never touches thermal protection.
6. **Sweep.** `gate/note10plus_sweep.sh devices/galaxy-note10plus-sd855.yaml`. In order: core sets
   (`7,4,5,6,0,1` vs all 8 screen-off vs big-only `7,4,5,6`), then hot 208/224 if RAM allows
   (each +16 hot is +0.54 GB; `mkargs.py` warns in the file if a forced value busts the budget),
   then `NORD_MINU` 1/2/3 for work-unit granularity. Each stage keeps the previous winner.
   `--quick` screens with one prompt; the acceptance run is the full pass.
7. **Accept or iterate.** Best config's minimum ≥ 10 tok/s at 8 experts: done, write the numbers
   into the profile notes and only then into the README. Below that, the log lines to read first are
   the arena split (hugepages), MemAvailable (OneUI), and the sweep's frequency columns (throttling).

Root is the default plan because it buys the governor pin, swap off, core_ctl control and memory
pinning. If curiosity strikes before the wipe, `gate/note10plus_sweep.sh --unrooted` runs the same
sweep over plain adb with none of that; treat it as a diagnostic floor, not the target config. As a
rule of thumb: unrooted min already ≥10 means root is optional polish, 8–10 means root tuning is
exactly the lever, and far below 8 means something else is wrong and worth understanding before
wiping anything.

---

## 日本語メモ

OnePlus Nord は 8 expert でコード生成 7.7–8.8 tok/s。このブランチは Galaxy Note10+ で 4 expert の
高速モードに落とさず 10 tok/s を超えるための準備で、実機はまだ入手前なので、ここにある数字は
すべて見積もりです。買うのは Snapdragon 855 版のうちブートローダー解除できるものだけ
（日本版 SC-01M / SCV45、香港・中国版 SM-N9750）。米国版 SM-N975U/U1 は解除できず root が取れない
ので避けてください。支払う前に OEM ロック解除トグルが存在するか実機で確認を。12GB/256GB、
空き 30GB 以上、2019 年の端末なのでバッテリーの膨らみと劣化も確認してください。解除は初期化と
Knox の恒久トリップを伴います（本プロジェクトでは了承済み）。

見積もりの根拠は、big コアが 2→4 個、メモリ帯域が理論値で約 2 倍、UFS 3.0 で cold expert の
読み出しが速くなること。Nord の実測に 1.25–1.45 倍を掛けて 9.6–12.8 tok/s、中心は約 11。
ただし発熱、Samsung 純正カーネルに 1GB hugepage が無いこと、OneUI のメモリ使用量で崩れる可能性が
あります。合否は平均ではなく最小値で、gate のコードプロンプト 256 トークン×3 回、エンジンログに
`experts 8/256` が出ていることが条件です。

初日の手順は probe → 解除・root（Odin + Magisk、ファームウェアのビルド番号を必ず一致させる）→
パック取得 → `topk: 8` 入りプロファイルで push → tune.sh → `gate/note10plus_sweep.sh` の順。
root が既定で、未 root の `--unrooted` スイープは診断用の下限測定です。
