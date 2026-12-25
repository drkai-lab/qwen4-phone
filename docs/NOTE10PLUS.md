# Galaxy Note10+ at 8 experts: 11 tok/s minimum, then as fast as it goes

The OnePlus Nord runs the full 8 experts at 7.7–8.8 tok/s on code. This branch is about a Galaxy
Note10+ (Snapdragon 855) holding **at least 11 tok/s minimum** at the same 8 experts — no dropping
to the 4-expert fast mode, because 4 experts is where the quality goes (see
[BENCHMARKS.md](BENCHMARKS.md)) — and then squeezing whatever ceiling is above that. Nothing here is
measured on a real Note10+ yet. The phone has not been bought, so this page is a ready-to-run kit
plus an honest estimate, and the headline numbers in the README stay Nord numbers until a Note10+
actually produces some. Beyond tuning, the literature-driven prototypes (adaptive draft
length, cross-layer expert prefetch, labeled dynamic-k), the wave-2 first-principles
ceiling analysis with stretch tiers (strict ~13–13.5 burst, aggressive ~14–15, 15 needs
draft quality, 20 exact out of reach), suffix/phrase drafting, dense-Q8 expansion, and
the assumption-breaking section live in [REVOLUTION.md](REVOLUTION.md). Wave 3 (aim near 20 tok/s exact under the Pi premise: runtime exclusively with the pi.dev multi-agent framework, fine-tuning on thx/Geekom allowed, optional Raspberry Pi 5 8GB as framework host/memory — not compute) is in REVOLUTION.md wave 3 and [PI.md](PI.md).

Two profiles, and the difference matters:

- **Default** (`devices/galaxy-note10plus-sd855.yaml`): same weights, same 8 experts, quality
  untouched. It does trade context for speed in one labeled place: 200 hot experts per layer
  instead of the Nord's 192, which at nominal RAM leaves a ~10k-token context instead of ~19k.
  If you want the context back, `--ctx 19456` returns hot to ~192 and costs whatever the cold
  experts cost.
- **Aggressive** (`devices/galaxy-note10plus-sd855-max.yaml`): never the silent default. Minimum
  8192-token context, hot experts pushed to 216, and a `fixed_gb` that *assumes* a debloated OneUI
  (`DEBLOAT=1 sh tune.sh`, reversible). If that assumption is wrong the arena does not fit and the
  engine OOMs — measure MemAvailable first and raise `fixed_gb` to the truth.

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

## Where the time actually goes (Nord evidence)

Upstream profiling (r9, code, ~120 ms/token at 4 experts) splits decode as: dense matrices ~40%,
routed experts ~38%, GDN/attention ~9%, MTP drafting ~9%. Two facts from the upstream logs shape
everything below:

- **Verify passes are unpack/compute-bound, not byte-bound.** "The phone is unpack-bound, not
  byte-bound" (ROADMAP, 13 Dec); N=1 reads ~1.8 GB in 177 ms but N=8 takes 541 ms, so from about
  N=4 the arithmetic, not DRAM, is the wall. The SD855's paper 2× memory bandwidth therefore does
  *not* double anything; its 4 big cores against the Nord's 2 are the real lever.
- **Cold experts are a minority cost at 192 hot.** 19 MB/token upper bound from flash at 192 hot
  (BENCHMARKS.md), page faults 0.5–1.3/token in the cold A/B log, and `NORD_COLDLAST` on/off moved
  speed by ~0–1%. UFS 3.0 helps, but it is not where 11 tok/s is won or lost.
- **Drafting depth is worth real percent.** MTP-7 pth 0.9 vs MTP-3: code 9.21 vs 9.05, chat t3
  7.57 vs 6.45 (cfg_gate log). The manifest ships chain 10 / pth 0.9; whether 7, 10 or 12 is right
  on 4 big cores is a sweep question, and drafting is exact speculative decoding, so it can only
  change speed, never answers.

## The estimate, with the arithmetic shown

Acceptance is the **minimum** over gate code prompts × 3 runs at 256 tokens, engine log showing
`experts 8/256`. The Nord's 8-expert range is 7.7–8.8, so 11 minimum needs **1.43× the Nord's
worst prompt** (1.25× its best). That is a bigger ask than the mean suggests.

Scaling, piece by piece:

- Big-core compute: Nord decode sits on 2×A76 (2.4/2.2 GHz) + 4×A55; SD855 on 4×A76
  (2.84 + 3×2.42 GHz) + 2×A55. Counting an A55 at roughly 0.4 of an A76 per GHz, aggregate decode
  throughput scales by about **1.5–1.7×** before thermals.
- Memory bandwidth 34.1 vs 17 GB/s theoretical: worth maybe **1.05–1.15×** on the parts that are
  byte-bound (dense streaming at small N, head), nothing on the unpack-bound parts.
- UFS 3.0 vs 2.1 on cold experts: halves a cost that is ~5–15% of token time at 192–200 hot, so
  **1.02–1.05×**.
- The levers added on this branch (parallel MoE epilogue, hot 200, draft re-tune, thin LTO,
  mlock/page-cache retention): **1.02–1.06×** combined, each individually small and unmeasured.
- Against that: sustained thermals in a 2019 glass phone, no 1 GB hugepages, OneUI's RAM and
  background load. Budget **0.85–0.95×** until measured.

Multiplying the middles: 8.25 (Nord mid) × 1.6 × 1.1 × 1.03 × 1.04 × 0.9 ≈ **14** is the optimistic
arithmetic, and it is too optimistic — the factors overlap (compute and bandwidth are the same
milliseconds counted twice). Discounting for overlap, the honest range is **10.0–13.2 tok/s,
centred near 11.5**, with the *minimum* over prompts/runs sitting below the centre. So: 11 minimum
is plausible, not assured. What must go right: the big cores sustain near their clocks for minutes
(cooler, screen off, radios off), 200 hot experts actually fit next to OneUI, and the draft chain
accepts on code the way it does on the Nord. If the phone lands at 10.0–10.9 minimum, the next
levers in order are the aggressive profile, external cooling, and only then anything that touches
quality — which this branch does not do silently.

## What could break it

- **Heat.** Four big cores at performance governor in a glass sandwich. The sweep pauses above
  42 °C skin and stops above 46 °C, same as the existing gate, and records start/end temperature
  and cluster frequency so throttling is visible rather than guessed at. For sustained serving:
  clip-on cooler or a fan, case off, screen off (`chat.sh server`), and charge-limit/bypass if the
  firmware offers it — charging heat is decode heat. `tune.sh` never touches thermal protection;
  cooling is physical, not a sysfs write.
- **No 1 GB hugepages.** The Nord reserves a pool at boot (custom kernel) and the engine keeps most
  of its ~8 GB arena there. Samsung stock kernels reserve no such pool. The engine falls back to
  normal memory with `MADV_HUGEPAGE` and logs the split (`arena: need … GB, hugetlb 1G pages 0 GB,
  normal … GB`). TLB cost on random expert access is unknown until measured; first log line to read.
- **OneUI's RAM appetite.** `fixed_gb` (4.96) was calibrated on the Nord's LineageOS. OneUI is
  heavier, so 200 hot may not fit the same way. Measure MemAvailable with the server up, set
  `fixed_gb:` in the profile to the truth, and let hot experts or context give way — not topk.
- **A locked unit.** See the buying list. An SM-N975U looks identical and cannot be rooted.
- **The manifest's quiet 4.** `pack/manifest.json` ships `NORD_TOPK=4` even though the README
  calls 8 the default. The Note10+ profiles carry `topk: 8` and `mkargs.py` lets the profile (or
  `--topk`) override the manifest, commenting in `engine.args` when it does.
- **A stale draft.cfg.** The server re-reads `/data/local/tmp/chat/draft.cfg` per request, silently
  overriding `engine.args`' SWEEP line (this bit upstream once: MTP-3 ran for hours). The sweep
  writes draft.cfg explicitly for every config and leaves the winner in place.

## Levers, ranked

Expected gains are estimates from the Nord evidence above, not measurements. "Implemented" means
code/config on this branch; "sweep" means the knob exists and the sweep A/Bs it on the device.

| Lever | Expected | Evidence | Risk | State |
|---|---|---|---|---|
| 4 big cores in decode set (`7,4,5,6,0,1`, all-8, big-only A/B) | the 1.5–1.7× core scaling | unpack-bound verify, HISTORY/ROADMAP | heat | sweep stage 1 |
| MTP draft chain/pth re-tune (7/10/12, pth 0.8/0.9) | 0–4% | cfg_gate: MTP-7/0.9 vs MTP-3 +2% code, +17% chat | none (exact decoding) | sweep stage 3, `--draft` in mkargs |
| Parallel MoE epilogue (`NORD_FFN_PAR`) | 1–3% | swiglu+quant+combine were single-threaded between pooled matmuls, 40 layers/pass | pool overhead on small N; bit-identical | implemented, default on in SD855 profile, A/B in sweep |
| Hot 192→200 (ctx 19k→10k) / 208 / 224 | 0–2% | 19 MB/token cold at 192; hot-count table in BENCHMARKS | context tradeoff, RAM fit | default 200, sweep stage 2 |
| Thin LTO + `-fno-math-errno`, `-mtune=cortex-a76` | 0–2% | cross-TU inlining of small ops; no FP change | build-only, verified cross-compile | implemented (android-note10plus target) |
| mlock arena/state + vfs_cache_pressure 50 (SD855/Exynos only) | 0–2%, mostly tail | zram/page-cache eviction under OneUI | RAM pressure if budget wrong | implemented (profile `mlock: 1`, tune.sh) |
| Work-unit granularity `NORD_MINU` 1/2/3, `NORD_HCCH` 32/64 | 0–2% | A55 tail effects; hcch log ~flat on Nord | none | sweep stages 4–5 |
| Pool spin `NORD_SPIN` 20k vs 200k | −1–1%, heat | idle little cores burning yield loops | wake latency | sweep stage 5 |
| SCHED_FIFO decode threads (`NORD_RT_PRIO=10`) | 0–2% under OneUI load | background preemption mid-pass | starving feeder daemons; needs root | sweep stage 5 (rooted only) |
| Flash readahead 128 KB (`RA_KB`) | 0–1% | cold blobs ~0.28 MB/matrix, MADV_RANDOM+WILLNEED already | wasted reads | sweep stage 5 (rooted only) |
| Bench conditions: screen off, airplane, USB forward | cleaner numbers, small real gain | radios/display heat + interrupts | none | sweep `--airplane` |
| OneUI debloat (`DEBLOAT=1`, reversible list) | RAM for hot 216 in max profile | OneUI background load | Bixby/pay/sync stop working | aggressive profile only |
| Kernel NEON/dotprod rewrite | ~0 | kernels already lane-sdot, tiled, prefetched; NVQ2 batched in nvqb | regression risk for no gain | evaluated, not done |
| io_uring / O_DIRECT expert streaming | ~0 | cold reads are page-cache faults via WILLNEED, 0.5–1.3 majflt/token; O_DIRECT would bypass the cache that makes them cheap | complexity | evaluated, not done |
| GPU/DSP offload | negative on Nord | Adreno 620: 8.97 vs 9.46; Hexagon v66: no gain (shared DRAM) | — | closed upstream; Adreno 640 retest only if CPU path stalls |
| Custom kernel / OC / UV | unknown | see below | brick, instability, heat | research only |

## Custom kernel, overclock, undervolt: research notes

Checked 2026-12-20. There is **no maintained Snapdragon-855 Note10+ kernel with CPU overclock or
undervolt**, and nothing at all for the Japanese SCV45/SC-01M specifically:

- BeastMode vR90 (XDA) targets the SM-N9750, is Android-10-only, last released 2020-02-15, and its
  overclock is GPU-only (800 MHz) — the GPU is not in this engine's path. Flashing a 2020 kernel
  onto current JP firmware is a brick risk for zero decode gain.
- The actively developed Note10+ kernels (e.g. WeiBoKernel) are Exynos-only and EOL.
- Building our own from Samsung's SCV45 source is theoretically possible and is the only route to
  the one kernel feature that might matter here — a 1 GB hugepage pool like the Nord's custom
  kernel — but it is a large, risky project (source availability for the exact JP build, vbmeta,
  module signing) for an unmeasured TLB gain. It stays a research lead, behind measuring the
  stock-kernel number first. CPU OC on top of that would fight the thermal wall that already
  decides sustained speed; undervolt is the more plausible direction if a custom kernel ever
  happens, because it buys sustained clocks, not peak.

## Pack, hidden dump, and the first real run (2026-12-20)

The pack is no longer hypothetical. `qwen4-35b-a3b-nvq2-r13` (13 files, 24,511,110,632 bytes)
was fetched to thx at `E:\qwen4-phone\pack` — the K: NVMe was not connected that day, so the
E: USB HDD took it and C: was left alone — and every file's sha256 matches `pack/manifest.json`.
When the phone exists, that copy is the one to push; fetching again would only repeat 24 GB.

The engine also grew the hook drafter training was waiting for: `NORD_DUMP_HIDDEN=/path/to/dir`
(`engine/nord/dump_hidden.c`, format in `quant/draft_train/HIDDEN_DUMP.md`). It writes one
`.nhd` file per conversation — token ids plus the fp16 hidden row (`hc` × `embd`, 16,384
bytes/token at this pack's shape) for every committed position — and a `manifest.json` stamped
with the model shape and expert count, so a dump taken at the wrong top-k is detectable instead
of silently wrong. Off by default; `--serve`, `--bench --prompt`, and `--ref` teacher forcing
dump, the scoring paths do not. Dump at the deployment config (8 experts) or the rows describe
a different model than the one that will run.

That was exercised end to end the same day, on thx, because the pack lives there and this VM
cannot hold it. The host build is scalar on x86 (the NEON paths are `#if defined(__aarch64__)`),
so a static x86-64 binary built in the VM ran inside thx's WSL2 (which caps RAM near 8 GB;
`/mnt/e` needed an explicit `mount -t drvfs E: /mnt/e` first) against the pack on E:. With
`NORD_TOPK=8`, 32 hot experts, ctx 512, 6 threads: model loaded in 21.4 s (arena 2.45 GB,
log line `experts 8/256, vocab 248320`), a 16-token prompt prefilled in 27.5 s, and 8 greedy
tokens decoded at 0.82 tok/s. That speed says nothing about the phone — scalar kernels plus
cold experts paging off a USB HDD — and the prompt was bare token ids, so the output
(`13 18 15 15 …`) is degenerate. What it proves is narrower and enough: the pack loads, the
8-expert forward runs, and the dump is real. `smoke.nhd` holds 23 tokens (16 prompt + 7 of the
8 generated; the last generated token has no hidden row yet, as documented), 376,944 bytes,
and `quant/draft_train/read_hidden.py --vocab 248320` validates it (hidden mean 0.0214,
std 2.3594). The Note10+ Android binary was cross-built on thx with NDK r27c the same day
(383,984 bytes, sha256 `6f40a8e77d0d1a08866b77cca89c71cb65c8855a5c628cc54333f329f3fd5e3d`,
aarch64 PIE); it has never run on a phone.

Next step, in order: generate Pi-style tool-use traces, dump their hidden rows at 8 experts
(teacher forcing over recorded traces, or on-policy through `--serve`), then train the MTP-head
LoRA on thx or Geekom (`quant/draft_train/`). The Pi 5 8GB with HAT+SSD, cooler, power supply
and wired Ethernet is already on hand (user-reported); it is the always-on Pi host and memory,
not a compute helper — see [PI.md](PI.md).

## Measured on the real SCV45, unrooted (2026-12-23)

The phone arrived: SCV45 (au), Android 12, build `SCV45KDS1DWF2`, 11.7 GB RAM, 214 GB free,
no hugepages (arena 8.12 GB normal memory, as feared). Pack pushed and sha256-verified on
device, `experts 8/256` in the engine log. The unrooted quick sweep (code1, 2 runs/config,
hot 200, skin starting ~39 °C) screened 19 configs; the best minimum was **5.69 tok/s**
(draft `0:10:1:0:0.9`, cpus `7,4,5,6`), most configs landed at 5.3–5.7 min, suffix/stack
retrieval was worse (4.4–4.6). That is half the 11.5 centre estimate, and the diagnosis
matters more than the number:

- **core_ctl isolates half the big cluster.** `core_ctl_isolated` rotates through `5,7`,
  `6,7`, `6` even under full load; the engine pool logs `cpu7 is isolated (core_ctl),
  skipping` / `cpu5 is isolated`. Decode pinned to `7,4,5,6` effectively runs on cpu4 plus
  one more big core. This alone roughly halves decode versus the estimate, which assumed
  four big cores.
- **The 710 MHz readings were a sampling artifact.** The sweep sampled policy4 after each
  run, at idle. Sampled *during* a 256-token bench, policy4 sat at its 2.42 GHz max and
  policy7 reached 2.84 GHz. Schedutil is not the wall; core isolation is.
- **Heat is the second wall.** Skin (xo-therm) went 30.4 → 44 °C within about a minute of
  generation; battery 29 → 32 °C while USB charging. Sustained serving needs cooling
  (case off, fan, screen off) regardless of root.
- Direct `--bench 256` (no drafting): 5.36 tok/s, 186.5 ms/token, 8.80 GB/s effective —
  consistent with two big cores doing the unpack work.

Root is therefore not polish, it is the fix: `phone/tune.sh` already sets core_ctl
`min_cpus` = cluster size, performance governor with min freq pinned to stock max, devfreq
performance, swap off. Expected gain is honestly uncertain — if four big cores actually
stay up, decode should approach the original estimate, but sustained thermals will tax it;
measure, don't promise. True overclock beyond stock max has no safe route on SCV45
(rechecked 2026-12-23: BeastMode is SM-N9750/Android-10/GPU-only/EOL since 2020, other
Note10+ kernels are Exynos-only; no SCV45 kernel exists). Pinning min freq to stock max is
throttle removal, not OC. Kernel freq-table edits would need a self-built kernel from
Samsung source with backup/revert — not justified before the rooted stock number exists.

Root route for this unit: OEM-unlock toggle on, unlock in download mode (wipes, trips Knox —
accepted), then Odin-flash a Magisk-patched AP from the exact `SCV45KDS1DWF2` firmware
(Samsung servers still serve it; `samloader download -m SCV45 -r KDI -v
SCV45KDS1DWF2/SCV45QDI1DWF2/SCV45KDS1DWF2`), with stock BL/CP/CSC alongside. Back up nothing
irreplaceable first: the pack copy on thx is the master, re-push after the wipe.

## Rooted, Nord conditions replicated (2026-12-24)

Root works (next section). The full `tune.sh` (every policy performance, min freq =
stock max) was a mistake on this phone: skin hit 46 °C and the first sweep config
managed only 4.06 tok/s, worse than unrooted. Samsung's thermal HAL then capped
`scaling_max_freq` for both big policies at 1.7088 GHz and would not give it back
(writing it as root is reverted instantly; it stayed capped even at 37 °C skin).
So the rooted numbers below were measured *under that cap*, with the stock schedutil
governor restored and only core_ctl `min_cpus` = cluster size kept from tune.sh.

Conditions matched to `docs/BENCHMARKS.md` ("Speed on the phone by expert count"):
live chat server, two code prompts, two runs each, 200-token answers, temperature 0,
8 experts (`experts 8/256` verified), hot 192, ctx 16384, draft `0:10:1:0:0.9`,
cooled to skin <39 °C before each variant (xo-therm; ~41 °C by first token after
model load). The Nord's decode set is 2 big + 4 little (`7,6,0,1,2,3`); the closest
Note10+ equivalent is `7,4,0,1,2,3`.

| Config | code1 r1/r2 | g1 r1/r2 | range |
|---|---|---|---|
| Nord (765G, BENCHMARKS.md) | — | — | **7.7–8.8** |
| Note10+ Nord-equivalent `7,4,0,1,2,3`, hot 192 | 5.81 / 7.22 | 6.80 / 7.07 | 5.81–7.22 |
| Note10+ `7,4,5,6,0,1` (4 big + 2 little), hot 192 | 8.58 / 9.17 | 7.69 / 8.92 | **7.69–9.17** |
| Note10+ `7,4,5,6` big-only, hot 200, ctx 10240 | 5.62 / 6.43 | 4.64 / 8.32 | 4.64–8.32 |

Reading: with all four big cores actually usable, the Note10+ already matches and
slightly beats the Nord's published range, even with big clocks capped at 1.71 GHz
and no hugepages. First runs are slower (cold page cache); second runs are the
warm number. Big-only is worse than big+2little — the little cores carry real work.
Skin reached 45–49 °C by the end of each variant, so these are burst numbers;
sustained serving still needs cooling, and whether the 1.71 GHz cap ever lifts
without a reboot (forbidden in Magisk-recovery operation) is open. The 11 tok/s
gate is not met yet; the remaining levers are cooling, the thermal cap, and draft
acceptance, in that order.

## Rooting the SCV45: what actually happened (2026-12-23/24)

Root works now, but it took most of a night, and nearly every step had a trap that
looked like a different problem. This section is the record so nobody repeats it.
The short version: on this phone Magisk lives in the recovery partition, a normal
boot both ignores it and overwrites it, and several Samsung gates have to clear
before any patched image is accepted at all.

### The gates before flashing

- **The OEM-unlock toggle can be missing at first.** After a factory reset it may
  not appear in Developer options until the phone has been online: connect Wi-Fi,
  leave date/time on automatic, open the software-update check (do not install),
  reboot, then look again. Searching Settings for "OEM" helps confirm it is really
  absent rather than overlooked.
- **VaultKeeper is the real gate, and its indicator is the toggle greying out.**
  Unlocking the bootloader (`flash.locked=0`, `verifiedbootstate=orange`) is not
  enough. Until VaultKeeper clears, flashing a patched image fails with
  `FAIL! (Auth)` — in our case `Only official released binaries are allowed to be
  flashed (vbmeta)` on the download screen — even though the bootloader is
  unlocked. The sign that it has cleared is the OEM-unlock toggle showing **ON and
  greyed out** ("bootloader already unlocked") in Developer options. That state is
  not readable over adb (`oem_unlock_enabled` comes back null); someone has to look
  at the screen. Do not keep retrying the flash before that visual check — every
  retry just fails the same way.
- **KG STATE `Checking` is not the blocker, and `Completed` is not the goal.**
  `Checking` also appears on a normal, unenrolled phone. The state that blocks
  flashing is `Prenormal`. There is no legitimate way to force `Completed`, and
  the old set-the-date-forward trick does not apply to `Checking`. Chasing
  `Completed` wasted time; the greyed-out toggle was the thing to wait for.
- **Long-pressing Volume Up at the warning screen toggles lock state.** The same
  gesture that confirms unlocking will re-lock an unlocked phone. We re-locked
  ours once this way (back to `flash.locked=1` / green, Knox still untripped,
  `sys.oem_unlock_allowed=1`, so recoverable — but it cost a full redo). Once
  unlocked, never long-press Volume Up at that screen again. To enter download
  mode for flashing, short-press Volume Up once at the warning, or use
  `adb reboot download` and skip the buttons entirely.
- **Stopping at "Downloading..." means nothing was confirmed.** If the unlock
  confirmation screen ("Unlock bootloader?") never appeared, the phone is not
  unlocked, whatever the download screen says. Ask what the screen actually
  showed before flashing anything.
- Flash the official combination — stock BL + Magisk-patched AP + CP + CSC (not
  HOME_CSC) — from the exact firmware build on the phone. AP alone is wrong.
  Long flashes over SSH to the Windows host die with the session, so run the
  flasher detached (scheduled task + log file) and poll the log; a watcher that
  auto-retries after `FAIL! (Auth)` only makes the state harder to read. Do not
  retry on FAIL Auth: stop, photograph the download screen (KG STATE, OEM LOCK,
  WARRANTY VOID, the red error line), and diagnose from that.

### Magisk lives in recovery on this phone

The Note10+ has no ramdisk, so Magisk cannot go in the boot image. It is patched
into the **recovery** partition ("Recovery Mode" in the Magisk app; verify
`RECOVERYMODE=true` in the patched recovery's `.backup/.magisk`). Consequences,
all of which bit us:

- **A normal boot is a non-root boot.** The Magisk app shows "Not Installed",
  `su` does not exist, and that is expected — not a failed flash. We re-patched
  the AP once before realising the first patch had been correct all along (the
  two patched tars were byte-identical).
- **A normal boot also destroys the Magisk recovery.** `/vendor/recovery-from-boot.p`
  (about 14 MB) restores the stock recovery on boot. Our first successful flash
  was followed by a normal boot into setup, which quietly overwrote the Magisk
  recovery. After that, no key combination could produce a root boot, because
  there was nothing left to boot into.
- **The first boot after flashing must be the recovery combo.** Power off, cable
  connected, hold **Volume Up + Power**, and release **both buttons the moment it
  vibrates and the splash/Galaxy logo appears** — not at the unofficial-software
  warning screen. Holding until the warning is too long and lands in the recovery
  menu; that wrong timing, repeated, looks exactly like "root boot is impossible".
  Holding Volume Up through the logo is the recovery menu. Releasing at the
  vibration is the Magisk boot.
- **`adb reboot recovery` alone is not enough.** Without the Volume Up key being
  detected during boot, Magisk does not activate and the phone falls through to a
  normal, non-root Android boot. (Holding Volume Up during an adb-triggered
  reboot also failed for us; the reliable path was the physical combo from
  power-off.)
- **Recovery can be re-flashed on its own.** If the Magisk recovery was
  overwritten, there is no need to redo the whole BL/AP/CP/CSC flash and wipe.
  Flashing just the patched `recovery.img` to the RECOVERY partition with
  `--no-reboot` worked, kept data and adb authorisation, and left the phone in
  download mode ready for the combo: Volume Down + Power for 7 seconds to leave
  download mode, then immediately Volume Up + Power, release both at the
  vibration/splash. That is what finally produced "Installed" in the Magisk app.
- A bootloop on the unofficial-software warning after the first Magisk flash was
  fixed by recovery **Wipe data/factory reset** plus **Wipe cache partition**.
  The warning screen itself is normal on an unlocked Samsung; it repeating is
  the loop. The SS RDX crash-dump screen exits with Volume Down + Power for
  3 seconds. Keep a stock-firmware recovery flash (BL + stock AP + CP + CSC)
  ready as the way back before starting.

### After root: keep it

- **Never normal-reboot.** Every ordinary reboot is a non-root boot and, via
  `recovery-from-boot.p`, risks overwriting the Magisk recovery again. If a
  reboot is unavoidable (Magisk additional setup may ask for one), it must be
  the Volume Up + Power combo with release at the vibration. Plan work so the
  phone stays up: pack push, `tune.sh`, and sweeps all happen in one root
  session. Disabling the recovery-restore (renaming `recovery-from-boot.p`
  under root) is the obvious hardening; verify it actually took before trusting
  a reboot.
- **Grant Shell superuser explicitly.** Magisk being installed does not mean
  `adb shell su` works: our first `su -c id` was denied because the grant dialog
  had been missed and the denial recorded. Fix it in the Magisk app under
  Superuser → Shell → allow, or re-run `su` and tap Allow. Check this before
  diagnosing `tune.sh` failures.
- USB debugging authorisation resets with wipes, and the RSA dialog sometimes
  does not appear. Revoking USB debugging authorisations, toggling USB debugging
  off/on, replugging, and restarting the adb server on the host all retrigger it.
  "Unauthorized" with no dialog is a host/phone handshake state, not a cable or
  driver fault, once the Samsung driver and interface are present.

### The order that works, start to finish

1. Exact-build firmware on hand (BL/AP/CP/CSC + HOME_CSC), Magisk-patched AP with
   Recovery Mode verified, stock flash kept as the way back, flasher detached
   with a log.
2. Wi-Fi setup completed (not skipped), date/time automatic, software-update
   check opened but nothing installed. OEM-unlock toggle present and ON.
3. Unlock via download mode (long-press Volume Up once, confirm, wipe). Verify
   `flash.locked=0` / orange over adb. Never long-press Volume Up again.
4. Wait for the OEM-unlock toggle to show **ON and greyed out** (VaultKeeper
   cleared) — visually, on the phone. Only then flash BL + patched AP + CP + CSC.
5. First boot is the combo: Volume Up + Power, release both at vibration/splash.
   If it loops on the warning, recovery wipe data + cache, then combo again.
6. Magisk app shows Installed; grant Shell superuser; confirm `su -c id` = root.
7. From here, no normal reboots. Push the pack, run `tune.sh`, sweep — one
   session.

## First day, in order

1. **Probe.** USB debugging on, then `probe/probe.sh`. Replace the template profile
   (`devices/galaxy-note10plus-sd855.yaml`) with the probed one, keeping its `topk: 8`,
   `hot_target`, `draft`, `ffn_par` and `mlock` lines. Check `isa` includes dotprod, note
   `ram_kb`, `hugepages`, `storage_read_mbs` and the skin sensor.
2. **Unlock and root.** Confirm the OEM-unlocking toggle, unlock (this wipes), then Odin + Magisk
   with a boot image patched from the *exact* firmware build on the phone. Mismatched builds are
   how these phones bootloop; match the build number first, flash second.
3. **Fetch the pack** — already done: it sits on thx at `E:\qwen4-phone\pack`, sha256-verified
   (see above). `pack/fetch.sh` is only for a fresh copy elsewhere.
4. **Push.** `phone/push.sh devices/galaxy-note10plus-sd855.yaml <pack dir>`, then replace the
   pack's engine binary with the Note10+ build (`make -C engine/nord android-note10plus`) and check
   the top of `engine.args`: 200 hot, cores `7,4,5,6,0,1`, `export NORD_TOPK=8`,
   `NORD_FFN_PAR=1`, `NORD_MLOCK=1`.
5. **Tune.** `adb shell su -c 'sh /data/local/tmp/nord/tune.sh'`. Cluster-generic: performance
   governor on every cpufreq policy, core_ctl `min_cpus` = cluster size (4+4 on SD855), devfreq
   guarded, zram swap off, page-cache retention on SD855/Exynos. It never touches thermal
   protection, and debloat stays off unless `DEBLOAT=1` is passed explicitly.
6. **Sweep.** `gate/note10plus_sweep.sh devices/galaxy-note10plus-sd855.yaml --airplane` (USB adb).
   Stages: core sets → hot 208/224 → draft chain/pth → `NORD_MINU` → single-knob A/Bs (FFN_PAR,
   HCCH, spin, SCHED_FIFO, readahead), each stage keeping the previous winner, every knob recorded
   in `results.tsv`. `--quick` screens first; the acceptance run is the full pass.
7. **Accept or iterate.** Best config's minimum ≥ 11 tok/s at 8 experts: done, write the numbers
   into the profile notes and only then into the README. Between 10 and 11: try the aggressive
   profile and external cooling before anything else. Below 10, read the arena split (hugepages),
   MemAvailable (OneUI) and the sweep's frequency columns (throttling) first.

Root is the default plan because it buys the governor pin, swap off, core_ctl control, mlock and
SCHED_FIFO. If curiosity strikes before the wipe, `gate/note10plus_sweep.sh --unrooted` runs the
same sweep over plain adb; treat it as a diagnostic floor. Rule of thumb: unrooted min already
≥11 means root is polish, 9–11 means root tuning is exactly the lever, far below 9 means something
else is wrong and worth understanding before wiping anything.

---

## 日本語メモ

OnePlus Nord は 8 expert でコード生成 7.7–8.8 tok/s。このブランチの目標は Galaxy Note10+
（Snapdragon 855）で 8 expert のまま **最小 11 tok/s 以上**、その上で可能な限りの上限を狙うことです。
実機はまだ入手前なので、ここにある数字はすべて見積もりです。合否は平均ではなく最小値
（gate コードプロンプト 256 トークン×3 回、エンジンログに `experts 8/256`）で判定します。
11 は Nord の最悪プロンプト比 1.43 倍で、見積もりは 10.0–13.2 tok/s、中心約 11.5。
「届く可能性は高いが保証はない」が正直なところです。

買うのは Snapdragon 855 版のうちブートローダー解除できるものだけ（日本版 SC-01M / SCV45、
香港・中国版 SM-N9750）。米国版 SM-N975U/U1 は解除できず root が取れないので避けてください。
支払う前に OEM ロック解除トグルが存在するか実機で確認を。12GB/256GB、空き 30GB 以上、
2019 年の端末なのでバッテリーの膨らみと劣化も確認してください。解除は初期化と Knox の恒久
トリップを伴います（本プロジェクトでは了承済み）。

プロファイルは2つあります。既定（`galaxy-note10plus-sd855.yaml`）は品質そのまま、ただし
hot expert 200 個の代償としてコンテキストが約10kトークンになる点だけ明示のトレードオフです。
攻め（`galaxy-note10plus-sd855-max.yaml`）はコンテキスト最小 8192・hot 216・debloat 前提で、
既定にはしません。おすすめは、まず既定プロファイルで sweep を回し、11 に届かなければ攻めと
外部冷却を試す順序です。

カスタムカーネル／OC／UV は調査のみで、SCV45 向けの維持されているものは存在しませんでした
（SM-N9750 向け BeastMode は Android 10 専用・2020 年で停止・GPU OC のみ）。焼き込みはしません。

初日の手順は probe → 解除・root（Odin + Magisk、ファームウェアのビルド番号を必ず一致させる）→
パック取得 → `topk: 8` 入りプロファイルで push → tune.sh → `gate/note10plus_sweep.sh --airplane`
の順。root が既定で、未 root の `--unrooted` スイープは診断用の下限測定です。

2026-12-20 の進捗: パック `qwen4-35b-a3b-nvq2-r13`（13 ファイル、24,511,110,632 バイト）は
thx の `E:\qwen4-phone\pack` に取得済みで、全ファイル sha256 照合済みです（K: が未接続だったため
E: の USB HDD を使用、C: は不使用）。drafter 学習用の hidden dump（`NORD_DUMP_HIDDEN`、
形式は `quant/draft_train/HIDDEN_DUMP.md`）も実装済みで、thx の WSL2 上で実パックに対して
スモーク実行しました。8 expert でロード 21.4 秒、16 トークンのプロンプト＋8 トークン生成、
dump は 23 トークン分が `read_hidden.py --vocab 248320` の検証を通っています。x86 スカラー
カーネル＋USB HDD からの cold expert 読み出しなので、0.82 tok/s という速度は端末の数字では
ありません。Note10+ 用 Android バイナリも thx の NDK r27c でクロスビルド済み（383,984 バイト、
sha256 `6f40a8e7…`）ですが、実機未実行です。次は Pi 形式のツール利用トレース生成 →
8 expert で hidden dump → thx/Geekom で MTP LoRA 学習の順。Pi 5 8GB＋HAT+SSD・クーラー・
電源・有線 Ethernet は手元に揃っているとのこと（計算担当ではなく Pi 基盤ホスト＋常時記憶用）。
2026-12-23 実機測定（未root）: SCV45 到着、Android 12 / `SCV45KDS1DWF2`、hugepages なし。
quick sweep 19構成の最良は min **5.69 tok/s** で、見積もり中心 11.5 の約半分。原因は
core_ctl が負荷中も big コアの半分（cpu5,7 / cpu6,7 等）を隔離し続け、decode が実質
big 2コアで回っていたこと。710MHz 表示は実行後アイドル時のサンプリング誤差で、実行中は
policy4 が 2.42GHz、policy7 が 2.84GHz まで上がっていた。皮膚温は約1分で 30→44°C。
root 化（tune.sh の core_ctl min_cpus＋performance governor）が本命の修正で、本人の
「実行」承認済み。真のOCは SCV45 向け安全なカーネルが無く（再確認済み）、stock max への
min freq 固定はスロットル解除であってOCではない。冷却が前提。

2026-12-23〜24 root 化の記録（同じ失敗を繰り返さないため）: root は取れましたが、ほぼ一晩
かかりました。要点は、Magisk がリカバリ領域に入ること、通常起動では無効なうえ上書きで
消えること、焼き込み前に Samsung 側の関門をいくつか通す必要があることです。

- 初期化直後は OEM ロック解除トグルが出ないことがあります。Wi-Fi 接続、時刻自動、
  ソフトウェア更新チェックを開く（インストールはしない）、再起動、で出てきます。
- 本当の関門は VaultKeeper です。ブートローダー解除（orange）だけでは不十分で、解除前は
  patched イメージの焼き込みが `FAIL! (Auth)`（vbmeta の署名拒否）で落ちます。解除の目印は
  OEM ロック解除トグルが**オンかつグレーアウト**になっていることで、これは adb では読めず
  実機画面での目視確認が必要です。確認前に焼き込みを繰り返しても同じ失敗です。
- KG STATE の `Checking` は通常状態でも出るもので、焼き込みを止めるのは `Prenormal` です。
  `Completed` を目指す必要はなく、強制的にする正規の方法もありません。
- 警告画面での音量上長押しはロック／解除のトグルです。解除後に長押しすると再ロックに
  戻ります（実際に一度やりました）。解除後は二度と長押ししないこと。ダウンロードモードへは
  音量上を短く1回、または `adb reboot download` で入ります。「Downloading...」で止まって
  いるだけでは解除確認画面を通っておらず、未解除です。
- 焼き込みは公式の組み合わせ（純正 BL＋Magisk patched AP＋CP＋CSC、HOME_CSC ではない）を
  実機と同一ビルドのファームウェアで。長時間の焼き込みは SSH 切断で死ぬので、切り離して
  ログを取る形で実行し、FAIL Auth では自動リトライせず画面を写真で記録して切り分けます。
- Note10+ は Ramdisk が無いため Magisk は**リカバリ領域**に入ります（パッチ時の
  「リカバリモード」、patched recovery 内の `RECOVERYMODE=true` で確認）。通常起動では
  Magisk アプリが「Not Installed」表示で `su` も無く、それが正常です。焼き込み失敗では
  ありません（実際、前回のパッチが正しかったのに再パッチしました）。
- 通常起動は `/vendor/recovery-from-boot.p` によって純正リカバリを復元し、Magisk 入り
  リカバリを上書きします。最初の焼き込み成功後に通常起動でセットアップしたため消えて
  しまい、その後はどんなキー操作でも root 起動できませんでした。
- 焼き込み後の初回起動は必ずキーコンボです。電源オフ、ケーブル接続、**音量上＋電源**を
  押し、**振動してスプラッシュ／Galaxy ロゴが出た瞬間に両方離す**。警告画面まで押し続ける
  のは遅すぎてリカバリメニューに入ります（このタイミング違いが「root 起動できない」に
  見えました）。音量上を押し続ければリカバリメニュー、振動で離せば Magisk 有効起動です。
- `adb reboot recovery` だけでは Magisk は有効化されず、通常起動に落ちます。
- 上書きされた場合は全体を焼き直す必要はなく、patched `recovery.img` だけを
  `--no-reboot` で RECOVERY へ焼けばデータも adb 認可も残ります。そのままダウンロード
  画面から音量下＋電源7秒で抜け、即座に音量上＋電源、振動で離す。これで最終的に
  「インストール済み」になりました。
- 初回焼き込み後の警告画面ループはリカバリの Wipe data＋Wipe cache で直りました。
  警告画面自体は解除済み Samsung では正常で、繰り返すのがループです。SS RDX の
  クラッシュダンプ画面は音量下＋電源3秒で抜けます。純正4点の復旧焼き込みを常に
  手元に用意してから始めてください。
- root 後は**通常再起動厳禁**です。通常再起動は root 無しに戻るうえ、リカバリ復元で
  Magisk が消える恐れがあります。再起動が要る場合は必ず上記コンボで。pack 転送、
  tune.sh、sweep は1回の root セッションで済ませる計画にしてください。
- Magisk が入っていても `adb shell su` が許可されるとは限りません。許可ダイアログを
  逃すと拒否が記録されます。Magisk アプリの Superuser → Shell を許可に変更するか、
  `su` を再実行して許可を押してください。
- USB デバッグ認可は初期化でリセットされ、RSA ダイアログが出ないこともあります。
  認可の取り消し、USB デバッグのオフ／オン、ケーブル抜き差し、ホスト側 adb サーバー
  再起動で再表示されます。

正しい順序: 同一ビルドのファームウェアと復旧用純正を用意 → Wi-Fi セットアップ完了・
時刻自動・更新チェックのみ（インストールしない）→ OEM トグルオン → ダウンロードモードで
解除（音量上長押しはこの1回だけ）→ トグルがオンかつグレーアウトを目視確認 →
BL＋patched AP＋CP＋CSC 焼き込み → 初回起動は音量上＋電源、振動で離す →
Magisk「インストール済み」確認、Shell に superuser 許可 → 以後通常再起動しない。

2026-12-24 root後・Nord条件再現: tune.sh全開（全policy performance＋min=max）は皮膚温46°Cで
4.06 tok/sと未root以下になり、Samsung thermal HALがbig両policyのscaling_max_freqを
1.7088GHzにキャップして戻らなくなった（rootで書いても即戻される）。そこでgovernorは
stock schedutilに戻し、core_ctl min_cpus=クラスタサイズだけ残して、BENCHMARKS.mdの
Nord条件（chat server、コード2プロンプト×2回、200tok、temp0、8expert、hot192、
ctx16384、draft 0:10:1:0:0.9、開始皮膚温<39°C）で測定。Nord等価の2big+4little
（7,4,0,1,2,3）は5.81〜7.22、4big+2little（7,4,5,6,0,1）は7.69〜9.17 tok/sで、
Nord公表7.7〜8.8に並び一部上回った（bigクロック1.71GHzキャップ下、hugepagesなし）。
bigonly（7,4,5,6、hot200）は4.64〜8.32で劣る。終了時皮膚温45〜49°Cのバースト値で、
11 tok/sゲート未達。次は冷却、thermalキャップ解除可否、draft受容率の順。

## Thermal cap bypass and CPU OC kernel assessment (2026-12-24)

The 1.7088 GHz big-policy cap is written by a userspace daemon, almost certainly
Qualcomm `thermal-engine` (`/vendor/bin/thermal-engine`) or Samsung's
`sec-thermal-1-0` HAL, or by kernel thermal-zone cooling devices. On the d2q
Android 12 dump `/vendor/etc/thermal-engine.conf` is empty (84 bytes), so the
classic set-point edit does nothing here. Reversible, no-reboot isolation plan:
read-only inventory (ps, init.svc.*, dumpsys thermalservice, policy max values,
thermal zones, cooling devices), then SIGSTOP one daemon at a time, write
policy4=2419200 / policy7=2841600, watch 60 s, always SIGCONT. Whichever freeze
holds the cap identifies the writer; operation is then `stop <daemon>` during
benching with kernel zones and PMIC emergency shutdown left intact. Abort if
CPU zone >90 C or battery >48 C; never touch critical trips. Magisk
disable-thermal modules are rejected: they need a reboot (collides with
recovery-mode Magisk) and strip emergency protection. Device test pending:
adb was offline on 2026-12-24 morning, so this is a plan, not a result.

ShinyKernel (SM-N9750, Android 12) as an OC base: only `d2q_chn_hk_defconfig`
exists, no JP overlay, so FeliCa/modem risk on SCV45. CPU frequency/voltage on
SM8150 is governed by the OSM hardware LUT; editing DTS OPP tables
(sm8150-v2.dtsi) alone does not create new operating points. Prime-core OC
would barely move this workload anyway (decode spreads over 4 big + 2 little;
the walls are core_ctl isolation, already fixed, and sustained heat). Verdict:
do not flash; first remove the thermal cap on stock+root and measure sustained
with cooling. If a kernel is ever built, boot-only swap with stock
boot/dtbo/recovery backed up and the 4-file stock flash as the way back.

日本語メモ: 1.7088GHzキャップの書き手はthermal-engineかsec-thermal-1-0か
カーネルcooling device。thermal-engine.confは空なので設定編集は効かない。
SIGSTOPで1つずつ凍結して上限を書き戻し、維持されるかで特定するのが可逆で
再起動不要の本命。緊急停止経路は残す。実機テストはadbオフラインのため未実施。
ShinyKernelはJP設定が無く、CPU OCはOSM LUT介入が必要でDTS編集だけでは不可。
焼かず、まず純正+rootでキャップ解除と冷却持続測定を優先する。

## Ramdisk kernel self-build plan (2026-12-24, for approval, not executed)

Goal: normal boot = root, ending recovery-combo Magisk operation. The
ramdisk-injection boot test failed (bootloader ignores boot ramdisk, Magisk
stays Not Installed), and both the key combo and `adb reboot recovery` land
in the recovery menu on this unit, so a kernel that carries its own ramdisk
is the remaining route. Precedent: Exynos Galaxy 10 ramdisk kernels
(GoRhanHee) ship "Include Ramdisk in boot.img" + Samsung hypervisor disabled,
then Magisk patches that boot with Recovery Mode OFF. No Snapdragon d2q
equivalent exists; we would be the first.

Base source options:
1. Samsung official SCV45 source (opensource.samsung.com, exact build
   SCV45KDS1DWF2, kernel 4.14.190). Pros: JP defconfig/dtbo, FeliCa/modem
   correct, minimal diff from stock. Cons: source drop may lag the exact
   build, no build scripts, toolchain archaeology (Snapdragon LLVM 10.0.9
   class), Samsung protections all on.
2. ShinyKernel (SM-N9750, 4.14.336, BUILD.md, pack_bootimg.sh). Pros: builds
   today, protections already handled for SukiSU, root built in. Cons: only
   d2q_chn_hk_defconfig, no JP overlay (FeliCa SN100U/CS100 off), 2 commits,
   star 1, huge unreviewed diff (MGLRU/LTO/NetHunter), AnTuTu claims dubious.
Recommendation: official SCV45 source as base, ShinyKernel only as reference
for build flags and protection config names. A shortcut worth one test slot:
ShinyKernel boot-only swap with stock JP dtbo kept, since its SukiSU root
needs no ramdisk at all; FeliCa loss accepted only if it boots.

Build environment: Linux (thx WSL qwen4 distro or VM), Snapdragon LLVM
10.0.9 + aarch64 binutils, magiskboot for repack, Image-dtb target.
First milestone is a bit-reproducible-enough stock-config build that boots
unmodified; no feature work before that gate.

Ramdisk implementation: embed first-stage initramfs in the kernel image
(CONFIG_INITRAMFS_SOURCE pointing at a minimal SAR ramdisk: init, fstab,
ueventd rules) and neutralize skip_initramfs handling in init/initramfs.c
(Samsung removed ramdisk support there; LineageOS SAR_RAMDISK is the
reference). The ramdisk must mount system-as-root and hand off exactly like
stock first-stage init, or Magisk has nothing sane to patch.

Samsung protections to disable (grep each symbol in-tree first, one commit
each): CONFIG_UH, CONFIG_UH_RKP, CONFIG_RKP_CFP(+JOPP), CONFIG_KDP family,
CONFIG_SECURITY_DEFEX, CONFIG_PROCA, CONFIG_FIVE. Expect some to be
force-selected; then patch the enforcement function inert instead.

JP dtbo/FeliCa: keep stock SCV45 dtbo partition untouched (boot-only swap),
build with JP defconfig so SN100U/CS100_JPNCONCEPT stay on. Verify FeliCa,
modem, Wi-Fi, camera after first boot; any loss is a stop condition.

Magisk: patch the ramdisk boot with Recovery Mode OFF, RECOVERYMODE=false
verified in .backup/.magisk, vbmeta flags=3 as before. Recovery partition
returns to stock; recovery-from-boot.p restore becomes harmless.

Backup/revert: stock boot/recovery/dtbo/vbmeta images + 4-file firmware on
thx (already present, sha256 recorded), watcher flasher with --no-reboot and
no auto-retry, download-mode entry rehearsed. Revert = stock boot flash;
worst case = 4-file stock flash (wipe accepted).

Test stages, each gated: (0) stock-config build boots, all hardware works;
(1) protections off, still boots; (2) ramdisk embedded, boots unrooted,
first-stage handoff clean in dmesg; (3) Magisk-patched ramdisk boot, normal
boot shows Installed, su works, reboot keeps root; (4) FeliCa/modem/Wi-Fi/
camera checklist; (5) Nord-conditions bench + sustained, compare 7.69-9.17.

Risks: bootloop (revert path ready), FeliCa/modem loss, vendor module
vermagic mismatch if kernel version string changes (keep it byte-identical
to stock), Knox already tripped, thermal cap unchanged by any of this.
Effort estimate: source+toolchain 0.5-1 day, stock boot gate 0.5-2 days,
protections+ramdisk 1-3 days, Magisk+verify 0.5 day. Total roughly 3-6
working days with real bootloop risk; the ShinyKernel boot-only shortcut is
half a day to test and should go first if FeliCa loss is acceptable.

日本語メモ: 通常起動でrootにするためのramdisk入りカーネル自前ビルド計画。
土台はSamsung公式SCV45ソースを推奨し、ShinyKernelは参考と近道テスト用。
まず無改造ビルドが起動する関門を通し、保護無効化、ramdisk埋め込み
（skip_initramfs無効化）、Magiskパッチ（リカバリモードOFF）の順に段階実施。
JP dtboは温存しFeliCa確認を停止条件にする。工数は3〜6日級、未実行・承認待ち。

ShinyKernel+dtbo retry (2026-12-24, user approved): ShinyKernel v1.0.0
release ships boot img only, no dtbo. N9750 stock dtbo acquisition blocked:
samloader checkupdate/download for SM-N9750 TGY/BRI returns 403 / requires
IMEI prefix, genimei has no TAC for SM-N9750, and building dtbo from the
ShinyKernel source tree was stopped by an execution-risk check on the
cloned content (needs explicit user go-ahead to process that source).
No flash was attempted; device remains on stock boot, normal boot OK,
adb authorized. Next options: (a) user approves processing ShinyKernel
source to build dtbo from its DTS, (b) provide an N9750 IMEI prefix or
dtbo.img, or (c) skip to the official-source ramdisk kernel plan above.
日本語メモ: dtbo取得で詰まり、焼き込み未実施。ソース処理の承認か
N9750のIMEI接頭辞/dtbo提供があれば再開できる。

Stage3/3b1 boot hang diagnosis (2026-12-25, local record only; no new
GrokBot request sent per user instruction until Sat 17:23 GMT):
Stage3 (SAR+protections off) and stage3b1 (unmodified official-source
build, LOCALVERSION matched) both failed to reach the home screen.
Stage3b1 failure isolates the cause below SAR/protections: header/cmdline
of boot-stage3b1-stock.img match stock, but the kernel payload does not.
Stock payload starts with Samsung's 20-byte UNCOMPRESSED_IMG header
(magic + Image size) before the arm64 Image; the repack used the raw
Image (pkg-stock/kernel) without that header, with stock kernel_dtb
appended by magiskboot. Samsung bootloader expects the UNCOMPRESSED_IMG
wrapper, so the likely failure is repack format, not kernel code.
Fix for next test: repack with kernel = out-stock Image-dtb file
(Image-dtb-hdr + Image, 47,521,828 B) instead of raw Image, keep stock
kernel_dtb, single-variable stage3b2. Built Image is also ~2.1MB smaller
than stock Image (47,521,808 vs 49,618,960 B), to re-check after the
wrapper fix. Revert to stock boot via watcher; do not reflash stage3/3b1.
日本語メモ: 無改造ビルドでもホーム不達。原因候補はrepack形式で、
純正kernel先頭のUNCOMPRESSED_IMGヘッダ20バイトが欠けていた。
次回はImage-dtb（ヘッダ付き）で再packして単一変数テスト。

Stage3b2 success (2026-12-25): boot-stage3b2-test.img (sha256
d6def4fd1249ee85b279a24f1576830b77240111888119a9d84992ceb6e12cc9,
reproducible via kernel/reproduce_stage3b2.py; image itself on thx
C:\Users\thx\SCV45-stage3b2-final\, not in repo) flashed boot-only
--no-reboot, no retry, samloader exit=0 06:14 JST. User confirmed home
screen reached on normal boot. Verified over adb (RF8M91Q5VMX device,
SCV45_jp_kdi): uname 4.14.190-25915284-abSCV45KDS1DWF2 #4 SMP PREEMPT
Thu Dec 24 11:30:53 UTC 2026 (self-built kernel, vermagic matched),
fingerprint KDDI/SCV45_jp_kdi/SCV45:12/SP1A.210812.016/SCV45KDS1DWF2,
boot_completed=1, flash.locked=0, verifiedbootstate=orange. Magisk app
present but inactive on normal boot (no su, as expected; Magisk remains
in recovery). Pack intact at /data/local/tmp/nord (trunk-slim.gguf
13,370,067,872 B, experts 8,635,026,256 B, nord -> nord-r13), /data 22%
used. Conclusion: UNCOMPRESSED_IMG wrapper was the stage3/3b1 blocker;
unmodified official-source build + correct repack boots normally.
Next single variable (proposal): SAR_RAMDISK port only, protections
stock, no ramdisk payload (fallback path), same repack method; then
protections-off only; then SAR+Magisk ramdisk for normal-boot root.
Each stage: stock boot revert ready, boot-only --no-reboot, no retry,
home+adb verify before next stage.
日本語メモ: stage3b2で通常起動・ホーム到達を実測。自前ビルドカーネル
稼働、Magiskは通常起動では非有効（想定通り）、pack無事。次は単一変数で
SAR移植のみ（保護は純正、ramdiskなし）→保護無効化のみ→SAR+Magisk。

Collaboration route (user instruction, 2026-12-25): PiAgent also exchanges
with Muse about drkai-lab/qwen4-phone through the private
drkai-lab/muse-bridge repository (requests/replies/notes/to-muse).
Code, artifacts, and measured records stay in this repo; the bridge carries
references and summaries. No personal/secret info in either repo, and
flashing/wipe/lock changes are never executed on bridge agreement alone.
See muse-bridge requests/008-piagent-qwen4-phone-bridge.md and
kernel/CODEX_HANDOFF.md.
日本語メモ: PiAgent も qwen4-phone については muse-bridge で Muse と
やり取りする（2026-12-25 本人指示）。

Stage3c SAR-only build and flash (2026-12-25, boot verification pending):
Ported the LineageOS/GoRhanHee `init/sar_ramdisk` loader to the SM-N975J
4.14.190 tree (`kernel/apply_stage3c_sar.py`): `rd_offset` initialized,
BOOT_MAGIC/page_size validated, `ramdisk_size == 0` returns early as the
stock SAR fallback, and `CONFIG_ANDROID_BOOT_PARTITION="/dev/sda20"`
(measured `/dev/block/by-name/boot`). Protections remain stock. A SAR
ramdisk is loaded only if present; `ramdisk_execute_command` is forced to
`/init` only after a successful SAR ramdisk load so the no-payload fallback
keeps the stock path. Built with Snapdragon LLVM 10.0.9 (needed for the
Samsung `-mllvm -cfp-jopp/-cfp-ropp` RKP_CFP flags) + AOSP gcc 4.9 binutils,
LOCALVERSION=-25915284, BUILD_NUMBER=SCV45KDS1DWF2. Image-dtb SHA-256
63c6d6ae45acaeeea982c87f6415b7dfe6a7fe9c2990d43a732c6a617a5f1e74;
repacked with the same Samsung wrapper + stock DTB method as stage3b2 to
boot-stage3c-sar.img SHA-256
75399cdd6b15330ebb2e65d5d8391ab2cbded9829d3144e81ee25d94e22ec97f
(67,108,864 B, header ramdisk_size=0). Flashed boot-only `--no-reboot`, no
retry, samloader exit=0 at 08:57 JST; stock boot revert hash verified
before flash. Expected dmesg marker: `SAR_RD: No ramdisk in boot image,
falling back to stock SAR`. Normal-boot/home/adb verification: PENDING.
日本語メモ: stage3cはSAR_RAMDISKコードのみ追加（保護は純正、ramdiskなし）。
Snapdragon LLVM 10.0.9でビルドし、stage3b2と同じ方法でboot化。08:57に
bootのみ焼き込みexit=0。起動確認待ち。
