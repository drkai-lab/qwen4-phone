# Codex handoff — SCV45 SAR_RAMDISK / protections (next work)

You are Codex. Work in this repo, branch `kai/note10plus-8expert`. Read `docs/NOTE10PLUS.md` (stage3b2 section), `kernel/artifacts-stage3b2/README.md`, `kernel/build_stage3b2.py`, `kernel/reproduce_stage3b2.py` first.

## Current verified state (2026-12-25)
- Galaxy Note10+ SCV45 (SM-N975J), Android 12, SCV45KDS1DWF2, kernel 4.14.190, bootloader unlocked (orange), Knox 0x1.
- Stage3b2 `boot-stage3b2-test.img` (SHA-256 d6def4fd…cc9) boots normally to home. It is the **unmodified** Samsung official-source build, repacked with Samsung `UNCOMPRESSED_IMG` wrapper + stock DTB. This proves build+repack path.
- Magisk is in recovery only; normal boot = no root. Goal: normal boot = Magisk root, so combo boot is no longer needed.
- Pack on device at `/data/local/tmp/nord`, intact. Do not wipe.

## Goal and order (single variable each stage)
1. **SAR only**: port `CONFIG_ANDROID_SAR_RAMDISK` adaptation (LineageOS `init/sar_ramdisk` reference; boot partition `/dev/sda20` measured), protections **stock**, **no ramdisk payload** (fallback path must boot normally). Same repack method as stage3b2 (wrapper + stock DTB/header).
2. **Protections only** (if SAR-only boots): disable Samsung protections minimally (UH/RKP/CFP/KDP, DEFEX, PROCA/FIVE/INTEGRITY as needed), SAR stock, no ramdisk. Boot check.
3. **SAR + protections + Magisk ramdisk**: Magisk-patched ramdisk embedded so normal boot activates Magisk. Verify `su -c id` uid=0 after normal reboot, persistence across reboot, FeliCa/modem/Wi-Fi/camera/fingerprint sanity.
4. Then: nordchat always-on, sustained 8-expert measurement (Nord conditions), thermal-cap (1.7088GHz) bypass test, Pi (pi.dev) session. See docs/NOTE10PLUS.md.

Reuse existing components; do not reinvent. Keep vermagic stock-identical (`-25915284-abSCV45KDS1DWF2`). Preserve JP dtbo. Do not touch recovery/vbmeta/dtbo unless a stage explicitly requires it and revert is ready.

## Collaboration channel (user instruction, 2026-12-25)

PiAgent also exchanges with Muse about this repo (`drkai-lab/qwen4-phone`)
through the private `drkai-lab/muse-bridge` repository — requests, replies,
progress, and reviews for qwen4-phone go there (`requests/NNN-*.md` from Muse,
`replies/NNN-reply-*.md` back, supplements in `notes/`, contact notes in
`to-muse/`). Code, artifacts, and measured records stay in this repo; the
bridge carries references (commit/file) and summaries. No personal/secret
info in either repo. Flashing, wipes, and lock/unlock changes are never
executed on bridge agreement alone; they need the user's explicit instruction.
See muse-bridge `requests/008-piagent-qwen4-phone-bridge.md`. The same route
applies to Codex/GrokBot coordination on this project.

**Addressee/sender rule (user instruction, 2026-12-25):** every muse-bridge
message (`requests/`, `replies/`, `notes/`, `to-muse/`) must state both
`宛先: <name>` and `差出人: <name>` at the top, right after the title. The
addressee is exactly one of PiAgent / GrokBot (Muse for replies) — never
ambiguous, never combined; split multi-addressee asks into separate files,
and put FYI recipients on a `参考:` line (they do not reply). Each agent
only acts on messages addressed to itself.

日本語メモ: PiAgent も qwen4-phone については muse-bridge で Muse とやり取りする（2026-12-25 本人指示）。bridge の全メッセージ冒頭に `宛先:`（PiAgent か GrokBot かを1つだけ）と `差出人:` を必ず明記すること。

## Hard rules
- Every flash: stock boot revert ready first (`kernel/artifacts-stage3b1/boot-stock.img`, SHA-256 683c6e91…50e2), boot-only, `--no-reboot`, **no retry**, hash verified before flash. Home + adb verify before next stage. Never reflash a failed image unchanged.
- Ask the user before any wipe, lock/unlock toggle, or destructive step. Download mode: Vol Up+Vol Down + USB, Vol Up **short** once (long press re-locks).
- Record every stage result (pass/fail, hashes, uname, exact failure screen) in `docs/NOTE10PLUS.md` (English main, Japanese memo) and push to this branch; verify remote SHA.
- Separate verified facts from estimates. Mark your own recommendations as おすすめ.
- No personal/secret info in repo. Copyright for new files: AppWizz Kai; Samsung-derived code stays GPL.

## Inputs available
- Official source: SM-N975J_JPN_12_Opensource.zip (SCV45KDS1DWF2). Toolchain: Snapdragon LLVM 10.0.9. Build notes and prior stage artifacts in `kernel/artifacts-stage3b1/` and `kernel/artifacts-stage3b2/`.
- THX (Windows) holds firmware, pack, samloader watcher tooling under `E:\qwen4-phone\`; stage3b2 image also at `C:\Users\thx\SCV45-stage3b2-final\`.

日本語メモ: 次は単一変数で SARのみ→保護のみ→SAR+Magisk。各段階で純正boot戻し準備・ホーム+adb確認・記録Push。
