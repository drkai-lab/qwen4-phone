# Stage 3b2 artifacts — SCV45 normal-boot success

Device: Galaxy Note10+ SCV45 (SM-N975J), Android 12, build SCV45KDS1DWF2, kernel 4.14.190.

## Files
- `boot-stage3b2-test.img` — 67,108,864 B, SHA-256 `d6def4fd1249ee85b279a24f1576830b77240111888119a9d84992ceb6e12cc9`
  - Unmodified official-source build (`kernel/artifacts-stage3b1/Image-dtb`, with Samsung `UNCOMPRESSED_IMG` wrapper) repacked with stock DTB/header via `kernel/reproduce_stage3b2.py`.
  - Same image generated on THX at `C:\Users\thx\SCV45-stage3b2-final\boot-stage3b2-test.img`; hashes match.
- `reproduce.log` — local reproduction output (hash printed by script).

## Measured result (2026-12-25 JST)
- Flashed boot-only, `--no-reboot`, no retry; samloader exit=0 at 06:14 JST.
- User confirmed home screen on normal boot.
- adb verified: `RF8M91Q5VMX device`, product SCV45_jp_kdi, uname `4.14.190-25915284-abSCV45KDS1DWF2 #4 SMP PREEMPT Thu Dec 24 11:30:53 UTC 2026`, fingerprint `KDDI/SCV45_jp_kdi/SCV45:12/SP1A.210812.016/SCV45KDS1DWF2`, boot_completed=1, flash.locked=0, verifiedbootstate=orange.
- Magisk inactive on normal boot (no su; Magisk remains in recovery) — expected.
- Pack intact at `/data/local/tmp/nord`.

## Conclusion
Stage3 / stage3b1 hang was the missing Samsung `UNCOMPRESSED_IMG` wrapper in repack, not SAR/protections alone. Unmodified official-source build + correct repack boots normally.

## Revert
Stock boot: `kernel/artifacts-stage3b1/boot-stock.img`, SHA-256 `683c6e91ee1db726f5b94bb1d37324cd799834891e44060a489a1c7ccf1b50e2`. Boot-only, `--no-reboot`, no retry. Do not reflash stage3/stage3b1 images.

日本語メモ: stage3b2で通常起動・ホーム到達を実測。原因はSamsung独自ヘッダ欠落だった。
