# Stage 3c artifacts — SCV45 SAR_RAMDISK only (no ramdisk payload)

Device: Galaxy Note10+ SCV45 (SM-N975J), Android 12, SCV45KDS1DWF2, kernel 4.14.190.

## Files
- `Image-dtb` — 47,521,828 B, SHA-256 `63c6d6ae45acaeeea982c87f6415b7dfe6a7fe9c2990d43a732c6a617a5f1e74`
  - Samsung official source SM-N975J_JPN_12_Opensource.zip, `d2q_jpn_kdi_defconfig`
  - Patched with `kernel/apply_stage3c_sar.py` (CONFIG_ANDROID_SAR_RAMDISK=y, CONFIG_ANDROID_BOOT_PARTITION="/dev/sda20"; protections stock)
  - Built with Snapdragon LLVM 10.0.9 (`xootkama/snapdragon-llvm` 10.0.9) + AOSP gcc 4.9 binutils (2.27), `LOCALVERSION=-25915284`, `BUILD_NUMBER=SCV45KDS1DWF2`
  - Kernel version string: `4.14.190-25915284-abSCV45KDS1DWF2`
- `boot-stage3c-sar.img` — 67,108,864 B, SHA-256 `75399cdd6b15330ebb2e65d5d8391ab2cbded9829d3144e81ee25d94e22ec97f`
  - Repacked by `kernel/reproduce_stage3c_sar.py` with the same Samsung `UNCOMPRESSED_IMG` wrapper + stock DTB/header method as stage3b2.
  - boot header `ramdisk_size` is 0 (no ramdisk payload): kernel must log the fallback and boot normally via stock SAR.

## Expected stage 1 behavior
- `SAR_RD: No ramdisk in boot image, falling back to stock SAR` in dmesg.
- Normal boot to home, `uname -r` = `4.14.190-25915284-abSCV45KDS1DWF2`, existing `/data` and pack untouched.

## Flash record
- 2026-12-25 08:57 JST boot-only `--no-reboot`, no retry; samloader exit=0.
- Stock revert ready: `kernel/artifacts-stage3b1/boot-stock.img` SHA-256 `683c6e91ee1db726f5b94bb1d37324cd799834891e44060a489a1c7ccf1b50e2`.
- Boot verification: PENDING.

## Build environment notes (not kernel logic)
- Snapdragon LLVM 10.0.9 is required for the Samsung `-mllvm -cfp-jopp/-cfp-ropp` RKP_CFP flags.
- The 2026 Ubuntu 24.04 WSL lacks python2; `scripts/gcc-wrapper.py` and `scripts/rkp_cfp/*.py` were converted to Python 3 for the build only. `scripts/gcc-wrapper.py` was also changed to text-mode subprocess output. These are toolchain compatibility changes, not part of the SAR patch.

## License
Kernel changes are GPL-2.0 (based on LineageOS/android_kernel_samsung_exynos9820 `init/sar_ramdisk`, Copyright (c) 2021-2024 Tim Zimmermann; `bootimg.h` Apache-2.0 AOSP). Samsung official source remains under its original licenses. Copyright for new files: AppWizz Kai.

日本語メモ: stage3cはSAR_RAMDISKコードだけ入れてramdiskは入れないフォールバック確認用。起動確認待ち。
