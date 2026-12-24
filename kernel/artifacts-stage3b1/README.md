# Stage 3b-1 kernel artifacts (Galaxy Note10+ SCV45 / SM-N975J)

Boot artifacts for the SAR_RAMDISK investigation. See `docs/NOTE10PLUS.md`.

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `boot-stock.img` | 67,108,864 | `683c6e91ee1db726f5b94bb1d37324cd799834891e44060a489a1c7ccf1b50e2` |
| `Image-dtb` | 47,521,828 | `d567477aa95fcee3495682c38cd6382dc439ce2e08113e9ea38b1bbefc1a8fc2` |
| `boot-stage3b1-stock.img` | 67,108,864 | `1f75f525da2f0fcb49f3fc4a87f77aa89fdb18394f61200139551444db508a6e` |

- `boot-stock.img` — stock boot image from Samsung firmware SCV45KDS1DWF2 (recovery/revert reference; boots normally).
- `Image-dtb` — unmodified build output (`out-stock/arch/arm64/boot/Image-dtb`) from Samsung official source SM-N975J_JPN_12_Opensource.zip, Snapdragon LLVM 10.0.9.
- `boot-stage3b1-stock.img` — stage 3b-1 test boot repacked from the unmodified build. **Known-bad: hangs at the Galaxy warning splash, does not reach home** (2026-12-24/25 on-device). Suspected cause: missing Samsung `UNCOMPRESSED_IMG` wrapper header in the repack. Do not flash expecting a boot; kept for diffing against `boot-stock.img`.

## License

The Linux kernel is GPL-2.0. `Image-dtb` and the kernel payload in `boot-stage3b1-stock.img` are built from Samsung's official open-source release for SM-N975J (SCV45KDS1DWF2), distributed under GPL-2.0 and other applicable licenses in that source package. `boot-stock.img` is Samsung's stock firmware component, included as a revert/diff reference; rights remain with Samsung and the respective copyright holders.

---

## 日本語メモ

SAR_RAMDISK調査の段階③b-1成果物。`boot-stock.img`は純正（復旧用、正常起動）、`Image-dtb`は公式ソース無改造ビルド出力、`boot-stage3b1-stock.img`は起動失敗したテストboot（Galaxy警告画面で静止、Samsung独自ヘッダ欠落が主因候補）。差分確認用に保持。ライセンスはカーネル部分GPL-2.0、純正bootはSamsung等の権利者のもの。
