"""Build the SCV45 DWF2 stage 3b2 experiment. No device operations.

Run python3 kernel/build_stage3b2.py with magiskboot on PATH and both
binary inputs checked out in artifacts-stage3b1. Output is experimental.
Structural checks cannot establish bootability or AVB acceptance.
"""
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def verified(name, digest):
    data = (ROOT / "artifacts-stage3b1" / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest,
            f"SHA256 mismatch for {name}. Check checkout and LFS objects.")
    return data


def kernel(boot):
    require(boot[:8] == b"ANDROID!", "Unknown boot format")
    size = struct.unpack_from("<I", boot, 8)[0]
    page = struct.unpack_from("<I", boot, 36)[0]
    require(page in (2048, 4096, 8192, 16384), "Unexpected page size")
    payload = boot[page:page + size]
    require(len(payload) == size, "Truncated kernel")
    return payload


def main():
    stock = verified("boot-stock.img",
                     "683c6e91ee1db726f5b94bb1d37324cd799834891e44060a489a1c7ccf1b50e2")
    image = verified("Image-dtb",
                     "d567477aa95fcee3495682c38cd6382dc439ce2e08113e9ea38b1bbefc1a8fc2")
    original = kernel(stock)
    for data in (original, image):
        require(data.startswith(b"UNCOMPRESSED_IMG"), "Missing Samsung header")
        require(data[20 + 56:20 + 60] == b"ARM\x64", "Unexpected arm64 Image offset")
    require(len(image) == 47521828, "Unexpected Image-dtb length")
    tool = shutil.which("magiskboot")
    require(tool, "magiskboot required on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "stock.img").write_bytes(stock)
        subprocess.run([tool, "unpack", "stock.img"], cwd=work, check=True)
        dtb = (work / "kernel_dtb").read_bytes()
        require(dtb.startswith(bytes.fromhex("d00dfeed")) and original.endswith(dtb),
                "Extracted DTB differs from stock payload suffix")
        require(len(original) - len(dtb) == 49618960 + 20, "Unexpected stock split")
        # Image-dtb already includes the Samsung wrapper. Append the stock DTB once.
        (work / "kernel").write_bytes(image)
        subprocess.run([tool, "repack", "stock.img", "test.img"], cwd=work, check=True)
        result = (work / "test.img").read_bytes()
    require(len(result) == len(stock), "Unexpected boot partition size")
    require(kernel(result) == image + dtb, "Repack changed wrapper, kernel or DTB")
    # Compare legacy boot parameters and both cmdline fields, skipping size and ID.
    require(result[12:576] == stock[12:576] and result[608:1632] == stock[608:1632],
            "Unexpected boot parameters")
    output = ROOT / "boot-stage3b2-test.img"
    with output.open("xb") as stream:
        stream.write(result)
    print(hashlib.sha256(result).hexdigest(), output, "(untested on device)")


if __name__ == "__main__":
    main()
