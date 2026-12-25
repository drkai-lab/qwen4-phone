"""Repack the stage 3c SAR_RAMDISK (no ramdisk payload) SCV45 test boot image.

Same Samsung UNCOMPRESSED_IMG wrapper + stock header/DTB method as stage3b2.
Run python3 kernel/reproduce_stage3c_sar.py. Never flashes a device.
Stock signature metadata is retained, not re-signed. Boot unverified until
tested on device.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
src = ROOT / 'artifacts-stage3b1'
img = ROOT / 'artifacts-stage3c'
stock = (src / 'boot-stock.img').read_bytes()
image = (img / 'Image-dtb').read_bytes()
if hashlib.sha256(stock).hexdigest() != '683c6e91ee1db726f5b94bb1d37324cd799834891e44060a489a1c7ccf1b50e2':
    raise SystemExit('Unexpected stock boot')
if hashlib.sha256(image).hexdigest() != '63c6d6ae45acaeeea982c87f6415b7dfe6a7fe9c2990d43a732c6a617a5f1e74':
    raise SystemExit('Unexpected wrapped Image')

# DWF2 boot v1 has no ramdisk, second stage or recovery DTBO.
# The stock payload after the built Image is the stock DTB suffix.
page = 4096
old_size = int.from_bytes(stock[8:12], 'little')
old_end = page + old_size
trailer = (old_end + page - 1) // page * page
stock_dtb = stock[page + 49618980:old_end]
kernel = image + stock_dtb
header = bytearray(stock[:page])
header[8:12] = len(kernel).to_bytes(4, 'little')
header[576:596] = hashlib.sha1(kernel + header[8:12] + bytes(12)).digest()
prefix = header + kernel + bytes(-len(kernel) % page)
# Keep the Samsung marker adjacent to the aligned payload.
result = prefix + stock[trailer:trailer + page] + bytes(trailer - len(prefix)) + stock[trailer + page:]
assert len(result) == len(stock)
digest = hashlib.sha256(result).hexdigest()
out = img / 'boot-stage3c-sar.img'
out.write_bytes(result)
print(digest, out)
