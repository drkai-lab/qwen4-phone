"""Reproduce the SCV45 DWF2 experiment from the two adjacent stock inputs.
Run python kernel/reproduce_stage3b2.py. Never flashes a device.
Stock signature metadata is retained, not re-signed. Boot unverified.
"""
import hashlib
from pathlib import Path

src = Path(__file__).resolve().parent / 'artifacts-stage3b1'
stock = (src / 'boot-stock.img').read_bytes()
image = (src / 'Image-dtb').read_bytes()
if hashlib.sha256(stock).hexdigest() != '683c6e91ee1db726f5b94bb1d37324cd799834891e44060a489a1c7ccf1b50e2':
    raise SystemExit('Unexpected stock boot')
if hashlib.sha256(image).hexdigest() != 'd567477aa95fcee3495682c38cd6382dc439ce2e08113e9ea38b1bbefc1a8fc2':
    raise SystemExit('Unexpected wrapped Image')

# DWF2 boot v1 has no ramdisk, second stage or recovery DTBO.
page = 4096
old_size = int.from_bytes(stock[8:12], 'little')
old_end = page + old_size
trailer = (old_end + page - 1) // page * page
kernel = image + stock[page + 49618980:old_end]
header = bytearray(stock[:page])
header[8:12] = len(kernel).to_bytes(4, 'little')
header[576:596] = hashlib.sha1(kernel + header[8:12] + bytes(12)).digest()
prefix = header + kernel + bytes(-len(kernel) % page)
# Keep the Samsung marker adjacent to the aligned payload.
result = prefix + stock[trailer:trailer+page] + bytes(trailer-len(prefix)) + stock[trailer+page:]
digest = hashlib.sha256(result).hexdigest()
if digest != 'd6def4fd1249ee85b279a24f1576830b77240111888119a9d84992ceb6e12cc9':
    raise SystemExit('Output differs from THX build')
with open('boot-stage3b2-test.img', 'xb') as output:
    output.write(result)
print(digest, 'boot-stage3b2-test.img')
