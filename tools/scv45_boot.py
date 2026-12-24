#!/usr/bin/env python3
"""Offline SCV45 stage3b2 check/repack. Never communicates with a phone.

Use matching stock boot.img and the *stock-config* Image-dtb. Android boot
headers v0..2 only. The trailing device trees are always sourced from stock.
"""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

WRAPPER = b'UNCOMPRESSED_IMG'
FDT = b'\xd0\x0d\xfe\xed'
SEANDROID = b'SEANDROIDENFORCE'
ID = slice(576, 608)
STOCK_SHA256 = '683c6e91ee1db726f5b94bb1d37324cd799834891e44060a489a1c7ccf1b50e2'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def u32(buf, off):
    return struct.unpack_from('<I', buf, off)[0]


def split_kernel(kernel):
    """Samsung's LE32 length counts Image only. Never hunt for DTB magic inside Image."""
    require(kernel.startswith(WRAPPER) and len(kernel) >= 20,
            'missing UNCOMPRESSED_IMG header (raw Image / stage3b1?)')
    end = 20 + u32(kernel, 16)
    require(84 <= end <= len(kernel), 'invalid Samsung Image length')
    require(kernel[20 + 56:20 + 60] == b'ARM\x64', 'missing arm64 Image magic')
    trees = kernel[end:]
    pos = 0
    while pos < len(trees):
        require(trees.startswith(FDT, pos) and len(trees) - pos >= 40,
                'invalid data after Image, check Samsung length and appended DTBs')
        size = struct.unpack_from('>I', trees, pos + 4)[0]
        require(40 <= size <= len(trees) - pos, 'invalid appended DTB length')
        pos += size
    return kernel[:end], trees


def boot_id(parts, algorithm):
    digest = hashlib.new(algorithm)
    for part in parts:
        digest.update(part)
        digest.update(struct.pack('<I', len(part)))
    return digest.digest().ljust(32, b'\0')


class Boot:
    """Parse AOSP boot_img_hdr_v0/v1/v2, keeping the original page and section padding."""

    def __init__(self, data):
        require(data.startswith(b'ANDROID!') and len(data) >= 2048, 'expected unpacked Android boot.img')
        page, version = u32(data, 36), u32(data, 40)
        require(version <= 2, 'unsupported boot header version')
        require(page in (2048, 4096, 8192, 16384) and page <= len(data), 'bad page size')
        self.header, self.version = data[:page], version
        sizes = [u32(data, off) for off in (8, 16, 24)]
        if version >= 1:
            require(u32(data, 1644) == (1648 if version == 1 else 1660), 'bad header size')
            sizes.append(u32(data, 1632))
        if version == 2:
            sizes.append(u32(data, 1648))
        self.parts = []
        pos = page
        for i, size in enumerate(sizes):
            if i == 3 and size:
                require(struct.unpack_from('<Q', data, 1636)[0] == pos, 'bad recovery DTBO offset')
            end = pos + size
            aligned = (end + page - 1) // page * page
            require(aligned <= len(data), 'truncated boot section')
            self.parts.append(data[pos:end])
            if i == 0:
                require(not any(data[end:aligned]), 'unexpected kernel page padding')
                self.after_kernel = aligned
            pos = aligned
        self.body = data[self.after_kernel:pos]
        self.tail = data[pos:]

    def algorithm(self):
        if not any(self.header[ID]):
            return None
        for algo in ('sha1', 'sha256'):
            if boot_id(self.parts, algo) == self.header[ID]:
                return algo
        raise ValueError('stock boot ID mismatch or unsupported ID format')

    def android_body(self, kernel):
        """Build the page-aligned AOSP body. Vendor signatures never cover a new kernel."""
        page = len(self.header)
        payload = kernel + bytes(-len(kernel) % page)
        delta = page + len(payload) - self.after_kernel
        require(delta <= 0, 'replacement exceeds stock kernel allocation')
        header = bytearray(self.header)
        struct.pack_into('<I', header, 8, len(kernel))
        if self.version and self.parts[3]:
            off = struct.unpack_from('<Q', header, 1636)[0]
            struct.pack_into('<Q', header, 1636, off + delta)
        algo = self.algorithm()
        if algo:
            header[ID] = boot_id([kernel, *self.parts[1:]], algo)
        data = bytes(header) + payload + self.body
        check = Boot(data)
        require(check.algorithm() == algo and check.parts == [kernel, *self.parts[1:]]
                and check.body == self.body, 'repack verification failed')
        return data

    def repack(self, kernel):
        footer = self.tail
        if footer.startswith(SEANDROID):
            footer = footer[len(SEANDROID):]
            if footer.startswith(b'\xff' * 4):
                footer = footer[4:]
        require(not footer.strip(b'\0'), 'AVB/signature or unknown trailer: use --avbtool and --key for SCV45KDS1DWF2')
        full_size = self.after_kernel + len(self.body) + len(self.tail)
        return (self.android_body(kernel) + self.tail).ljust(full_size, b'\0')


def sign_scv45(raw, stock, kernel, avbtool, key):
    """Only this audited stock layout has the expected AVB policy and partition size."""
    require(hashlib.sha256(raw).hexdigest() == STOCK_SHA256, 'expected SCV45KDS1DWF2 boot-stock.img')
    tool = [sys.executable, str(avbtool)]
    with tempfile.TemporaryDirectory() as tmp:
        # avbtool resolves the hash descriptor using the literal name boot.img.
        path = Path(tmp) / 'boot.img'
        path.write_bytes(raw)
        subprocess.run(tool + ['verify_image', '--image', path], check=True)
        body = stock.android_body(kernel) + SEANDROID
        path.write_bytes(body)
        # Sign a new development image. Never reuse the stale Samsung SignerVer02
        # signature or vbmeta, and never change flags or rollback index.
        subprocess.run(tool + ['add_hash_footer', '--image', path, '--partition_size', str(len(raw)),
                               '--partition_name', 'boot', '--hash_algorithm', 'sha256',
                               '--algorithm', 'SHA256_RSA4096', '--key', key], check=True)
        subprocess.run(tool + ['verify_image', '--image', path, '--key', key], check=True)
        signed = path.read_bytes()
        require(len(signed) == len(raw) and signed.startswith(body), 'signed image layout changed')
        return signed


def prepare(stock, image, failed=None):
    _, trees = split_kernel(stock.parts[0])
    require(trees, 'expected appended SCV45 kernel_dtb in stock')
    new, extra = split_kernel(image)
    require(not extra or extra == trees, 'Image-dtb contains different device trees, use Image-dtb-hdr + Image')
    if failed:
        require(failed.parts[0] == new[20:] + trees,
                'failed kernel differs by more than the missing 20-byte wrapper')
        require(failed.parts[1:] == stock.parts[1:], 'other boot sections differ from stock')
        # Ignore the size, ID and file offset derived from kernel length.
        def fixed_header(boot):
            h = bytearray(boot.header)
            h[8:12] = bytes(4)
            h[ID] = bytes(32)
            if boot.version:
                h[1636:1644] = bytes(8)
            return h
        require(fixed_header(failed) == fixed_header(stock), 'other boot header fields differ from stock')
    return new + trees


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stock', type=Path, help='matching SCV45 stock boot.img')
    parser.add_argument('--image', type=Path, help='out-stock/arch/arm64/boot/Image-dtb')
    parser.add_argument('--failed', type=Path, help='optional stage3b1 boot.img to compare')
    parser.add_argument('--avbtool', type=Path, help='AOSP avbtool.py for development signing')
    parser.add_argument('--key', type=Path, help='local RSA-4096 AVB signing key for the development build')
    out = parser.add_mutually_exclusive_group()
    out.add_argument('--out', type=Path, help='new boot image, no flashing')
    out.add_argument('--kernel-out', type=Path, help='combined wrapped kernel + stock DTBs only')
    args = parser.parse_args()
    if (args.avbtool or args.key) and not (args.avbtool and args.key and args.out):
        parser.error('development signing requires --avbtool, --key and --out together')
    if not args.image and (args.failed or args.out or args.kernel_out):
        parser.error('--image is required for comparison or output')
    try:
        raw = args.stock.read_bytes()
        stock = Boot(raw)
        wrapped, trees = split_kernel(stock.parts[0])
        print(f'stock SHA256={hashlib.sha256(raw).hexdigest()} header=v{stock.version} '
              f'page={len(stock.header)} Image={len(wrapped)-20} appended_dtb={len(trees)}')
        if not args.image:
            return
        failed = Boot(args.failed.read_bytes()) if args.failed else None
        kernel = prepare(stock, args.image.read_bytes(), failed)
        if failed:
            print('stage3b1 kernel matches after restoring the 20-byte Samsung wrapper')
        print(f'new Image={len(kernel)-len(trees)-20} stock DTBs preserved ({len(trees)} bytes)')
        target = args.out or args.kernel_out
        if target:
            if args.key:
                data = sign_scv45(raw, stock, kernel, args.avbtool, args.key)
            else:
                data = stock.repack(kernel) if args.out else kernel
            with target.open('xb') as f:
                f.write(data)
            signing = 'development AVB, no OEM signature' if args.key else 'unsigned'
            print(f'{target} SHA256={hashlib.sha256(data).hexdigest()} ({signing}, boot unverified)')
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
