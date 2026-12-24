"""SCV45 repack invariants. No firmware or phone required."""
import hashlib
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.scv45_boot import Boot, prepare, split_kernel, STOCK_SHA256

PAGE = 4096
TREE = struct.pack('>10I', 0xd00dfeed, 72, 56, 72, 40, 17, 16, 0, 0, 16) + bytes(16) + struct.pack('>4I', 1, 0, 2, 9)
TREES = TREE * 2


def image(size):
    return b'UNCOMPRESSED_IMG' + struct.pack('<I', size) + bytes(56) + b'ARM\x64' + bytes(size - 60)


def boot(kernel, version=1, algo='sha1', tail=b'SEANDROIDENFORCE'):
    header = bytearray(PAGE)
    parts = [kernel, b'ramdisk', b'second', b'recovery_dtbo', b'board_dtb'][:3 + version]
    struct.pack_into('<8s9I', header, 0, b'ANDROID!', len(kernel), 0x8000, 7, 0x1000000,
                     6, 0xf00000, 0x100, PAGE, version)
    header[64:72] = b'cmdline!'
    if version:
        offset = PAGE * (3 + (len(kernel) + PAGE - 1) // PAGE)
        struct.pack_into('<IQI', header, 1632, len(parts[3]), offset, 1648 if version == 1 else 1660)
    if version == 2:
        struct.pack_into('<IQ', header, 1648, len(parts[4]), 0x1f00000)
    digest = hashlib.new(algo)
    for part in parts:
        digest.update(part + struct.pack('<I', len(part)))
    header[576:608] = digest.digest().ljust(32, b'\0')
    return bytes(header) + b''.join(p + bytes(-len(p) % PAGE) for p in parts) + tail


class RepackTests(unittest.TestCase):
    def setUp(self):
        self.new = image(4900)
        self.stock = image(9950) + TREES

    def test_scv45_artifacts(self):
        base = Path(__file__).resolve().parents[1] / 'kernel/artifacts-stage3b1'
        raw = (base / 'boot-stock.img').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), STOCK_SHA256)
        stock = Boot(raw)
        failed = Boot((base / 'boot-stage3b1-stock.img').read_bytes())
        image = (base / 'Image-dtb').read_bytes()
        kernel = prepare(stock, image, failed)
        self.assertEqual(kernel[20:], failed.parts[0])
        self.assertEqual(len(kernel), 48518941)
        self.assertEqual(len(split_kernel(kernel)[1]), 997113)
        self.assertEqual(stock.android_body(stock.parts[0]), raw[:50622464])
        body = Boot(stock.android_body(kernel))
        self.assertEqual(body.parts[0], kernel)
        self.assertEqual(body.algorithm(), 'sha1')
        self.assertEqual(body.header[64:576], stock.header[64:576])
        self.assertEqual(failed.tail[4096:6208], stock.tail[4096:6208])  # stale vbmeta
        with self.assertRaisesRegex(ValueError, 'AVB'):
            stock.repack(kernel)

    def test_only_wrapper_missing(self):
        for version in range(3):
            for algo in ('sha1', 'sha256'):
                with self.subTest(version=version, digest=algo):
                    stock = Boot(boot(self.stock, version, algo))
                    failed = Boot(boot(self.new[20:] + TREES, version, algo))
                    payload = prepare(stock, self.new, failed)
                    actual = stock.repack(payload)
                    expected = boot(self.new + TREES, version, algo)
                    self.assertEqual(actual, expected + bytes(PAGE))

    def test_noop_and_no_duplicate_trees(self):
        original = boot(self.stock)
        stock = Boot(original)
        self.assertEqual(stock.repack(prepare(stock, self.stock)), original)

    def test_reject_wrong_payloads(self):
        stock = Boot(boot(self.stock))
        for invalid in [self.new[20:], self.new[:80], self.new[:-1], self.new + TREE,
                        self.new + TREE[:-1], self.new.replace(b'ARM\x64', b'ARM0'),
                        self.new + self.new]:
            with self.assertRaises(ValueError):
                prepare(stock, invalid)
        with self.assertRaisesRegex(ValueError, 'more than'):
            prepare(stock, self.new, Boot(boot(self.new + TREES)))
        with self.assertRaises(ValueError):
            split_kernel(b'UNCOMPRESSED_IMG' + b'\xff' * 4)

    def test_reject_other_header_changes(self):
        failed = boot(self.new[20:] + TREES).replace(b'cmdline!', b'changed!')
        with self.assertRaisesRegex(ValueError, 'header fields'):
            prepare(Boot(boot(self.stock)), self.new, Boot(failed))

    def test_reject_damaged_or_signed_boot(self):
        with self.assertRaisesRegex(ValueError, 'ID mismatch'):
            Boot(boot(self.stock).replace(b'ramdisk', b'badbyte')).repack(self.new + TREES)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            Boot(boot(self.stock)[:-PAGE])
        for trailer in (b'AVBf' + bytes(60), b'SEANDROIDENFORCE' + bytes(100) + b'AVB0'):
            with self.assertRaisesRegex(ValueError, 'AVB'):
                Boot(boot(self.stock, tail=trailer)).repack(self.new + TREES)
        with self.assertRaisesRegex(ValueError, 'allocation'):
            Boot(boot(self.stock)).repack(image(20000) + TREES)


if __name__ == '__main__':
    unittest.main()
