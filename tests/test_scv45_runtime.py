"""Regression checks for the USB path without adb, Android, root or a model."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phone import scv45 as sc


class DeviceTests(unittest.TestCase):
    def test_fresh_probe(self):
        profile = sc.PROFILE.read_text()
        profile = profile[:profile.index('topk:')]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'scv45.yaml'
            path.write_text(profile)
            args = subprocess.check_output([sys.executable, sc.HERE / 'mkargs.py', path], text=True)
        for expected in ['export NORD_TOPK=8', 'CTX=16384', '--nvq-hot 192', '--cpus 7,4,5,6,0,1',
                         'ln -sf nord-android-note10plus nord', 'export NORD_PREFILL_CPUS=2,3']:
            self.assertIn(expected, args)

    def test_wrong_device_is_read_only(self):
        phone = sc.Phone('example')
        phone.adb = Mock(return_value='SM-N975F')
        with self.assertRaisesRegex(ValueError, 'expected SCV45'):
            phone.check()
        phone.adb.assert_called_once_with('shell', 'getprop ro.product.model')

    def test_bad_transfer_never_replaces_good_file(self):
        phone = sc.Phone('example')
        phone.adb = Mock()
        phone.checksum = Mock(side_effect=[None, 'corrupt'])
        with self.assertRaisesRegex(ValueError, 'phone checksum failed'):
            phone.put(sc.PROFILE, '/device/profile')
        phone.adb.assert_called_once_with('push', sc.PROFILE, '/device/profile.new')

    def test_matching_file_skipped_without_local_pack(self):
        phone = sc.Phone('example')
        phone.adb = Mock()
        phone.checksum = Mock(return_value='good')
        phone.put(Path('absent.gguf'), '/device/pack', 'good')
        phone.adb.assert_not_called()

    @patch.object(sc, 'request')
    def test_cold_start(self, request):
        for line, ok in [('model: experts 8/256, vocab 248320', True), ('', False),
                         ('model: experts 4/256, vocab 248320', False)]:
            phone = Mock()
            phone.adb.return_value = '37000'
            phone.shell.side_effect = ['', '201', 'nordchat pid 501', line, '601']
            request.side_effect = [{'status': 'ok'}, {'choices': [{'message': {'content': 'hello'}}]}]
            if ok:
                sc.start(phone)
            else:
                with self.assertRaisesRegex(ValueError, 'fresh log'):
                    sc.start(phone)
            self.assertIn('tail -c +202', phone.shell.call_args_list[3].args[0])
            phone.adb.assert_called_with('forward', '--remove', 'tcp:37000')

    def test_tuning_follows_core_ctl_not_cpufreq(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            for n, limit in enumerate((4, 3, 1)):
                node = path / f'cpu{n}' / 'core_ctl'
                node.mkdir(parents=True)
                (node / 'min_cpus').write_text('0')
                (node / 'max_cpus').write_text(str(limit))
            script = (sc.HERE / 'tune.sh').read_text().split('# all CPU clusters,')[0]
            script = script.replace('/sys/devices/system/cpu', work)
            subprocess.run(['sh', '-c', 'getprop() { echo SCV45; }\n' + script], check=True)
            for node in path.glob('cpu*/core_ctl'):
                self.assertEqual((node / 'min_cpus').read_text().strip(), (node / 'max_cpus').read_text())


if __name__ == '__main__':
    unittest.main()
