#!/usr/bin/env python3
"""SCV45 USB setup for Windows or Linux. No flashing, root or network listener on the LAN."""
import argparse
import gzip
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = HERE / 'runtime'
ENGINE = 'nord-android-note10plus'
NORD = '/data/local/tmp/nord'
CHAT = '/data/local/tmp/chat'
PROFILE = ROOT / 'devices/galaxy-note10plus-scv45.yaml'
MANIFEST = json.loads((ROOT / 'pack/manifest.json').read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def tokenizer(vocab, dest):
    sys.path.insert(0, str(ROOT))
    from quant.draft_train.gen_pi_traces import load_gguf_tokenizer
    tokens, merges = load_gguf_tokenizer(vocab)
    require(tokens[248044:248047] == ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
            and merges, 'wrong Qwen4 tokenizer')
    for name, values in [('vocab.txt', tokens), ('merges.txt', merges)]:
        require(all('\n' not in s and '\0' not in s for s in values), f'invalid {name} entry')
        (dest / name).write_bytes(('\n'.join(values) + '\n').encode())
    web = dict(t=tokens, m=merges, special=list(range(248044, len(tokens))))
    with gzip.GzipFile(dest / 'vocab.json.gz', 'wb', mtime=0) as f:
        f.write(json.dumps(web, ensure_ascii=False, separators=(',', ':')).encode())


class Phone:
    def __init__(self, serial):
        # "adb -d" fails if several USB devices are connected. Pin all later calls.
        self.serial = serial or subprocess.check_output(['adb', '-d', 'get-serialno'], text=True).strip()
        require(self.serial and self.serial != 'unknown', 'select the SCV45 with --serial')

    def adb(self, *args):
        return subprocess.check_output(['adb', '-s', self.serial, *map(str, args)]).decode().strip()

    def shell(self, command):
        return self.adb('shell', command)

    def check(self):
        model = self.shell('getprop ro.product.model')
        require(model == 'SCV45', f'expected SCV45, found {model!r}')
        print(model, self.shell('getprop ro.build.version.incremental'))
        require(self.shell('getprop sys.boot_completed') == '1', 'Android has not finished booting')
        features = self.shell('grep -m1 Features /proc/cpuinfo').split()
        require({'asimddp', 'asimdhp'} <= set(features), 'need ARM dot product and FP16 SIMD')
        mem = self.shell("grep -E 'MemTotal|MemAvailable' /proc/meminfo")
        print(mem)
        print(self.shell('df -k /data'))
        print(self.shell('pidof nordchat >/dev/null && echo "nordchat running" || echo "nordchat stopped"'))

    def checksum(self, path):
        result = self.shell(f'if [ -f {path} ]; then sha256sum {path}; fi')
        return result.split()[0] if result else None

    def put(self, src, dest, expected=None):
        digest = expected or sha256(src)
        if self.checksum(dest) == digest:
            print('OK', src.name, flush=True)
            return
        require(src.is_file(), f'missing or incorrect on phone, provide {src} via --pack')
        if expected:
            require(sha256(src) == expected, f'bad local checksum: {src}')
        print('Copying', src.name, flush=True)
        tmp = dest + '.new'
        self.adb('push', src, tmp)
        require(self.checksum(tmp) == digest, f'phone checksum failed: {src.name}')
        self.shell(f'mv -f {tmp} {dest}')


def install(phone, args, work):
    require(not phone.shell('pidof nordchat || pidof nord || true'), 'stop nordchat and nord before installing')
    require((RUNTIME / 'SHA256SUMS').is_file(), 'run phone/build_note10plus.sh or use the prebuilt kit')
    sums = (RUNTIME / 'SHA256SUMS').read_text().splitlines()
    hashes = {name: digest for digest, name in (s.split() for s in sums)}
    for name in (ENGINE, 'nordchat'):
        require(sha256(RUNTIME / name) == hashes.get(name), f'check phone/runtime/{name} or rebuild')
    cmd = [sys.executable, HERE / 'mkargs.py', args.profile]
    if os.environ.get('CTX'):
        cmd.extend(['--ctx', os.environ['CTX']])
    config = subprocess.check_output(cmd, text=True)
    require(f'ln -sf {ENGINE} nord' in config and 'export NORD_TOPK=8\n' in config,
            'SCV45 installation requires the SCV45 8-expert profile')
    draft = re.search(r'^SWEEP="([0-9.:]+)"', config, re.M)
    require(draft, 'invalid draft settings')
    (work / 'engine.args').write_bytes(config.encode())
    (work / 'draft.cfg').write_bytes((draft[1] + '\n').encode())

    phone.shell(f'mkdir -p {NORD} {CHAT}')
    for entry in MANIFEST['sha256']:
        name = entry['name']
        phone.put(args.pack / name, f'{NORD}/{name}', entry['sha256'])
    # Even when all 13 pack files were already present, recover the exact
    # verified tokenizer from this device. The pack does not ship chat tables.
    vocab = MANIFEST['files']['vision']['vocab']
    phone.adb('pull', f'{NORD}/{vocab}', work / vocab)
    require(sha256(work / vocab) == next(e['sha256'] for e in MANIFEST['sha256'] if e['name'] == vocab),
            'tokenizer transfer corrupted')
    tokenizer(work / vocab, work)
    phone.put(RUNTIME / ENGINE, f'{NORD}/{ENGINE}')
    phone.put(HERE / 'tune.sh', f'{NORD}/tune.sh')
    phone.put(RUNTIME / 'nordchat', f'{CHAT}/nordchat')
    for name in ('chat.sh', 'engine.sh', 'index.html', 'screen.html', 'tok.js'):
        phone.put(HERE / 'chat' / name, f'{CHAT}/{name}')
    for name in ('vocab.txt', 'merges.txt', 'vocab.json.gz', 'draft.cfg', 'engine.args'):
        phone.put(work / name, f'{CHAT}/{name}')
    # has_serve() inspects nord before it calls engine.sh for the first time.
    phone.shell(f'cd {NORD} && chmod 755 {ENGINE} nordvis-android && ln -sf {ENGINE} nord && '
                f'cd {CHAT} && chmod 755 nordchat && ln -sf {NORD}/nordvis-android nordvis && '
                f'ln -sf {NORD}/mmproj-qwen4.gguf mmproj-qwen4.gguf && '
                f'ln -sf {NORD}/{vocab} {vocab} && touch serve')
    print(config)


def request(port, endpoint, payload=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
    try:
        body = json.dumps(payload) if payload else None
        conn.request('POST' if body else 'GET', endpoint, body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        data = json.loads(response.read())
        require(response.status == 200, f'{endpoint}: HTTP {response.status}: {data}')
        return data
    finally:
        conn.close()


def start(phone):
    require(not phone.shell('pidof nordchat || pidof nord || true'), 'stop existing server before the cold-start test')
    before = phone.shell(f'if [ -f {CHAT}/engine.log ]; then wc -c < {CHAT}/engine.log; fi')
    print(phone.shell(f'sh {CHAT}/chat.sh start'))
    port = int(phone.adb('forward', 'tcp:0', 'tcp:8080'))
    try:
        for _ in range(30):
            try:
                if request(port, '/health').get('status') == 'ok':
                    break
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(1)
        else:
            raise ValueError(f'nordchat never became ready, see {CHAT}/server.log')
        payload = {'messages': [{'role': 'user', 'content': 'Say hello.'}], 'max_tokens': 16, 'temperature': 0}
        data = request(port, '/v1/chat/completions', payload)
        reply = data['choices'][0]['message']['content']
        require(reply and reply.strip(), 'empty response from engine')
        log = phone.shell(f'tail -c +{int(before or 0)+1} {CHAT}/engine.log')
        require('experts 8/256,' in log, 'fresh log does not confirm 8 experts')
        require(phone.shell('pidof nord || true'), 'resident engine exited')
        print('PASS: 8 experts, resident, http://127.0.0.1:8080 on phone')
        print(reply)
    finally:
        phone.adb('forward', '--remove', f'tcp:{port}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('status', help='read-only Android and device check (default USB)')
    setup = sub.add_parser('install', help='verify pack and copy runtime, no root or reboot')
    setup.add_argument('--profile', type=Path, default=PROFILE)
    setup.add_argument('--pack', type=Path, default=ROOT / 'pack')
    sub.add_parser('start', help='start on loopback and verify one 8-expert answer')
    args = parser.parse_args()
    try:
        phone = Phone(args.serial)
        phone.check()
        if args.action == 'install':
            with tempfile.TemporaryDirectory() as work:
                install(phone, args, Path(work))
        elif args.action == 'start':
            start(phone)
    except (ValueError, OSError, KeyError, IndexError, subprocess.CalledProcessError, http.client.HTTPException) as e:
        sys.exit(f'SCV45: {e}')


if __name__ == '__main__':
    main()
