# Galaxy Note10+ SCV45（au 版）実機確認

対象は Snapdragon 855 搭載 SCV45、確認に使った純正ビルドは `SCV45KDS1DWF2` です。
Qwen4 は Android が起動する状態で USB 経由で動作確認できます。
カーネルの検証は別作業です。以下のコマンドに端末の初期化、再起動、フラッシュは含みません。

## Thx での確認

Python 3.9 以降と Android Platform Tools の `adb` を PATH に入れ、展開したフォルダーで実行します。
Windows の場合は PowerShell で次を実行します。最初の2行は読み取り専用です。

```powershell
adb devices -l
python phone/scv45.py status
```

USB デバッグを許可した SCV45 が1台なら自動選択します。複数台接続時は
`python phone/scv45.py --serial SERIAL status` の形式で指定します。
ブート途中、異なる型番、必要な CPU 命令がない場合は先に進みません。

## Qwen4 の動作確認

配布用 ZIP はビルド済みです。Git から使う場合だけ Linux x86_64 で
`NDK=/path/to/android-ndk-r27c phone/build_note10plus.sh` を実行して
`phone/runtime/` を作成します。モデルは従来の `pack/manifest.json` にある13ファイルを使います。
新規取得には `pack/fetch.sh` が使えます。空き容量は約30 GBを確保してください。

実行中の nordchat やベンチマークがないことを確認してから、配置と起動を実行します。
`install` はモデルを照合し、端末上の実行ファイル・Web 画面・辞書・設定を更新します。
独自の engine.args や draft.cfg が必要なら先に保存してください。初回起動時は端末を冷却してください。

```powershell
python phone/scv45.py install --pack 'E:\qwen4-phone\pack'
python phone/scv45.py start
```

端末上に全モデルがあり各 SHA-256 が一致する場合、`--pack` は省略できます。
再実行時には検証済みのファイルを飛ばし、転送途中だったファイルは先頭からやり直します。
`start` は端末内の `http://127.0.0.1:8080` で起動し、ADB の一時転送で短い応答と
今回のログの `experts 8/256`、常駐プロセスを確認します。転送は終了時に解除されます。
停止は `adb shell sh /data/local/tmp/chat/chat.sh stop`。起動失敗時は
`/data/local/tmp/chat/server.log` と `engine.log` を確認します。

この経路は root 不要で、LAN 公開や CPU の設定変更も行いません。
実測プロファイルは 8 experts、hot 192、ctx 16384、CPU 7,4,5,6,0,1 です。
メモリ不足や温度上昇時には停止してください。別途 root で tune.sh を使う場合も、
SCV45 では core_ctl のみを調整し、周波数や熱保護はそのままにします。

## 起動停止の調査結果

`kernel/artifacts-stage3b1/` の3ファイルを SHA-256 照合しました。
起動失敗版のカーネル領域は、ビルド結果から先頭20バイトを除いたものに
純正の DTB 3個（合計 997,113 バイト）を連結した内容と完全一致しました。
さらに、失敗版の AVB メタデータには純正イメージの長さとダイジェストが残っていました。
AOSP avbtool 1.3.0 の verify_image で純正は成功し、失敗版は boot のハッシュ不一致です。
両イメージの埋め込みカーネル設定は CONFIG_LOCALVERSION 以外一致し、
実際のリリース名は両方 4.14.190-25915284-abSCV45KDS1DWF2 です。
コンパイラーは純正 10.0.7、自前ビルド 10.0.9 です。起動停止の原因の確定には実機ログが必要です。

次の手順はリポジトリのルートから実行します。比較だけなら端末や署名鍵は要りません。

```bash
A=kernel/artifacts-stage3b1
python3 tools/scv45_boot.py "$A/boot-stock.img" --image "$A/Image-dtb" \
  --failed "$A/boot-stage3b1-stock.img"
```

`--kernel-out kernel-with-dtbs` を追加すると、正しいヘッダーと純正 DTB を含む
カーネル領域だけを出力します。出力にはすでに DTB が入っています。
開発環境で AVB 検証まで再現する場合は AOSP の avbtool.py と OpenSSL、権限のある
開発用 RSA-4096 鍵を使います。鍵をリポジトリに置かないでください。

```bash
python3 tools/scv45_boot.py "$A/boot-stock.img" --image "$A/Image-dtb" \
  --failed "$A/boot-stage3b1-stock.img" --avbtool /path/to/avbtool.py \
  --key /path/to/development.pem --out boot.img
python3 /path/to/avbtool.py verify_image --image boot.img --key /path/to/dev-public.pem
```

**開発用イメージは実機に書き込まないでください。** Android boot v1、4096 バイトページ、
純正 cmdline、純正 DTB、64 MiB のサイズを保持し、Android boot ID と AVB を再生成します。
AVB の flags と rollback index は純正と同じ 0 です。再利用できない Samsung SignerVer02
署名は含みません。検証成功は開発鍵との整合性のみを示し、Samsung の署名や実機の起動保証は
ありません。これは純正構成カーネルの検証段階です。SAR 用 ramdisk と root は追加していません。
実機の信頼設定と復旧方法を確認し、書き込みは別途合意してから行ってください。

## Thx にリモート接続する場合

Codex Cloud の環境設定で Thx と同じ Tailscale ネットワークに参加し、公開した設定を
反映した環境から接続します。Windows の Thx では OpenSSH Server が必要です。
PowerShell で `tailscale ip -4`、`Get-Service sshd`、
`Get-NetTCPConnection -State Listen -LocalPort 22` を確認できます。
接続許可は必要な接続元と Thx の TCP 22 番に限定します。インターネットへのポート開放は不要です。
