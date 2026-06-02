# Wyoming Moonshine

Moonshine を Home Assistant の **Wyoming STT** として使うための Python サーバーです。

## 使い方

依存関係を入れて起動します。

```bash
uv sync --extra dev
uv run wyoming_moonshine --uri tcp://0.0.0.0:10300 --model moonshine/base --language ja
```

ローカルモデルだけを使う場合の例:

```bash
uv run wyoming_moonshine `
  --uri tcp://0.0.0.0:10300 `
  --model moonshine/base `
  --language ja `
  --models-dir C:\moonshine\models `
  --offline `
  --warmup
```

Home Assistant 側では **Wyoming** 統合を追加し、ホストとポート `10300` を指定します。

## Home Assistant smoke test

最初の疎通確認は次の順で進めると切り分けしやすいです。

1. サーバーを起動する

   ```bash
   uv run wyoming_moonshine --uri tcp://0.0.0.0:10300 --model moonshine/base --language ja --warmup
   ```

2. Home Assistant で **Settings -> Devices & services -> Add integration -> Wyoming** を開き、サーバーのホスト名または IP と `10300` を登録する

3. **Settings -> Voice assistants -> Pipelines** で使いたいパイプラインを開き、**Speech-to-text** に追加した Wyoming / Moonshine を選ぶ

4. Assist のマイク入力から短い日本語音声を 1 文だけ送る

5. サーバーログで次のどちらかを確認する
   - 正常系: `Transcript: ...`
   - 異常系: `invalid-audio` または `transcription-failed`

### Known-good checklist

- Home Assistant から Wyoming サーバーが見えている
- パイプラインの STT が Wyoming / Moonshine に切り替わっている
- 初回起動時にモデルダウンロードが完了している、または `--models-dir` / `--offline` でローカルモデルを参照している
- 送る音声は短めの 1 文から始める
- 問題切り分け時は `--log-level DEBUG` を付ける

### Quick troubleshooting

- Home Assistant で統合追加時に失敗する: ホスト/ポートとファイアウォールを確認
- 音声を送っても transcript が空: まず短い文・静かな環境・`--warmup` 付きで再確認
- `invalid-audio`: クライアント音声ストリームの変換で失敗しているため、Home Assistant 側の送信形式か途中経路を確認
- `transcription-failed`: モデル配置、キャッシュ、`--offline`、`--models-dir` の組み合わせを確認
- 初回起動が遅い: モデルダウンロードと ONNX 初期化があるため、2回目以降で再確認

## 主なオプション

- `--uri`: `tcp://` または `unix://` の待受 URI
- `--model`: Moonshine モデル名
- `--language`: 既定の言語コード
- `--backend`: 現在は `moonshine-onnx` のみ
- `--data-dir`: Hugging Face キャッシュ配置先
- `--models-dir`: `encoder_model.onnx` / `decoder_model_merged.onnx` を含むローカルモデル配置先、またはその親ディレクトリ
- `--model-precision`: Moonshine に渡すモデル精度
- `--offline`: Hugging Face へのアクセスを止め、キャッシュ済み/ローカルモデルのみ使う
- `--warmup`: 起動時に短い無音音声でモデルをロード

## テスト

```bash
uv run pytest -q
```

実バックエンドの確認は opt-in です。

```bash
$env:RUN_REAL_MOONSHINE_TEST="1"
uv run pytest -q -m integration
```

Windows ではテスト時に `System.Speech` を使って WAV を自動生成します。  
手元の音声ファイルで試す場合は `MOONSHINE_REAL_TEST_WAV` を指定できます。

## 実装方針

`rhasspy/wyoming-faster-whisper` の構成を参考にしつつ、推論部分だけを Moonshine バックエンドへ切り出しています。  
Moonshine の Python 実装差異に対応しやすいよう、Wyoming 側と推論側は `ModelLoader` / `Transcriber` で分離しています。