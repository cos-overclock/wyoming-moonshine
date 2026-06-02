# Wyoming Moonshine

Moonshine を Home Assistant の **Wyoming STT** として使うための Python サーバーです。

## 使い方

依存関係を入れて起動します。

```bash
uv sync --extra dev
uv run wyoming_moonshine --uri tcp://0.0.0.0:10300 --model moonshine/base --language ja
```

Home Assistant 側では **Wyoming** 統合を追加し、ホストとポート `10300` を指定します。

## 主なオプション

- `--uri`: `tcp://` または `unix://` の待受 URI
- `--model`: Moonshine モデル名
- `--language`: 既定の言語コード
- `--backend`: 現在は `moonshine-onnx` のみ
- `--data-dir`: Hugging Face キャッシュ配置先、または `encoder_model.onnx` / `decoder_model_merged.onnx` を含むローカルモデル配置先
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