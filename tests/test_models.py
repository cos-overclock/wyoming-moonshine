import os
import wave
from pathlib import Path

import pytest

from wyoming_moonshine import models


def _write_test_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setframerate(16000)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x01\x00" * 320)


@pytest.mark.asyncio
async def test_model_loader_caches_transcriber(monkeypatch) -> None:
    created = []

    class FakeTranscriber:
        def transcribe(self, wav_path, language=None) -> str:
            return f"{wav_path}:{language}"

    def fake_create_transcriber(
        backend_name: str,
        model_name: str,
        data_dir=None,
        models_dir=None,
        model_precision="float",
        offline=False,
    ):
        created.append(
            (
                backend_name,
                model_name,
                data_dir,
                models_dir,
                model_precision,
                offline,
            )
        )
        return FakeTranscriber()

    monkeypatch.setattr(models, "create_transcriber", fake_create_transcriber)

    loader = models.ModelLoader(
        backend_name="moonshine-onnx",
        model_name="moonshine/base",
        preferred_language="en",
        models_dir="C:\\models",
        model_precision="float",
        offline=True,
    )

    first = await loader.load_transcriber()
    second = await loader.load_transcriber("ja")

    assert first is second
    assert created == [
        (
            "moonshine-onnx",
            "moonshine/base",
            None,
            Path("C:\\models"),
            "float",
            True,
        )
    ]


def test_moonshine_transcriber_uses_module_model_and_transcribe(
    monkeypatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "sample.wav"
    _write_test_wav(wav_path)

    class FakeModule:
        class MoonshineOnnxModel:
            def __init__(self, *, models_dir=None, model_name=None):
                self.models_dir = models_dir
                self.model_name = model_name

        def transcribe(self, wav_path_arg: str, model=None):
            assert wav_path_arg.endswith("sample.wav")
            assert isinstance(model, self.MoonshineOnnxModel)
            assert model.model_name == "moonshine/base"
            return {"text": "konnichiwa"}

    monkeypatch.setattr(models.importlib, "import_module", lambda name: FakeModule())

    transcriber = models.MoonshineOnnxTranscriber(model_name="moonshine/base")

    assert transcriber.transcribe(wav_path, "ja") == "konnichiwa"


def test_moonshine_transcriber_uses_local_models_dir(
    monkeypatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "sample.wav"
    _write_test_wav(wav_path)
    models_dir = tmp_path / "onnx" / "merged" / "base" / "float"
    models_dir.mkdir(parents=True)
    (models_dir / "encoder_model.onnx").write_bytes(b"")
    (models_dir / "decoder_model_merged.onnx").write_bytes(b"")

    created = {}

    class FakeModule:
        class MoonshineOnnxModel:
            def __init__(self, *, models_dir=None, model_name=None):
                created["models_dir"] = models_dir
                created["model_name"] = model_name

        def transcribe(self, wav_path_arg: str, model=None):
            assert wav_path_arg.endswith("sample.wav")
            return ["hello", "world"]

    monkeypatch.setattr(models.importlib, "import_module", lambda name: FakeModule())

    transcriber = models.MoonshineOnnxTranscriber(
        model_name="moonshine/base",
        models_dir=tmp_path,
    )

    assert transcriber.transcribe(wav_path, "en") == "hello world"
    assert created == {
        "models_dir": str(models_dir),
        "model_name": "moonshine/base",
    }


def test_moonshine_transcriber_passes_precision_and_offline(
    monkeypatch, tmp_path: Path
) -> None:
    created = {}

    class FakeModule:
        class MoonshineOnnxModel:
            def __init__(self, *, models_dir=None, model_name=None, model_precision=None):
                created["models_dir"] = models_dir
                created["model_name"] = model_name
                created["model_precision"] = model_precision

        def transcribe(self, wav_path_arg: str, model=None):
            return "ok"

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setattr(models.importlib, "import_module", lambda name: FakeModule())

    transcriber = models.MoonshineOnnxTranscriber(
        model_name="moonshine/base",
        data_dir=tmp_path,
        model_precision="float",
        offline=True,
    )

    assert transcriber.model_precision == "float"
    assert created == {
        "models_dir": None,
        "model_name": "moonshine/base",
        "model_precision": "float",
    }
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_moonshine_transcriber_surfaces_audio_size_errors(
    monkeypatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "sample.wav"
    _write_test_wav(wav_path)

    class FakeModule:
        class MoonshineOnnxModel:
            def __init__(self, *, models_dir=None, model_name=None):
                self.model_name = model_name

        def transcribe(self, wav_path_arg: str, model=None):
            raise AssertionError("audio should be of shape [batch, samples]")

    monkeypatch.setattr(models.importlib, "import_module", lambda name: FakeModule())

    transcriber = models.MoonshineOnnxTranscriber(model_name="moonshine/base")

    with pytest.raises(ValueError, match="audio should be of shape"):
        transcriber.transcribe(wav_path)


def test_create_silent_wav_is_long_enough() -> None:
    wav_path = models._create_silent_wav()
    try:
        with wave.open(str(wav_path), "rb") as wav_file:
            duration = wav_file.getnframes() / wav_file.getframerate()
    finally:
        wav_path.unlink(missing_ok=True)

    assert duration > 0.1
