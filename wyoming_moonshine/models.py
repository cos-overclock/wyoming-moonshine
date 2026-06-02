"""Model loading and backend abstraction for Moonshine transcription."""

from __future__ import annotations

import asyncio
import importlib
import os
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional, Protocol, Union

WavePath = Union[str, Path]


class Transcriber(Protocol):
    """Common interface implemented by backend-specific transcribers."""

    def transcribe(self, wav_path: WavePath, language: Optional[str] = None) -> str:
        """Transcribe a WAV file and return plain text."""


def create_transcriber(
    backend_name: str,
    model_name: str,
    data_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    model_precision: str = "float",
    offline: bool = False,
) -> Transcriber:
    """Create a backend-specific transcriber."""
    if backend_name != "moonshine-onnx":
        raise ValueError(f"Unsupported backend: {backend_name}")

    return MoonshineOnnxTranscriber(
        model_name=model_name,
        data_dir=data_dir,
        models_dir=models_dir,
        model_precision=model_precision,
        offline=offline,
    )


class ModelLoader:
    """Lazily loads and caches the configured transcriber."""

    def __init__(
        self,
        *,
        backend_name: str,
        model_name: str,
        preferred_language: Optional[str] = None,
        data_dir: Optional[Union[str, Path]] = None,
        models_dir: Optional[Union[str, Path]] = None,
        model_precision: str = "float",
        offline: bool = False,
    ) -> None:
        self.backend_name = backend_name
        self.model_name = model_name
        self.preferred_language = preferred_language
        self.data_dir = Path(data_dir) if data_dir else None
        self.models_dir = Path(models_dir) if models_dir else None
        self.model_precision = model_precision
        self.offline = offline

        self._transcriber: Optional[Transcriber] = None
        self._load_lock = asyncio.Lock()

    async def load_transcriber(self, language: Optional[str] = None) -> Transcriber:
        """Load a transcriber once and reuse it across requests."""
        del language  # Reserved for future backend-specific model selection.

        if self._transcriber is not None:
            return self._transcriber

        async with self._load_lock:
            if self._transcriber is None:
                self._transcriber = await asyncio.to_thread(
                    create_transcriber,
                    self.backend_name,
                    self.model_name,
                    self.data_dir,
                    self.models_dir,
                    self.model_precision,
                    self.offline,
                )

        return self._transcriber

    async def warmup(self, language: Optional[str] = None) -> None:
        """Load the backend and run a tiny silent transcription once."""
        transcriber = await self.load_transcriber(language)
        silent_wav = _create_silent_wav()
        try:
            await asyncio.to_thread(
                transcriber.transcribe,
                silent_wav,
                language or self.preferred_language,
            )
        finally:
            silent_wav.unlink(missing_ok=True)


class MoonshineOnnxTranscriber:
    """Concrete adapter for the useful-moonshine-onnx API."""

    def __init__(
        self,
        *,
        model_name: str,
        data_dir: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        model_precision: str = "float",
        offline: bool = False,
    ) -> None:
        self.model_name = model_name
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.model_precision = model_precision
        self.offline = offline

        if self.data_dir is not None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            cache_dir = str(self.data_dir)
            os.environ.setdefault("HF_HOME", cache_dir)
            os.environ.setdefault("XDG_CACHE_HOME", cache_dir)

        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self._module = importlib.import_module("moonshine_onnx")
        self._model = self._load_model()

    def transcribe(self, wav_path: WavePath, language: Optional[str] = None) -> str:
        """Transcribe a WAV file using Moonshine ONNX."""
        del language  # Moonshine ONNX models are language-specific by model choice.
        wav_path = Path(wav_path)

        try:
            result = self._module.transcribe(str(wav_path), model=self._model)
        except AssertionError as err:
            raise ValueError(str(err)) from err

        normalized = _normalize_transcript_result(result)
        if normalized is None:
            raise RuntimeError(
                "moonshine_onnx.transcribe returned an unsupported transcript shape"
            )

        return normalized

    def _load_model(self) -> Any:
        """Instantiate MoonshineOnnxModel using either a local weights dir or HF model name."""
        model_class = self._module.MoonshineOnnxModel
        models_dir = _resolve_local_models_dir(
            self.models_dir or self.data_dir,
            self.model_name,
            self.model_precision,
        )
        if models_dir is not None:
            return _create_moonshine_model(
                model_class,
                models_dir=str(models_dir),
                model_name=self.model_name,
                model_precision=self.model_precision,
            )

        return _create_moonshine_model(
            model_class,
            model_name=self.model_name,
            model_precision=self.model_precision,
        )


def _normalize_transcript_result(result: Any) -> Optional[str]:
    """Extract plain transcript text from common return shapes."""
    if result is None:
        return None

    if isinstance(result, str):
        return result.strip()

    if isinstance(result, dict):
        text = result.get("text")
        if isinstance(text, str):
            return text.strip()

        segments = result.get("segments")
        if isinstance(segments, list):
            texts = [
                segment.get("text", "").strip()
                for segment in segments
                if isinstance(segment, dict)
            ]
            return " ".join(text for text in texts if text).strip()

    if isinstance(result, (list, tuple)):
        if all(isinstance(item, str) for item in result):
            return " ".join(item.strip() for item in result if item).strip()

        texts = []
        for item in result:
            normalized = _normalize_transcript_result(item)
            if normalized:
                texts.append(normalized)

        if texts:
            return " ".join(texts).strip()

    text_attr = getattr(result, "text", None)
    if isinstance(text_attr, str):
        return text_attr.strip()

    lines = getattr(result, "lines", None)
    if isinstance(lines, list):
        texts = []
        for line in lines:
            line_text = getattr(line, "text", None)
            if isinstance(line_text, str) and line_text.strip():
                texts.append(line_text.strip())

        if texts:
            return " ".join(texts).strip()

    return str(result).strip()


def _create_silent_wav() -> Path:
    """Create a short silent 16kHz mono WAV file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setframerate(16000)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x00\x00" * 3200)

    return wav_path


def _resolve_local_models_dir(
    models_dir: Optional[Path],
    model_name: str,
    model_precision: str,
) -> Optional[Path]:
    """Return a directory that contains Moonshine ONNX weights if one is present."""
    if models_dir is None:
        return None

    model_leaf = _model_leaf_from_name(model_name)
    candidates = [
        models_dir,
        models_dir / model_leaf,
        models_dir / model_leaf / model_precision,
        models_dir / "onnx" / "merged" / model_leaf,
        models_dir / "onnx" / "merged" / model_leaf / model_precision,
    ]
    for candidate in candidates:
        if _is_models_dir(candidate):
            return candidate

    return None


def _is_models_dir(path: Path) -> bool:
    return (path / "encoder_model.onnx").is_file() and (
        path / "decoder_model_merged.onnx"
    ).is_file()


def _model_leaf_from_name(model_name: str) -> str:
    return model_name.split("/")[-1]


def _create_moonshine_model(model_class: Any, **kwargs: Any) -> Any:
    """Instantiate MoonshineOnnxModel with a compatibility fallback for older signatures."""
    try:
        return model_class(**kwargs)
    except TypeError as err:
        if "model_precision" not in str(err):
            raise

    fallback_kwargs = dict(kwargs)
    fallback_kwargs.pop("model_precision", None)
    return model_class(**fallback_kwargs)
