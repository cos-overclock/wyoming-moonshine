import wave
from pathlib import Path

import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop, wav_to_chunks
from wyoming.error import Error

from wyoming_moonshine.__main__ import build_info
from wyoming_moonshine.dispatch_handler import DispatchEventHandler


def _write_test_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setframerate(16000)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x10\x00" * 1600)


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls = []

    def transcribe(self, wav_path, language=None) -> str:
        self.calls.append((wav_path, language))
        return "turn on the office light"


class FakeLoader:
    def __init__(self, transcriber: FakeTranscriber) -> None:
        self.preferred_language = "en"
        self.transcriber = transcriber
        self.calls = []

    async def load_transcriber(self, language=None):
        self.calls.append(language)
        return self.transcriber


class FailingTranscriber(FakeTranscriber):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def transcribe(self, wav_path, language=None) -> str:
        self.calls.append((wav_path, language))
        raise self.error


@pytest.mark.asyncio
async def test_dispatch_handler_transcribes_audio(tmp_path: Path) -> None:
    wav_path = tmp_path / "utterance.wav"
    _write_test_wav(wav_path)

    transcriber = FakeTranscriber()
    loader = FakeLoader(transcriber)
    handler = DispatchEventHandler(
        build_info("moonshine/base", "en", "moonshine-onnx"),
        loader,
        object(),
        object(),
    )

    written_events = []

    async def fake_write_event(event) -> None:
        written_events.append(event)

    handler.write_event = fake_write_event  # type: ignore[method-assign]

    assert await handler.handle_event(Transcribe(language="ja").event()) is True
    assert await handler.handle_event(
        AudioStart(rate=16000, width=2, channels=1).event()
    ) is True

    with wave.open(str(wav_path), "rb") as wav_file:
        for chunk in wav_to_chunks(wav_file, 512):
            assert await handler.handle_event(chunk.event()) is True

    assert await handler.handle_event(AudioStop().event()) is False

    assert loader.calls == ["ja"]
    assert len(transcriber.calls) == 1

    transcript_event = written_events[-1]
    transcript = Transcript.from_event(transcript_event)
    assert transcript.text == "turn on the office light"
    assert transcript.language == "ja"


@pytest.mark.asyncio
async def test_dispatch_handler_returns_empty_transcript_without_audio() -> None:
    transcriber = FakeTranscriber()
    loader = FakeLoader(transcriber)
    handler = DispatchEventHandler(
        build_info("moonshine/base", "en", "moonshine-onnx"),
        loader,
        object(),
        object(),
    )

    written_events = []

    async def fake_write_event(event) -> None:
        written_events.append(event)

    handler.write_event = fake_write_event  # type: ignore[method-assign]

    assert await handler.handle_event(Transcribe(language="en").event()) is True
    assert await handler.handle_event(AudioStop().event()) is False

    transcript = Transcript.from_event(written_events[-1])
    assert transcript.text == ""
    assert transcriber.calls == []


@pytest.mark.asyncio
async def test_dispatch_handler_reports_invalid_audio_stream() -> None:
    transcriber = FakeTranscriber()
    loader = FakeLoader(transcriber)
    handler = DispatchEventHandler(
        build_info("moonshine/base", "en", "moonshine-onnx"),
        loader,
        object(),
        object(),
    )

    written_events = []

    async def fake_write_event(event) -> None:
        written_events.append(event)

    handler.write_event = fake_write_event  # type: ignore[method-assign]

    def raise_invalid_audio(chunk):
        raise ValueError("Cannot convert to channels: 3")

    handler._audio_converter.convert = raise_invalid_audio  # type: ignore[method-assign]

    assert await handler.handle_event(Transcribe(language="en").event()) is True
    assert await handler.handle_event(
        AudioStart(rate=16000, width=2, channels=1).event()
    ) is True
    assert await handler.handle_event(
        AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x00").event()
    ) is True
    assert await handler.handle_event(AudioStop().event()) is False

    error_event = Error.from_event(written_events[0])
    assert error_event.code == "invalid-audio"
    assert "Invalid audio stream" in error_event.text

    transcript = Transcript.from_event(written_events[1])
    assert transcript.text == ""
    assert transcriber.calls == []


@pytest.mark.asyncio
async def test_dispatch_handler_reports_backend_failure(tmp_path: Path) -> None:
    wav_path = tmp_path / "utterance.wav"
    _write_test_wav(wav_path)

    transcriber = FailingTranscriber(RuntimeError("boom"))
    loader = FakeLoader(transcriber)
    handler = DispatchEventHandler(
        build_info("moonshine/base", "en", "moonshine-onnx"),
        loader,
        object(),
        object(),
    )

    written_events = []

    async def fake_write_event(event) -> None:
        written_events.append(event)

    handler.write_event = fake_write_event  # type: ignore[method-assign]

    assert await handler.handle_event(Transcribe(language="ja").event()) is True
    assert await handler.handle_event(
        AudioStart(rate=16000, width=2, channels=1).event()
    ) is True

    with wave.open(str(wav_path), "rb") as wav_file:
        for chunk in wav_to_chunks(wav_file, 512):
            assert await handler.handle_event(chunk.event()) is True

    assert await handler.handle_event(AudioStop().event()) is False

    error_event = Error.from_event(written_events[0])
    assert error_event.code == "transcription-failed"
    assert error_event.text == "Moonshine transcription failed"

    transcript = Transcript.from_event(written_events[1])
    assert transcript.text == ""
    assert transcript.language == "ja"
