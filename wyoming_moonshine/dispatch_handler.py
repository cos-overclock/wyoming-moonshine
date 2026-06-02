"""Wyoming event handler that buffers audio and dispatches to Moonshine."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import wave
from typing import Optional

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

from .models import ModelLoader, Transcriber

_LOGGER = logging.getLogger(__name__)


class DispatchEventHandler(AsyncEventHandler):
    """Buffers one utterance and returns a final transcript."""

    def __init__(self, wyoming_info: Info, loader: ModelLoader, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self._wyoming_info_event = wyoming_info.event()
        self._loader = loader
        self._language: Optional[str] = None
        self._transcriber: Optional[Transcriber] = None
        self._transcriber_future: Optional[asyncio.Task[Transcriber]] = None
        self._has_audio = False
        self._request_error: Optional[Error] = None

        self._wav_dir = tempfile.TemporaryDirectory()
        self._wav_path = os.path.join(self._wav_dir.name, "speech.wav")
        self._wav_file: Optional[wave.Wave_write] = None
        self._audio_converter = AudioChunkConverter(rate=16000, width=2, channels=1)

    async def handle_event(self, event: Event) -> bool:
        """Handle a single Wyoming event."""
        if Describe.is_type(event.type):
            await self.write_event(self._wyoming_info_event)
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            self._language = transcribe.language or self._loader.preferred_language
            self._reset_audio_state()
            return True

        if AudioStart.is_type(event.type):
            self._reset_audio_state()
            return True

        if AudioChunk.is_type(event.type):
            if self._request_error is not None:
                return True

            try:
                chunk = self._audio_converter.convert(AudioChunk.from_event(event))
            except ValueError as err:
                self._set_request_error(
                    code="invalid-audio",
                    text=f"Invalid audio stream: {err}",
                    log_level=logging.WARNING,
                )
                return True

            if self._wav_file is None:
                self._wav_file = wave.open(self._wav_path, "wb")
                self._wav_file.setframerate(chunk.rate)
                self._wav_file.setsampwidth(chunk.width)
                self._wav_file.setnchannels(chunk.channels)

            self._wav_file.writeframes(chunk.audio)
            self._has_audio = True

            if self._transcriber is None and self._transcriber_future is None:
                self._transcriber_future = asyncio.create_task(
                    self._loader.load_transcriber(self._language)
                )

            return True

        if AudioStop.is_type(event.type):
            transcript_text = ""

            if self._request_error is not None:
                await self.write_event(self._request_error.event())
            elif self._has_audio:
                try:
                    transcript_text = await self._transcribe_current_audio()
                except ValueError as err:
                    self._set_request_error(
                        code="invalid-audio",
                        text=f"Audio rejected by Moonshine: {err}",
                        log_level=logging.WARNING,
                    )
                    await self.write_event(self._request_error.event())
                except Exception as err:
                    self._set_request_error(
                        code="transcription-failed",
                        text="Moonshine transcription failed",
                        log_level=logging.ERROR,
                        exc_info=err,
                    )
                    await self.write_event(self._request_error.event())

            _LOGGER.info("Transcript: %s", transcript_text)
            await self.write_event(_transcript_event(transcript_text, self._language))
            self._reset_request()
            return False

        return True

    async def _transcribe_current_audio(self) -> str:
        if self._wav_file is not None:
            self._wav_file.close()
            self._wav_file = None

        if self._transcriber is None:
            if self._transcriber_future is not None:
                self._transcriber = await self._transcriber_future
            else:
                self._transcriber = await self._loader.load_transcriber(self._language)

        assert self._transcriber is not None

        return await asyncio.to_thread(
            self._transcriber.transcribe,
            self._wav_path,
            self._language,
        )

    def _reset_audio_state(self) -> None:
        if self._wav_file is not None:
            self._wav_file.close()
            self._wav_file = None

        if os.path.exists(self._wav_path):
            os.unlink(self._wav_path)

        self._has_audio = False

    def _reset_request(self) -> None:
        self._reset_audio_state()
        self._transcriber = None
        self._transcriber_future = None
        self._language = None
        self._request_error = None

    def _set_request_error(
        self,
        *,
        code: str,
        text: str,
        log_level: int,
        exc_info: Optional[BaseException] = None,
    ) -> None:
        self._request_error = Error(text=text, code=code)
        _LOGGER.log(log_level, text, exc_info=exc_info)


def _transcript_event(text: str, language: Optional[str]) -> Event:
    transcript_kwargs = {"text": text}
    if language:
        transcript_kwargs["language"] = language

    return Transcript(**transcript_kwargs).event()
