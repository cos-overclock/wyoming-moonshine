import os
import re
import subprocess
from pathlib import Path

import pytest

from wyoming_moonshine.models import MoonshineOnnxTranscriber

_DEFAULT_PHRASE = "set the kitchen light to blue"


@pytest.mark.integration
def test_real_moonshine_backend_transcription(tmp_path: Path) -> None:
    if os.environ.get("RUN_REAL_MOONSHINE_TEST") != "1":
        pytest.skip("Set RUN_REAL_MOONSHINE_TEST=1 to run the real Moonshine backend verification")

    expected_text = os.environ.get("MOONSHINE_REAL_TEST_EXPECTED", _DEFAULT_PHRASE)
    wav_override = os.environ.get("MOONSHINE_REAL_TEST_WAV")
    if wav_override:
        wav_path = Path(wav_override)
    else:
        wav_path = tmp_path / "real_backend.wav"
        _generate_windows_tts_wav(wav_path, expected_text)

    assert wav_path.is_file(), f"Expected WAV sample at {wav_path}"

    model_name = os.environ.get("MOONSHINE_REAL_TEST_MODEL", "moonshine/base")
    min_overlap = int(os.environ.get("MOONSHINE_REAL_TEST_MIN_OVERLAP", "2"))
    data_dir = os.environ.get("MOONSHINE_REAL_TEST_DATA_DIR")

    transcriber = MoonshineOnnxTranscriber(
        model_name=model_name,
        data_dir=Path(data_dir) if data_dir else None,
    )
    transcript = transcriber.transcribe(wav_path)

    assert transcript.strip(), "Expected a non-empty transcript from the real Moonshine backend"
    assert _token_overlap(expected_text, transcript) >= min_overlap, (
        f"Transcript {transcript!r} did not overlap enough with expected text "
        f"{expected_text!r}"
    )


def _generate_windows_tts_wav(wav_path: Path, phrase: str) -> None:
    if os.name != "nt":
        pytest.skip(
            "Provide MOONSHINE_REAL_TEST_WAV on non-Windows systems for real backend verification"
        )

    command = rf"""
Add-Type -AssemblyName System.Speech
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono
)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = -2
$synth.SetOutputToWaveFile('{wav_path}', $format)
$synth.Speak('{phrase}')
$synth.Dispose()
"""
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        check=True,
        capture_output=True,
        text=True,
    )


def _token_overlap(expected: str, actual: str) -> int:
    expected_tokens = set(_tokenize(expected))
    actual_tokens = set(_tokenize(actual))
    return len(expected_tokens & actual_tokens)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
