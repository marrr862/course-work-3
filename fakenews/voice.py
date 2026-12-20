"""Speech to text for voice messages (Telegram bot): Whisper large-v3-turbo (OpenAI, MIT licence), which covers
Armenian, Russian and English. The recognised text then goes through the same checks as a typed message.

Metric-AI's Armenian OhanASR would be the natural choice, but it is a gated, non-commercial model that runs its own
code; Whisper is open and loads with transformers. Audio is decoded with ffmpeg (Telegram voice notes are OGG/Opus).

    python -m fakenews.voice path/to/audio.ogg      # prints the recognised text
"""
import subprocess
import sys
from functools import lru_cache
from threading import Lock
import numpy as np

MODEL = 'openai/whisper-large-v3-turbo'
RATE = 16000
MAX_SECONDS = 60          # longer voice notes are refused (a headline or claim is a few seconds)
MAX_BYTES = 2_000_000     # ~1-2 minutes of Telegram Opus audio
LANGS = {'hy': 'armenian', 'ru': 'russian', 'en': 'english'}


class VoiceError(ValueError):
    """Audio that cannot be used: too long, empty, or not decodable."""


class VoiceTooLong(VoiceError):
    """Audio longer than MAX_SECONDS (Telegram rounds the duration down, so 60.5 s passes its pre-check)."""


def decode(audio: bytes) -> np.ndarray:
    """Any audio container ffmpeg understands -> mono float32 at 16 kHz."""
    if not audio:
        raise VoiceError('empty audio')
    if len(audio) > MAX_BYTES:
        raise VoiceError('audio too large')
    try:
        out = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', 'pipe:0', '-t', str(MAX_SECONDS + 1),
                              '-ac', '1', '-ar', str(RATE), '-f', 'f32le', 'pipe:1'],
                             input=audio, capture_output=True, timeout=60, check=True).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as error:
        raise VoiceError(f'cannot decode audio ({type(error).__name__})') from error
    samples = np.frombuffer(out, dtype=np.float32)
    if samples.size < RATE // 2:
        raise VoiceError('audio too short')
    if samples.size > MAX_SECONDS * RATE:
        raise VoiceTooLong('audio too long')
    return samples


def device():
    """VOICE_DEVICE overrides; otherwise the Apple GPU (MPS) when present, else CPU (CPU is ~10x slower)."""
    import os
    import torch
    return os.environ.get('VOICE_DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')


@lru_cache(maxsize=1)
def _pipeline():
    import torch
    from transformers import pipeline
    dev = device()
    return pipeline('automatic-speech-recognition', model=MODEL, device=dev,
                    dtype=torch.float16 if dev == 'mps' else torch.float32), Lock()


def transcribe(audio: bytes, language=None) -> str:
    """Recognised text of a voice note. `language` ('hy', 'ru', 'en') forces the language; None lets Whisper detect it."""
    samples = decode(audio)
    asr, lock = _pipeline()
    kwargs = {'task': 'transcribe'} | ({'language': LANGS[language]} if language in LANGS else {})
    with lock:
        result = asr({'raw': samples, 'sampling_rate': RATE}, generate_kwargs=kwargs)
    return ' '.join(result['text'].split())


if __name__ == '__main__':
    print(transcribe(open(sys.argv[1], 'rb').read()))
