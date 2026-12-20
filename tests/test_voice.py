"""Voice note decoding (ffmpeg); recognition itself is mocked in the bot tests (the Whisper model is large)."""
import shutil
import subprocess
import pytest
from fakenews.voice import decode, VoiceError, RATE, MAX_SECONDS

pytestmark = pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg not installed')


def tone(seconds):
    """An OGG/Opus clip like a Telegram voice note."""
    return subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}',
                           '-c:a', 'libopus', '-f', 'ogg', 'pipe:1'], capture_output=True, check=True).stdout


def test_voice_note_decodes_to_16khz_mono():
    samples = decode(tone(2))
    assert abs(samples.size - 2 * RATE) < RATE // 10 and samples.dtype.name == 'float32' and samples.max() > .1


@pytest.mark.parametrize('audio,reason', [(b'', 'empty'), (b'not audio at all', 'decode'), ('short', 'short'), ('long', 'long')])
def test_unusable_audio_is_refused(audio, reason):
    audio = {'short': lambda: tone(.2), 'long': lambda: tone(MAX_SECONDS + 5)}.get(audio, lambda: audio)()
    with pytest.raises(VoiceError, match=reason):
        decode(audio)
