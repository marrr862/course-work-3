#!/bin/bash
# Waits for tools/train_ate2_large.sh, then restarts the bot (its forever loop starts the new code with voice
# support) and measures Whisper speed on the now free GPU. Log: reports/voice_speed.log
cd "$(dirname "$0")/.."
while pgrep -f "tools/train_ate2_large" >/dev/null; do sleep 60; done
pkill -f "Python -u -m fakenews.telegram_bot"
S=reports/voice_test; mkdir -p "$S"
say -v Milena -o "$S/ru.aiff" "Сенат США одобрил новый бюджет на две тысячи восемнадцатый год"
say -o "$S/en.aiff" "NASA confirms that Mars has no moons"
for f in ru en; do ffmpeg -nostdin -loglevel error -y -i "$S/$f.aiff" -c:a libopus -b:a 24k "$S/$f.ogg"; done
.venv/bin/python - > reports/voice_speed.log 2>&1 <<'PY'
import time
from fakenews.voice import transcribe, device
print('device', device())
for f in ['ru', 'en', 'ru']:
    t = time.monotonic(); text = transcribe(open(f'reports/voice_test/{f}.ogg', 'rb').read())
    print(f, round(time.monotonic() - t, 1), 's:', text, flush=True)
PY
