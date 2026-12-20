#!/bin/bash
# Web site (http://127.0.0.1:8000) that restarts itself if it stops, and keeps the Mac from idle-sleeping.
# Opened in Terminal at login by tools/install_bot_service.sh (same reason as bot_forever.command: macOS lets
# Terminal, not background launchd jobs, read the Desktop folder). Logs: logs/site.log
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
while true; do
  if lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port 8000 is already in use (the site is running elsewhere); this window does not start a second one"; break
  fi
  /usr/bin/caffeinate -i .venv/bin/python -u -m uvicorn fakenews.app:app --host 127.0.0.1 --port 8000 2>&1 | tee -a logs/site.log
  echo "site stopped ($(date '+%H:%M')), restarting in 15 s"; sleep 15
done
