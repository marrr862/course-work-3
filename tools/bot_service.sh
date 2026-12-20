#!/bin/bash
# Runs the Telegram bot and keeps the Mac from idle-sleeping while it runs.
# Started by launchd (see tools/install_bot_service.sh); launchd restarts it if it stops.
cd "$(dirname "$0")/.." || exit 1
exec /usr/bin/caffeinate -i .venv/bin/python -u -m fakenews.telegram_bot
