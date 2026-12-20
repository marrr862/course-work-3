#!/bin/bash
# Start the Telegram bot and the web site (http://127.0.0.1:8000) automatically when you log in to the Mac.
# Two login agents open tools/bot_forever.command and tools/site_forever.command in Terminal; each restarts its
# program if it stops and prevents idle sleep while it runs (closing the lid still sleeps the Mac).
# Why Terminal: macOS does not let background launchd jobs read folders on the Desktop.
# Usage:  bash tools/install_bot_service.sh          install and start now
#         bash tools/install_bot_service.sh remove   uninstall (close the Terminal windows to stop them)
set -e
cd "$(dirname "$0")/.."
install_agent() {  # install_agent <label> <script>
  local LABEL=$1 SCRIPT=$2 PLIST="$HOME/Library/LaunchAgents/$1.plist"
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  if [ "$MODE" = remove ]; then rm -f "$PLIST"; echo "removed $LABEL"; return; fi
  chmod +x "$SCRIPT"
  mkdir -p "$HOME/Library/LaunchAgents"
  cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/usr/bin/open</string><string>-a</string><string>Terminal</string><string>$PWD/$SCRIPT</string></array>
  <key>RunAtLoad</key><true/>
</dict></plist>
PL
  launchctl bootstrap "gui/$(id -u)" "$PLIST"
  echo "installed: $PLIST"
}
MODE=${1:-install}
if [ "$MODE" != remove ]; then  # stop copies started by hand, so the agents' windows own the bot and the site
  pkill -f "fakenews.telegram_bot" 2>/dev/null || true
  pkill -f "uvicorn fakenews.app:app --host 127.0.0.1 --port 8000" 2>/dev/null || true
  sleep 3
fi
install_agent am.coursework.fakenews-bot tools/bot_forever.command
install_agent am.coursework.fakenews-site tools/site_forever.command
