#!/bin/bash
# Upload the bot (code, .env and the runtime models listed in deploy/bot_files.txt, about 8 GB) to the
# server and (re)start it there as a systemd service.
#   deploy/deploy.sh SERVER_IP
# Google Cloud logs in as an ordinary user with sudo: FAKENEWS_SSH_USER=fakenews-admin deploy/deploy.sh IP
# Later uploads only send changed files.
set -euo pipefail
IP=${1:?usage: deploy/deploy.sh SERVER_IP}
KEY=${FAKENEWS_SSH_KEY:-$HOME/.ssh/fakenews_cloud}
LOGIN=${FAKENEWS_SSH_USER:-root}
cd "$(dirname "$0")/.."

SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
ssh "${SSH_OPTS[@]}" "$LOGIN@$IP" "sudo mkdir -p /opt/fakenews && sudo chown -R $LOGIN /opt/fakenews"

FILES=(fakenews deploy .env)
while IFS= read -r path; do [ -n "$path" ] && FILES+=("$path"); done < deploy/bot_files.txt

rsync -az --relative --partial --stats --exclude '__pycache__' --exclude '*.pyc' \
  -e "ssh ${SSH_OPTS[*]}" "${FILES[@]}" "$LOGIN@$IP:/opt/fakenews/"

ssh "${SSH_OPTS[@]}" "$LOGIN@$IP" 'sudo bash /opt/fakenews/deploy/setup_server.sh'
