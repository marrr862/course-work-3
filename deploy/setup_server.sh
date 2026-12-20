#!/bin/bash
# Runs on the server as root (called by deploy/deploy.sh): system packages, Python environment, bot service.
# Safe to run again after every upload.
set -euo pipefail
APP=/opt/fakenews
export DEBIAN_FRONTEND=noninteractive

apt-get update -q
apt-get install -yq ffmpeg python3 python3-venv python3-pip

id fakenews >/dev/null 2>&1 || useradd --system --home "$APP" --shell /usr/sbin/nologin fakenews

if [ ! -f /swapfile ]; then  # headroom while several transformer models load at once
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

cd "$APP"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -q -r deploy/requirements-server.txt

mkdir -p .hf
chown -R fakenews:fakenews "$APP"
chmod 600 "$APP/.env"

install -m 644 deploy/fakenews-bot.service /etc/systemd/system/fakenews-bot.service
systemctl daemon-reload
systemctl enable fakenews-bot
systemctl restart fakenews-bot
echo "bot service started; logs: journalctl -u fakenews-bot -f"
