#!/usr/bin/env bash
################################################################################
# bee-onvif-dashcam Uninstaller
#
# Architectural Context:
#   Stops and disables `bee-onvif` and `bee-mediamtx`, removes custom systemd
#   units, optionally restores the backed-up `wpa_supplicant.conf.orig`, and
#   re-enables the stock Hivemapper Bee Maps services.
################################################################################
set -euo pipefail

BEE_HOST="192.168.0.10"
BEE_USER="root"
PURGE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) BEE_HOST="$2"; shift 2 ;;
    --user) BEE_USER="$2"; shift 2 ;;
    --purge) PURGE=1; shift ;;
    -h|--help)
      echo "Usage: ./scripts/uninstall.sh [--host <ip>] [--user <user>] [--purge]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SSH_TARGET="${BEE_USER}@${BEE_HOST}"
echo "==> Reverting ${SSH_TARGET} to stock Hivemapper services..."

ssh "${SSH_TARGET}" "
  systemctl disable --now bee-onvif.service bee-mediamtx.service 2>/dev/null || true
  rm -f /etc/systemd/system/bee-onvif.service /etc/systemd/system/bee-mediamtx.service
  systemctl daemon-reload
  for svc in configurator hivemapper-folder-purger odc-api beekeeper-plugin video-processor map-ai hivemapper-data-logger redis-handler redis collectd rm_vpu_daemon cpu-mem-logger ping vnstat; do
    systemctl enable \"\${svc}.service\" 2>/dev/null || true
  done
  if [ \"${PURGE}\" = \"1\" ]; then
    rm -rf /data/bee-onvif
  fi
  echo 'Stock services re-enabled. Reboot the Bee to complete restoration.'
"
