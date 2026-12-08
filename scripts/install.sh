#!/usr/bin/env bash
################################################################################
# bee-onvif-dashcam Installer
#
# Architectural Context:
#   Deploys the sanitized local ONVIF/RTSP dashcam stack onto a Hivemapper Bee
#   over SSH from a workstation/server, disables conflicting stock Bee Maps
#   cloud daemons (preserving depthai_gate, hivemapper-data-logger, and recovery
#   hostapd), downloads & SHA-256 verifies MediaMTX v1.22.1 ARM64, and starts
#   persistent systemd services.
################################################################################
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./scripts/install.sh [OPTIONS]

Options:
  --host <ip>          Bee SSH IP/hostname (default: 192.168.0.10)
  --user <user>        SSH username (default: root)
  --region <preset>    Initial Geofabrik region to build (e.g. au-qld, au-all, nz, uk, us-california, none)
  --timezone <tz>      Initial OSD timezone (e.g. Australia/Brisbane, America/New_York, UTC)
  --unit <km/h|mph>    Initial OSD speed unit (default: km/h)
  -h, --help           Show this help
EOF
}

BEE_HOST="192.168.0.10"
BEE_USER="root"
REGION="none"
TIMEZONE="UTC"
SPEED_UNIT="km/h"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) BEE_HOST="$2"; shift 2 ;;
    --user) BEE_USER="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --timezone) TIMEZONE="$2"; shift 2 ;;
    --unit) SPEED_UNIT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MEDIAMTX_VER="v1.22.1"
MEDIAMTX_SHA256="8e87db9faa4f875a1edbae708cfc817ded30ea24a0a249a7f30ae46015d53bf7"
MEDIAMTX_URL="https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VER}/mediamtx_${MEDIAMTX_VER}_linux_arm64.tar.gz"
SSH_TARGET="${BEE_USER}@${BEE_HOST}"

echo "==> Installing bee-onvif-dashcam to ${SSH_TARGET}..."

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

if [[ ! -f "${REPO_DIR}/bee/mediamtx" ]]; then
  echo "==> Downloading MediaMTX ${MEDIAMTX_VER} (linux/arm64)..."
  curl -fsSL "${MEDIAMTX_URL}" -o "${TMP_DIR}/mediamtx.tar.gz"
  echo "${MEDIAMTX_SHA256}  ${TMP_DIR}/mediamtx.tar.gz" | sha256sum -c -
  tar -xzf "${TMP_DIR}/mediamtx.tar.gz" -C "${TMP_DIR}" mediamtx
  MEDIAMTX_BIN="${TMP_DIR}/mediamtx"
else
  MEDIAMTX_BIN="${REPO_DIR}/bee/mediamtx"
fi

ssh "${SSH_TARGET}" "mkdir -p /data/bee-onvif/backup /etc/systemd/system/wpa_supplicant.service.d && \
  if [ -f /etc/wpa_supplicant.conf ] && [ ! -f /data/bee-onvif/backup/wpa_supplicant.conf.orig ]; then \
    cp /etc/wpa_supplicant.conf /data/bee-onvif/backup/wpa_supplicant.conf.orig; \
  fi"

echo "==> Copying application files..."
scp -q \
  "${REPO_DIR}"/bee/*.py \
  "${REPO_DIR}/bee/mediamtx.yml" \
  "${MEDIAMTX_BIN}" \
  "${SSH_TARGET}:/data/bee-onvif/"

scp -q \
  "${REPO_DIR}/bee/systemd/bee-mediamtx.service" \
  "${REPO_DIR}/bee/systemd/bee-onvif.service" \
  "${SSH_TARGET}:/etc/systemd/system/"

scp -q "${REPO_DIR}/bee/systemd/10-wlp1s0f1-dhcp.network" "${SSH_TARGET}:/etc/systemd/network/"
scp -q "${REPO_DIR}/bee/systemd/10-link-up.conf" "${SSH_TARGET}:/etc/systemd/system/wpa_supplicant.service.d/"

echo "==> Disabling stock cloud/OTA services (keeping depthai_gate, data-logger, and recovery hostapd)..."
ssh "${SSH_TARGET}" "chmod +x /data/bee-onvif/mediamtx /data/bee-onvif/*.py && \
  for svc in map-ai video-processor beekeeper-plugin odc-api mender-client hivemapper-folder-purger mitmproxy configurator; do \
    systemctl disable --now \"\${svc}.service\" 2>/dev/null || true; \
  done && \
  systemctl enable wpa_supplicant.service systemd-networkd.service 2>/dev/null || true && \
  systemctl daemon-reload && \
  systemctl enable bee-mediamtx.service bee-onvif.service && \
  systemctl restart bee-mediamtx.service && \
  systemctl restart bee-onvif.service"

echo "==> Applying initial timezone (${TIMEZONE}) & unit (${SPEED_UNIT})..."
ssh "${SSH_TARGET}" "python3 -c '
import sys, time
sys.path.insert(0, \"/data/bee-onvif\")
from config_store import ConfigStore
# Wait briefly for bee-onvif startup to initialize config.json
for _ in range(10):
    try:
        cs = ConfigStore(\"/data/bee-onvif/config.json\")
        cs.update({\"timezone\": \"${TIMEZONE}\", \"speed_unit\": \"${SPEED_UNIT}\"})
        break
    except Exception:
        time.sleep(1)
'"

if [[ "${REGION}" != "none" ]]; then
  echo "==> Building offline OSM road & speed-limit DB for region '${REGION}'..."
  ssh "${SSH_TARGET}" "python3 /data/bee-onvif/update_maps.py --region '${REGION}'"
  ssh "${SSH_TARGET}" "systemctl restart bee-onvif.service"
fi

echo "==> Credentials generated on device (add to Home Assistant secrets.yaml):"
ssh "${SSH_TARGET}" "python3 -c '
import json
with open(\"/data/bee-onvif/config.json\") as f:
    c = json.load(f)
print(\"ONVIF Username:\", c.get(\"onvif_user\"))
print(\"ONVIF Password:\", c.get(\"onvif_pass\"))
print(\"HA secrets.yaml:\")
print(\"  bee_dashcam_api_token: \\\"\" + c.get(\"api_token\", \"\") + \"\\\"\")
print(\"  bee_dashcam_host: \\\"${BEE_HOST}\\\"\")
'"
