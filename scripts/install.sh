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
  --profile <mode>     Deployment profile: 'protect' (default, 4k_pure + AI Port, stops unused logger/Redis)
                       or 'onvif' (generic NVR + burned-in GPS/speed/street OSD)
  --region <preset>    Initial Geofabrik region to build (e.g. au-qld, au-all, nz, uk, us-california, none)
  --timezone <tz>      Initial OSD timezone (e.g. Australia/Brisbane, America/New_York, UTC)
  --unit <km/h|mph>    Initial OSD speed unit (default: km/h)
  -h, --help           Show this help
EOF
}

BEE_HOST="192.168.0.10"
BEE_USER="root"
PROFILE="protect"
REGION="none"
TIMEZONE="UTC"
SPEED_UNIT="km/h"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) BEE_HOST="$2"; shift 2 ;;
    --user) BEE_USER="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --timezone) TIMEZONE="$2"; shift 2 ;;
    --unit) SPEED_UNIT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ "${PROFILE}" != "protect" && "${PROFILE}" != "onvif" ]]; then
  echo "Invalid --profile '${PROFILE}': expected 'protect' or 'onvif'" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MEDIAMTX_VER="v1.22.1"
MEDIAMTX_SHA256="8e87db9faa4f875a1edbae708cfc817ded30ea24a0a249a7f30ae46015d53bf7"
MEDIAMTX_URL="https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VER}/mediamtx_${MEDIAMTX_VER}_linux_arm64.tar.gz"
LPR_MODEL_URL="https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_relu_v1_global.onnx"
LPR_MODEL_SHA256="2be4fe83fff96088e674545e488e929b4314c773c062d477a1072d2676a1d054"
FACE_PACK_URL="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
FACE_MODEL_SHA256="9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
FACE_DET_SHA256="5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a"
ORT_WHL_URL="https://files.pythonhosted.org/packages/59/08/8fd20460342de561b8964731e015a847efcee45c13d18e812bb337471e69/onnxruntime-1.10.0-cp38-cp38-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"
ORT_WHL_SHA256="618c84c6bff73fd6dd6fcf304eb24a804df6c11f512ddead4cc73074b60012b8"
FB_WHL_URL="https://files.pythonhosted.org/packages/3d/d0/26033c70d642fbc1e35d3619cf3210986fb953c173b1226709f75056c149/flatbuffers-2.0-py2.py3-none-any.whl"
FB_WHL_SHA256="3751954f0604580d3219ae49a85fafec9d85eec599c0b96226e1bc0b48e57474"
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

if [[ "${PROFILE}" == "protect" ]]; then
  echo "==> Downloading & verifying neural LPR OCR + ArcFace face models + ARM64 onnxruntime..."
  curl -fsSL "${LPR_MODEL_URL}" -o "${TMP_DIR}/lpr_ocr.onnx"
  echo "${LPR_MODEL_SHA256}  ${TMP_DIR}/lpr_ocr.onnx" | sha256sum -c -
  curl -fsSL "${FACE_PACK_URL}" -o "${TMP_DIR}/buffalo_sc.zip"
  python3 -c 'import sys, zipfile; zf = zipfile.ZipFile(sys.argv[1]); open(sys.argv[2], "wb").write(zf.read("w600k_mbf.onnx")); open(sys.argv[3], "wb").write(zf.read("det_500m.onnx"))' \
    "${TMP_DIR}/buffalo_sc.zip" "${TMP_DIR}/face_embed.onnx" "${TMP_DIR}/face_det.onnx"
  echo "${FACE_MODEL_SHA256}  ${TMP_DIR}/face_embed.onnx" | sha256sum -c -
  echo "${FACE_DET_SHA256}  ${TMP_DIR}/face_det.onnx" | sha256sum -c -
  curl -fsSL "${ORT_WHL_URL}" -o "${TMP_DIR}/ort.whl"
  echo "${ORT_WHL_SHA256}  ${TMP_DIR}/ort.whl" | sha256sum -c -
  curl -fsSL "${FB_WHL_URL}" -o "${TMP_DIR}/fb.whl"
  echo "${FB_WHL_SHA256}  ${TMP_DIR}/fb.whl" | sha256sum -c -
  mkdir -p "${TMP_DIR}/vendor"
  python3 -c 'import sys, zipfile; [zipfile.ZipFile(w).extractall(sys.argv[1]) for w in sys.argv[2:]]' \
    "${TMP_DIR}/vendor" "${TMP_DIR}/ort.whl" "${TMP_DIR}/fb.whl"
  rm -rf "${TMP_DIR}"/vendor/*.dist-info "${TMP_DIR}"/vendor/*.data
  COPYFILE_DISABLE=1 tar -czf "${TMP_DIR}/vendor.tar.gz" -C "${TMP_DIR}" vendor
  echo "==> Deploying Stage-2 LPR/Face ONNX models & vendored runtime..."
  scp -q "${TMP_DIR}/lpr_ocr.onnx" "${TMP_DIR}/face_embed.onnx" "${TMP_DIR}/face_det.onnx" "${TMP_DIR}/vendor.tar.gz" "${SSH_TARGET}:/data/bee-onvif/"
  ssh "${SSH_TARGET}" "rm -rf /data/bee-onvif/vendor && tar -xzf /data/bee-onvif/vendor.tar.gz -C /data/bee-onvif/ && rm -f /data/bee-onvif/vendor.tar.gz && chown -R root:root /data/bee-onvif/vendor && chmod -R go-w /data/bee-onvif/vendor && chmod 0644 /data/bee-onvif/lpr_ocr.onnx /data/bee-onvif/face_embed.onnx /data/bee-onvif/face_det.onnx"
fi

scp -q \
  "${REPO_DIR}/bee/systemd/bee-mediamtx.service" \
  "${REPO_DIR}/bee/systemd/bee-onvif.service" \
  "${SSH_TARGET}:/etc/systemd/system/"

scp -q "${REPO_DIR}/bee/systemd/10-wlp1s0f1-dhcp.network" "${SSH_TARGET}:/etc/systemd/network/"
scp -q "${REPO_DIR}/bee/systemd/10-link-up.conf" "${SSH_TARGET}:/etc/systemd/system/wpa_supplicant.service.d/"

echo "==> Disabling stock cloud/OTA services (${PROFILE} profile)..."
PROTECT_TRIM_SVCS=""
if [[ "${PROFILE}" == "protect" ]]; then
  PROTECT_TRIM_SVCS="hivemapper-data-logger redis-handler redis collectd rm_vpu_daemon cpu-mem-logger ping vnstat"
else
  # Restore data-logger + Redis if switching back from Protect profile to ONVIF/OSD
  ssh "${SSH_TARGET}" "for svc in hivemapper-data-logger redis-handler redis; do systemctl enable --now \"\${svc}.service\" 2>/dev/null || true; done"
fi

ssh "${SSH_TARGET}" "chmod +x /data/bee-onvif/mediamtx /data/bee-onvif/*.py && \
  for svc in map-ai video-processor beekeeper-plugin odc-api mender-client hivemapper-folder-purger mitmproxy configurator ${PROTECT_TRIM_SVCS}; do \
    systemctl disable --now \"\${svc}.service\" 2>/dev/null || true; \
  done && \
  systemctl enable wpa_supplicant.service systemd-networkd.service 2>/dev/null || true && \
  systemctl daemon-reload && \
  systemctl enable bee-mediamtx.service bee-onvif.service && \
  systemctl restart bee-mediamtx.service && \
  systemctl restart bee-onvif.service"

echo "==> Applying initial profile (${PROFILE}), timezone (${TIMEZONE}) & unit (${SPEED_UNIT})..."
ssh "${SSH_TARGET}" "python3 -c '
import sys, time
sys.path.insert(0, \"/data/bee-onvif\")
from config_store import ConfigStore
patch = {\"timezone\": \"${TIMEZONE}\", \"speed_unit\": \"${SPEED_UNIT}\"}
if \"${PROFILE}\" == \"protect\":
    patch.update({
        \"mode\": \"4k_pure\",
        \"video_quality\": \"high\",
        \"aiport_enabled\": True,
        \"ai_enabled\": True,
        \"lpr_ocr_enabled\": True,
        \"face_embed_enabled\": True,
        \"imu_trigger_enabled\": False,
    })
else:
    patch.update({
        \"mode\": \"1080p_osd\",
        \"video_quality\": \"balanced\",
        \"aiport_enabled\": False,
    })
# Wait briefly for bee-onvif startup to initialize config.json
for _ in range(10):
    try:
        cs = ConfigStore(\"/data/bee-onvif/config.json\")
        cs.update(patch)
        break
    except Exception:
        time.sleep(1)
'" && ssh "${SSH_TARGET}" "systemctl restart bee-onvif.service"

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
