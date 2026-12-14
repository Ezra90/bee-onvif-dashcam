#!/usr/bin/env python3
"""Atomic configuration & credential persistence for bee-onvif-dashcam.

Architectural Context:
    Stores runtime stream settings, OSD layout options, timezone/units, map
    region preference, and auto-generated credentials on the writable /data
    partition of the Hivemapper Bee (since the root filesystem is read-only).

Purpose:
    Provides thread-safe configuration access with schema coercion and atomic
    temp-file + fsync + replace writes so ignition-off power cuts never corrupt
    device settings or credentials.

Design Decisions:
    - Generates cryptographically random 128-bit `api_token` and 16-character
      `onvif_pass` on first launch rather than shipping default passwords.
    - Enforces mode/range bounds on every write so malformed Home Assistant or
      API inputs cannot crash the DepthAI pipeline.
    - Frame rate and main bitrate are auto-tuned per stream mode from a simple
      `video_quality` tier (high / balanced / cellular) so end users cannot
      pick combinations the Myriad X encoder or a cellular uplink cannot
      sustain. Explicit `fps` / `bitrate_kbps` API overrides still win when
      supplied in the same patch (power-user escape hatch).
"""

import hashlib
import json
import os
import secrets
import threading
from typing import Any, Dict, Tuple

DEFAULT_CONFIG_PATH = "/data/bee-onvif/config.json"

STREAM_MODES = ("4k_pure", "1440p_osd", "1080p_osd", "720p_osd")
VIDEO_QUALITIES = ("high", "balanced", "cellular")

# Per-mode encoder profile: sustainable frame rate plus main-stream bitrate
# (kbps) for each quality tier. Values sit inside the _coerce() bounds.
# With stereo OV9282 FSYNC peers set to `THE_800_P` and stock telemetry daemons
# trimmed (`--profile protect`), `4k_pure` runs smoothly at 24 fps (`~72.7 C`).
MODE_QUALITY_PRESETS: Dict[str, Dict[str, int]] = {
    "4k_pure": {"fps": 24, "high": 18000, "balanced": 11000, "cellular": 6000},
    "1440p_osd": {"fps": 15, "high": 10000, "balanced": 8000, "cellular": 4000},
    "1080p_osd": {"fps": 20, "high": 8000, "balanced": 6000, "cellular": 3000},
    "720p_osd": {"fps": 30, "high": 5500, "balanced": 4000, "cellular": 2000},
}


def resolve_stream_profile(mode: str, quality: str) -> Tuple[int, int]:
    """Return the (fps, bitrate_kbps) pair tuned for a stream mode + quality tier."""
    preset = MODE_QUALITY_PRESETS.get(mode, MODE_QUALITY_PRESETS["1080p_osd"])
    tier = quality if quality in VIDEO_QUALITIES else "balanced"
    return preset["fps"], preset[tier]

_HASH_EXCLUDED = {
    "api_token",
    "onvif_pass",
    "onvif_user",
    "onvif_port",
    "onvif_enable_port_80",
    "api_port",
    "rtsp_port",
    "aiport_https_port",
}

DEFAULTS: Dict[str, Any] = {
    "label": "Front Dashcam",
    "mode": "1080p_osd",
    "video_quality": "balanced",
    "fps": 20,
    "bitrate_kbps": 6000,
    "sub_bitrate_kbps": 800,
    "osd_enabled": True,
    "osd_show_datetime": True,
    "osd_24h": True,
    "osd_show_speed": True,
    "osd_show_limit": True,
    "osd_show_street": True,
    "osd_show_coords": True,
    "osd_speed_alert": False,
    "osd_position": "top_left",
    "osd_scale": "medium",
    "osd_bg_style": "translucent",
    "orientation": "normal",
    "timezone": "UTC",
    "speed_unit": "km/h",
    "map_region": "au-all",
    "auto_day_night": True,
    "exposure_profile": "day",
    "exposure_comp": 0,
    "thermal_guard_enabled": True,
    "onvif_events_enabled": True,
    "imu_trigger_enabled": True,
    "imu_threshold_g": 0.65,
    "event_hold_s": 15,
    "ai_enabled": True,
    "ai_confidence": 0.35,
    "ai_model_path": "/data/zoo_v2/privacy.blob",
    "lpr_ocr_enabled": True,
    "lpr_model_path": "/data/bee-onvif/lpr_ocr.onnx",
    "lpr_shutter_limit_us": 4000,
    "face_embed_enabled": True,
    "face_model_path": "/data/bee-onvif/face_embed.onnx",
    "face_det_model_path": "/data/bee-onvif/face_det.onnx",
    "aiport_enabled": True,
    "aiport_hostname": "Bee-AI-Port",
    "aiport_https_port": 443,
    "aiport_controller_host": "",
    "onvif_user": "protect",
    "onvif_port": 8080,
    "onvif_enable_port_80": True,
    "api_port": 8085,
    "rtsp_port": 8554,
}


class ConfigStore:
    """Thread-safe JSON config store with atomic temp+fsync+replace writes."""

    def __init__(self, path: str = DEFAULT_CONFIG_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._cfg: Dict[str, Any] = {}
        self.load_or_init()

    def load_or_init(self) -> Dict[str, Any]:
        """Load config.json from disk, backfilling defaults and credentials."""
        with self._lock:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            data: Dict[str, Any] = {}
            if os.path.exists(self.path):
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)

            changed = False
            # One-time migration: configs written before video_quality existed
            # carry hand-picked fps/bitrate; snap them to the tuned profile.
            if "video_quality" not in data:
                mode = self._coerce("mode", data.get("mode", DEFAULTS["mode"]))
                data["fps"], data["bitrate_kbps"] = resolve_stream_profile(mode, "balanced")
                changed = True
            for k, v in DEFAULTS.items():
                if k not in data:
                    data[k] = v
                    changed = True

            if not data.get("api_token"):
                data["api_token"] = secrets.token_hex(16)
                changed = True

            if not data.get("onvif_pass"):
                alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789"
                data["onvif_pass"] = "".join(secrets.choice(alphabet) for _ in range(16))
                changed = True

            self._cfg = data
            if changed or not os.path.exists(self.path):
                self._write_atomic(data)
            return dict(self._cfg)

    def _write_atomic(self, data: Dict[str, Any]) -> None:
        tmp_path = f"{self.path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self.path)

    def get(self) -> Dict[str, Any]:
        """Return a shallow copy of the active configuration."""
        with self._lock:
            return dict(self._cfg)

    def get_config_hash(self) -> str:
        """Return an 8-char SHA-256 checksum over canonical user-facing settings."""
        with self._lock:
            subset = {k: v for k, v in self._cfg.items() if k not in _HASH_EXCLUDED}
        canonical = json.dumps(subset, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:8]

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        """Validate, coerce, merge, and atomically persist configuration updates."""
        with self._lock:
            merged = dict(self._cfg)
            for k, v in patch.items():
                if k in DEFAULTS:
                    merged[k] = self._coerce(k, v)
            if "mode" in patch or "video_quality" in patch:
                fps, bitrate = resolve_stream_profile(merged["mode"], merged["video_quality"])
                if "fps" not in patch:
                    merged["fps"] = fps
                if "bitrate_kbps" not in patch:
                    merged["bitrate_kbps"] = bitrate
            self._cfg = merged
            self._write_atomic(merged)
            return dict(self._cfg)

    @staticmethod
    def _coerce(key: str, val: Any) -> Any:
        if key in (
            "osd_enabled",
            "osd_show_datetime",
            "osd_24h",
            "osd_show_speed",
            "osd_show_limit",
            "osd_show_street",
            "osd_show_coords",
            "osd_speed_alert",
            "auto_day_night",
            "thermal_guard_enabled",
            "onvif_events_enabled",
            "imu_trigger_enabled",
            "ai_enabled",
            "lpr_ocr_enabled",
            "face_embed_enabled",
            "aiport_enabled",
            "onvif_enable_port_80",
        ):
            if isinstance(val, str):
                return val.strip().lower() in ("1", "true", "yes", "on")
            return bool(val)
        if key == "imu_threshold_g":
            return round(max(0.15, min(3.0, float(val))), 2)
        if key == "ai_confidence":
            return round(max(0.15, min(0.90, float(val))), 2)
        if key in ("fps", "bitrate_kbps", "sub_bitrate_kbps", "exposure_comp", "event_hold_s", "lpr_shutter_limit_us", "aiport_https_port"):
            iv = int(round(float(val)))
            if key == "fps":
                return max(5, min(30, iv))
            if key == "bitrate_kbps":
                return max(1000, min(24000, iv))
            if key == "sub_bitrate_kbps":
                return max(200, min(2000, iv))
            if key == "exposure_comp":
                return max(-4, min(4, iv))
            if key == "event_hold_s":
                return max(5, min(60, iv))
            if key == "lpr_shutter_limit_us":
                return max(0, min(33000, iv))
            if key == "aiport_https_port":
                return max(1, min(65535, iv))
        if key == "aiport_hostname":
            return str(val).strip()[:40] or "Bee-AI-Port"
        if key == "aiport_controller_host":
            host = str(val).strip()[:128]
            if not host or any(c.isspace() for c in host) or "/" in host or ".." in host:
                return ""
            return host
        if key == "ai_model_path":
            path = str(val).strip()[:256]
            if not path or ".." in path:
                return "/data/zoo_v2/privacy.blob"
            return path
        if key == "lpr_model_path":
            path = str(val).strip()[:256]
            if not path or ".." in path:
                return "/data/bee-onvif/lpr_ocr.onnx"
            return path
        if key == "face_model_path":
            path = str(val).strip()[:256]
            if not path or ".." in path:
                return "/data/bee-onvif/face_embed.onnx"
            return path
        if key == "face_det_model_path":
            path = str(val).strip()[:256]
            if not path or ".." in path:
                return "/data/bee-onvif/face_det.onnx"
            return path
        if key == "mode":
            s = str(val).strip().lower()
            return s if s in STREAM_MODES else "1080p_osd"
        if key == "video_quality":
            s = str(val).strip().lower()
            return s if s in VIDEO_QUALITIES else "balanced"
        if key == "osd_position":
            s = str(val).strip().lower()
            return s if s in ("top_left", "bottom_left") else "top_left"
        if key == "osd_scale":
            s = str(val).strip().lower()
            return s if s in ("small", "medium", "large") else "medium"
        if key == "osd_bg_style":
            s = str(val).strip().lower()
            return s if s in ("translucent", "solid", "minimal") else "translucent"
        if key == "orientation":
            s = str(val).strip().lower()
            return s if s in ("normal", "rotate_180") else "normal"
        if key == "exposure_profile":
            s = str(val).strip().lower()
            return s if s in ("day", "night") else "day"
        if key == "speed_unit":
            s = str(val).strip().lower()
            return "mph" if s == "mph" else "km/h"
        if key == "timezone":
            tz = str(val).strip()[:64]
            if not tz or ".." in tz or tz.startswith("/"):
                return "UTC"
            return tz
        if key == "map_region":
            reg = str(val).strip().lower()[:128]
            return reg or "au-all"
        if key == "label":
            return str(val).strip()[:40] or "Front Dashcam"
        return val
