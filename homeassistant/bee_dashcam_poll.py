#!/usr/bin/env python3
"""Silent ignition-aware telemetry poller & dynamic host store for Bee Dashcam.

Architectural Context:
    Installed in `/config/bee_dashcam_poll.py` inside Home Assistant. Dashcams
    powered from vehicle ignition USB feeds turn off completely when parked,
    which would cause repeated timeout errors in `home-assistant.log` if polled
    with HA's built-in `rest` integration.

Purpose:
    - Polls `GET http://<host>:8085/status` every 60 seconds and outputs a single
      flattened JSON object (returning `{"online": false, "state_label": "Ignition Off"}`
      with exit code 0 when unreachable).
    - Exposes `config_hash`, echoed live `cfg_*` settings (for bidirectional
      sync verification), `last_action` ACK metadata, and cached Wi-Fi scan
      results (`wifi_scan_options`).
    - Supports `--set-host <ip_or_hostname>` so changing the Bee's static IP from
      the Home Assistant UI updates polling immediately without a YAML edit or
      Home Assistant restart.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

HOST_FILE = Path("/config/.bee_dashcam_host")
SECRETS_FILES = (Path("/config/secrets.yaml"), Path("/config/packages/secrets.yaml"))
HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,127}$")


def _read_secret(key_name: str) -> str:
    for candidate in SECRETS_FILES:
        try:
            if candidate.exists():
                for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    if k.strip() == key_name:
                        cleaned = v.strip().strip('"').strip("'")
                        if cleaned:
                            return cleaned
        except Exception:
            pass
    return ""


def _resolve_host() -> str:
    try:
        if HOST_FILE.exists():
            val = HOST_FILE.read_text(encoding="utf-8").strip()
            if HOST_RE.match(val):
                return val
    except Exception:
        pass
    from_secret = _read_secret("bee_dashcam_host")
    return from_secret if HOST_RE.match(from_secret) else ""


def _write_host(host: str) -> int:
    cleaned = host.strip()
    if not HOST_RE.match(cleaned):
        return 1
    tmp = HOST_FILE.with_suffix(".tmp")
    tmp.write_text(cleaned + "\n", encoding="utf-8")
    os.replace(tmp, HOST_FILE)
    return 0


def _offline_payload(state_label: str = "Ignition Off") -> dict[str, Any]:
    return {
        "online": False,
        "streaming": False,
        "state_label": state_label,
        "face_loaded": False,
        "face_embeds": 0,
    }


def main() -> int:
    """CLI entrypoint for polling or updating the runtime dashcam host."""
    parser = argparse.ArgumentParser(description="Bee Dashcam Home Assistant poller")
    parser.add_argument("--set-host", dest="set_host", default="", help="Persist runtime Bee IP/hostname")
    args = parser.parse_args()

    if args.set_host:
        return _write_host(args.set_host)

    host = _resolve_host()
    token = _read_secret("bee_dashcam_api_token")
    if not host or not token:
        print(json.dumps(_offline_payload("Unconfigured")))
        return 0

    url = f"http://{host}:8085/status"
    req = urllib.request.Request(
        url,
        headers={"X-Bee-Token": token, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.5) as resp:
            if resp.status != 200:
                print(json.dumps(_offline_payload()))
                return 0
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        print(json.dumps(_offline_payload()))
        return 0

    if not isinstance(data, dict) or not data.get("ok"):
        print(json.dumps(_offline_payload()))
        return 0

    cfg = data.get("config") or {}
    stream = data.get("stream") or {}
    telem = data.get("telemetry") or {}
    map_meta = telem.get("map") or {}
    map_upd = data.get("map_update") or {}
    wifi = data.get("wifi") or {}
    events = data.get("events") or {}
    onvif = data.get("onvif") or {}
    ai = data.get("ai") or {}
    lpr = ai.get("lpr") or {}
    face = ai.get("face") or {}
    recent_plates = lpr.get("recent_plates") or []
    top_plate = recent_plates[0] if recent_plates and isinstance(recent_plates[0], dict) else {}
    aiport = data.get("aiport") or {}
    paired = aiport.get("paired_cameras") or []
    first_cam = paired[0] if paired and isinstance(paired[0], dict) else {}
    first_relay = first_cam.get("relay") or {}
    last_act = data.get("last_action") or {}
    scan_list = wifi.get("scan_results") or []
    scan_options = [str(item.get("label")) for item in scan_list if isinstance(item, dict) and item.get("label")]

    streaming = bool(stream.get("streaming", False))
    out: dict[str, Any] = {
        "online": True,
        "state_label": "Streaming" if streaming else "Online",
        "streaming": streaming,
        "config_hash": data.get("config_hash", ""),
        "last_action_message": last_act.get("message", ""),
        "last_action_at": last_act.get("timestamp", 0),
        "mode": stream.get("mode", ""),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "target_fps": stream.get("target_fps"),
        "actual_fps": stream.get("actual_fps"),
        "sub_fps": stream.get("sub_fps"),
        "bitrate_mbps": stream.get("bitrate_mbps"),
        "thermal_throttled": bool(stream.get("thermal_throttled", False)),
        "solar_elevation_deg": stream.get("solar_elevation_deg"),
        "active_exposure_profile": stream.get("active_exposure_profile", cfg.get("exposure_profile", "day")),
        "restarts": stream.get("restarts"),
        "last_error": stream.get("last_error", ""),
        "soc_temp_c": data.get("soc_temp_c"),
        "disk_free_gb": data.get("disk_free_gb"),
        "load1": data.get("load1"),
        "uptime_s": data.get("uptime_s"),
        "timezone": cfg.get("timezone", "UTC"),
        "speed_unit": cfg.get("speed_unit", "km/h"),
        # Echoed Bee config fields for Home Assistant sync verification
        "cfg_label": cfg.get("label", ""),
        "cfg_mode": cfg.get("mode", ""),
        "cfg_video_quality": cfg.get("video_quality", "balanced"),
        "cfg_fps": cfg.get("fps"),
        "cfg_bitrate_kbps": cfg.get("bitrate_kbps"),
        "cfg_osd_enabled": bool(cfg.get("osd_enabled", True)),
        "cfg_osd_show_datetime": bool(cfg.get("osd_show_datetime", True)),
        "cfg_osd_24h": bool(cfg.get("osd_24h", True)),
        "cfg_osd_show_speed": bool(cfg.get("osd_show_speed", True)),
        "cfg_osd_show_limit": bool(cfg.get("osd_show_limit", True)),
        "cfg_osd_show_street": bool(cfg.get("osd_show_street", True)),
        "cfg_osd_show_coords": bool(cfg.get("osd_show_coords", True)),
        "cfg_osd_speed_alert": bool(cfg.get("osd_speed_alert", False)),
        "cfg_osd_position": cfg.get("osd_position", "top_left"),
        "cfg_osd_scale": cfg.get("osd_scale", "medium"),
        "cfg_osd_bg_style": cfg.get("osd_bg_style", "translucent"),
        "cfg_orientation": cfg.get("orientation", "normal"),
        "cfg_timezone": cfg.get("timezone", "UTC"),
        "cfg_speed_unit": cfg.get("speed_unit", "km/h"),
        "cfg_auto_day_night": bool(cfg.get("auto_day_night", True)),
        "cfg_exposure_comp": cfg.get("exposure_comp", 0),
        "cfg_thermal_guard_enabled": bool(cfg.get("thermal_guard_enabled", True)),
        "cfg_aiport_enabled": bool(cfg.get("aiport_enabled", True)),
        "cfg_ai_enabled": bool(cfg.get("ai_enabled", True)),
        "cfg_ai_confidence": cfg.get("ai_confidence", 0.35),
        "cfg_lpr_ocr_enabled": bool(cfg.get("lpr_ocr_enabled", True)),
        "cfg_lpr_shutter_limit_us": cfg.get("lpr_shutter_limit_us", 4000),
        "cfg_onvif_events_enabled": bool(cfg.get("onvif_events_enabled", True)),
        "cfg_imu_trigger_enabled": bool(cfg.get("imu_trigger_enabled", True)),
        "cfg_imu_threshold_g": cfg.get("imu_threshold_g", 0.65),
        "cfg_event_hold_s": cfg.get("event_hold_s", 15),
        # On-VPU AI + Stage-2 Neural LPR telemetry
        "ai_loaded": bool(ai.get("model_loaded", False)),
        "ai_fps": ai.get("ai_fps", 0.0),
        "ai_total_detections": ai.get("total_detections", 0),
        "ai_active_count": ai.get("active_count", 0),
        "lpr_loaded": bool(lpr.get("loaded", False)),
        "lpr_reads": lpr.get("reads", 0),
        "lpr_error": lpr.get("error", ""),
        "lpr_recent_plates": recent_plates,
        "lpr_last_plate": str(top_plate.get("plate") or ""),
        "lpr_last_plate_conf": top_plate.get("confidence", 0.0),
        "face_loaded": bool(face.get("loaded", False)),
        "face_embeds": int(face.get("embeds", 0) or 0),
        # UniFi Protect AI Port X telemetry
        "aiport_adopted": bool(aiport.get("adopted", False)),
        "aiport_connected": bool(aiport.get("connected", False)),
        "aiport_authenticated": bool(aiport.get("authenticated", False)),
        "aiport_controller": aiport.get("controller_host", ""),
        "aiport_mac": aiport.get("mac", ""),
        "aiport_events_emitted": aiport.get("events_emitted", 0),
        "aiport_paired_count": len(paired),
        "aiport_active_sinks": first_relay.get("active_sinks") or [],
        "aiport_last_error": aiport.get("last_error", ""),
        # ONVIF event & IMU detector telemetry
        "motion_active": bool(events.get("motion_active", False)),
        "imu_available": bool(events.get("imu_available", False)),
        "imu_current_g": events.get("current_g", 0.0),
        "imu_peak_g": events.get("peak_g", 0.0),
        "event_count": events.get("event_count", 0),
        "last_event_reason": events.get("last_event_reason", ""),
        "onvif_subscribers": events.get("onvif_subscribers", 0),
        # Auto-pulled NVR / ONVIF adoption details
        "onvif_user": onvif.get("user", ""),
        "onvif_pass": onvif.get("pass", ""),
        "onvif_ip": onvif.get("ip", ""),
        "onvif_port": onvif.get("port", 8080),
        "onvif_port_80_enabled": bool(onvif.get("port_80_enabled", True)),
        "onvif_address": onvif.get("address", ""),
        "rtsp_main_url": onvif.get("rtsp_main", ""),
        "rtsp_sub_url": onvif.get("rtsp_sub", ""),
        "gnss_fix": bool(telem.get("gnss_fix", False)),
        "satellites_used": telem.get("satellites_used", 0),
        "speed_kmh": telem.get("speed_kmh"),
        "speed_limit_kmh": telem.get("speed_limit_kmh"),
        "street": telem.get("street", ""),
        "suburb": telem.get("suburb", ""),
        "lat": telem.get("lat"),
        "lon": telem.get("lon"),
        "wifi_ssid": wifi.get("ssid", ""),
        "wifi_backup_ssid": wifi.get("backup_ssid", ""),
        "wifi_ip": wifi.get("ip", ""),
        "wifi_signal_dbm": wifi.get("signal_dbm"),
        "wifi_reconnect_attempts": wifi.get("reconnect_attempts", 0),
        "wifi_update_status": wifi.get("update_status", "idle"),
        "wifi_update_message": wifi.get("update_message", ""),
        "wifi_scan_options": scan_options,
        "wifi_scanned_at": wifi.get("scanned_at", 0),
        "map_installed": bool(map_meta.get("installed", False)),
        "map_scope": map_meta.get("scope", ""),
        "map_build_date": map_meta.get("build_date", ""),
        "map_geofabrik_lm": map_meta.get("geofabrik_last_modified", ""),
        "map_road_count": map_meta.get("road_count", 0),
        "map_place_count": map_meta.get("place_count", 0),
        "map_db_size_mb": map_meta.get("db_size_mb", 0.0),
        "map_update_status": map_upd.get("status", "idle"),
        "map_update_scope": map_upd.get("scope", ""),
        "map_update_message": map_upd.get("message", ""),
        "map_latest_available": map_upd.get("latest_available", ""),
        "map_update_available": bool(map_upd.get("update_available", False)),
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
