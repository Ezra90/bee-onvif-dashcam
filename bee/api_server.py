#!/usr/bin/env python3
"""Token-protected Flask control, Wi-Fi & telemetry API (:8085) for Home Assistant.

Architectural Context:
    Runs on the Bee alongside the DepthAI streamer and ONVIF server, giving Home
    Assistant or automation scripts an authenticated REST control plane.

Purpose:
    Exposes live stream/GNSS/Wi-Fi/map telemetry (`GET /status`), JPEG snapshots,
    hot-reloadable OSD/video/exposure config (`POST /config`), fail-safe Wi-Fi
    switching (`POST /network/wifi`), Geofabrik map update checks/builds, and
    device actions (`restart_stream`, `reboot`).

Design Decisions:
    - Uses Flask 1.1.1-compatible `@app.route(..., methods=[...])` decorators to
      match the stock Yocto Python 3.8 environment without extra upgrades.
    - Accepts `X-Bee-Token`, `?token=`, or HTTP Basic Auth (`password == api_token`)
      so Home Assistant `rest_command` and `template` entities integrate cleanly.
    - Never returns `api_token`, `onvif_pass`, or Wi-Fi PSKs in any response.
"""

import hmac
import logging
import os
import subprocess
import threading
import time
import urllib.request
from typing import Any, Dict, Optional

from flask import Flask, Response, jsonify, request
from werkzeug.serving import make_server

from bee_osd import OsdEngine
from bee_streamer import BeeStreamer
from config_store import ConfigStore
from update_maps import head_check_url, resolve_region_urls
from wifi_manager import WifiManager

SNAPSHOT_PATH = "/dev/shm/bee_latest_snapshot.jpg" if os.path.isdir("/dev/shm") else "/tmp/bee_latest_snapshot.jpg"
UPDATE_MAPS_SCRIPT = "/data/bee-onvif/update_maps.py"


def _read_disk_free_gb() -> Optional[float]:
    for target in ("/data", "/"):
        if os.path.exists(target):
            try:
                st = os.statvfs(target)
                return round((st.f_bavail * st.f_frsize) / (1024 ** 3), 2)
            except Exception:
                continue
    return None


def _read_soc_temp_c() -> Optional[float]:
    try:
        with open("/sys/class/thermal/thermal_zone3/temp", "r", encoding="utf-8") as f:
            return round(int(f.read().strip()) / 1000.0, 1)
    except Exception:
        return None


def _read_uptime_s() -> int:
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            return int(float(f.read().split()[0]))
    except Exception:
        return 0


class ApiServer:
    """Hosts the authenticated REST API on :8085."""

    def __init__(
        self,
        config_store: ConfigStore,
        osd_engine: OsdEngine,
        streamer: BeeStreamer,
        wifi_mgr: WifiManager,
        event_engine: Optional[Any] = None,
        onvif_server: Optional[Any] = None,
        ai_engine: Optional[Any] = None,
        aiport_server: Optional[Any] = None,
    ) -> None:
        self.config_store = config_store
        self.osd_engine = osd_engine
        self.streamer = streamer
        self.wifi_mgr = wifi_mgr
        self.event_engine = event_engine
        self.onvif_server = onvif_server
        self.ai_engine = ai_engine
        self.aiport_server = aiport_server
        self._server = None
        self._thread: Optional[threading.Thread] = None

        self._map_lock = threading.Lock()
        self._map_state: Dict[str, Any] = {
            "status": "idle",
            "scope": "",
            "message": "",
            "started_at": 0,
            "finished_at": 0,
            "latest_available": "",
            "update_available": False,
        }
        self._action_lock = threading.Lock()
        self._last_action: Dict[str, Any] = {
            "message": "Daemon ready",
            "timestamp": int(time.time()),
        }

    def _record_action(self, message: str) -> Dict[str, Any]:
        with self._action_lock:
            self._last_action = {"message": message, "timestamp": int(time.time())}
            return dict(self._last_action)

    def start(self) -> None:
        """Start the threaded Werkzeug HTTP server on the configured API port."""
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        app = self._build_app()
        port = int(self.config_store.get().get("api_port", 8085))
        self._server = make_server("0.0.0.0", port, app, threaded=True)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the Werkzeug HTTP server gracefully."""
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass

    def _is_authorized(self) -> bool:
        expected = str(self.config_store.get().get("api_token", ""))
        provided = request.headers.get("X-Bee-Token", "") or request.args.get("token", "")
        if not provided and request.authorization and request.authorization.password:
            provided = request.authorization.password
        if not expected or not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def _build_app(self) -> Flask:
        app = Flask("bee-onvif-api")
        parent = self

        @app.before_request
        def _auth() -> Optional[Response]:
            if not parent._is_authorized():
                return jsonify({"error": "unauthorized"}), 401
            return None

        @app.route("/status", methods=["GET"])
        def status() -> Response:
            cfg = parent.config_store.get()
            safe_cfg = {k: v for k, v in cfg.items() if k not in ("api_token", "onvif_pass")}
            cfg_hash = parent.config_store.get_config_hash()
            telem = parent.osd_engine.get_telemetry()
            stream = parent.streamer.get_stats()
            wifi = parent.wifi_mgr.get_status()
            events: Dict[str, Any] = (
                parent.event_engine.get_status()
                if parent.event_engine is not None
                else {"motion_active": False, "imu_available": False, "event_count": 0}
            )
            events["onvif_subscribers"] = (
                parent.onvif_server.get_subscriber_count() if parent.onvif_server is not None else 0
            )
            ai_status: Dict[str, Any] = (
                parent.ai_engine.get_status()
                if parent.ai_engine is not None
                else {"enabled": False, "model_loaded": False}
            )
            aiport_status: Dict[str, Any] = (
                parent.aiport_server.get_status()
                if parent.aiport_server is not None
                else {"enabled": False, "adopted": False, "connected": False}
            )
            cur_ip = wifi.get("ip") or (parent.onvif_server._current_ip() if parent.onvif_server is not None else "")
            onvif_port = int(cfg.get("onvif_port", 8080))
            rtsp_port = int(cfg.get("rtsp_port", 8554))
            onvif_info = {
                "user": str(cfg.get("onvif_user", "protect")),
                "pass": str(cfg.get("onvif_pass", "")),
                "ip": cur_ip,
                "port": onvif_port,
                "port_80_enabled": bool(cfg.get("onvif_enable_port_80", True)),
                "address": f"{cur_ip}:{onvif_port}" if cur_ip else "",
                "rtsp_main": f"rtsp://{cur_ip}:{rtsp_port}/main" if cur_ip else "",
                "rtsp_sub": f"rtsp://{cur_ip}:{rtsp_port}/sub" if cur_ip else "",
            }
            with parent._map_lock:
                map_job = dict(parent._map_state)
            with parent._action_lock:
                last_action = dict(parent._last_action)
            return jsonify({
                "ok": True,
                "uptime_s": _read_uptime_s(),
                "load1": round(os.getloadavg()[0], 2),
                "soc_temp_c": _read_soc_temp_c(),
                "disk_free_gb": _read_disk_free_gb(),
                "config_hash": cfg_hash,
                "last_action": last_action,
                "config": safe_cfg,
                "stream": stream,
                "telemetry": telem,
                "wifi": wifi,
                "events": events,
                "ai": ai_status,
                "aiport": aiport_status,
                "onvif": onvif_info,
                "map_update": map_job,
            })

        @app.route("/snapshot.jpg", methods=["GET"])
        def snapshot() -> Response:
            if not os.path.exists(SNAPSHOT_PATH):
                return jsonify({"error": "snapshot unavailable"}), 503
            with open(SNAPSHOT_PATH, "rb") as f:
                data = f.read()
            return Response(data, status=200, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

        @app.route("/config", methods=["POST"])
        def update_config() -> Response:
            patch = request.get_json(silent=True) or {}
            if not isinstance(patch, dict):
                return jsonify({"error": "invalid json"}), 400
            prev = parent.config_store.get()
            updated = parent.config_store.update(patch)
            cfg_hash = parent.config_store.get_config_hash()

            reload_keys = (
                "mode",
                "video_quality",
                "fps",
                "bitrate_kbps",
                "sub_bitrate_kbps",
                "orientation",
                "ai_enabled",
                "ai_confidence",
                "ai_model_path",
            )
            needs_reload = any(prev.get(k) != updated.get(k) for k in reload_keys)
            aiport_toggled = (
                parent.aiport_server is not None
                and prev.get("aiport_enabled") != updated.get("aiport_enabled")
            )
            if aiport_toggled:
                if bool(updated.get("aiport_enabled", True)):
                    parent.aiport_server.start()
                else:
                    parent.aiport_server.stop()

            if needs_reload:
                parent.streamer.request_reload()
                ack = parent._record_action(f"Config saved ({cfg_hash}) — reloading stream")
            elif aiport_toggled:
                state_label = "Protect AI Port" if updated.get("aiport_enabled") else "Generic ONVIF NVR"
                ack = parent._record_action(f"Config saved ({cfg_hash}) — {state_label}")
            elif (
                prev.get("exposure_profile") != updated.get("exposure_profile")
                or prev.get("exposure_comp") != updated.get("exposure_comp")
                or prev.get("auto_day_night") != updated.get("auto_day_night")
                or prev.get("lpr_shutter_limit_us") != updated.get("lpr_shutter_limit_us")
            ):
                parent.streamer.apply_exposure()
                ack = parent._record_action(f"Config & exposure saved ({cfg_hash})")
            else:
                ack = parent._record_action(f"Config saved ({cfg_hash}) — OSD instant")

            safe_cfg = {k: v for k, v in updated.items() if k not in ("api_token", "onvif_pass")}
            return jsonify({
                "ok": True,
                "reloading_stream": needs_reload,
                "config_hash": cfg_hash,
                "last_action": ack,
                "config": safe_cfg,
            })

        @app.route("/network/wifi/scan", methods=["POST"])
        def scan_wifi() -> Response:
            ok, results, msg = parent.wifi_mgr.scan_networks()
            ack = parent._record_action(msg if ok else f"Wi-Fi scan failed: {msg}")
            return jsonify({"ok": ok, "message": msg, "last_action": ack, "results": results}), (200 if ok else 502)

        @app.route("/network/wifi", methods=["POST"])
        def update_wifi() -> Response:
            body = request.get_json(silent=True) or {}
            ssid = str(body.get("ssid", ""))
            psk = str(body.get("psk", "") or body.get("password", ""))
            ok, msg = parent.wifi_mgr.start_update(ssid, psk)
            ack = parent._record_action(msg)
            return jsonify({"ok": ok, "message": msg, "last_action": ack}), (200 if ok else 400)

        @app.route("/maps/check", methods=["POST"])
        def maps_check() -> Response:
            body = request.get_json(silent=True) or {}
            cfg = parent.config_store.get()
            region = str(body.get("region") or body.get("scope") or cfg.get("map_region", "au-all"))
            try:
                targets = resolve_region_urls(region)
                latest_lm = head_check_url(targets[0][1])
                meta = parent.osd_engine.get_map_meta()
                inst_lm = meta.get("geofabrik_last_modified", "")
                avail = bool(latest_lm and latest_lm != inst_lm)
                with parent._map_lock:
                    parent._map_state["latest_available"] = latest_lm
                    parent._map_state["update_available"] = avail
                ack = parent._record_action(
                    f"Map check ({region}): {'update available' if avail else 'up to date'}"
                )
                return jsonify({
                    "ok": True,
                    "region": region,
                    "installed_build_date": meta.get("build_date", ""),
                    "installed_geofabrik_last_modified": inst_lm,
                    "latest_available": latest_lm,
                    "update_available": avail,
                    "last_action": ack,
                })
            except Exception as exc:
                parent._record_action(f"Map check failed: {exc}")
                return jsonify({"ok": False, "error": str(exc)}), 502

        @app.route("/maps/update", methods=["POST"])
        def maps_update() -> Response:
            body = request.get_json(silent=True) or {}
            cfg = parent.config_store.get()
            region = str(body.get("region") or body.get("scope") or cfg.get("map_region", "au-all")).strip()
            try:
                resolve_region_urls(region)
            except ValueError as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400

            with parent._map_lock:
                if parent._map_state["status"] in ("downloading", "building"):
                    return jsonify({"ok": False, "error": "update already running", "map_update": dict(parent._map_state)}), 409
                parent._map_state.update({
                    "status": "downloading",
                    "scope": region,
                    "message": f"Starting {region} map build...",
                    "started_at": int(time.time()),
                    "finished_at": 0,
                })

            t = threading.Thread(target=parent._run_map_update, args=(region,), daemon=True)
            t.start()
            ack = parent._record_action(f"Map build started ({region})")
            return jsonify({"ok": True, "started": True, "region": region, "last_action": ack})

        @app.route("/events/test", methods=["POST"])
        def trigger_test_event() -> Response:
            if parent.event_engine is None:
                return jsonify({"ok": False, "error": "event engine unavailable"}), 503
            st = parent.event_engine.trigger_event("api_test")
            st["onvif_subscribers"] = (
                parent.onvif_server.get_subscriber_count() if parent.onvif_server is not None else 0
            )
            ack = parent._record_action("ONVIF test motion alarm triggered")
            return jsonify({"ok": True, "events": st, "last_action": ack})

        @app.route("/action/restart_stream", methods=["POST"])
        def restart_stream() -> Response:
            parent.streamer.request_reload()
            ack = parent._record_action("Stream restart requested")
            return jsonify({"ok": True, "last_action": ack})

        @app.route("/action/reboot", methods=["POST"])
        def reboot_bee() -> Response:
            ack = parent._record_action("Rebooting Bee dashcam...")
            subprocess.Popen(["/bin/sh", "-c", "sleep 1 && /sbin/reboot"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return jsonify({"ok": True, "rebooting": True, "last_action": ack})

        return app

    def _run_map_update(self, region: str) -> None:
        try:
            with self._map_lock:
                self._map_state["status"] = "building"
                self._map_state["message"] = f"Downloading and compiling {region} roads..."
            res = subprocess.run(
                ["/usr/bin/python3", UPDATE_MAPS_SCRIPT, "--region", region],
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if res.returncode != 0:
                raise RuntimeError((res.stderr or res.stdout or "update_maps failed")[-400:])
            meta = self.osd_engine.reload_db()
            with self._map_lock:
                self._map_state.update({
                    "status": "idle",
                    "message": f"Updated ({region}): {meta.get('road_count', '?')} roads",
                    "finished_at": int(time.time()),
                    "latest_available": meta.get("geofabrik_last_modified", ""),
                    "update_available": False,
                })
        except Exception as exc:
            with self._map_lock:
                self._map_state.update({
                    "status": "error",
                    "message": str(exc),
                    "finished_at": int(time.time()),
                })
