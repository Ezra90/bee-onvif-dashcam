#!/usr/bin/env python3
"""Local unit and contract tests for the sanitized bee-onvif-dashcam stack.

Architectural Context:
    Runs completely offline inside a standard Python 3 environment without
    requiring Bee hardware (`depthai`, `cv2`, `PIL`, `flask`) or a live Home
    Assistant instance. Stubs optional C-extension imports only when absent so
    core logic (config hashing, Wi-Fi parsing/rollback, GNSS clock sync, map URL
    validation, and HA telemetry flattening) can be regression-tested locally.
"""

import base64
import datetime
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BEE_DIR = REPO_ROOT / "bee"
HA_DIR = REPO_ROOT / "homeassistant"

if str(BEE_DIR) not in sys.path:
    sys.path.insert(0, str(BEE_DIR))

# Provide minimal import stubs only when running outside the Bee ARM64 environment
for mod_name in (
    "cv2",
    "numpy",
    "depthai",
    "flask",
    "werkzeug",
    "werkzeug.serving",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
):
    if mod_name not in sys.modules:
        try:
            __import__(mod_name)
        except ImportError:
            stub = types.ModuleType(mod_name)
            if mod_name == "numpy":
                stub.ndarray = object
            elif mod_name == "flask":
                stub.Flask = object
                stub.Response = object
                stub.jsonify = lambda *a, **k: None
                stub.request = object()
            elif mod_name == "werkzeug.serving":
                stub.make_server = lambda *a, **k: None
            elif mod_name == "PIL":
                stub.Image = types.ModuleType("PIL.Image")
                stub.ImageDraw = types.ModuleType("PIL.ImageDraw")
                stub.ImageFont = types.ModuleType("PIL.ImageFont")
            sys.modules[mod_name] = stub
if "werkzeug" in sys.modules and "werkzeug.serving" in sys.modules:
    setattr(sys.modules["werkzeug"], "serving", sys.modules["werkzeug.serving"])

import ai_engine  # noqa: E402
import aiport_flv  # noqa: E402
import aiport_server  # noqa: E402
import bee_main  # noqa: E402
import bee_osd  # noqa: E402
import config_store  # noqa: E402
import event_engine  # noqa: E402
import face_embed  # noqa: E402
import lpr_ocr  # noqa: E402
import onvif_server  # noqa: E402
import update_maps  # noqa: E402
import wifi_manager  # noqa: E402


class TestConfigStore(unittest.TestCase):
    """Verify atomic config defaults, bounds coercion, and SHA-256 config hashing."""

    def test_defaults_coercion_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            cs = config_store.ConfigStore(path=cfg_path)
            cfg = cs.get()
            self.assertEqual(cfg["label"], "Front Dashcam")
            self.assertEqual(cfg["orientation"], "normal")
            self.assertEqual(cfg["osd_bg_style"], "translucent")
            self.assertFalse(cfg["osd_speed_alert"])
            self.assertTrue(cfg["auto_day_night"])
            self.assertTrue(cfg["onvif_events_enabled"])
            self.assertTrue(cfg["imu_trigger_enabled"])
            self.assertAlmostEqual(cfg["imu_threshold_g"], 0.65)
            self.assertEqual(cfg["event_hold_s"], 15)
            self.assertTrue(len(cfg["api_token"]) >= 32)
            self.assertTrue(len(cfg["onvif_pass"]) >= 16)

            h1 = cs.get_config_hash()
            self.assertEqual(len(h1), 8)
            self.assertEqual(h1, cs.get_config_hash())

            # Updating non-default secret/unknown keys must not change config_hash
            updated = cs.update({
                "api_token": "ignored",
                "fps": 99,
                "mode": "1440p_osd",
                "orientation": "rotate_180",
                "osd_speed_alert": "true",
                "thermal_guard_enabled": False,
                "auto_day_night": "false",
                "imu_threshold_g": 9.9,
                "event_hold_s": 2,
            })
            self.assertEqual(updated["fps"], 30)
            self.assertEqual(updated["mode"], "1440p_osd")
            self.assertEqual(updated["orientation"], "rotate_180")
            self.assertTrue(updated["osd_speed_alert"])
            self.assertFalse(updated["thermal_guard_enabled"])
            self.assertFalse(updated["auto_day_night"])
            self.assertAlmostEqual(updated["imu_threshold_g"], 3.0)
            self.assertEqual(updated["event_hold_s"], 5)
            h2 = cs.get_config_hash()
            self.assertNotEqual(h1, h2)

            # Invalid orientation/style/timezone fall back safely
            reverted = cs.update({"orientation": "invalid", "osd_bg_style": "neon", "timezone": "../etc/passwd"})
            self.assertEqual(reverted["orientation"], "normal")
            self.assertEqual(reverted["osd_bg_style"], "translucent")
            self.assertEqual(reverted["timezone"], "UTC")

    def test_video_quality_auto_tuning(self) -> None:
        """Mode/quality changes resolve fps+bitrate; explicit API overrides still win."""
        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            cfg = cs.get()
            self.assertEqual(cfg["video_quality"], "balanced")
            self.assertEqual((cfg["fps"], cfg["bitrate_kbps"]), (20, 6000))

            hi = cs.update({"mode": "4k_pure", "video_quality": "high"})
            self.assertEqual((hi["fps"], hi["bitrate_kbps"]), (24, 18000))

            cell = cs.update({"mode": "1440p_osd", "video_quality": "cellular"})
            self.assertEqual((cell["fps"], cell["bitrate_kbps"]), (15, 4000))

            # Quality-only change keeps mode and re-resolves bitrate
            bal = cs.update({"video_quality": "bogus"})
            self.assertEqual(bal["video_quality"], "balanced")
            self.assertEqual((bal["fps"], bal["bitrate_kbps"]), (15, 8000))

            # Explicit power-user override in the same patch is honoured
            ovr = cs.update({"mode": "720p_osd", "fps": 12, "bitrate_kbps": 2500})
            self.assertEqual((ovr["fps"], ovr["bitrate_kbps"]), (12, 2500))

            # Unrelated updates must not clobber the override
            same = cs.update({"label": "Rear"})
            self.assertEqual((same["fps"], same["bitrate_kbps"]), (12, 2500))

    def test_legacy_config_migrates_to_tuned_profile(self) -> None:
        """Pre-video_quality configs snap hand-picked fps/bitrate to the balanced preset."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"mode": "1440p_osd", "fps": 20, "bitrate_kbps": 6000}, f)
            cfg = config_store.ConfigStore(path=path).get()
            self.assertEqual(cfg["video_quality"], "balanced")
            self.assertEqual((cfg["fps"], cfg["bitrate_kbps"]), (15, 8000))
            # Second load must not re-migrate (video_quality now persisted)
            cs2 = config_store.ConfigStore(path=path)
            cs2.update({"fps": 10})
            self.assertEqual(config_store.ConfigStore(path=path).get()["fps"], 10)

    def test_ai_config_defaults_and_coercion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            cfg = cs.get()
            self.assertTrue(cfg["ai_enabled"])
            self.assertEqual(cfg["sub_bitrate_kbps"], 800)
            self.assertAlmostEqual(cfg["ai_confidence"], 0.35)
            self.assertEqual(cfg["lpr_shutter_limit_us"], 4000)

            upd = cs.update({
                "ai_enabled": "false",
                "ai_confidence": 0.05,
                "lpr_shutter_limit_us": 50000,
                "ai_model_path": "../bad/path.blob",
            })
            self.assertFalse(upd["ai_enabled"])
            self.assertAlmostEqual(upd["ai_confidence"], 0.15)
            self.assertEqual(upd["lpr_shutter_limit_us"], 33000)
            self.assertEqual(upd["ai_model_path"], "/data/zoo_v2/privacy.blob")


class TestWifiManager(unittest.TestCase):
    """Verify wpa_cli scan parsing and safe secondary-backup conf rewriting."""

    def test_parse_scan_results_dedupe_sort_and_wpa3_flag(self) -> None:
        raw = "\n".join([
            "bssid / frequency / signal level / flags / ssid",
            "aa:bb:cc:dd:ee:01\t2412\t-65\t[WPA2-PSK-CCMP][ESS]\tShopWiFi",
            "aa:bb:cc:dd:ee:02\t5180\t-48\t[WPA2-PSK-CCMP][ESS]\tShopWiFi",
            "aa:bb:cc:dd:ee:03\t5240\t-52\t[WPA2-PSK+SAE-CCMP][SAE-H2E][ESS]\tRouterTrans",
            "aa:bb:cc:dd:ee:04\t2437\t-72\t[ESS]\tGuestOpen",
            "aa:bb:cc:dd:ee:05\t2462\t-30\t[WPA2-PSK-CCMP][ESS]\t\\x00\\x00\\x00",
        ])
        parsed = wifi_manager.parse_scan_results(raw)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["ssid"], "ShopWiFi")
        self.assertEqual(parsed[0]["signal_dbm"], -48)
        self.assertEqual(parsed[0]["band"], "5G")
        self.assertFalse(parsed[0]["wpa3_warning"])
        self.assertIn("ShopWiFi  |  -48 dBm", parsed[0]["label"])

        self.assertEqual(parsed[1]["ssid"], "RouterTrans")
        self.assertEqual(parsed[1]["security"], "WPA2/WPA3!")
        self.assertTrue(parsed[1]["wpa3_warning"])

        self.assertEqual(parsed[2]["ssid"], "GuestOpen")
        self.assertEqual(parsed[2]["security"], "OPEN")

    def test_wpa_conf_parse_and_rewrite(self) -> None:
        sample = (
            "ctrl_interface=/var/run/wpa_supplicant\n"
            "country=AU\n\n"
            "network={\n"
            '    ssid="WorkingNet"\n'
            '    psk="secret1234"\n'
            "    key_mgmt=WPA-PSK\n"
            "    priority=10\n"
            "}\n"
        )
        hdr, nets = wifi_manager._parse_wpa_conf(sample)
        self.assertEqual(len(hdr), 2)
        self.assertEqual(len(nets), 1)
        self.assertEqual(wifi_manager._unquote(nets[0]["ssid"]), "WorkingNet")

        with tempfile.TemporaryDirectory() as td:
            conf_file = os.path.join(td, "wpa_supplicant.conf")
            wm = wifi_manager.WifiManager(conf_path=conf_file)
            ok, msg = wm.start_update("BadPass", "short")
            self.assertFalse(ok)
            self.assertIn("8-63", msg)


class TestOsdHelpers(unittest.TestCase):
    """Verify GNSS UTC parsing and timezone formatting."""

    def test_gnss_epoch_and_timezones(self) -> None:
        ep = bee_osd._parse_utc_epoch("2026-12-09 01:30:00.12345")
        self.assertIsNotNone(ep)
        assert ep is not None
        self.assertEqual(bee_osd._format_timestamp("UTC", "%Y-%m-%d %H:%M:%S", ep), "2026-12-09 01:30:00")
        self.assertEqual(bee_osd._format_timestamp("UTC+10", "%Y-%m-%d %H:%M:%S", ep), "2026-12-09 11:30:00")
        self.assertEqual(bee_osd._format_timestamp("Australia/Brisbane", "%Y-%m-%d %H:%M:%S", ep), "2026-12-09 11:30:00")
        self.assertIsNone(bee_osd._parse_utc_epoch("2000-01-01 00:00:05"))
        eng = bee_osd.OsdEngine(db_path="/nonexistent.db", gps_path="/nonexistent.json")
        self.assertIsInstance(eng.get_utc_epoch(), float)


class TestMapRegions(unittest.TestCase):
    """Verify Geofabrik region preset & custom subpath validation."""

    def test_presets_and_validation(self) -> None:
        au = update_maps.resolve_region_urls("au-all")
        self.assertEqual(len(au), 7)
        us = update_maps.resolve_region_urls("us-california")
        self.assertEqual(len(us), 2)
        self.assertTrue(us[0][1].endswith("north-america/us/california/norcal/norcal-latest-free.gpkg.zip"))
        uk = update_maps.resolve_region_urls("uk")
        self.assertEqual(len(uk), 3)
        custom = update_maps.resolve_region_urls("north-america/us/colorado")
        self.assertEqual(custom[0][0], "colorado")
        with self.assertRaises(ValueError):
            update_maps.resolve_region_urls("https://evil.example.com/bad-latest-free.gpkg.zip")
        with self.assertRaises(ValueError):
            update_maps.resolve_region_urls("../../etc/passwd")


class TestHaPoller(unittest.TestCase):
    """Verify HA poller --set-host persistence, offline output, and live /status flattening."""

    def test_poller_set_host_and_mock_status(self) -> None:
        poller = str(HA_DIR / "bee_dashcam_poll.py")
        with tempfile.TemporaryDirectory() as td:
            # Verify --set-host input validation using an isolated monkeypatched script run
            bad = subprocess.run([sys.executable, poller, "--set-host", "1.2.3.4;rm -rf /"], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)

            payload = {
                "ok": True,
                "uptime_s": 120,
                "load1": 1.2,
                "soc_temp_c": 49.5,
                "disk_free_gb": 28.4,
                "config_hash": "a1b2c3d4",
                "last_action": {"message": "Config saved (a1b2c3d4) — OSD instant", "timestamp": 1796745000},
                "config": {
                    "label": "Front Dashcam",
                    "mode": "1440p_osd",
                    "video_quality": "high",
                    "fps": 20,
                    "bitrate_kbps": 6000,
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
                    "osd_bg_style": "solid",
                    "orientation": "rotate_180",
                    "timezone": "Australia/Brisbane",
                    "speed_unit": "km/h",
                    "auto_day_night": True,
                    "exposure_comp": -1,
                    "thermal_guard_enabled": False,
                    "aiport_enabled": True,
                    "ai_enabled": True,
                    "ai_confidence": 0.40,
                    "lpr_ocr_enabled": True,
                    "lpr_shutter_limit_us": 4000,
                    "onvif_events_enabled": True,
                    "imu_trigger_enabled": True,
                    "imu_threshold_g": 0.75,
                    "event_hold_s": 20,
                },
                "stream": {
                    "streaming": True,
                    "mode": "1440p_osd",
                    "width": 2560,
                    "height": 1440,
                    "target_fps": 20,
                    "actual_fps": 10.1,
                    "sub_fps": 14.5,
                    "bitrate_mbps": 6.2,
                    "thermal_throttled": True,
                    "solar_elevation_deg": 45.2,
                    "active_exposure_profile": "day",
                    "restarts": 0,
                    "last_error": "",
                },
                "telemetry": {"gnss_fix": True, "satellites_used": 9, "speed_kmh": 60, "speed_limit_kmh": 60, "street": "Main Rd", "suburb": "Testville", "lat": -27.5, "lon": 153.0, "map": {"installed": True, "scope": "au-all", "build_date": "2026-12-09T00:00:00Z", "geofabrik_last_modified": "Tue, 01 Dec 2026", "road_count": 1000, "place_count": 50, "db_size_mb": 10.0}},
                "wifi": {"ssid": "VanAP", "backup_ssid": "HomeAP", "ip": "192.0.2.10", "signal_dbm": -42, "reconnect_attempts": 2, "update_status": "idle", "update_message": "", "scan_results": [{"label": "VanAP  |  -42 dBm · 2.4G · WPA2"}], "scanned_at": 1796745001},
                "events": {"motion_active": True, "seq": 3, "imu_available": True, "current_g": 0.12, "peak_g": 0.88, "event_count": 4, "last_event_reason": "imu_0.88g", "last_event_at": 1796745002, "onvif_subscribers": 1},
                "onvif": {"user": "protect", "pass": "TestOnvifPass99", "ip": "192.0.2.10", "port": 8080, "port_80_enabled": True, "address": "192.0.2.10:8080", "rtsp_main": "rtsp://192.0.2.10:8554/main", "rtsp_sub": "rtsp://192.0.2.10:8554/sub"},
                "ai": {"model_loaded": True, "ai_fps": 9.4, "total_detections": 12, "active_count": 1, "lpr": {"loaded": True, "reads": 4, "error": "", "recent_plates": [{"plate": "TEST123", "confidence": 0.92, "track_id": 2, "timestamp": 1796745005}]}, "face": {"loaded": True, "embeds": 3, "error": ""}},
                "aiport": {"adopted": True, "connected": True, "authenticated": True, "controller_host": "192.0.2.1:7442", "mac": "847848730001", "events_emitted": 15, "last_error": "", "paired_cameras": [{"device_id": "CAM1", "relay": {"active_sinks": ["video1", "video3"]}}]},
                "map_update": {"status": "idle", "scope": "", "message": "", "latest_available": "", "update_available": False},
            }

            class MockHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    pass

                def do_GET(self) -> None:
                    if self.headers.get("X-Bee-Token") != "testtoken123":
                        self.send_response(401)
                        self.end_headers()
                        return
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = HTTPServer(("127.0.0.1", 0), MockHandler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("bee_dashcam_poll", poller)
                assert spec and spec.loader
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                host_p = Path(td) / ".bee_dashcam_host"
                sec_p = Path(td) / "secrets.yaml"
                sec_p.write_text(f'bee_dashcam_api_token: "testtoken123"\nbee_dashcam_host: "127.0.0.1"\n', encoding="utf-8")
                mod.HOST_FILE = host_p
                mod.SECRETS_FILES = (sec_p,)
                self.assertEqual(mod._write_host("127.0.0.1"), 0)
                self.assertEqual(mod._resolve_host(), "127.0.0.1")

                # Exercise JSON flattening directly by calling HTTPServer with rewritten URL helper
                orig_urlopen = mod.urllib.request.urlopen

                def _rewrite_urlopen(req, timeout=3.5):
                    new_req = mod.urllib.request.Request(
                        f"http://127.0.0.1:{port}/status",
                        headers=dict(req.header_items()),
                        method="GET",
                    )
                    return orig_urlopen(new_req, timeout=timeout)

                mod.urllib.request.urlopen = _rewrite_urlopen
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                orig_argv = sys.argv
                sys.argv = ["bee_dashcam_poll.py"]
                try:
                    with redirect_stdout(buf):
                        rc = mod.main()
                finally:
                    sys.argv = orig_argv
                    mod.urllib.request.urlopen = orig_urlopen
                self.assertEqual(rc, 0)
                flat = json.loads(buf.getvalue())
                self.assertTrue(flat["online"])
                self.assertEqual(flat["config_hash"], "a1b2c3d4")
                self.assertEqual(flat["cfg_orientation"], "rotate_180")
                self.assertEqual(flat["cfg_video_quality"], "high")
                self.assertEqual(flat["cfg_osd_bg_style"], "solid")
                self.assertEqual(flat["disk_free_gb"], 28.4)
                self.assertTrue(flat["thermal_throttled"])
                self.assertFalse(flat["cfg_thermal_guard_enabled"])
                self.assertEqual(flat["wifi_reconnect_attempts"], 2)
                self.assertEqual(flat["wifi_scan_options"], ["VanAP  |  -42 dBm · 2.4G · WPA2"])
                self.assertTrue(flat["motion_active"])
                self.assertTrue(flat["imu_available"])
                self.assertAlmostEqual(flat["imu_peak_g"], 0.88)
                self.assertEqual(flat["event_count"], 4)
                self.assertEqual(flat["last_event_reason"], "imu_0.88g")
                self.assertEqual(flat["onvif_subscribers"], 1)
                self.assertAlmostEqual(flat["solar_elevation_deg"], 45.2)
                self.assertEqual(flat["cfg_imu_threshold_g"], 0.75)
                self.assertEqual(flat["cfg_event_hold_s"], 20)
                self.assertEqual(flat["onvif_user"], "protect")
                self.assertEqual(flat["onvif_pass"], "TestOnvifPass99")
                self.assertEqual(flat["onvif_ip"], "192.0.2.10")
                self.assertEqual(flat["onvif_port"], 8080)
                self.assertEqual(flat["onvif_address"], "192.0.2.10:8080")
                self.assertEqual(flat["rtsp_main_url"], "rtsp://192.0.2.10:8554/main")
                self.assertEqual(flat["rtsp_sub_url"], "rtsp://192.0.2.10:8554/sub")
                self.assertTrue(flat["cfg_aiport_enabled"])
                self.assertTrue(flat["cfg_ai_enabled"])
                self.assertAlmostEqual(flat["cfg_ai_confidence"], 0.40)
                self.assertTrue(flat["cfg_lpr_ocr_enabled"])
                self.assertEqual(flat["cfg_lpr_shutter_limit_us"], 4000)
                self.assertTrue(flat["ai_loaded"])
                self.assertAlmostEqual(flat["ai_fps"], 9.4)
                self.assertTrue(flat["lpr_loaded"])
                self.assertEqual(flat["lpr_reads"], 4)
                self.assertTrue(flat["face_loaded"])
                self.assertEqual(flat["face_embeds"], 3)
                self.assertEqual(flat["lpr_last_plate"], "TEST123")
                self.assertAlmostEqual(flat["lpr_last_plate_conf"], 0.92)
                self.assertTrue(flat["aiport_adopted"])
                self.assertTrue(flat["aiport_connected"])
                self.assertEqual(flat["aiport_events_emitted"], 15)
                self.assertEqual(flat["aiport_active_sinks"], ["video1", "video3"])
            finally:
                srv.shutdown()
                srv.server_close()


class TestHousekeepingPruner(unittest.TestCase):
    """Verify legacy /data/recording archive pruning preserves live GNSS logs and DBs."""

    def test_prune_old_recordings_preserves_gps_and_recent_files(self) -> None:
        import time
        with tempfile.TemporaryDirectory() as td:
            ai_dir = Path(td) / "aievents"
            gps_dir = Path(td) / "gps"
            ai_dir.mkdir(parents=True)
            gps_dir.mkdir(parents=True)

            old_evt = ai_dir / "old.jpg"
            new_evt = ai_dir / "new.jpg"
            old_rot_log = Path(td) / "beekeeper-plugin.log.2"
            live_gps = gps_dir / "latest.log"
            db_file = Path(td) / "data-logger.v2.0.0.db"

            for p in (old_evt, new_evt, old_rot_log, live_gps, db_file):
                p.write_text("data", encoding="utf-8")

            stale_ts = time.time() - (10 * 86400)
            os.utime(old_evt, (stale_ts, stale_ts))
            os.utime(old_rot_log, (stale_ts, stale_ts))
            os.utime(live_gps, (stale_ts, stale_ts))
            os.utime(db_file, (stale_ts, stale_ts))

            removed = bee_main.prune_old_recordings(td, max_age_days=7)
            self.assertEqual(removed, 2)
            self.assertFalse(old_evt.exists())
            self.assertFalse(old_rot_log.exists())
            self.assertTrue(new_evt.exists())
            self.assertTrue(live_gps.exists())
            self.assertTrue(db_file.exists())


class TestEventEngine(unittest.TestCase):
    """Verify real Bee IMU protobuf decoding, G-force triggers, and offline solar Day/Night."""

    def test_decode_real_bee_imu_protobuf(self) -> None:
        raw_hex = (
            "0a27323032362d31322d30382031383a31323a30312e373335303236313731202b3030303020555443"
            "121b09ca006580324099bf11c6c8626431b2e8bf19a158502c2816e4bf"
            "1a1b09ded7ee6bf7b5fb3f119c204e102788b33f19e5427221b990ec3f"
            "21c8711cc7719c4740"
            "2a27323032362d31322d30382031383a31323a30312e363531393536353732202b3030303020555443"
            "320410aec301"
        )
        decoded = event_engine.decode_imu_protobuf(bytes.fromhex(raw_hex))
        self.assertIsNotNone(decoded)
        assert decoded is not None
        g_mag = math.sqrt(decoded["ax"] ** 2 + decoded["ay"] ** 2 + decoded["az"] ** 2)
        self.assertGreater(g_mag, 0.95)
        self.assertLess(g_mag, 1.05)
        self.assertGreater(decoded["temp_c"], 40.0)
        self.assertLess(decoded["temp_c"], 55.0)
        self.assertIsNone(event_engine.decode_imu_protobuf(b""))

    def test_imu_adaptive_baseline_spike_and_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            cs.update({"imu_threshold_g": 0.65, "event_hold_s": 10})
            ee = event_engine.EventEngine(cs)

            # Tilted windshield resting gravity ~1G
            for i in range(5):
                d = ee.process_imu_sample(-0.02, -0.77, -0.63, now_t=100.0 + i * 0.1)
                self.assertLess(d, 0.05)
            self.assertFalse(ee.get_status(now_t=100.5)["motion_active"])

            # Hard braking / impact +0.85G along Y
            spike = ee.process_imu_sample(-0.02, 0.08, -0.63, now_t=101.0)
            self.assertGreater(spike, 0.80)
            st = ee.get_status(now_t=101.0)
            self.assertTrue(st["motion_active"])
            self.assertEqual(st["event_count"], 1)
            self.assertTrue(st["last_event_reason"].startswith("imu_"))

            # Should clear once event_hold_s elapses
            self.assertFalse(ee.check_expiry(now_t=105.0))
            self.assertTrue(ee.check_expiry(now_t=112.0))
            self.assertFalse(ee.get_status(now_t=112.0)["motion_active"])

    def test_solar_elevation_day_night(self) -> None:
        noon_utc = datetime.datetime(2026, 12, 9, 2, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
        midnight_utc = datetime.datetime(2026, 12, 9, 14, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
        elev_day = event_engine.compute_solar_elevation_deg(-27.47, 153.02, epoch_s=noon_utc)
        elev_night = event_engine.compute_solar_elevation_deg(-27.47, 153.02, epoch_s=midnight_utc)
        self.assertGreater(elev_day, 40.0)
        self.assertLess(elev_night, -20.0)
        self.assertEqual(event_engine.solar_exposure_profile(-27.47, 153.02, epoch_s=noon_utc), "day")
        self.assertEqual(event_engine.solar_exposure_profile(-27.47, 153.02, epoch_s=midnight_utc), "night")


class TestOnvifPullPoint(unittest.TestCase):
    """Verify ONVIF Event Service capabilities, PullPoint subscription, and MotionAlarm transitions."""

    def test_pullpoint_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            ee = event_engine.EventEngine(cs)
            srv = onvif_server.OnvifServer(cs, lambda: (1920, 1080), event_engine=ee)
            cfg = cs.get()
            token = base64.b64encode(f"{cfg['onvif_user']}:{cfg['onvif_pass']}".encode("utf-8")).decode("ascii")
            hdrs = {"Authorization": f"Basic {token}"}

            def soap(action_body: str, path: str = "/onvif/device_service", auth: bool = True) -> tuple:
                env = (
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
                    'xmlns:tds="http://www.onvif.org/ver10/device/wsdl" '
                    'xmlns:tev="http://www.onvif.org/ver10/events/wsdl" '
                    'xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2">'
                    f"<s:Body>{action_body}</s:Body></s:Envelope>"
                ).encode("utf-8")
                return srv._handle_soap(hdrs if auth else {}, env, "127.0.0.1:8080", 8080, path)

            st, raw = soap("<tds:GetCapabilities><tds:Category>All</tds:Category></tds:GetCapabilities>", auth=False)
            self.assertEqual(st, 200)
            self.assertIn(b"/onvif/event_service", raw)
            self.assertIn(b"<tt:WSPullPointSupport>true</tt:WSPullPointSupport>", raw)

            st, raw = soap("<tds:GetServices><tds:IncludeCapability>true</tds:IncludeCapability></tds:GetServices>", auth=False)
            self.assertEqual(st, 200)
            self.assertIn(b"http://www.onvif.org/ver10/events/wsdl", raw)
            self.assertIn(b'WSPullPointSupport="true"', raw)

            st, raw = soap("<tev:GetEventProperties/>", path="/onvif/event_service")
            self.assertEqual(st, 200)
            self.assertIn(b"tns1:VideoSource", raw)
            self.assertIn(b"CellMotionDetector", raw)

            st, raw = soap("<tev:CreatePullPointSubscription><tev:InitialTerminationTime>PT60S</tev:InitialTerminationTime></tev:CreatePullPointSubscription>", path="/onvif/event_service")
            self.assertEqual(st, 200)
            self.assertIn(b"/onvif/subscription/sub-", raw)
            self.assertEqual(srv.get_subscriber_count(), 1)

            sub_marker = raw.decode("utf-8").split("/onvif/subscription/", 1)[1].split("<", 1)[0]
            sub_path = f"/onvif/subscription/{sub_marker}"

            # Initial pull emits PropertyOperation=Initialized with false state
            st, raw = soap("<tev:PullMessages><tev:Timeout>PT1S</tev:Timeout><tev:MessageLimit>10</tev:MessageLimit></tev:PullMessages>", path=sub_path)
            self.assertEqual(st, 200)
            self.assertIn(b'PropertyOperation="Initialized"', raw)
            self.assertIn(b'<tt:SimpleItem Name="State" Value="false"/>', raw)

            # Trigger IMU event and pull immediately
            ee.trigger_event("imu_0.90g")
            st, raw = soap("<tev:PullMessages><tev:Timeout>PT2S</tev:Timeout><tev:MessageLimit>10</tev:MessageLimit></tev:PullMessages>", path=sub_path)
            self.assertEqual(st, 200)
            self.assertIn(b'PropertyOperation="Changed"', raw)
            self.assertIn(b'<tt:SimpleItem Name="State" Value="true"/>', raw)
            self.assertIn(b'<tt:SimpleItem Name="IsMotion" Value="true"/>', raw)

            # Renew & Unsubscribe
            st, _ = soap("<wsnt:Renew><wsnt:TerminationTime>PT60S</wsnt:TerminationTime></wsnt:Renew>", path=sub_path)
            self.assertEqual(st, 200)
            st, _ = soap("<wsnt:Unsubscribe/>", path=sub_path)
            self.assertEqual(st, 200)
            self.assertEqual(srv.get_subscriber_count(), 0)


class TestAiEngine(unittest.TestCase):
    """Verify VPU detection unletterboxing, Protect class mapping, IoU tracking, and status."""

    def test_unletterbox_and_class_tracking(self) -> None:
        # 640x360 thumbnail inside 640x640 has y in [140..500] / 640 => [0.21875..0.78125]
        box = ai_engine.unletterbox_box(0.25, 0.21875, 0.75, 0.78125, src_w=640, src_h=360, nn_size=640)
        self.assertEqual(box, (0.25, 0.0, 0.75, 1.0))

        with tempfile.TemporaryDirectory() as td:
            blob_path = os.path.join(td, "privacy.blob")
            meta_path = os.path.join(td, "privacy.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({
                    "nn_config": {
                        "input_size": "640x640",
                        "NN_specific_metadata": {"classes": 8, "coordinates": 4, "iou_threshold": 0.8, "confidence_threshold": 0.3},
                    },
                    "mappings": {"labels": ["face", "person", "license-plate", "car", "bus", "truck", "motorcycle", "bicycle"]},
                }, f)
            meta = ai_engine.load_model_metadata(blob_path)
            self.assertEqual(meta["num_classes"], 8)
            self.assertEqual(meta["input_size"], 640)

            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            eng = ai_engine.AiEngine(cs, iou_thresh=0.35, track_ttl_s=1.0)
            eng.mark_pipeline_state(True, model_path=blob_path, labels=meta["labels"])

            # Frame 1: person (idx 1), car (idx 3), plate (idx 2), low-conf face filtered out
            tracks1 = eng.ingest([
                {"label": 0, "confidence": 0.20, "xmin": 0.1, "ymin": 0.3, "xmax": 0.2, "ymax": 0.4},
                {"label": 1, "confidence": 0.82, "xmin": 0.1, "ymin": 0.3, "xmax": 0.2, "ymax": 0.6},
                {"label": 3, "confidence": 0.91, "xmin": 0.4, "ymin": 0.4, "xmax": 0.7, "ymax": 0.7},
                {"label": 2, "confidence": 0.76, "xmin": 0.5, "ymin": 0.6, "xmax": 0.6, "ymax": 0.65},
            ], now_ts=10.0)
            self.assertEqual(len(tracks1), 3)
            st = eng.get_status(now_ts=10.1)
            self.assertTrue(st["model_loaded"])
            self.assertEqual(st["total_detections"], 3)
            self.assertEqual(st["counts"]["person"], 1)
            self.assertEqual(st["counts"]["vehicle"], 1)
            self.assertEqual(st["counts"]["licensePlate"], 1)

            # Frame 2 (0.2s later): truck slightly shifted over same vehicle bbox keeps same track_id
            tracks2 = eng.ingest([
                {"label": 5, "confidence": 0.88, "xmin": 0.41, "ymin": 0.41, "xmax": 0.71, "ymax": 0.71},
            ], now_ts=10.2)
            veh_ids_1 = {t["track_id"] for t in tracks1 if t["protect_class"] == "vehicle"}
            veh_ids_2 = {t["track_id"] for t in tracks2 if t["protect_class"] == "vehicle"}
            self.assertEqual(veh_ids_1, veh_ids_2)
            self.assertEqual(eng.get_status(now_ts=10.3)["total_detections"], 3)

            # After TTL expires, stale tracks clear cleanly
            tracks3 = eng.ingest([], now_ts=12.5)
            self.assertEqual(tracks3, [])
            self.assertGreater(eng.get_status(now_ts=12.6)["ai_fps"], 0.0)


class TestAiPortProtocol(unittest.TestCase):
    """Verify AI Port Ubiquiti MAC derivation, UDP discovery, certs, WS framing, and HTTPS adoption."""

    def test_mac_derivation_discovery_tlv_and_ws_framing(self) -> None:
        m1 = aiport_server.derive_aiport_mac("02:11:22:33:44:55")
        m2 = aiport_server.derive_aiport_mac("02:11:22:33:44:55")
        self.assertEqual(m1, m2)
        self.assertEqual(len(m1), 12)
        self.assertNotEqual(m1, "021122334455")
        self.assertTrue(aiport_server.is_ubiquiti_mac(m1))
        self.assertFalse(aiport_server.is_ubiquiti_mac("021122334455"))

        # Discovery query cmd=0 & cmd=4 + TLV response checks
        self.assertEqual(aiport_server.parse_discovery_query(b"\x01\x00\x00\x00", m1), 0)
        self.assertEqual(
            aiport_server.parse_discovery_query(b"\x01\x04\x00\x06" + bytes.fromhex(m1), m1),
            4,
        )
        self.assertIsNone(
            aiport_server.parse_discovery_query(b"\x01\x04\x00\x06\x00\x00\x00\x00\x00\x01", m1)
        )
        self.assertIsNone(aiport_server.parse_discovery_query(b"\x02\x00\x00\x00", m1))

        pkt = aiport_server.build_discovery_response(
            mac=m1,
            ip="192.0.2.50",
            hostname="Bee-AI-Port",
            adopted=False,
            uptime=42,
            command=0,
        )
        import ipaddress
        import struct

        ver, cmd, plen = struct.unpack_from(">BBH", pkt, 0)
        self.assertEqual((ver, cmd), (1, 0))
        self.assertEqual(len(pkt), 4 + plen)

        tlvs = {}
        off = 4
        while off < len(pkt):
            tag, vlen = struct.unpack_from(">BH", pkt, off)
            off += 3
            tlvs[tag] = pkt[off:off + vlen]
            off += vlen
        expected_ipinfo = bytes.fromhex(m1) + ipaddress.IPv4Address("192.0.2.50").packed
        self.assertEqual(tlvs[0x02], expected_ipinfo)
        self.assertEqual(tlvs[0x2F], expected_ipinfo)
        self.assertEqual(tlvs[0x01], bytes.fromhex(m1))
        self.assertEqual(struct.unpack(">I", tlvs[0x0A])[0], 42)
        self.assertEqual(tlvs[0x0B], b"Bee-AI-Port")
        self.assertEqual(tlvs[0x0C], b"UP AI PORT X")
        self.assertEqual(struct.unpack(">I", tlvs[0x17])[0], 1)
        self.assertEqual(tlvs[0x03], b"5.0.0")
        self.assertEqual(struct.unpack("<H", tlvs[0x10])[0], 0xA5F5)

        # Smart detect payload scaling & descriptor schema
        payload = aiport_server.build_smart_detect_payload(
            device_id="600000000001",
            edge_type="enter",
            tracks=[{
                "track_id": 7,
                "protect_class": "vehicle",
                "raw_label": "car",
                "confidence": 0.88,
                "bbox": [0.1, 0.2, 0.5, 0.8],
                "first_seen": 100.0,
            }],
            wall_ms=101500,
            stream_ms=5000,
        )
        self.assertEqual(payload["edgeType"], "enter")
        self.assertEqual(len(payload["descriptors"]), 1)
        d0 = payload["descriptors"][0]
        self.assertEqual(d0["coord"], [100, 200, 400, 600])
        self.assertEqual(d0["objectType"], "vehicle")
        self.assertEqual(d0["attributes"]["vehicleType"], {"confidence": 88, "val": "car"})
        self.assertEqual(payload["zonesStatus"]["1"], {"level": 88, "status": "enter"})

        # RFC-6455 masked/unmasked short + 16-bit extended round-trip
        for msg in (b'{"hello":1}', b"A" * 300):
            wire = aiport_server.encode_ws_frame(0x1, msg, mask=True)
            parsed = aiport_server.decode_ws_frame(wire + b"TAIL")
            self.assertIsNotNone(parsed)
            assert parsed is not None
            fin, op, body, rest = parsed
            self.assertTrue(fin)
            self.assertEqual(op, 0x1)
            self.assertEqual(body, msg)
            self.assertEqual(rest, b"TAIL")

    def test_state_store_certs_config_and_https_adoption(self) -> None:
        import http.cookiejar
        import ssl
        import urllib.error
        import urllib.request

        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            state_path = os.path.join(td, "aiport_state.json")
            cert_path = os.path.join(td, "aiport_cert.pem")
            key_path = os.path.join(td, "aiport_key.pem")

            cs = config_store.ConfigStore(path=cfg_path)
            cfg = cs.get()
            self.assertTrue(cfg["aiport_enabled"])
            self.assertEqual(cfg["aiport_hostname"], "Bee-AI-Port")
            self.assertEqual(cfg["aiport_https_port"], 443)
            self.assertEqual(cfg["aiport_controller_host"], "")

            h1 = cs.get_config_hash()
            cs.update({"aiport_https_port": 8443, "aiport_controller_host": "invalid host/path"})
            self.assertEqual(h1, cs.get_config_hash())
            self.assertEqual(cs.get()["aiport_controller_host"], "")

            # Atomic state store & credential verification
            store = aiport_server.AiPortStateStore(path=state_path)
            mac = store.state["mac"]
            self.assertTrue(aiport_server.is_ubiquiti_mac(mac))
            for u in ("ubnt", "ui"):
                for p in ("ubnt", "ui"):
                    self.assertTrue(aiport_server.verify_credential(u, p, None, False))
                    self.assertFalse(aiport_server.verify_credential(u, p, None, True))
            self.assertFalse(aiport_server.verify_credential("ubnt", "wrong", None, False))
            rotated = aiport_server._hash_password_pbkdf2("protect", "Str0ngPass!")
            self.assertTrue(aiport_server.verify_credential("protect", "Str0ngPass!", rotated, True))
            self.assertFalse(aiport_server.verify_credential("ubnt", "ubnt", rotated, True))
            self.assertFalse(aiport_server.verify_credential("ui", "ui", rotated, True))

            # Device cert generation & reuse
            c1, k1 = aiport_server.ensure_device_certificate(cert_path, key_path, mac, "127.0.0.1")
            mtime1 = os.path.getmtime(c1)
            c2, k2 = aiport_server.ensure_device_certificate(cert_path, key_path, mac, "127.0.0.1")
            self.assertEqual((c1, k1), (c2, k2))
            self.assertEqual(mtime1, os.path.getmtime(c2))
            subj = subprocess.run(
                ["/usr/bin/openssl", "x509", "-noout", "-subject", "-in", c1],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertIn(mac, subj)

            # Ephemeral HTTPS adoption flow test (status -> login -> manage)
            cs.update({"aiport_enabled": False, "aiport_controller_host": "127.0.0.1"})
            srv = aiport_server.AiPortServer(
                cs,
                state_path=state_path,
                cert_path=cert_path,
                key_path=key_path,
                discovery_port=0,
            )
            srv._start_https(0)
            try:
                port = srv._bound_https_port
                self.assertGreater(port, 0)
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                jar = http.cookiejar.CookieJar()
                opener = urllib.request.build_opener(
                    urllib.request.HTTPSHandler(context=ctx),
                    urllib.request.HTTPCookieProcessor(jar),
                )

                with opener.open(f"https://127.0.0.1:{port}/api/1.2/status", timeout=3) as resp:
                    st_json = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st_json["sysid"], "0xa5f5")
                self.assertFalse(st_json["adopted"])

                login_req = urllib.request.Request(
                    f"https://127.0.0.1:{port}/api/1.2/login",
                    data=json.dumps({"username": "ui", "password": "ui"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(login_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)

                manage_req = urllib.request.Request(
                    f"https://127.0.0.1:{port}/api/1.2/manage",
                    data=json.dumps({
                        "mgmt": {"token": "adopt-tok-123", "hosts": ["198.51.100.5:7442", "127.0.0.1:7442"]},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(manage_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)

                self.assertTrue(srv._wake_evt.is_set())
                snap = srv.state_store.snapshot()
                self.assertEqual(snap["management"]["token"], "adopt-tok-123")
                self.assertEqual(snap["management"]["hosts"], ["127.0.0.1:7442", "198.51.100.5:7442"])
            finally:
                srv.stop()


class TestAiPortFlvAndSnapshots(unittest.TestCase):
    """Verify extendedFlv wire helpers, AVC NAL canonicalization, and Protect snapshots."""

    def test_flv_wire_helpers_and_avc_normalization(self) -> None:
        import struct

        self.assertEqual(
            aiport_flv.parse_flv_destination("tcp://192.0.2.1:7550?encrypted=false"),
            ("192.0.2.1", 7550, False),
        )
        self.assertEqual(
            aiport_flv.parse_flv_destination("tcp://192.0.2.1:7551?encrypted=true"),
            ("192.0.2.1", 7551, True),
        )
        self.assertEqual(
            aiport_flv.parse_flv_destination("tls://192.0.2.1:7551"),
            ("192.0.2.1", 7551, True),
        )
        with self.assertRaises(ValueError):
            aiport_flv.parse_flv_destination("file:///dev/null")

        # 16-byte extended trailer & video 90kHz vs script 1kHz clockrates
        trailer = aiport_flv.build_extended_trailer(180000, clockrate=90000, cts=0)
        self.assertEqual(len(trailer), 16)
        self.assertEqual(struct.unpack(">IIq", trailer), (90000, 0, 180000))

        vtag = aiport_flv.build_flv_tag(aiport_flv.FLV_VIDEO, b"\x17\x01\x00\x00\x00ABCD", 2000)
        self.assertEqual(len(vtag), 11 + 9 + 4 + 16)
        self.assertEqual(struct.unpack(">IIq", vtag[-16:]), (90000, 0, 180000))

        stag = aiport_flv.build_clock_sync_tag(2000, 1797196706000)
        self.assertEqual(stag[0], aiport_flv.FLV_SCRIPT)
        self.assertIn(b"onClockSync", stag)
        self.assertIn(b"wallClock", stag)
        self.assertEqual(struct.unpack(">IIq", stag[-16:]), (1000, 0, 2000))

        # onMetaData streamName replacement & synthesis
        raw_meta = aiport_flv._amf0_string("onMetaData") + aiport_flv.encode_amf0_object({
            "streamName": "__BEE_STREAM__",
            "width": 3840,
        })
        rewritten = aiport_flv.rewrite_metadata_stream_name(raw_meta, "CAM123_0")
        self.assertIn(b"CAM123_0", rewritten)
        self.assertNotIn(b"__BEE_STREAM__", rewritten)
        synthesized = aiport_flv.rewrite_metadata_stream_name(b"\x03\x00\x00\x09", "CAM123_1")
        self.assertIn(b"onMetaData", synthesized)
        self.assertIn(b"CAM123_1", synthesized)

        # Multi-SPS/PPS AVC sequence canonicalization
        sps1, sps2 = b"\x67\x64\x00\x28", b"\x67\x4d\x00\x1f"
        pps1, pps2 = b"\x68\xeb\xe3\xcb", b"\x68\xce\x3c\x80"
        multi_avc = (
            b"\x17\x00\x00\x00\x00"
            + b"\x01\x64\x00\x28\xff"
            + b"\xe2"
            + struct.pack(">H", len(sps1)) + sps1
            + struct.pack(">H", len(sps2)) + sps2
            + b"\x02"
            + struct.pack(">H", len(pps1)) + pps1
            + struct.pack(">H", len(pps2)) + pps2
            + b"\xfc\xf8\xf8\x00"
        )
        norm = aiport_flv.normalize_avc_sequence_header(multi_avc)
        expected = (
            b"\x17\x00\x00\x00\x00\x01\x64\x00\x28\xff"
            + b"\xe1" + struct.pack(">H", len(sps1)) + sps1
            + b"\x01" + struct.pack(">H", len(pps1)) + pps1
        )
        self.assertEqual(norm, expected)

        # SEI (6) and AUD (9) stripping while preserving IDR (5) / SPS (7)
        aud = struct.pack(">I", 2) + b"\x09\xf0"
        sei = struct.pack(">I", 3) + b"\x06\x05\x01"
        idr = struct.pack(">I", 4) + b"\x65\x88\x84\x21"
        sps_nal = struct.pack(">I", 3) + b"\x67\x64\x00"
        mixed = b"\x17\x01\x00\x00\x00" + aud + sei + sps_nal + idr
        self.assertEqual(aiport_flv.strip_avc_aux_nalus(mixed), b"\x17\x01\x00\x00\x00" + sps_nal + idr)
        aux_only = b"\x27\x01\x00\x00\x00" + aud + sei
        self.assertIsNone(aiport_flv.strip_avc_aux_nalus(aux_only))

    def test_multipart_and_https_snapshot_endpoint(self) -> None:
        import ssl
        import urllib.request

        sample_jpeg = b"\xff\xd8\xff\xe0MOCKJPEGDATA\xff\xd9"
        body, ctype = aiport_server.build_multipart_jpeg(sample_jpeg, filename='snap"1.jpg')
        self.assertTrue(ctype.startswith("multipart/form-data; boundary="))
        self.assertIn(b'Content-Disposition: form-data; name="payload"; filename="snap1.jpg"', body)
        self.assertIn(b"Content-Type: image/jpeg\r\n\r\n" + sample_jpeg, body)

        with tempfile.TemporaryDirectory() as td:
            snap_path = os.path.join(td, "snap.jpg")
            with open(snap_path, "wb") as f:
                f.write(sample_jpeg)
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            cs.update({"aiport_enabled": False})
            state_path = os.path.join(td, "aiport_state.json")
            cert_path = os.path.join(td, "aiport_cert.pem")
            key_path = os.path.join(td, "aiport_key.pem")
            store = aiport_server.AiPortStateStore(path=state_path)
            aiport_server.ensure_device_certificate(cert_path, key_path, store.state["mac"], "127.0.0.1")

            srv = aiport_server.AiPortServer(
                cs,
                state_path=state_path,
                cert_path=cert_path,
                key_path=key_path,
                discovery_port=0,
                snapshot_path=snap_path,
            )
            srv._start_https(0)
            try:
                port = srv._bound_https_port
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE

                for method in ("GET", "POST"):
                    req = urllib.request.Request(
                        f"https://127.0.0.1:{port}/api/1.2/snapshot",
                        data=(b"" if method == "POST" else None),
                        method=method,
                    )
                    with urllib.request.urlopen(req, context=ctx, timeout=3) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.headers.get("Content-Type"), "image/jpeg")
                        self.assertEqual(resp.read(), sample_jpeg)
            finally:
                srv.stop()

    def test_protect_zones_exclude_ring_buffer_and_snapshots(self) -> None:
        raw_zones = {
            "2": {"coord": [0, 0, 500, 0, 500, 600, 0, 600], "objectTypes": ["vehicle"]},
            "5": {"coord": [450, 0, 1000, 0, 1000, 600, 450, 600], "objectTypes": ["person", "vehicle"]},
        }
        raw_exclude = {
            "1": {"coord": [0, 700, 1000, 700, 1000, 1000, 0, 1000]},
        }
        zones = aiport_server.parse_protect_zones(raw_zones)
        excludes = aiport_server.parse_protect_zones(raw_exclude)
        self.assertEqual(len(zones), 2)
        self.assertEqual(len(excludes), 1)
        self.assertTrue(aiport_server.point_in_polygon(250.0, 300.0, zones[0]["polygon"]))
        self.assertFalse(aiport_server.point_in_polygon(800.0, 300.0, zones[0]["polygon"]))

        tracks = [
            # Excluded by bonnet/dash polygon (center y = 0.85 -> 850)
            {"track_id": 1, "protect_class": "vehicle", "confidence": 0.9, "bbox": [0.2, 0.75, 0.4, 0.95]},
            # Overlaps both zone 2 & 5 as a vehicle -> matches [2, 5]
            {"track_id": 2, "protect_class": "vehicle", "confidence": 0.85, "bbox": [0.45, 0.2, 0.49, 0.4]},
            # In zone 2 polygon only, but type="person" rejected by zone 2 objectTypes=["vehicle"]
            {"track_id": 3, "protect_class": "person", "confidence": 0.80, "bbox": [0.1, 0.2, 0.2, 0.4]},
        ]
        kept = aiport_server.filter_tracks_by_zones(tracks, zones, excludes)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["track_id"], 2)
        self.assertEqual(kept[0]["matched_zones"], [2, 5])

        # Empty smart zones defaults to zone [1]
        default_kept = aiport_server.filter_tracks_by_zones([tracks[2]], [], excludes)
        self.assertEqual(default_kept[0]["matched_zones"], [1])

        # Child smart-detect types inherit parent Protect zone eligibility:
        # vehicle -> licensePlate, person -> face; empty coord acts as full-frame zone.
        plate_track = {"track_id": 4, "protect_class": "licensePlate", "confidence": 0.9, "bbox": [0.1, 0.2, 0.2, 0.3]}
        face_track = {"track_id": 5, "protect_class": "face", "confidence": 0.85, "bbox": [0.6, 0.2, 0.7, 0.4]}
        child_kept = aiport_server.filter_tracks_by_zones([plate_track, face_track], zones, excludes)
        self.assertEqual([(c["track_id"], c["matched_zones"]) for c in child_kept], [(4, [2]), (5, [5])])

        full_zone = aiport_server.parse_protect_zones({"3": {"coord": [], "objectTypes": ["person"]}})
        self.assertEqual(len(full_zone), 1)
        self.assertEqual(
            aiport_server.filter_tracks_by_zones([face_track], full_zone, excludes)[0]["matched_zones"],
            [3],
        )

        # Ring buffer FIFO eviction
        rb = aiport_server.SnapshotRingBuffer(max_items=2)
        rb.put("a.jpg", b"1")
        rb.put("b.jpg", b"2")
        rb.put("c.jpg", b"3")
        self.assertIsNone(rb.get("a.jpg"))
        self.assertEqual(rb.get("b.jpg"), b"2")
        self.assertEqual(rb.get("c.jpg"), b"3")

        # Multi-zone EventSmartDetect + snapshots + trackerIDAttrMap
        snaps = [{"trackerID": 2, "smartDetectSnapshot": "snap_2.jpg", "boundingBox": [450, 200, 40, 200]}]
        attr_map = {"2": {"objectType": "vehicle", "confidence": 85, "zone": [2, 5], "trackerId": 2}}
        leave = aiport_server.build_smart_detect_payload(
            "600000000001",
            "leave",
            kept,
            wall_ms=102000,
            stream_ms=6000,
            snapshots=snaps,
            full_fov_name="full_2.jpg",
            full_fov_size=(640, 360),
            attr_map=attr_map,
        )
        self.assertEqual(leave["descriptors"][0]["zones"], [2, 5])
        self.assertEqual(leave["zonesStatus"], {
            "2": {"level": 85, "status": "leave"},
            "5": {"level": 85, "status": "leave"},
        })
        self.assertEqual(leave["smartDetectSnapshots"], snaps)
        self.assertEqual(leave["smartDetectSnapshotFullFoV"], "full_2.jpg")
        self.assertEqual(leave["smartDetectSnapshotFullFoVWidth"], 640)
        self.assertEqual(leave["smartDetectSnapshotFullFoVHeight"], 360)
        self.assertEqual(leave["trackerIDAttrMap"], attr_map)


class TestLprOcr(unittest.TestCase):
    """Verify neural LPR decoding, multi-frame plate voting, and Protect metadata."""

    @staticmethod
    def _synthetic_plate_tensor(text: str, high_logit: float = 10.0) -> list:
        alphabet = lpr_ocr.DEFAULT_ALPHABET
        n_chars = len(alphabet)
        rows = []
        for slot in range(lpr_ocr.DEFAULT_MAX_SLOTS):
            ch = text[slot] if slot < len(text) else lpr_ocr.DEFAULT_PAD_CHAR
            idx = alphabet.index(ch)
            row = [0.0] * n_chars
            row[idx] = high_logit
            rows.append(row)
        return [rows]

    def test_decode_plate_logits_and_probs(self) -> None:
        logits = self._synthetic_plate_tensor("ABC123", high_logit=12.0)
        plate, conf = lpr_ocr.decode_plate_logits(logits)
        self.assertEqual(plate, "ABC123")
        self.assertGreater(conf, 0.99)

        # Pre-softmax probability rows also decode identically.
        alphabet = lpr_ocr.DEFAULT_ALPHABET
        prob_rows = []
        for slot in range(lpr_ocr.DEFAULT_MAX_SLOTS):
            ch = "789XYZ"[slot] if slot < 6 else "_"
            row = [0.001] * len(alphabet)
            row[alphabet.index(ch)] = 0.964
            prob_rows.append(row)
        plate2, conf2 = lpr_ocr.decode_plate_logits(prob_rows)
        self.assertEqual(plate2, "789XYZ")
        self.assertAlmostEqual(conf2, 0.964, places=3)

        # Ambiguous / uniform logits are rejected safely.
        flat_zero = [0.0] * (lpr_ocr.DEFAULT_MAX_SLOTS * len(alphabet))
        self.assertEqual(lpr_ocr.decode_plate_logits(flat_zero), ("", 0.0))
        self.assertEqual(lpr_ocr.normalize_plate_text("ab"), "")
        self.assertEqual(lpr_ocr.normalize_plate_text("ab-12 c"), "AB12C")

    def test_pad_crop_and_vote_tracker(self) -> None:
        rx1, ry1, rx2, ry2 = lpr_ocr.pad_plate_crop_rect([0.02, 0.96, 0.08, 0.99])
        self.assertGreaterEqual(rx1, 0.0)
        self.assertLessEqual(ry2, 1.0)
        self.assertGreater(rx2 - rx1, 0.06)

        voter = lpr_ocr.PlateVoteTracker()
        # Below single-read lock threshold (0.85), wait for agreeing second read.
        self.assertEqual(voter.record_vote(10, "ABC123", 0.72, now_ts=1.0), ("", 0.0))
        locked, conf = voter.record_vote(10, "ABC123", 0.74, now_ts=1.3)
        self.assertEqual(locked, "ABC123")
        self.assertAlmostEqual(conf, 0.73, places=3)
        self.assertTrue(voter.needs_read(10, now_ts=1.4))

        voter.record_vote(10, "ABC123", 0.75, now_ts=1.6)
        voter.record_vote(10, "ABC123", 0.76, now_ts=1.9)
        self.assertFalse(voter.needs_read(10, now_ts=2.0))

        # High-confidence (>= 0.85) single read locks immediately.
        locked2, conf2 = voter.record_vote(11, "XYZ789", 0.91, now_ts=2.1)
        self.assertEqual(locked2, "XYZ789")
        self.assertAlmostEqual(conf2, 0.91, places=3)
        recent = voter.get_recent_plates()
        self.assertEqual([r["plate"] for r in recent], ["XYZ789", "ABC123"])

    def test_ai_engine_plate_inheritance_and_protect_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            cfg = cs.get()
            self.assertTrue(cfg["lpr_ocr_enabled"])
            self.assertEqual(cfg["lpr_model_path"], "/data/bee-onvif/lpr_ocr.onnx")
            self.assertEqual(cs.update({"lpr_model_path": "../bad"})["lpr_model_path"], "/data/bee-onvif/lpr_ocr.onnx")

            engine = ai_engine.AiEngine(cs)
            engine.mark_pipeline_state(True, model_path="/data/zoo_v2/privacy.blob")
            engine.mark_lpr_state(True, model_path="/data/bee-onvif/lpr_ocr.onnx")

            # Vehicle (label idx 3 -> car) enclosing licensePlate (label idx 2 -> license-plate)
            det_veh = types.SimpleNamespace(label=3, confidence=0.92, xmin=0.2, ymin=0.3, xmax=0.7, ymax=0.8)
            det_lp = types.SimpleNamespace(label=2, confidence=0.88, xmin=0.4, ymin=0.6, xmax=0.5, ymax=0.7)
            tracks = engine.ingest([det_veh, det_lp], now_ts=10.0, src_w=640, src_h=640, nn_size=640)
            lp_tid = next(t["track_id"] for t in tracks if t["protect_class"] == "licensePlate")
            veh_tid = next(t["track_id"] for t in tracks if t["protect_class"] == "vehicle")

            locked, _ = engine.record_plate_read(lp_tid, "Q123AB", 0.91, now_ts=10.2)
            self.assertEqual(locked, "Q123AB")

            active = engine.get_active_tracks(now_ts=10.3)
            by_id = {t["track_id"]: t for t in active}
            self.assertEqual(by_id[lp_tid]["plate_text"], "Q123AB")
            self.assertEqual(by_id[veh_tid]["plate_text"], "Q123AB")
            st = engine.get_status(now_ts=10.3)
            self.assertTrue(st["lpr"]["loaded"])
            self.assertEqual(st["lpr"]["reads"], 1)
            self.assertEqual(st["lpr"]["recent_plates"][0]["plate"], "Q123AB")

            # Verify Protect leave payload + snapshot name + namesTopK / topKCandidate
            srv = aiport_server.AiPortServer(
                cs,
                ai_engine=engine,
                state_path=os.path.join(td, "state.json"),
                cert_path=os.path.join(td, "c.pem"),
                key_path=os.path.join(td, "k.pem"),
            )
            snaps, _, _, attr_map = srv._build_leave_snapshots(active, wall_ms=50000, stream_ms=2000, best_jpeg=b"J")
            self.assertEqual(snaps[0]["smartDetectSnapshotName"], "Q123AB")
            self.assertNotIn("licensePlate", attr_map[str(veh_tid)])
            self.assertEqual(attr_map[str(veh_tid)]["matchedName"], "Q123AB")
            self.assertEqual(attr_map[str(veh_tid)]["namesTopK"][0], "Q123AB")
            self.assertEqual(attr_map[str(veh_tid)]["topKCandidate"][0]["name"], "Q123AB")
            self.assertEqual(attr_map[str(veh_tid)]["objectType"], "vehicle")

            payload = aiport_server.build_smart_detect_payload("600000000001", "moving", active, 50000, 2000)
            self.assertEqual(payload["descriptors"][0]["name"], "Q123AB")
            self.assertIsNone(payload["descriptors"][0]["licensePlate"])

    def test_protect_false_positive_filter_candidates_and_best_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            voter = lpr_ocr.PlateVoteTracker()
            voter.record_vote(5, "ABC123", 0.90, now_ts=1.0)
            voter.record_vote(5, "ABC12Z", 0.65, now_ts=1.2)
            cands = voter.get_candidates(5, max_k=3)
            self.assertEqual([c[0] for c in cands], ["ABC123", "ABC12Z"])
            self.assertEqual(aiport_server.plate_names_top_k(cands), ["ABC123", "0.900000", "ABC12Z", "0.650000"])
            self.assertEqual(
                aiport_server.plate_top_k_candidates(cands),
                [{"name": "ABC123", "confidence": 0.9}, {"name": "ABC12Z", "confidence": 0.65}],
            )

            tracks = [
                # Unread plate box (road stripe false positive) -> suppressed
                {"track_id": 1, "protect_class": "licensePlate", "confidence": 0.85, "hits": 3, "bbox": [0.1, 0.2, 0.2, 0.3]},
                # Low-conf foliage face (< 0.72) -> suppressed
                {"track_id": 2, "protect_class": "face", "confidence": 0.60, "hits": 4, "bbox": [0.8, 0.1, 0.88, 0.22]},
                # Person + standalone face (no enclosing person needed, >= 0.72, hits >= 3, face aspect) -> both kept
                {"track_id": 3, "protect_class": "person", "confidence": 0.86, "hits": 2, "bbox": [0.1, 0.1, 0.3, 0.6]},
                {"track_id": 4, "protect_class": "face", "confidence": 0.78, "hits": 3, "bbox": [0.40, 0.20, 0.45, 0.30]},
                # Brief flicker face (hits < 3) -> suppressed
                {"track_id": 5, "protect_class": "face", "confidence": 0.82, "hits": 2, "bbox": [0.40, 0.20, 0.45, 0.30]},
                # Wide horizontal stripe false face (aspect ~17.8) -> suppressed
                {"track_id": 10, "protect_class": "face", "confidence": 0.85, "hits": 4, "bbox": [0.20, 0.40, 0.50, 0.43]},
                # 1-hit flicker below 0.80 -> suppressed
                {"track_id": 6, "protect_class": "vehicle", "confidence": 0.52, "hits": 1, "bbox": [0.4, 0.4, 0.6, 0.6]},
                # Plated vehicle + duplicate standalone plate with same plate text -> only vehicle kept
                {"track_id": 7, "protect_class": "vehicle", "confidence": 0.91, "hits": 2, "bbox": [0.3, 0.3, 0.8, 0.8], "plate_text": "XYZ999"},
                {"track_id": 8, "protect_class": "licensePlate", "confidence": 0.88, "hits": 2, "bbox": [0.5, 0.6, 0.6, 0.68], "plate_text": "XYZ999"},
                # Standalone plated track when no vehicle overlaps -> promoted to vehicle
                {"track_id": 9, "protect_class": "licensePlate", "confidence": 0.84, "hits": 2, "bbox": [0.5, 0.6, 0.6, 0.68], "plate_text": "SOLO11"},
            ]
            kept = aiport_server.filter_protect_tracks(tracks, lpr_ocr_enabled=True, face_min_conf=0.72)
            self.assertEqual([t["track_id"] for t in kept], [3, 4, 7, 9])
            solo = next(t for t in kept if t["track_id"] == 9)
            self.assertEqual(solo["protect_class"], "vehicle")
            self.assertEqual(solo["raw_label"], "car")
            self.assertEqual(solo["plate_text"], "SOLO11")
            self.assertGreaterEqual(solo["bbox"][2] - solo["bbox"][0], 0.27)
            self.assertGreaterEqual(solo["bbox"][3] - solo["bbox"][1], 0.31)

            # Per-track _best_jpeg + plate-first ranking in _build_leave_snapshots
            srv = aiport_server.AiPortServer(
                cs,
                state_path=os.path.join(td, "state.json"),
                cert_path=os.path.join(td, "c.pem"),
                key_path=os.path.join(td, "k.pem"),
            )
            snaps, _, _, attr_map = srv._build_leave_snapshots([solo], wall_ms=65000, stream_ms=2500, best_jpeg=b"SOLO_JPG")
            self.assertEqual(snaps[0]["smartDetectSnapshotType"], "vehicle")
            self.assertEqual(snaps[0]["smartDetectSnapshotName"], "SOLO11")
            self.assertEqual(attr_map["9"]["objectType"], "vehicle")
            self.assertEqual(attr_map["9"]["matchedName"], "SOLO11")
            self.assertEqual(attr_map["9"]["namesTopK"][0], "SOLO11")
            self.assertEqual(attr_map["9"]["vehicleType"]["val"], "car")

            snaps, full_fov_name, _, _ = srv._build_leave_snapshots(
                [
                    {
                        "track_id": 20,
                        "protect_class": "vehicle",
                        "confidence": 0.92,
                        "bbox": [0.2, 0.2, 0.5, 0.5],
                        "best_wall_ms": 60000,
                        "_best_jpeg": b"VEH_ONLY",
                    },
                    {
                        "track_id": 21,
                        "protect_class": "vehicle",
                        "confidence": 0.85,
                        "bbox": [0.3, 0.3, 0.6, 0.6],
                        "plate_text": "PL888",
                        "best_wall_ms": 61234,
                        "_best_jpeg": b"PLATED_JPG",
                    },
                ],
                wall_ms=70000,
                stream_ms=3000,
                best_jpeg=b"FALLBACK",
            )
            self.assertEqual(snaps[0]["trackerID"], 21)
            self.assertEqual(snaps[0]["smartDetectSnapshotName"], "PL888")
            self.assertEqual(full_fov_name, "smartdetectsnap_zone_fullfov_21_61234.jpg")
            self.assertEqual(srv.snapshots.get(full_fov_name), b"PLATED_JPG")

    def test_face_embed_helpers_and_protect_schema(self) -> None:
        # Pixel-square padding on 16:9 4K frame + edge clamping
        rx1, ry1, rx2, ry2 = face_embed.pad_face_crop_rect([0.48, 0.45, 0.52, 0.55], frame_w=3840, frame_h=2160, pad=0.18)
        px_w = (rx2 - rx1) * 3840.0
        px_h = (ry2 - ry1) * 2160.0
        self.assertAlmostEqual(px_w, px_h, delta=4.0)
        ex1, ey1, ex2, ey2 = face_embed.pad_face_crop_rect([0.0, 0.0, 0.04, 0.08], frame_w=3840, frame_h=2160)
        self.assertGreaterEqual(ex1, 0.0)
        self.assertGreaterEqual(ey1, 0.0)
        self.assertLessEqual(ex2, 1.0)
        self.assertLessEqual(ey2, 1.0)

        # L2 normalization and validation guards
        raw_vec = [float(i + 1) for i in range(512)]
        normed = face_embed.l2_normalize_embed(raw_vec)
        self.assertIsNotNone(normed)
        assert normed is not None
        self.assertEqual(len(normed), 512)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in normed)), 1.0, places=3)
        self.assertIsNone(face_embed.l2_normalize_embed([1.0] * 128))
        self.assertIsNone(face_embed.l2_normalize_embed([0.0] * 512))

        self.assertAlmostEqual(face_embed.sharpness_to_blurness(144.0), 30.0, places=2)
        self.assertEqual(face_embed.face_quality_score(0.90, 120.0, [0.4, 0.2, 0.5, 0.3], frame_h=2160), 100)

        tracker = face_embed.FaceEmbedTracker(ttl_s=10.0, max_samples=3, stop_quality=78)
        self.assertTrue(tracker.needs_embed(11, now_ts=1.0))
        self.assertTrue(tracker.record_embed(11, normed, quality=62, blurness=28.0, now_ts=1.1))
        self.assertTrue(tracker.needs_embed(11, now_ts=1.2))
        # Lower quality should not overwrite best
        self.assertFalse(tracker.record_embed(11, [round(1.0 / math.sqrt(512), 6)] * 512, quality=50, blurness=20.0, now_ts=1.3))
        self.assertEqual(tracker.get_best(11, now_ts=1.4)["quality"], 62)
        # Reaches stop_quality -> no longer needs further CPU samples
        self.assertTrue(tracker.record_embed(11, normed, quality=82, blurness=35.0, now_ts=1.5))
        self.assertFalse(tracker.needs_embed(11, now_ts=1.6))

        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            self.assertTrue(cs.get()["face_embed_enabled"])
            self.assertEqual(cs.update({"face_model_path": "../escape"})["face_model_path"], "/data/bee-onvif/face_embed.onnx")
            engine = ai_engine.AiEngine(cs)
            engine.mark_pipeline_state(True, model_path="/data/zoo_v2/privacy.blob")
            engine.mark_face_state(True, model_path="/data/bee-onvif/face_embed.onnx")

            det_face = types.SimpleNamespace(label=0, confidence=0.88, xmin=0.4, ymin=0.2, xmax=0.5, ymax=0.35)
            tracks = engine.ingest([det_face], now_ts=20.0, src_w=640, src_h=640, nn_size=640)
            ftid = tracks[0]["track_id"]
            self.assertTrue(engine.record_face_embed(ftid, normed, 85, 34.2, pose={"yaw": 1.0, "pitch": -2.0, "roll": 0.5}, now_ts=20.1))

            active = engine.get_active_tracks(now_ts=20.2)
            self.assertEqual(len(active[0]["face_embed"]), 512)
            self.assertEqual(active[0]["face_quality"], 85)
            self.assertTrue(engine.get_status(now_ts=20.2)["face"]["loaded"])
            self.assertEqual(engine.get_status(now_ts=20.2)["face"]["embeds"], 1)

            srv = aiport_server.AiPortServer(
                cs,
                ai_engine=engine,
                state_path=os.path.join(td, "state.json"),
                cert_path=os.path.join(td, "c.pem"),
                key_path=os.path.join(td, "k.pem"),
            )
            snaps, _, _, attr_map = srv._build_leave_snapshots(active, wall_ms=80000, stream_ms=4000, best_jpeg=b"FACE_JPG")
            self.assertEqual(snaps[0]["smartDetectSnapshotType"], "face")
            fentry = attr_map[str(ftid)]
            self.assertEqual(fentry["objectType"], "face")
            self.assertEqual(len(fentry["faceEmbed"]), 512)
            self.assertEqual(fentry["faceMask"]["val"], "face")
            self.assertAlmostEqual(fentry["blurness"], 34.2)
            self.assertEqual(fentry["qualityScore"], 85)
            self.assertEqual(fentry["facePose"]["yaw"], 1.0)

            payload = aiport_server.build_smart_detect_payload(
                "600000000001", "leave", active, 80000, 4000, snapshots=snaps, attr_map=attr_map
            )
            self.assertEqual(payload["descriptors"][0]["attributes"]["faceMask"]["val"], "face")

    def test_classify_vehicle_color_and_protect_attr_wiring(self) -> None:
        import io
        from PIL import Image

        if not callable(getattr(Image, "new", None)):
            self.skipTest("Pillow Image.new not available in stub environment")

        def _make_jpeg(rgb: tuple, mode: str = "RGB") -> bytes:
            im = Image.new(mode, (320, 180), rgb).convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=95)
            return buf.getvalue()

        box = [0.2, 0.2, 0.8, 0.8]
        red_res = aiport_server.classify_vehicle_color(_make_jpeg((220, 20, 20)), box)
        blue_res = aiport_server.classify_vehicle_color(_make_jpeg((25, 65, 225)), box)
        white_res = aiport_server.classify_vehicle_color(_make_jpeg((242, 242, 242)), box)
        black_res = aiport_server.classify_vehicle_color(_make_jpeg((18, 18, 18)), box)
        # Grayscale/IR high-contrast check: alternating vertical bands of dark/light grey
        ir_im = Image.new("RGB", (320, 180), (40, 40, 40))
        for x in range(160, 320):
            for y in range(180):
                ir_im.putpixel((x, y), (220, 220, 220))
        ir_buf = io.BytesIO()
        ir_im.save(ir_buf, format="JPEG", quality=95)
        ir_res = aiport_server.classify_vehicle_color(ir_buf.getvalue(), box)

        self.assertIsNotNone(red_res)
        assert red_res is not None
        self.assertEqual(red_res[0], "red")
        self.assertIsNotNone(blue_res)
        assert blue_res is not None
        self.assertEqual(blue_res[0], "blue")
        self.assertIsNotNone(white_res)
        assert white_res is not None
        self.assertEqual(white_res[0], "white")
        self.assertIsNotNone(black_res)
        assert black_res is not None
        self.assertEqual(black_res[0], "black")
        self.assertIsNone(ir_res)

        with tempfile.TemporaryDirectory() as td:
            cs = config_store.ConfigStore(path=os.path.join(td, "config.json"))
            srv = aiport_server.AiPortServer(
                cs,
                state_path=os.path.join(td, "state.json"),
                cert_path=os.path.join(td, "c.pem"),
                key_path=os.path.join(td, "k.pem"),
            )
            red_jpg = _make_jpeg((215, 25, 25))
            vtrack = [
                {
                    "track_id": 44,
                    "protect_class": "vehicle",
                    "raw_label": "car",
                    "confidence": 0.91,
                    "bbox": box,
                    "best_wall_ms": 91000,
                    "_best_jpeg": red_jpg,
                }
            ]
            snaps, _, _, attr_map = srv._build_leave_snapshots(vtrack, wall_ms=91000, stream_ms=5000, best_jpeg=red_jpg)
            self.assertEqual(attr_map["44"]["color"]["val"], "red")
            payload = aiport_server.build_smart_detect_payload(
                "600000000001", "leave", vtrack, 91000, 5000, snapshots=snaps, attr_map=attr_map
            )
            self.assertEqual(payload["descriptors"][0]["attributes"]["color"]["val"], "red")

    def test_miss_cooldowns_scrfd_pose_and_verified_face_filter(self) -> None:
        # LPR miss cooldown stops stationary unreadable signs from starving face crops
        voter = lpr_ocr.PlateVoteTracker(miss_limit=4, miss_cooldown_s=5.0)
        for i in range(3):
            voter.record_miss(252, now_ts=10.0 + i * 0.3)
            self.assertTrue(voter.needs_read(252, now_ts=10.05 + i * 0.3))
        voter.record_miss(252, now_ts=11.0)
        self.assertFalse(voter.needs_read(252, now_ts=12.0))
        # Resumes after cooldown elapses
        self.assertTrue(voter.needs_read(252, now_ts=16.5))

        # Face miss cooldown similarly backs off foliage false positives
        ftracker = face_embed.FaceEmbedTracker(miss_limit=3, miss_cooldown_s=4.0)
        for i in range(2):
            ftracker.record_miss(77, now_ts=20.0 + i * 0.3)
            self.assertTrue(ftracker.needs_embed(77, now_ts=20.05 + i * 0.3))
        ftracker.record_miss(77, now_ts=21.0)
        self.assertFalse(ftracker.needs_embed(77, now_ts=22.0))
        self.assertTrue(ftracker.needs_embed(77, now_ts=25.5))

        # 5-point head pose estimation (frontal vs turned yaw/roll)
        frontal = face_embed.estimate_face_pose([(38.3, 51.6), (73.5, 51.6), (56.0, 71.7), (41.5, 92.3), (70.7, 92.3)])
        self.assertLess(abs(frontal["yaw"]), 1.0)
        self.assertLess(abs(frontal["roll"]), 1.0)
        turned = face_embed.estimate_face_pose([(40.0, 50.0), (80.0, 60.0), (75.0, 72.0), (42.0, 90.0), (72.0, 98.0)])
        self.assertGreater(turned["yaw"], 15.0)
        self.assertGreater(turned["roll"], 5.0)

        import numpy as np
        if callable(getattr(np, "asarray", None)):
            src = [(38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041)]
            mat = face_embed.estimate_similarity_transform(src, face_embed._ARCFACE_TEMPLATE)
            self.assertAlmostEqual(float(mat[0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(mat[1, 1]), 1.0, places=3)
            self.assertAlmostEqual(float(mat[0, 2]), 0.0, places=2)

        # With face_embed_enabled=True, small embedded walk-by face passes while unverified high-conf face waits
        vec = [round(1.0 / math.sqrt(512), 6)] * 512
        mixed = [
            {"track_id": 1, "protect_class": "face", "confidence": 0.48, "hits": 2, "bbox": [0.40, 0.25, 0.422, 0.273], "face_embed": vec},
            {"track_id": 2, "protect_class": "face", "confidence": 0.85, "hits": 5, "bbox": [0.70, 0.10, 0.78, 0.22]},
        ]
        filtered = aiport_server.filter_protect_tracks(mixed, lpr_ocr_enabled=True, face_embed_enabled=True)
        self.assertEqual([t["track_id"] for t in filtered], [1])


if __name__ == "__main__":
    unittest.main()
