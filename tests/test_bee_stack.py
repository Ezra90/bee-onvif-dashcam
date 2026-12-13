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
import bee_main  # noqa: E402
import bee_osd  # noqa: E402
import config_store  # noqa: E402
import event_engine  # noqa: E402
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
            self.assertEqual((hi["fps"], hi["bitrate_kbps"]), (30, 16000))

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
            self.assertEqual(cfg["lpr_shutter_limit_us"], 8000)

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


if __name__ == "__main__":
    unittest.main()
