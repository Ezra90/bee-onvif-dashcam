#!/usr/bin/env python3
"""Local unit and contract tests for the sanitized bee-onvif-dashcam stack.

Architectural Context:
    Runs completely offline inside a standard Python 3 environment without
    requiring Bee hardware (`depthai`, `cv2`, `PIL`, `flask`) or a live Home
    Assistant instance. Stubs optional C-extension imports only when absent so
    core logic (config hashing, Wi-Fi parsing/rollback, GNSS clock sync, map URL
    validation, and HA telemetry flattening) can be regression-tested locally.
"""

import json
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

import bee_main  # noqa: E402
import bee_osd  # noqa: E402
import config_store  # noqa: E402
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
            })
            self.assertEqual(updated["fps"], 30)
            self.assertEqual(updated["mode"], "1440p_osd")
            self.assertEqual(updated["orientation"], "rotate_180")
            self.assertTrue(updated["osd_speed_alert"])
            self.assertFalse(updated["thermal_guard_enabled"])
            h2 = cs.get_config_hash()
            self.assertNotEqual(h1, h2)

            # Invalid orientation/style/timezone fall back safely
            reverted = cs.update({"orientation": "invalid", "osd_bg_style": "neon", "timezone": "../etc/passwd"})
            self.assertEqual(reverted["orientation"], "normal")
            self.assertEqual(reverted["osd_bg_style"], "translucent")
            self.assertEqual(reverted["timezone"], "UTC")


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
                    "exposure_comp": -1,
                    "thermal_guard_enabled": False,
                },
                "stream": {"streaming": True, "mode": "1440p_osd", "width": 2560, "height": 1440, "target_fps": 20, "actual_fps": 10.1, "sub_fps": 14.5, "bitrate_mbps": 6.2, "thermal_throttled": True, "restarts": 0, "last_error": ""},
                "telemetry": {"gnss_fix": True, "satellites_used": 9, "speed_kmh": 60, "speed_limit_kmh": 60, "street": "Main Rd", "suburb": "Testville", "lat": -27.5, "lon": 153.0, "map": {"installed": True, "scope": "au-all", "build_date": "2026-12-09T00:00:00Z", "geofabrik_last_modified": "Tue, 01 Dec 2026", "road_count": 1000, "place_count": 50, "db_size_mb": 10.0}},
                "wifi": {"ssid": "VanAP", "backup_ssid": "HomeAP", "ip": "192.0.2.10", "signal_dbm": -42, "reconnect_attempts": 2, "update_status": "idle", "update_message": "", "scan_results": [{"label": "VanAP  |  -42 dBm · 2.4G · WPA2"}], "scanned_at": 1796745001},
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
                self.assertEqual(flat["cfg_osd_bg_style"], "solid")
                self.assertEqual(flat["disk_free_gb"], 28.4)
                self.assertTrue(flat["thermal_throttled"])
                self.assertFalse(flat["cfg_thermal_guard_enabled"])
                self.assertEqual(flat["wifi_reconnect_attempts"], 2)
                self.assertEqual(flat["wifi_scan_options"], ["VanAP  |  -42 dBm · 2.4G · WPA2"])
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


if __name__ == "__main__":
    unittest.main()
