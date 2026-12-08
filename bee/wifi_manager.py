#!/usr/bin/env python3
"""Safe Wi-Fi client manager with secondary backup promotion and auto-rollback.

Architectural Context:
    Remote dashcams mounted in vehicles are fragile to Wi-Fi credential changes:
    a single typo or AP incompatibility can strand the device until connected to
    its local recovery AP (`hostapd` on 192.168.0.10). This module allows
    Home Assistant or API callers to switch the Bee onto a new Wi-Fi SSID
    safely over the air.

Purpose:
    Inspects active `wlp1s0f1` association/IP/signal telemetry (without ever
    exposing PSKs) and updates `/etc/wpa_supplicant.conf` by promoting the new
    network to primary (`priority=10`), demoting the currently working network
    to secondary backup (`priority=5`), and verifying connectivity for 45 seconds.

Design Decisions:
    - Pins `key_mgmt=WPA-PSK` and `ieee80211w=0` on newly added networks because
      the Bee's Linux 5.10 kernel Wi-Fi driver fails WPA3/PMF transition
      associations with `nl80211: MLME command failed (assoc): ret=-14`.
    - Writes atomic temp+fsync+replace files and keeps `/data/bee-onvif/backup/`
      snapshots so interrupted writes or failed associations roll back cleanly.
"""

import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

WPA_CONF = "/etc/wpa_supplicant.conf"
BACKUP_DIR = "/data/bee-onvif/backup"
BACKUP_PREV = os.path.join(BACKUP_DIR, "wpa_supplicant.conf.prev")
WIFI_IFACE = "wlp1s0f1"


def _quote_wpa(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _parse_wpa_conf(text: str) -> Tuple[List[str], List[Dict[str, str]]]:
    """Split global header lines and parsed `network={...}` field dicts."""
    header_lines: List[str] = []
    networks: List[Dict[str, str]] = []
    in_net = False
    cur: Dict[str, str] = {}

    for raw in text.splitlines():
        line = raw.strip()
        if not in_net:
            if line.startswith("network={"):
                in_net = True
                cur = {}
            elif line:
                header_lines.append(raw.rstrip())
        else:
            if line == "}":
                networks.append(cur)
                in_net = False
                cur = {}
            elif "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                cur[k.strip()] = v.strip()

    return header_lines, networks


def _unquote(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _get_wpa_status() -> Dict[str, str]:
    info: Dict[str, str] = {}
    try:
        res = subprocess.run(
            ["/usr/sbin/wpa_cli", "-i", WIFI_IFACE, "status"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    info[k.strip()] = v.strip()
    except Exception:
        pass
    return info


def _get_signal_dbm() -> Optional[int]:
    try:
        res = subprocess.run(
            ["/usr/sbin/iw", "dev", WIFI_IFACE, "link"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if res.returncode == 0:
            m = re.search(r"signal:\s*(-?\d+)\s*dBm", res.stdout)
            if m:
                return int(m.group(1))
    except Exception:
        pass
    return None


def _get_default_gateway() -> Optional[str]:
    try:
        res = subprocess.run(
            ["/sbin/ip", "route", "show", "default", "dev", WIFI_IFACE],
            capture_output=True,
            text=True,
            timeout=4,
        )
        m = re.search(r"default via (\d+\.\d+\.\d+\.\d+)", res.stdout)
        return m.group(1) if m else None
    except Exception:
        return None


def parse_scan_results(raw_output: str) -> List[Dict[str, Any]]:
    """Parse `wpa_cli scan_results` into deduped, RSSI-sorted dicts with UI labels."""
    by_ssid: Dict[str, Dict[str, Any]] = {}
    for line in (raw_output or "").splitlines():
        s = line.strip()
        if not s or s.lower().startswith("bssid"):
            continue
        parts = s.split("\t")
        if len(parts) < 5:
            parts = re.split(r"\s+", s, maxsplit=4)
        if len(parts) < 5:
            continue
        _, freq_s, sig_s, flags, ssid = parts[:5]
        ssid = ssid.strip()
        if not ssid or ssid.startswith("\\x00"):
            continue
        try:
            freq = int(freq_s)
            sig = int(sig_s)
        except ValueError:
            continue
        band = "5G" if freq >= 4900 else "2.4G"
        fu = flags.upper()
        if "SAE" in fu:
            sec = "WPA2/WPA3!"
        elif "WPA2" in fu or "RSN" in fu:
            sec = "WPA2"
        elif "WPA" in fu:
            sec = "WPA"
        elif "WEP" in fu:
            sec = "WEP"
        else:
            sec = "OPEN"

        existing = by_ssid.get(ssid)
        if existing is None or sig > existing["signal_dbm"]:
            by_ssid[ssid] = {
                "ssid": ssid,
                "signal_dbm": sig,
                "freq_mhz": freq,
                "band": band,
                "security": sec,
                "wpa3_warning": "SAE" in fu,
                "label": f"{ssid}  |  {sig} dBm · {band} · {sec}",
            }

    ranked = sorted(by_ssid.values(), key=lambda x: x["signal_dbm"], reverse=True)
    return ranked[:15]


def _ping_ok(ip_addr: str) -> bool:
    try:
        res = subprocess.run(
            ["/bin/ping", "-c", "1", "-W", "2", ip_addr],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=4,
        )
        return res.returncode == 0
    except Exception:
        return False


class WifiManager:
    """Thread-safe Wi-Fi telemetry reader and fail-safe credential updater."""

    def __init__(self, conf_path: str = WPA_CONF) -> None:
        self.conf_path = conf_path
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._scan_results: List[Dict[str, Any]] = []
        self._scanned_at: int = 0
        self._reconnect_attempts: int = 0
        self._wd_stop = threading.Event()
        self._wd_thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = {
            "update_status": "idle",
            "update_message": "",
            "target_ssid": "",
            "started_at": 0,
            "finished_at": 0,
        }

    def start_watchdog(self) -> None:
        """Start background Wi-Fi association recovery loop (30s interval)."""
        self._wd_stop.clear()
        self._wd_thread = threading.Thread(target=self._link_recovery_loop, daemon=True)
        self._wd_thread.start()

    def stop_watchdog(self) -> None:
        """Stop the background Wi-Fi recovery thread."""
        self._wd_stop.set()
        if self._wd_thread is not None:
            self._wd_thread.join(timeout=3.0)

    def _link_recovery_loop(self) -> None:
        down_streak = 0
        while not self._wd_stop.wait(30.0):
            with self._lock:
                busy = self._state.get("update_status") == "applying"
            if busy:
                down_streak = 0
                continue
            wpa = _get_wpa_status()
            if wpa.get("wpa_state") == "COMPLETED" and wpa.get("ip_address"):
                down_streak = 0
                continue
            down_streak += 1
            if down_streak >= 3:
                down_streak = 0
                try:
                    subprocess.run(["/sbin/ip", "link", "set", WIFI_IFACE, "up"], capture_output=True, timeout=4)
                    subprocess.run(["/usr/sbin/wpa_cli", "-i", WIFI_IFACE, "reassociate"], capture_output=True, timeout=5)
                    with self._lock:
                        self._reconnect_attempts += 1
                except Exception:
                    pass

    def scan_networks(self) -> Tuple[bool, List[Dict[str, Any]], str]:
        """Run a 2-pass ~6s `wpa_cli scan` so 2.4 GHz & 5 GHz sweeps complete cleanly."""
        with self._scan_lock:
            try:
                subprocess.run(["/usr/sbin/wpa_cli", "-i", WIFI_IFACE, "scan"], capture_output=True, text=True, timeout=5)
                time.sleep(3.5)
                res1 = subprocess.run(
                    ["/usr/sbin/wpa_cli", "-i", WIFI_IFACE, "scan_results"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                time.sleep(2.5)
                res2 = subprocess.run(
                    ["/usr/sbin/wpa_cli", "-i", WIFI_IFACE, "scan_results"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if res1.returncode != 0 and res2.returncode != 0:
                    err = (res2.stderr or res1.stderr or "wpa_cli scan_results failed").strip()
                    return False, list(self._scan_results), err
                combined = "\n".join([res1.stdout or "", res2.stdout or ""])
                parsed = parse_scan_results(combined)
                if parsed:
                    self._scan_results = parsed
                    self._scanned_at = int(time.time())
                    return True, list(parsed), f"Found {len(parsed)} networks"
                if self._scan_results:
                    return True, list(self._scan_results), f"Cached {len(self._scan_results)} networks"
                self._scanned_at = int(time.time())
                return True, [], "Found 0 networks"
            except Exception as exc:
                return False, list(self._scan_results), str(exc)

    def get_status(self) -> Dict[str, Any]:
        """Return active SSID, backup SSID, IPv4, RSSI dBm, cached scan, and update state."""
        wpa = _get_wpa_status()
        active_ssid = wpa.get("ssid", "")
        backup_ssid = ""

        try:
            if os.path.exists(self.conf_path):
                with open(self.conf_path, "r", encoding="utf-8") as f:
                    _, nets = _parse_wpa_conf(f.read())
                ranked = sorted(nets, key=lambda n: int(n.get("priority", "0") or 0), reverse=True)
                for net in ranked:
                    name = _unquote(net.get("ssid", ""))
                    if name and name != active_ssid:
                        backup_ssid = name
                        break
        except Exception:
            pass

        with self._lock:
            job = dict(self._state)
            reconn = self._reconnect_attempts
        with self._scan_lock:
            scans = list(self._scan_results)
            scanned_at = self._scanned_at

        return {
            "ssid": active_ssid,
            "backup_ssid": backup_ssid,
            "wpa_state": wpa.get("wpa_state", ""),
            "ip": wpa.get("ip_address", ""),
            "signal_dbm": _get_signal_dbm(),
            "reconnect_attempts": reconn,
            "scan_results": scans,
            "scanned_at": scanned_at,
            "update_status": job["update_status"],
            "update_message": job["update_message"],
            "target_ssid": job["target_ssid"],
        }

    def start_update(self, new_ssid: str, new_psk: str) -> Tuple[bool, str]:
        """Validate credentials, demote active SSID to secondary, apply, and watch for 45s."""
        ssid = new_ssid.strip()
        psk = new_psk.strip()
        if not ssid or len(ssid) > 32 or any(ord(c) < 32 for c in ssid):
            return False, "Invalid SSID (must be 1-32 printable characters)."
        if len(psk) < 8 or len(psk) > 63 or any(ord(c) < 32 for c in psk):
            return False, "Invalid Wi-Fi password (WPA2 PSK must be 8-63 characters)."

        with self._lock:
            if self._state["update_status"] == "applying":
                return False, "Wi-Fi update already in progress."
            self._state = {
                "update_status": "applying",
                "update_message": f"Switching primary Wi-Fi to {ssid} (45s rollback watchdog)...",
                "target_ssid": ssid,
                "started_at": int(time.time()),
                "finished_at": 0,
            }

        try:
            os.makedirs(BACKUP_DIR, exist_ok=True)
            if os.path.exists(self.conf_path):
                shutil.copy2(self.conf_path, BACKUP_PREV)
                with open(self.conf_path, "r", encoding="utf-8") as f:
                    header_lines, nets = _parse_wpa_conf(f.read())
            else:
                header_lines = [
                    "ctrl_interface=/var/run/wpa_supplicant",
                    "ctrl_interface_group=0",
                    "update_config=1",
                    "country=AU",
                ]
                nets = []

            wpa = _get_wpa_status()
            active_ssid = wpa.get("ssid", "")

            new_block: Dict[str, str] = {
                "ssid": _quote_wpa(ssid),
                "psk": _quote_wpa(psk),
                "key_mgmt": "WPA-PSK",
                "ieee80211w": "0",
                "priority": "10",
            }

            updated_blocks: List[Dict[str, str]] = [new_block]
            for net in nets:
                net_ssid = _unquote(net.get("ssid", ""))
                if not net_ssid or net_ssid == ssid:
                    continue
                copy_net = dict(net)
                copy_net["priority"] = "5" if (active_ssid and net_ssid == active_ssid) else "1"
                updated_blocks.append(copy_net)

            self._write_wpa_conf(header_lines, updated_blocks)
            subprocess.run(["/usr/sbin/wpa_cli", "-i", WIFI_IFACE, "reconfigure"], timeout=5)
        except Exception as exc:
            self._rollback(f"Failed applying config: {exc}")
            return False, str(exc)

        t = threading.Thread(target=self._watchdog_loop, args=(ssid,), daemon=True)
        t.start()
        return True, f"Applying {ssid} with secondary backup preserved."

    def _write_wpa_conf(self, header_lines: List[str], blocks: List[Dict[str, str]]) -> None:
        lines = list(header_lines) + [""]
        for blk in blocks:
            lines.append("network={")
            for k, v in blk.items():
                lines.append(f"    {k}={v}")
            lines.append("}")
            lines.append("")
        tmp = f"{self.conf_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.conf_path)

    def _rollback(self, reason: str) -> None:
        try:
            if os.path.exists(BACKUP_PREV):
                shutil.copy2(BACKUP_PREV, self.conf_path)
                os.chmod(self.conf_path, 0o600)
                subprocess.run(["/usr/sbin/wpa_cli", "-i", WIFI_IFACE, "reconfigure"], timeout=5)
        except Exception:
            pass
        with self._lock:
            self._state.update({
                "update_status": "rolled_back",
                "update_message": reason,
                "finished_at": int(time.time()),
            })

    def _watchdog_loop(self, target_ssid: str) -> None:
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            time.sleep(2.0)
            wpa = _get_wpa_status()
            if (
                wpa.get("ssid") == target_ssid
                and wpa.get("wpa_state") == "COMPLETED"
                and wpa.get("ip_address")
            ):
                gw = _get_default_gateway()
                if gw is None or _ping_ok(gw):
                    with self._lock:
                        self._state.update({
                            "update_status": "connected",
                            "update_message": f"Connected to {target_ssid} ({wpa.get('ip_address')}); previous SSID saved as backup.",
                            "finished_at": int(time.time()),
                        })
                    return

        self._rollback(f"Timed out connecting to {target_ssid} within 45s; restored previous Wi-Fi.")
