#!/usr/bin/env python3
"""Live GNSS, offline OSM road/speed-limit lookup, and UniFi-style NV12 OSD renderer.

Architectural Context:
    Runs inside the DepthAI raw frame loop on the Bee (ARM64 Python 3.8). Reads
    live GNSS telemetry written once per second by `hivemapper-data-logger` at
    `/data/recording/gps/latest.log` and queries a local read-only SQLite spatial
    grid (`roads.db`) built from OpenStreetMap Geofabrik GeoPackages.

Purpose:
    Renders a crisp UniFi-style translucent rounded pill overlay (timestamp in
    configured timezone, camera label, live speed / posted limit in km/h or mph,
    nearest road name, suburb/town, and coordinates) directly into NV12 video.

Design Decisions:
    - Caches the rendered NV12 ROI patch per 1-second/config bucket so steady
      frames cost only a small numpy ROI alpha-blend (<1 ms).
    - Compatible with Yocto Python 3.8, Pillow 6.2.1 (`getsize`/`getoffset` +
      `pieslice` instead of `textbbox`/`rounded_rectangle`), and SQLite 3.31.1
      (`BETWEEN` range predicate instead of row-value `IN`).
    - Resolves IANA timezones via `/usr/share/zoneinfo` + `tzset()` under a lock
      (no Python 3.9 `zoneinfo` module needed) as well as `UTC±HH[:MM]` offsets.
"""

import datetime
import json
import math
import os
import re
import sqlite3
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/ttf/LiberationSans-Bold.ttf"
GPS_LOG_PATH = "/data/recording/gps/latest.log"
DB_PATH = "/data/bee-onvif/roads.db"
LEGACY_DB_PATH = "/data/bee-onvif/au_roads.db"
ZONEINFO_DIR = "/usr/share/zoneinfo"
VALID_EPOCH_MIN = 1735689600.0  # 2025-01-01T00:00:00Z threshold to detect unsynced 2000-01-01 RTC

_UTC_OFFSET_RE = re.compile(r"^UTC([+-])(\d{1,2})(?::?(\d{2}))?$", re.IGNORECASE)
_TZ_LOCK = threading.Lock()


def _parse_utc_epoch(val: str) -> Optional[float]:
    """Parse u-blox / data-logger `utc_time` string into POSIX UTC epoch seconds."""
    s = (val or "").strip()
    if not s:
        return None
    s_clean = s.replace("T", " ").rstrip("Z")
    if "." in s_clean:
        s_clean = s_clean.split(".", 1)[0]
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            dt = datetime.datetime.strptime(s_clean, fmt).replace(tzinfo=datetime.timezone.utc)
            ep = dt.timestamp()
            return ep if ep >= VALID_EPOCH_MIN else None
        except Exception:
            continue
    return None


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_r_m = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * earth_r_m * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _format_timestamp(tz_name: str, fmt: str, epoch_s: Optional[float] = None) -> str:
    """Format POSIX UTC timestamp in either UTC±offset or system IANA timezone."""
    ts = epoch_s if epoch_s is not None else time.time()
    tz = (tz_name or "UTC").strip()
    if tz.upper() == "UTC":
        return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime(fmt)

    m = _UTC_OFFSET_RE.match(tz)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        hrs = int(m.group(2))
        mins = int(m.group(3) or 0)
        offset = datetime.timezone(datetime.timedelta(hours=sign * hrs, minutes=sign * mins))
        return datetime.datetime.fromtimestamp(ts, offset).strftime(fmt)

    if ".." not in tz and not tz.startswith("/") and os.path.isfile(os.path.join(ZONEINFO_DIR, tz)):
        with _TZ_LOCK:
            os.environ["TZ"] = tz
            time.tzset()
            return time.strftime(fmt, time.localtime(ts))

    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime(fmt)


def stamp_nv12(nv12: np.ndarray, scan_h: int, patch: Optional[Dict[str, Any]]) -> None:
    """Alpha-blend a pre-rendered NV12 ROI patch directly onto an NV12 frame array."""
    if patch is None:
        return
    x0, y0, x1, y1 = patch["x0"], patch["y0"], patch["x1"], patch["y1"]
    roi_y = nv12[y0:y1, x0:x1]
    roi_y[:] = ((roi_y.astype(np.uint16) * patch["inv_ay"] + patch["fg_y"]) >> 8).astype(np.uint8)

    uv_y0 = scan_h + y0 // 2
    uv_y1 = scan_h + y1 // 2
    roi_uv = nv12[uv_y0:uv_y1, x0:x1]
    roi_uv[:] = ((roi_uv.astype(np.uint16) * patch["inv_auv"] + patch["fg_uv"]) >> 8).astype(np.uint8)


class OsdEngine:
    """Thread-safe GNSS reader, offline street/speed-limit lookup, and NV12 patch cache."""

    def __init__(self, db_path: str = DB_PATH, gps_path: str = GPS_LOG_PATH) -> None:
        self.db_path = db_path
        self.gps_path = gps_path
        self._active_db_path = db_path
        self._db_lock = threading.Lock()
        self._con: Optional[sqlite3.Connection] = None
        self._meta: Dict[str, str] = {}

        self._ever_locked = False
        self._gnss_utc_anchor: Optional[Tuple[float, float]] = None
        self._os_clock_synced_from_gnss = False
        self._last_lookup_ts = 0.0
        self._last_lookup_lat = 0.0
        self._last_lookup_lon = 0.0
        self._cached_street = ""
        self._cached_suburb = ""
        self._cached_limit: Optional[int] = None

        self._patch_lock = threading.Lock()
        self._last_patch_key: Optional[Tuple[Any, ...]] = None
        self._last_patch_ts = 0.0
        self._last_patch: Optional[Dict[str, Any]] = None
        self._last_telemetry: Dict[str, Any] = {
            "gnss_fix": False,
            "satellites_used": 0,
            "speed_kmh": None,
            "speed_limit_kmh": None,
            "street": "",
            "suburb": "",
            "lat": None,
            "lon": None,
        }

        self.reload_db()

    def reload_db(self) -> Dict[str, str]:
        """Re-open roads.db (with fallback to legacy au_roads.db) in read-only mode."""
        with self._db_lock:
            if self._con is not None:
                try:
                    self._con.close()
                except Exception:
                    pass
                self._con = None
            self._meta = {}
            target = self.db_path if os.path.exists(self.db_path) else (
                LEGACY_DB_PATH if os.path.exists(LEGACY_DB_PATH) else self.db_path
            )
            self._active_db_path = target
            if os.path.exists(target):
                try:
                    con = sqlite3.connect(f"file:{target}?mode=ro", uri=True, check_same_thread=False)
                    rows = con.execute("SELECT key, value FROM meta").fetchall()
                    self._meta = {k: v for k, v in rows}
                    self._con = con
                except Exception:
                    self._con = None
            return dict(self._meta)

    def get_map_meta(self) -> Dict[str, Any]:
        """Return installed offline map metadata for telemetry reporting."""
        with self._db_lock:
            exists = os.path.exists(self._active_db_path)
            return {
                "installed": exists,
                "build_date": self._meta.get("build_date", ""),
                "geofabrik_last_modified": self._meta.get("geofabrik_last_modified", ""),
                "scope": self._meta.get("scope", ""),
                "road_count": int(self._meta.get("road_count", "0") or 0),
                "place_count": int(self._meta.get("place_count", "0") or 0),
                "db_size_mb": round(os.path.getsize(self._active_db_path) / (1024 * 1024), 1)
                if exists
                else 0.0,
            }

    def _read_gnss(self) -> Dict[str, Any]:
        try:
            st = os.stat(self.gps_path)
            # Treat GPS data older than 3s as lost fix (e.g., tunnels or underground carparks).
            if time.time() - st.st_mtime > 3.0:
                return {"fix_ok": False, "stale": True}
            with open(self.gps_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            utc_ep = _parse_utc_epoch(str(data.get("utc_time", "") or ""))
            if utc_ep is not None:
                self._gnss_utc_anchor = (utc_ep, time.monotonic())
                if time.time() < VALID_EPOCH_MIN and not self._os_clock_synced_from_gnss:
                    self._os_clock_synced_from_gnss = True
                    try:
                        subprocess.Popen(
                            ["/bin/date", "-u", "-s", f"@{int(utc_ep)}"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    except Exception:
                        pass
            lat = float(data.get("latitude", 0.0) or 0.0)
            lon = float(data.get("longitude", 0.0) or 0.0)
            fix_ok = int(data.get("gnss_fix_ok", 0) or 0) == 1 and str(data.get("fix", "none")) != "none"
            if abs(lat) < 0.001 and abs(lon) < 0.001:
                fix_ok = False
            if fix_ok:
                self._ever_locked = True
            return {
                "fix_ok": fix_ok,
                "lat": lat,
                "lon": lon,
                "speed_mps": float(data.get("speed", 0.0) or 0.0),
                "satellites_used": int(data.get("satellites_used", 0) or 0),
            }
        except Exception:
            return {"fix_ok": False}

    def lookup_location(self, lat: float, lon: float) -> Tuple[str, str, Optional[int]]:
        """Lookup nearest road name, speed limit (km/h), and suburb/town from SQLite grid."""
        with self._db_lock:
            if self._con is None:
                return "", "", None
            clat = int(math.floor(lat * 200.0))
            clon = int(math.floor(lon * 200.0))

            street = ""
            maxspeed: Optional[int] = None
            try:
                rows = self._con.execute(
                    """
                    SELECT DISTINCT r.name, r.maxspeed, r.min_lat, r.max_lat, r.min_lon, r.max_lon
                    FROM road_cells rc
                    JOIN roads r ON r.id = rc.road_id
                    WHERE rc.cell_lat BETWEEN ? AND ?
                      AND rc.cell_lon BETWEEN ? AND ?
                    LIMIT 1500
                    """,
                    (clat - 1, clat + 1, clon - 1, clon + 1),
                ).fetchall()
                best_score = 1e18
                cos_lat = math.cos(math.radians(lat))
                for name, mspd, min_la, max_la, min_lo, max_lo in rows:
                    cla = min(max(lat, min_la), max_la)
                    clo = min(max(lon, min_lo), max_lo)
                    d = (lat - cla) ** 2 + ((lon - clo) * cos_lat) ** 2
                    if d < best_score:
                        best_score = d
                        street = name or ""
                        maxspeed = int(mspd) if mspd else None
            except Exception:
                pass

            suburb = ""
            try:
                p_clat = int(math.floor(lat * 20.0))
                p_clon = int(math.floor(lon * 20.0))
                prows = self._con.execute(
                    """
                    SELECT name, place_type, lat, lon
                    FROM places
                    WHERE cell_lat BETWEEN ? AND ?
                      AND cell_lon BETWEEN ? AND ?
                    """,
                    (p_clat - 1, p_clat + 1, p_clon - 1, p_clon + 1),
                ).fetchall()
                best_d = 1e18
                cos_lat = math.cos(math.radians(lat))
                for pname, ptype, pla, plo in prows:
                    d = (lat - pla) ** 2 + ((lon - plo) * cos_lat) ** 2
                    weight = 0.7 if ptype in ("suburb", "town", "city", "village") else 1.0
                    if d * weight < best_d:
                        best_d = d * weight
                        suburb = pname or ""
            except Exception:
                pass

            return street, suburb, maxspeed

    def get_telemetry(self) -> Dict[str, Any]:
        """Return latest GNSS, road lookup, and installed map metadata."""
        with self._patch_lock:
            out = dict(self._last_telemetry)
        out["map"] = self.get_map_meta()
        return out

    def get_utc_epoch(self, mono_now: Optional[float] = None) -> float:
        """Return effective POSIX UTC epoch, falling back to GNSS UTC on unsynced cold boots."""
        now = mono_now if mono_now is not None else time.monotonic()
        sys_epoch = time.time()
        with self._patch_lock:
            anchor = self._gnss_utc_anchor
        if sys_epoch < VALID_EPOCH_MIN and anchor is not None:
            return anchor[0] + (now - anchor[1])
        return sys_epoch

    def get_patch(self, frame_w: int, frame_h: int, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Return a cached or freshly rendered NV12 OSD patch for the current frame."""
        if not cfg.get("osd_enabled", True):
            now = time.monotonic()
            if now - self._last_patch_ts >= 1.0:
                self._refresh_telemetry(now)
                self._last_patch_ts = now
            return None

        now = time.monotonic()
        eff_epoch = self.get_utc_epoch(now)
        sec_bucket = int(eff_epoch)
        cfg_sig = (
            frame_w,
            frame_h,
            sec_bucket,
            cfg.get("label"),
            cfg.get("osd_show_datetime"),
            cfg.get("osd_24h"),
            cfg.get("osd_show_speed"),
            cfg.get("osd_show_limit"),
            cfg.get("osd_show_street"),
            cfg.get("osd_show_coords"),
            cfg.get("osd_speed_alert", False),
            cfg.get("osd_position"),
            cfg.get("osd_scale"),
            cfg.get("osd_bg_style", "translucent"),
            cfg.get("timezone"),
            cfg.get("speed_unit"),
        )
        with self._patch_lock:
            if self._last_patch is not None and self._last_patch_key == cfg_sig:
                return self._last_patch

        gnss = self._refresh_telemetry(now)
        line1_segs, line2 = self._format_lines(cfg, gnss, eff_epoch)
        if not line1_segs and not line2:
            return None

        patch = self._render_patch(frame_w, frame_h, line1_segs, line2, cfg)
        with self._patch_lock:
            self._last_patch_key = cfg_sig
            self._last_patch_ts = now
            self._last_patch = patch
        return patch

    def _refresh_telemetry(self, now: float) -> Dict[str, Any]:
        gnss = self._read_gnss()
        if gnss.get("fix_ok"):
            lat = gnss["lat"]
            lon = gnss["lon"]
            speed_kmh = int(round(max(0.0, gnss["speed_mps"] * 3.6)))
            if speed_kmh <= 1:
                speed_kmh = 0
            moved = _haversine_m(lat, lon, self._last_lookup_lat, self._last_lookup_lon) if self._last_lookup_ts else 999.0
            if now - self._last_lookup_ts >= 2.0 or moved >= 30.0:
                street, suburb, limit_kmh = self.lookup_location(lat, lon)
                self._cached_street = street
                self._cached_suburb = suburb
                self._cached_limit = limit_kmh
                self._last_lookup_lat = lat
                self._last_lookup_lon = lon
                self._last_lookup_ts = now
            telem = {
                "gnss_fix": True,
                "satellites_used": gnss.get("satellites_used", 0),
                "speed_kmh": speed_kmh,
                "speed_limit_kmh": self._cached_limit,
                "street": self._cached_street,
                "suburb": self._cached_suburb,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
            }
        else:
            telem = {
                "gnss_fix": False,
                "satellites_used": 0,
                "speed_kmh": None,
                "speed_limit_kmh": None,
                "street": "",
                "suburb": "",
                "lat": None,
                "lon": None,
            }
        with self._patch_lock:
            self._last_telemetry = telem
        return telem

    def _format_lines(
        self, cfg: Dict[str, Any], telem: Dict[str, Any], eff_epoch: float
    ) -> Tuple[List[Tuple[str, Tuple[int, int, int, int]]], str]:
        tz_name = str(cfg.get("timezone", "UTC"))
        unit = "mph" if str(cfg.get("speed_unit", "km/h")).lower() == "mph" else "km/h"
        white = (255, 255, 255, 255)
        alert_color = (255, 96, 88, 255)

        segs1: List[Tuple[str, Tuple[int, int, int, int]]] = []

        def add_part(txt: str, col: Tuple[int, int, int, int] = white) -> None:
            if segs1:
                segs1.append(("  |  ", white))
            segs1.append((txt, col))

        if cfg.get("osd_show_datetime", True):
            fmt = "%Y-%m-%d %H:%M:%S" if cfg.get("osd_24h", True) else "%Y-%m-%d %I:%M:%S %p"
            add_part(_format_timestamp(tz_name, fmt, eff_epoch))
        label = str(cfg.get("label", "Front Dashcam")).strip()
        if label:
            add_part(label)
        if cfg.get("osd_show_speed", True):
            if telem["gnss_fix"] and telem["speed_kmh"] is not None:
                disp_spd = int(round(telem["speed_kmh"] * 0.621371)) if unit == "mph" else telem["speed_kmh"]
                lim_kmh = telem["speed_limit_kmh"]
                is_speeding = bool(
                    cfg.get("osd_speed_alert", False)
                    and lim_kmh
                    and telem["speed_kmh"] > int(lim_kmh) + 5
                )
                spd_col = alert_color if is_speeding else white
                if cfg.get("osd_show_limit", True) and lim_kmh:
                    disp_lim = max(5, int(round((lim_kmh * 0.621371) / 5.0)) * 5) if unit == "mph" else lim_kmh
                    add_part(f"{disp_spd} / {disp_lim} {unit}", spd_col)
                else:
                    add_part(f"{disp_spd} {unit}", spd_col)
            else:
                add_part(f"-- {unit}")

        parts2 = []
        if telem["gnss_fix"]:
            if cfg.get("osd_show_street", True):
                loc = ", ".join(p for p in (telem["street"], telem["suburb"]) if p)
                if loc:
                    parts2.append(loc)
            if cfg.get("osd_show_coords", True) and telem["lat"] is not None:
                parts2.append(f"({telem['lat']:.5f}, {telem['lon']:.5f})")
        elif cfg.get("osd_show_street", True) or cfg.get("osd_show_coords", True):
            parts2.append("No GPS signal" if self._ever_locked else "Acquiring GPS...")
        line2 = "  ".join(parts2)
        return segs1, line2

    def _render_patch(
        self,
        frame_w: int,
        frame_h: int,
        line1_segs: List[Tuple[str, Tuple[int, int, int, int]]],
        line2: str,
        cfg: Dict[str, Any],
    ) -> Dict[str, Any]:
        line1 = "".join(t for t, _ in line1_segs)
        scale_mul = {"small": 0.8, "medium": 1.0, "large": 1.25}.get(str(cfg.get("osd_scale", "medium")), 1.0)
        scale = (frame_w / 1920.0) * scale_mul
        margin_x = max(12, int(round(24 * (frame_w / 1920.0)))) & ~1
        margin_y = max(12, int(round(24 * (frame_w / 1920.0)))) & ~1
        pad_x = max(10, int(round(18 * scale)))
        pad_y = max(8, int(round(12 * scale)))
        fs1 = max(14, int(round(28 * scale)))
        fs2 = max(12, int(round(24 * scale)))
        line_gap = max(4, int(round(6 * scale)))
        radius = max(6, int(round(12 * scale)))

        font1 = ImageFont.truetype(FONT_PATH, fs1)
        font2 = ImageFont.truetype(FONT_PATH, fs2)

        w1, h1 = font1.getsize(line1) if line1 else (0, 0)
        off1 = font1.getoffset(line1) if line1 else (0, 0)
        h1 = max(0, h1 - off1[1])

        w2, h2 = font2.getsize(line2) if line2 else (0, 0)
        off2 = font2.getoffset(line2) if line2 else (0, 0)
        h2 = max(0, h2 - off2[1])

        content_h = h1 + (line_gap + h2 if line1 and line2 else h2)
        patch_w = min(frame_w - margin_x * 2, (max(w1, w2) + pad_x * 2 + 1) & ~1)
        patch_h = min(frame_h - margin_y * 2, (content_h + pad_y * 2 + 1) & ~1)
        patch_w = max(4, patch_w & ~1)
        patch_h = max(4, patch_h & ~1)

        img = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        bg_alpha = {"solid": 235, "translucent": 175, "minimal": 70}.get(
            str(cfg.get("osd_bg_style", "translucent")), 175
        )
        bg = (12, 14, 18, bg_alpha)
        r = min(radius, patch_w // 2, patch_h // 2)
        if r >= 2:
            draw.rectangle([r, 0, patch_w - 1 - r, patch_h - 1], fill=bg)
            draw.rectangle([0, r, patch_w - 1, patch_h - 1 - r], fill=bg)
            draw.pieslice([0, 0, 2 * r, 2 * r], 180, 270, fill=bg)
            draw.pieslice([patch_w - 1 - 2 * r, 0, patch_w - 1, 2 * r], 270, 360, fill=bg)
            draw.pieslice([0, patch_h - 1 - 2 * r, 2 * r, patch_h - 1], 90, 180, fill=bg)
            draw.pieslice([patch_w - 1 - 2 * r, patch_h - 1 - 2 * r, patch_w - 1, patch_h - 1], 0, 90, fill=bg)
        else:
            draw.rectangle([0, 0, patch_w - 1, patch_h - 1], fill=bg)

        y_cur = pad_y
        if line1_segs:
            drawn_prefix = ""
            for seg_text, seg_color in line1_segs:
                x_off = font1.getsize(drawn_prefix)[0] if drawn_prefix else 0
                draw.text((pad_x - off1[0] + x_off, y_cur - off1[1]), seg_text, font=font1, fill=seg_color)
                drawn_prefix += seg_text
            y_cur += h1 + line_gap
        if line2:
            draw.text((pad_x - off2[0], y_cur - off2[1]), line2, font=font2, fill=(225, 232, 240, 255))

        rgba = np.array(img, dtype=np.uint8)
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3]

        # Pillow 6 / OpenCV I420 requires flat slicing by exact plane lengths before NV12 interleaving.
        i420 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).ravel()
        y_len = patch_w * patch_h
        uv_len = (patch_w // 2) * (patch_h // 2)
        y_patch = i420[:y_len].reshape(patch_h, patch_w)
        u_plane = i420[y_len : y_len + uv_len].reshape(patch_h // 2, patch_w // 2)
        v_plane = i420[y_len + uv_len : y_len + 2 * uv_len].reshape(patch_h // 2, patch_w // 2)
        uv_patch = np.empty((patch_h // 2, patch_w), dtype=np.uint8)
        uv_patch[:, 0::2] = u_plane
        uv_patch[:, 1::2] = v_plane

        ay = (alpha.astype(np.uint16) * 256) // 255
        inv_ay = 256 - ay
        a_sub = alpha[0::2, 0::2]
        auv_half = (a_sub.astype(np.uint16) * 256) // 255
        auv = np.empty((patch_h // 2, patch_w), dtype=np.uint16)
        auv[:, 0::2] = auv_half
        auv[:, 1::2] = auv_half
        inv_auv = 256 - auv

        pos = str(cfg.get("osd_position", "top_left"))
        x0 = margin_x
        y0 = margin_y if pos == "top_left" else ((frame_h - margin_y - patch_h) & ~1)

        return {
            "x0": x0,
            "y0": y0,
            "x1": x0 + patch_w,
            "y1": y0 + patch_h,
            "fg_y": y_patch.astype(np.uint16) * ay,
            "inv_ay": inv_ay,
            "fg_uv": uv_patch.astype(np.uint16) * auv,
            "inv_auv": inv_auv,
        }
