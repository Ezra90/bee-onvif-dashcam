#!/usr/bin/env python3
"""Autonomous IMU motion/impact event engine & offline GPS solar Day/Night calculator.

Architectural Context:
    Runs onboard the Hivemapper Bee with zero external Home Assistant or cloud
    dependencies. Reads the live 6-axis IMU feed from localhost Redis (`ImuData`
    published by `hivemapper-data-logger` from `/dev/spidev0.0`) and computes
    solar elevation directly from GNSS coordinates + UTC time.

Purpose:
    - Decodes the `ImuData` binary protobuf frames in pure Python (`struct`) so
      no `protobuf` runtime dependency is needed on Yocto Linux.
    - Maintains an adaptive gravity baseline vector that works regardless of
      windshield mount pitch/roll angle, triggering ONVIF motion alarms on hard
      braking, cornering, or impact spikes (`>= imu_threshold_g`).
    - Provides `compute_solar_elevation_deg()` and `solar_exposure_profile()`
      so Day/Night Auto-Exposure switching works autonomously anywhere offline.

Design Decisions:
    - Reads Redis via non-destructive `LINDEX ImuData 0` rather than `RPOP` so
      `hivemapper-data-logger` / `RedisHandler` consumers are never disrupted.
    - Notifies ONVIF `PullMessages` long-poll subscribers immediately through a
      `threading.Condition` sequence counter when `motion_active` flips.
"""

import datetime
import math
import struct
import threading
import time
from typing import Any, Dict, Optional, Tuple

from config_store import ConfigStore

try:
    import redis as _redis_mod
except ImportError:  # pragma: no cover - optional outside Bee ARM64 environment
    _redis_mod = None  # type: ignore[assignment]


def compute_solar_elevation_deg(lat: float, lon: float, epoch_s: Optional[float] = None) -> float:
    """Compute approximate solar altitude angle in degrees from WGS84 lat/lon and UTC."""
    ts = epoch_s if epoch_s is not None else time.time()
    dt = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc)
    doy = dt.timetuple().tm_yday
    utc_hours = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    utc_minutes = utc_hours * 60.0

    # NOAA solar position approximation (accurate within ~0.5 deg for Day/Night switching)
    gamma = (2.0 * math.pi / 365.0) * (doy - 1 + (utc_hours - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )

    tst = (utc_minutes + eqtime + 4.0 * float(lon)) % 1440.0
    ha_deg = (tst / 4.0) - 180.0
    ha_rad = math.radians(ha_deg)
    lat_rad = math.radians(float(lat))

    sin_alt = math.sin(lat_rad) * math.sin(decl) + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad)
    sin_alt = max(-1.0, min(1.0, sin_alt))
    return round(math.degrees(math.asin(sin_alt)), 2)


def solar_exposure_profile(
    lat: float,
    lon: float,
    epoch_s: Optional[float] = None,
    twilight_deg: float = -4.0,
) -> str:
    """Return `'day'` above civil twilight threshold (`-4°`), otherwise `'night'`."""
    return "day" if compute_solar_elevation_deg(lat, lon, epoch_s=epoch_s) >= twilight_deg else "night"


def _read_varint(buf: bytes, idx: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while idx < n:
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7
        if shift > 64:
            raise ValueError("varint overflow")
    raise ValueError("truncated varint")


def _skip_field(buf: bytes, idx: int, wire_type: int) -> int:
    if wire_type == 0:
        _, idx = _read_varint(buf, idx)
        return idx
    if wire_type == 1:
        return idx + 8
    if wire_type == 2:
        length, idx = _read_varint(buf, idx)
        return idx + length
    if wire_type == 5:
        return idx + 4
    raise ValueError(f"unsupported wire_type {wire_type}")


def _decode_vec3_doubles(buf: bytes) -> Dict[int, float]:
    out: Dict[int, float] = {}
    idx = 0
    n = len(buf)
    while idx < n:
        tag, idx = _read_varint(buf, idx)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 1 and idx + 8 <= n:
            out[field_num] = struct.unpack("<d", buf[idx:idx + 8])[0]
            idx += 8
        else:
            idx = _skip_field(buf, idx, wire_type)
    return out


def decode_imu_protobuf(raw: bytes) -> Optional[Dict[str, float]]:
    """Decode a Hivemapper Redis `ImuData` protobuf frame into accel/gyro/temp floats."""
    if not raw:
        return None
    idx = 0
    n = len(raw)
    acc: Dict[int, float] = {}
    gyro: Dict[int, float] = {}
    temp_c = 0.0

    try:
        while idx < n:
            tag, idx = _read_varint(raw, idx)
            field_num = tag >> 3
            wire_type = tag & 0x07
            if field_num == 2 and wire_type == 2:
                length, idx = _read_varint(raw, idx)
                if idx + length > n:
                    return None
                acc = _decode_vec3_doubles(raw[idx:idx + length])
                idx += length
            elif field_num == 3 and wire_type == 2:
                length, idx = _read_varint(raw, idx)
                if idx + length > n:
                    return None
                gyro = _decode_vec3_doubles(raw[idx:idx + length])
                idx += length
            elif field_num == 4 and wire_type == 1 and idx + 8 <= n:
                temp_c = struct.unpack("<d", raw[idx:idx + 8])[0]
                idx += 8
            else:
                idx = _skip_field(raw, idx, wire_type)
    except Exception:
        return None

    if 1 not in acc or 2 not in acc or 3 not in acc:
        return None

    return {
        "ax": float(acc[1]),
        "ay": float(acc[2]),
        "az": float(acc[3]),
        "gx": float(gyro.get(1, 0.0)),
        "gy": float(gyro.get(2, 0.0)),
        "gz": float(gyro.get(3, 0.0)),
        "temp_c": float(temp_c),
    }


class EventEngine:
    """Monitors Bee IMU G-forces and drives ONVIF PullPoint motion state transitions."""

    def __init__(self, config_store: ConfigStore, redis_host: str = "127.0.0.1", redis_port: int = 6379) -> None:
        self.config_store = config_store
        self.redis_host = redis_host
        self.redis_port = redis_port

        self._cond = threading.Condition()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._seq = 0
        self._motion_active = False
        self._motion_until = 0.0
        self._event_count = 0
        self._last_event_reason = ""
        self._last_event_at = 0

        self._imu_available = False
        self._base: Optional[Tuple[float, float, float]] = None
        self._current_g = 0.0
        self._peak_g = 0.0
        self._peak_ts = 0.0

    def start(self) -> None:
        """Start background IMU Redis polling & event expiry loop."""
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background monitoring and wake any waiting ONVIF subscribers."""
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def process_imu_sample(self, ax: float, ay: float, az: float, now_t: Optional[float] = None) -> float:
        """Filter gravity vector adaptively and trigger an ONVIF event on G-force spikes."""
        t_mono = now_t if now_t is not None else time.monotonic()
        cfg = self.config_store.get()

        with self._cond:
            if self._base is None:
                self._base = (ax, ay, az)
                return 0.0

            bx, by, bz = self._base
            dx = ax - bx
            dy = ay - by
            dz = az - bz
            delta_g = math.sqrt(dx * dx + dy * dy + dz * dz)

            # Adapt slowly only during calm driving/parking so impacts don't shift baseline.
            if delta_g < 0.35:
                alpha = 0.02
                self._base = (
                    bx + alpha * dx,
                    by + alpha * dy,
                    bz + alpha * dz,
                )

            self._imu_available = True
            self._current_g = round(delta_g, 3)
            if delta_g >= self._peak_g or (t_mono - self._peak_ts) > 60.0:
                self._peak_g = round(delta_g, 3)
                self._peak_ts = t_mono

            should_trigger = (
                bool(cfg.get("onvif_events_enabled", True))
                and bool(cfg.get("imu_trigger_enabled", True))
                and delta_g >= float(cfg.get("imu_threshold_g", 0.65))
            )

        if should_trigger:
            self.trigger_event(reason=f"imu_{delta_g:.2f}g", now_t=t_mono)
        return delta_g

    def trigger_event(
        self,
        reason: str = "manual",
        hold_s: Optional[float] = None,
        now_t: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Activate (or extend) the ONVIF MotionAlarm latch and wake subscribers."""
        t_mono = now_t if now_t is not None else time.monotonic()
        cfg = self.config_store.get()
        hold = float(hold_s if hold_s is not None else cfg.get("event_hold_s", 15))

        with self._cond:
            was_active = self._motion_active
            self._motion_active = True
            self._motion_until = t_mono + hold
            self._last_event_reason = reason
            self._last_event_at = int(time.time())
            if not was_active:
                self._event_count += 1
                self._seq += 1
                self._cond.notify_all()
            return self._snapshot_locked()

    def check_expiry(self, now_t: Optional[float] = None) -> bool:
        """Clear an expired MotionAlarm latch and notify waiting ONVIF PullMessages calls."""
        t_mono = now_t if now_t is not None else time.monotonic()
        with self._cond:
            if self._motion_active and t_mono >= self._motion_until:
                self._motion_active = False
                self._seq += 1
                self._cond.notify_all()
                return True
            return False

    def wait_for_change(self, last_seq: int, timeout_s: float) -> Tuple[int, bool, str]:
        """Block up to `timeout_s` waiting for an event state transition."""
        deadline = time.monotonic() + max(0.1, min(15.0, float(timeout_s)))
        with self._cond:
            while self._seq == last_seq and not self._stop_evt.is_set():
                now_t = time.monotonic()
                if self._motion_active and now_t >= self._motion_until:
                    self._motion_active = False
                    self._seq += 1
                    break
                rem = deadline - now_t
                if rem <= 0:
                    break
                wait_slice = min(rem, 0.5)
                self._cond.wait(timeout=wait_slice)
            return self._seq, self._motion_active, self._last_event_reason

    def get_current_state(self) -> Tuple[int, bool, str]:
        """Return `(seq, motion_active, last_event_reason)` atomically."""
        self.check_expiry()
        with self._cond:
            return self._seq, self._motion_active, self._last_event_reason

    def _snapshot_locked(self) -> Dict[str, Any]:
        return {
            "motion_active": self._motion_active,
            "seq": self._seq,
            "imu_available": self._imu_available,
            "current_g": self._current_g,
            "peak_g": self._peak_g,
            "event_count": self._event_count,
            "last_event_reason": self._last_event_reason,
            "last_event_at": self._last_event_at,
        }

    def get_status(self, now_t: Optional[float] = None) -> Dict[str, Any]:
        """Return current motion latch state and IMU telemetry summary."""
        self.check_expiry(now_t)
        with self._cond:
            return self._snapshot_locked()

    def _run_loop(self) -> None:
        client = None
        last_raw: Optional[bytes] = None
        last_redis_retry = 0.0

        while not self._stop_evt.is_set():
            now_t = time.monotonic()
            self.check_expiry(now_t)
            cfg = self.config_store.get()
            if not (cfg.get("onvif_events_enabled", True) and cfg.get("imu_trigger_enabled", True)):
                self._stop_evt.wait(0.5)
                continue

            if _redis_mod is None:
                self._stop_evt.wait(0.5)
                continue

            if client is None and (now_t - last_redis_retry) >= 5.0:
                last_redis_retry = now_t
                try:
                    client = _redis_mod.Redis(host=self.redis_host, port=self.redis_port, socket_timeout=0.5)
                except Exception:
                    client = None

            if client is not None:
                try:
                    raw = client.lindex("ImuData", 0)
                    if isinstance(raw, (bytes, bytearray)) and raw != last_raw:
                        last_raw = bytes(raw)
                        sample = decode_imu_protobuf(last_raw)
                        if sample is not None:
                            self.process_imu_sample(sample["ax"], sample["ay"], sample["az"], now_t=now_t)
                except Exception:
                    client = None
                    with self._cond:
                        self._imu_available = False

            self._stop_evt.wait(0.08)
