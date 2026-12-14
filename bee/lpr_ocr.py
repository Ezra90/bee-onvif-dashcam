#!/usr/bin/env python3
"""On-demand 4K-crop neural license plate OCR and multi-frame voter for Bee Dashcam.

Architectural Context:
    Provides Stage-2 License Plate Recognition (LPR) for Milestone 2C by running
    cropped `licensePlate` regions from the Bee's 4K `CAM_A` stream through
    `cct_xs_relu_v1_global.onnx` (Compact Convolutional Transformer, global + AU
    Latin plates) via a 1-thread vendored `onnxruntime` CPU session.

Purpose:
    - Keeps VPU NCE/SHAVE resources free for 4K24 H.264 + `privacy.blob` YOLO
      and burns 0% CPU when no license plate track is visible.
    - Converts raw normalized logits or pre-softmax probabilities from `(9, 37)`
      OCR heads into validated alphanumeric plate strings (`decode_plate_logits`).
    - Maintains per-track weighted confidence voting (`PlateVoteTracker`) so a
      plate is emitted to UniFi Protect `EventSmartDetect` (Known Vehicles) once
      stabilized across frames without oscillating characters.

Design Decisions:
    - Python 3.8 typing generics only for Yocto Linux runtime compatibility.
    - Pure-Python math fallback in `decode_plate_logits` allows offline unit
      tests without `onnxruntime` or `numpy` installed on the test host.
"""

from collections import OrderedDict
import math
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
DEFAULT_MAX_SLOTS = 9
DEFAULT_PAD_CHAR = "_"
LPR_INPUT_W = 128
LPR_INPUT_H = 64
DEFAULT_VENDOR_DIR = "/data/bee-onvif/vendor"

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")


def normalize_plate_text(raw: str) -> str:
    """Strip non-alphanumeric characters, uppercase, and enforce 4..8 char bounds."""
    cleaned = _NON_ALNUM_RE.sub("", str(raw or "").upper())
    if 4 <= len(cleaned) <= 8:
        return cleaned
    return ""


def _flatten_floats(values: Any) -> List[float]:
    """Flatten nested sequences or array-likes into a flat list of finite floats."""
    tolist_fn = getattr(values, "tolist", None)
    if callable(tolist_fn):
        values = tolist_fn()
    out: List[float] = []
    stack: List[Any] = [values]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (list, tuple)):
            for item in reversed(cur):
                stack.append(item)
        else:
            out.append(float(cur))
    return out


def decode_plate_logits(
    values: Any,
    alphabet: str = DEFAULT_ALPHABET,
    max_slots: int = DEFAULT_MAX_SLOTS,
    pad_char: str = DEFAULT_PAD_CHAR,
    min_char_conf: float = 0.45,
    min_mean_conf: float = 0.55,
) -> Tuple[str, float]:
    """Decode `(max_slots, len(alphabet))` OCR logits or probabilities into `(plate, conf)`."""
    n_chars = len(alphabet)
    if max_slots <= 0 or n_chars <= 0:
        return "", 0.0

    flat = _flatten_floats(values)
    expected = max_slots * n_chars
    if len(flat) < expected:
        return "", 0.0

    chars: List[str] = []
    confs: List[float] = []

    for slot in range(max_slots):
        row = flat[slot * n_chars : (slot + 1) * n_chars]
        if not row or any(not math.isfinite(v) for v in row):
            return "", 0.0
        row_min = min(row)
        row_sum = sum(row)
        # Support both pre-softmax probability tensors and unnormalized logits.
        if row_min >= -1e-4 and 0.95 <= row_sum <= 1.05:
            probs = [max(0.0, v) for v in row]
        else:
            row_max = max(row)
            exps = [math.exp(v - row_max) for v in row]
            denom = sum(exps)
            if denom <= 0.0:
                return "", 0.0
            probs = [e / denom for e in exps]

        best_idx = 0
        best_prob = probs[0]
        for idx, p in enumerate(probs[1:], start=1):
            if p > best_prob:
                best_prob = p
                best_idx = idx

        ch = alphabet[best_idx]
        if ch == pad_char:
            continue
        if best_prob < float(min_char_conf):
            return "", 0.0
        chars.append(ch)
        confs.append(best_prob)

    if not confs:
        return "", 0.0
    plate = normalize_plate_text("".join(chars))
    if not plate:
        return "", 0.0
    mean_conf = sum(confs) / float(len(confs))
    if mean_conf < float(min_mean_conf):
        return "", 0.0
    return plate, round(mean_conf, 3)


def pad_plate_crop_rect(
    bbox_norm: Sequence[float],
    pad_x: float = 0.12,
    pad_y: float = 0.18,
) -> Tuple[float, float, float, float]:
    """Pad normalized `[x1, y1, x2, y2]` plate box safely within `[0.0, 1.0]`."""
    if len(bbox_norm) < 4:
        return 0.0, 0.0, 1.0, 1.0
    x1 = max(0.0, min(1.0, float(bbox_norm[0])))
    y1 = max(0.0, min(1.0, float(bbox_norm[1])))
    x2 = max(0.0, min(1.0, float(bbox_norm[2])))
    y2 = max(0.0, min(1.0, float(bbox_norm[3])))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    bw = max(0.01, x2 - x1)
    bh = max(0.01, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    half_w = min(0.5, max(0.005, bw * (0.5 + float(pad_x))))
    half_h = min(0.5, max(0.005, bh * (0.5 + float(pad_y))))

    nx1 = max(0.0, round(cx - half_w, 4))
    ny1 = max(0.0, round(cy - half_h, 4))
    nx2 = min(1.0, round(cx + half_w, 4))
    ny2 = min(1.0, round(cy + half_h, 4))
    if (nx2 - nx1) < 0.01:
        nx2 = min(1.0, nx1 + 0.01)
        nx1 = max(0.0, nx2 - 0.01)
    if (ny2 - ny1) < 0.01:
        ny2 = min(1.0, ny1 + 0.01)
        ny1 = max(0.0, ny2 - 0.01)
    return nx1, ny1, nx2, ny2


class PlateVoteTracker:
    """Thread-safe multi-frame weighted confidence voter keyed by `track_id`."""

    def __init__(
        self,
        ttl_s: float = 10.0,
        lock_min_reads: int = 2,
        single_read_conf: float = 0.85,
        stop_after_reads: int = 4,
        max_recent: int = 20,
        miss_limit: int = 4,
        miss_cooldown_s: float = 5.0,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.lock_min_reads = max(1, int(lock_min_reads))
        self.single_read_conf = float(single_read_conf)
        self.stop_after_reads = max(1, int(stop_after_reads))
        self.max_recent = max(1, int(max_recent))
        self.miss_limit = max(1, int(miss_limit))
        self.miss_cooldown_s = max(0.5, float(miss_cooldown_s))

        self._lock = threading.Lock()
        self._states: Dict[int, Dict[str, Any]] = {}
        self._recent: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

    def _prune_locked(self, now_mono: float) -> None:
        expired = [
            tid
            for tid, st in self._states.items()
            if (now_mono - float(st["last_ts"])) > self.ttl_s
        ]
        for tid in expired:
            self._states.pop(tid, None)

    def record_vote(
        self,
        track_id: int,
        plate_text: str,
        confidence: float,
        now_ts: Optional[float] = None,
    ) -> Tuple[str, float]:
        """Record an OCR read for `track_id` and return `(locked_plate, conf)` once ready."""
        plate = normalize_plate_text(plate_text)
        conf = float(confidence)
        if not plate or conf <= 0.0:
            return "", 0.0

        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        wall_now = int(time.time())

        with self._lock:
            self._prune_locked(now_mono)
            st = self._states.setdefault(
                int(track_id),
                {
                    "votes": {},
                    "locked_plate": "",
                    "locked_conf": 0.0,
                    "misses": 0,
                    "last_miss_ts": 0.0,
                    "last_ts": now_mono,
                },
            )
            st["last_ts"] = now_mono
            st["misses"] = 0
            votes = st["votes"]
            entry = votes.setdefault(plate, {"score": 0.0, "count": 0, "max_conf": 0.0})
            entry["score"] += conf
            entry["count"] += 1
            if conf > entry["max_conf"]:
                entry["max_conf"] = conf

            best_plate = ""
            best_score = -1.0
            best_count = 0
            best_max_conf = 0.0
            for cand, info in votes.items():
                if info["score"] > best_score:
                    best_plate = cand
                    best_score = float(info["score"])
                    best_count = int(info["count"])
                    best_max_conf = float(info["max_conf"])

            if best_plate and (
                best_count >= self.lock_min_reads or best_max_conf >= self.single_read_conf
            ):
                mean_conf = round(best_score / float(best_count), 3)
                st["locked_plate"] = best_plate
                st["locked_conf"] = mean_conf
                self._recent[int(track_id)] = {
                    "plate": best_plate,
                    "confidence": mean_conf,
                    "track_id": int(track_id),
                    "timestamp": wall_now,
                }
                self._recent.move_to_end(int(track_id))
                while len(self._recent) > self.max_recent:
                    self._recent.popitem(last=False)
                return best_plate, mean_conf

            return str(st["locked_plate"]), float(st["locked_conf"])

    def get_locked(self, track_id: int, now_ts: Optional[float] = None) -> Tuple[str, float]:
        """Return `(locked_plate, confidence)` for `track_id` if already locked."""
        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._prune_locked(now_mono)
            st = self._states.get(int(track_id))
            if not st or not st["locked_plate"]:
                return "", 0.0
            return str(st["locked_plate"]), float(st["locked_conf"])

    def get_candidates(self, track_id: int, max_k: int = 3) -> List[Tuple[str, float]]:
        """Return top-K ranked `(plate, mean_conf)` candidates for `track_id`."""
        with self._lock:
            st = self._states.get(int(track_id))
            if not st:
                return []
            votes = st.get("votes") or {}
            if votes:
                ranked = sorted(
                    votes.items(),
                    key=lambda kv: (float(kv[1]["score"]), float(kv[1]["max_conf"])),
                    reverse=True,
                )
                out: List[Tuple[str, float]] = []
                for plate, info in ranked[: max(1, int(max_k))]:
                    cnt = max(1, int(info.get("count", 1)))
                    mean_c = round(float(info.get("score", 0.0)) / float(cnt), 4)
                    out.append((str(plate), mean_c))
                return out
            if st.get("locked_plate"):
                return [(str(st["locked_plate"]), float(st.get("locked_conf", 0.0)))]
            return []

    def record_miss(self, track_id: int, now_ts: Optional[float] = None) -> None:
        """Record a failed OCR crop attempt so static signs back off temporarily."""
        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._prune_locked(now_mono)
            st = self._states.setdefault(
                int(track_id),
                {
                    "votes": {},
                    "locked_plate": "",
                    "locked_conf": 0.0,
                    "misses": 0,
                    "last_miss_ts": 0.0,
                    "last_ts": now_mono,
                },
            )
            st["last_ts"] = now_mono
            st["misses"] = int(st.get("misses", 0)) + 1
            st["last_miss_ts"] = now_mono

    def needs_read(self, track_id: int, now_ts: Optional[float] = None) -> bool:
        """Return False once the track is locked with enough reads or in miss cooldown."""
        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._prune_locked(now_mono)
            st = self._states.get(int(track_id))
            if not st:
                return True
            if not st["locked_plate"]:
                misses = int(st.get("misses", 0))
                last_miss = float(st.get("last_miss_ts", 0.0))
                if misses >= self.miss_limit and (now_mono - last_miss) < self.miss_cooldown_s:
                    return False
                return True
            locked = str(st["locked_plate"])
            count = int((st["votes"].get(locked) or {}).get("count", 0))
            return count < self.stop_after_reads

    def get_recent_plates(self) -> List[Dict[str, Any]]:
        """Return newest-first list of recently locked license plates."""
        with self._lock:
            return [dict(item) for item in reversed(self._recent.values())]

    def clear_tracks(self) -> None:
        """Clear active voting state (keeping `recent_plates` telemetry intact)."""
        with self._lock:
            self._states.clear()


class OnnxPlateRecognizer:
    """Lazy 1-thread CPU ONNX Runtime recognizer for `BGR888p` plate crops."""

    def __init__(
        self,
        model_path: str,
        vendor_dir: str = DEFAULT_VENDOR_DIR,
    ) -> None:
        self.model_path = str(model_path)
        self.vendor_dir = str(vendor_dir)
        self.loaded = False
        self.error = ""
        self._sess: Optional[Any] = None
        self._input_name = "input"
        self._np: Optional[Any] = None
        self._load()

    def _load(self) -> None:
        if not os.path.isfile(self.model_path):
            self.error = f"LPR model missing: {self.model_path}"
            return
        try:
            if self.vendor_dir and os.path.isdir(self.vendor_dir) and self.vendor_dir not in sys.path:
                sys.path.insert(0, self.vendor_dir)
            import numpy as np  # type: ignore[import]
            import onnxruntime as ort  # type: ignore[import]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                self.model_path,
                opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = sess.get_inputs()
            if inputs:
                self._input_name = str(inputs[0].name)
            self._sess = sess
            self._np = np
            self.loaded = True
            self.error = ""
        except Exception as exc:
            self.loaded = False
            self.error = f"{type(exc).__name__}: {exc}"

    def recognize_bgr_planar(self, raw_bytes: bytes) -> Tuple[str, float]:
        """Run OCR on a `BGR888p` `(3, 64, 128)` byte buffer and return `(plate, conf)`."""
        if not self.loaded or self._sess is None or self._np is None:
            return "", 0.0
        np = self._np
        hw = LPR_INPUT_H * LPR_INPUT_W
        needed = 3 * hw
        if len(raw_bytes) < needed:
            return "", 0.0

        planar = np.frombuffer(raw_bytes[:needed], dtype=np.uint8).reshape((3, LPR_INPUT_H, LPR_INPUT_W))
        # Flip BGR planar channels -> RGB and transpose CHW -> NHWC uint8 `(1, 64, 128, 3)`.
        rgb_nhwc = np.ascontiguousarray(np.transpose(planar[::-1], (1, 2, 0))[None, ...])
        outputs = self._sess.run(None, {self._input_name: rgb_nhwc})
        if not outputs:
            return "", 0.0
        return decode_plate_logits(outputs[0])
