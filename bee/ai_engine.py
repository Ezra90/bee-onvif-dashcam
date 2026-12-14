#!/usr/bin/env python3
"""On-VPU Myriad X YOLO detection ingestion and IoU object tracker for Bee Dashcam.

Architectural Context:
    Receives hardware-accelerated `dai.ImgDetections` packets produced inside the
    Luxonis Myriad X VPU (typically from `/data/zoo_v2/privacy.blob`, `640x640`
    letterboxed dashcam YOLO network) without copying frames onto the ARM64 host
    CPU.

Purpose:
    - Converts normalized detections from `640x640` thumbnail coordinates back
      into normalized source-frame coordinates (`unletterbox_box`).
    - Maps dashcam classes (`person`, `face`, `license-plate`, `car`, `bus`,
      `truck`, `motorcycle`, `bicycle`) to UniFi Protect smart-detection classes
      (`person`, `face`, `licensePlate`, `vehicle`).
    - Maintains thread-safe IoU tracks and rolling AI FPS/status telemetry for
      `/status` and downstream Milestone 2B AI Port `EventSmartDetect` emission.

Design Decisions:
    - Python 3.8 compatible typing (`typing` generics only) for Yocto runtime.
    - Pure-Python geometry + stdlib locks so host unit tests and downstream AI
      Port consumers run without `cv2` or `numpy`.
"""

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from config_store import ConfigStore
from face_embed import FaceEmbedTracker
from lpr_ocr import PlateVoteTracker

DEFAULT_LABELS: Tuple[str, ...] = (
    "face",
    "person",
    "license-plate",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
)

PROTECT_CLASS_MAP: Dict[str, str] = {
    "person": "person",
    "face": "face",
    "license-plate": "licensePlate",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
}


def load_model_metadata(model_path: str) -> Dict[str, Any]:
    """Load sibling `<stem>.json` metadata for a Myriad X `.blob` when present."""
    stem, _ = os.path.splitext(model_path)
    meta_path = f"{stem}.json"
    labels: List[str] = list(DEFAULT_LABELS)
    num_classes = len(DEFAULT_LABELS)
    coord_size = 4
    iou_thresh = 0.8
    conf_thresh = 0.3
    vpu_shaves = 6
    input_size = 640

    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            nn_cfg = raw.get("nn_config") or {}
            nn_meta = nn_cfg.get("NN_specific_metadata") or {}
            raw_labels = (raw.get("mappings") or {}).get("labels")
            if isinstance(raw_labels, list) and raw_labels:
                labels = [str(x) for x in raw_labels]
            num_classes = int(nn_meta.get("classes", len(labels)))
            coord_size = int(nn_meta.get("coordinates", 4))
            iou_thresh = float(nn_meta.get("iou_threshold", 0.8))
            conf_thresh = float(nn_meta.get("confidence_threshold", 0.3))
            vpu_shaves = int(nn_meta.get("vpu_shaves", 6))
            in_str = str(nn_cfg.get("input_size", "640x640"))
            if "x" in in_str:
                input_size = int(in_str.split("x", 1)[0])
        except Exception:
            pass

    return {
        "labels": labels,
        "num_classes": num_classes,
        "coord_size": coord_size,
        "iou_threshold": iou_thresh,
        "confidence_threshold": conf_thresh,
        "vpu_shaves": vpu_shaves,
        "input_size": input_size,
    }


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def unletterbox_box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    src_w: int = 640,
    src_h: int = 360,
    nn_size: int = 640,
) -> Tuple[float, float, float, float]:
    """Map normalized `[0,1]` box from a `setResizeThumbnail` square back to source `[0,1]`."""
    if src_w <= 0 or src_h <= 0 or nn_size <= 0:
        return (_clamp01(xmin), _clamp01(ymin), _clamp01(xmax), _clamp01(ymax))

    scale = min(float(nn_size) / float(src_w), float(nn_size) / float(src_h))
    scaled_w = float(src_w) * scale
    scaled_h = float(src_h) * scale
    pad_x = (float(nn_size) - scaled_w) * 0.5 / float(nn_size)
    pad_y = (float(nn_size) - scaled_h) * 0.5 / float(nn_size)
    span_x = scaled_w / float(nn_size)
    span_y = scaled_h / float(nn_size)

    x1 = _clamp01((float(xmin) - pad_x) / span_x) if span_x > 0 else _clamp01(xmin)
    y1 = _clamp01((float(ymin) - pad_y) / span_y) if span_y > 0 else _clamp01(ymin)
    x2 = _clamp01((float(xmax) - pad_x) / span_x) if span_x > 0 else _clamp01(xmax)
    y2 = _clamp01((float(ymax) - pad_y) / span_y) if span_y > 0 else _clamp01(ymax)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class AiEngine:
    """Thread-safe tracker and telemetry store for on-VPU smart detections."""

    def __init__(
        self,
        config_store: ConfigStore,
        iou_thresh: float = 0.35,
        track_ttl_s: float = 2.0,
    ) -> None:
        self.config_store = config_store
        self.iou_thresh = iou_thresh
        self.track_ttl_s = track_ttl_s

        self._lock = threading.Lock()
        self._model_loaded = False
        self._model_path = ""
        self._labels: Tuple[str, ...] = DEFAULT_LABELS
        self._error = ""
        self._next_track_id = 1
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._total_detections = 0
        self._last_detection_at = 0
        self._win_start = time.monotonic()
        self._win_frames = 0
        self._ai_fps = 0.0
        self._lpr_tracker = PlateVoteTracker()
        self._lpr_loaded = False
        self._lpr_model_path = ""
        self._lpr_error = ""
        self._lpr_reads = 0
        self._face_tracker = FaceEmbedTracker()
        self._face_loaded = False
        self._face_det_loaded = False
        self._face_model_path = ""
        self._face_error = ""
        self._face_embeds = 0

    def mark_pipeline_state(
        self,
        model_loaded: bool,
        model_path: str = "",
        error: str = "",
        labels: Optional[List[str]] = None,
    ) -> None:
        """Update VPU model state when the DepthAI pipeline starts, reloads, or stops."""
        with self._lock:
            self._model_loaded = bool(model_loaded)
            if model_path:
                self._model_path = model_path
            self._error = error
            if labels:
                self._labels = tuple(labels)
            if not model_loaded:
                self._tracks.clear()
                self._ai_fps = 0.0
                self._win_frames = 0
                self._win_start = time.monotonic()

    def mark_lpr_state(
        self,
        loaded: bool,
        model_path: str = "",
        error: str = "",
    ) -> None:
        """Update Stage-2 LPR OCR recognizer state when the pipeline loads or stops."""
        with self._lock:
            self._lpr_loaded = bool(loaded)
            if model_path:
                self._lpr_model_path = model_path
            self._lpr_error = error
            if not loaded:
                self._lpr_tracker.clear_tracks()

    def mark_face_state(
        self,
        loaded: bool,
        det_loaded: bool = False,
        model_path: str = "",
        error: str = "",
    ) -> None:
        """Update Stage-2 ArcFace embedder + SCRFD verifier state when pipeline changes."""
        with self._lock:
            self._face_loaded = bool(loaded)
            self._face_det_loaded = bool(loaded and det_loaded)
            if model_path:
                self._face_model_path = model_path
            self._face_error = error
            if not loaded:
                self._face_tracker.clear_tracks()

    def has_face_verifier(self) -> bool:
        """Return True when both Stage-2 SCRFD verifier and ArcFace embedder are loaded."""
        with self._lock:
            return bool(self._face_loaded and self._face_det_loaded)

    def record_plate_miss(self, track_id: int, now_ts: Optional[float] = None) -> None:
        """Record an unreadable LPR crop so static signs enter cooldown instead of starving faces."""
        self._lpr_tracker.record_miss(track_id, now_ts=now_ts)

    def record_face_miss(self, track_id: int, now_ts: Optional[float] = None) -> None:
        """Record a rejected Stage-2 face crop attempt so stationary foliage backs off."""
        self._face_tracker.record_miss(track_id, now_ts=now_ts)

    def needs_face_embed(self, track_id: int, now_ts: Optional[float] = None) -> bool:
        """Return True if `track_id` still benefits from CPU ArcFace samples."""
        return self._face_tracker.needs_embed(track_id, now_ts=now_ts)

    def record_face_embed(
        self,
        track_id: int,
        embed: List[float],
        quality: int,
        blurness: float,
        pose: Optional[Dict[str, float]] = None,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Store an ArcFace embedding for `track_id` and attach to the active track."""
        updated = self._face_tracker.record_embed(
            track_id,
            embed,
            quality,
            blurness,
            pose=pose,
            now_ts=now_ts,
        )
        best = self._face_tracker.get_best(track_id, now_ts=now_ts) if updated else None
        mono_now = time.monotonic()
        with self._lock:
            self._face_embeds += 1
            if not updated or best is None:
                return False
            face_tr = self._tracks.get(int(track_id))
            if face_tr is not None:
                face_tr["face_embed"] = list(best["embed"])
                face_tr["face_quality"] = int(best["quality"])
                face_tr["face_blurness"] = float(best["blurness"])
                face_tr["face_pose"] = dict(best["pose"])
                face_tr["best_mono"] = mono_now
                face_tr["last_seen_mono"] = max(float(face_tr.get("last_seen_mono", 0.0)), mono_now)
        return True

    def needs_lpr_read(self, track_id: int, now_ts: Optional[float] = None) -> bool:
        """Return True if `track_id` still benefits from additional plate OCR samples."""
        return self._lpr_tracker.needs_read(track_id, now_ts=now_ts)

    def record_plate_read(
        self,
        track_id: int,
        plate_text: str,
        confidence: float,
        now_ts: Optional[float] = None,
    ) -> Tuple[str, float]:
        """Vote on an OCR read and propagate locked plates onto plate + vehicle tracks."""
        locked_plate, locked_conf = self._lpr_tracker.record_vote(
            track_id, plate_text, confidence, now_ts=now_ts
        )
        cands = self._lpr_tracker.get_candidates(track_id) if locked_plate else []
        mono_now = time.monotonic()
        with self._lock:
            if plate_text:
                self._lpr_reads += 1
            if not locked_plate:
                return "", 0.0
            plate_tr = self._tracks.get(int(track_id))
            if plate_tr is not None:
                plate_tr["plate_text"] = locked_plate
                plate_tr["plate_confidence"] = locked_conf
                plate_tr["plate_candidates"] = list(cands)
                plate_tr["best_mono"] = mono_now
                plate_tr["last_seen_mono"] = max(float(plate_tr.get("last_seen_mono", 0.0)), mono_now)
                px1, py1, px2, py2 = plate_tr["bbox"]
                cx = (float(px1) + float(px2)) * 0.5
                cy = (float(py1) + float(py2)) * 0.5
                # Attach plate onto enclosing vehicle track so Protect Known Vehicles links both.
                for veh in self._tracks.values():
                    if veh.get("protect_class") != "vehicle":
                        continue
                    vx1, vy1, vx2, vy2 = veh["bbox"]
                    if float(vx1) <= cx <= float(vx2) and float(vy1) <= cy <= float(vy2):
                        cur_conf = float(veh.get("plate_confidence", 0.0))
                        if locked_conf >= cur_conf or not veh.get("plate_text"):
                            veh["plate_text"] = locked_plate
                            veh["plate_confidence"] = locked_conf
                            veh["plate_candidates"] = list(cands)
                            veh["best_mono"] = mono_now
                            veh["last_seen_mono"] = max(float(veh.get("last_seen_mono", 0.0)), mono_now)
        return locked_plate, locked_conf

    def ingest(
        self,
        raw_detections: List[Any],
        now_ts: Optional[float] = None,
        src_w: int = 640,
        src_h: int = 360,
        nn_size: int = 640,
    ) -> List[Dict[str, Any]]:
        """Filter raw DepthAI detections, match against active IoU tracks, and return active tracks."""
        t_now = time.monotonic() if now_ts is None else float(now_ts)
        wall_now = int(time.time())
        cfg = self.config_store.get()
        min_conf = float(cfg.get("ai_confidence", 0.35))

        parsed: List[Dict[str, Any]] = []
        with self._lock:
            labels = self._labels

        for det in raw_detections:
            if isinstance(det, dict):
                label_idx = int(det.get("label", -1))
                conf = float(det.get("confidence", 0.0))
                xmin = float(det.get("xmin", 0.0))
                ymin = float(det.get("ymin", 0.0))
                xmax = float(det.get("xmax", 0.0))
                ymax = float(det.get("ymax", 0.0))
            else:
                label_idx = int(getattr(det, "label", -1))
                conf = float(getattr(det, "confidence", 0.0))
                xmin = float(getattr(det, "xmin", 0.0))
                ymin = float(getattr(det, "ymin", 0.0))
                xmax = float(getattr(det, "xmax", 0.0))
                ymax = float(getattr(det, "ymax", 0.0))

            if conf < min_conf or label_idx < 0 or label_idx >= len(labels):
                continue
            raw_label = labels[label_idx]
            protect_class = PROTECT_CLASS_MAP.get(raw_label)
            if not protect_class:
                continue
            bbox = unletterbox_box(xmin, ymin, xmax, ymax, src_w=src_w, src_h=src_h, nn_size=nn_size)
            if (bbox[2] - bbox[0]) <= 0.0 or (bbox[3] - bbox[1]) <= 0.0:
                continue
            parsed.append({
                "protect_class": protect_class,
                "raw_label": raw_label,
                "confidence": round(conf, 3),
                "bbox": bbox,
            })

        with self._lock:
            self._win_frames += 1
            dt = t_now - self._win_start
            if dt < 0.0:
                self._win_start = t_now
                self._win_frames = 1
            elif dt >= 2.0:
                self._ai_fps = round(self._win_frames / dt, 2)
                self._win_start = t_now
                self._win_frames = 0

            # Expire stale tracks first so freed IDs do not linger across gaps.
            expired = [
                tid
                for tid, tr in self._tracks.items()
                if (t_now - float(tr["last_seen_mono"])) > self.track_ttl_s
            ]
            for tid in expired:
                self._tracks.pop(tid, None)

            matched_tids = set()
            for item in parsed:
                best_tid: Optional[int] = None
                best_iou = self.iou_thresh
                for tid, tr in self._tracks.items():
                    if tid in matched_tids or tr["protect_class"] != item["protect_class"]:
                        continue
                    iou = _box_iou(tr["bbox"], item["bbox"])
                    if iou >= best_iou:
                        best_iou = iou
                        best_tid = tid

                if best_tid is not None:
                    tr = self._tracks[best_tid]
                    tr["raw_label"] = item["raw_label"]
                    tr["confidence"] = item["confidence"]
                    tr["bbox"] = item["bbox"]
                    tr["last_seen"] = wall_now
                    tr["last_seen_mono"] = t_now
                    tr["hits"] = int(tr.get("hits", 1)) + 1
                    if item["confidence"] >= float(tr.get("best_confidence", 0.0)):
                        tr["best_confidence"] = item["confidence"]
                        tr["best_bbox"] = item["bbox"]
                        tr["best_mono"] = t_now
                    matched_tids.add(best_tid)
                    locked_p, locked_c = self._lpr_tracker.get_locked(best_tid, now_ts=t_now)
                    if locked_p:
                        tr["plate_text"] = locked_p
                        tr["plate_confidence"] = locked_c
                        tr["plate_candidates"] = self._lpr_tracker.get_candidates(best_tid)
                    best_face = self._face_tracker.get_best(best_tid, now_ts=t_now)
                    if best_face is not None:
                        tr["face_embed"] = list(best_face["embed"])
                        tr["face_quality"] = int(best_face["quality"])
                        tr["face_blurness"] = float(best_face["blurness"])
                        tr["face_pose"] = dict(best_face["pose"])
                else:
                    tid = self._next_track_id
                    self._next_track_id += 1
                    self._tracks[tid] = {
                        "track_id": tid,
                        "protect_class": item["protect_class"],
                        "raw_label": item["raw_label"],
                        "confidence": item["confidence"],
                        "bbox": item["bbox"],
                        "hits": 1,
                        "best_confidence": item["confidence"],
                        "best_bbox": item["bbox"],
                        "best_mono": t_now,
                        "first_seen": wall_now,
                        "last_seen": wall_now,
                        "last_seen_mono": t_now,
                    }
                    matched_tids.add(tid)
                    self._total_detections += 1

            if parsed:
                self._last_detection_at = wall_now

            return self._snapshot_tracks_locked()

    def _snapshot_tracks_locked(self) -> List[Dict[str, Any]]:
        ordered = sorted(
            self._tracks.values(),
            key=lambda t: (t["last_seen_mono"], t["confidence"]),
            reverse=True,
        )
        out: List[Dict[str, Any]] = []
        for tr in ordered[:16]:
            item: Dict[str, Any] = {
                "track_id": tr["track_id"],
                "protect_class": tr["protect_class"],
                "raw_label": tr["raw_label"],
                "confidence": tr["confidence"],
                "bbox": list(tr["bbox"]),
                "hits": int(tr.get("hits", 1)),
                "best_confidence": float(tr.get("best_confidence", tr["confidence"])),
                "best_bbox": list(tr.get("best_bbox") or tr["bbox"]),
                "best_mono": float(tr.get("best_mono", tr["last_seen_mono"])),
                "first_seen": tr["first_seen"],
                "last_seen": tr["last_seen"],
            }
            if tr.get("plate_text"):
                item["plate_text"] = str(tr["plate_text"])
                item["plate_confidence"] = float(tr.get("plate_confidence", 0.0))
                item["plate_candidates"] = list(
                    tr.get("plate_candidates")
                    or [(str(tr["plate_text"]), float(tr.get("plate_confidence", 0.0)))]
                )
            if tr.get("face_embed"):
                item["face_embed"] = list(tr["face_embed"])
                item["face_quality"] = int(tr.get("face_quality", 0))
                item["face_blurness"] = float(tr.get("face_blurness", 0.0))
                item["face_pose"] = dict(tr.get("face_pose") or {"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
            out.append(item)
        return out

    def get_active_tracks(self, now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        """Return currently active non-expired tracks for Protect smart detection emission."""
        t_now = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            expired = [
                tid
                for tid, tr in self._tracks.items()
                if (t_now - float(tr["last_seen_mono"])) > self.track_ttl_s
            ]
            for tid in expired:
                self._tracks.pop(tid, None)
            return self._snapshot_tracks_locked()

    def get_status(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Return AI VPU status, per-class counts, rolling FPS, and active tracks."""
        cfg = self.config_store.get()
        t_now = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            expired = [
                tid
                for tid, tr in self._tracks.items()
                if (t_now - float(tr["last_seen_mono"])) > self.track_ttl_s
            ]
            for tid in expired:
                self._tracks.pop(tid, None)
            tracks = self._snapshot_tracks_locked()
            counts: Dict[str, int] = {"person": 0, "vehicle": 0, "face": 0, "licensePlate": 0}
            for tr in self._tracks.values():
                cls_name = str(tr["protect_class"])
                counts[cls_name] = counts.get(cls_name, 0) + 1
            return {
                "enabled": bool(cfg.get("ai_enabled", True)),
                "model_loaded": self._model_loaded,
                "model_path": self._model_path or str(cfg.get("ai_model_path", "")),
                "error": self._error,
                "ai_fps": self._ai_fps,
                "active_count": len(self._tracks),
                "counts": counts,
                "active_tracks": tracks,
                "total_detections": self._total_detections,
                "last_detection_at": self._last_detection_at,
                "lpr": {
                    "enabled": bool(cfg.get("lpr_ocr_enabled", True)),
                    "loaded": self._lpr_loaded,
                    "model_path": self._lpr_model_path or str(cfg.get("lpr_model_path", "")),
                    "error": self._lpr_error,
                    "reads": self._lpr_reads,
                    "recent_plates": self._lpr_tracker.get_recent_plates(),
                },
                "face": {
                    "enabled": bool(cfg.get("face_embed_enabled", True)),
                    "loaded": self._face_loaded,
                    "det_loaded": self._face_det_loaded,
                    "model_path": self._face_model_path or str(cfg.get("face_model_path", "")),
                    "error": self._face_error,
                    "embeds": self._face_embeds,
                },
            }
