#!/usr/bin/env python3
"""On-demand 4K-crop SCRFD verifier + 5-point ArcFace face embedder for Bee Dashcam.

Architectural Context:
    Provides Stage-2 Known Faces verification & embedding for Milestone 2D by
    running `128x128` 4K `CAM_A` face crops through:
    1) `det_500m.onnx` (InsightFace `buffalo_sc` SCRFD 500M, ~47.5 ms CPU) to
       reject foliage/stripe false positives and extract 5 facial landmarks +
       head pose (`yaw`, `pitch`, `roll`).
    2) `w600k_mbf.onnx` (InsightFace `buffalo_sc` MobileFaceNet ArcFace) on the
       Umeyama 5-point aligned `112x112` crop to emit 512-dim L2-normalized
       `faceEmbed` vectors for UniFi Protect Known Faces.

Purpose:
    - Keeps VPU NCE/SHAVE resources free for 4K24 H.264 + `privacy.blob` YOLO
      and burns 0% CPU when no candidate face track is visible.
    - Uses failed-attempt cooldowns in `FaceEmbedTracker` so stationary non-face
      blobs back off cleanly instead of starving genuine walk-by faces.
    - Computes Laplacian sharpness, Protect `blurness`, and `qualityScore` on
      the aligned `112x112` crop, retaining only the highest-quality embedding.

Design Decisions:
    - Python 3.8 typing generics and Pillow 6.2.1 `Image.AFFINE` / `Image.BILINEAR`
      compatibility for the Yocto Linux runtime.
    - Pure-Python / optional-numpy math helpers allow host unit tests to run
      without `cv2` or `onnxruntime` installed.
"""

from collections import OrderedDict
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

FACE_INPUT_SIZE = 112
FACE_CROP_SIZE = 128
FACE_EMBED_DIM = 512
DEFAULT_VENDOR_DIR = "/data/bee-onvif/vendor"
DEFAULT_DET_MODEL_PATH = "/data/bee-onvif/face_det.onnx"
MIN_FACE_SHARPNESS = 10.0
SCRFD_SCORE_THRESH = 0.45

_SCRFD_STRIDES: Tuple[int, ...] = (8, 16, 32)
_SCRFD_NUM_ANCHORS = 2
_ARCFACE_TEMPLATE: Tuple[Tuple[float, float], ...] = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)
_TEMPLATE_NOSE_RATIO = (71.7366 - 51.59885) / (92.2848 - 51.59885)


def _flatten_floats(values: Any) -> List[float]:
    """Flatten nested sequences or array-likes into a flat list of floats."""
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


def pad_face_crop_rect(
    bbox_norm: Sequence[float],
    frame_w: int = 3840,
    frame_h: int = 2160,
    pad: float = 0.28,
) -> Tuple[float, float, float, float]:
    """Compute a pixel-square normalized `[x1, y1, x2, y2]` crop in `[0.0, 1.0]`."""
    if len(bbox_norm) < 4:
        return 0.0, 0.0, 1.0, 1.0
    fw = max(1.0, float(frame_w))
    fh = max(1.0, float(frame_h))

    x1 = max(0.0, min(1.0, float(bbox_norm[0]))) * fw
    y1 = max(0.0, min(1.0, float(bbox_norm[1]))) * fh
    x2 = max(0.0, min(1.0, float(bbox_norm[2]))) * fw
    y2 = max(0.0, min(1.0, float(bbox_norm[3]))) * fh
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    bw = max(8.0, x2 - x1)
    bh = max(8.0, y2 - y1)
    max_side = min(fw, fh)
    side = min(max_side, max(bw, bh) * (1.0 + 2.0 * max(0.0, float(pad))))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    px1 = max(0.0, min(fw - side, cx - side * 0.5))
    py1 = max(0.0, min(fh - side, cy - side * 0.5))
    px2 = min(fw, px1 + side)
    py2 = min(fh, py1 + side)

    nx1 = max(0.0, min(1.0, round(px1 / fw, 4)))
    ny1 = max(0.0, min(1.0, round(py1 / fh, 4)))
    nx2 = max(0.0, min(1.0, round(px2 / fw, 4)))
    ny2 = max(0.0, min(1.0, round(py2 / fh, 4)))
    if (nx2 - nx1) <= 0.0:
        nx2 = min(1.0, nx1 + 0.01)
    if (ny2 - ny1) <= 0.0:
        ny2 = min(1.0, ny1 + 0.01)
    return nx1, ny1, nx2, ny2


def l2_normalize_embed(
    values: Any,
    dim: int = FACE_EMBED_DIM,
    digits: int = 6,
) -> Optional[List[float]]:
    """Validate finite `dim`-length vector and return L2-normalized rounded float list."""
    flat = _flatten_floats(values)
    if len(flat) != int(dim) or int(dim) <= 0:
        return None
    if any(not math.isfinite(v) for v in flat):
        return None
    norm = math.sqrt(sum(v * v for v in flat))
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    return [round(v / norm, int(digits)) for v in flat]


def compute_laplacian_sharpness(rgb_hwc: Any) -> float:
    """Compute discrete 4-neighbor Laplacian variance on an RGB `(H, W, 3)` array."""
    import numpy as np

    arr = np.asarray(rgb_hwc, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    lap = (
        4.0 * luma[1:-1, 1:-1]
        - luma[:-2, 1:-1]
        - luma[2:, 1:-1]
        - luma[1:-1, :-2]
        - luma[1:-1, 2:]
    )
    if lap.size == 0:
        return 0.0
    return float(np.var(lap))


def sharpness_to_blurness(sharpness: float) -> float:
    """Map Laplacian variance onto Protect 7.4's positive `blurness` sharpness scale."""
    return round(min(80.0, math.sqrt(max(0.0, float(sharpness))) * 2.5), 2)


def face_quality_score(
    det_conf: float,
    sharpness: float,
    bbox_norm: Sequence[float],
    frame_h: int = 2160,
    yaw_deg: float = 0.0,
) -> int:
    """Compute a 0..100 face quality score blending confidence, sharpness, pose, and size."""
    score_n = max(0.0, min(1.0, (float(det_conf) - 0.5) / 0.4))
    sharp_n = max(0.0, min(1.0, float(sharpness) / 120.0))
    frontal_n = max(0.0, 1.0 - min(1.0, abs(float(yaw_deg)) / 60.0))
    if len(bbox_norm) >= 4:
        face_h = max(0.0, float(bbox_norm[3]) - float(bbox_norm[1])) * max(1.0, float(frame_h))
    else:
        face_h = 0.0
    size_n = max(0.0, min(1.0, face_h / float(FACE_INPUT_SIZE)))
    q = 0.35 * score_n + 0.25 * sharp_n + 0.25 * frontal_n + 0.15 * size_n
    return int(max(0, min(100, round(q * 100.0))))


def estimate_similarity_transform(src: Sequence[Sequence[float]], dst: Sequence[Sequence[float]]) -> Any:
    """Compute 2x3 Umeyama similarity transform mapping `src` points -> `dst` points."""
    import numpy as np

    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    if src_arr.shape != dst_arr.shape or src_arr.ndim != 2 or src_arr.shape[1] != 2 or len(src_arr) < 2:
        raise ValueError("src and dst must both be (N>=2, 2) point arrays")
    n = float(src_arr.shape[0])
    src_mean = src_arr.mean(axis=0)
    dst_mean = dst_arr.mean(axis=0)
    src_c = src_arr - src_mean
    dst_c = dst_arr - dst_mean
    cov = (dst_c.T @ src_c) / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if float(np.linalg.det(cov)) < 0.0:
        d[-1] = -1.0
    rot = u @ np.diag(d) @ vt
    src_var = float((src_c ** 2).sum() / n)
    if src_var <= 1e-12:
        raise ValueError("Degenerate source landmarks")
    scale = float((s * d).sum() / src_var)
    trans = dst_mean - scale * (rot @ src_mean)
    mat = np.zeros((2, 3), dtype=np.float64)
    mat[:, :2] = scale * rot
    mat[:, 2] = trans
    return mat


def invert_affine(mat: Any) -> Any:
    """Invert a 2x3 affine matrix for Pillow `Image.AFFINE` inverse mapping."""
    import numpy as np

    full = np.vstack([np.asarray(mat, dtype=np.float64), [0.0, 0.0, 1.0]])
    return np.linalg.inv(full)[:2]


def estimate_face_pose(landmarks: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Estimate head `yaw`, `pitch`, and `roll` in degrees from 5 SCRFD landmarks."""
    if len(landmarks) < 5:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    le = (float(landmarks[0][0]), float(landmarks[0][1]))
    re_ = (float(landmarks[1][0]), float(landmarks[1][1]))
    nose = (float(landmarks[2][0]), float(landmarks[2][1]))
    ml = (float(landmarks[3][0]), float(landmarks[3][1]))
    mr = (float(landmarks[4][0]), float(landmarks[4][1]))

    ax = re_[0] - le[0]
    ay = re_[1] - le[1]
    iod = math.hypot(ax, ay)
    if iod < 1e-6:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    ux, uy = ax / iod, ay / iod
    vx, vy = -uy, ux
    roll = math.degrees(math.atan2(ay, ax))

    emx = (le[0] + re_[0]) * 0.5
    emy = (le[1] + re_[1]) * 0.5
    mmx = (ml[0] + mr[0]) * 0.5
    mmy = (ml[1] + mr[1]) * 0.5
    nx = nose[0] - emx
    ny = nose[1] - emy

    yaw = math.degrees(math.atan((nx * ux + ny * uy) / (iod * 0.5)))
    span = (mmx - emx) * vx + (mmy - emy) * vy
    pitch = 0.0
    if abs(span) > 1e-6:
        ratio = (nx * vx + ny * vy) / span
        clamped = max(-1.0, min(1.0, (ratio - _TEMPLATE_NOSE_RATIO) * 2.5))
        pitch = -math.degrees(math.asin(clamped))
    return {
        "yaw": round(yaw, 1),
        "pitch": round(pitch, 1),
        "roll": round(roll, 1),
    }


def align_face_112(rgb_hwc: Any, landmarks_5x2: Any) -> Any:
    """Warp `rgb_hwc` so 5 landmarks match the standard 112x112 ArcFace template."""
    import numpy as np
    from PIL import Image

    mat = estimate_similarity_transform(landmarks_5x2, _ARCFACE_TEMPLATE)
    inv = invert_affine(mat)
    coeffs = (
        float(inv[0, 0]),
        float(inv[0, 1]),
        float(inv[0, 2]),
        float(inv[1, 0]),
        float(inv[1, 1]),
        float(inv[1, 2]),
    )
    img = Image.fromarray(rgb_hwc).convert("RGB")
    # Pillow 6.2.1 transform() accepts positional Image.AFFINE + resample=Image.BILINEAR (no fillcolor arg).
    warped = img.transform((FACE_INPUT_SIZE, FACE_INPUT_SIZE), Image.AFFINE, coeffs, resample=Image.BILINEAR)
    return np.asarray(warped, dtype=np.uint8)


def decode_scrfd_best(
    outputs: Sequence[Any],
    input_size: int = FACE_CROP_SIZE,
    score_thresh: float = SCRFD_SCORE_THRESH,
) -> Optional[Tuple[float, Any]]:
    """Decode SCRFD `det_500m.onnx` 9-tensor output and return best `(score, kps_5x2)`."""
    import numpy as np

    if len(outputs) < 9:
        return None
    best_score = -1.0
    best_kps: Any = None
    thresh = float(score_thresh)

    for idx, stride in enumerate(_SCRFD_STRIDES):
        scores = np.asarray(outputs[idx]).reshape(-1)
        keep = np.where(scores >= thresh)[0]
        if keep.size == 0:
            continue
        grid = int(input_size) // int(stride)
        if grid <= 0 or (grid * grid * _SCRFD_NUM_ANCHORS) != scores.size:
            continue
        ys, xs = np.mgrid[:grid, :grid]
        centers = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 2) * float(stride)
        centers = np.repeat(centers, _SCRFD_NUM_ANCHORS, axis=0)

        local_idx = int(keep[int(np.argmax(scores[keep]))])
        sc = float(scores[local_idx])
        if sc <= best_score:
            continue
        kps_d = np.asarray(outputs[idx + 6]).reshape(-1, 10)[local_idx].reshape(5, 2) * float(stride)
        best_score = sc
        best_kps = centers[local_idx][None, :] + kps_d

    if best_kps is None:
        return None
    return best_score, best_kps


class FaceEmbedTracker:
    """Thread-safe best-quality face embedding & miss-backoff store keyed by `track_id`."""

    def __init__(
        self,
        ttl_s: float = 12.0,
        max_samples: int = 3,
        stop_quality: int = 78,
        max_tracks: int = 64,
        miss_limit: int = 3,
        miss_cooldown_s: float = 4.0,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.max_samples = max(1, int(max_samples))
        self.stop_quality = int(stop_quality)
        self.max_tracks = max(1, int(max_tracks))
        self.miss_limit = max(1, int(miss_limit))
        self.miss_cooldown_s = max(0.5, float(miss_cooldown_s))
        self._lock = threading.Lock()
        self._states: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

    def _prune_locked(self, now_mono: float) -> None:
        expired = [
            tid
            for tid, st in self._states.items()
            if (now_mono - float(st["last_ts"])) > self.ttl_s
        ]
        for tid in expired:
            self._states.pop(tid, None)
        while len(self._states) > self.max_tracks:
            self._states.popitem(last=False)

    def needs_embed(self, track_id: int, now_ts: Optional[float] = None) -> bool:
        """Return True when `track_id` still benefits from another CPU verify/embed pass."""
        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._prune_locked(now_mono)
            st = self._states.get(int(track_id))
            if st is None:
                return True
            if int(st.get("samples", 0)) >= self.max_samples:
                return False
            if int(st.get("best_quality", 0)) >= self.stop_quality:
                return False
            if int(st.get("samples", 0)) == 0:
                misses = int(st.get("misses", 0))
                last_miss = float(st.get("last_miss_ts", 0.0))
                if misses >= self.miss_limit and (now_mono - last_miss) < self.miss_cooldown_s:
                    return False
            return True

    def record_miss(self, track_id: int, now_ts: Optional[float] = None) -> None:
        """Record a rejected face crop attempt so stationary foliage backs off quickly."""
        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._prune_locked(now_mono)
            tid = int(track_id)
            st = self._states.get(tid)
            if st is None:
                st = {
                    "samples": 0,
                    "best_embed": None,
                    "best_quality": -1,
                    "best_blurness": 0.0,
                    "best_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
                    "misses": 0,
                    "last_miss_ts": 0.0,
                    "last_ts": now_mono,
                }
                self._states[tid] = st
            else:
                self._states.move_to_end(tid)
            st["last_ts"] = now_mono
            st["misses"] = int(st.get("misses", 0)) + 1
            st["last_miss_ts"] = now_mono

    def record_embed(
        self,
        track_id: int,
        embed: Sequence[float],
        quality: int,
        blurness: float,
        pose: Optional[Dict[str, float]] = None,
        now_ts: Optional[float] = None,
    ) -> bool:
        """Store an embedding sample for `track_id`; return True if it became best so far."""
        vec = list(embed)
        if len(vec) != FACE_EMBED_DIM:
            return False
        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        q_int = max(0, min(100, int(quality)))
        blur_f = round(max(0.0, float(blurness)), 2)
        pose_map = dict(pose or {"yaw": 0.0, "pitch": 0.0, "roll": 0.0})

        with self._lock:
            self._prune_locked(now_mono)
            tid = int(track_id)
            st = self._states.get(tid)
            if st is None:
                st = {
                    "samples": 0,
                    "best_embed": None,
                    "best_quality": -1,
                    "best_blurness": 0.0,
                    "best_pose": pose_map,
                    "misses": 0,
                    "last_miss_ts": 0.0,
                    "last_ts": now_mono,
                }
                self._states[tid] = st
            else:
                self._states.move_to_end(tid)
            st["last_ts"] = now_mono
            st["misses"] = 0
            st["samples"] = int(st.get("samples", 0)) + 1
            if st["best_embed"] is None or q_int >= int(st.get("best_quality", -1)):
                st["best_embed"] = vec
                st["best_quality"] = q_int
                st["best_blurness"] = blur_f
                st["best_pose"] = pose_map
                return True
            return False

    def get_best(self, track_id: int, now_ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Return the highest-quality stored embedding record for `track_id`, if any."""
        now_mono = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._prune_locked(now_mono)
            st = self._states.get(int(track_id))
            if st is None or not st.get("best_embed"):
                return None
            return {
                "embed": list(st["best_embed"]),
                "quality": int(st["best_quality"]),
                "blurness": float(st["best_blurness"]),
                "pose": dict(st["best_pose"]),
            }

    def clear_tracks(self) -> None:
        """Clear all active face embedding states (e.g. on pipeline restart)."""
        with self._lock:
            self._states.clear()


class OnnxFaceEmbedder:
    """Lazy 1-thread CPU ONNX Runtime pipeline for SCRFD 500M + ArcFace 112x112."""

    def __init__(
        self,
        model_path: str,
        det_model_path: str = DEFAULT_DET_MODEL_PATH,
        vendor_dir: str = DEFAULT_VENDOR_DIR,
        min_sharpness: float = MIN_FACE_SHARPNESS,
        scrfd_score_thresh: float = SCRFD_SCORE_THRESH,
    ) -> None:
        self.model_path = model_path
        self.det_model_path = det_model_path
        self.vendor_dir = vendor_dir
        self.min_sharpness = float(min_sharpness)
        self.scrfd_score_thresh = float(scrfd_score_thresh)
        self.loaded = False
        self.det_loaded = False
        self.error = ""
        self._session: Optional[Any] = None
        self._input_name = ""
        self._output_name = ""
        self._det_sess: Optional[Any] = None
        self._det_input_name = ""
        self._det_output_names: List[str] = []
        self._load()

    def _load(self) -> None:
        if not self.model_path or not os.path.isfile(self.model_path):
            self.error = f"face model missing: {self.model_path}"
            return
        if self.vendor_dir and os.path.isdir(self.vendor_dir) and self.vendor_dir not in sys.path:
            sys.path.insert(0, self.vendor_dir)
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Silence dynamic-shape VerifyOutputSizes warnings from SCRFD 160x160 inference.
            opts.log_severity_level = 3

            sess = ort.InferenceSession(
                self.model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = sess.get_inputs()[0]
            out = sess.get_outputs()[0]
            if list(inp.shape[1:]) != [3, FACE_INPUT_SIZE, FACE_INPUT_SIZE]:
                raise ValueError(f"Unexpected ArcFace input shape {inp.shape}")
            self._session = sess
            self._input_name = inp.name
            self._output_name = out.name
            self.loaded = True
            self.error = ""

            if self.det_model_path and os.path.isfile(self.det_model_path):
                try:
                    det_sess = ort.InferenceSession(
                        self.det_model_path,
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self._det_sess = det_sess
                    self._det_input_name = det_sess.get_inputs()[0].name
                    self._det_output_names = [o.name for o in det_sess.get_outputs()]
                    self.det_loaded = len(self._det_output_names) >= 9
                except Exception:
                    self._det_sess = None
                    self.det_loaded = False
        except Exception as exc:
            self._session = None
            self._det_sess = None
            self.loaded = False
            self.det_loaded = False
            self.error = str(exc)

    def embed_bgr_planar(
        self,
        raw_bytes: bytes,
        crop_size: int = FACE_CROP_SIZE,
        det_conf: float = 0.8,
        bbox_norm: Sequence[float] = (0.0, 0.0, 0.1, 0.1),
        frame_h: int = 2160,
    ) -> Optional[Dict[str, Any]]:
        """Verify face with SCRFD (if loaded), align to 112x112, and compute 512-d ArcFace."""
        if not self.loaded or self._session is None:
            return None
        csize = int(crop_size)
        expected = 3 * csize * csize
        if not raw_bytes or len(raw_bytes) < expected:
            return None
        try:
            import numpy as np

            arr = np.frombuffer(raw_bytes, dtype=np.uint8, count=expected).reshape((3, csize, csize))
            rgb_hwc = arr[[2, 1, 0], :, :].transpose(1, 2, 0)

            scrfd_score = 0.0
            pose: Dict[str, float] = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
            eff_conf = float(det_conf)

            if self.det_loaded and self._det_sess is not None:
                det_blob = ((rgb_hwc.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
                det_outs = self._det_sess.run(self._det_output_names, {self._det_input_name: det_blob})
                found = decode_scrfd_best(det_outs, input_size=csize, score_thresh=self.scrfd_score_thresh)
                if found is None:
                    return None
                scrfd_score, kps = found
                pose = estimate_face_pose(kps)
                aligned_rgb = align_face_112(rgb_hwc, kps)
                eff_conf = max(eff_conf, float(scrfd_score))
            elif csize != FACE_INPUT_SIZE:
                from PIL import Image

                aligned_rgb = np.asarray(
                    Image.fromarray(rgb_hwc).convert("RGB").resize((FACE_INPUT_SIZE, FACE_INPUT_SIZE), Image.BILINEAR),
                    dtype=np.uint8,
                )
            else:
                aligned_rgb = rgb_hwc

            sharpness = compute_laplacian_sharpness(aligned_rgb)
            if sharpness < self.min_sharpness:
                return None

            blob = ((aligned_rgb.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
            outs = self._session.run([self._output_name], {self._input_name: blob})
            vec = l2_normalize_embed(outs[0], dim=FACE_EMBED_DIM, digits=6)
            if vec is None:
                return None

            return {
                "embed": vec,
                "quality": face_quality_score(
                    eff_conf,
                    sharpness,
                    bbox_norm,
                    frame_h=frame_h,
                    yaw_deg=pose.get("yaw", 0.0),
                ),
                "blurness": sharpness_to_blurness(sharpness),
                "pose": pose,
                "scrfd_score": round(float(scrfd_score), 3),
                "sharpness": round(sharpness, 2),
            }
        except Exception as exc:
            self.error = str(exc)
            return None
