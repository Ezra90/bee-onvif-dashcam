#!/usr/bin/env python3
"""Pipelined DepthAI hardware H.264 streamer with live OSD, Day/Night AE, and MediaMTX RTSP pipe.

Architectural Context:
    Drives the Hivemapper Bee's Luxonis OAK-SOM-Pro-S3 VPU (IMX412 4K sensor)
    across `depthai_gate.service` and feeds encoded H.264 Annex-B main and
    640x360 sub streams into a local MediaMTX RTSP server over TCP.

Purpose:
    Maintains a resilient streaming session with hot-reloading resolution modes
    (`1080p_osd`, `720p_osd`, `4k_pure`), live Day/Night CameraControl AE tuning,
    atomic JPEG snapshot updates every 2 seconds, and a 15-second stall watchdog.

Design Decisions:
    - Configures stereo MonoCamera FSYNC nodes (`CAM_B`/`CAM_C`) alongside
      `CAM_A` and enforces `stride-align`/`scanline-align=64`; without FSYNC,
      IMX412 `ColorCamera` streams stall at 0 fps on this hardware.
    - Performs OSD alpha-blending on the host ARM64 CPU across XLink (`1080p_osd`
      at ~15 fps, `720p_osd` at ~25-30 fps) rather than mutating frames inside
      `dai.node.Script`, which segfaults `depthai-device-kb` (`SIGSEGV`).
    - Decouples frame reading and XLink encoder feeding across two threads with
      a `maxsize=1` drop-oldest queue to minimize glass-to-glass latency.
"""

from collections import deque
import os
import queue
import subprocess
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import depthai as dai
import numpy as np

from ai_engine import load_model_metadata
from bee_osd import OsdEngine, stamp_nv12
from config_store import ConfigStore
from event_engine import compute_solar_elevation_deg, solar_exposure_profile
from lpr_ocr import LPR_INPUT_H, LPR_INPUT_W, OnnxPlateRecognizer, pad_plate_crop_rect

SNAPSHOT_PATH = "/dev/shm/bee_latest_snapshot.jpg" if os.path.isdir("/dev/shm") else "/tmp/bee_latest_snapshot.jpg"

MODE_DIMS = {
    "4k_pure": (3840, 2160),
    "1080p_pure": (1920, 1080),
    "1440p_osd": (2560, 1440),
    "1080p_osd": (1920, 1080),
    "720p_osd": (1280, 720),
}


def _detect_nv12_geometry(raw_len: int, w: int, h: int) -> Tuple[int, int]:
    aligned_w = (w + 63) & ~63
    aligned_h = (h + 63) & ~63
    if raw_len == aligned_w * aligned_h * 3 // 2:
        return aligned_w, aligned_h
    if raw_len == w * h * 3 // 2:
        return w, h
    if raw_len % (aligned_w * 3 // 2) == 0:
        return aligned_w, raw_len * 2 // (3 * aligned_w)
    return w, raw_len * 2 // (3 * w)


def _write_snapshot_atomic(bgr: np.ndarray) -> None:
    tmp = f"{SNAPSHOT_PATH}.tmp.jpg"
    if cv2.imwrite(tmp, bgr, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        os.replace(tmp, SNAPSHOT_PATH)


class _FfmpegRtspPipe:
    """Maintains an ffmpeg `-c:v copy` pipe pushing Annex-B H.264 into local MediaMTX."""

    def __init__(self, rtsp_url: str, fps: int) -> None:
        self.rtsp_url = rtsp_url
        self.fps = fps
        self._proc: Optional[subprocess.Popen] = None
        self._last_start = 0.0

    def write(self, data: bytes) -> None:
        """Write an H.264 NAL packet into the RTSP pipe, restarting ffmpeg if needed."""
        now = time.monotonic()
        if self._proc is None or self._proc.poll() is not None:
            if now - self._last_start < 1.5:
                return
            self._start()
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(data)
            except (BrokenPipeError, OSError):
                self.close()

    def _start(self) -> None:
        self.close()
        self._last_start = time.monotonic()
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "nobuffer",
            "-use_wallclock_as_timestamps",
            "1",
            "-f",
            "h264",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-c:v",
            "copy",
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            self.rtsp_url,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def close(self) -> None:
        """Terminate the active ffmpeg process cleanly."""
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class BeeStreamer:
    """Runs DepthAI capture + OSD stamping + H.264 encoding with stall watchdog."""

    def __init__(
        self,
        config_store: ConfigStore,
        osd_engine: OsdEngine,
        ai_engine: Optional[Any] = None,
    ) -> None:
        self.config_store = config_store
        self.osd_engine = osd_engine
        self.ai_engine = ai_engine

        self._stop_evt = threading.Event()
        self._reload_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._ctrl_lock = threading.Lock()
        self._q_ctrl: Optional[Any] = None

        self._stats_lock = threading.Lock()
        self._stats: Dict[str, Any] = {
            "streaming": False,
            "mode": "1080p_osd",
            "width": 1920,
            "height": 1080,
            "target_fps": 20,
            "actual_fps": 0.0,
            "sub_fps": 0.0,
            "bitrate_mbps": 0.0,
            "thermal_throttled": False,
            "solar_elevation_deg": None,
            "active_exposure_profile": "day",
            "restarts": 0,
            "last_error": "",
        }
        self._thermal_throttled = False
        self._hot_since = 0.0
        self._cool_since = 0.0
        self._last_thermal_check = 0.0
        self._last_exp_check = 0.0
        self._last_latlon: Optional[Tuple[float, float]] = None
        self._auto_prof: Optional[str] = None
        self._frame_lock = threading.Lock()
        self._frame_ring: "deque[Tuple[float, Any, int, int]]" = deque(maxlen=6)

    def get_synced_jpeg(self, target_mono: Optional[float] = None, quality: int = 86) -> Optional[bytes]:
        """Encode the buffered 640x360 NV12 frame closest to `target_mono` as JPEG."""
        try:
            with self._frame_lock:
                if not self._frame_ring:
                    return None
                if target_mono is None:
                    _, arr, w, h = self._frame_ring[-1]
                else:
                    tgt = float(target_mono)
                    _, arr, w, h = min(self._frame_ring, key=lambda item: abs(item[0] - tgt))
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)[:h, :w]
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            return enc.tobytes() if ok else None
        except Exception:
            return None

    def _check_auto_exposure(self, now_t: float) -> None:
        """Update Day/Night exposure autonomously from live GNSS coordinates + UTC."""
        if now_t - self._last_exp_check < 30.0:
            return
        self._last_exp_check = now_t

        telem = self.osd_engine.get_telemetry()
        lat = telem.get("lat")
        lon = telem.get("lon")
        if telem.get("gnss_fix") and isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            self._last_latlon = (float(lat), float(lon))

        cfg = self.config_store.get()
        manual_prof = str(cfg.get("exposure_profile", "day"))
        if not bool(cfg.get("auto_day_night", True)):
            self._auto_prof = None
            with self._stats_lock:
                cur_prof = self._stats.get("active_exposure_profile")
                self._stats["active_exposure_profile"] = manual_prof
            if cur_prof != manual_prof:
                self.apply_exposure(profile=manual_prof)
            return

        if self._last_latlon is None:
            return
        utc_ep = self.osd_engine.get_utc_epoch(now_t)
        elev = compute_solar_elevation_deg(self._last_latlon[0], self._last_latlon[1], epoch_s=utc_ep)
        solar_prof = solar_exposure_profile(self._last_latlon[0], self._last_latlon[1], epoch_s=utc_ep)
        changed = solar_prof != self._auto_prof
        self._auto_prof = solar_prof
        with self._stats_lock:
            self._stats["solar_elevation_deg"] = elev
            self._stats["active_exposure_profile"] = solar_prof
        if changed:
            self.apply_exposure(profile=solar_prof)

    def _read_soc_temp_c(self) -> Optional[float]:
        try:
            with open("/sys/class/thermal/thermal_zone3/temp", "r", encoding="utf-8") as f:
                return int(f.read().strip()) / 1000.0
        except Exception:
            return None

    def _check_thermal_guard(self, now_t: float) -> bool:
        """Evaluate SoC thermal thresholds every 5s; return True if session must reload.

        Keem Bay kernel thermal zones (`mss`/`css`/`nce`/`soc`) begin passive DVFS at
        80 C and trigger hardware critical shutdown at 100 C. Throttling at 90 C (and
        recovering at 78 C) keeps a 10 C margin below critical without premature trips.
        """
        if now_t - self._last_thermal_check < 5.0:
            return False
        self._last_thermal_check = now_t
        cfg = self.config_store.get()
        if not cfg.get("thermal_guard_enabled", True):
            if self._thermal_throttled:
                self._thermal_throttled = False
                self._hot_since = 0.0
                self._cool_since = 0.0
                return True
            return False

        temp = self._read_soc_temp_c()
        if temp is None:
            return False

        if temp >= 90.0:
            self._cool_since = 0.0
            if self._hot_since == 0.0:
                self._hot_since = now_t
            elif not self._thermal_throttled and (now_t - self._hot_since) >= 30.0:
                self._thermal_throttled = True
                return True
        else:
            self._hot_since = 0.0
            if self._thermal_throttled and temp <= 78.0:
                if self._cool_since == 0.0:
                    self._cool_since = now_t
                elif (now_t - self._cool_since) >= 60.0:
                    self._thermal_throttled = False
                    return True
            else:
                self._cool_since = 0.0
        return False

    def start(self) -> None:
        """Start the DepthAI supervisor thread."""
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._supervisor_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the DepthAI supervisor thread and wait up to 8s."""
        self._stop_evt.set()
        self._reload_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=8.0)

    def request_reload(self) -> None:
        """Trigger a clean pipeline rebuild (e.g. after resolution/FPS/bitrate changes)."""
        self._reload_evt.set()

    def get_dims(self) -> Tuple[int, int]:
        """Return active main stream `(width, height)` for the current mode."""
        cfg = self.config_store.get()
        return MODE_DIMS.get(str(cfg.get("mode", "1080p_osd")), (1920, 1080))

    def get_stats(self) -> Dict[str, Any]:
        """Return live stream health, FPS, and bitrate statistics."""
        with self._stats_lock:
            return dict(self._stats)

    def apply_exposure(self, profile: Optional[str] = None, comp: Optional[int] = None) -> None:
        """Push live Day/Night exposure compensation to DepthAI without interrupting video."""
        cfg = self.config_store.get()
        if profile is not None:
            prof = profile
        elif bool(cfg.get("auto_day_night", True)) and self._auto_prof is not None:
            prof = self._auto_prof
        else:
            prof = str(cfg.get("exposure_profile", "day"))
        ev = int(comp if comp is not None else cfg.get("exposure_comp", 0))
        with self._stats_lock:
            self._stats["active_exposure_profile"] = prof
        with self._ctrl_lock:
            q = self._q_ctrl
        if q is None:
            return
        try:
            ctrl = dai.CameraControl()
            ctrl.setAntiBandingMode(dai.CameraControl.AntiBandingMode.MAINS_50_HZ)
            eff_ev = max(-4, min(4, ev - 1 if prof == "night" else ev))
            ctrl.setAutoExposureEnable()
            ctrl.setAutoExposureCompensation(eff_ev)
            try:
                ctrl.setSharpness(2)
            except Exception:
                pass
            try:
                ctrl.setLumaDenoise(1)
            except Exception:
                pass
            try:
                ctrl.setChromaDenoise(2)
            except Exception:
                pass
            limit_us = int(cfg.get("lpr_shutter_limit_us", 8000))
            if limit_us > 0:
                eff_limit = limit_us if prof == "day" else min(16000, max(limit_us * 2, 12000))
                try:
                    limit_fn = getattr(ctrl, "setAutoExposureLimit", None)
                    if callable(limit_fn):
                        limit_fn(eff_limit)
                except Exception:
                    pass
            q.send(ctrl)
        except Exception:
            pass

    def _supervisor_loop(self) -> None:
        restarts = 0
        while not self._stop_evt.is_set():
            self._reload_evt.clear()
            cfg = self.config_store.get()
            mode = str(cfg.get("mode", "1080p_osd"))
            fps = int(cfg.get("fps", 20))
            bitrate_kbps = int(cfg.get("bitrate_kbps", 6000))
            if self._thermal_throttled:
                if mode.endswith("_pure"):
                    # Keep pure VPU modes free of host OSD round-trips so Protect stays clean and cools fast.
                    mode = "1080p_pure"
                    fps = 15
                    bitrate_kbps = 4000
                else:
                    mode = "720p_osd"
                    fps = 10
                    bitrate_kbps = 2500
            elif mode.endswith("_pure"):
                fps = max(15, min(30, fps))
            w, h = MODE_DIMS.get(mode, (1920, 1080))
            sub_bitrate_kbps = int(cfg.get("sub_bitrate_kbps", 500))
            rtsp_port = int(cfg.get("rtsp_port", 8554))

            with self._stats_lock:
                self._stats.update({
                    "mode": mode,
                    "width": w,
                    "height": h,
                    "target_fps": fps,
                    "thermal_throttled": self._thermal_throttled,
                    "streaming": False,
                })

            try:
                self._run_session(
                    mode,
                    w,
                    h,
                    fps,
                    bitrate_kbps,
                    sub_bitrate_kbps,
                    rtsp_port,
                    str(cfg.get("orientation", "normal")),
                )
            except Exception as exc:
                err_msg = str(exc)
                restarts += 1
                with self._stats_lock:
                    self._stats.update({
                        "streaming": False,
                        "restarts": restarts,
                        "last_error": err_msg,
                    })

            with self._ctrl_lock:
                self._q_ctrl = None

            if self._stop_evt.is_set():
                break
            if not self._reload_evt.is_set():
                time.sleep(2.5)

    def _run_session(
        self,
        mode: str,
        w: int,
        h: int,
        fps: int,
        bitrate_kbps: int,
        sub_bitrate_kbps: int,
        rtsp_port: int,
        orientation: str = "normal",
    ) -> None:
        osd_mode = mode.endswith("_osd")
        with self._frame_lock:
            self._frame_ring.clear()
        aligned_w = (w + 63) & ~63
        aligned_h = (h + 63) & ~63
        max_frame_bytes = aligned_w * aligned_h * 3 // 2

        pipeline = dai.Pipeline()
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_4_K)
        cam.setImageOrientation(
            dai.CameraImageOrientation.ROTATE_180_DEG
            if orientation == "rotate_180"
            else dai.CameraImageOrientation.NORMAL
        )
        cam.setVideoSize(w, h)
        cam.setFps(fps)
        cam.setIsp3aFps(5)
        vpool_fn = getattr(cam, "setVideoNumFramesPool", None)
        if callable(vpool_fn):
            vpool_fn(6)
        ppool_fn = getattr(cam, "setPreviewNumFramesPool", None)
        if callable(ppool_fn):
            ppool_fn(10)
        cam.setInterleaved(False)
        cam.setPreviewSize(640, 360)
        cam.setPreviewType(dai.ImgFrame.Type.NV12)
        cam.initialControl.setMisc("stride-align", 64)
        cam.initialControl.setMisc("scanline-align", 64)
        cam.initialControl.setAntiBandingMode(dai.CameraControl.AntiBandingMode.MAINS_50_HZ)

        xin_ctrl = pipeline.create(dai.node.XLinkIn)
        xin_ctrl.setStreamName("ctrl")
        xin_ctrl.out.link(cam.inputControl)

        # IMX412 on this hardware shares an FSYNC line with stereo OV9282 peers;
        # matching stock THE_800_P clocks IMX412 at full requested fps (THE_400_P halves it).
        mono_l = pipeline.create(dai.node.MonoCamera)
        mono_l.setBoardSocket(dai.CameraBoardSocket.CAM_B)
        mono_l.setResolution(dai.MonoCameraProperties.SensorResolution.THE_800_P)
        mono_l.setFps(fps)

        mono_r = pipeline.create(dai.node.MonoCamera)
        mono_r.setBoardSocket(dai.CameraBoardSocket.CAM_C)
        mono_r.setResolution(dai.MonoCameraProperties.SensorResolution.THE_800_P)
        mono_r.setFps(fps)

        enc_fps = fps

        enc_main = pipeline.create(dai.node.VideoEncoder)
        enc_main.setDefaultProfilePreset(enc_fps, dai.VideoEncoderProperties.Profile.H264_HIGH)
        enc_main.setRateControlMode(dai.VideoEncoderProperties.RateControlMode.VBR)
        enc_main.setBitrateKbps(bitrate_kbps)
        enc_main.setKeyframeFrequency(enc_fps * 2)
        enc_main.setNumBFrames(0)
        enc_main.setNumFramesPool(16)
        enc_main.input.setQueueSize(10)

        xout_main = pipeline.create(dai.node.XLinkOut)
        xout_main.setStreamName("h264")
        xout_main.input.setQueueSize(30)
        enc_main.bitstream.link(xout_main.input)

        if osd_mode:
            xout_raw = pipeline.create(dai.node.XLinkOut)
            xout_raw.setStreamName("raw")
            cam.video.link(xout_raw.input)

            xin_enc = pipeline.create(dai.node.XLinkIn)
            xin_enc.setStreamName("enc_in")
            xin_enc.setMaxDataSize(max_frame_bytes + 4096)
            xin_enc.setNumFrames(3)
            xin_enc.out.link(enc_main.input)
        else:
            cam.video.link(enc_main.input)
            xout_snap = pipeline.create(dai.node.XLinkOut)
            xout_snap.setStreamName("snap")
            xout_snap.input.setQueueSize(1)
            xout_snap.input.setBlocking(False)
            cam.preview.link(xout_snap.input)

        sub_fps = enc_fps
        enc_sub = pipeline.create(dai.node.VideoEncoder)
        enc_sub.setDefaultProfilePreset(sub_fps, dai.VideoEncoderProperties.Profile.H264_MAIN)
        enc_sub.setRateControlMode(dai.VideoEncoderProperties.RateControlMode.CBR)
        enc_sub.setBitrateKbps(sub_bitrate_kbps)
        enc_sub.setKeyframeFrequency(sub_fps * 2)
        enc_sub.setNumBFrames(0)
        enc_sub.input.setQueueSize(1)
        enc_sub.input.setBlocking(False)
        cam.preview.link(enc_sub.input)

        xout_sub = pipeline.create(dai.node.XLinkOut)
        xout_sub.setStreamName("sub")
        enc_sub.bitstream.link(xout_sub.input)

        cfg_now = self.config_store.get()
        ai_enabled = self.ai_engine is not None and bool(cfg_now.get("ai_enabled", True))
        model_path = str(cfg_now.get("ai_model_path", "/data/zoo_v2/privacy.blob"))
        ai_active = False
        ai_nn_size = 640
        if ai_enabled and os.path.isfile(model_path):
            meta = load_model_metadata(model_path)
            ai_nn_size = int(meta["input_size"])
            ai_conf = max(float(cfg_now.get("ai_confidence", meta["confidence_threshold"])), 0.15)
            manip_ai = pipeline.create(dai.node.ImageManip)
            manip_ai.initialConfig.setResizeThumbnail(ai_nn_size, ai_nn_size)
            manip_ai.initialConfig.setFrameType(dai.ImgFrame.Type.BGR888p)
            manip_ai.setMaxOutputFrameSize(ai_nn_size * ai_nn_size * 3)
            manip_ai.inputImage.setQueueSize(1)
            manip_ai.inputImage.setBlocking(False)
            cam.preview.link(manip_ai.inputImage)

            yolo = pipeline.create(dai.node.YoloDetectionNetwork)
            yolo.setBlobPath(model_path)
            yolo.input.setQueueSize(1)
            yolo.input.setBlocking(False)
            yolo.setNumInferenceThreads(1)
            yolo.setNumClasses(int(meta["num_classes"]))
            yolo.setCoordinateSize(int(meta["coord_size"]))
            yolo.setConfidenceThreshold(ai_conf)
            yolo.setIouThreshold(float(meta["iou_threshold"]))
            yolo.setNumNCEPerInferenceThread(int(meta["vpu_shaves"]))
            manip_ai.out.link(yolo.input)

            xout_ai = pipeline.create(dai.node.XLinkOut)
            xout_ai.setStreamName("ai_det")
            yolo.out.link(xout_ai.input)
            ai_active = True
            self.ai_engine.mark_pipeline_state(True, model_path=model_path, labels=meta["labels"])
        elif self.ai_engine is not None:
            reason = "" if not ai_enabled else f"model missing: {model_path}"
            self.ai_engine.mark_pipeline_state(False, model_path=model_path, error=reason)

        lpr_active = False
        lpr_rec: Optional[OnnxPlateRecognizer] = None
        lpr_enabled = ai_active and (not osd_mode) and bool(cfg_now.get("lpr_ocr_enabled", True))
        lpr_model_path = str(cfg_now.get("lpr_model_path", "/data/bee-onvif/lpr_ocr.onnx"))
        if lpr_enabled and os.path.isfile(lpr_model_path):
            lpr_rec = OnnxPlateRecognizer(lpr_model_path)
            if lpr_rec.loaded:
                xin_lpr_cfg = pipeline.create(dai.node.XLinkIn)
                xin_lpr_cfg.setStreamName("lpr_cfg")

                manip_lpr = pipeline.create(dai.node.ImageManip)
                manip_lpr.setWaitForConfigInput(True)
                manip_lpr.setMaxOutputFrameSize(LPR_INPUT_W * LPR_INPUT_H * 3 + 4096)
                manip_lpr.setNumFramesPool(2)
                manip_lpr.inputImage.setQueueSize(1)
                manip_lpr.inputImage.setBlocking(False)
                manip_lpr.inputConfig.setQueueSize(4)
                manip_lpr.inputConfig.setBlocking(False)
                cam.video.link(manip_lpr.inputImage)
                xin_lpr_cfg.out.link(manip_lpr.inputConfig)

                xout_lpr_crop = pipeline.create(dai.node.XLinkOut)
                xout_lpr_crop.setStreamName("lpr_crop")
                manip_lpr.out.link(xout_lpr_crop.input)
                lpr_active = True
                self.ai_engine.mark_lpr_state(True, model_path=lpr_model_path)
            else:
                self.ai_engine.mark_lpr_state(False, model_path=lpr_model_path, error=lpr_rec.error)
        elif self.ai_engine is not None:
            lpr_reason = "" if not lpr_enabled else f"LPR model missing: {lpr_model_path}"
            self.ai_engine.mark_lpr_state(False, model_path=lpr_model_path, error=lpr_reason)

        main_pipe = _FfmpegRtspPipe(f"rtsp://127.0.0.1:{rtsp_port}/main", enc_fps)
        sub_pipe = _FfmpegRtspPipe(f"rtsp://127.0.0.1:{rtsp_port}/sub", sub_fps)

        session_stop = threading.Event()
        enc_q: "queue.Queue[Tuple[np.ndarray, int, int, Any]]" = queue.Queue(maxsize=1)
        snap_q: "queue.Queue[Tuple[np.ndarray, int, int]]" = queue.Queue(maxsize=1)

        def snapshot_worker() -> None:
            while not session_stop.is_set() and not self._stop_evt.is_set() and not self._reload_evt.is_set():
                try:
                    snap_arr, sw_w, sw_h = snap_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    bgr = cv2.cvtColor(snap_arr, cv2.COLOR_YUV2BGR_NV12)[:sw_h, :sw_w]
                    _write_snapshot_atomic(bgr)
                except Exception:
                    pass

        t_snap_bg = threading.Thread(target=snapshot_worker, daemon=True)
        t_snap_bg.start()

        try:
            with dai.Device(pipeline) as device:
                with self._ctrl_lock:
                    self._q_ctrl = device.getInputQueue(name="ctrl", maxSize=4, blocking=False)
                self.apply_exposure()

                q_h264 = device.getOutputQueue(name="h264", maxSize=30, blocking=False)
                q_sub = device.getOutputQueue(name="sub", maxSize=16, blocking=False)
                q_ai = device.getOutputQueue(name="ai_det", maxSize=4, blocking=False) if ai_active else None
                q_lpr_cfg = device.getInputQueue(name="lpr_cfg", maxSize=4, blocking=False) if lpr_active else None
                q_lpr_crop = device.getOutputQueue(name="lpr_crop", maxSize=4, blocking=False) if lpr_active else None

                threads = [t_snap_bg]
                lpr_q: "queue.Queue[Tuple[int, bytes]]" = queue.Queue(maxsize=2)
                pending_lpr: "deque[Tuple[int, float]]" = deque(maxlen=8)
                last_lpr_send = 0.0
                if lpr_active and lpr_rec is not None and self.ai_engine is not None:
                    ai_ref = self.ai_engine

                    def lpr_worker() -> None:
                        while not session_stop.is_set() and not self._stop_evt.is_set() and not self._reload_evt.is_set():
                            try:
                                tid_job, crop_raw = lpr_q.get(timeout=0.5)
                            except queue.Empty:
                                continue
                            try:
                                plate, conf = lpr_rec.recognize_bgr_planar(crop_raw)
                                if plate:
                                    ai_ref.record_plate_read(tid_job, plate, conf)
                            except Exception:
                                pass

                    t_lpr_bg = threading.Thread(target=lpr_worker, daemon=True)
                    t_lpr_bg.start()
                    threads.append(t_lpr_bg)
                if osd_mode:
                    q_raw = device.getOutputQueue(name="raw", maxSize=2, blocking=False)
                    q_enc_in = device.getInputQueue(name="enc_in", maxSize=2, blocking=False)

                    def raw_reader() -> None:
                        geom: Optional[Tuple[int, int]] = None
                        last_snap = 0.0
                        while not session_stop.is_set() and not self._stop_evt.is_set() and not self._reload_evt.is_set():
                            pkt = q_raw.tryGet()
                            if pkt is None:
                                time.sleep(0.002)
                                continue
                            raw_data = pkt.getData()
                            if geom is None:
                                geom = _detect_nv12_geometry(len(raw_data), w, h)
                            sw, sh = geom
                            view = raw_data.reshape((sh * 3 // 2, sw))
                            arr = view if view.flags.writeable else view.copy()
                            cfg_now = self.config_store.get()
                            patch = self.osd_engine.get_patch(w, h, cfg_now)
                            stamp_nv12(arr, sh, patch)

                            now_t = time.monotonic()
                            if now_t - last_snap >= 3.0 and snap_q.empty():
                                last_snap = now_t
                                try:
                                    snap_q.put_nowait((arr.copy(), w, h))
                                except queue.Full:
                                    pass

                            item = (arr.ravel(), pkt.getWidth(), pkt.getHeight(), pkt.getTimestamp())
                            if enc_q.full():
                                try:
                                    enc_q.get_nowait()
                                except queue.Empty:
                                    pass
                            try:
                                enc_q.put_nowait(item)
                            except queue.Full:
                                pass

                    def enc_sender() -> None:
                        while not session_stop.is_set() and not self._stop_evt.is_set() and not self._reload_evt.is_set():
                            try:
                                flat, pw, ph, ts = enc_q.get(timeout=0.1)
                            except queue.Empty:
                                continue
                            f_out = dai.ImgFrame()
                            f_out.setType(dai.ImgFrame.Type.NV12)
                            f_out.setWidth(pw)
                            f_out.setHeight(ph)
                            f_out.setTimestamp(ts)
                            f_out.setData(flat)
                            q_enc_in.send(f_out)

                    t1 = threading.Thread(target=raw_reader, daemon=True)
                    t2 = threading.Thread(target=enc_sender, daemon=True)
                    t1.start()
                    t2.start()
                    threads.extend([t1, t2])
                else:
                    q_snap = device.getOutputQueue(name="snap", maxSize=2, blocking=False)

                    def snap_reader() -> None:
                        session_start_t = time.monotonic()
                        last_ring = 0.0
                        last_snap = 0.0
                        logged_err = False
                        while not session_stop.is_set() and not self._stop_evt.is_set() and not self._reload_evt.is_set():
                            pkt = q_snap.tryGet()
                            if pkt is None:
                                time.sleep(0.03)
                                continue
                            now_t = time.monotonic()
                            if (now_t - session_start_t) < 1.5:
                                continue
                            need_ring = (now_t - last_ring) >= 0.20
                            need_snap = (now_t - last_snap) >= 2.0 and snap_q.empty()
                            if not need_ring and not need_snap:
                                continue
                            try:
                                raw_data = pkt.getData()
                                sw, sh = _detect_nv12_geometry(len(raw_data), 640, 360)
                                arr = raw_data.reshape((sh * 3 // 2, sw)).copy()
                                if need_ring:
                                    with self._frame_lock:
                                        self._frame_ring.append((now_t, arr, 640, 360))
                                    last_ring = now_t
                                if need_snap:
                                    last_snap = now_t
                                    snap_q.put_nowait((arr, 640, 360))
                            except Exception as exc:
                                if not logged_err:
                                    logged_err = True
                                    print(f"[streamer] snap_reader error: {exc}", flush=True)

                    t_s = threading.Thread(target=snap_reader, daemon=True)
                    t_s.start()
                    threads.append(t_s)

                last_frame_ts = time.monotonic()
                win_start = last_frame_ts
                win_frames = 0
                win_sub_frames = 0
                win_bytes = 0

                while not self._stop_evt.is_set() and not self._reload_evt.is_set():
                    got = False
                    while True:
                        pkt = q_h264.tryGet()
                        if pkt is None:
                            break
                        got = True
                        data = bytes(pkt.getData())
                        main_pipe.write(data)
                        win_frames += 1
                        win_bytes += len(data)
                        last_frame_ts = time.monotonic()

                    while True:
                        spkt = q_sub.tryGet()
                        if spkt is None:
                            break
                        got = True
                        sub_pipe.write(bytes(spkt.getData()))
                        win_sub_frames += 1

                    if q_ai is not None and self.ai_engine is not None:
                        latest_tracks = None
                        while True:
                            apkt = q_ai.tryGet()
                            if apkt is None:
                                break
                            latest_tracks = self.ai_engine.ingest(
                                list(apkt.detections), src_w=640, src_h=360, nn_size=ai_nn_size
                            )
                        now_lpr = time.monotonic()
                        while pending_lpr and (now_lpr - pending_lpr[0][1]) > 1.5:
                            pending_lpr.popleft()
                        if (
                            lpr_active
                            and q_lpr_cfg is not None
                            and latest_tracks
                            and (now_lpr - last_lpr_send) >= 0.30
                            and len(pending_lpr) < 2
                        ):
                            candidates = [
                                t for t in latest_tracks
                                if t.get("protect_class") == "licensePlate"
                                and (float(t["bbox"][2]) - float(t["bbox"][0])) >= 0.015
                                and self.ai_engine.needs_lpr_read(int(t["track_id"]), now_ts=now_lpr)
                            ]
                            if candidates:
                                best = max(candidates, key=lambda x: float(x.get("confidence", 0.0)))
                                best_tid = int(best["track_id"])
                                cx1, cy1, cx2, cy2 = pad_plate_crop_rect(best["bbox"])
                                lpr_cfg = dai.ImageManipConfig()
                                lpr_cfg.setCropRect(cx1, cy1, cx2, cy2)
                                lpr_cfg.setResize(LPR_INPUT_W, LPR_INPUT_H)
                                lpr_cfg.setFrameType(dai.ImgFrame.Type.BGR888p)
                                q_lpr_cfg.send(lpr_cfg)
                                pending_lpr.append((best_tid, now_lpr))
                                last_lpr_send = now_lpr

                    if lpr_active and q_lpr_crop is not None:
                        while True:
                            cpkt = q_lpr_crop.tryGet()
                            if cpkt is None:
                                break
                            if not pending_lpr:
                                continue
                            tid_done, _ = pending_lpr.popleft()
                            try:
                                lpr_q.put_nowait((tid_done, bytes(cpkt.getData())))
                            except queue.Full:
                                pass

                    now_t = time.monotonic()
                    self._check_auto_exposure(now_t)
                    if self._check_thermal_guard(now_t):
                        self._reload_evt.set()
                        break

                    if now_t - win_start >= 2.0:
                        dt = now_t - win_start
                        with self._stats_lock:
                            self._stats.update({
                                "streaming": win_frames > 0,
                                "actual_fps": round(win_frames / dt, 2),
                                "sub_fps": round(win_sub_frames / dt, 2),
                                "bitrate_mbps": round((win_bytes * 8) / (dt * 1e6), 2),
                                "last_error": "",
                            })
                        win_start = now_t
                        win_frames = 0
                        win_sub_frames = 0
                        win_bytes = 0

                    if now_t - last_frame_ts > 15.0:
                        raise RuntimeError("DepthAI H.264 stream stalled >15s")

                    if not got:
                        time.sleep(0.005)

                session_stop.set()
                for t in threads:
                    t.join(timeout=1.0)
        finally:
            session_stop.set()
            if self.ai_engine is not None:
                self.ai_engine.mark_pipeline_state(False)
                self.ai_engine.mark_lpr_state(False)
            main_pipe.close()
            sub_pipe.close()
