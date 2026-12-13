#!/usr/bin/env python3
"""Zero-transcode extendedFlv RTSP -> Protect ingest relay for Bee AI Port.

Architectural Context:
    When UniFi Protect pairs an ONVIF camera to an AI Port (`0xa5f5`), Protect
    instructs the AI Port via `ChangeVideoSettings` to push live/recording video
    channels (`video1` High, `video2` Medium, `video3` Low) directly into Protect's
    EvoStream `extendedFlv` TCP/TLS ingest endpoints (`:7550`/`:7551`) rather than
    pulling RTSP from the camera directly.

    Wire framing, AMF0 `onClockSync`, single-SPS/PPS sequence canonicalization,
    and SEI/AUD NAL filtering adapted from `seeARMS/keystone` (Apache-2.0) and
    `Olli0103/unifi-protect-local-ai` (Apache-2.0).

Purpose:
    - Demuxes local MediaMTX H.264 RTSP streams (`/main` and `/sub`) into FLV v1
      via `/usr/bin/ffmpeg -c:v copy` (zero video transcoding on ARM64 CPU).
    - Converts standard FLV tags into Protect `extendedFlv` packets with 16-byte
      90 kHz video / 1 kHz script trailers and periodic `onClockSync` AMF0 tags.
    - Fans out cached sequence headers, `onMetaData` `streamName`, and the latest
      IDR GOP to each active channel sink so mid-stream Protect live view and
      recording joins open immediately without disrupting existing channels.

Constraints / Trade-offs:
    - Uses Python 3.8 stdlib threads + blocking sockets (no `aiohttp` or `asyncio`
      pip dependencies).
    - Bounded per-sink write timeout and independent per-sink backoff isolate a
      stalledProtect ingest socket from affecting sibling channels.
"""

import re
import socket
import ssl
import struct
import subprocess
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

FLV_AUDIO = 0x08
FLV_VIDEO = 0x09
FLV_SCRIPT = 0x12
FLV_SCRIPT_CLOCKRATE = 1000
FLV_VIDEO_CLOCKRATE = 90000
FLV_AVC_CODEC_TAG = 7

STREAM_NAME_PLACEHOLDER = "__BEE_STREAM__"
MAX_GOP_CACHE_BYTES = 4 * 1024 * 1024

_EXTENDED_TRAILER = struct.Struct(">IIq")
_STRIPPED_AVC_NAL_TYPES = frozenset((6, 9))  # SEI and AUD
_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/@:\s]+:)[^/@\s]+(@)")


def _redact_text(text: str) -> str:
    return _CRED_RE.sub(r"\1***\2", str(text or ""))


def _amf0_key(name: str) -> bytes:
    raw = name.encode("utf-8")
    return struct.pack(">H", len(raw)) + raw


def _amf0_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return b"\x02" + struct.pack(">H", len(raw)) + raw


def _amf0_number(value: float) -> bytes:
    return b"\x00" + struct.pack(">d", float(value))


def encode_amf0_object(mapping: Dict[str, Any]) -> bytes:
    """Encode a flat dict of strings and numbers as an AMF0 Object (`0x03 ... 0x000009`)."""
    parts: List[bytes] = [b"\x03"]
    for key, val in mapping.items():
        parts.append(_amf0_key(str(key)))
        if isinstance(val, str):
            parts.append(_amf0_string(val))
        else:
            parts.append(_amf0_number(float(val)))
    parts.append(b"\x00\x00\x09")
    return b"".join(parts)


def build_extended_trailer(dts: int, clockrate: int = FLV_SCRIPT_CLOCKRATE, cts: int = 0) -> bytes:
    """Build Protect `extendedFlv` 16-byte tag trailer `(clockrate, cts, dts)`."""
    return _EXTENDED_TRAILER.pack(int(clockrate), int(cts), max(0, int(dts)))


def build_flv_tag(
    tag_type: int,
    payload: bytes,
    timestamp_ms: int,
    extended: bool = True,
    clockrate: Optional[int] = None,
    dts: Optional[int] = None,
) -> bytes:
    """Wrap an FLV tag body into a standard or Protect `extendedFlv` wire packet."""
    ts_val = max(0, int(timestamp_ms))
    ts = ts_val & 0xFFFFFFFF
    size = len(payload)
    header = bytes([
        tag_type & 0xFF,
        (size >> 16) & 0xFF,
        (size >> 8) & 0xFF,
        size & 0xFF,
        (ts >> 16) & 0xFF,
        (ts >> 8) & 0xFF,
        ts & 0xFF,
        (ts >> 24) & 0xFF,
        0,
        0,
        0,
    ])
    prev_size = struct.pack(">I", 11 + size)
    if extended:
        if clockrate is None:
            clockrate = FLV_VIDEO_CLOCKRATE if tag_type == FLV_VIDEO else FLV_SCRIPT_CLOCKRATE
        if dts is None:
            dts = ts_val * clockrate // FLV_SCRIPT_CLOCKRATE
        return header + payload + prev_size + build_extended_trailer(dts, clockrate=clockrate)
    return header + payload + prev_size


def build_clock_sync_tag(stream_clock_ms: int, wall_clock_ms: int) -> bytes:
    """Build Protect EvoStream `onClockSync` AMF0 script data tag."""
    payload = _amf0_string("onClockSync") + encode_amf0_object({
        "streamClock": float(stream_clock_ms),
        "streamClockBase": 0.0,
        "wallClock": float(wall_clock_ms),
    })
    return build_flv_tag(FLV_SCRIPT, payload, stream_clock_ms, extended=True, clockrate=FLV_SCRIPT_CLOCKRATE)


def rewrite_metadata_stream_name(data: bytes, stream_name: str) -> bytes:
    """Ensure `onMetaData` carries camelCase `streamName` matching `stream_name`."""
    encoded = stream_name.encode("utf-8")
    replacement = b"\x00\x0astreamName\x02" + struct.pack(">H", len(encoded)) + encoded
    for needle in (b"\x00\x0astreamname\x02", b"\x00\x0astreamName\x02"):
        idx = data.find(needle)
        if idx == -1:
            continue
        val_len_pos = idx + len(needle)
        if val_len_pos + 2 > len(data):
            continue
        old_len = struct.unpack(">H", data[val_len_pos:val_len_pos + 2])[0]
        end = val_len_pos + 2 + old_len
        if end <= len(data):
            return data[:idx] + replacement + data[end:]
    return _amf0_string("onMetaData") + encode_amf0_object({"streamName": stream_name})


def parse_flv_destination(destination: str) -> Tuple[str, int, bool]:
    """Parse Protect `ChangeVideoSettings` sink destination into `(host, port, encrypted)`."""
    parsed = urllib.parse.urlsplit(str(destination or ""))
    if parsed.scheme not in ("tcp", "tls") or not parsed.hostname or not parsed.port:
        raise ValueError(f"Unsupported FLV destination: {destination!r}")
    qs = urllib.parse.parse_qs(parsed.query)
    encrypted = parsed.scheme == "tls" or (qs.get("encrypted", ["false"])[0].lower() == "true")
    return parsed.hostname, int(parsed.port), encrypted


def normalize_avc_sequence_header(data: bytes) -> bytes:
    """Canonicalize FLV AVC sequence headers to 1 SPS + 1 PPS for Protect EvoStream."""
    if len(data) < 13 or data[0] != 0x17 or data[1] != 0x00 or data[5] != 0x01:
        return data
    pos = 10
    num_sps = data[pos] & 0x1F
    pos += 1
    if num_sps < 1:
        return data
    sps_list: List[bytes] = []
    for _ in range(num_sps):
        if pos + 2 > len(data):
            return data
        sps_len = (data[pos] << 8) | data[pos + 1]
        pos += 2
        if pos + sps_len > len(data):
            return data
        sps_list.append(data[pos:pos + sps_len])
        pos += sps_len
    if pos >= len(data):
        return data
    num_pps = data[pos]
    pos += 1
    if num_pps < 1:
        return data
    pps_list: List[bytes] = []
    for _ in range(num_pps):
        if pos + 2 > len(data):
            return data
        pps_len = (data[pos] << 8) | data[pos + 1]
        pos += 2
        if pos + pps_len > len(data):
            return data
        pps_list.append(data[pos:pos + pps_len])
        pos += pps_len
    if num_sps == 1 and num_pps == 1 and pos == len(data):
        return data
    sps0 = sps_list[0]
    pps0 = pps_list[0]
    return (
        data[:10]
        + b"\xe1"
        + struct.pack(">H", len(sps0))
        + sps0
        + b"\x01"
        + struct.pack(">H", len(pps0))
        + pps0
    )


def _avc_nal_units(data: bytes, pos: int, end: int, length_size: int) -> Iterator[Tuple[int, int, int]]:
    if end > len(data):
        raise ValueError("Truncated AVC NALU payload")
    while pos < end:
        header = pos + length_size
        if header >= end:
            raise ValueError("Truncated AVC NALU header")
        size = int.from_bytes(data[pos:header], "big")
        next_pos = header + size
        if not size or next_pos > end:
            raise ValueError("Invalid AVC NALU length")
        yield pos, next_pos, data[header] & 0x1F
        pos = next_pos


def strip_avc_aux_nalus(data: bytes, nal_length_size: int = 4) -> Optional[bytes]:
    """Strip SEI (6) and AUD (9) NALUs from an FLV AVC NALU payload; return None if empty."""
    if (
        len(data) < 5
        or (data[0] & 0x0F) != FLV_AVC_CODEC_TAG
        or data[1] != 0x01
        or nal_length_size not in (1, 2, 3, 4)
    ):
        return data

    keep_from = 5
    kept: Optional[List[bytes]] = None
    try:
        for pos, nal_end, kind in _avc_nal_units(data, 5, len(data), nal_length_size):
            if kind in _STRIPPED_AVC_NAL_TYPES:
                if kept is None:
                    kept = []
                if keep_from < pos:
                    kept.append(data[keep_from:pos])
                keep_from = nal_end
    except ValueError:
        return data

    if kept is None:
        return data
    if keep_from < len(data):
        kept.append(data[keep_from:])
    return data[:5] + b"".join(kept) if kept else None


def _update_gop_cache(
    tags: List[Tuple[int, bytes]],
    total_bytes: int,
    ts_ms: int,
    wire: bytes,
    is_keyframe: bool,
) -> Tuple[List[Tuple[int, bytes]], int]:
    if is_keyframe:
        return [(ts_ms, wire)], len(wire)
    if not tags:
        return tags, total_bytes
    if total_bytes + len(wire) <= MAX_GOP_CACHE_BYTES:
        tags.append((ts_ms, wire))
        return tags, total_bytes + len(wire)
    return [], 0


def _read_exact(stream: Any, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF reading FLV stream")
        buf.extend(chunk)
    return bytes(buf)


class _SinkState:
    """Connection and health tracking for one Protect FLV ingest channel."""

    def __init__(self, channel: str, destination: str, stream_name: str) -> None:
        self.channel = channel
        self.destination = destination
        self.stream_name = stream_name
        self.sock: Optional[socket.socket] = None
        self.initialized = False
        self.last_sync_mono = 0.0
        self.bytes_sent = 0
        self.next_connect_mono = 0.0
        self.backoff = 0.5


class FlvStreamRelay:
    """Zero-transcode RTSP -> multi-channel Protect `extendedFlv` relay."""

    def __init__(
        self,
        device_id: str,
        rtsp_url: str,
        cert_path: str,
        key_path: str,
        clock_offset_fn: Callable[[], int],
        ffmpeg_path: str = "/usr/bin/ffmpeg",
        label: str = "main",
    ) -> None:
        self.device_id = str(device_id).strip().upper()
        self.rtsp_url = str(rtsp_url)
        self.cert_path = cert_path
        self.key_path = key_path
        self._clock_offset_fn = clock_offset_fn
        self.ffmpeg_path = ffmpeg_path
        self.label = label

        self._lock = threading.Lock()
        self._sinks: Dict[str, _SinkState] = {}
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None

        self.running = False
        self.bytes_sent = 0
        self.last_stream_clock_ms = 0
        self.last_wall_clock_ms = 0
        self.last_error = ""
        self._last_stderr = ""

    def set_channel(self, channel: str, destination: str, stream_name: str) -> None:
        """Register or update a Protect FLV ingest sink for `channel` (`video1`/`video2`/`video3`)."""
        with self._lock:
            old = self._sinks.get(channel)
            if old is not None and old.destination == destination and old.stream_name == stream_name:
                return
            if old is not None:
                self._close_sink_sock_locked(old)
            self._sinks[channel] = _SinkState(channel, destination, stream_name)
            self._wake_evt.set()

    def remove_channel(self, channel: str) -> None:
        """Close and unregister a Protect FLV ingest sink."""
        with self._lock:
            old = self._sinks.pop(channel, None)
            if old is not None:
                self._close_sink_sock_locked(old)

    def active_channels(self) -> List[str]:
        """Return currently configured sink channel names."""
        with self._lock:
            return sorted(self._sinks.keys())

    def current_clocks(self) -> Tuple[int, int]:
        """Return synchronized `(wall_ms, stream_ms)` aligned with emitted `onClockSync` tags."""
        now_wall = int(time.time() * 1000) + int(self._clock_offset_fn())
        with self._lock:
            lw = self.last_wall_clock_ms
            ls = self.last_stream_clock_ms
        if lw > 0:
            ls += max(0, now_wall - lw)
        return now_wall, ls

    def get_status(self) -> Dict[str, Any]:
        """Return relay health, byte count, and connected sink list."""
        with self._lock:
            return {
                "label": self.label,
                "running": self.running,
                "bytes_sent": self.bytes_sent,
                "channels": sorted(self._sinks.keys()),
                "connected_sinks": [
                    ch for ch, s in sorted(self._sinks.items()) if s.initialized and s.sock is not None
                ],
                "last_error": self.last_error,
            }

    def start(self) -> None:
        """Start the relay background thread if not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._wake_evt.set()
                return
            self._stop_evt.clear()
            self._wake_evt.clear()
            th = threading.Thread(
                target=self._run_loop,
                name=f"bee-flv-{self.label}-{self.device_id}",
                daemon=True,
            )
            self._thread = th
            th.start()

    def stop(self) -> None:
        """Stop `ffmpeg`, close all FLV ingest sockets, and join the worker thread."""
        self._stop_evt.set()
        self._wake_evt.set()
        self._terminate_proc()
        self._reset_all_sinks()
        th = self._thread
        if th is not None:
            th.join(timeout=4.0)
            self._thread = None
        self.running = False

    def _terminate_proc(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.5)
            except Exception:
                pass

    @staticmethod
    def _close_sink_sock_locked(sink: _SinkState) -> None:
        sock = sink.sock
        sink.sock = None
        sink.initialized = False
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _reset_all_sinks(self) -> None:
        with self._lock:
            for sink in self._sinks.values():
                self._close_sink_sock_locked(sink)

    def _drop_sink(self, sink: _SinkState, reason: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._close_sink_sock_locked(sink)
            wait = sink.backoff
            sink.next_connect_mono = now + wait
            sink.backoff = min(15.0, wait * 2.0)
            self.last_error = _redact_text(reason)
        print(
            f"[aiport-flv] sink {self.device_id}[{sink.channel}] dropped ({self.last_error}); "
            f"retrying in {wait:.1f}s",
            flush=True,
        )

    def _connect_sink(self, sink: _SinkState) -> bool:
        try:
            host, port, encrypted = parse_flv_destination(sink.destination)
            raw_sock = socket.create_connection((host, port), timeout=5.0)
            raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if encrypted:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                ctx.load_cert_chain(self.cert_path, self.key_path)
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
            else:
                sock = raw_sock
            sock.settimeout(4.0)
            with self._lock:
                # Sink could have been replaced/removed while dialing.
                if self._sinks.get(sink.channel) is not sink or self._stop_evt.is_set():
                    try:
                        sock.close()
                    except OSError:
                        pass
                    return False
                sink.sock = sock
                sink.initialized = False
                sink.backoff = 0.5
            return True
        except Exception as exc:
            self._drop_sink(sink, f"{type(exc).__name__}: {exc}")
            return False

    def _write_to_sink(self, sink: _SinkState, data: bytes) -> bool:
        with self._lock:
            sock = sink.sock
        if sock is None:
            return False
        try:
            sock.sendall(data)
            with self._lock:
                sink.bytes_sent += len(data)
                self.bytes_sent += len(data)
            return True
        except Exception as exc:
            self._drop_sink(sink, f"{type(exc).__name__}: {exc}")
            return False

    def _bootstrap_sink(
        self,
        sink: _SinkState,
        ext_head: bytes,
        cached_metadata: Optional[bytes],
        cached_avc_seq: bytes,
        gop_tags: List[Tuple[int, bytes]],
        ts_ms: int,
        now_mono: float,
    ) -> bool:
        bootstrap_ts = gop_tags[0][0] if gop_tags else ts_ms
        wall_ms = int(time.time() * 1000) + int(self._clock_offset_fn())
        bootstrap_wall_ms = max(0, wall_ms - max(0, ts_ms - bootstrap_ts))

        meta_data = (
            rewrite_metadata_stream_name(cached_metadata, sink.stream_name)
            if cached_metadata is not None
            else _amf0_string("onMetaData") + encode_amf0_object({"streamName": sink.stream_name})
        )
        chunks: List[bytes] = [
            ext_head,
            build_flv_tag(FLV_SCRIPT, meta_data, bootstrap_ts),
            build_flv_tag(FLV_VIDEO, cached_avc_seq, bootstrap_ts),
            build_clock_sync_tag(bootstrap_ts, bootstrap_wall_ms),
        ]
        for _, tag_wire in gop_tags:
            chunks.append(tag_wire)

        if not self._write_to_sink(sink, b"".join(chunks)):
            return False
        with self._lock:
            sink.initialized = True
            sink.last_sync_mono = now_mono
            self.last_error = ""
        host, port, encrypted = parse_flv_destination(sink.destination)
        print(
            f"[aiport-flv] active {self.device_id}[{sink.channel}] ({self.label}) -> "
            f"{host}:{port} (streamName={sink.stream_name}, encrypted={encrypted})",
            flush=True,
        )
        return True

    def _drain_stderr(self, stderr_pipe: Any) -> None:
        try:
            for raw in iter(stderr_pipe.readline, b""):
                text = _redact_text(raw.decode("utf-8", errors="replace").strip())
                if text:
                    self._last_stderr = text[:240]
        except Exception:
            pass

    def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stop_evt.is_set():
            if not self.active_channels():
                self.running = False
                self._wake_evt.wait(timeout=0.5)
                self._wake_evt.clear()
                backoff = 1.0
                continue

            started_mono = time.monotonic()
            try:
                self._stream_once()
                if (time.monotonic() - started_mono) >= 15.0:
                    backoff = 1.0
            except Exception as exc:
                if self._stop_evt.is_set():
                    break
                err_detail = self._last_stderr or f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self.last_error = _redact_text(err_detail)
                print(
                    f"[aiport-flv] relay {self.device_id} ({self.label}) interrupted "
                    f"({self.last_error}); retrying in {backoff:.1f}s",
                    flush=True,
                )
            finally:
                self.running = False
                self._terminate_proc()
                with self._lock:
                    self._proc = None
                self._reset_all_sinks()

            if self._stop_evt.wait(backoff):
                break
            backoff = min(10.0, backoff * 2.0)

    def _stream_once(self) -> None:
        self._last_stderr = ""
        cmd = [
            self.ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "+genpts+nobuffer",
            "-rtsp_transport",
            "tcp",
            "-probesize",
            "1000000",
            "-analyzeduration",
            "2000000",
            "-i",
            self.rtsp_url,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-tag:v",
            str(FLV_AVC_CODEC_TAG),
            "-an",
            "-f",
            "flv",
            "-flvflags",
            "no_duration_filesize",
            "-metadata",
            f"streamName={STREAM_NAME_PLACEHOLDER}",
            "pipe:1",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        with self._lock:
            self._proc = proc
        if proc.stderr is not None:
            threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True).start()
        assert proc.stdout is not None

        flv_head = _read_exact(proc.stdout, 13)
        if not flv_head.startswith(b"FLV"):
            raise RuntimeError(f"FFmpeg did not emit FLV header: {flv_head[:4]!r}")
        # Set Protect extendedFormat bit (0x02) in FLV flags byte.
        ext_head = bytes([flv_head[0], flv_head[1], flv_head[2], flv_head[3], (flv_head[4] & 0x05) | 0x02]) + flv_head[5:]

        cached_metadata: Optional[bytes] = None
        cached_avc_seq: Optional[bytes] = None
        nal_length_size = 4
        gop_tags: List[Tuple[int, bytes]] = []
        gop_bytes = 0

        while not self._stop_evt.is_set() and self.active_channels():
            tag_hdr = _read_exact(proc.stdout, 11)
            tag_type = tag_hdr[0]
            data_size = (tag_hdr[1] << 16) | (tag_hdr[2] << 8) | tag_hdr[3]
            ts_ms = (tag_hdr[7] << 24) | (tag_hdr[4] << 16) | (tag_hdr[5] << 8) | tag_hdr[6]
            body_and_prev = _read_exact(proc.stdout, data_size + 4)
            data = body_and_prev[:-4]

            if tag_type == FLV_SCRIPT:
                cached_metadata = data
                with self._lock:
                    sinks = list(self._sinks.values())
                for sink in sinks:
                    if sink.initialized:
                        fixed = rewrite_metadata_stream_name(data, sink.stream_name)
                        self._write_to_sink(sink, build_flv_tag(FLV_SCRIPT, fixed, ts_ms))
                continue

            if tag_type == FLV_VIDEO and data_size >= 2 and data[0] == 0x17 and data[1] == 0x00:
                if data_size >= 10 and data[5] == 0x01:
                    nal_length_size = (data[9] & 0x03) + 1
                cached_avc_seq = normalize_avc_sequence_header(data)
                gop_tags = []
                gop_bytes = 0
                seq_wire = build_flv_tag(FLV_VIDEO, cached_avc_seq, ts_ms)
                with self._lock:
                    sinks = list(self._sinks.values())
                for sink in sinks:
                    if sink.initialized:
                        self._write_to_sink(sink, seq_wire)
                continue

            if tag_type != FLV_VIDEO:
                continue

            protect_data = strip_avc_aux_nalus(data, nal_length_size=nal_length_size)
            if protect_data is None:
                continue

            now_mono = time.monotonic()
            wall_ms = int(time.time() * 1000) + int(self._clock_offset_fn())
            with self._lock:
                self.last_stream_clock_ms = ts_ms
                self.last_wall_clock_ms = wall_ms
                sinks = list(self._sinks.values())

            is_keyframe = data_size >= 2 and data[0] == 0x17 and data[1] == 0x01
            protect_wire = (
                (tag_hdr + body_and_prev + build_extended_trailer(ts_ms * FLV_VIDEO_CLOCKRATE // 1000, clockrate=FLV_VIDEO_CLOCKRATE))
                if protect_data is data
                else build_flv_tag(FLV_VIDEO, protect_data, ts_ms)
            )
            gop_tags, gop_bytes = _update_gop_cache(
                gop_tags, gop_bytes, ts_ms, protect_wire, is_keyframe=is_keyframe
            )

            any_active = False
            for sink in sinks:
                if sink.sock is None:
                    if now_mono >= sink.next_connect_mono:
                        self._connect_sink(sink)
                    if sink.sock is None:
                        continue
                if not sink.initialized:
                    if cached_avc_seq is None or not gop_tags:
                        continue
                    if not self._bootstrap_sink(
                        sink,
                        ext_head=ext_head,
                        cached_metadata=cached_metadata,
                        cached_avc_seq=cached_avc_seq,
                        gop_tags=gop_tags[:-1],
                        ts_ms=ts_ms,
                        now_mono=now_mono,
                    ):
                        continue
                elif is_keyframe and (now_mono - sink.last_sync_mono) >= 2.0:
                    sync_wire = build_clock_sync_tag(ts_ms, wall_ms)
                    if not self._write_to_sink(sink, sync_wire):
                        continue
                    with self._lock:
                        sink.last_sync_mono = now_mono

                if self._write_to_sink(sink, protect_wire):
                    any_active = True

            self.running = any_active and bool(sinks)
