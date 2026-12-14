#!/usr/bin/env python3
"""Native UniFi Protect AI Port X (0xa5f5) emulator for Hivemapper Bee.

Architectural Context:
    Runs inside the `bee-onvif` daemon on the Hivemapper Bee (`OAK-SOM-Pro-S3`
    Yocto Linux, Python 3.8.13) alongside the ONVIF server (:80/:8080), RTSP
    server (:8554), and Myriad X `AiEngine`. Emulates a standalone Ubiquiti
    `UP AI PORT X` (`sysid: 0xa5f5`) so UniFi Protect 7.4+ can adopt this unit
    natively and pair the Bee's ONVIF camera stream with on-device smart
    detections (`person`, `vehicle`, `licensePlate`, `face`).

    Protocol semantics adapted from `seeARMS/keystone` (Apache-2.0) and
    `Olli0103/unifi-protect-local-ai` (Apache-2.0).

Purpose:
    - Responds to Ubiquiti v1 UDP discovery (:10001 / multicast 233.89.188.1)
      advertising a deterministic Ubiquiti-OUI MAC distinct from the Bee NIC.
    - Hosts an HTTPS management server (:443) for Protect login/adoption
      (`/api/1.2/status`, `/api/1.2/login`, `/api/1.2/manage`).
    - Maintains an mTLS RFC-6455 WebSocket (`wss://<controller>:7442/camera/1.0/ws`,
      subprotocol `secure_transfer`) speaking UCP4 RPCs (`ubnt_avclient_hello`,
      `ubnt_avclient_paramAgreement`, `OnvifStreamControl`, `ChangeVideoSettings`,
      `ChangeSmartDetectSettings`, `GetSystemStats`, `GetRequest`, `factoryReset`).
    - Streams real-time `EventSmartDetect` (`enter`, `moving`, `leave`) payloads
      from the on-VPU `AiEngine` tracker to paired camera channels.

Design Decisions:
    - Zero external pip dependencies: uses Python 3.8 stdlib (`socket`, `ssl`,
      `http.server`, `struct`, `zlib`, `hashlib`, `hmac`, `threading`) plus
      `/usr/bin/openssl` for self-signed X.509 certificate creation because the
      Bee image has neither `aiohttp` nor `websockets`.
    - Pure-Python RFC-6455 framing + masking runs over TLS 1.2+ with client auth
      certificate presentation required by Protect `7442`.
    - Strict Ubiquiti OUI derivation from hardware MAC ensures Protect 7.4.118+
      OUI checks accept adoption without colliding with the Bee's camera MAC.

Constraints / Trade-offs:
    - Milestone 2B-1 handles discovery, HTTPS adoption, UCP4 handshake/RPCs,
      pairing state, and `EventSmartDetect` emission; `extendedFlv` media
      push (`ChangeVideoSettings` sink relay) is layered in Milestone 2B-2.
    - All collections and annotations use Python 3.8 `typing` generics only.
"""

import base64
try:
    import crypt
except ImportError:  # Removed in Python 3.13+; present on Bee Python 3.8.13.
    crypt = None  # type: ignore[assignment]
import datetime
import hashlib
import hmac
import io
import ipaddress
import json
import math
import os
import re
import secrets
import select
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zlib
from collections import OrderedDict
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from config_store import ConfigStore
from aiport_flv import FlvStreamRelay

AIPORT_MODEL = "UP AI PORT X"
AIPORT_SYSID = "0xa5f5"
AIPORT_FIRMWARE_VERSION = "5.0.0"
DISCOVERY_PORT = 10001
DISCOVERY_MCAST_GROUP = "233.89.188.1"

DEFAULT_STATE_PATH = "/data/bee-onvif/aiport_state.json"
DEFAULT_CERT_PATH = "/data/bee-onvif/aiport_cert.pem"
DEFAULT_KEY_PATH = "/data/bee-onvif/aiport_key.pem"
DEFAULT_SNAPSHOT_PATH = "/dev/shm/bee_latest_snapshot.jpg"

_HEADER_STRUCT = struct.Struct(">BBH")
_TLV_STRUCT = struct.Struct(">BH")
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# IEEE-registered Ubiquiti OUI prefixes accepted by UniFi Protect 7.4.118+
# for AI Port (0xa5f5) adoption; non-Ubiquiti MACs are closed with code 1006.
UBIQUITI_MAC_PREFIXES: FrozenSet[str] = frozenset({
    "00156D", "002722", "0418D6", "0CEA14", "18E829", "1C0B8B", "1C6A1B", "245A4C",
    "24A43C", "28704E", "2CE5BD", "44D9E7", "58D61F", "602232", "682E3C", "687251",
    "68D79A", "6C63F8", "70A741", "7483C2", "74ACB9", "74F92C", "74FA29", "784558",
    "788A20", "802AA8", "847848", "8C3066", "8CEDE1", "9041B2", "942A6F", "9C05D6",
    "A4F8FF", "A89C6C", "AC8BA9", "B4FBE4", "CC35D9", "D021F9", "D489C1", "D8B370",
    "D8C262", "DC9FDB", "E063DA", "E43883", "F09FC2", "F492BF", "F4E2C6", "FCECDA",
})
_UBIQUITI_MAC_PREFIX_LIST: Tuple[str, ...] = tuple(sorted(UBIQUITI_MAC_PREFIXES))

_SUPPORTED_SMART_TYPES: Tuple[str, ...] = ("person", "vehicle", "licensePlate", "face")
_SUPPORTED_TYPES_SET: FrozenSet[str] = frozenset(_SUPPORTED_SMART_TYPES)
_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@:\s]+):([^/@\s]+)@")


class WebSocketClosed(Exception):
    """Raised when the remote WebSocket peer sends a CLOSE frame or EOF."""

    def __init__(self, code: int = 1000, reason: str = "") -> None:
        self.code = code
        self.reason = reason
        super().__init__(f"WebSocket closed (code={code}, reason={reason!r})")


def normalize_mac(mac: str) -> str:
    """Return uppercase 12-hex unicast MAC without separators, or raise ValueError."""
    cleaned = mac.replace(":", "").replace("-", "").strip().upper()
    if len(cleaned) != 12 or any(c not in "0123456789ABCDEF" for c in cleaned):
        raise ValueError(f"Invalid MAC address: {mac!r}")
    if int(cleaned[:2], 16) & 1:
        raise ValueError(f"MAC address must be unicast: {mac!r}")
    return cleaned


def is_ubiquiti_mac(mac: str) -> bool:
    """Return True if `mac` (or its factory equivalent without local bit 0x02) is a Ubiquiti OUI."""
    try:
        normalized = normalize_mac(mac)
    except ValueError:
        return False
    if normalized[:6] in UBIQUITI_MAC_PREFIXES:
        return True
    factory_first = int(normalized[:2], 16) & ~0x02
    return f"{factory_first:02X}{normalized[2:6]}" in UBIQUITI_MAC_PREFIXES


def _read_hardware_mac() -> str:
    for path in ("/sys/class/net/wlp1s0f1/address", "/sys/class/net/wlan0/address"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if raw:
                return normalize_mac(raw)
        except Exception:
            continue
    return ""


def derive_aiport_mac(base_mac: str = "") -> str:
    """Derive a deterministic Ubiquiti-OUI MAC distinct from the Bee hardware NIC MAC."""
    seed_mac = ""
    if base_mac:
        seed_mac = normalize_mac(base_mac)
    else:
        seed_mac = _read_hardware_mac()
    if not seed_mac:
        seed_mac = normalize_mac("02" + secrets.token_bytes(5).hex())

    digest = hashlib.sha256(f"bee-aiport:{seed_mac}".encode("utf-8")).digest()
    oui = _UBIQUITI_MAC_PREFIX_LIST[digest[0] % len(_UBIQUITI_MAC_PREFIX_LIST)]
    candidate = oui + digest[1:4].hex().upper()
    if candidate == seed_mac:
        # XOR last octet deterministically so virtual AI Port MAC never matches NIC MAC.
        last = (int(candidate[-2:], 16) ^ 0x5A) & 0xFF
        candidate = candidate[:-2] + f"{last:02X}"
    return candidate


def redact_url(url: str) -> str:
    """Strip embedded `user:pass@` credentials from RTSP/HTTP URLs before logging or reporting."""
    return _CRED_RE.sub(r"\1***:***@", str(url or ""))


def build_multipart_jpeg(jpeg_bytes: bytes, filename: str = "snapshot.jpg") -> Tuple[bytes, str]:
    """Encode `jpeg_bytes` as `multipart/form-data` (`payload` field) for Protect `GetRequest`."""
    safe_name = os.path.basename(str(filename or "snapshot.jpg")).replace('"', "").replace("\r", "").replace("\n", "")
    if not safe_name:
        safe_name = "snapshot.jpg"
    boundary = f"----BeeAiPort{secrets.token_hex(12)}"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="payload"; filename="{safe_name}"\r\n'
        "Content-Type: image/jpeg\r\n"
        "\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + jpeg_bytes + tail, f"multipart/form-data; boundary={boundary}"


def parse_discovery_query(wire: bytes, mac: str) -> Optional[int]:
    """Return Ubiquiti discovery command (0 or 4) for valid v1 queries targeting us."""
    if len(wire) < 4 or len(wire) > 64:
        return None
    version, command, length = _HEADER_STRUCT.unpack_from(wire)
    if version != 1 or len(wire) != 4 + length:
        return None
    if command == 0 and length == 0:
        return 0
    if command == 4 and length == 6:
        try:
            mac_bytes = bytes.fromhex(normalize_mac(mac))
        except ValueError:
            return None
        if wire[4:] == mac_bytes:
            return 4
    return None


def build_discovery_response(
    mac: str,
    ip: str,
    hostname: str,
    adopted: bool,
    uptime: int = 0,
    command: int = 0,
    model: str = AIPORT_MODEL,
    sysid: str = AIPORT_SYSID,
    firmware_version: str = AIPORT_FIRMWARE_VERSION,
) -> bytes:
    """Encode a Ubiquiti v1 TLV discovery packet advertising `UP AI PORT X` (`0xa5f5`)."""
    mac_bytes = bytes.fromhex(normalize_mac(mac))
    ip_bytes = ipaddress.IPv4Address(ip).packed
    clamped_uptime = max(0, min(int(uptime), 0xFFFFFFFF))
    sysid_val = int(str(sysid), 16) & 0xFFFF

    fields: List[Tuple[int, bytes]] = [
        (0x02, mac_bytes + ip_bytes),  # IPINFO
        (0x2F, mac_bytes + ip_bytes),  # PRIMARY_ADDRESS required by Protect 7.4+
        (0x01, mac_bytes),
        (0x0A, struct.pack(">I", clamped_uptime)),
        (0x0B, str(hostname or "Bee-AI-Port").encode("utf-8")[:63]),
        (0x0C, str(model or AIPORT_MODEL).encode("utf-8")[:63]),
        (0x17, struct.pack(">I", int(not adopted))),
        (0x03, str(firmware_version or AIPORT_FIRMWARE_VERSION).encode("utf-8")[:127]),
        (0x10, struct.pack("<H", sysid_val)),
    ]
    payload = b"".join(_TLV_STRUCT.pack(tag, len(val)) + val for tag, val in fields)
    return _HEADER_STRUCT.pack(1, command, len(payload)) + payload


def _cert_matches_mac(cert_path: str, mac: str) -> bool:
    try:
        res = subprocess.run(
            ["/usr/bin/openssl", "x509", "-noout", "-subject", "-in", cert_path],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode != 0:
            return False
        return f"CN={mac.upper()}" in res.stdout.replace(" = ", "=")
    except Exception:
        return False


def ensure_device_certificate(
    cert_path: str,
    key_path: str,
    mac: str,
    advertise_ip: str = "",
) -> Tuple[str, str]:
    """Ensure a persistent RSA-2048 self-signed X.509 cert/key matching `mac` exists on disk."""
    norm_mac = normalize_mac(mac)
    if os.path.isfile(cert_path) and os.path.isfile(key_path) and _cert_matches_mac(cert_path, norm_mac):
        return cert_path, key_path

    cert_dir = os.path.dirname(os.path.abspath(cert_path))
    key_dir = os.path.dirname(os.path.abspath(key_path))
    os.makedirs(cert_dir, exist_ok=True)
    os.makedirs(key_dir, exist_ok=True)

    san_parts = [f"DNS:{norm_mac.lower()}.local"]
    try:
        ip_obj = ipaddress.IPv4Address(advertise_ip)
        if not (ip_obj.is_unspecified or ip_obj.is_multicast):
            san_parts.append(f"IP:{ip_obj}")
    except ValueError:
        pass

    cnf_text = (
        "[req]\n"
        "distinguished_name = req_dn\n"
        "x509_extensions = v3_ext\n"
        "prompt = no\n"
        "\n"
        "[req_dn]\n"
        f"CN = {norm_mac}\n"
        "\n"
        "[v3_ext]\n"
        "basicConstraints = critical,CA:FALSE\n"
        f"subjectAltName = {','.join(san_parts)}\n"
    )

    tmp_cnf = ""
    tmp_key = f"{key_path}.tmp.{os.getpid()}"
    tmp_cert = f"{cert_path}.tmp.{os.getpid()}"
    try:
        fd, tmp_cnf = tempfile.mkstemp(prefix="bee_aiport_ssl_", suffix=".cnf")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(cnf_text)

        res = subprocess.run(
            [
                "/usr/bin/openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-sha256",
                "-days",
                "3650",
                "-keyout",
                tmp_key,
                "-out",
                tmp_cert,
                "-config",
                tmp_cnf,
                "-extensions",
                "v3_ext",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            raise RuntimeError(f"openssl req failed: {(res.stderr or res.stdout).strip()[:300]}")

        os.chmod(tmp_key, 0o600)
        os.chmod(tmp_cert, 0o644)
        os.replace(tmp_key, key_path)
        os.replace(tmp_cert, cert_path)
        return cert_path, key_path
    finally:
        for leftover in (tmp_cnf, tmp_key, tmp_cert):
            if leftover and os.path.exists(leftover):
                try:
                    os.remove(leftover)
                except OSError:
                    pass


def _hash_password_pbkdf2(username: str, password: str) -> Dict[str, Any]:
    salt = secrets.token_hex(16)
    iters = 100000
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("ascii"), iters)
    return {
        "username": username,
        "scheme": "pbkdf2-sha256",
        "salt": salt,
        "iterations": iters,
        "digest": dk.hex(),
    }


def verify_credential(
    username: Optional[str],
    password: Optional[str],
    stored_cred: Optional[Dict[str, Any]],
    adopted: bool,
) -> bool:
    """Verify management HTTPS login credentials against default or rotated credential state."""
    if not isinstance(username, str) or not isinstance(password, str):
        return False
    if stored_cred and isinstance(stored_cred, dict):
        expected_user = str(stored_cred.get("username") or "")
        if not hmac.compare_digest(username, expected_user):
            return False
        scheme = str(stored_cred.get("scheme") or "")
        if scheme == "pbkdf2-sha256":
            salt = str(stored_cred.get("salt") or "")
            iters = int(stored_cred.get("iterations") or 100000)
            expected_hex = str(stored_cred.get("digest") or "")
            dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("ascii"), iters)
            return hmac.compare_digest(dk.hex(), expected_hex)
        if scheme == "sha512-crypt":
            crypt_hash = str(stored_cred.get("crypt_hash") or "")
            if crypt is None or not crypt_hash.startswith("$6$"):
                return False
            computed = crypt.crypt(password, crypt_hash)
            return bool(computed) and hmac.compare_digest(computed, crypt_hash)
        return False

    if not adopted:
        # Protect 7.4+ adopts AI Ports using factory ui/ui or ubnt/ui credentials.
        user_ok = hmac.compare_digest(username, "ubnt") or hmac.compare_digest(username, "ui")
        pass_ok = hmac.compare_digest(password, "ubnt") or hmac.compare_digest(password, "ui")
        return bool(user_ok and pass_ok)
    return False


class AiPortStateStore:
    """Thread-safe atomic JSON state persistence for AI Port identity and adoption."""

    def __init__(self, path: str = DEFAULT_STATE_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.state: Dict[str, Any] = {}
        self.load_or_init()

    def load_or_init(self) -> Dict[str, Any]:
        with self._lock:
            parent = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(parent, exist_ok=True)
            data: Dict[str, Any] = {}
            if os.path.isfile(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception:
                    data = {}

            changed = False
            mac_raw = str(data.get("mac") or "")
            if not mac_raw or not is_ubiquiti_mac(mac_raw):
                data["mac"] = derive_aiport_mac()
                changed = True
            else:
                data["mac"] = normalize_mac(mac_raw)

            if not data.get("device_id"):
                data["device_id"] = str(uuid.uuid4())
                changed = True
            if "adopted" not in data:
                data["adopted"] = False
                changed = True
            if not isinstance(data.get("management"), dict):
                data["management"] = {}
                changed = True
            if "credential" not in data:
                data["credential"] = None
                changed = True
            if "controller_fingerprint" not in data:
                data["controller_fingerprint"] = ""
                changed = True

            self.state = data
            if changed or not os.path.isfile(self.path):
                self._write_atomic_locked(data)
            return dict(self.state)

    def _write_atomic_locked(self, data: Dict[str, Any]) -> None:
        tmp_path = f"{self.path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self.path)

    def save(self) -> None:
        with self._lock:
            self._write_atomic_locked(self.state)

    def mutate(self, fn: Callable[[Dict[str, Any]], Any]) -> Any:
        """Apply `fn(state)` and atomically persist under the state store lock."""
        with self._lock:
            result = fn(self.state)
            self._write_atomic_locked(self.state)
            return result

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.state))


def encode_ws_frame(opcode: int, payload: bytes, mask: bool = True, fin: bool = True) -> bytes:
    """Encode a single RFC-6455 WebSocket frame with optional client masking."""
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00

    header = bytearray([b0])
    if length < 126:
        header.append(mask_bit | length)
    elif length <= 0xFFFF:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))

    if mask:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        return bytes(header) + masked
    return bytes(header) + payload


def decode_ws_frame(buf: bytes) -> Optional[Tuple[bool, int, bytes, bytes]]:
    """Decode one complete RFC-6455 frame from `buf`, returning `(fin, opcode, payload, rest)`."""
    if len(buf) < 2:
        return None
    b0, b1 = buf[0], buf[1]
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    offset = 2

    if length == 126:
        if len(buf) < offset + 2:
            return None
        (length,) = struct.unpack_from("!H", buf, offset)
        offset += 2
    elif length == 127:
        if len(buf) < offset + 8:
            return None
        (length,) = struct.unpack_from("!Q", buf, offset)
        offset += 8

    mask_key = b""
    if masked:
        if len(buf) < offset + 4:
            return None
        mask_key = buf[offset:offset + 4]
        offset += 4

    if len(buf) < offset + length:
        return None

    payload = buf[offset:offset + length]
    if masked:
        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload, buf[offset + length:]


class Rfc6455TlsClient:
    """Minimal blocking mTLS RFC-6455 WebSocket client built purely on Python 3.8 stdlib."""

    def __init__(
        self,
        host: str,
        port: int,
        path: str,
        headers: Dict[str, str],
        cert_path: str,
        key_path: str,
        timeout: float = 10.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.path = path
        self.headers = dict(headers)
        self.cert_path = cert_path
        self.key_path = key_path
        self.timeout = float(timeout)
        self._sock: Optional[ssl.SSLSocket] = None
        self._send_lock = threading.Lock()
        self._rx_buf = bytearray()
        self.protocol = ""
        self.closed = False

    def connect(self) -> None:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(self.cert_path, self.key_path)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        raw = socket.create_connection((self.host, self.port), timeout=self.timeout)
        tls_sock = ctx.wrap_socket(raw, server_hostname=self.host)
        tls_sock.settimeout(self.timeout)
        self._sock = tls_sock

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"
        lines = [
            f"GET {self.path} HTTP/1.1",
            f"Host: {host_hdr}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
            "Sec-WebSocket-Protocol: secure_transfer",
        ]
        for k, v in self.headers.items():
            lines.append(f"{k}: {v}")
        lines.extend(["", ""])
        tls_sock.sendall("\r\n".join(lines).encode("utf-8"))

        # Read until HTTP header terminator \r\n\r\n
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = tls_sock.recv(4096)
            if not chunk:
                raise ConnectionError("EOF during WebSocket HTTP upgrade")
            buf.extend(chunk)
            if len(buf) > 32768:
                raise ConnectionError("Oversized WebSocket HTTP response header")

        hdr_end = buf.index(b"\r\n\r\n")
        raw_hdr = bytes(buf[:hdr_end]).decode("iso-8859-1", errors="replace")
        self._rx_buf.extend(buf[hdr_end + 4:])

        hdr_lines = raw_hdr.split("\r\n")
        status_line = hdr_lines[0] if hdr_lines else ""
        if " 101 " not in status_line:
            raise ConnectionError(f"WebSocket upgrade rejected: {status_line}")

        resp_hdrs: Dict[str, str] = {}
        for line in hdr_lines[1:]:
            if ":" in line:
                hk, hv = line.split(":", 1)
                resp_hdrs[hk.strip().lower()] = hv.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if resp_hdrs.get("sec-websocket-accept", "") != expected_accept:
            raise ConnectionError("WebSocket upgrade failed Sec-WebSocket-Accept check")

        self.protocol = resp_hdrs.get("sec-websocket-protocol", "")
        self.closed = False

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_ping(self, data: bytes = b"ping") -> None:
        self._send_frame(0x9, data)

    def close(self, code: int = 1000) -> None:
        with self._send_lock:
            sock = self._sock
            if sock is None:
                self.closed = True
                return
            if not self.closed:
                try:
                    sock.settimeout(1.0)
                    sock.sendall(encode_ws_frame(0x8, struct.pack("!H", code), mask=True))
                except OSError:
                    pass
            self.closed = True
            self._sock = None
            try:
                sock.close()
            except OSError:
                pass

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        frame = encode_ws_frame(opcode, payload, mask=True)
        view = memoryview(frame)
        total = len(view)
        sent = 0
        deadline = time.monotonic() + 5.0
        with self._send_lock:
            if self.closed or self._sock is None:
                raise ConnectionError("WebSocket is closed")
            sock = self._sock
            sock.settimeout(5.0)
            while sent < total:
                try:
                    n = sock.send(view[sent:])
                    if n <= 0:
                        raise ConnectionError("WebSocket send returned 0 bytes")
                    sent += n
                except ssl.SSLWantReadError:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("Timed out writing WebSocket frame")
                    select.select([sock], [], [], min(rem, 0.25))
                except (ssl.SSLWantWriteError, BlockingIOError):
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("Timed out writing WebSocket frame")
                    select.select([], [sock], [], min(rem, 0.25))

    def _recv_exact_frame(self, timeout: float) -> Optional[Tuple[bool, int, bytes]]:
        sock = self._sock
        if sock is None or self.closed:
            raise WebSocketClosed(1006, "socket missing")
        deadline = time.monotonic() + max(0.05, float(timeout))

        while True:
            parsed = decode_ws_frame(bytes(self._rx_buf))
            if parsed is not None:
                fin, opcode, payload, rest = parsed
                self._rx_buf = bytearray(rest)
                return fin, opcode, payload

            with self._send_lock:
                sock = self._sock
                if sock is None or self.closed:
                    raise WebSocketClosed(1006, "socket missing")
                pending = sock.pending()

            if pending <= 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                readable, _, _ = select.select([sock], [], [], min(rem, 0.25))
                if not readable:
                    if time.monotonic() >= deadline:
                        return None
                    continue

            chunk: Optional[bytes] = None
            with self._send_lock:
                sock = self._sock
                if sock is None or self.closed:
                    raise WebSocketClosed(1006, "socket missing")
                sock.settimeout(2.0)
                try:
                    chunk = sock.recv(8192)
                except (socket.timeout, ssl.SSLWantReadError, BlockingIOError):
                    chunk = None
            if chunk is None:
                if time.monotonic() >= deadline:
                    return None
                continue
            if not chunk:
                raise WebSocketClosed(1006, "EOF")
            self._rx_buf.extend(chunk)

    def recv_message(self, timeout: float = 1.0) -> Optional[Tuple[int, bytes]]:
        """Read next complete TEXT (1) or BINARY (2) message, returning None on timeout."""
        frag_opcode = 0
        frag_chunks: List[bytes] = []
        deadline = time.monotonic() + timeout

        while True:
            rem = max(0.05, deadline - time.monotonic()) if not frag_chunks else max(1.0, timeout)
            frame = self._recv_exact_frame(rem)
            if frame is None:
                if not frag_chunks:
                    return None
                continue
            fin, opcode, payload = frame

            if opcode == 0x8:
                close_code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1000
                reason = payload[2:].decode("utf-8", errors="replace") if len(payload) > 2 else ""
                try:
                    self._send_frame(0x8, struct.pack("!H", close_code))
                except OSError:
                    pass
                self.closed = True
                raise WebSocketClosed(close_code, reason)

            if opcode == 0x9:
                # RFC-6455 Ping must be answered promptly with masked Pong echoing payload.
                self._send_frame(0xA, payload)
                if time.monotonic() >= deadline and not frag_chunks:
                    return None
                continue

            if opcode == 0xA:
                if time.monotonic() >= deadline and not frag_chunks:
                    return None
                continue

            if opcode in (0x1, 0x2):
                if fin and not frag_chunks:
                    return opcode, payload
                frag_opcode = opcode
                frag_chunks = [payload]
                continue

            if opcode == 0x0 and frag_chunks:
                frag_chunks.append(payload)
                if fin:
                    return frag_opcode, b"".join(frag_chunks)


def _clamp_1000(val: float) -> int:
    iv = int(round(float(val) * 1000.0))
    return 0 if iv < 0 else (1000 if iv > 1000 else iv)


_ZONE_TYPE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "licensePlate": ("licensePlate", "vehicle"),
    "face": ("face", "person"),
}


def parse_protect_zones(raw_zones: Any) -> List[Dict[str, Any]]:
    """Parse Protect `zones` / `excludeZones` (`0..1000` polygons or full-frame rules)."""
    items: List[Tuple[int, Dict[str, Any]]] = []
    if isinstance(raw_zones, dict):
        for idx, (k, val) in enumerate(raw_zones.items(), start=1):
            if not isinstance(val, dict):
                continue
            try:
                zid = int(val.get("id", k))
            except (TypeError, ValueError):
                zid = idx
            items.append((zid, val))
    elif isinstance(raw_zones, list):
        for idx, val in enumerate(raw_zones, start=1):
            if not isinstance(val, dict):
                continue
            try:
                zid = int(val.get("id", idx))
            except (TypeError, ValueError):
                zid = idx
            items.append((zid, val))

    parsed: List[Dict[str, Any]] = []
    for zid, val in items:
        coord = val.get("coord")
        poly: List[Tuple[float, float]] = []
        if isinstance(coord, list) and len(coord) >= 6 and (len(coord) % 2) == 0:
            candidate: List[Tuple[float, float]] = []
            valid = True
            for i in range(0, len(coord), 2):
                try:
                    px = float(coord[i])
                    py = float(coord[i + 1])
                except (TypeError, ValueError):
                    valid = False
                    break
                if not (math.isfinite(px) and math.isfinite(py)):
                    valid = False
                    break
                candidate.append((px, py))
            if valid and len(candidate) >= 3:
                poly = candidate

        raw_types = val.get("objectTypes")
        obj_types: FrozenSet[str] = (
            frozenset(str(t) for t in raw_types)
            if isinstance(raw_types, list) and raw_types
            else frozenset()
        )
        parsed.append({"id": zid, "polygon": poly, "object_types": obj_types})
    return parsed


def point_in_polygon(x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test in Protect `0..1000` coordinates."""
    if len(polygon) < 3:
        return False
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            denom = yj - yi
            x_intersect = (xj - xi) * (y - yi) / denom + xi if denom != 0.0 else xi
            if x < x_intersect:
                inside = not inside
        j = i
    return inside


def filter_tracks_by_zones(
    tracks: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
    exclude_zones: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Filter active tracks against Protect smart zones and exclude zones."""
    filtered: List[Dict[str, Any]] = []
    for tr in tracks:
        raw_box = tr.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        if len(raw_box) < 4:
            continue
        x1, y1, x2, y2 = float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])
        cx = (x1 + x2) * 500.0
        cy = (y1 + y2) * 500.0
        by = y2 * 1000.0

        obj_type = str(tr.get("protect_class") or "")
        candidate_types = _ZONE_TYPE_ALIASES.get(obj_type, (obj_type,))

        excluded = False
        for ez in exclude_zones:
            poly = ez["polygon"]
            if len(poly) < 3:
                continue
            ez_types = ez.get("object_types")
            if ez_types and not any(ct in ez_types for ct in candidate_types):
                continue
            if point_in_polygon(cx, cy, poly):
                excluded = True
                break
        if excluded:
            continue

        if zones:
            matched_ids: List[int] = []
            for z in zones:
                otypes = z.get("object_types")
                if otypes and not any(ct in otypes for ct in candidate_types):
                    continue
                poly = z["polygon"]
                if len(poly) < 3 or point_in_polygon(cx, cy, poly) or point_in_polygon(cx, by, poly):
                    matched_ids.append(int(z["id"]))
            if not matched_ids:
                continue
            copied = dict(tr)
            copied["matched_zones"] = sorted(set(matched_ids))
            filtered.append(copied)
        else:
            copied = dict(tr)
            copied["matched_zones"] = [1]
            filtered.append(copied)
    return filtered


def plate_names_top_k(candidates: Sequence[Tuple[str, float]]) -> List[str]:
    """Build Protect ``namesTopK`` flat string list ``[plate1, "0.920000", ...]``."""
    out: List[str] = []
    for name, conf in candidates:
        if not name:
            continue
        out.append(str(name))
        out.append(f"{float(conf):.6f}")
    return out


def plate_top_k_candidates(candidates: Sequence[Tuple[str, float]]) -> List[Dict[str, Any]]:
    """Build Protect ``topKCandidate`` list of ``{"name": ..., "confidence": ...}``."""
    return [
        {"name": str(name), "confidence": round(float(conf), 6)}
        for name, conf in candidates
        if name
    ]


def expand_plate_to_vehicle_box(plate_box: Sequence[float]) -> List[float]:
    """Expand a tight normalized plate bbox into a surrounding vehicle crop region."""
    if len(plate_box) < 4:
        return [0.2, 0.2, 0.8, 0.8]
    x1 = max(0.0, min(1.0, float(plate_box[0])))
    y1 = max(0.0, min(1.0, float(plate_box[1])))
    x2 = max(0.0, min(1.0, float(plate_box[2])))
    y2 = max(0.0, min(1.0, float(plate_box[3])))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    pw = max(0.02, x2 - x1)
    ph = max(0.015, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    vw = min(0.85, max(0.28, pw * 4.5))
    vh = min(0.85, max(0.32, ph * 6.5))
    # Plates typically sit on the lower bumper, so shift the box upward to frame the vehicle.
    vcy = cy - vh * 0.18
    vx1 = max(0.0, min(1.0 - vw, cx - vw * 0.5))
    vy1 = max(0.0, min(1.0 - vh, vcy - vh * 0.5))
    vx2 = min(1.0, vx1 + vw)
    vy2 = min(1.0, vy1 + vh)
    return [round(vx1, 4), round(vy1, 4), round(vx2, 4), round(vy2, 4)]


def filter_protect_tracks(
    tracks: List[Dict[str, Any]],
    lpr_ocr_enabled: bool = True,
    face_min_conf: float = 0.60,
    face_embed_enabled: bool = False,
) -> List[Dict[str, Any]]:
    """Suppress foliage/stripe false positives and promote standalone plates to vehicles."""
    vehicle_plates: Set[str] = set()
    for tr in tracks:
        if str(tr.get("protect_class") or "") == "vehicle" and tr.get("plate_text"):
            vehicle_plates.add(str(tr["plate_text"]))

    kept: List[Dict[str, Any]] = []
    for tr in tracks:
        cls = str(tr.get("protect_class") or "")
        raw_box = tr.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        if not cls or len(raw_box) < 4:
            continue
        x1, y1, x2, y2 = float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        conf = float(tr.get("confidence", 0.0))
        hits = int(tr.get("hits", 2))
        plate = str(tr.get("plate_text") or "")
        has_face_embed = cls == "face" and bool(tr.get("face_embed"))

        if area < 0.0012 and not plate and cls != "face":
            continue
        if hits < 2 and conf < 0.80 and not plate and not has_face_embed:
            continue

        if cls == "licensePlate":
            # Never pollute Protect LPR with unreadable road stripes / signs.
            if lpr_ocr_enabled and not plate:
                continue
            # Vehicle track already owns the LPR event & cropped thumbnail in Protect.
            if plate and plate in vehicle_plates:
                continue
            # Protect 7.4 VehicleRecognizer requires objectType="vehicle" to index
            # matchedName / namesTopK into License Plates & Known Vehicles.
            if plate:
                promoted = dict(tr)
                promoted["protect_class"] = "vehicle"
                promoted["raw_label"] = "car"
                promoted["bbox"] = expand_plate_to_vehicle_box(raw_box)
                if tr.get("best_bbox"):
                    promoted["best_bbox"] = expand_plate_to_vehicle_box(tr["best_bbox"])
                else:
                    promoted["best_bbox"] = list(promoted["bbox"])
                kept.append(promoted)
                continue
        elif cls == "face":
            if has_face_embed:
                # Stage-2 SCRFD + ArcFace confirmed face: bypass raw YOLO area/conf cutoffs.
                kept.append(tr)
                continue
            if face_embed_enabled:
                # Wait for Stage-2 SCRFD verification so tree foliage false positives stay filtered.
                continue
            # Fallback when Stage-2 SCRFD verifier is unavailable.
            if conf < float(face_min_conf) or hits < 3 or area < 0.0004:
                continue
            bw_px = max(1e-6, (x2 - x1) * 16.0)
            bh_px = max(1e-6, (y2 - y1) * 9.0)
            aspect = bw_px / bh_px
            if not (0.45 <= aspect <= 1.8):
                continue

        kept.append(tr)
    return kept


class SnapshotRingBuffer:
    """Bounded thread-safe LRU/FIFO ring buffer for smart-detection snapshot JPEGs."""

    def __init__(self, max_items: int = 64) -> None:
        self.max_items = max(1, int(max_items))
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, bytes]" = OrderedDict()

    def put(self, filename: str, data: bytes) -> None:
        if not filename or not data:
            return
        with self._lock:
            if filename in self._items:
                self._items.move_to_end(filename)
            self._items[filename] = data
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def get(self, filename: str) -> Optional[bytes]:
        with self._lock:
            return self._items.get(filename)


def jpeg_size(jpeg_bytes: bytes) -> Tuple[int, int]:
    """Return `(width, height)` of a JPEG payload, falling back to `(640, 360)`."""
    try:
        from PIL import Image

        if callable(getattr(Image, "open", None)):
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                return int(img.width), int(img.height)
    except Exception:
        pass
    return 640, 360


_VEHICLE_COLOR_NAMES: Tuple[str, ...] = (
    "black",
    "gray",
    "white",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
)
_VEHICLE_BODY_BAND: Tuple[float, float, float, float] = (0.15, 0.30, 0.85, 0.78)


def classify_vehicle_color(
    jpeg_bytes: bytes,
    bbox_norm: Sequence[float],
) -> Optional[Tuple[str, int]]:
    """Estimate dominant vehicle paint color from JPEG bytes inside `bbox_norm` (~2ms CPU)."""
    if not jpeg_bytes or len(bbox_norm) < 4:
        return None
    try:
        import numpy as np
        from PIL import Image

        if not callable(getattr(Image, "open", None)):
            return None
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            rgb_img = img.convert("RGB")
        iw, ih = rgb_img.size
        if iw < 32 or ih < 32:
            return None

        x1 = max(0.0, min(1.0, float(bbox_norm[0])))
        y1 = max(0.0, min(1.0, float(bbox_norm[1])))
        x2 = max(0.0, min(1.0, float(bbox_norm[2])))
        y2 = max(0.0, min(1.0, float(bbox_norm[3])))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        bw = (x2 - x1) * iw
        bh = (y2 - y1) * ih
        if min(bw, bh) < 24.0 - 1e-6:
            return None

        bx1 = int(round(x1 * iw + _VEHICLE_BODY_BAND[0] * bw))
        by1 = int(round(y1 * ih + _VEHICLE_BODY_BAND[1] * bh))
        bx2 = int(round(x1 * iw + _VEHICLE_BODY_BAND[2] * bw))
        by2 = int(round(y1 * ih + _VEHICLE_BODY_BAND[3] * bh))
        if (bx2 - bx1) < 2 or (by2 - by1) < 2:
            return None

        size = (min(32, bx2 - bx1), min(32, by2 - by1))
        patch = rgb_img.resize(size, Image.NEAREST, box=(bx1, by1, bx2, by2))
        hsv = np.asarray(patch.convert("HSV"))
        hue, sat, val = hsv.reshape(-1, 3).T
        if hue.size == 0:
            return None

        labels = np.digitize(hue, [9, 32, 48, 128, 177, 224, 246]) + 3  # 3 == "red"
        labels[hue >= 246] = 3
        labels[(hue < 32) & (hue >= 4) & (val < 175)] = 10  # "brown"
        labels[((hue >= 224) | (hue < 7)) & (val > 175) & (sat < 120)] = 9  # "pink"

        neutral = sat <= 40
        if bool(neutral.any()):
            rgb_pts = np.asarray(patch, dtype=np.float32).reshape(-1, 3)[neutral] / 255.0
            linear = np.where(rgb_pts <= 0.04045, rgb_pts / 12.92, ((rgb_pts + 0.055) / 1.055) ** 2.4)
            lum = 0.2126 * linear[:, 0] + 0.7152 * linear[:, 1] + 0.0722 * linear[:, 2]
            black_y = ((22.0 + 16.0) / 116.0) ** 3
            white_y = ((81.0 + 16.0) / 116.0) ** 3
            labels[neutral] = np.where(lum < black_y, 0, np.where(lum >= white_y, 2, 1))
        labels[val <= 40] = 0

        if float(neutral.mean()) > 0.95 and float(np.std(val)) > 43.0:
            return None

        counts = np.bincount(labels, minlength=len(_VEHICLE_COLOR_NAMES))
        winner = int(counts.argmax())
        share = float(counts[winner]) / float(labels.size)
        if share < 0.56:
            return None
        return (_VEHICLE_COLOR_NAMES[winner], int(round(100.0 * share)))
    except Exception:
        return None


def crop_detection_jpeg(
    jpeg_bytes: bytes,
    bbox_norm: List[float],
    max_side: int = 360,
    min_side: int = 0,
) -> Tuple[bytes, int, int]:
    """Produce a padded square JPEG crop centered on `bbox_norm`, returning `(bytes, w, h)`."""
    try:
        from PIL import Image

        if not callable(getattr(Image, "open", None)):
            return jpeg_bytes, 640, 360
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            src = img.convert("RGB")
        iw, ih = src.size
        if iw <= 0 or ih <= 0 or len(bbox_norm) < 4:
            return jpeg_bytes, iw or 640, ih or 360

        x1 = max(0.0, min(1.0, float(bbox_norm[0]))) * iw
        y1 = max(0.0, min(1.0, float(bbox_norm[1]))) * ih
        x2 = max(0.0, min(1.0, float(bbox_norm[2]))) * iw
        y2 = max(0.0, min(1.0, float(bbox_norm[3]))) * ih
        bw = max(8.0, x2 - x1)
        bh = max(8.0, y2 - y1)
        side = min(float(min(iw, ih)), max(float(min_side), max(bw, bh) * 1.4))
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        left = int(round(max(0.0, min(iw - side, cx - side * 0.5))))
        top = int(round(max(0.0, min(ih - side, cy - side * 0.5))))
        right = int(round(min(float(iw), left + side)))
        bottom = int(round(min(float(ih), top + side)))
        crop = src.crop((left, top, max(left + 1, right), max(top + 1, bottom)))
        if crop.width > max_side or crop.height > max_side:
            crop.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), int(crop.width), int(crop.height)
    except Exception:
        w, h = jpeg_size(jpeg_bytes)
        return jpeg_bytes, w, h


def build_smart_detect_payload(
    device_id: str,
    edge_type: str,
    tracks: List[Dict[str, Any]],
    wall_ms: int,
    stream_ms: int,
    snapshots: Optional[List[Dict[str, Any]]] = None,
    full_fov_name: str = "",
    full_fov_size: Tuple[int, int] = (0, 0),
    attr_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a Keystone/Protect 7.4 compatible `EventSmartDetect` JSON payload."""
    descriptors: List[Dict[str, Any]] = []
    zone_levels: Dict[int, int] = {}

    for tr in tracks:
        obj_type = str(tr.get("protect_class") or "")
        if not obj_type:
            continue
        raw_box = (tr.get("best_bbox") or tr.get("bbox")) if edge_type == "leave" else tr.get("bbox")
        raw_box = raw_box or [0.0, 0.0, 0.0, 0.0]
        if len(raw_box) < 4:
            continue
        x1 = _clamp_1000(raw_box[0])
        y1 = _clamp_1000(raw_box[1])
        x2 = _clamp_1000(raw_box[2])
        y2 = _clamp_1000(raw_box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        conf_src = tr.get("best_confidence") if (edge_type == "leave" and tr.get("best_confidence") is not None) else tr.get("confidence", 0.5)
        conf_f = float(conf_src)
        conf_int = max(1, min(99, int(round(conf_f * 100.0))))
        tr_zones = [int(z) for z in (tr.get("matched_zones") or [1])]
        for zid in tr_zones:
            if conf_int > zone_levels.get(zid, 0):
                zone_levels[zid] = conf_int

        first_seen_s = float(tr.get("first_seen", wall_ms / 1000.0))
        first_seen_ms = min(int(wall_ms), int(round(first_seen_s * 1000.0)))
        duration_ms = max(500, int(wall_ms) - first_seen_ms)

        tid = int(tr.get("track_id", 1))
        attr_entry = (attr_map or {}).get(str(tid)) or {}
        color_attr = attr_entry.get("color") or tr.get("_vehicle_color_attr")
        attrs: Dict[str, Any] = {
            "color": color_attr,
            "faceMask": {"confidence": conf_int, "val": "face"} if obj_type == "face" else None,
            "vehicleType": (
                {"confidence": conf_int, "val": str(tr.get("raw_label") or "car")}
                if obj_type == "vehicle"
                else None
            ),
        }
        plate_text = tr.get("plate_text")
        descriptors.append({
            "attributes": attrs,
            "confidenceLevel": conf_int,
            "coord": [x1, y1, bw, bh],
            "coord3d": [-1, -1],
            "depth": None,
            "duration": duration_ms,
            "firstShownTimeMs": first_seen_ms,
            "idleSinceTimeMs": 0,
            "intelligenceZones": [],
            "licensePlate": None,
            "lines": [],
            "loiterZones": [],
            "matchedId": None,
            "name": str(plate_text) if plate_text else "",
            "objectType": obj_type,
            "speed": None,
            "stationary": False,
            "timestamp": int(wall_ms),
            "trackerID": tid,
            "zones": tr_zones,
        })

    zones_status: Dict[str, Any] = (
        {str(zid): {"level": lvl, "status": edge_type} for zid, lvl in sorted(zone_levels.items())}
        if descriptors
        else {}
    )

    payload: Dict[str, Any] = {
        "deviceID": str(device_id).strip().upper(),
        "clockWall": int(wall_ms),
        "clockStream": int(stream_ms),
        "clockStreamRate": 1000,
        "edgeType": edge_type,
        "descriptors": descriptors,
        "zonesStatus": zones_status,
        "linesStatus": {},
        "loiterZonesStatus": {},
        "intelligenceZonesStatus": None,
        "tamperStatus": None,
        "smartDetectSnapshots": snapshots or None,
        "smartDetectSnapshotFullFoV": full_fov_name,
        "trackerIDAttrMap": attr_map or None,
    }
    if full_fov_name and full_fov_size[0] > 0 and full_fov_size[1] > 0:
        payload["smartDetectSnapshotFullFoVWidth"] = int(full_fov_size[0])
        payload["smartDetectSnapshotFullFoVHeight"] = int(full_fov_size[1])
    return payload


def _read_memory_stats() -> Tuple[int, int]:
    """Return `(used_bytes, total_bytes)` from `/proc/meminfo` with safe fallback."""
    try:
        mem: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts and parts[0].isdigit():
                        mem[k.strip()] = int(parts[0]) * 1024
        total = mem.get("MemTotal", 0)
        avail = mem.get("MemAvailable", mem.get("MemFree", 0))
        if total > 0:
            return max(0, total - avail), total
    except Exception:
        pass
    return 256 * 1024 * 1024, 4 * 1024 * 1024 * 1024


def _parse_host_port(spec: str, default_port: int = 7442) -> Tuple[str, int]:
    cleaned = str(spec or "").strip()
    if "://" in cleaned:
        cleaned = cleaned.split("://", 1)[1]
    cleaned = cleaned.split("/", 1)[0]
    if cleaned.startswith("[") and "]" in cleaned:
        host_part, rest = cleaned[1:].split("]", 1)
        if rest.startswith(":") and rest[1:].isdigit():
            return host_part, int(rest[1:])
        return host_part, default_port
    if cleaned.count(":") == 1:
        host_part, port_part = cleaned.split(":", 1)
        if port_part.isdigit():
            return host_part.strip(), int(port_part)
    return cleaned, default_port


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        if isinstance(request, ssl.SSLSocket):
            try:
                request.settimeout(15.0)
                request.do_handshake()
            except (ssl.SSLError, OSError):
                self.close_request(request)
                return
        super().process_request_thread(request, client_address)


class AiPortServer:
    """Emulates a native UniFi Protect AI Port X (`0xa5f5`) wired to Bee's `AiEngine`."""

    def __init__(
        self,
        config_store: ConfigStore,
        ai_engine: Optional[Any] = None,
        wifi_mgr: Optional[Any] = None,
        get_dims: Optional[Callable[[], Tuple[int, int]]] = None,
        state_path: str = DEFAULT_STATE_PATH,
        cert_path: str = DEFAULT_CERT_PATH,
        key_path: str = DEFAULT_KEY_PATH,
        discovery_port: int = DISCOVERY_PORT,
        snapshot_path: str = DEFAULT_SNAPSHOT_PATH,
        get_snapshot_jpeg: Optional[Callable[[Optional[float]], Optional[bytes]]] = None,
    ) -> None:
        self.config_store = config_store
        self.ai_engine = ai_engine
        self.wifi_mgr = wifi_mgr
        self.get_dims = get_dims
        self.state_store = AiPortStateStore(path=state_path)
        self.cert_path = cert_path
        self.key_path = key_path
        self.discovery_port = int(discovery_port)
        self.snapshot_path = snapshot_path
        self._get_snapshot_jpeg = get_snapshot_jpeg

        self._started_at = time.monotonic()
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()

        self._lock = threading.Lock()
        self._sessions: Dict[str, float] = {}
        self._adoption_generation = 0
        self._msg_seq = 1
        self._clock_offset_ms = 0
        self._pending_time_sync: Dict[int, int] = {}

        self._ws_client: Optional[Rfc6455TlsClient] = None
        self._connected = False
        self._authenticated = False
        self._last_error = ""
        self._events_emitted = 0

        self._discovery_sock: Optional[socket.socket] = None
        self._discovery_active = False
        self._discovery_replies = 0
        self._https_server: Optional[HTTPServer] = None
        self._https_active = False
        self._bound_https_port = 0

        self._paired_cameras: Dict[str, Dict[str, Any]] = {}
        self._emit_state: Dict[str, Dict[str, Any]] = {}
        self.snapshots = SnapshotRingBuffer(max_items=64)

        self._threads: List[threading.Thread] = []

    def _current_ip(self) -> str:
        if self.wifi_mgr is not None:
            try:
                ip = str(self.wifi_mgr.get_status().get("ip") or "").strip()
                if ip:
                    return ip
            except Exception:
                pass
        cfg = self.config_store.get()
        st = self.state_store.snapshot()
        hosts = (st.get("management") or {}).get("hosts") or []
        probe_host = str(cfg.get("aiport_controller_host") or "").strip()
        if not probe_host and hosts:
            probe_host, _ = _parse_host_port(str(hosts[0]))
        if not probe_host:
            probe_host = "192.0.2.1"
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe_host, 7442))
                return str(s.getsockname()[0])
        except OSError:
            return "127.0.0.1"

    def _candidate_controllers(self) -> List[Tuple[str, int]]:
        st = self.state_store.snapshot()
        mgmt = st.get("management") or {}
        hosts = mgmt.get("hosts") or []
        out: List[Tuple[str, int]] = []
        seen: Set[Tuple[str, int]] = set()
        if isinstance(hosts, list):
            for item in hosts:
                host, port = _parse_host_port(str(item), default_port=7442)
                if host and (host, port) not in seen:
                    seen.add((host, port))
                    out.append((host, port))
        cfg_host = str(self.config_store.get().get("aiport_controller_host") or "").strip()
        if cfg_host:
            host, port = _parse_host_port(cfg_host, default_port=7442)
            if host and (host, port) not in seen:
                seen.add((host, port))
                out.append((host, port))
        return out

    def _effective_controller(self) -> Tuple[str, int]:
        candidates = self._candidate_controllers()
        return candidates[0] if candidates else ("", 7442)

    def _features_payload(self) -> Dict[str, Any]:
        return {
            "smartDetect": list(_SUPPORTED_SMART_TYPES),
            "motionDetect": ["enhanced", "stable"],
            "smartDetectZones": True,
            "smartDetectLines": True,
            "smartDetectLoiterZones": True,
            "excludeZone": {"maxZones": 16, "rectangleOnly": False},
            "squareEventThumbnail": True,
            "fullHdSnapshot": True,
            "supportAccessLPOnly": True,
            "audio": [],
            "audioCodecs": [],
            "audioStyle": ["nature"],
            "videoCodecs": ["h264"],
            "videoMode": ["default"],
            "videoModeMaxFps": [30],
            "mic": False,
            "speaker": False,
            "ledIR": False,
            "truedaynight": False,
            "streamEncryptable": False,
            "edgeRecording": False,
            "packageCamera": False,
            "privacyMasks": {"maxMasks": 0},
        }

    @staticmethod
    def _video_channel_payload(
        name: str,
        width: int,
        height: int,
        fps: int,
        max_bitrate: int,
        stream_id: int,
        stream_ordinal: int,
        destination: str = "",
        stream_name: str = "",
    ) -> Dict[str, Any]:
        return {
            "avSerializer": {
                "type": "extendedFlv",
                "destinations": [destination] if destination else [],
                "parameters": {"streamName": stream_name},
            },
            "autoBitrate": True,
            "autoFps": True,
            "bitRateCbrAvg": max_bitrate,
            "bitRateVbrMax": max_bitrate,
            "bitRateVbrMin": 32000,
            "currentVbrBitrate": max_bitrate,
            "enabled": True,
            "fps": fps,
            "gopModel": 0,
            "height": height,
            "horizontalFlip": False,
            "idrInterval": 5,
            "isCbr": False,
            "maxFps": max(30, fps),
            "minClientAdaptiveBitRate": 0,
            "minMotionAdaptiveBitRate": 0,
            "name": name,
            "sourceId": 0,
            "streamId": stream_id,
            "streamOrdinal": stream_ordinal,
            "type": "h264",
            "validBitrateRangeMax": max_bitrate,
            "validBitrateRangeMin": 32000,
            "validFpsValues": [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 30],
            "verticalFlip": False,
            "width": width,
        }

    def start(self) -> None:
        """Start UDP 10001 discovery, HTTPS adoption server, WSS UCP4 client, and emitter."""
        cfg = self.config_store.get()
        if not bool(cfg.get("aiport_enabled", True)):
            return

        self._stop_evt.clear()
        st = self.state_store.snapshot()
        ensure_device_certificate(
            self.cert_path,
            self.key_path,
            str(st["mac"]),
            advertise_ip=self._current_ip(),
        )

        self._start_discovery()
        self._start_https(int(cfg.get("aiport_https_port", 443)))

        wss_thread = threading.Thread(target=self._wss_loop, name="bee-aiport-wss", daemon=True)
        emit_thread = threading.Thread(target=self._emitter_loop, name="bee-aiport-emit", daemon=True)
        wss_thread.start()
        emit_thread.start()
        self._threads.extend([wss_thread, emit_thread])

    def stop(self) -> None:
        """Stop all AI Port threads and sockets cleanly."""
        self._stop_evt.set()
        self._wake_evt.set()

        with self._lock:
            ws = self._ws_client
            self._ws_client = None
        if ws is not None:
            ws.close(1000)

        if self._https_server is not None:
            try:
                self._https_server.shutdown()
                self._https_server.server_close()
            except Exception:
                pass
            self._https_server = None
        self._https_active = False

        if self._discovery_sock is not None:
            try:
                self._discovery_sock.close()
            except OSError:
                pass
            self._discovery_sock = None
        self._discovery_active = False

        self._stop_all_relays()
        for th in list(self._threads):
            th.join(timeout=3.0)
        self._threads.clear()

    def _stop_all_relays(self) -> None:
        with self._lock:
            relays: List[FlvStreamRelay] = []
            for cam in self._paired_cameras.values():
                for rk in ("main_relay", "sub_relay"):
                    r = cam.pop(rk, None)
                    if r is not None:
                        relays.append(r)
        for r in relays:
            r.stop()

    @staticmethod
    def _stop_cam_relays(cam: Dict[str, Any]) -> None:
        for rk in ("main_relay", "sub_relay"):
            r = cam.pop(rk, None)
            if r is not None:
                r.stop()

    def _start_discovery(self) -> None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind(("0.0.0.0", self.discovery_port))
            self._join_multicast(sock)
            sock.settimeout(1.0)
            self._discovery_sock = sock
            self._discovery_active = True
            th = threading.Thread(target=self._discovery_loop, name="bee-aiport-disc", daemon=True)
            th.start()
            self._threads.append(th)
        except Exception as exc:
            self._discovery_active = False
            self._last_error = f"discovery bind failed: {exc}"

    def _join_multicast(self, sock: socket.socket) -> None:
        ifaces: List[str] = []
        ip_str = self._current_ip()
        try:
            addr = ipaddress.IPv4Address(ip_str)
            if not (addr.is_loopback or addr.is_unspecified or addr.is_multicast):
                ifaces.append(str(addr))
        except ValueError:
            pass
        ifaces.append("0.0.0.0")
        for iface in ifaces:
            try:
                mreq = socket.inet_aton(DISCOVERY_MCAST_GROUP) + socket.inet_aton(iface)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            except OSError:
                pass

    def _discovery_loop(self) -> None:
        while not self._stop_evt.is_set() and self._discovery_sock is not None:
            try:
                data, addr = self._discovery_sock.recvfrom(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                st = self.state_store.snapshot()
                mac = str(st["mac"])
                cmd = parse_discovery_query(data, mac)
                if cmd is None:
                    continue
                cfg = self.config_store.get()
                reply = build_discovery_response(
                    mac=mac,
                    ip=self._current_ip(),
                    hostname=str(cfg.get("aiport_hostname") or "Bee-AI-Port"),
                    adopted=bool(st.get("adopted", False)),
                    uptime=max(1, int(time.monotonic() - self._started_at)),
                    command=cmd,
                )
                self._discovery_sock.sendto(reply, addr)
                with self._lock:
                    self._discovery_replies += 1
            except Exception as exc:
                with self._lock:
                    self._last_error = f"discovery error: {exc}"

    def _start_https(self, port: int) -> None:
        parent = self

        class _AiPortHttpsHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def _send_json(
                self,
                status_code: int,
                body: Dict[str, Any],
                extra_headers: Optional[Dict[str, str]] = None,
            ) -> None:
                peer_ip = self.client_address[0] if self.client_address else "?"
                path = urllib.parse.urlsplit(self.path).path
                print(f"[aiport] HTTPS {peer_ip} {self.command} {path} -> {status_code}", flush=True)
                raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)

            def _send_snapshot(self) -> None:
                peer_ip = self.client_address[0] if self.client_address else "?"
                path = urllib.parse.urlsplit(self.path).path
                jpeg_bytes = parent._read_snapshot_bytes()
                if not jpeg_bytes:
                    self._send_json(503, {"error": "snapshot unavailable"})
                    return
                print(f"[aiport] HTTPS {peer_ip} {self.command} {path} -> 200", flush=True)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(jpeg_bytes)

            def _read_json(self) -> Optional[Dict[str, Any]]:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    chunks = bytearray()
                    while True:
                        size_line = self.rfile.readline(128)
                        if not size_line:
                            return None
                        hex_len = size_line.decode("ascii", errors="ignore").split(";", 1)[0].strip()
                        try:
                            chunk_len = int(hex_len, 16)
                        except ValueError:
                            return None
                        if chunk_len < 0:
                            return None
                        if chunk_len == 0:
                            # Consume optional trailing headers through blank CRLF.
                            for _ in range(16):
                                tr = self.rfile.readline(256)
                                if not tr or tr in (b"\r\n", b"\n"):
                                    break
                            break
                        if len(chunks) + chunk_len > 65536:
                            return None
                        data = self.rfile.read(chunk_len)
                        if len(data) != chunk_len:
                            return None
                        chunks.extend(data)
                        self.rfile.readline(4)
                    raw = bytes(chunks)
                else:
                    try:
                        clen = int(self.headers.get("Content-Length") or "0")
                    except ValueError:
                        return None
                    if clen <= 0 or clen > 65536:
                        return {} if clen == 0 else None
                    raw = self.rfile.read(clen)
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception:
                    return None
                return parsed if isinstance(parsed, dict) else None

            def _session_cookie_id(self) -> str:
                raw_cookie = self.headers.get("Cookie", "")
                if not raw_cookie:
                    return ""
                cookie = SimpleCookie()
                try:
                    cookie.load(raw_cookie)
                except Exception:
                    return ""
                morsel = cookie.get("AIROS_SESSIONID")
                return morsel.value if morsel is not None else ""

            def do_GET(self) -> None:
                path = urllib.parse.urlsplit(self.path).path
                if path in ("/api/1.1/snapshot", "/api/1.2/snapshot"):
                    self._send_snapshot()
                    return
                if path in (
                    "/api/1.1/status",
                    "/api/1.2/status",
                    "/api/1.1/info",
                    "/api/1.2/info",
                    "/api/info",
                ):
                    self._send_json(200, parent._http_status_payload())
                    return
                self._send_json(404, {"error": "Not found"})

            def do_POST(self) -> None:
                path = urllib.parse.urlsplit(self.path).path
                if path in ("/api/1.1/snapshot", "/api/1.2/snapshot"):
                    self._send_snapshot()
                    return
                if path in ("/api/1.1/info", "/api/1.2/info"):
                    self._send_json(200, parent._http_status_payload())
                    return
                if path in ("/api/1.1/login", "/api/1.2/login"):
                    body = self._read_json()
                    if body is None:
                        self._send_json(422, {"error": "Invalid JSON"})
                        return
                    code, resp, hdrs = parent._handle_http_login(body)
                    self._send_json(code, resp, hdrs)
                    return
                if path in ("/api/1.1/manage", "/api/1.2/manage"):
                    body = self._read_json()
                    if body is None:
                        self._send_json(422, {"error": "Invalid JSON"})
                        return
                    peer_ip = self.client_address[0] if self.client_address else ""
                    code, resp = parent._handle_http_manage(body, self._session_cookie_id(), peer_ip)
                    self._send_json(code, resp)
                    return
                self._send_json(404, {"error": "Not found"})

        try:
            srv = _ThreadingHTTPServer(("0.0.0.0", port), _AiPortHttpsHandler)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(self.cert_path, self.key_path)
            srv.socket = ctx.wrap_socket(
                srv.socket,
                server_side=True,
                do_handshake_on_connect=False,
            )
            self._https_server = srv
            self._bound_https_port = int(srv.server_address[1])
            self._https_active = True
            th = threading.Thread(target=srv.serve_forever, name="bee-aiport-https", daemon=True)
            th.start()
            self._threads.append(th)
            print(f"[aiport] HTTPS management listening on 0.0.0.0:{self._bound_https_port}", flush=True)
        except Exception as exc:
            self._https_active = False
            self._last_error = f"https bind failed: {exc}"
            print(f"[aiport] {self._last_error}", flush=True)

    def _read_snapshot_bytes(self) -> Optional[bytes]:
        if not self.snapshot_path or not os.path.isfile(self.snapshot_path):
            return None
        try:
            with open(self.snapshot_path, "rb") as f:
                data = f.read()
            return data if data else None
        except OSError:
            return None

    def _capture_snapshot_bytes(self, target_mono: Optional[float] = None) -> Optional[bytes]:
        if callable(self._get_snapshot_jpeg):
            try:
                raw = self._get_snapshot_jpeg(target_mono)
                if raw:
                    return raw
            except Exception:
                pass
        return self._read_snapshot_bytes()

    def _http_status_payload(self) -> Dict[str, Any]:
        cfg = self.config_store.get()
        st = self.state_store.snapshot()
        return {
            "name": str(cfg.get("aiport_hostname") or "Bee-AI-Port"),
            "mac": str(st["mac"]),
            "model": AIPORT_MODEL,
            "sysid": AIPORT_SYSID,
            "firmwareVersion": AIPORT_FIRMWARE_VERSION,
            "uptime": max(1, int(time.monotonic() - self._started_at)),
            "adopted": bool(st.get("adopted", False)),
        }

    def _validate_session_locked(self, sid: str) -> bool:
        if not sid:
            return False
        now = time.monotonic()
        expired = [k for k, exp in self._sessions.items() if exp <= now]
        for k in expired:
            self._sessions.pop(k, None)
        for existing, exp in self._sessions.items():
            if hmac.compare_digest(sid, existing) and exp > now:
                return True
        return False

    def _handle_http_login(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        st = self.state_store.snapshot()
        ok = verify_credential(
            body.get("username"),
            body.get("password"),
            st.get("credential"),
            bool(st.get("adopted", False)),
        )
        if not ok:
            return 401, {"error": "Invalid credentials"}, {}
        with self._lock:
            sid = secrets.token_hex(16)
            if len(self._sessions) >= 64:
                oldest = min(self._sessions, key=self._sessions.__getitem__)
                self._sessions.pop(oldest, None)
            self._sessions[sid] = time.monotonic() + 3600.0
        cookie = f"AIROS_SESSIONID={sid}; HttpOnly; Path=/"
        return 200, {"status": "ok"}, {"Set-Cookie": cookie}

    def _handle_http_manage(
        self,
        body: Dict[str, Any],
        sid: str,
        peer_ip: str,
    ) -> Tuple[int, Dict[str, Any]]:
        mgmt = body.get("mgmt") if isinstance(body.get("mgmt"), dict) else body
        token = mgmt.get("token")
        hosts = mgmt.get("hosts")
        if not isinstance(token, str) or not token:
            return 400, {"error": "Missing adoption token"}
        if not isinstance(hosts, list) or not hosts:
            return 400, {"error": "Missing controller hosts"}

        st = self.state_store.snapshot()
        has_inline_creds = "username" in body or "password" in body
        if has_inline_creds:
            if not verify_credential(
                body.get("username"),
                body.get("password"),
                st.get("credential"),
                bool(st.get("adopted", False)),
            ):
                return 401, {"error": "Invalid credentials"}

        cfg_ctrl = str(self.config_store.get().get("aiport_controller_host") or "").strip()
        raw_hosts: List[str] = []
        matched_cfg = not bool(cfg_ctrl)
        cfg_host_only, _ = _parse_host_port(cfg_ctrl, default_port=7442) if cfg_ctrl else ("", 7442)
        for item in hosts:
            h, p = _parse_host_port(str(item), default_port=7442)
            if not h and peer_ip:
                h = peer_ip
            if h:
                entry = f"{h}:{p}"
                if entry not in raw_hosts:
                    raw_hosts.append(entry)
                if cfg_ctrl and h == cfg_host_only:
                    matched_cfg = True

        # Place any host entry matching Protect's TCP peer_ip first so multi-homed gateways
        # (like UDR/UDM with WAN + multiple VLAN IPs) connect back over the reachable LAN IP.
        parsed_hosts: List[str] = []
        if peer_ip:
            for entry in raw_hosts:
                eh, _ = _parse_host_port(entry, default_port=7442)
                if eh == peer_ip and entry not in parsed_hosts:
                    parsed_hosts.append(entry)
            peer_fallback = f"{peer_ip}:7442"
            if not any(_parse_host_port(e, default_port=7442)[0] == peer_ip for e in parsed_hosts):
                if not cfg_ctrl or peer_ip == cfg_host_only:
                    parsed_hosts.append(peer_fallback)
                    if cfg_ctrl and peer_ip == cfg_host_only:
                        matched_cfg = True
        for entry in raw_hosts:
            if entry not in parsed_hosts:
                parsed_hosts.append(entry)

        if not matched_cfg:
            return 400, {"error": "Controller host mismatch"}

        ws_to_close: Optional[Rfc6455TlsClient] = None
        with self._lock:
            if not has_inline_creds and not self._validate_session_locked(sid):
                return 401, {"error": "Authentication required"}
            if bool(self.state_store.state.get("adopted", False)):
                return 409, {"error": "Already adopted"}

            self.state_store.mutate(
                lambda s: s.update({
                    "management": {
                        "token": token,
                        "hosts": parsed_hosts,
                        "protocol": "wss",
                    }
                })
            )
            self._adoption_generation += 1
            ws_to_close = self._ws_client
            self._wake_evt.set()

        if ws_to_close is not None:
            ws_to_close.close(1000)
        print(f"[aiport] adoption accepted from {peer_ip}; hosts={parsed_hosts}", flush=True)
        return 200, {"status": "ok"}

    def _next_msg_id(self) -> int:
        with self._lock:
            mid = self._msg_seq
            self._msg_seq += 1
            return mid

    def _send_ucp4(
        self,
        function_name: str,
        payload: Optional[Dict[str, Any]] = None,
        response_expected: bool = False,
        in_response_to: int = 0,
    ) -> int:
        with self._lock:
            ws = self._ws_client
        if ws is None or ws.closed:
            return 0
        mid = self._next_msg_id()
        wall_s = (int(time.time() * 1000.0) + self._clock_offset_ms) / 1000.0
        ts_iso = (
            datetime.datetime.fromtimestamp(wall_s, tz=datetime.timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
            + "Z"
        )
        frame = {
            "from": "ubnt_avclient",
            "to": "UniFiVideo",
            "responseExpected": bool(response_expected),
            "functionName": function_name,
            "payload": payload if payload is not None else {},
            "messageId": mid,
            "inResponseTo": int(in_response_to),
            "timeStamp": ts_iso,
        }
        try:
            ws.send_text(json.dumps(frame, separators=(",", ":")))
            return mid
        except Exception:
            return 0

    def _wss_loop(self) -> None:
        backoff = 2.0
        host_idx = 0
        while not self._stop_evt.is_set():
            if self._wake_evt.is_set():
                host_idx = 0
            self._wake_evt.clear()
            st = self.state_store.snapshot()
            adopted = bool(st.get("adopted", False))
            token = str((st.get("management") or {}).get("token") or "")
            if not adopted and not token:
                backoff = 2.0
                host_idx = 0
                self._wake_evt.wait(timeout=2.0)
                continue

            candidates = self._candidate_controllers()
            if not candidates:
                self._wake_evt.wait(timeout=2.0)
                continue
            host, port = candidates[host_idx % len(candidates)]

            connected_at: Optional[float] = None
            net_unreach = False
            try:
                connected_at = self._connect_and_serve(host, port)
                if self._stop_evt.is_set():
                    return
                print(f"[aiport] WSS disconnected cleanly from {host}:{port}", flush=True)
            except Exception as exc:
                if self._stop_evt.is_set():
                    return
                net_unreach = isinstance(exc, OSError) and getattr(exc, "errno", None) in (101, 113)
                err_msg = redact_url(f"{type(exc).__name__}: {exc}")
                with self._lock:
                    self._last_error = err_msg
                print(f"[aiport] WSS error ({host}:{port}): {err_msg}", flush=True)
                if len(candidates) > 1 and not net_unreach:
                    host_idx = (host_idx + 1) % len(candidates)
            finally:
                with self._lock:
                    ws = self._ws_client
                    self._ws_client = None
                    self._connected = False
                    self._authenticated = False
                if ws is not None:
                    ws.close(1000)

            if connected_at is not None and (time.monotonic() - connected_at) >= 30.0:
                backoff = 2.0
                host_idx = 0
            wait_s = min(5.0, backoff) if net_unreach else backoff
            self._wake_evt.wait(timeout=wait_s)
            backoff = min(5.0, wait_s + 1.0) if net_unreach else min(60.0, backoff * 2.0)

    def _connect_and_serve(self, host: str, port: int) -> Optional[float]:
        with self._lock:
            generation = self._adoption_generation

        st = self.state_store.snapshot()
        adopted = bool(st.get("adopted", False))
        token = str((st.get("management") or {}).get("token") or "")
        mac = str(st["mac"])
        device_id = str(st["device_id"])
        ip = self._current_ip()
        cfg = self.config_store.get()

        path = "/camera/1.0/ws"
        if token and not adopted:
            path += f"?token={urllib.parse.quote(token, safe='')}"

        headers = {
            "camera-mac": mac,
            "camera-model": AIPORT_SYSID,
            "camera-ip": ip,
            "camera-firmware": AIPORT_FIRMWARE_VERSION,
            "adopted": "true" if adopted else "false",
            "device-id": device_id,
        }

        ws = Rfc6455TlsClient(
            host=host,
            port=port,
            path=path,
            headers=headers,
            cert_path=self.cert_path,
            key_path=self.key_path,
            timeout=10.0,
        )
        ws.connect()

        with self._lock:
            if generation != self._adoption_generation or self._stop_evt.is_set():
                ws.close(1000)
                return None
            self._ws_client = ws
            self._connected = True
            self._authenticated = False
            self._last_error = ""

        print(f"[aiport] WSS connected to {host}:{port} (adopted={adopted}, protocol={ws.protocol or '?'})", flush=True)

        connected_at = time.monotonic()
        uptime = max(1, int(time.monotonic() - self._started_at))
        self._send_ucp4(
            "ubnt_avclient_hello",
            {
                "adoptionCode": None,
                "connectionHost": host,
                "connectionSecurePort": port,
                "fwVersion": AIPORT_FIRMWARE_VERSION,
                "hwrev": 1,
                "idleTime": 0,
                "ip": ip,
                "mac": mac,
                "model": AIPORT_MODEL,
                "name": str(cfg.get("aiport_hostname") or "Bee-AI-Port"),
                "protocolVersion": 67,
                "rebootTimeoutSec": 30,
                "semver": AIPORT_FIRMWARE_VERSION,
                "totalLoad": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0.1,
                "upgradeTimeoutSec": 150,
                "uptime": uptime,
                "upSince": int(time.time() * 1000) - uptime * 1000,
                "features": self._features_payload(),
            },
            response_expected=True,
        )

        last_ping = time.monotonic()
        last_timesync = time.monotonic()

        while not self._stop_evt.is_set() and not ws.closed:
            now_mono = time.monotonic()
            if (now_mono - last_ping) >= 20.0:
                ws.send_ping()
                last_ping = now_mono
            if (now_mono - last_timesync) >= 30.0:
                t0 = int(time.time() * 1000)
                ts_mid = self._send_ucp4("ubnt_avclient_timeSync", {}, response_expected=True)
                if ts_mid:
                    self._pending_time_sync[ts_mid] = t0
                last_timesync = now_mono

            try:
                incoming = ws.recv_message(timeout=1.0)
            except WebSocketClosed as exc:
                if exc.code not in (1000, 1001) and not self._stop_evt.is_set():
                    raise ConnectionError(f"AI Port WSS closed (code={exc.code})")
                break

            if incoming is None:
                continue
            opcode, data = incoming
            if opcode == 0x2 and data[:1] == b"\x78":
                try:
                    data = zlib.decompress(data)
                except zlib.error:
                    pass
            try:
                msg = json.loads(data.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue

            if self._handle_ucp4_message(msg, generation):
                # factoryReset committed — drop connection cleanly and wait for fresh adoption.
                break

        return connected_at

    def _handle_ucp4_message(self, msg: Dict[str, Any], generation: int) -> bool:
        fn = str(msg.get("functionName") or "")
        msg_id = int(msg.get("messageId") or 0)
        in_resp = int(msg.get("inResponseTo") or 0)
        resp_expected = bool(msg.get("responseExpected", False))
        payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}

        if in_resp:
            if fn == "ubnt_avclient_timeSync" and in_resp in self._pending_time_sync:
                t0 = self._pending_time_sync.pop(in_resp)
                t3 = int(time.time() * 1000)
                t1 = int(payload.get("t1") or 0)
                t2 = int(payload.get("t2") or 0)
                if t1 and t2:
                    self._clock_offset_ms = ((t1 - t0) + (t2 - t3)) // 2
            elif fn == "ubnt_avclient_hello":
                print(
                    f"[aiport] hello acknowledged by Protect ({payload.get('controllerName', '?')} "
                    f"{payload.get('controllerVersion', '?')})",
                    flush=True,
                )
            return False

        reset_committed = False
        try:
            reply, reset_committed = self._dispatch_rpc(fn, payload, generation)
        except Exception as exc:
            reply = {"status": "error", "description": str(exc)}

        if resp_expected:
            self._send_ucp4(fn, reply, response_expected=False, in_response_to=msg_id)
        return reset_committed

    def _dispatch_rpc(
        self,
        fn: str,
        payload: Dict[str, Any],
        generation: int,
    ) -> Tuple[Dict[str, Any], bool]:
        if fn == "ubnt_avclient_paramAgreement":
            with self._lock:
                if generation != self._adoption_generation:
                    return {"status": "error", "description": "connection superseded"}, False
                def _mark_adopted(s: Dict[str, Any]) -> None:
                    if not bool(s.get("adopted", False)):
                        s["adopted"] = True
                        mgmt = s.get("management")
                        if isinstance(mgmt, dict):
                            mgmt.pop("token", None)

                self.state_store.mutate(_mark_adopted)
                self._authenticated = True
            print("[aiport] ubnt_avclient_paramAgreement confirmed adoption!", flush=True)
            return {
                "authToken": secrets.token_hex(16),
                "features": self._features_payload(),
            }, False

        if fn == "GetStreamList":
            with self._lock:
                items = [
                    {
                        "deviceID": cam["device_id"],
                        "points": 3,
                        "streamUrl": cam["stream_url"],
                        "type": cam.get("type", "onvif"),
                    }
                    for cam in self._paired_cameras.values()
                ]
            return {"list": items}, False

        if fn == "ResetAIPortStreams":
            with self._lock:
                relays_to_stop = [
                    r
                    for cam in self._paired_cameras.values()
                    for r in (cam.pop("main_relay", None), cam.pop("sub_relay", None))
                    if r is not None
                ]
                self._paired_cameras.clear()
                self._emit_state.clear()
            for r in relays_to_stop:
                r.stop()
            return {"status": "ok"}, False

        if fn == "factoryReset":
            with self._lock:
                if generation != self._adoption_generation:
                    return {"status": "error", "description": "connection superseded"}, False
                self._adoption_generation += 1
                def _reset_state(s: Dict[str, Any]) -> None:
                    s["adopted"] = False
                    s["management"] = {}
                    s["credential"] = None

                self.state_store.mutate(_reset_state)
                relays_to_stop = [
                    r
                    for cam in self._paired_cameras.values()
                    for r in (cam.pop("main_relay", None), cam.pop("sub_relay", None))
                    if r is not None
                ]
                self._paired_cameras.clear()
                self._emit_state.clear()
                self._authenticated = False
                self._connected = False
            for r in relays_to_stop:
                r.stop()
            print("[aiport] factoryReset committed; awaiting fresh adoption", flush=True)
            return {"status": "ok"}, True

        if fn in ("OnvifStreamControl", "UiStreamControl") and not bool(payload.get("streaming", False)):
            dev_id = str(payload.get("deviceID") or "").strip().upper()
            if not dev_id:
                return {"status": "error", "description": "missing deviceID"}, False
            with self._lock:
                cam = self._paired_cameras.pop(dev_id, None)
                self._emit_state.pop(dev_id, None)
                used_points = len(self._paired_cameras) * 3
            if cam is not None:
                self._stop_cam_relays(cam)
            print(f"[aiport] {fn} stopped cam={dev_id} usedPoints={used_points}", flush=True)
            return {"status": "stopped", "usedPoints": used_points}, False

        if fn in ("OnvifStreamControl", "UiStreamControl"):
            return self._handle_stream_control(fn, payload), False

        if fn == "ChangeVideoSettings":
            return self._handle_change_video_settings(payload), False

        if fn in ("UpdateSmartDetectSettings", "ChangeSmartDetectSettings"):
            return self._handle_smart_detect_settings(payload), False

        if fn == "UpdateUsernamePassword":
            user = payload.get("username")
            pw = payload.get("password")
            hashed_pw = payload.get("hashedPassword")
            if isinstance(user, str) and user:
                if isinstance(pw, str) and pw:
                    cred = _hash_password_pbkdf2(user, pw)
                    with self._lock:
                        self.state_store.mutate(lambda s: s.__setitem__("credential", cred))
                elif isinstance(hashed_pw, str) and hashed_pw.startswith("$6$"):
                    with self._lock:
                        self.state_store.mutate(
                            lambda s: s.__setitem__(
                                "credential",
                                {
                                    "username": user,
                                    "scheme": "sha512-crypt",
                                    "crypt_hash": hashed_pw,
                                },
                            )
                        )
            return {}, False

        if fn == "GetSystemStats":
            used_mem, total_mem = _read_memory_stats()
            load1 = round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0.15
            return {
                "cpu": {"averageLoad": load1},
                "memory": {"used": used_mem, "total": total_mem},
                "uptime": max(1, int(time.monotonic() - self._started_at)),
            }, False

        if fn == "GetRequest":
            return self._handle_get_request(payload), False

        if fn == "UpdateFaceDBRequest":
            return {"status": "ok"}, False

        if fn == "ChangeIspSettings":
            base = {
                "aeMode": "auto",
                "brightness": 50,
                "contrast": 50,
                "denoise": 50,
                "hue": 50,
                "irLedLevel": 255,
                "irLedMode": "auto",
                "saturation": 50,
                "sharpness": 50,
                "wdr": 1,
                "flip": 0,
                "mirror": 0,
                "mountPosition": "wall",
            }
            base.update(payload)
            return base, False

        if fn in (
            "ChangeSmartMotionSettings",
            "ChangeAudioEventsSettings",
            "ChangeOsdSettings",
            "ChangeSoundLedSettings",
            "ChangeAnalyticsSettings",
            "ChangeEnhancedMotionSettings",
            "ChangeTalkbackSettings",
            "AudioAgentChangeTuning",
            "AnalyticsTest",
            "SmartMotionTest",
            "ManageRecording",
            "NetworkStatus",
            "EnableLogging",
            "StopLogging",
            "SetTimezone",
            "ResetIspSettings",
        ):
            return dict(payload), False

        return {}, False

    def _resolve_rtsp_sources(self, stream_url: str, rtsp_port: int) -> Tuple[str, str]:
        parsed = urllib.parse.urlsplit(stream_url)
        host = (parsed.hostname or "").strip()
        port = parsed.port
        if host in ("127.0.0.1", "localhost", self._current_ip()) and (port is None or port == rtsp_port):
            return f"rtsp://127.0.0.1:{rtsp_port}/main", f"rtsp://127.0.0.1:{rtsp_port}/sub"
        return stream_url, ""

    def _handle_stream_control(self, fn: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dev_id = str(payload.get("deviceID") or "").strip().upper()
        if not dev_id:
            return {"status": "error", "description": "missing deviceID"}

        stream_url = str(payload.get("streamUrl") or "")
        if fn == "UiStreamControl" and not stream_url and all(payload.get(k) for k in ("ip", "port", "uri")):
            stream_url = f"rtsp://{payload['ip']}:{payload['port']}/{payload['uri']}"
        if not stream_url:
            return {"status": "error", "description": "missing streamUrl"}

        dims = self.get_dims() if self.get_dims is not None else (3840, 2160)
        cfg = self.config_store.get()
        rtsp_port = int(cfg.get("rtsp_port", 8554))
        main_rtsp, sub_rtsp = self._resolve_rtsp_sources(stream_url, rtsp_port)
        width = int(payload.get("width") or dims[0] or 1920)
        height = int(payload.get("height") or dims[1] or 1080)
        fps = int(payload.get("fps") or cfg.get("fps") or 30)

        relays_to_stop: List[FlvStreamRelay] = []
        with self._lock:
            existing = self._paired_cameras.get(dev_id)
            keep_relays = (
                existing is not None
                and existing.get("main_rtsp") == main_rtsp
                and existing.get("sub_rtsp") == sub_rtsp
            )
            if existing is not None and not keep_relays:
                for rk in ("main_relay", "sub_relay"):
                    r = existing.pop(rk, None)
                    if r is not None:
                        relays_to_stop.append(r)

            cam_rec: Dict[str, Any] = {
                "device_id": dev_id,
                "type": "ui" if fn == "UiStreamControl" else "onvif",
                "stream_url": stream_url,
                "redacted_url": redact_url(stream_url),
                "main_rtsp": main_rtsp,
                "sub_rtsp": sub_rtsp,
                "width": width,
                "height": height,
                "fps": fps,
                "audio": bool(payload.get("audio", False)),
                "enabled_types": set(existing["enabled_types"]) if existing else set(_SUPPORTED_SMART_TYPES),
                "zones": list(existing["zones"]) if existing else [],
                "exclude_zones": list(existing["exclude_zones"]) if existing else [],
                "channels": dict(existing["channels"]) if existing else {},
                "main_relay": existing.get("main_relay") if keep_relays and existing else None,
                "sub_relay": existing.get("sub_relay") if keep_relays and existing else None,
            }
            self._paired_cameras[dev_id] = cam_rec
            used_points = len(self._paired_cameras) * 3

        for r in relays_to_stop:
            r.stop()

        print(
            f"[aiport] {fn} paired cam={dev_id} ({width}x{height}@{fps}fps) url={redact_url(stream_url)}",
            flush=True,
        )
        threading.Thread(target=self._emit_camera_ready, args=(dev_id,), daemon=True).start()
        return {"status": "started", "usedPoints": used_points}

    def _emit_camera_ready(self, dev_id: str) -> None:
        if self._stop_evt.wait(0.25):
            return
        with self._lock:
            if dev_id not in self._paired_cameras or not self._connected:
                return
        self._send_ucp4("EventFeatureFlagsUpdated", {"deviceID": dev_id, **self._features_payload()})

        if self._stop_evt.wait(0.25):
            return
        with self._lock:
            if dev_id not in self._paired_cameras or not self._connected:
                return
        self._send_ucp4(
            "EventAIPortStatus",
            {
                "deviceID": dev_id,
                "isStreaming": True,
                "isSmartDetectReady": True,
                "isAudioEventReady": False,
            },
        )

        # Re-emit once after Protect settles isPairedWithAiPort on the paired camera.
        if self._stop_evt.wait(2.5):
            return
        with self._lock:
            if dev_id not in self._paired_cameras or not self._connected:
                return
        self._send_ucp4("EventFeatureFlagsUpdated", {"deviceID": dev_id, **self._features_payload()})

    def _handle_change_video_settings(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        dev_id = str(payload.get("deviceID") or "").strip().upper()
        video = payload.get("video") if isinstance(payload.get("video"), dict) else {}
        dims = self.get_dims() if self.get_dims is not None else (3840, 2160)
        cfg = self.config_store.get()

        relays_to_start: List[FlvStreamRelay] = []
        relays_to_stop: List[FlvStreamRelay] = []

        with self._lock:
            cam = self._paired_cameras.get(dev_id) if dev_id else None
            if cam is not None:
                main_rtsp = str(cam.get("main_rtsp") or cam.get("stream_url") or "")
                sub_rtsp = str(cam.get("sub_rtsp") or "")
                main_relay = cam.get("main_relay")
                sub_relay = cam.get("sub_relay")

                for ch_key in ("video1", "video2", "video3"):
                    ch_cfg = video.get(ch_key)
                    if not isinstance(ch_cfg, dict):
                        continue
                    avs = ch_cfg.get("avSerializer") if isinstance(ch_cfg.get("avSerializer"), dict) else {}
                    dests = avs.get("destinations") if isinstance(avs.get("destinations"), list) else []
                    params = avs.get("parameters") if isinstance(avs.get("parameters"), dict) else {}
                    if not dests:
                        continue
                    dest = str(dests[0])
                    ordinal = {"video1": 0, "video2": 1, "video3": 2}[ch_key]
                    prev = cam["channels"].get(ch_key, ("", f"{dev_id}_{ordinal}"))[1]
                    sname = str(params.get("streamName") or prev)

                    use_sub = ch_key in ("video2", "video3") and bool(sub_rtsp)
                    if dest.startswith("file:///dev/null"):
                        cam["channels"].pop(ch_key, None)
                        if main_relay is not None:
                            main_relay.remove_channel(ch_key)
                        if sub_relay is not None:
                            sub_relay.remove_channel(ch_key)
                    else:
                        cam["channels"][ch_key] = (dest, sname)
                        if use_sub:
                            if sub_relay is None:
                                sub_relay = FlvStreamRelay(
                                    dev_id,
                                    sub_rtsp,
                                    self.cert_path,
                                    self.key_path,
                                    lambda: self._clock_offset_ms,
                                    label="sub",
                                )
                                cam["sub_relay"] = sub_relay
                            sub_relay.set_channel(ch_key, dest, sname)
                            if main_relay is not None:
                                main_relay.remove_channel(ch_key)
                        else:
                            if main_relay is None:
                                main_relay = FlvStreamRelay(
                                    dev_id,
                                    main_rtsp,
                                    self.cert_path,
                                    self.key_path,
                                    lambda: self._clock_offset_ms,
                                    label="main",
                                )
                                cam["main_relay"] = main_relay
                            main_relay.set_channel(ch_key, dest, sname)
                            if sub_relay is not None:
                                sub_relay.remove_channel(ch_key)

                if main_relay is not None:
                    if main_relay.active_channels():
                        relays_to_start.append(main_relay)
                    else:
                        cam["main_relay"] = None
                        relays_to_stop.append(main_relay)
                if sub_relay is not None:
                    if sub_relay.active_channels():
                        relays_to_start.append(sub_relay)
                    else:
                        cam["sub_relay"] = None
                        relays_to_stop.append(sub_relay)

                width = int(dims[0] or cam.get("width") or 1920)
                height = int(dims[1] or cam.get("height") or 1080)
                fps = int(cfg.get("fps") or cam.get("fps") or 30)
                v1_d, v1_s = cam["channels"].get("video1", ("", f"{dev_id}_0"))
                v2_d, v2_s = cam["channels"].get("video2", ("", f"{dev_id}_1"))
                v3_d, v3_s = cam["channels"].get("video3", ("", f"{dev_id}_2"))
                has_sub = bool(sub_rtsp)
            else:
                width, height = dims[0] or 1920, dims[1] or 1080
                fps = int(cfg.get("fps") or 30)
                v1_d, v1_s = "", ""
                v2_d, v2_s = "", ""
                v3_d, v3_s = "", ""
                has_sub = True

        for r in relays_to_stop:
            r.stop()
        for r in relays_to_start:
            r.start()

        sub_w, sub_h = (640, 360) if has_sub else (min(1280, width), min(720, height))
        reply: Dict[str, Any] = {
            "audio": {
                "bitRate": 64000,
                "channels": 1,
                "description": "audio",
                "enableTemporalNoiseShaping": False,
                "enabled": False,
                "mode": "aac",
                "quality": 0,
                "sampleRate": 48000,
                "type": "aac",
                "volume": 0,
            },
            "video": {
                "video1": self._video_channel_payload("video1", width, height, fps, 16000000, 1, 0, v1_d, v1_s),
                "video2": self._video_channel_payload("video2", sub_w, sub_h, fps, 1000000, 2, 1, v2_d, v2_s),
                "video3": self._video_channel_payload("video3", min(640, width), min(360, height), fps, 800000, 3, 2, v3_d, v3_s),
            },
        }
        if dev_id:
            reply["deviceID"] = dev_id
        return reply

    def _handle_smart_detect_settings(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        dev_id = str(payload.get("deviceID") or "").strip().upper()
        with self._lock:
            cam = self._paired_cameras.get(dev_id) if dev_id else None
            if cam is not None:
                obj_types = payload.get("objectTypes")
                if obj_types is None:
                    obj_types = payload.get("enableSmartDetect")
                if isinstance(obj_types, list):
                    cam["enabled_types"] = {str(t) for t in obj_types if str(t) in _SUPPORTED_TYPES_SET}
                if "zones" in payload and isinstance(payload.get("zones"), (dict, list)):
                    cam["zones"] = parse_protect_zones(payload["zones"])
                if "excludeZones" in payload and isinstance(payload.get("excludeZones"), (dict, list)):
                    cam["exclude_zones"] = parse_protect_zones(payload["excludeZones"])
                enabled_sorted = sorted(cam["enabled_types"])
                zone_summary = [
                    (int(z["id"]), len(z["polygon"]), sorted(z["object_types"]))
                    for z in (cam.get("zones") or ())
                ]
                n_excludes = len(cam.get("exclude_zones") or ())
            else:
                enabled_sorted = []
                zone_summary = []
                n_excludes = 0
        if dev_id:
            print(
                f"[aiport] ChangeSmartDetectSettings cam={dev_id} types={enabled_sorted} zones={zone_summary} exclude={n_excludes}",
                flush=True,
            )
        return dict(payload)

    def _handle_get_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        what = str(payload.get("what") or "")
        uri = str(payload.get("uri") or "")
        filename = str(payload.get("filename") or "")
        jpeg_bytes: Optional[bytes] = None
        hit_cache = False
        if uri:
            if filename:
                jpeg_bytes = self.snapshots.get(filename)
                hit_cache = jpeg_bytes is not None
            if not jpeg_bytes:
                jpeg_bytes = self._read_snapshot_bytes()
        if not uri or not jpeg_bytes:
            code = 404 if uri else 400
            print(
                f"[aiport] GetRequest what={what or '-'} file={filename or '-'} hit={hit_cache} bytes=0 status={code}",
                flush=True,
            )
            return {"status": "error", "statusCode": code}
        try:
            body, content_type = build_multipart_jpeg(jpeg_bytes, filename or "snapshot.jpg")
            req = urllib.request.Request(
                uri,
                data=body,
                headers={"Content-Type": content_type, "Content-Length": str(len(body))},
                method="POST",
            )
            if uri.lower().startswith("https://"):
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                ctx.load_cert_chain(self.cert_path, self.key_path)
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                resp_cm = urllib.request.urlopen(req, context=ctx, timeout=5.0)
            else:
                resp_cm = urllib.request.urlopen(req, timeout=5.0)
            with resp_cm as resp:
                code = int(getattr(resp, "status", 200))
            if 200 <= code < 300:
                with self._lock:
                    self._last_error = ""
            print(
                f"[aiport] GetRequest what={what or '-'} file={filename or '-'} hit={hit_cache} bytes={len(jpeg_bytes)} status={code}",
                flush=True,
            )
            return {"status": "ok" if 200 <= code < 300 else "error", "statusCode": code}
        except Exception as exc:
            with self._lock:
                self._last_error = f"snapshot upload failed: {exc}"
            print(
                f"[aiport] GetRequest ERROR what={what or '-'} file={filename or '-'} hit={hit_cache}: {exc}",
                flush=True,
            )
            return {"status": "error", "statusCode": 502}

    @staticmethod
    def _rank_leave_tracks(tracks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cls_order = {"face": 0, "person": 1, "vehicle": 2, "licensePlate": 3}
        return sorted(
            tracks,
            key=lambda tr: (
                0 if (tr.get("plate_text") or tr.get("face_embed")) else 1,
                cls_order.get(str(tr.get("protect_class") or ""), 4),
                -float(tr.get("best_confidence") or tr.get("confidence", 0.0)),
            ),
        )[:4]

    def _build_leave_snapshots(
        self,
        tracks: List[Dict[str, Any]],
        wall_ms: int,
        stream_ms: int,
        best_jpeg: Optional[bytes],
    ) -> Tuple[List[Dict[str, Any]], str, Tuple[int, int], Dict[str, Dict[str, Any]]]:
        if not tracks:
            return [], "", (0, 0), {}

        ranked = self._rank_leave_tracks(tracks)

        fallback_bytes = best_jpeg or self._read_snapshot_bytes()
        lead_bytes = ranked[0].get("_best_jpeg") or fallback_bytes
        if not lead_bytes:
            return [], "", (0, 0), {}

        full_w, full_h = jpeg_size(lead_bytes)
        top_tid = int(ranked[0].get("track_id", 1))
        top_wall = int(ranked[0].get("best_wall_ms") or wall_ms)
        full_fov_name = f"smartdetectsnap_zone_fullfov_{top_tid}_{top_wall}.jpg"
        self.snapshots.put(full_fov_name, lead_bytes)

        snaps: List[Dict[str, Any]] = []
        attr_map: Dict[str, Dict[str, Any]] = {}
        for tr in ranked:
            obj_type = str(tr.get("protect_class") or "")
            raw_box = tr.get("best_bbox") or tr.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            if not obj_type or len(raw_box) < 4:
                continue
            tr_bytes = tr.get("_best_jpeg") or lead_bytes
            if not tr_bytes:
                continue
            x1 = _clamp_1000(raw_box[0])
            y1 = _clamp_1000(raw_box[1])
            x2 = _clamp_1000(raw_box[2])
            y2 = _clamp_1000(raw_box[3])
            if x2 <= x1 or y2 <= y1:
                continue
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            tid = int(tr.get("track_id", 1))
            tr_wall = int(tr.get("best_wall_ms") or wall_ms)
            tr_stream = int(tr.get("best_stream_ms") or stream_ms)
            conf_f = float(tr.get("best_confidence") or tr.get("confidence", 0.5))
            conf_int = max(1, min(99, int(round(conf_f * 100.0))))
            tr_zones = [int(z) for z in (tr.get("matched_zones") or [1])]

            crop_bytes, cw, ch = crop_detection_jpeg(
                tr_bytes,
                raw_box,
                min_side=120 if obj_type == "face" else 0,
            )
            fname = f"smartdetectsnap_zone_{tid}_{tr_wall}.jpg"
            self.snapshots.put(fname, crop_bytes)

            snap_entry: Dict[str, Any] = {
                "trackerID": tid,
                "clockBestWall": tr_wall,
                "clockBestMonotonic": tr_stream,
                "smartDetectSnapshot": fname,
                "smartDetectSnapshotType": obj_type,
                "smartDetectSnapshotWidth": cw,
                "smartDetectSnapshotHeight": ch,
                "smartDetectHeatmap": "",
                "boundingBox": [x1, y1, bw, bh],
            }
            plate_text = tr.get("plate_text")
            if plate_text:
                snap_entry["smartDetectSnapshotName"] = str(plate_text)
            snaps.append(snap_entry)

            attr_entry: Dict[str, Any] = {
                "objectType": obj_type,
                "confidence": conf_int,
                "zone": tr_zones,
                "trackerId": tid,
            }
            if plate_text:
                plate_str = str(plate_text)
                cands = list(
                    tr.get("plate_candidates")
                    or [(plate_str, float(tr.get("plate_confidence") or conf_f))]
                )
                attr_entry["matchedName"] = plate_str
                attr_entry["namesTopK"] = plate_names_top_k(cands)
                attr_entry["topKCandidate"] = plate_top_k_candidates(cands)
            if obj_type == "vehicle":
                attr_entry["vehicleType"] = {
                    "confidence": conf_int,
                    "val": str(tr.get("raw_label") or "car"),
                }
                color_res = classify_vehicle_color(tr_bytes, raw_box)
                if color_res is not None:
                    attr_entry["color"] = {"confidence": color_res[1], "val": color_res[0]}
            elif obj_type == "face":
                attr_entry["faceMask"] = {"confidence": conf_int, "val": "face"}
                face_vec = tr.get("face_embed")
                if isinstance(face_vec, list) and len(face_vec) == 512:
                    attr_entry["faceEmbed"] = list(face_vec)
                    attr_entry["blurness"] = float(tr.get("face_blurness", 25.0))
                    attr_entry["facePose"] = dict(
                        tr.get("face_pose") or {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
                    )
                    attr_entry["qualityScore"] = int(tr.get("face_quality", conf_int))
            attr_map[str(tid)] = attr_entry

        return snaps, full_fov_name, (full_w, full_h), attr_map

    def _emit_leave_event(
        self,
        dev_id: str,
        leave_tracks: List[Dict[str, Any]],
        wall_ms: int,
        stream_ms: int,
        best_jpeg: Optional[bytes],
    ) -> bool:
        ranked = self._rank_leave_tracks(leave_tracks)
        snaps, full_fov_name, full_fov_size, attr_map = self._build_leave_snapshots(
            ranked, wall_ms, stream_ms, best_jpeg
        )
        payload = build_smart_detect_payload(
            dev_id,
            "leave",
            ranked,
            wall_ms,
            stream_ms,
            snapshots=snaps,
            full_fov_name=full_fov_name,
            full_fov_size=full_fov_size,
            attr_map=attr_map,
        )
        sent = self._send_ucp4("EventSmartDetect", payload)
        objs = sorted({str(d.get("objectType") or "") for d in payload.get("descriptors") or []})
        plated = sum(1 for d in payload.get("descriptors") or [] if d.get("name"))
        face_emb = sum(1 for v in (attr_map or {}).values() if v.get("faceEmbed"))
        colors = sum(1 for v in (attr_map or {}).values() if v.get("color"))
        zones = sorted((payload.get("zonesStatus") or {}).keys())
        print(
            f"[aiport] EventSmartDetect leave cam={dev_id} objs={objs} plated={plated} face_emb={face_emb} colors={colors} snaps={len(snaps)} zones={zones} ok={sent}",
            flush=True,
        )
        return sent

    def _emitter_loop(self) -> None:
        while not self._stop_evt.is_set():
            if self._stop_evt.wait(0.25):
                break
            if self.ai_engine is None:
                continue
            with self._lock:
                if not self._authenticated or not self._paired_cameras:
                    continue
                cams = [
                    (
                        dev_id,
                        set(cam["enabled_types"]),
                        list(cam.get("zones") or ()),
                        list(cam.get("exclude_zones") or ()),
                        cam.get("main_relay"),
                    )
                    for dev_id, cam in self._paired_cameras.items()
                ]

            lpr_ocr_on = bool(self.config_store.get().get("lpr_ocr_enabled", True))
            face_verifier_on = bool(getattr(self.ai_engine, "has_face_verifier", lambda: False)())
            tracks = self.ai_engine.get_active_tracks()
            now_mono = time.monotonic()
            fallback_wall_ms = int(time.time() * 1000.0) + self._clock_offset_ms
            fallback_stream_ms = max(0, int((now_mono - self._started_at) * 1000.0))

            for dev_id, enabled_types, cam_zones, cam_exclude_zones, main_relay in cams:
                if main_relay is not None and main_relay.last_wall_clock_ms > 0:
                    wall_ms, stream_ms = main_relay.current_clocks()
                else:
                    wall_ms, stream_ms = fallback_wall_ms, fallback_stream_ms
                type_matched = [t for t in tracks if str(t.get("protect_class") or "") in enabled_types]
                clean_tracks = filter_protect_tracks(
                    type_matched,
                    lpr_ocr_enabled=lpr_ocr_on,
                    face_embed_enabled=face_verifier_on,
                )
                matched = filter_tracks_by_zones(clean_tracks, cam_zones, cam_exclude_zones)
                cur_ids = {int(t.get("track_id", 0)) for t in matched}

                with self._lock:
                    st = self._emit_state.setdefault(
                        dev_id,
                        {
                            "active": False,
                            "started_mono": 0.0,
                            "last_emit": 0.0,
                            "empty_since": 0.0,
                            "last_tracks": [],
                            "event_tracks": {},
                            "best_jpeg": None,
                        },
                    )
                    was_active = bool(st["active"])
                    prev_ids = {int(t.get("track_id", 0)) for t in st["last_tracks"]}
                    prev_plates = {
                        int(t.get("track_id", 0)): str(t.get("plate_text") or "")
                        for t in st["last_tracks"]
                    }
                    last_emit = float(st["last_emit"])
                    started_mono = float(st.get("started_mono") or 0.0)

                cur_plates = {
                    int(t.get("track_id", 0)): str(t.get("plate_text") or "")
                    for t in matched
                }

                if matched:
                    with self._lock:
                        ev_map: Dict[int, Dict[str, Any]] = st["event_tracks"]
                        to_capture: List[Tuple[int, Dict[str, Any]]] = []
                        for tr in matched:
                            tid = int(tr.get("track_id", 0))
                            prev_ev = ev_map.get(tid)
                            tr_conf = float(tr.get("best_confidence") or tr.get("confidence", 0.0))
                            tr_plate = str(tr.get("plate_text") or "")
                            tr_face_q = int(tr.get("face_quality") or 0) if tr.get("face_embed") else 0
                            if prev_ev is None:
                                copied = dict(tr)
                                copied["best_wall_ms"] = wall_ms
                                copied["best_stream_ms"] = stream_ms
                                copied["last_seen_mono_ev"] = now_mono
                                ev_map[tid] = copied
                                to_capture.append((tid, copied))
                            else:
                                prev_ev["last_seen_mono_ev"] = now_mono
                                prev_ev["matched_zones"] = tr.get("matched_zones", prev_ev.get("matched_zones"))
                                prev_conf = float(prev_ev.get("best_confidence", 0.0))
                                prev_plate = str(prev_ev.get("plate_text") or "")
                                prev_face_q = int(prev_ev.get("face_quality") or 0) if prev_ev.get("face_embed") else 0
                                improved = tr_conf >= (prev_conf + 0.03)
                                new_plate = bool(tr_plate and tr_plate != prev_plate)
                                better_face = bool(tr.get("face_embed") and (not prev_ev.get("face_embed") or tr_face_q > prev_face_q))
                                if improved or new_plate or better_face or not prev_ev.get("_best_jpeg"):
                                    prev_ev["best_bbox"] = tr.get("best_bbox") or tr.get("bbox")
                                    prev_ev["best_confidence"] = max(prev_conf, tr_conf)
                                    prev_ev["best_wall_ms"] = wall_ms
                                    prev_ev["best_stream_ms"] = stream_ms
                                    if tr_plate:
                                        prev_ev["plate_text"] = tr_plate
                                        prev_ev["plate_confidence"] = tr.get("plate_confidence", tr_conf)
                                        prev_ev["plate_candidates"] = tr.get("plate_candidates")
                                    if better_face:
                                        prev_ev["face_embed"] = list(tr["face_embed"])
                                        prev_ev["face_quality"] = tr_face_q
                                        prev_ev["face_blurness"] = float(tr.get("face_blurness", 25.0))
                                        prev_ev["face_pose"] = dict(tr.get("face_pose") or {"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
                                    to_capture.append((tid, dict(tr)))
                        while len(ev_map) > 24:
                            victim_tid = min(
                                ev_map.keys(),
                                key=lambda k: (
                                    1 if (ev_map[k].get("plate_text") or ev_map[k].get("face_embed")) else 0,
                                    float(ev_map[k].get("best_confidence", 0.0)),
                                    float(ev_map[k].get("last_seen_mono_ev", 0.0)),
                                ),
                            )
                            ev_map.pop(victim_tid, None)
                        plate_departed = any(
                            bool(etr.get("plate_text"))
                            and tid not in cur_ids
                            and (now_mono - float(etr.get("last_seen_mono_ev", now_mono))) >= 1.5
                            for tid, etr in ev_map.items()
                        )
                        face_departed = any(
                            bool(etr.get("face_embed"))
                            and tid not in cur_ids
                            and (now_mono - float(etr.get("last_seen_mono_ev", now_mono))) >= 1.5
                            for tid, etr in ev_map.items()
                        )
                        leave_snapshot_tracks = list(ev_map.values())
                        best_jpeg_fallback = st.get("best_jpeg")

                    for tid, cap_tr in to_capture:
                        snap_bytes = self._capture_snapshot_bytes(cap_tr.get("best_mono"))
                        if snap_bytes:
                            with self._lock:
                                target_ev = st["event_tracks"].get(tid)
                                if target_ev is not None:
                                    target_ev["_best_jpeg"] = snap_bytes
                                if st.get("best_jpeg") is None or cap_tr.get("plate_text") or cap_tr.get("face_embed"):
                                    st["best_jpeg"] = snap_bytes

                    rollover_due = was_active and (
                        (started_mono > 0.0 and (now_mono - started_mono) >= 20.0)
                        or plate_departed
                        or face_departed
                    )

                    if rollover_due and leave_snapshot_tracks:
                        if self._emit_leave_event(dev_id, leave_snapshot_tracks, wall_ms, stream_ms, best_jpeg_fallback):
                            with self._lock:
                                self._events_emitted += 1
                                st["event_tracks"] = {
                                    int(t.get("track_id", 0)): st["event_tracks"].get(
                                        int(t.get("track_id", 0)),
                                        dict(t, best_wall_ms=wall_ms, best_stream_ms=stream_ms, last_seen_mono_ev=now_mono),
                                    )
                                    for t in matched
                                }
                                st["best_jpeg"] = None
                            enter_payload = build_smart_detect_payload(dev_id, "enter", matched, wall_ms, stream_ms)
                            if self._send_ucp4("EventSmartDetect", enter_payload):
                                with self._lock:
                                    st["active"] = True
                                    st["started_mono"] = now_mono
                                    st["last_emit"] = now_mono
                                    st["empty_since"] = 0.0
                                    st["last_tracks"] = list(matched)
                                    self._events_emitted += 1
                    elif not was_active:
                        payload = build_smart_detect_payload(dev_id, "enter", matched, wall_ms, stream_ms)
                        if self._send_ucp4("EventSmartDetect", payload):
                            with self._lock:
                                st["active"] = True
                                st["started_mono"] = now_mono
                                st["last_emit"] = now_mono
                                st["empty_since"] = 0.0
                                st["last_tracks"] = list(matched)
                                if st.get("best_jpeg") is None:
                                    st["best_jpeg"] = self._capture_snapshot_bytes(matched[0].get("best_mono"))
                                self._events_emitted += 1
                    elif cur_ids != prev_ids or cur_plates != prev_plates or (now_mono - last_emit) >= 1.0:
                        payload = build_smart_detect_payload(dev_id, "moving", matched, wall_ms, stream_ms)
                        if self._send_ucp4("EventSmartDetect", payload):
                            with self._lock:
                                st["last_emit"] = now_mono
                                st["empty_since"] = 0.0
                                st["last_tracks"] = list(matched)
                                self._events_emitted += 1
                elif was_active:
                    empty_since = float(st.get("empty_since") or 0.0)
                    if empty_since == 0.0:
                        with self._lock:
                            st["empty_since"] = now_mono
                    elif (now_mono - empty_since) >= 2.0:
                        with self._lock:
                            leave_tracks = list(st["event_tracks"].values()) or list(st.get("last_tracks") or [])
                            best_jpeg = st.get("best_jpeg")
                        if self._emit_leave_event(dev_id, leave_tracks, wall_ms, stream_ms, best_jpeg):
                            with self._lock:
                                st["active"] = False
                                st["started_mono"] = 0.0
                                st["empty_since"] = 0.0
                                st["last_tracks"] = []
                                st["event_tracks"] = {}
                                st["best_jpeg"] = None
                                st["last_emit"] = now_mono
                                self._events_emitted += 1

    def get_status(self) -> Dict[str, Any]:
        """Return sanitized runtime telemetry for `/status` and diagnostics."""
        cfg = self.config_store.get()
        st = self.state_store.snapshot()
        ctrl_host, ctrl_port = self._effective_controller()
        ctrl_label = f"{ctrl_host}:{ctrl_port}" if ctrl_host else ""
        with self._lock:
            cam_items = []
            for cid, cam in self._paired_cameras.items():
                mr = cam.get("main_relay")
                sr = cam.get("sub_relay")
                mr_st = mr.get_status() if mr is not None else {}
                sr_st = sr.get_status() if sr is not None else {}
                sinks = list(mr_st.get("connected_sinks") or []) + list(sr_st.get("connected_sinks") or [])
                relay_err = str(mr_st.get("last_error") or sr_st.get("last_error") or "")
                cam_items.append({
                    "device_id": cid,
                    "type": cam.get("type", "onvif"),
                    "width": cam.get("width", 0),
                    "height": cam.get("height", 0),
                    "fps": cam.get("fps", 0),
                    "enabled_types": sorted(cam.get("enabled_types") or ()),
                    "channels": sorted((cam.get("channels") or {}).keys()),
                    "relay": {
                        "main_bytes_sent": int(mr_st.get("bytes_sent", 0)),
                        "sub_bytes_sent": int(sr_st.get("bytes_sent", 0)),
                        "active_sinks": sinks,
                        "relay_error": relay_err,
                    },
                })
            paired = cam_items
            return {
                "enabled": bool(cfg.get("aiport_enabled", True)),
                "model": AIPORT_MODEL,
                "sysid": AIPORT_SYSID,
                "firmware_version": AIPORT_FIRMWARE_VERSION,
                "mac": str(st["mac"]),
                "device_id": str(st["device_id"]),
                "adopted": bool(st.get("adopted", False)),
                "connected": self._connected,
                "authenticated": self._authenticated,
                "controller_host": ctrl_label,
                "https_port": self._bound_https_port or int(cfg.get("aiport_https_port", 443)),
                "https_active": self._https_active,
                "discovery_active": self._discovery_active,
                "discovery_replies": self._discovery_replies,
                "paired_cameras": paired,
                "events_emitted": self._events_emitted,
                "last_error": self._last_error,
            }
