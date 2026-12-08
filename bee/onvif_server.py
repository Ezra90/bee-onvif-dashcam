#!/usr/bin/env python3
"""ONVIF Profile S server (:80 + :8080) & WS-Discovery (UDP :3702) for UniFi Protect & NVRs.

Architectural Context:
    Exposes the Bee's local MediaMTX RTSP main/sub streams and atomic JPEG
    snapshot via standard ONVIF Device (`tds`) and Media (`trt`) SOAP services
    plus UDP WS-Discovery multicast.

Purpose:
    Allows UniFi Protect, Frigate, Blue Iris, or Synology Surveillance Station to
    adopt and record the dashcam over local Wi-Fi with zero cloud dependencies.

Design Decisions:
    - Binds both the configured ONVIF port (`8080`) and standard HTTP port `80`
      (when free) so NVRs can adopt using either the bare IP or `IP:8080`.
    - Supports WS-Security `UsernameToken` (PasswordDigest & PasswordText),
      RFC 2617 HTTP Digest auth, and HTTP Basic auth to maximize NVR client
      compatibility.
    - Includes `xmlns:ter="http://www.onvif.org/ver10/error"` on all SOAP
      envelopes so 401 `ter:NotAuthorized` faults parse cleanly in strict XML
      clients.
"""

import base64
import datetime
import hashlib
import http.server
import os
import re
import secrets
import socket
import socketserver
import struct
import subprocess
import threading
import uuid
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Optional, Tuple

from config_store import ConfigStore

SNAPSHOT_PATH = "/dev/shm/bee_latest_snapshot.jpg" if os.path.isdir("/dev/shm") else "/tmp/bee_latest_snapshot.jpg"
DIGEST_REALM = "Bee-ONVIF"


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_first_text(root: ET.Element, target: str) -> Optional[str]:
    for el in root.iter():
        if _local_name(el.tag) == target and el.text is not None:
            return el.text.strip()
    return None


def _soap_envelope(body_xml: str, header_xml: str = "") -> bytes:
    hdr = f"<s:Header>{header_xml}</s:Header>" if header_xml else ""
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
        'xmlns:tds="http://www.onvif.org/ver10/device/wsdl" '
        'xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
        'xmlns:tev="http://www.onvif.org/ver10/events/wsdl" '
        'xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2" '
        'xmlns:wstop="http://docs.oasis-open.org/wsn/t-1" '
        'xmlns:wsa="http://www.w3.org/2005/08/addressing" '
        'xmlns:tns1="http://www.onvif.org/ver10/topics" '
        'xmlns:tt="http://www.onvif.org/ver10/schema" '
        'xmlns:ter="http://www.onvif.org/ver10/error">'
        f"{hdr}<s:Body>{body_xml}</s:Body>"
        "</s:Envelope>"
    )
    return xml.encode("utf-8")


def _iso_utc(ts: Optional[float] = None) -> str:
    t = ts if ts is not None else datetime.datetime.now(datetime.timezone.utc).timestamp()
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_duration(val: Optional[str], default_s: float = 5.0) -> float:
    """Parse basic ISO-8601 `PT...` duration strings into seconds."""
    s = (val or "").strip().upper()
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$", s)
    if not m or not any(m.groups()):
        return default_s
    hrs = float(m.group(1) or 0.0)
    mins = float(m.group(2) or 0.0)
    secs = float(m.group(3) or 0.0)
    total = hrs * 3600.0 + mins * 60.0 + secs
    return total if total > 0.0 else default_s


def _soap_fault(reason: str) -> bytes:
    body = (
        "<s:Fault>"
        "<s:Code><s:Value>s:Sender</s:Value>"
        "<s:Subcode><s:Value>ter:NotAuthorized</s:Value></s:Subcode></s:Code>"
        f'<s:Reason><s:Text xml:lang="en">{reason}</s:Text></s:Reason>'
        "</s:Fault>"
    )
    return _soap_envelope(body)


def _get_host_ip() -> str:
    try:
        res = subprocess.run(
            ["ip", "-4", "-o", "addr", "show", "dev", "wlp1s0f1"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)", res.stdout or "")
        if m:
            return m.group(1)
    except Exception:
        pass
    return "127.0.0.1"


def _get_mac_addr() -> str:
    try:
        with open("/sys/class/net/wlp1s0f1/address", "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return "00:00:00:00:00:00"


def _parse_digest_header(auth_hdr: str) -> Dict[str, str]:
    params: Dict[str, str] = {}
    body = auth_hdr.split(" ", 1)[1] if " " in auth_hdr else ""
    for m in re.finditer(r'([a-zA-Z0-9_-]+)=("([^"]*)"|([^,\s]+))', body):
        key = m.group(1).lower()
        val = m.group(3) if m.group(3) is not None else (m.group(4) or "")
        params[key] = val
    return params


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class OnvifServer:
    """Hosts ONVIF Device, Media & PullPoint Event SOAP services, /snapshot.jpg, and WS-Discovery."""

    def __init__(
        self,
        config_store: ConfigStore,
        get_dims_fn: Callable[[], Tuple[int, int]],
        event_engine: Optional[Any] = None,
    ) -> None:
        self.config_store = config_store
        self.get_dims_fn = get_dims_fn
        self.event_engine = event_engine
        self.host_ip = _get_host_ip()
        self.mac_addr = _get_mac_addr()
        self.device_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"bee-onvif-{self.mac_addr}"))
        self._servers: List[Tuple[int, _ThreadingHTTPServer]] = []
        self._threads: List[threading.Thread] = []
        self._wsd_sock: Optional[socket.socket] = None
        self._wsd_thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._primary_port = 8080
        self._subs_lock = threading.Lock()
        self._subs: Dict[str, Dict[str, Any]] = {}

    def get_subscriber_count(self) -> int:
        """Return count of active non-expired ONVIF PullPoint event subscriptions."""
        now_t = datetime.datetime.now(datetime.timezone.utc).timestamp()
        with self._subs_lock:
            expired = [sid for sid, meta in self._subs.items() if meta.get("expires_at", 0.0) <= now_t]
            for sid in expired:
                self._subs.pop(sid, None)
            return len(self._subs)

    def start(self) -> None:
        """Bind ONVIF HTTP servers (:8080 and optionally :80) and WS-Discovery listener."""
        cfg = self.config_store.get()
        cfg_port = int(cfg.get("onvif_port", 8080))
        enable_p80 = bool(cfg.get("onvif_enable_port_80", True))

        ports_to_bind = [cfg_port]
        if enable_p80 and cfg_port != 80:
            ports_to_bind.append(80)

        parent = self
        for bind_port in ports_to_bind:
            handler_cls = self._make_handler(bind_port)
            try:
                srv = _ThreadingHTTPServer(("0.0.0.0", bind_port), handler_cls)
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                self._servers.append((bind_port, srv))
                self._threads.append(th)
                if bind_port == 80:
                    self._primary_port = 80
            except OSError:
                # Port 80 may be unavailable in unprivileged tests; continue with cfg_port.
                if bind_port == cfg_port:
                    raise

        self._wsd_thread = threading.Thread(target=self._wsd_loop, daemon=True)
        self._wsd_thread.start()

    def _make_handler(self, listen_port: int) -> type:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.split("?", 1)[0] == "/snapshot.jpg":
                    if os.path.exists(SNAPSHOT_PATH):
                        with open(SNAPSHOT_PATH, "rb") as f:
                            data = f.read()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        self.send_response(503)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b""
                req_path = self.path.split("?", 1)[0]
                status, resp_bytes = parent._handle_soap(
                    self.headers, raw_body, self.headers.get("Host"), listen_port, req_path
                )
                self.send_response(status)
                if status == 401:
                    nonce = secrets.token_hex(12)
                    opaque = secrets.token_hex(8)
                    self.send_header(
                        "WWW-Authenticate",
                        f'Digest realm="{DIGEST_REALM}", qop="auth", nonce="{nonce}", opaque="{opaque}"',
                    )
                self.send_header("Content-Type", "application/soap+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

        return Handler

    def stop(self) -> None:
        """Shut down all ONVIF HTTP servers and close the WS-Discovery multicast socket."""
        self._stop_evt.set()
        for _, srv in self._servers:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        if self._wsd_sock is not None:
            try:
                self._wsd_sock.close()
            except Exception:
                pass

    def _check_auth(self, headers: Any, xml_root: ET.Element, method: str = "POST") -> bool:
        cfg = self.config_store.get()
        expected_user = str(cfg.get("onvif_user", "protect"))
        expected_pass = str(cfg.get("onvif_pass", ""))

        # 1) WS-Security UsernameToken in SOAP Header
        wsse_user = None
        wsse_pass = None
        wsse_type = ""
        wsse_nonce = None
        wsse_created = None
        for el in xml_root.iter():
            lname = _local_name(el.tag)
            if lname == "Username" and el.text:
                wsse_user = el.text.strip()
            elif lname == "Password" and el.text is not None:
                wsse_pass = el.text.strip()
                wsse_type = el.attrib.get("Type", "")
            elif lname == "Nonce" and el.text:
                wsse_nonce = el.text.strip()
            elif lname == "Created" and el.text:
                wsse_created = el.text.strip()

        if wsse_user is not None and wsse_pass is not None:
            if wsse_user != expected_user:
                return False
            if "PasswordDigest" in wsse_type and wsse_nonce and wsse_created:
                try:
                    nonce_raw = base64.b64decode(wsse_nonce)
                    digest = hashlib.sha1(nonce_raw + wsse_created.encode("utf-8") + expected_pass.encode("utf-8")).digest()
                    expected_digest = base64.b64encode(digest).decode("ascii")
                    return wsse_pass == expected_digest
                except Exception:
                    return False
            return wsse_pass == expected_pass

        auth_hdr = headers.get("Authorization", "") if headers else ""

        # 2) RFC 2617 HTTP Digest Auth
        if auth_hdr.lower().startswith("digest "):
            try:
                p = _parse_digest_header(auth_hdr)
                if p.get("username") != expected_user:
                    return False
                realm = p.get("realm", DIGEST_REALM)
                nonce = p.get("nonce", "")
                uri = p.get("uri", "")
                resp = p.get("response", "")
                ha1 = hashlib.md5(f"{expected_user}:{realm}:{expected_pass}".encode("utf-8")).hexdigest()
                ha2 = hashlib.md5(f"{method}:{uri}".encode("utf-8")).hexdigest()
                qop = p.get("qop", "")
                if qop:
                    nc = p.get("nc", "")
                    cnonce = p.get("cnonce", "")
                    expected_resp = hashlib.md5(f"{ha1}:{nonce}:{nc}:{cnonce}:{qop}:{ha2}".encode("utf-8")).hexdigest()
                else:
                    expected_resp = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode("utf-8")).hexdigest()
                return resp == expected_resp
            except Exception:
                return False

        # 3) HTTP Basic Auth
        if auth_hdr.lower().startswith("basic "):
            try:
                decoded = base64.b64decode(auth_hdr.split(" ", 1)[1]).decode("utf-8")
                u, p = decoded.split(":", 1)
                return u == expected_user and p == expected_pass
            except Exception:
                return False

        return False

    def _current_ip(self) -> str:
        ip = _get_host_ip()
        if ip != "127.0.0.1":
            self.host_ip = ip
        return self.host_ip

    def _handle_soap(
        self,
        headers: Any,
        raw_body: bytes,
        host_hdr: Optional[str],
        listen_port: int,
        request_path: str = "/onvif/device_service",
    ) -> Tuple[int, bytes]:
        try:
            root = ET.fromstring(raw_body)
        except Exception:
            return 400, _soap_fault("Malformed XML")

        body_el = None
        for el in root:
            if _local_name(el.tag) == "Body":
                body_el = el
                break
        if body_el is None or len(body_el) == 0:
            return 400, _soap_fault("Missing SOAP Body")

        action_el = body_el[0]
        action = _local_name(action_el.tag)

        cfg = self.config_store.get()
        rtsp_port = int(cfg.get("rtsp_port", 8554))
        cur_ip = self._current_ip()

        if host_hdr and not any(c.isspace() for c in host_hdr) and "/" not in host_hdr:
            base_http = f"http://{host_hdr}"
            bare_host = host_hdr.split(":", 1)[0]
        else:
            bare_host = cur_ip
            base_http = f"http://{cur_ip}" if listen_port == 80 else f"http://{cur_ip}:{listen_port}"

        if action == "GetSystemDateAndTime":
            now = datetime.datetime.now(datetime.timezone.utc)
            return 200, _soap_envelope(
                "<tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime>"
                "<tt:DateTimeType>NTP</tt:DateTimeType>"
                "<tt:DaylightSavings>false</tt:DaylightSavings>"
                "<tt:TimeZone><tt:TZ>UTC0</tt:TZ></tt:TimeZone>"
                "<tt:UTCDateTime>"
                f"<tt:Time><tt:Hour>{now.hour}</tt:Hour><tt:Minute>{now.minute}</tt:Minute><tt:Second>{now.second}</tt:Second></tt:Time>"
                f"<tt:Date><tt:Year>{now.year}</tt:Year><tt:Month>{now.month}</tt:Month><tt:Day>{now.day}</tt:Day></tt:Date>"
                "</tt:UTCDateTime>"
                "</tds:SystemDateAndTime></tds:GetSystemDateAndTimeResponse>"
            )

        if action == "GetCapabilities":
            return 200, _soap_envelope(
                "<tds:GetCapabilitiesResponse><tds:Capabilities>"
                f"<tt:Device><tt:XAddr>{base_http}/onvif/device_service</tt:XAddr>"
                "<tt:Network><tt:IPFilter>false</tt:IPFilter><tt:ZeroConfiguration>false</tt:ZeroConfiguration><tt:IPVersion6>false</tt:IPVersion6><tt:DynDNS>false</tt:DynDNS></tt:Network>"
                "<tt:System><tt:DiscoveryResolve>true</tt:DiscoveryResolve><tt:DiscoveryBye>false</tt:DiscoveryBye><tt:RemoteDiscovery>false</tt:RemoteDiscovery><tt:SystemBackup>false</tt:SystemBackup><tt:SystemLogging>false</tt:SystemLogging><tt:FirmwareUpgrade>false</tt:FirmwareUpgrade><tt:SupportedVersions><tt:Major>2</tt:Major><tt:Minor>40</tt:Minor></tt:SupportedVersions></tt:System>"
                "<tt:Security><tt:TLS1.1>false</tt:TLS1.1><tt:TLS1.2>false</tt:TLS1.2><tt:OnboardKeyGeneration>false</tt:OnboardKeyGeneration><tt:AccessPolicyConfig>false</tt:AccessPolicyConfig><tt:X.509Token>false</tt:X.509Token><tt:SAMLToken>false</tt:SAMLToken><tt:KerberosToken>false</tt:KerberosToken><tt:RELToken>false</tt:RELToken><tt:HttpDigest>true</tt:HttpDigest><tt:UsernameToken>true</tt:UsernameToken></tt:Security>"
                "</tt:Device>"
                f"<tt:Media><tt:XAddr>{base_http}/onvif/media_service</tt:XAddr>"
                "<tt:StreamingCapabilities><tt:RTPMulticast>false</tt:RTPMulticast><tt:RTP_TCP>true</tt:RTP_TCP><tt:RTP_RTSP_TCP>true</tt:RTP_RTSP_TCP></tt:StreamingCapabilities>"
                "</tt:Media>"
                f"<tt:Events><tt:XAddr>{base_http}/onvif/event_service</tt:XAddr>"
                "<tt:WSSubscriptionPolicySupport>false</tt:WSSubscriptionPolicySupport>"
                "<tt:WSPullPointSupport>true</tt:WSPullPointSupport>"
                "<tt:WSPausableSubscriptionManagerInterfaceSupport>false</tt:WSPausableSubscriptionManagerInterfaceSupport>"
                "</tt:Events>"
                "</tds:Capabilities></tds:GetCapabilitiesResponse>"
            )

        if action == "GetServices":
            include_cap = (_find_first_text(action_el, "IncludeCapability") or "").lower() == "true"
            dev_cap = (
                "<tds:Capabilities>"
                '<tds:Network IPFilter="false" ZeroConfiguration="false" IPVersion6="false" DynDNS="false"/>'
                '<tds:Security TLS1.0="false" TLS1.1="false" TLS1.2="false" UsernameToken="true" HttpDigest="true"/>'
                "</tds:Capabilities>"
                if include_cap
                else ""
            )
            media_cap = (
                "<tds:Capabilities>"
                '<trt:Capabilities SnapshotUri="true" Rotation="false" VideoSourceMode="false" OSD="false"/>'
                "</tds:Capabilities>"
                if include_cap
                else ""
            )
            evt_cap = (
                "<tds:Capabilities>"
                '<tev:Capabilities WSSubscriptionPolicySupport="false" WSPullPointSupport="true" '
                'WSPausableSubscriptionManagerInterfaceSupport="false" MaxNotificationProducers="4" MaxPullPoints="8"/>'
                "</tds:Capabilities>"
                if include_cap
                else ""
            )
            return 200, _soap_envelope(
                "<tds:GetServicesResponse>"
                f"<tds:Service><tds:Namespace>http://www.onvif.org/ver10/device/wsdl</tds:Namespace><tds:XAddr>{base_http}/onvif/device_service</tds:XAddr>{dev_cap}<tds:Version><tt:Major>2</tt:Major><tt:Minor>40</tt:Minor></tds:Version></tds:Service>"
                f"<tds:Service><tds:Namespace>http://www.onvif.org/ver10/media/wsdl</tds:Namespace><tds:XAddr>{base_http}/onvif/media_service</tds:XAddr>{media_cap}<tds:Version><tt:Major>2</tt:Major><tt:Minor>40</tt:Minor></tds:Version></tds:Service>"
                f"<tds:Service><tds:Namespace>http://www.onvif.org/ver10/events/wsdl</tds:Namespace><tds:XAddr>{base_http}/onvif/event_service</tds:XAddr>{evt_cap}<tds:Version><tt:Major>2</tt:Major><tt:Minor>40</tt:Minor></tds:Version></tds:Service>"
                "</tds:GetServicesResponse>"
            )

        if not self._check_auth(headers, root, "POST"):
            return 401, _soap_fault("Authentication required")

        w, h = self.get_dims_fn()
        fps = int(cfg.get("fps", 20))
        bitrate = int(cfg.get("bitrate_kbps", 6000))
        sub_bitrate = int(cfg.get("sub_bitrate_kbps", 500))
        label = str(cfg.get("label", "Front Dashcam"))

        if action == "GetDeviceInformation":
            return 200, _soap_envelope(
                "<tds:GetDeviceInformationResponse>"
                "<tds:Manufacturer>Hivemapper</tds:Manufacturer>"
                "<tds:Model>Bee-ONVIF</tds:Model>"
                "<tds:FirmwareVersion>1.1.0</tds:FirmwareVersion>"
                f"<tds:SerialNumber>{self.mac_addr.replace(':', '')}</tds:SerialNumber>"
                "<tds:HardwareId>OAK-SOM-Pro-S3</tds:HardwareId>"
                "</tds:GetDeviceInformationResponse>"
            )

        if action == "GetHostname":
            return 200, _soap_envelope(
                "<tds:GetHostnameResponse><tds:HostnameInformation>"
                f"<tt:FromDHCP>true</tt:FromDHCP><tt:Name>{label}</tt:Name>"
                "</tds:HostnameInformation></tds:GetHostnameResponse>"
            )

        if action == "GetNetworkInterfaces":
            return 200, _soap_envelope(
                '<tds:GetNetworkInterfacesResponse><tds:NetworkInterfaces token="wlp1s0f1">'
                "<tt:Enabled>true</tt:Enabled>"
                f"<tt:Info><tt:Name>wlp1s0f1</tt:Name><tt:HwAddress>{self.mac_addr}</tt:HwAddress><tt:MTU>1500</tt:MTU></tt:Info>"
                f"<tt:IPv4><tt:Enabled>true</tt:Enabled><tt:Config><tt:FromDHCP><tt:Address>{cur_ip}</tt:Address><tt:PrefixLength>24</tt:PrefixLength></tt:FromDHCP><tt:DHCP>true</tt:DHCP></tt:Config></tt:IPv4>"
                "</tds:NetworkInterfaces></tds:GetNetworkInterfacesResponse>"
            )

        if action == "GetScopes":
            return 200, _soap_envelope(
                "<tds:GetScopesResponse>"
                "<tds:Scopes><tt:ScopeDef>Fixed</tt:ScopeDef><tt:ScopeItem>onvif://www.onvif.org/type/video_encoder</tt:ScopeItem></tds:Scopes>"
                "<tds:Scopes><tt:ScopeDef>Fixed</tt:ScopeDef><tt:ScopeItem>onvif://www.onvif.org/Profile/Streaming</tt:ScopeItem></tds:Scopes>"
                f"<tds:Scopes><tt:ScopeDef>Configurable</tt:ScopeDef><tt:ScopeItem>onvif://www.onvif.org/name/{label.replace(' ', '_')}</tt:ScopeItem></tds:Scopes>"
                "</tds:GetScopesResponse>"
            )

        def profile_xml(tag_name: str, token: str, name: str, vec_token: str, pw: int, ph: int, pfps: int, pbr: int) -> str:
            return (
                f'<{tag_name} token="{token}" fixed="true">'
                f"<tt:Name>{name}</tt:Name>"
                '<tt:VideoSourceConfiguration token="VideoSourceConfig_1">'
                "<tt:Name>VideoSourceConfig_1</tt:Name><tt:UseCount>2</tt:UseCount>"
                "<tt:SourceToken>VideoSource_1</tt:SourceToken>"
                f'<tt:Bounds x="0" y="0" width="{w}" height="{h}"/>'
                "</tt:VideoSourceConfiguration>"
                f'<tt:VideoEncoderConfiguration token="{vec_token}">'
                f"<tt:Name>{vec_token}</tt:Name><tt:UseCount>1</tt:UseCount>"
                "<tt:Encoding>H264</tt:Encoding>"
                f"<tt:Resolution><tt:Width>{pw}</tt:Width><tt:Height>{ph}</tt:Height></tt:Resolution>"
                "<tt:Quality>5</tt:Quality>"
                f"<tt:RateControl><tt:FrameRateLimit>{pfps}</tt:FrameRateLimit><tt:EncodingInterval>1</tt:EncodingInterval><tt:BitrateLimit>{pbr}</tt:BitrateLimit></tt:RateControl>"
                f"<tt:H264><tt:GovLength>{pfps}</tt:GovLength><tt:H264Profile>Main</tt:H264Profile></tt:H264>"
                "<tt:Multicast><tt:Address><tt:Type>IPv4</tt:Type><tt:IPv4Address>0.0.0.0</tt:IPv4Address></tt:Address><tt:Port>0</tt:Port><tt:TTL>1</tt:TTL><tt:AutoStart>false</tt:AutoStart></tt:Multicast>"
                "<tt:SessionTimeout>PT60S</tt:SessionTimeout>"
                "</tt:VideoEncoderConfiguration>"
                f"</{tag_name}>"
            )

        if action == "GetProfiles":
            p_main = profile_xml("trt:Profiles", "Profile_Main", "MainStream", "VideoEncoderConfig_Main", w, h, fps, bitrate)
            p_sub = profile_xml("trt:Profiles", "Profile_Sub", "SubStream", "VideoEncoderConfig_Sub", 640, 360, 15, sub_bitrate)
            return 200, _soap_envelope(f"<trt:GetProfilesResponse>{p_main}{p_sub}</trt:GetProfilesResponse>")

        if action == "GetProfile":
            tok = _find_first_text(action_el, "ProfileToken") or "Profile_Main"
            if tok == "Profile_Sub":
                p = profile_xml("trt:Profile", "Profile_Sub", "SubStream", "VideoEncoderConfig_Sub", 640, 360, 15, sub_bitrate)
            else:
                p = profile_xml("trt:Profile", "Profile_Main", "MainStream", "VideoEncoderConfig_Main", w, h, fps, bitrate)
            return 200, _soap_envelope(f"<trt:GetProfileResponse>{p}</trt:GetProfileResponse>")

        if action == "GetVideoSources":
            return 200, _soap_envelope(
                '<trt:GetVideoSourcesResponse><trt:VideoSources token="VideoSource_1">'
                f"<tt:Framerate>{fps}</tt:Framerate>"
                f"<tt:Resolution><tt:Width>{w}</tt:Width><tt:Height>{h}</tt:Height></tt:Resolution>"
                "</trt:VideoSources></trt:GetVideoSourcesResponse>"
            )

        if action == "GetVideoSourceConfigurations":
            return 200, _soap_envelope(
                '<trt:GetVideoSourceConfigurationsResponse><trt:Configurations token="VideoSourceConfig_1">'
                "<tt:Name>VideoSourceConfig_1</tt:Name><tt:UseCount>2</tt:UseCount>"
                "<tt:SourceToken>VideoSource_1</tt:SourceToken>"
                f'<tt:Bounds x="0" y="0" width="{w}" height="{h}"/>'
                "</trt:Configurations></trt:GetVideoSourceConfigurationsResponse>"
            )

        if action in ("GetVideoEncoderConfigurations", "GetVideoEncoderConfiguration"):
            tok = _find_first_text(action_el, "ConfigurationToken")

            def vec(vtok: str, vw: int, vh: int, vfps: int, vbr: int) -> str:
                tag = "trt:Configuration" if action == "GetVideoEncoderConfiguration" else "trt:Configurations"
                return (
                    f'<{tag} token="{vtok}"><tt:Name>{vtok}</tt:Name><tt:UseCount>1</tt:UseCount>'
                    "<tt:Encoding>H264</tt:Encoding>"
                    f"<tt:Resolution><tt:Width>{vw}</tt:Width><tt:Height>{vh}</tt:Height></tt:Resolution>"
                    "<tt:Quality>5</tt:Quality>"
                    f"<tt:RateControl><tt:FrameRateLimit>{vfps}</tt:FrameRateLimit><tt:EncodingInterval>1</tt:EncodingInterval><tt:BitrateLimit>{vbr}</tt:BitrateLimit></tt:RateControl>"
                    f"<tt:H264><tt:GovLength>{vfps}</tt:GovLength><tt:H264Profile>Main</tt:H264Profile></tt:H264>"
                    "<tt:SessionTimeout>PT60S</tt:SessionTimeout>"
                    f"</{tag}>"
                )

            if action == "GetVideoEncoderConfiguration":
                body = (
                    vec("VideoEncoderConfig_Sub", 640, 360, 15, sub_bitrate)
                    if tok == "VideoEncoderConfig_Sub"
                    else vec("VideoEncoderConfig_Main", w, h, fps, bitrate)
                )
                return 200, _soap_envelope(f"<trt:GetVideoEncoderConfigurationResponse>{body}</trt:GetVideoEncoderConfigurationResponse>")
            body = vec("VideoEncoderConfig_Main", w, h, fps, bitrate) + vec("VideoEncoderConfig_Sub", 640, 360, 15, sub_bitrate)
            return 200, _soap_envelope(f"<trt:GetVideoEncoderConfigurationsResponse>{body}</trt:GetVideoEncoderConfigurationsResponse>")

        if action == "GetVideoEncoderConfigurationOptions":
            return 200, _soap_envelope(
                "<trt:GetVideoEncoderConfigurationOptionsResponse><trt:Options>"
                "<tt:QualityRange><tt:Min>1</tt:Min><tt:Max>10</tt:Max></tt:QualityRange>"
                "<tt:H264>"
                "<tt:ResolutionsAvailable><tt:Width>3840</tt:Width><tt:Height>2160</tt:Height></tt:ResolutionsAvailable>"
                "<tt:ResolutionsAvailable><tt:Width>2560</tt:Width><tt:Height>1440</tt:Height></tt:ResolutionsAvailable>"
                "<tt:ResolutionsAvailable><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height></tt:ResolutionsAvailable>"
                "<tt:ResolutionsAvailable><tt:Width>1280</tt:Width><tt:Height>720</tt:Height></tt:ResolutionsAvailable>"
                "<tt:ResolutionsAvailable><tt:Width>640</tt:Width><tt:Height>360</tt:Height></tt:ResolutionsAvailable>"
                "<tt:GovLengthRange><tt:Min>5</tt:Min><tt:Max>60</tt:Max></tt:GovLengthRange>"
                "<tt:FrameRateRange><tt:Min>5</tt:Min><tt:Max>30</tt:Max></tt:FrameRateRange>"
                "<tt:EncodingIntervalRange><tt:Min>1</tt:Min><tt:Max>1</tt:Max></tt:EncodingIntervalRange>"
                "<tt:H264ProfilesSupported>Main</tt:H264ProfilesSupported>"
                "</tt:H264>"
                "</trt:Options></trt:GetVideoEncoderConfigurationOptionsResponse>"
            )

        if action == "GetStreamUri":
            tok = _find_first_text(action_el, "ProfileToken") or "Profile_Main"
            stream_name = "sub" if tok == "Profile_Sub" else "main"
            uri = f"rtsp://{bare_host}:{rtsp_port}/{stream_name}"
            return 200, _soap_envelope(
                "<trt:GetStreamUriResponse><trt:MediaUri>"
                f"<tt:Uri>{uri}</tt:Uri>"
                "<tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>"
                "<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot>"
                "<tt:Timeout>PT60S</tt:Timeout>"
                "</trt:MediaUri></trt:GetStreamUriResponse>"
            )

        if action == "GetSnapshotUri":
            uri = f"{base_http}/snapshot.jpg"
            return 200, _soap_envelope(
                "<trt:GetSnapshotUriResponse><trt:MediaUri>"
                f"<tt:Uri>{uri}</tt:Uri>"
                "<tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>"
                "<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot>"
                "<tt:Timeout>PT60S</tt:Timeout>"
                "</trt:MediaUri></trt:GetSnapshotUriResponse>"
            )

        if action == "GetEventProperties":
            return 200, _soap_envelope(
                "<tev:GetEventPropertiesResponse>"
                "<tev:TopicNamespaceLocation>http://www.onvif.org/onvif/ver10/topics/topicns.xml</tev:TopicNamespaceLocation>"
                "<wsnt:FixedTopicSet>true</wsnt:FixedTopicSet>"
                "<wstop:TopicSet>"
                "<tns1:VideoSource><tns1:MotionAlarm wstop:topic=\"true\">"
                "<tt:MessageDescription IsProperty=\"true\">"
                "<tt:Source><tt:SimpleItemDescription Name=\"Source\" Type=\"tt:ReferenceToken\"/></tt:Source>"
                "<tt:Data><tt:SimpleItemDescription Name=\"State\" Type=\"xs:boolean\"/></tt:Data>"
                "</tt:MessageDescription>"
                "</tns1:MotionAlarm></tns1:VideoSource>"
                "<tns1:RuleEngine><tns1:CellMotionDetector><tns1:Motion wstop:topic=\"true\">"
                "<tt:MessageDescription IsProperty=\"true\">"
                "<tt:Source>"
                "<tt:SimpleItemDescription Name=\"VideoSourceConfigurationToken\" Type=\"tt:ReferenceToken\"/>"
                "<tt:SimpleItemDescription Name=\"VideoAnalyticsConfigurationToken\" Type=\"tt:ReferenceToken\"/>"
                "<tt:SimpleItemDescription Name=\"Rule\" Type=\"xs:string\"/>"
                "</tt:Source>"
                "<tt:Data><tt:SimpleItemDescription Name=\"IsMotion\" Type=\"xs:boolean\"/></tt:Data>"
                "</tt:MessageDescription>"
                "</tns1:Motion></tns1:CellMotionDetector></tns1:RuleEngine>"
                "</wstop:TopicSet>"
                "<wsnt:TopicExpressionDialect>http://www.onvif.org/ver10/tev/topicExpression/ConcreteSet</wsnt:TopicExpressionDialect>"
                "<wsnt:TopicExpressionDialect>http://docs.oasis-open.org/wsn/t-1/TopicExpression/Concrete</wsnt:TopicExpressionDialect>"
                "<tev:MessageContentFilterDialect>http://www.onvif.org/ver10/tev/messageContentFilter/ItemFilter</tev:MessageContentFilterDialect>"
                "<tev:MessageContentSchemaLocation>http://www.onvif.org/onvif/ver10/schema/onvif.xsd</tev:MessageContentSchemaLocation>"
                "</tev:GetEventPropertiesResponse>"
            )

        if action == "CreatePullPointSubscription":
            ttl = max(30.0, min(300.0, _parse_iso_duration(_find_first_text(action_el, "InitialTerminationTime"), 60.0)))
            now_t = datetime.datetime.now(datetime.timezone.utc).timestamp()
            term_t = now_t + ttl
            sub_id = f"sub-{secrets.token_hex(8)}"
            with self._subs_lock:
                # Prune stale subscriptions first to keep memory bounded
                stale = [k for k, v in self._subs.items() if v.get("expires_at", 0.0) <= now_t]
                for k in stale:
                    self._subs.pop(k, None)
                self._subs[sub_id] = {"last_seq": -1, "expires_at": term_t, "needs_init": True}
            return 200, _soap_envelope(
                "<tev:CreatePullPointSubscriptionResponse>"
                f"<tev:SubscriptionReference><wsa:Address>{base_http}/onvif/subscription/{sub_id}</wsa:Address></tev:SubscriptionReference>"
                f"<wsnt:CurrentTime>{_iso_utc(now_t)}</wsnt:CurrentTime>"
                f"<wsnt:TerminationTime>{_iso_utc(term_t)}</wsnt:TerminationTime>"
                "</tev:CreatePullPointSubscriptionResponse>"
            )

        if action == "PullMessages":
            sub_id = request_path.rsplit("/", 1)[-1] if "/onvif/subscription/" in request_path else ""
            timeout_s = max(0.2, min(10.0, _parse_iso_duration(_find_first_text(action_el, "Timeout"), 5.0)))
            now_t = datetime.datetime.now(datetime.timezone.utc).timestamp()

            with self._subs_lock:
                sub = self._subs.get(sub_id)
                if sub is None:
                    sub = {"last_seq": -1, "expires_at": now_t + 60.0, "needs_init": True}
                    if sub_id:
                        self._subs[sub_id] = sub
                needs_init = bool(sub.get("needs_init", False))
                last_seq = int(sub.get("last_seq", -1))

            if self.event_engine is not None:
                if needs_init:
                    seq, active, _ = self.event_engine.get_current_state()
                else:
                    seq, active, _ = self.event_engine.wait_for_change(last_seq, timeout_s)
            else:
                seq, active = 0, False

            emit = needs_init or (seq != last_seq)
            prop_op = "Initialized" if needs_init else "Changed"
            now_t = datetime.datetime.now(datetime.timezone.utc).timestamp()
            term_t = now_t + 60.0
            with self._subs_lock:
                if sub_id in self._subs:
                    self._subs[sub_id]["last_seq"] = seq
                    self._subs[sub_id]["needs_init"] = False
                    self._subs[sub_id]["expires_at"] = term_t

            msgs_xml = ""
            if emit:
                val_str = "true" if active else "false"
                utc_str = _iso_utc(now_t)
                msgs_xml = (
                    "<wsnt:NotificationMessage>"
                    '<wsnt:Topic Dialect="http://www.onvif.org/ver10/tev/topicExpression/ConcreteSet">'
                    "tns1:VideoSource/MotionAlarm</wsnt:Topic>"
                    "<wsnt:Message>"
                    f'<tt:Message UtcTime="{utc_str}" PropertyOperation="{prop_op}">'
                    '<tt:Source><tt:SimpleItem Name="Source" Value="VideoSource_1"/></tt:Source>'
                    f'<tt:Data><tt:SimpleItem Name="State" Value="{val_str}"/></tt:Data>'
                    "</tt:Message></wsnt:Message></wsnt:NotificationMessage>"
                    "<wsnt:NotificationMessage>"
                    '<wsnt:Topic Dialect="http://www.onvif.org/ver10/tev/topicExpression/ConcreteSet">'
                    "tns1:RuleEngine/CellMotionDetector/Motion</wsnt:Topic>"
                    "<wsnt:Message>"
                    f'<tt:Message UtcTime="{utc_str}" PropertyOperation="{prop_op}">'
                    "<tt:Source>"
                    '<tt:SimpleItem Name="VideoSourceConfigurationToken" Value="VideoSourceConfig_1"/>'
                    '<tt:SimpleItem Name="VideoAnalyticsConfigurationToken" Value="VideoAnalyticsConfig_1"/>'
                    '<tt:SimpleItem Name="Rule" Value="MyMotionDetectorRule"/>'
                    "</tt:Source>"
                    f'<tt:Data><tt:SimpleItem Name="IsMotion" Value="{val_str}"/></tt:Data>'
                    "</tt:Message></wsnt:Message></wsnt:NotificationMessage>"
                )

            return 200, _soap_envelope(
                "<tev:PullMessagesResponse>"
                f"<tev:CurrentTime>{_iso_utc(now_t)}</tev:CurrentTime>"
                f"<tev:TerminationTime>{_iso_utc(term_t)}</tev:TerminationTime>"
                f"{msgs_xml}"
                "</tev:PullMessagesResponse>"
            )

        if action == "Renew":
            sub_id = request_path.rsplit("/", 1)[-1] if "/onvif/subscription/" in request_path else ""
            ttl = max(30.0, min(300.0, _parse_iso_duration(_find_first_text(action_el, "TerminationTime"), 60.0)))
            now_t = datetime.datetime.now(datetime.timezone.utc).timestamp()
            term_t = now_t + ttl
            with self._subs_lock:
                if sub_id in self._subs:
                    self._subs[sub_id]["expires_at"] = term_t
            return 200, _soap_envelope(
                "<wsnt:RenewResponse>"
                f"<wsnt:TerminationTime>{_iso_utc(term_t)}</wsnt:TerminationTime>"
                f"<wsnt:CurrentTime>{_iso_utc(now_t)}</wsnt:CurrentTime>"
                "</wsnt:RenewResponse>"
            )

        if action == "Unsubscribe":
            sub_id = request_path.rsplit("/", 1)[-1] if "/onvif/subscription/" in request_path else ""
            with self._subs_lock:
                self._subs.pop(sub_id, None)
            return 200, _soap_envelope("<wsnt:UnsubscribeResponse/>")

        if action == "SetSynchronizationPoint":
            sub_id = request_path.rsplit("/", 1)[-1] if "/onvif/subscription/" in request_path else ""
            with self._subs_lock:
                if sub_id in self._subs:
                    self._subs[sub_id]["needs_init"] = True
            return 200, _soap_envelope("<tev:SetSynchronizationPointResponse/>")

        return 200, _soap_envelope(f"<{action}Response/>")

    def _wsd_loop(self) -> None:
        mcast_grp = "239.255.255.250"
        mcast_port = 3702
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", mcast_port))
            mreq = struct.pack("4sl", socket.inet_aton(mcast_grp), socket.INADDR_ANY)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            sock.settimeout(1.0)
            self._wsd_sock = sock
        except Exception:
            sock.close()
            return

        while not self._stop_evt.is_set():
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except Exception:
                break
            try:
                root = ET.fromstring(data)
                msg_id = _find_first_text(root, "MessageID") or f"uuid:{uuid.uuid4()}"
                is_probe = any(_local_name(el.tag) == "Probe" for el in root.iter())
                if not is_probe:
                    continue
                cfg = self.config_store.get()
                port = self._primary_port or int(cfg.get("onvif_port", 8080))
                cur_ip = self._current_ip()
                label = str(cfg.get("label", "Front Dashcam")).replace(" ", "_")
                xaddr = f"http://{cur_ip}/onvif/device_service" if port == 80 else f"http://{cur_ip}:{port}/onvif/device_service"
                resp = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
                    'xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
                    'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
                    'xmlns:dn="http://www.onvif.org/ver10/network/wsdl" '
                    'xmlns:tds="http://www.onvif.org/ver10/device/wsdl">'
                    "<s:Header>"
                    f"<a:MessageID>uuid:{uuid.uuid4()}</a:MessageID>"
                    f"<a:RelatesTo>{msg_id}</a:RelatesTo>"
                    "<a:To>http://schemas.xmlsoap.org/ws/2004/08/addressing/role/anonymous</a:To>"
                    "<a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/ProbeMatches</a:Action>"
                    "</s:Header>"
                    "<s:Body><d:ProbeMatches><d:ProbeMatch>"
                    f"<a:EndpointReference><a:Address>urn:uuid:{self.device_uuid}</a:Address></a:EndpointReference>"
                    "<d:Types>dn:NetworkVideoTransmitter tds:Device</d:Types>"
                    f"<d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/Profile/Streaming onvif://www.onvif.org/name/{label} onvif://www.onvif.org/hardware/Bee</d:Scopes>"
                    f"<d:XAddrs>{xaddr}</d:XAddrs>"
                    "<d:MetadataVersion>1</d:MetadataVersion>"
                    "</d:ProbeMatch></d:ProbeMatches></s:Body></s:Envelope>"
                ).encode("utf-8")
                sock.sendto(resp, addr)
            except Exception:
                continue
