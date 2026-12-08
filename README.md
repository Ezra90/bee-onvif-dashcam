# bee-onvif-dashcam

Turn a **Hivemapper / Bee Maps "Bee"** dashcam (Luxonis `OAK-SOM-Pro-S3`) into a completely self-hosted, privacy-first **ONVIF Profile S + RTSP dashcam** with a burned-in **UniFi-style GPS, street name, suburb, and posted speed-limit OSD** — zero cloud dependency, zero external USB flash drive, and full **Home Assistant** remote control.

> **Topics / Tags:** `hivemapper` `beemaps` `beemapper` `hivemapper-bee` `dashcam` `unifi-protect` `onvif` `rtsp` `mediamtx` `depthai` `luxonis` `home-assistant` `osd` `gps` `openstreetmap` `geofabrik` `self-hosted`

---

## Why This Exists

With crypto mapping rewards increasingly impractical for everyday driving — and external USB sticks prone to wear/disconnects under continuous vehicle writes — the Bee hardware itself remains an impressive compact Linux dashcam: **Sony IMX412 4K sensor**, **hardware H.264 VPU**, **u-blox GNSS**, and **51 GB writable eMMC**.

This project replaces the stock cloud upload daemons with a lightweight local stack that streams directly over Wi-Fi to **UniFi Protect**, **Frigate**, **Blue Iris**, or **Synology Surveillance Station**, burning real-time telemetry directly onto the video frames while letting you adjust everything live from **Home Assistant**.

![Sanitized OSD Overlay Preview](screenshots/osd-preview.jpg)

---

## Architecture

```mermaid
flowchart LR
  CAM["IMX412 + CAM_B/C FSYNC\n(DepthAI VPU)"] -->|NV12 Raw Frame| OSD["bee_osd.py\nUniFi Pill Overlay"]
  GPS["hivemapper-data-logger\n(GNSS + SPI IMU via Redis)"] --> OSD
  GPS --> EVT["event_engine.py\nG-Force Alarms & Solar AE"]
  DB["Offline SQLite Grid\n(/data/bee-onvif/roads.db)"] --> OSD
  OSD -->|XLink H.264 Enc + 640x360 Sub| MTX["MediaMTX\nRTSP TCP :8554 (/main, /sub)"]
  EVT --> ONVIF
  MTX --> ONVIF["ONVIF Profile S + PullPoint Events\n(:80 & :8080, /snapshot.jpg)"]
  ONVIF --> NVR["UniFi Protect / Frigate / NVR\n(Local or WireGuard / Teleport VPN)"]
  HA["Home Assistant (Optional)\n(bee_dashcam.yaml)"] -->|X-Bee-Token :8085| API["api_server.py\nConfig, Adoption Info, Wi-Fi, Maps"]
  API --> OSD
```

---

## Features

- **Local & Remote-VPN ONVIF Profile S + PullPoint Motion Events:** Dual-port ONVIF HTTP (`:80` + `:8080`), WS-Discovery (UDP `:3702`), WS-Security (`PasswordDigest` & `PasswordText`), HTTP Digest & Basic auth, plus MediaMTX RTSP TCP (`/main` + `/sub` 640×360). Works over routed cellular/WireGuard/UniFi Teleport VPN tunnels for remote NVR adoption.
- **100% Standalone Zero-HA Operation:**
  - **Autonomous SPI IMU G-Force Events (`event_engine.py`):** Decodes `ImuData` protobuf frames from localhost Redis, learns any windshield mount angle adaptively, and emits standard ONVIF `MotionAlarm` & `CellMotionDetector/Motion` PullPoint notifications on braking/cornering/impact spikes (`>= 0.65g` configurable).
  - **Autonomous GPS Solar Day/Night Exposure:** Computes live solar elevation angle directly from GNSS coordinates + UTC (using u-blox GNSS UTC even before NTP sync) so Day/Night EV compensation switches cleanly anywhere offline.
- **UniFi-Style Translucent OSD:** Anti-aliased `LiberationSans-Bold` text inside a rounded dark translucent pill with live **date/time** (IANA or `UTC±` timezone, with automatic u-blox **GNSS UTC fallback** if cold-booting offline without NTP), **camera label**, **GPS speed + posted speed limit** (`km/h` or `mph`, with optional **Speeding Highlight** tinting >5 over), **nearest road + suburb/town**, and **GPS coordinates**. Tunnel/underground safe (`-- km/h` + `No GPS signal` when GNSS goes stale >3s).
- **100% Offline Road & Speed-Limit Database:** Compiles Geofabrik OpenStreetMap GeoPackages (`.gpkg.zip`) directly on the Bee into a compact spatial grid SQLite DB (`~40 MB` for one state, `~206 MB` for all of Australia / 1.43M roads) with `<20 ms` lookup latency and presets for AU, NZ, UK, US states, EU, and Canada (plus custom Geofabrik regions).
- **Home Assistant Integration & Zero-HACS Dashboard (Optional Control Plane):**
  - Ignition-aware polling script (`bee_dashcam_poll.py`) that emits clean JSON (`Ignition Off`) without log spam when parked, plus automatic `?u=` snapshot cache-busting.
  - **Auto-Pulled NVR / UniFi Protect Adoption Card:** Automatically fetches and displays ONVIF `IP:Port`, `Username`, a **60s auto-hiding `Reveal ONVIF Password`** toggle, and `rtsp://` main/sub URLs right after install.
  - Dynamic **Device IP** input in the UI (follow DHCP/static IP changes with zero HA restart).
  - **Live Wi-Fi Scanner & Fail-Safe Switcher:** Non-disruptive `wpa_cli` SSID scan in HA (flags `WPA2/WPA3!` transition APs), promotes the new SSID to primary (`priority=10`), demotes the active SSID to secondary (`priority=5`), clears the password field, and runs a **45-second connectivity watchdog** on the Bee with automatic rollback & HA confirmation notification.
  - **Config Checksum & Sync Verification:** Computes an 8-char SHA-256 `config_hash` on the Bee, echoes active config back to Home Assistant (`Synced ✓` / `Pending Sync (Parked)` / `Out of Sync` with mismatched field list), provides **Force Sync to Bee** / **Pull Settings From Bee**, and gates **Apply Wi-Fi** & **Reboot** behind a **60s auto-relocking Safety Guard**.
  - **Mount & Style Flexibility:** Live `rotate_180` camera flip for upside-down mounts and selectable **OSD Pill Style** (`translucent` / `solid` / `minimal`).
  - **Embedded Reliability & Flash Protection:** Zero-copy NV12 OSD stamping, RAM-backed (`/dev/shm`) async JPEG snapshots (zero eMMC wear), automatic 7-day cleanup of legacy `/data/recording/` archives, 82 °C onboard thermal auto-throttle, 90s Wi-Fi recovery watchdog, and resumable Geofabrik download caching.
  - Helper edits made while the vehicle is off auto-sync on the next ignition boot.

---

## Verified Performance & Thermal Benchmarks

Measured live on `OAK-SOM-Pro-S3` (Keem Bay ARM64, ambient indoor bench):

| Mode | Resolution | Measured FPS | Bitrate | SoC Temp | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1080p_osd` (Default)** | `1920x1080` + `640x360` sub | **~14–15 fps** | 4–6 Mbps | **47–51 °C** | Crisp live OSD, ~15 °C cooler than stock daemons (~62.7 °C) |
| **`1440p_osd`** | `2560x1440` + `640x360` sub | **~9–10 fps** | 6–8 Mbps | ~50 °C | Extra plate detail with full live OSD |
| **`720p_osd`** | `1280x720` + `640x360` sub | **~25–30 fps** | 3–5 Mbps | ~48 °C | Highest framerate with full live OSD (also thermal-throttle fallback) |
| **`4k_pure`** | `3840x2160` + `640x360` sub | **30.6 fps** | 12–14 Mbps | ~50 °C | Full 4K30 hardware encode without burned-in OSD |

> **Why `4k_osd` is Not Enabled:** Hardware inspection confirms Keem Bay exposes `/dev/video0..26` purely as ISP pipelines (no usable standalone V4L2 mem2mem H.264 encoder outside `depthai_gate`), DepthAI v2 has no hardware bitmap compositor node, mutating `frame.getData()` inside `dai.node.Script` crashes `depthai-device-kb` (`SIGSEGV`), and UniFi Protect ignores third-party RTSP/ONVIF metadata text overlays. Uncompressed 4K NV12 round-tripping across `depthai_gate` (~100–110 MB/s ceiling) measures **4.4 fps** — too low for driving — whereas `1440p_osd` / `1080p_osd` / `720p_osd` / `4k_pure` give practical speed-vs-detail choices.

---

## Quick Start

### 1. Prerequisites
- A Hivemapper Bee accessible over SSH (`root@192.168.0.10` via its recovery AP `dashcam-<serial>`, or your Wi-Fi client IP).
- Check `scripts/install.sh` options:

```bash
chmod +x scripts/install.sh scripts/uninstall.sh
./scripts/install.sh --host 192.168.0.10 --region au-qld --timezone Australia/Brisbane --unit km/h
```

`install.sh` automatically:
1. Downloads and SHA-256 verifies `mediamtx v1.22.1` (ARM64).
2. Backs up `/etc/wpa_supplicant.conf` to `/data/bee-onvif/backup/`.
3. Disables stock cloud/OTA daemons (`map-ai`, `video-processor`, `beekeeper-plugin`, `odc-api`, `mender-client`, `hivemapper-folder-purger`, `mitmproxy`, `configurator`) while keeping `depthai_gate`, `hivemapper-data-logger` (GNSS), and `hostapd` (recovery AP) intact.
4. Installs and starts `bee-mediamtx.service` and `bee-onvif.service`.
5. Generates unique random `onvif_pass` and `api_token` values on `/data/bee-onvif/config.json` (`0600`) and prints your Home Assistant `secrets.yaml` snippet.

### 2. Adopt in UniFi Protect (or NVR)
In **UniFi Protect → Settings → System → Discover / Add Third-Party Camera**:
- **IP Address:** `<your-bee-ip>` (uses port `80` automatically, or append `:8080`)
- **Username / Password:** Printed by `install.sh` (default username `protect`)
- **Recommended camera settings:**
  - Disable Protect's built-in name/timestamp overlay (the Bee already renders the custom OSD).
  - Disable offline/disconnect alerts for the camera if powered from ignition-switched USB.

### 3. Home Assistant Setup
1. Copy `homeassistant/bee_dashcam_poll.py` to `/config/bee_dashcam_poll.py`.
2. Copy `homeassistant/packages/bee_dashcam.yaml` to `/config/packages/bee_dashcam.yaml` (ensure `configuration.yaml` has `packages: !include_dir_named packages` and `frontend:`).
3. Add the values from `homeassistant/secrets.yaml.example` to `/config/secrets.yaml`:
   ```yaml
   bee_dashcam_api_token: "your-generated-token"
   bee_dashcam_host: "192.168.x.x"
   ```
4. Register `homeassistant/dashcam-dashboard.yaml` (zero HACS dependencies) or `homeassistant/dashcam-dashboard-mushroom.yaml` under `lovelace.dashboards` in `/config/configuration.yaml`, check configuration, and restart Home Assistant.

### Multi-Camera Deployments (Front + Rear)
To run two Bees in the same Home Assistant instance, duplicate `bee_dashcam.yaml` as `bee_dashcam_rear.yaml`, search-and-replace `bee_dashcam` → `bee_dashcam_rear`, and use a second secret key (`bee_dashcam_rear_api_token`).

---

## Hardware & OS Gotchas

- **Linux 5.10 Wi-Fi WPA3 Bug (`ret=-14`):** The Bee's Linux 5.10 Wi-Fi driver frequently fails associating to `WPA2/WPA3 Transition` SSIDs (`nl80211: MLME command failed (assoc): ret=-14`). Configure your vehicle AP as **WPA2-Personal** (or keep a WPA2 SSID as backup). The built-in HA Wi-Fi updater automatically pins `key_mgmt=WPA-PSK` and `ieee80211w=0` and rolls back within 45s if association fails.
- **IMX412 FSYNC Dependency:** `ColorCamera` (`CAM_A`) on the OAK-SOM-Pro-S3 will stream `0 fps` unless stereo `MonoCamera` nodes (`CAM_B` and `CAM_C`) are initialized at the same FPS and `stride-align=64` / `scanline-align=64` are set.
- **Read-Only Root Filesystem:** `/` uses Mender A/B `ro` mounts. Store persistent binaries, databases, and runtime config under `/data/bee-onvif/`; `/etc` uses a persistent overlay.
- **Recovery AP:** Stock `hostapd` (`dashcam-<serial>` on `192.168.0.10`) remains active so you always have local SSH recovery if vehicle Wi-Fi is unavailable.
- **Reverting to Stock:** Run `./scripts/uninstall.sh --host <ip>` to re-enable stock Hivemapper services.

---

## Credits & Acknowledgments

This project builds on community discoveries, hardware documentation, and open-source tools:

- **[Hivemapper](https://github.com/Hivemapper) / Bee Maps Ecosystem:** Insights from `odc-api`, `bee-plugins`, and onboard DepthAI `ImageSelectorV2` pipeline parameters (`CAM_A`/`CAM_B`/`CAM_C` FSYNC and 64-byte alignment requirements).
- **[Luxonis DepthAI](https://docs.luxonis.com/):** `OAK-SOM-Pro-S3` VPU runtime and hardware H.264 encoder pipeline.
- **[bluenviron/mediamtx](https://github.com/bluenviron/mediamtx):** Lightweight zero-dependency RTSP server for ARM64.
- **[OpenStreetMap](https://www.openstreetmap.org/copyright) Contributors (ODbL) & [Geofabrik](https://download.geofabrik.de/):** Free `.gpkg.zip` road, speed-limit (`maxspeed`), and place extracts powering offline geocoding.
- **[FFmpeg](https://ffmpeg.org/), [OpenCV](https://opencv.org/), [Pillow](https://python-pillow.org/), [Flask](https://flask.palletsprojects.com/), and [Liberation Fonts](https://github.com/liberationfonts/liberation-fonts):** Stream muxing, NV12 color/OSD rendering, HTTP control API, and crisp bitmap font rendering.
- **[Home Assistant](https://www.home-assistant.io/) & [UniFi Protect](https://ui.com/):** Local control plane, sun-driven Day/Night automation, and NVR recording.
- **[seeARMS/keystone](https://github.com/seeARMS/keystone):** Architectural inspiration while evaluating local ONVIF/RTSP vehicle camera workflows.

---

## License

Released under the [MIT License](LICENSE).
