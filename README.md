# bee-onvif-dashcam

Turn a **Hivemapper / Bee Maps "Bee"** dashcam (Luxonis `OAK-SOM-Pro-S3`) into a standalone **4K24 UniFi Protect AI Port dashcam** with on-device VPU smart detections (`person`, `vehicle`, `face`, `licensePlate`) — or fork/configure it as a **Generic ONVIF Profile S + RTSP dashcam** with a burned-in **GPS, street name, suburb, and posted speed-limit OSD** — zero cloud dependency, zero external USB flash drive, and optional **Home Assistant** remote control.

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
  CAM["IMX412 4K + CAM_B/C FSYNC\n(DepthAI VPU)"] -->|"4K24 H264 High + 640x360 Sub"| MTX["MediaMTX\nRTSP TCP :8554 (/main, /sub)"]
  CAM -->|"5 Hz NV12 Ring"| RING["Synced Snapshot Ring\n(<2.1 MB RAM)"]
  CAM -->|"VPU privacy.blob YOLO"| AI["ai_engine.py + lpr_ocr.py + face_embed.py\n(4K Crop -> onnxruntime LPR & ArcFace)"]
  AI -->|"EventSmartDetect + namesTopK + faceEmbed + color"| AIPORT["aiport_server.py (0xa5f5)\nextendedFlv :7550 + UCP4 :7442"]
  RING -->|"Best-Frame Crops"| AIPORT
  MTX -->|"ffmpeg -c:v copy"| AIPORT
  AIPORT -->|"Primary Flow"| PROTECT["UniFi Protect\nKnown Vehicles, Known Faces & Colors"]
  GPS["hivemapper-data-logger\n(--profile onvif only)"] --> OSD["bee_osd.py + event_engine.py\n(/data/bee-onvif/roads.db)"]
  OSD --> MTX
  MTX --> ONVIF["onvif_server.py\n(:80 / :8080 + PullPoint)"]
  HA["Home Assistant (Optional)\n(2-Tab Dashboard)"] -->|"X-Bee-Token :8085"| API["api_server.py\nConfig, Wi-Fi, LPR, Maps"]
```

---

## Features

- **Native UniFi Protect AI Port X (`0xa5f5`) & On-Device VPU AI + 4K Neural LPR & Known Faces (`--profile protect`):**
  - Runs Hivemapper's Myriad X YOLO (`privacy.blob`: `person`, `vehicle`, `face`, `license-plate`) at ~9–11 fps on-VPU, sharing a single zero-extra-node `CAM_A` 4K `ImageManip` cropper (prioritizing faces first and backing off stationary unreadable signs/foliage via miss cooldowns) into a 1-thread vendored ARM64 `onnxruntime` CPU worker (`cct_xs_relu_v1_global.onnx` for license plates + InsightFace `buffalo_sc` SCRFD `det_500m.onnx` ~47.5 ms verifier/5-point aligner + `w600k_mbf.onnx` ArcFace for 512-dim L2-normalized face embeddings, 0% idle CPU).
  - Emits Protect 7.4 `VehicleRecognizer` metadata (`namesTopK`, `topKCandidate`, `matchedName`, `smartDetectSnapshotName`, `descriptor.licensePlate = None`), **vehicle paint color** (`attributes.color` via HSV/CIELAB sampling), and **Known Faces** metadata (`faceEmbed`, `faceMask`, `blurness`, real SCRFD `facePose`, `qualityScore`) with **20s driving event rollover** so moving vehicles, plates, and walk-by faces index live.
  - Captures cropped thumbnails from a **6-frame `5 Hz` NV12 RAM ring (~2.1 MB)** aligned to each track's peak frame timestamp, while `filter_protect_tracks` suppresses unreadable road-stripe `licensePlate` boxes, promotes standalone OCR-locked plates into wide car+plate `vehicle` events (`VehicleRecognizer`), accepts Stage-2 SCRFD+ArcFace-verified faces down to small 4K dashcam sizes (`area >= 0.0003`, `conf >= 0.40`, `min_side=120 px` crop), filters blurry/non-face foliage via SCRFD + Laplacian variance, deduplicates vehicle-owned plates, and gates on 2-hit confirmation.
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
  - **2-Tab Home Assistant Dashboard:** Cleanly splits **Protect Dashcam** (4K stream, thermals, VPU AI, AI Port events, 4K LPR reads, Wi-Fi, NVR adoption, device sync) from **ONVIF & OSD** (overlay toggles, GNSS speed/map, road DB updates, IMU/ONVIF events) across both zero-HACS (`dashcam-dashboard.yaml`) and Mushroom (`dashcam-dashboard-mushroom.yaml`) layouts.
  - **Embedded Reliability & Flash Protection:** Zero-copy NV12 OSD stamping, RAM-backed (`/dev/shm`) async JPEG snapshots (zero eMMC wear), automatic 7-day cleanup of legacy `/data/recording/` archives, 90 °C onboard thermal auto-throttle, 90s Wi-Fi recovery watchdog, and resumable Geofabrik download caching.
  - Helper edits made while the vehicle is off auto-sync on the next ignition boot.

---

### Pure Hardware VPU + On-Device AI (`_pure`, UniFi Protect AI Port Mode)

| Mode & Pipeline Profile | Resolution | Measured FPS | Bitrate | VPU AI FPS | CPU (`load1`) | Thermals | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`4k_pure` (`24 fps`, Protect Trim — Default)** | `3840×2160` + `640×360` sub | **`23.47` / `23.47 fps`** | **12.14 Mbps (`VBR`)** | **9.27 fps** | **3.11** | **72.7 °C** | Active daily driver: stops unused stock logger/Redis daemons (~53.5% CPU freed), smooth 4K24 H.264 High, healthy AI |
| **`4k_pure` (`24 fps`, Parked Direct Sun Soak)** | `3840×2160` + `640×360` sub | **`23.98` / `23.98 fps`** | **12.99 Mbps (`VBR`)** | **10.47 fps** | **4.02** | **68.8–71.1 °C** | Parked cabin A/C off in direct sun (`mss 66.8`, `css 68.8`, `nce 66.2`, `soc 68.8 °C`); **0 restarts**, **`2.37 GB` / `3.6 GB` RAM free** |
| **`4k_pure` (`20 fps`, Protect Trim)** | `3840×2160` + `640×360` sub | `19.93` / `19.93 fps` | 12.38 Mbps (`VBR`) | **10.92 fps** | 3.63 | **72.5 °C** | Extra AI headroom if driving in heavy urban traffic |
| `4k_pure` (`20 fps`, Untrimmed Stock Logger/Redis) | `3840×2160` + `640×360` sub | `19.97` / `20.46 fps` | 12.53 Mbps (`VBR`) | 9.41 fps | 5.67–6.36 | 77.8–79.6 °C | Higher load/temp from `hivemapper-data-logger`, `RedisHandler`, and `redis-server` |
| `4k_pure` (`15 fps`, `THE_400_P` FSYNC Cool Profile) | `3840×2160` + `640×360` sub | `15.0` / `15.0 fps` | 15.11 Mbps (`CBR`) | **11.9–13.6 fps** | 4.65 | **64.5 °C** | Lowest heat profile for extreme ambient temperatures |
| `4k_pure` (`30 fps`, Untrimmed + `SCHED_RR`) | `3840×2160` + `640×360` sub | `22.4–23.9 fps` | 11.5–13.5 Mbps (`VBR`) | 5.3–7.4 fps | 8.03–9.25 | 66.2 °C *(rising)* | `SCHED_RR` on 16 `ColorCamera` threads saturates CPU and starves VPU AI |
| `1440p_pure` (Benchmarked, Not Exposed) | `2560×1440` + `640×360` sub | `14.98` / `28.94 fps` | 5.8–10.6 Mbps | 13.6 / 5.6 fps | 9.21 (@30) | **81.1 °C** (@30) | Omitted from mode dropdown: at 15 fps it gains zero FPS/AI over 4K while cutting pixels by 56%; at 30 fps it hits passive thermal limit and starves AI to 5.6 fps |

### Burned-In Telemetry OSD (`_osd`, Generic ONVIF NVR Mode, Indoor Bench)

| Mode | Resolution | Measured FPS | Bitrate | SoC Temp | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1080p_osd` (Default ONVIF)** | `1920×1080` + `640×360` sub | **~14–15 fps** | 4–6 Mbps | **47–51 °C** | Crisp live OSD, ~15 °C cooler than stock daemons (~62.7 °C) |
| **`1440p_osd`** | `2560×1440` + `640×360` sub | **~9–10 fps** | 6–8 Mbps | ~50 °C | Extra plate detail with full live OSD |
| **`720p_osd`** | `1280×720` + `640×360` sub | **~25–30 fps** | 3–5 Mbps | ~48 °C | Highest framerate with full live OSD (also `_osd` thermal-throttle fallback) |

### Keem Bay SoC Thermal Operating Roadmap

Inspected directly from `/sys/class/thermal/thermal_zone0..3` (`mss`, `css`, `nce`, `soc`) on this fanless aluminum/polycarbonate chassis:

| Thermal Band | Trigger / Behavior | Impact / Notes |
| :--- | :--- | :--- |
| **`60 – 78 °C` (Optimal)** | Normal sustained operation (`4k_pure @ 24 fps` trimmed sits at `~72–73 °C` under cabin A/C) | Full `24 fps` encode + `~9–11 fps` AI with zero DVFS throttling |
| **`80 °C` (Kernel Passive)** | Kernel `trip_point_2/3` (`passive`) begins gradual DVFS frequency scaling | Normal for passive uncooled windshields on hot sunny days; watch ambient mounting |
| **`90 °C` (Software Thermal Guard -> `1080p_pure`)** | Sustained `>= 90 °C` for 30s steps `_pure` modes to **`1080p_pure @ 15 fps` (`4000 kbps`)**, or `_osd` modes to `720p_osd @ 10 fps` | Keeps Protect stream pure VPU HW (never injects OSD) and drops heat rapidly; restores at `<= 78 °C` for 60s |
| **`100 °C` (Hardware Critical)** | Kernel `trip_point_3/4` (`critical`) | Immediate SoC thermal safety shutdown (`10 °C` above software guard) |

> *Benchmark & architecture audit notes:* Live vehicle benchmarks vary naturally with ambient windshield sun load and live traffic scene complexity (`VBR` bitrate and YOLO post-processing rise briefly in dense traffic). Always evaluate sustained temperature and `actual_fps` after a 5+ minute drive. Keeping the `640×360` `/sub` channel costs only **~3% of one CPU core** (`~1.6%` RTSP ingest + `~1.2%` FLV relay) while preserving Protect's grid thumbnails and mobile cellular playback; keeping native `MediaMTX` + `ffmpeg -c:v copy` also avoids fragile in-Python FLV framing and Python GIL contention.

> **Why `4k_osd` is Not Enabled:** Hardware inspection confirms Keem Bay exposes `/dev/video0..26` purely as ISP pipelines (no usable standalone V4L2 mem2mem H.264 encoder outside `depthai_gate`), DepthAI v2 has no hardware bitmap compositor node, mutating `frame.getData()` inside `dai.node.Script` crashes `depthai-device-kb` (`SIGSEGV`), and UniFi Protect ignores third-party RTSP/ONVIF metadata text overlays. Uncompressed 4K NV12 round-tripping across `depthai_gate` (~100–110 MB/s ceiling) measures **4.4 fps** — too low for driving — whereas `4k_pure` (Protect AI Port) and `1440p_osd` / `1080p_osd` / `720p_osd` (Generic ONVIF NVRs) give practical speed-vs-detail choices.

---

## Quick Start

### 1. Install (UniFi Protect AI Port Profile — Primary)
- Ensure a Hivemapper Bee is reachable over SSH (`root@192.168.0.10` via its recovery AP `dashcam-<serial>`, or your Wi-Fi client IP).
- Deploy the default **`protect` profile** (`4k_pure @ 24 fps`, on-device VPU AI, AI Port `0xa5f5`, stops unused stock GPS/Redis telemetry daemons to save ~53.5% CPU & ~5–8 °C heat):

```bash
chmod +x scripts/install.sh scripts/uninstall.sh
./scripts/install.sh --host 192.168.0.10 --profile protect --timezone Australia/Brisbane --unit km/h
```

`install.sh --profile protect` automatically:
1. Downloads and SHA-256 verifies `mediamtx v1.22.1` (ARM64), the `cct_xs_relu_v1_global.onnx` neural LPR model, InsightFace `buffalo_sc` (`det_500m.onnx` SCRFD face verifier/aligner + `w600k_mbf.onnx` ArcFace face embedder — pretrained weights licensed for non-commercial personal/research use only), and vendored `onnxruntime 1.10.0` + `flatbuffers 2.0` wheels into `/data/bee-onvif/vendor/`.
2. Backs up `/etc/wpa_supplicant.conf` to `/data/bee-onvif/backup/`.
3. Disables stock cloud/OTA daemons (`map-ai`, `video-processor`, `beekeeper-plugin`, `odc-api`, `mender-client`, `hivemapper-folder-purger`, `mitmproxy`, `configurator`) plus unused telemetry units (`hivemapper-data-logger`, `redis-handler`, `redis`, `collectd`, `rm_vpu_daemon`, `cpu-mem-logger`, `ping`, `vnstat`) while keeping `depthai_gate` and `hostapd` (recovery AP) intact.
4. Installs and starts `bee-mediamtx.service` and `bee-onvif.service`, setting `mode: 4k_pure`, `video_quality: high`, `aiport_enabled: true`, `ai_enabled: true`, and `lpr_ocr_enabled: true`.
5. Generates unique random `onvif_pass` and `api_token` values on `/data/bee-onvif/config.json` (`0600`) and prints your Home Assistant `secrets.yaml` snippet.

### 2. Adopt in UniFi Protect
1. In **UniFi Protect → Settings → System → Discover / Add Third-Party Camera**, adopt the camera at `<your-bee-ip>` (port `80` or `:8080`) using the generated `onvif_user` / `onvif_pass`.
2. Protect will then discover **`Bee-AI-Port` (`UP AI PORT X`)** via UDP `:10001` — click **Adopt** (factory default fallback handled automatically) and **pair** it to your adopted Bee camera.
3. Once paired, Protect switches live view and recording to zero-transcode `extendedFlv` over `:7550` with native **Smart Detections** (`person`, `vehicle`, `face`, `licensePlate`), detection zones, and cropped event thumbnails.
4. **Recommended camera settings:** Disable Protect's overlay timestamp if desired, and mute offline/disconnect alerts if powered from ignition-switched USB.

---

## Generic ONVIF NVR + Burned-In OSD (Community / Fork Guide)

Not running UniFi Protect? This repo retains full support for **Frigate**, **Blue Iris**, **Synology Surveillance Station**, or generic ONVIF Profile S NVRs with burned-in telemetry OSD and autonomous SPI IMU G-Force PullPoint motion events — ready to deploy or fork as a standalone ONVIF camera:

```bash
./scripts/install.sh --host 192.168.0.10 --profile onvif --region au-qld --timezone Australia/Brisbane --unit km/h
```

Using `--profile onvif`:
- Keeps `hivemapper-data-logger`, `redis-handler`, and `redis` running so `bee_osd.py` and `event_engine.py` receive live u-blox GNSS coordinates, speed, and 12 Hz SPI IMU data.
- Compiles the offline Geofabrik OSM road/speed-limit grid (`/data/bee-onvif/roads.db`) for street name, suburb, and posted speed limit lookup (`<20 ms`).
- Starts in `1080p_osd` (`balanced`, `aiport_enabled: false`) and serves ONVIF Profile S (`:80` / `:8080`) + PullPoint `MotionAlarm` events + MediaMTX RTSP TCP (`rtsp://<bee-ip>:8554/main` and `/sub`).
- **Switching Profiles Later:** You can flip modes at any time via `POST /config` (`mode`, `aiport_enabled`, `osd_enabled`) or by re-running `install.sh --profile protect|onvif`. To customize ONVIF profiles, SOAP envelopes, or HUD layout in a fork, see `bee/onvif_server.py`, `bee/bee_osd.py`, and `bee/event_engine.py`.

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
- **IMX412 + Stereo OV9282 FSYNC Roles & Resolution:** The Bee has one **4K RGB Sony IMX412** (`CAM_A`, used for video and AI/LPR — ~3× more pixel density than the monos) and two **1280×800 OV9282 monochrome global-shutter** sensors (`CAM_B`/`CAM_C`). `ColorCamera` (`CAM_A`) streams `0 fps` unless both `MonoCamera` nodes are initialized with matching FPS and `stride-align=64` / `scanline-align=64`. Note that configuring `MonoCamera` to `THE_400_P` halves the FSYNC trigger rate (`setFps(30)` -> `15.0 fps` actual), whereas `THE_800_P` clocks sensors at the full requested `fps` (`20.0 fps` in `4k_pure`).
- **Thermal Guard (`90 °C` / `78 °C` Recovery):** Keem Bay kernel zones (`mss`/`css`/`nce`/`soc`) begin passive DVFS at `80 °C` and critical shutdown at `100 °C`. When SoC temperature stays `>= 90 °C` for 30s, `_pure` modes step down to zero-OSD `1080p_pure @ 15 fps` (never injecting OSD into Protect feeds), while `_osd` modes step down to `720p_osd @ 10 fps`, automatically recovering at `<= 78 °C` for 60s.
- **DepthAI `XLinkOut.setFpsLimit` Caveat:** Do not attach `setFpsLimit()` to **any** `XLinkOut` on Keem Bay DepthAI. On encoded H.264 streams it drops P-frame references and collapses effective sub-stream FPS (~2.5–3.5 fps), and on uncompressed `snap` queues it stalls after Frame #1 (locking snapshots to the initial cold-start white frame before ISP 3A converges). Instead, allocate `setPreviewNumFramesPool(10)`, skip the first `1.5s` of session startup frames for 3A convergence, and rate-limit the `5 Hz` NV12 thumbnail ring + `/dev/shm/bee_latest_snapshot.jpg` writer (`2s`) in Python (`snap_reader`).
- **`privacy.blob` Street-View High Recall:** Hivemapper's `privacy.blob` (`privacy_classes: [0, 2]`) optimizes for blurring high-recall Street-View imagery (mostly standalone `face` and `license-plate` boxes, often without enclosing `person`/`vehicle` boxes), which otherwise flags tree foliage as faces and bright road stripes/signage as plates. `aiport_server.py` (`filter_protect_tracks`) eliminates those false positives by requiring Stage-2 OCR confirmation on `licensePlate` events (and promoting standalone reads into bumper-expanded `vehicle` events for Protect 7.4 `VehicleRecognizer`) and requiring `face >= 0.72`, `hits >= 3`, minimum size, and 16:9 face aspect ratio.
- **Read-Only Root Filesystem:** `/` uses Mender A/B `ro` mounts. Store persistent binaries, databases, and runtime config under `/data/bee-onvif/`; `/etc` uses a persistent overlay.
- **Recovery AP:** Stock `hostapd` (`dashcam-<serial>` on `192.168.0.10`) remains active so you always have local SSH recovery if vehicle Wi-Fi is unavailable.
- **Reverting to Stock:** Run `./scripts/uninstall.sh --host <ip>` to re-enable stock Hivemapper services.

---

## Credits & Acknowledgments

This project builds on community discoveries, hardware documentation, and open-source tools:

- **[Hivemapper](https://github.com/Hivemapper) / Bee Maps Ecosystem:** Insights from `odc-api`, `bee-plugins`, and onboard DepthAI `ImageSelectorV2` pipeline parameters (`CAM_A`/`CAM_B`/`CAM_C` FSYNC and 64-byte alignment requirements).
- **[Luxonis DepthAI](https://docs.luxonis.com/):** `OAK-SOM-Pro-S3` VPU runtime and hardware H.264 encoder pipeline.
- **[bluenviron/mediamtx](https://github.com/bluenviron/mediamtx):** Lightweight zero-dependency RTSP server for ARM64.
- **[ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), [InsightFace (`buffalo_sc` / `w600k_mbf`)](https://github.com/deepinsight/insightface), & [ONNX Runtime](https://onnxruntime.ai/):** Global `cct_xs_relu_v1_global` plate OCR + MobileFaceNet ArcFace 512-dim Known Faces embeddings on vendored ARM64 CPU `onnxruntime` (note: InsightFace pretrained model weights are for non-commercial research/personal use).
- **[OpenStreetMap](https://www.openstreetmap.org/copyright) Contributors (ODbL) & [Geofabrik](https://download.geofabrik.de/):** Free `.gpkg.zip` road, speed-limit (`maxspeed`), and place extracts powering offline geocoding.
- **[FFmpeg](https://ffmpeg.org/), [OpenCV](https://opencv.org/), [Pillow](https://python-pillow.org/), [Flask](https://flask.palletsprojects.com/), and [Liberation Fonts](https://github.com/liberationfonts/liberation-fonts):** Stream muxing, NV12 color/OSD rendering, HTTP control API, and crisp bitmap font rendering.
- **[Home Assistant](https://www.home-assistant.io/) & [UniFi Protect](https://ui.com/):** Local control plane, sun-driven Day/Night automation, and NVR recording.
- **[seeARMS/keystone](https://github.com/seeARMS/keystone):** Architectural inspiration while evaluating local ONVIF/RTSP vehicle camera workflows.

---

## License

Released under the [MIT License](LICENSE).
