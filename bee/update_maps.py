#!/usr/bin/env python3
"""Global Geofabrik GeoPackage extractor & compact offline SQLite road/place builder.

Architectural Context:
    Replaces cloud reverse-geocoding and speed-limit APIs with a self-contained
    SQLite spatial grid stored on the Bee's writable `/data` partition (~40 MB
    for Queensland, ~250-300 MB for all of Australia). Zero cloud dependencies or
    server-side map bloat.

Purpose:
    Downloads one or more Geofabrik `.gpkg.zip` extracts for built-in regional
    presets (AU, NZ, UK, US states, EU countries, Canada) or any custom
    Geofabrik subpath, extracts road bounding boxes, names, posted `maxspeed`
    tags, and suburb/town/city points, and compiles `/data/bee-onvif/roads.db`
    atomically.

Design Decisions:
    - Uses GeoPackage (`*.gpkg.zip`) SQLite databases parsed natively with Python's
      built-in `sqlite3` + `struct` instead of shipping GDAL/pyshp binaries onto
      Yocto ARM64.
    - Parses standard GeoPackage GP headers (`magic="GP"`, envelope flags 1-4)
      to obtain road bounding boxes in a single sequential scan without full
      geometry deserialization except for long diagonal segments spanning >16 grid
      cells (~550 m grid).
"""

import argparse
import datetime
import math
import os
import re
import shutil
import sqlite3
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

BASE_GEOFABRIK = "https://download.geofabrik.de"

AU_STATES = [
    "australia-oceania/australia/queensland/queensland",
    "australia-oceania/australia/new-south-wales/new-south-wales",
    "australia-oceania/australia/victoria/victoria",
    "australia-oceania/australia/south-australia/south-australia",
    "australia-oceania/australia/western-australia/western-australia",
    "australia-oceania/australia/tasmania/tasmania",
    "australia-oceania/australia/northern-territory/northern-territory",
]

REGION_PRESETS: Dict[str, List[str]] = {
    "au-all": AU_STATES,
    "au": AU_STATES,
    "au-qld": ["australia-oceania/australia/queensland/queensland"],
    "qld": ["australia-oceania/australia/queensland/queensland"],
    "au-nsw": ["australia-oceania/australia/new-south-wales/new-south-wales"],
    "au-vic": ["australia-oceania/australia/victoria/victoria"],
    "au-sa": ["australia-oceania/australia/south-australia/south-australia"],
    "au-wa": ["australia-oceania/australia/western-australia/western-australia"],
    "au-tas": ["australia-oceania/australia/tasmania/tasmania"],
    "au-nt": ["australia-oceania/australia/northern-territory/northern-territory"],
    "nz": ["australia-oceania/new-zealand/new-zealand"],
    "uk": [
        "europe/united-kingdom/england/england",
        "europe/united-kingdom/scotland/scotland",
        "europe/united-kingdom/wales/wales",
    ],
    "us-california": [
        "north-america/us/california/norcal/norcal",
        "north-america/us/california/socal/socal",
    ],
    "us-texas": ["north-america/us/texas/texas"],
    "us-florida": ["north-america/us/florida/florida"],
    "us-new-york": ["north-america/us/new-york/new-york"],
    "eu-berlin": ["europe/germany/berlin/berlin"],
    "eu-ile-de-france": ["europe/france/ile-de-france/ile-de-france"],
    "ca-ontario": ["north-america/canada/ontario/ontario"],
}

OUT_DIR = "/data/bee-onvif"
DB_FINAL = os.path.join(OUT_DIR, "roads.db")
DB_TMP = os.path.join(OUT_DIR, "roads.db.new")
PLACE_TYPES = {"suburb", "town", "city", "village", "hamlet", "locality"}

_ENV_SIZES = (0, 32, 48, 48, 64)
_SUBPATH_RE = re.compile(r"^[a-z0-9][a-z0-9/_-]{1,120}$")


def resolve_region_urls(region: str) -> List[Tuple[str, str]]:
    """Resolve a region preset key or custom Geofabrik subpath/URL into `(label, url)` pairs."""
    key = (region or "au-all").strip()
    low = key.lower()
    if low in REGION_PRESETS:
        return [
            (p.rsplit("/", 1)[-1], f"{BASE_GEOFABRIK}/{p}-latest-free.gpkg.zip")
            for p in REGION_PRESETS[low]
        ]

    if low.startswith(BASE_GEOFABRIK + "/"):
        if low.endswith("-latest-free.gpkg.zip") and ".." not in low:
            label = low.rsplit("/", 1)[-1].replace("-latest-free.gpkg.zip", "")
            return [(label, key)]
        raise ValueError("Custom URL must end with -latest-free.gpkg.zip on download.geofabrik.de")

    cleaned = key.strip("/")
    if cleaned.endswith("-latest-free.gpkg.zip"):
        cleaned = cleaned[: -len("-latest-free.gpkg.zip")]
    if not _SUBPATH_RE.match(cleaned.lower()) or ".." in cleaned:
        raise ValueError(f"Unsupported Geofabrik region '{region}'")
    label = cleaned.rsplit("/", 1)[-1]
    return [(label, f"{BASE_GEOFABRIK}/{cleaned}-latest-free.gpkg.zip")]


def _gp_header_info(geom: bytes) -> Tuple[int, str, Optional[Tuple[float, float, float, float]]]:
    if len(geom) < 8 or geom[:2] != b"GP":
        return 0, "<", None
    flags = geom[3]
    endian = "<" if (flags & 1) else ">"
    env_ind = (flags >> 1) & 0x07
    env_bytes = _ENV_SIZES[env_ind] if env_ind < len(_ENV_SIZES) else 0
    bbox = None
    if env_ind in (1, 2, 3, 4) and len(geom) >= 8 + 32:
        minx, maxx, miny, maxy = struct.unpack(endian + "4d", geom[8:40])
        bbox = (minx, maxx, miny, maxy)
    return 8 + env_bytes, endian, bbox


def _iter_wkb_points(wkb: bytes) -> Iterable[Tuple[float, float]]:
    if len(wkb) < 5:
        return
    order = "<" if wkb[0] == 1 else ">"
    gtype = struct.unpack(order + "I", wkb[1:5])[0] & 0xFF
    if gtype == 1 and len(wkb) >= 21:
        yield struct.unpack(order + "dd", wkb[5:21])
    elif gtype == 2 and len(wkb) >= 9:
        n = struct.unpack(order + "I", wkb[5:9])[0]
        pos = 9
        for _ in range(n):
            if pos + 16 > len(wkb):
                break
            yield struct.unpack(order + "dd", wkb[pos : pos + 16])
            pos += 16
    elif gtype == 5 and len(wkb) >= 9:
        num = struct.unpack(order + "I", wkb[5:9])[0]
        pos = 9
        for _ in range(num):
            if pos + 9 > len(wkb):
                break
            sub_ord = "<" if wkb[pos] == 1 else ">"
            n = struct.unpack(sub_ord + "I", wkb[pos + 5 : pos + 9])[0]
            pos += 9
            for _ in range(n):
                if pos + 16 > len(wkb):
                    break
                yield struct.unpack(sub_ord + "dd", wkb[pos : pos + 16])
                pos += 16


def _extract_place_point(geom: bytes) -> Optional[Tuple[float, float]]:
    off, _, bbox = _gp_header_info(geom)
    if bbox is not None:
        return (bbox[0] + bbox[1]) * 0.5, (bbox[2] + bbox[3]) * 0.5
    for pt in _iter_wkb_points(geom[off:]):
        return pt
    return None


def _road_cells(geom: bytes, min_lat: float, max_lat: float, min_lon: float, max_lon: float) -> Set[Tuple[int, int]]:
    c_min_lat = int(math.floor(min_lat * 200.0))
    c_max_lat = int(math.floor(max_lat * 200.0))
    c_min_lon = int(math.floor(min_lon * 200.0))
    c_max_lon = int(math.floor(max_lon * 200.0))
    span = (c_max_lat - c_min_lat + 1) * (c_max_lon - c_min_lon + 1)
    if span <= 16:
        return {
            (la, lo)
            for la in range(c_min_lat, c_max_lat + 1)
            for lo in range(c_min_lon, c_max_lon + 1)
        }
    off, _, _ = _gp_header_info(geom)
    cells: Set[Tuple[int, int]] = set()
    prev: Optional[Tuple[float, float]] = None
    for lon, lat in _iter_wkb_points(geom[off:]):
        cells.add((int(math.floor(lat * 200.0)), int(math.floor(lon * 200.0))))
        if prev is not None:
            p_lon, p_lat = prev
            steps = int(max(abs(lat - p_lat), abs(lon - p_lon)) * 250.0)
            if 1 <= steps <= 500:
                for s in range(1, steps):
                    t = s / float(steps)
                    ila = p_lat + (lat - p_lat) * t
                    ilo = p_lon + (lon - p_lon) * t
                    cells.add((int(math.floor(ila * 200.0)), int(math.floor(ilo * 200.0))))
        prev = (lon, lat)
    return cells


def _resolve_index_fallback(url: str) -> Optional[str]:
    """Resolve the newest dated `*-free.gpkg.zip` link from `<parent>/index.html` if `-latest` 404s."""
    parent_dir = url.rsplit("/", 1)[0]
    index_url = f"{parent_dir}/index.html"
    req = urllib.request.Request(index_url, headers={"User-Agent": "bee-onvif-dashcam/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    matches = re.findall(r'href="([^"]*-[0-9]{6}-free\.gpkg\.zip)"', html)
    if not matches:
        return None
    matches.sort()
    chosen = matches[-1]
    if chosen.startswith("http"):
        return chosen
    return f"{parent_dir}/{chosen.lstrip('/')}"


def head_check_url(url: str) -> str:
    """Return Last-Modified header for `url`, falling back to dated index entry on 404."""
    target = url
    for attempt in range(2):
        try:
            req = urllib.request.Request(target, method="HEAD", headers={"User-Agent": "bee-onvif-dashcam/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                return resp.headers.get("Last-Modified", "")
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and attempt == 0:
                fb = _resolve_index_fallback(url)
                if fb:
                    target = fb
                    continue
            raise
    return ""


def _download_file(url: str, dst: str) -> str:
    target = url
    backoff = (2, 5, 10)
    for attempt in range(3):
        try:
            req = urllib.request.Request(target, headers={"User-Agent": "bee-onvif-dashcam/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as out:
                last_mod = resp.headers.get("Last-Modified", "")
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            return last_mod
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                fb = _resolve_index_fallback(url)
                if fb and fb != target:
                    target = fb
                    continue
            if attempt == 2:
                raise
            time.sleep(backoff[attempt])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(backoff[attempt])
    return ""


def build_db(region: str) -> None:
    """Download GeoPackages for `region` with cache/retry and atomically compile roads.db."""
    targets = resolve_region_urls(region)
    os.makedirs(OUT_DIR, exist_ok=True)
    cache_dir = os.path.join(OUT_DIR, ".map_cache")
    os.makedirs(cache_dir, exist_ok=True)

    if os.path.exists(DB_TMP):
        os.remove(DB_TMP)

    out_con = sqlite3.connect(DB_TMP)
    out_con.execute("PRAGMA journal_mode=OFF")
    out_con.execute("PRAGMA synchronous=OFF")
    out_con.execute("PRAGMA temp_store=MEMORY")

    out_con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    out_con.execute(
        "CREATE TABLE roads (id INTEGER PRIMARY KEY, name TEXT, maxspeed INTEGER, min_lat REAL, max_lat REAL, min_lon REAL, max_lon REAL)"
    )
    out_con.execute("CREATE TABLE road_cells (cell_lat INTEGER, cell_lon INTEGER, road_id INTEGER)")
    out_con.execute(
        "CREATE TABLE places (id INTEGER PRIMARY KEY, name TEXT, place_type TEXT, lat REAL, lon REAL, cell_lat INTEGER, cell_lon INTEGER)"
    )

    road_id = 0
    place_id = 0
    geofabrik_lm = ""

    tmp_gpkg = os.path.join(OUT_DIR, "_tmp_map.gpkg")
    build_succeeded = False

    try:
        for label, url in targets:
            safe_lbl = re.sub(r"[^a-zA-Z0-9._-]", "_", label)
            cached_zip = os.path.join(cache_dir, f"{safe_lbl}.gpkg.zip")
            lm = ""
            if os.path.exists(cached_zip) and zipfile.is_zipfile(cached_zip):
                print(f"[{label}] Reusing cached {cached_zip}...", flush=True)
            else:
                print(f"[{label}] Downloading {url}...", flush=True)
                lm = _download_file(url, cached_zip)
            if not geofabrik_lm and lm:
                geofabrik_lm = lm

            with zipfile.ZipFile(cached_zip, "r") as zf:
                gpkg_entries = [n for n in zf.namelist() if n.endswith(".gpkg")]
                if not gpkg_entries:
                    raise RuntimeError(f"No .gpkg in {label} zip")
                with zf.open(gpkg_entries[0]) as src, open(tmp_gpkg, "wb") as dst:
                    while True:
                        buf = src.read(1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)

            print(f"[{label}] Extracting roads & places...", flush=True)
            in_con = sqlite3.connect(f"file:{tmp_gpkg}?mode=ro", uri=True)

            road_batch: List[Tuple[Any, ...]] = []
            cell_batch: List[Tuple[int, int, int]] = []
            for geom, name, ref, maxspeed in in_con.execute(
                "SELECT geom, name, ref, maxspeed FROM gis_osm_roads_free"
            ):
                if not geom:
                    continue
                disp = (name or "").strip() or (ref or "").strip()
                mspd = int(maxspeed or 0)
                if not disp and mspd <= 0:
                    continue
                _, _, bbox = _gp_header_info(bytes(geom))
                if bbox is None:
                    continue
                min_lon, max_lon, min_lat, max_lat = bbox
                road_id += 1
                road_batch.append((road_id, disp, mspd, min_lat, max_lat, min_lon, max_lon))
                for cla, clo in _road_cells(bytes(geom), min_lat, max_lat, min_lon, max_lon):
                    cell_batch.append((cla, clo, road_id))
                if len(road_batch) >= 10000:
                    out_con.executemany("INSERT INTO roads VALUES (?,?,?,?,?,?,?)", road_batch)
                    out_con.executemany("INSERT INTO road_cells VALUES (?,?,?)", cell_batch)
                    road_batch.clear()
                    cell_batch.clear()

            if road_batch:
                out_con.executemany("INSERT INTO roads VALUES (?,?,?,?,?,?,?)", road_batch)
                out_con.executemany("INSERT INTO road_cells VALUES (?,?,?)", cell_batch)

            place_batch: List[Tuple[Any, ...]] = []
            for geom, fclass, name in in_con.execute(
                "SELECT geom, fclass, name FROM gis_osm_places_free"
            ):
                if not geom or not name:
                    continue
                pt_type = (fclass or "").strip().lower()
                if pt_type not in PLACE_TYPES:
                    continue
                pt = _extract_place_point(bytes(geom))
                if pt is None:
                    continue
                lon, lat = pt
                place_id += 1
                place_batch.append((
                    place_id,
                    name.strip(),
                    pt_type,
                    lat,
                    lon,
                    int(math.floor(lat * 20.0)),
                    int(math.floor(lon * 20.0)),
                ))
                if len(place_batch) >= 5000:
                    out_con.executemany("INSERT INTO places VALUES (?,?,?,?,?,?,?)", place_batch)
                    place_batch.clear()
            if place_batch:
                out_con.executemany("INSERT INTO places VALUES (?,?,?,?,?,?,?)", place_batch)

            in_con.close()
            os.remove(tmp_gpkg)
            out_con.commit()
            print(f"[{label}] Done (total roads={road_id}, places={place_id})", flush=True)
    finally:
        if os.path.exists(tmp_gpkg):
            os.remove(tmp_gpkg)

    print("Creating spatial indexes...", flush=True)
    out_con.execute("CREATE INDEX idx_road_cells ON road_cells(cell_lat, cell_lon)")
    out_con.execute("CREATE INDEX idx_places_cell ON places(cell_lat, cell_lon)")

    build_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta_rows = [
        ("build_date", build_iso),
        ("geofabrik_last_modified", geofabrik_lm),
        ("scope", region),
        ("road_count", str(road_id)),
        ("place_count", str(place_id)),
    ]
    out_con.executemany("INSERT INTO meta VALUES (?,?)", meta_rows)
    out_con.commit()
    out_con.close()

    os.replace(DB_TMP, DB_FINAL)
    build_succeeded = True
    if build_succeeded:
        shutil.rmtree(cache_dir, ignore_errors=True)
    size_mb = os.path.getsize(DB_FINAL) / (1024 * 1024)
    print(f"Compiled {DB_FINAL} ({size_mb:.1f} MB): {road_id} roads, {place_id} places", flush=True)


def main() -> int:
    """CLI entrypoint for offline Geofabrik SQLite database compilation."""
    parser = argparse.ArgumentParser(description="Build offline OSM road & speed-limit DB from Geofabrik")
    parser.add_argument(
        "--region",
        "--scope",
        dest="region",
        default="au-all",
        help="Preset key (au-all, au-qld, nz, uk, us-california, ...) or Geofabrik subpath",
    )
    args = parser.parse_args()
    build_db(args.region)
    return 0


if __name__ == "__main__":
    sys.exit(main())
