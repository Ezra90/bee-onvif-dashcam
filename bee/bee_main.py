#!/usr/bin/env python3
"""Main entrypoint for bee-onvif service (OSD + DepthAI RTSP + ONVIF + HA API).

Architectural Context:
    Started by `bee-onvif.service` on the Hivemapper Bee after `depthai_gate`,
    `hivemapper-data-logger`, and `bee-mediamtx` are running. Coordinates clean
    startup, background storage/Wi-Fi watchdogs, and signal-driven shutdown.
"""

import os
import re
import signal
import sys
import threading
import time

from api_server import ApiServer
from ai_engine import AiEngine
from aiport_server import AiPortServer
from bee_osd import OsdEngine
from bee_streamer import BeeStreamer
from config_store import ConfigStore
from event_engine import EventEngine
from onvif_server import OnvifServer
from wifi_manager import WifiManager

_PRUNE_SUBDIRS = ("aievents", "csv", "framekm", "framekm_custom", "framekm_short")
_ROTATED_LOG_RE = re.compile(r"\.log\.\d+$")


def prune_old_recordings(base_dir: str = "/data/recording", max_age_days: int = 7) -> int:
    """Prune legacy logger archives >`max_age_days` old while keeping live GNSS logs & DBs."""
    if not os.path.isdir(base_dir):
        return 0
    cutoff = time.time() - max(1, max_age_days) * 86400.0
    removed = 0

    for sub in _PRUNE_SUBDIRS:
        target_dir = os.path.join(base_dir, sub)
        if not os.path.isdir(target_dir):
            continue
        for root, _, files in os.walk(target_dir):
            for fn in files:
                fpath = os.path.join(root, fn)
                try:
                    if os.path.getmtime(fpath) < cutoff:
                        os.remove(fpath)
                        removed += 1
                except Exception:
                    pass

    # Clean rotated *.log.<N> files in top-level recording dir; never touch *.db or gps/latest.log.
    try:
        for fn in os.listdir(base_dir):
            if _ROTATED_LOG_RE.search(fn):
                fpath = os.path.join(base_dir, fn)
                if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                    os.remove(fpath)
                    removed += 1
    except Exception:
        pass

    return removed


def _housekeeping_loop(stop_evt: threading.Event) -> None:
    while not stop_evt.is_set():
        try:
            prune_old_recordings()
        except Exception:
            pass
        if stop_evt.wait(3600.0):
            break


def main() -> int:
    """Initialize subsystems, run until SIGTERM/SIGINT, and shut down cleanly."""
    stop_evt = threading.Event()
    cfg_store = ConfigStore()
    osd_engine = OsdEngine()
    ai_engine = AiEngine(cfg_store)
    event_engine = EventEngine(cfg_store)
    streamer = BeeStreamer(cfg_store, osd_engine, ai_engine=ai_engine)
    wifi_mgr = WifiManager()
    onvif = OnvifServer(cfg_store, streamer.get_dims, event_engine=event_engine)
    aiport = AiPortServer(
        cfg_store,
        ai_engine=ai_engine,
        wifi_mgr=wifi_mgr,
        get_dims=streamer.get_dims,
        get_snapshot_jpeg=streamer.get_synced_jpeg,
    )
    api = ApiServer(
        cfg_store,
        osd_engine,
        streamer,
        wifi_mgr,
        event_engine=event_engine,
        onvif_server=onvif,
        ai_engine=ai_engine,
        aiport_server=aiport,
    )

    def _handle_sig(_signum: int, _frame: object) -> None:
        stop_evt.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    streamer.start()
    wifi_mgr.start_watchdog()
    event_engine.start()
    onvif.start()
    aiport.start()
    api.start()

    hk_thread = threading.Thread(target=_housekeeping_loop, args=(stop_evt,), daemon=True)
    hk_thread.start()

    while not stop_evt.wait(1.0):
        pass

    api.stop()
    aiport.stop()
    onvif.stop()
    event_engine.stop()
    wifi_mgr.stop_watchdog()
    streamer.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
