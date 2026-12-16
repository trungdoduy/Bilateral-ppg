"""
Launcher for the local offline Bilateral PPG Real-Time Web Monitor (2 x ESP32-S3).

Starts the aiohttp HTTP + WebSocket server at http://127.0.0.1:8000 (100% offline).

Usage:
    python run_web_monitor.py
    python run_web_monitor.py --host 127.0.0.1 --port 8000 --no-browser
"""

from __future__ import annotations

import argparse
import os
import sys


def _resolve_web_monitor_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "web_monitor"),
        os.path.abspath(os.path.join(script_dir, "..", "web_monitor")),
        script_dir,
        os.path.abspath(os.path.join(script_dir, "..", "..", "PP", "4. Theo dõi liên tục", "web_monitor")),
    ]
    for path in candidates:
        if os.path.isfile(os.path.join(path, "server.py")):
            return path
    raise FileNotFoundError(f"Could not locate web_monitor/server.py from {script_dir}")


WEB_MONITOR_DIR = _resolve_web_monitor_dir()
if WEB_MONITOR_DIR not in sys.path:
    sys.path.insert(0, WEB_MONITOR_DIR)

from server import run_server  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the Bilateral PPG Web Monitor.")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP/WebSocket port (default: 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser.")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
