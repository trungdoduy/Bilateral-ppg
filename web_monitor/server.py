"""
Web Server cục bộ (aiohttp HTTP + WebSocket) cho hệ thống giám sát PPG song phương.
Chạy 100% offline, tự động quét cổng COM, hỗ trợ nhận diện Tay Trái -> Tay Phải,
phát lại CSV kiểm thử và lưu bản ghi đồng bộ vào thư mục riêng `recordings/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import webbrowser
from typing import Any

from aiohttp import WSMsgType, web

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from ppg_core import (  # noqa: E402
    BAUD_RATE_DEFAULT,
    DualPPGSession,
    list_available_com_ports,
)

PARENT_MONITOR_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
RECORDINGS_DIR = os.path.join(PARENT_MONITOR_DIR, "recordings")
HUMAN_DATA_DIR = os.path.abspath(os.path.join(PARENT_MONITOR_DIR, "..", "5. Thu người"))
INDEX_HTML_PATH = os.path.join(CURRENT_DIR, "index.html")


def discover_playback_csvs() -> list[dict[str, Any]]:
    """Tìm các file CSV 4 kênh có thể dùng để kiểm thử giao diện (recordings/ và 5. Thu người/)."""
    items: list[dict[str, Any]] = []

    if os.path.isdir(RECORDINGS_DIR):
        for fname in sorted(os.listdir(RECORDINGS_DIR), reverse=True):
            if not fname.lower().endswith(".csv"):
                continue
            full_path = os.path.join(RECORDINGS_DIR, fname)
            meta_path = full_path.replace(".csv", "_meta.json")
            inverted = False
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as mf:
                        meta = json.load(mf)
                    inverted = meta.get("polarity") == "inverted"
                except Exception:
                    pass
            items.append({
                "name": f"[recordings] {fname}",
                "path": full_path,
                "input_is_inverted": inverted,
            })

    if os.path.isdir(HUMAN_DATA_DIR):
        for fname in sorted(os.listdir(HUMAN_DATA_DIR)):
            if not fname.lower().endswith(".csv"):
                continue
            items.append({
                "name": f"[5. Thu người] {fname}",
                "path": os.path.join(HUMAN_DATA_DIR, fname),
                "input_is_inverted": True,  # Thu bằng firmware cũ đã đảo 262143 - raw
            })

    return items


def create_app(recordings_dir: str = RECORDINGS_DIR) -> web.Application:
    app = web.Application()
    session = DualPPGSession(recordings_dir=recordings_dir)
    app["session"] = session
    app["ws_clients"] = set()

    async def index_handler(_request: web.Request) -> web.StreamResponse:
        return web.FileResponse(INDEX_HTML_PATH)

    async def api_ports(_request: web.Request) -> web.Response:
        return web.json_response({
            "ports": list_available_com_ports(),
            "playback_files": discover_playback_csvs(),
            "recordings_dir": recordings_dir,
        })

    async def api_connect(request: web.Request) -> web.Response:
        try:
            data = await request.json()
            port_a = str(data.get("port_a", "")).strip()
            port_b = str(data.get("port_b", "")).strip()
            baud = int(data.get("baud_rate", BAUD_RATE_DEFAULT))
            auto_identify = bool(data.get("auto_identify", True))
            input_is_inverted = bool(data.get("input_is_inverted", False))
            res = session.start_live(
                port_a=port_a,
                port_b=port_b,
                baud_rate=baud,
                auto_identify=auto_identify,
                input_is_inverted=input_is_inverted,
            )
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_playback(request: web.Request) -> web.Response:
        try:
            data = await request.json()
            path = str(data.get("path", "")).strip()
            input_is_inverted = bool(data.get("input_is_inverted", True))
            res = session.start_playback(csv_path=path, input_is_inverted=input_is_inverted)
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_disconnect(_request: web.Request) -> web.Response:
        return web.json_response(session.stop())

    async def api_calib_restart(_request: web.Request) -> web.Response:
        return web.json_response(session.restart_calibration())

    async def api_calib_skip(_request: web.Request) -> web.Response:
        return web.json_response(session.skip_calibration())

    async def api_swap(_request: web.Request) -> web.Response:
        return web.json_response(session.swap_hands())

    async def api_record_start(request: web.Request) -> web.Response:
        try:
            data = await request.json() if request.can_read_body else {}
            return web.json_response(
                session.start_recording(
                    duration_s=data.get("duration_s"),
                    delay_s=data.get("delay_s", 0),
                    ma_so=data.get("ma_so", "0"),
                    don_vi=data.get("don_vi", "0"),
                    tuoi=data.get("tuoi", "0"),
                    chieu_cao=data.get("chieu_cao", "0"),
                    can_nang=data.get("can_nang", "0"),
                    tinh_trang=data.get("tinh_trang", "0"),
                )
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_record_stop(_request: web.Request) -> web.Response:
        return web.json_response(session.stop_recording())

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        app["ws_clients"].add(ws)

        async def _reader() -> None:
            async for msg in ws:
                if msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break

        reader_task = asyncio.create_task(_reader())
        try:
            while not ws.closed:
                payload = await asyncio.to_thread(session.get_frame_payload)
                await ws.send_json(payload)
                await asyncio.sleep(0.05)  # ~20 FPS
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            reader_task.cancel()
            app["ws_clients"].discard(ws)
        return ws

    async def on_shutdown(app_inst: web.Application) -> None:
        for ws in list(app_inst["ws_clients"]):
            await ws.close()
        session.stop()

    app.on_shutdown.append(on_shutdown)
    app.router.add_get("/", index_handler)
    app.router.add_get("/api/ports", api_ports)
    app.router.add_post("/api/connect", api_connect)
    app.router.add_post("/api/playback", api_playback)
    app.router.add_post("/api/disconnect", api_disconnect)
    app.router.add_post("/api/calib/restart", api_calib_restart)
    app.router.add_post("/api/calib/skip", api_calib_skip)
    app.router.add_post("/api/swap", api_swap)
    app.router.add_post("/api/record/start", api_record_start)
    app.router.add_post("/api/record/stop", api_record_stop)
    app.router.add_get("/ws", ws_handler)
    return app


def run_server(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    app = create_app()
    url = f"http://{host}:{port}"
    print("=" * 68)
    print(" HỆ THỐNG GIÁM SÁT PPG SONG PHƯƠNG REAL-TIME (WEB UI - OFFLINE)")
    print(f" Địa chỉ truy cập : {url}")
    print(f" Thư mục lưu CSV  : {RECORDINGS_DIR}")
    print(" Nhấn Ctrl+C để dừng máy chủ.")
    print("=" * 68)

    if open_browser:
        async def _open_later(_app: web.Application) -> None:
            await asyncio.sleep(0.6)
            webbrowser.open(url)

        async def _schedule_browser(app_inst: web.Application) -> None:
            asyncio.create_task(_open_later(app_inst))

        app.on_startup.append(_schedule_browser)

    web.run_app(app, host=host, port=port, print=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy Web Monitor PPG song phương 2 tay.")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ host (mặc định 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Cổng HTTP/WebSocket (mặc định 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt.")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
