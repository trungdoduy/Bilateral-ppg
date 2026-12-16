"""
Standalone Stage 1 Hardware & Runtime Benchmark Script (No Firmware Changes Required).

Runs a single 60-second session using the unmodified `ppg_core.py` + `server.py`
pipeline and unmodified ESP32-S3 firmware (`PPG,<seq>,<t_us>,<rawRed>,<rawIR>`)
to measure:
  1. Raw serial telemetry per sensor (`seq`, `t_us`, `t_pc`, `raw_red`, `raw_ir`):
     - Actual sampling rate `fs_actual = delta_seq / delta_t_us` (and OLS slope)
     - Inter-sensor sampling rate mismatch (Hz, %, ppm) and equivalent drift
     - Packet loss rate (%) from `seq` discontinuities
     - Hardware timestamp step & one-sided USB latency residual diagnostics
  2. Real-time host performance at 20 FPS WebSocket streaming:
     - Python process CPU utilization (%) via `psutil` (both 1-core basis and
       normalized across all logical cores, plus exact cumulative CPU time %)
     - Process RSS memory (MB)
     - Frame build latency (`get_frame_payload`), WebSocket push transport latency,
       and end-to-end build-to-client-decode latency (ms) at 20 FPS.

Usage:
  # Live hardware run (auto-detects 2 USB-Serial COM ports, runs 60 s):
  python benchmark_runtime_raw.py

  # Live hardware run with explicit COM ports:
  python benchmark_runtime_raw.py --port-a COM10 --port-b COM11 --duration 60

  # Dry-run without hardware (benchmarks real CPU % & 20 FPS WebSocket latency via CSV playback):
  python benchmark_runtime_raw.py --playback ../recordings/0_5_0_0_0_0_60s_20261205_221445.csv --duration 15
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import platform
import sys
import threading
import time
from datetime import datetime
from typing import Any

import aiohttp
import numpy as np
from aiohttp import WSMsgType, web

try:
    import psutil
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'psutil'. Install project requirements first:\n"
        "    pip install -r requirements.txt"
    ) from exc

if sys.platform.startswith("win"):
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
        if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _resolve_web_monitor_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "web_monitor"),
        os.path.abspath(os.path.join(script_dir, "..", "web_monitor")),
        script_dir,
        os.path.abspath(os.path.join(script_dir, "..", "..", "PP", "4. Theo dõi liên tục", "web_monitor")),
    ]
    for path in candidates:
        if os.path.isfile(os.path.join(path, "ppg_core.py")) and os.path.isfile(os.path.join(path, "server.py")):
            return path
    raise FileNotFoundError(f"Could not locate web_monitor/ppg_core.py and server.py from {script_dir}")


WEB_MONITOR_DIR = _resolve_web_monitor_dir()
if WEB_MONITOR_DIR not in sys.path:
    sys.path.insert(0, WEB_MONITOR_DIR)

import ppg_core  # noqa: E402
from server import create_app  # noqa: E402


def _stats_dict(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {
            "n": 0, "mean": None, "sd": None, "median": None,
            "p5": None, "p10": None, "p85": None, "p95": None, "p99": None,
            "min": None, "max": None,
        }
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "p5": float(np.percentile(arr, 5.0)),
        "p10": float(np.percentile(arr, 10.0)),
        "p85": float(np.percentile(arr, 85.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "p99": float(np.percentile(arr, 99.0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    denom = float(np.sum(dx * dx))
    if denom <= 1e-12:
        return None
    return float(np.sum(dx * (y - ym)) / denom)


def analyze_raw_channel(rows: list[tuple[str, str, int | None, int | None, float, float, float]]) -> dict[str, Any]:
    """Compute fs_actual, packet loss from seq jumps, and USB residual stats for one sensor."""
    if not rows:
        return {"received_packets": 0, "error": "No packets captured in measurement window."}

    slot = rows[0][0]
    port = rows[0][1]
    n_rx = len(rows)

    seqs = [r[2] for r in rows]
    t_us_list = [r[3] for r in rows]
    t_pc = np.array([r[4] for r in rows], dtype=float)

    has_hw = all((s is not None and tu is not None) for s, tu in zip(seqs, t_us_list))
    if not has_hw:
        span_pc = float(t_pc[-1] - t_pc[0]) if n_rx >= 2 else 0.0
        return {
            "slot": slot,
            "port": port,
            "has_hw_ts": False,
            "received_packets": n_rx,
            "fs_pc_hz": ((n_rx - 1) / span_pc) if span_pc > 0 else None,
            "warning": "Packets lack hardware seq/t_us (legacy firmware format).",
        }

    seq_arr = np.array(seqs, dtype=np.int64)
    t_us_arr = np.array(t_us_list, dtype=np.int64)
    t_esp_s = t_us_arr.astype(float) * 1e-6

    dseq = np.diff(seq_arr)
    dt_us = np.diff(t_us_arr)

    resets_or_backwards = int(np.sum((dseq <= 0) | (dt_us < 0)))
    dropped_packets = int(np.sum(np.maximum(0, dseq[dseq > 0] - 1)))
    jump_events = int(np.sum(dseq > 1))
    max_seq_gap = int(np.max(dseq[dseq > 0] - 1)) if np.any(dseq > 0) else 0

    delta_seq = int(seq_arr[-1] - seq_arr[0])
    expected_packets = n_rx + dropped_packets
    packet_loss_pct = (100.0 * dropped_packets / expected_packets) if expected_packets > 0 else 0.0

    dur_hw_s = float((t_us_arr[-1] - t_us_arr[0]) * 1e-6)
    dur_pc_s = float(t_pc[-1] - t_pc[0])

    fs_hw_endpoint = (delta_seq / dur_hw_s) if (dur_hw_s > 0 and resets_or_backwards == 0) else None
    fs_pc_endpoint = (delta_seq / dur_pc_s) if (dur_pc_s > 0 and resets_or_backwards == 0) else None

    # OLS slope of seq vs relative t_esp_s (immune to endpoint FIFO burst jitter)
    t_esp_rel = (t_us_arr - t_us_arr[0]).astype(float) * 1e-6
    seq_rel = (seq_arr - seq_arr[0]).astype(float)
    fs_hw_ols = _ols_slope(t_esp_rel, seq_rel) if resets_or_backwards == 0 else None
    fs_pc_ols = _ols_slope(t_pc - t_pc[0], seq_rel) if resets_or_backwards == 0 else None

    fs_primary = fs_hw_endpoint if fs_hw_endpoint is not None else fs_hw_ols
    fs_err_pct = ((fs_primary - 100.0) / 100.0 * 100.0) if fs_primary is not None else None
    fs_err_ppm = (fs_err_pct * 1e4) if fs_err_pct is not None else None

    # USB latency residual diagnostics over the exact 20 s regression window of ppg_core.map_hw_to_pc_time
    fit_start = max(0, len(t_pc) - ppg_core.SYNC_FIT_MAX_SAMPLES)
    t_mapped, _ = ppg_core.map_hw_to_pc_time(t_pc[fit_start:], t_esp_s[fit_start:])
    res_ms = (t_pc[fit_start:] - t_mapped) * 1000.0
    res_stats = _stats_dict(res_ms)
    # Difference between 85%-inlier baseline (mean residual ~ 0) and fastest 5% lower envelope
    bias_85_vs_p5_ms = float(-res_stats["p5"]) if res_stats["p5"] is not None else None

    burst_10ms_pct = (100.0 * float(np.sum(dt_us == 10000)) / len(dt_us)) if len(dt_us) > 0 else 0.0

    return {
        "slot": slot,
        "port": port,
        "has_hw_ts": True,
        "received_packets": n_rx,
        "seq_first": int(seq_arr[0]),
        "seq_last": int(seq_arr[-1]),
        "delta_seq": delta_seq,
        "expected_packets": expected_packets,
        "dropped_packets": dropped_packets,
        "jump_events": jump_events,
        "max_seq_gap": max_seq_gap,
        "packet_loss_pct": packet_loss_pct,
        "resets_or_non_monotonic": resets_or_backwards,
        "duration_hw_s": dur_hw_s,
        "duration_pc_s": dur_pc_s,
        "fs_actual_hw_endpoint_hz": fs_hw_endpoint,
        "fs_actual_hw_ols_hz": fs_hw_ols,
        "fs_actual_pc_endpoint_hz": fs_pc_endpoint,
        "fs_actual_pc_ols_hz": fs_pc_ols,
        "fs_deviation_from_100hz_pct": fs_err_pct,
        "fs_deviation_from_100hz_ppm": fs_err_ppm,
        "dt_us_stats": _stats_dict(dt_us.astype(float)),
        "dt_us_exact_10000_pct": burst_10ms_pct,
        "usb_residual_ms": res_stats,
        "intercept_bias_85_vs_p5_ms": bias_85_vs_p5_ms,
    }


def _select_ports(port_a: str | None, port_b: str | None) -> tuple[str, str]:
    detected = ppg_core.list_available_com_ports()
    if port_a and port_b:
        return port_a, port_b

    usb_ports = [p for p in detected if not p["is_bluetooth"]]
    print("Detected serial ports:")
    if not detected:
        print("  (none)")
    for p in detected:
        tag = "BT" if p["is_bluetooth"] else "USB"
        print(f"  - {p['device']} [{tag}]: {p['description']}")

    if len(usb_ports) < 2:
        raise RuntimeError(
            f"Need 2 USB-Serial COM ports for live benchmark, found {len(usb_ports)}. "
            "Plug in both ESP32-S3 boards or specify --port-a COMx --port-b COMy "
            "(or use --playback <csv_path> for an offline CPU/WebSocket dry-run)."
        )
    chosen_a = port_a or usb_ports[0]["device"]
    chosen_b = port_b or next(p["device"] for p in usb_ports if p["device"] != chosen_a)
    return chosen_a, chosen_b


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    mode = "PLAYBACK" if args.playback else "LIVE"
    port_a: str | None = None
    port_b: str | None = None
    if mode == "LIVE":
        port_a, port_b = _select_ports(args.port_a, args.port_b)
        print(f"\n[LIVE MODE] Port A = {port_a} | Port B = {port_b} | Baud = {args.baud}")
    else:
        if not os.path.isfile(args.playback):
            raise FileNotFoundError(f"Playback CSV not found: {args.playback}")
        print(f"\n[PLAYBACK DRY-RUN] CSV = {args.playback}")
        print("  NOTE: Playback uses synthetic 100.00 Hz seq/t_us. For real MAX30102 fs_actual &")
        print("        hardware packet loss, run live mode with both ESP32-S3 boards plugged in.")

    # Non-invasive raw packet tap (wraps ChannelBuffer.push at runtime without modifying ppg_core.py)
    capture_active = False
    raw_packets_a: list[tuple[str, str, int | None, int | None, float, float, float]] = []
    raw_packets_b: list[tuple[str, str, int | None, int | None, float, float, float]] = []
    orig_push = ppg_core.ChannelBuffer.push

    def _tapped_push(
        self_buf: ppg_core.ChannelBuffer,
        t_pc: float,
        has_hw_ts: bool,
        seq: int | None,
        t_esp: float | None,
        red: float,
        ir: float,
    ) -> None:
        if capture_active:
            t_us_int = int(round(t_esp * 1e6)) if (has_hw_ts and t_esp is not None) else None
            rec = (self_buf.slot, self_buf.port_name, seq, t_us_int, t_pc, red, ir)
            if self_buf.slot == "A":
                raw_packets_a.append(rec)
            else:
                raw_packets_b.append(rec)
        orig_push(self_buf, t_pc, has_hw_ts, seq, t_esp, red, ir)

    ppg_core.ChannelBuffer.push = _tapped_push  # type: ignore[method-assign]

    app = create_app()
    session: ppg_core.DualPPGSession = app["session"]

    # Non-invasive frame-build timing wrapper on session.get_frame_payload
    orig_get_frame = session.get_frame_payload
    frame_meta_lock = threading.Lock()
    frame_meta: dict[int, dict[str, Any]] = {}
    frame_counter = 0

    def _timed_get_frame() -> dict[str, Any]:
        nonlocal frame_counter
        prev_eval_t = session.last_feat_eval_t
        t0 = time.perf_counter()
        payload = orig_get_frame()
        t1 = time.perf_counter()
        feat_updated = session.last_feat_eval_t != prev_eval_t
        with frame_meta_lock:
            frame_counter += 1
            fseq = frame_counter
            frame_meta[fseq] = {
                "t_build_start": t0,
                "t_build_end": t1,
                "build_ms": (t1 - t0) * 1000.0,
                "features_updated": feat_updated,
            }
            # Trim stale entries if client hasn't connected yet
            if len(frame_meta) > 500:
                oldest = min(frame_meta)
                frame_meta.pop(oldest, None)
        payload["_bench_seq"] = fseq
        return payload

    session.get_frame_payload = _timed_get_frame  # type: ignore[method-assign]

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    actual_port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    ws_url = f"http://{args.host}:{actual_port}/ws"

    ws_records: list[dict[str, Any]] = []
    cpu_samples_1core: list[float] = []
    cpu_samples_sys_norm: list[float] = []
    sys_cpu_samples: list[float] = []
    rss_mb_samples: list[float] = []

    proc = psutil.Process(os.getpid())
    logical_cores = psutil.cpu_count(logical=True) or 1
    physical_cores = psutil.cpu_count(logical=False) or logical_cores

    t_meas_start = 0.0
    t_meas_end = 0.0
    cpu_times_start = None
    cpu_times_end = None

    try:
        if mode == "LIVE":
            assert port_a and port_b
            session.start_live(
                port_a=port_a,
                port_b=port_b,
                baud_rate=args.baud,
                auto_identify=False,
                input_is_inverted=False,
            )
        else:
            meta_path = args.playback.replace(".csv", "_meta.json")
            inverted = False
            if os.path.isfile(meta_path):
                with open(meta_path, "r", encoding="utf-8") as mf:
                    inverted = json.load(mf).get("polarity") == "inverted"
            session.start_playback(csv_path=args.playback, input_is_inverted=inverted)

        # Wait for both channels to start streaming
        print("Waiting for both channels to stream packets...")
        wait_deadline = time.perf_counter() + args.connect_timeout
        while True:
            assert session.ch_a is not None and session.ch_b is not None
            _, ia = session.ch_a.snapshot()
            _, ib = session.ch_b.snapshot()
            if ia["error"] or ib["error"]:
                raise RuntimeError(f"Serial error: A={ia['error']} | B={ib['error']}")
            if ia["total_packets"] >= 5 and ib["total_packets"] >= 5:
                break
            if time.perf_counter() > wait_deadline:
                raise TimeoutError(
                    f"Timed out waiting for packets (A={ia['total_packets']} pkts, B={ib['total_packets']} pkts). "
                    "Check USB connections and firmware IR_R_s3.ino."
                )
            await asyncio.sleep(0.1)

        if mode == "LIVE":
            print("  TIP: Keep BOTH fingers on the MAX30102 clips during the 60 s run so full")
            print("       DSP filtering & feature extraction load is profiled accurately.")
        print(f"Both channels streaming! Running {args.warmup:.1f} s warmup...")
        ws_stop = asyncio.Event()
        ws_capture = False

        async def _ws_client_loop() -> None:
            last_recv_t: float | None = None
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(ws_url, max_msg_size=16 * 1024 * 1024) as ws:
                    async for msg in ws:
                        if ws_stop.is_set():
                            break
                        if msg.type == WSMsgType.TEXT:
                            t_recv = time.perf_counter()
                            raw_text = msg.data
                            data = json.loads(raw_text)
                            t_decoded = time.perf_counter()
                            fseq = data.get("_bench_seq")
                            meta_entry = None
                            if fseq is not None:
                                with frame_meta_lock:
                                    meta_entry = frame_meta.pop(int(fseq), None)
                            if ws_capture and meta_entry is not None:
                                interval_ms = (t_recv - last_recv_t) * 1000.0 if last_recv_t is not None else None
                                last_recv_t = t_recv
                                ps = data.get("ports_status") or {}
                                both_on = bool(ps.get("left_finger_on") and ps.get("right_finger_on"))
                                ws_records.append({
                                    "frame_seq": int(fseq),
                                    "t_build_start": meta_entry["t_build_start"],
                                    "build_ms": meta_entry["build_ms"],
                                    "ws_transport_ms": (t_recv - meta_entry["t_build_end"]) * 1000.0,
                                    "json_decode_ms": (t_decoded - t_recv) * 1000.0,
                                    "e2e_push_ms": (t_decoded - meta_entry["t_build_start"]) * 1000.0,
                                    "interval_ms": interval_ms,
                                    "payload_bytes": len(raw_text.encode("utf-8")),
                                    "features_updated": bool(meta_entry["features_updated"]),
                                    "both_fingers_on": both_on,
                                })
                        elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                            break

        ws_task = asyncio.create_task(_ws_client_loop())
        await asyncio.sleep(args.warmup)

        # Prime psutil counters and begin measurement window
        proc.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        cpu_times_start = proc.cpu_times()
        t_meas_start = time.perf_counter()
        capture_active = True
        ws_capture = True
        print(f"Recording raw serial + runtime benchmark for {args.duration:.1f} s...")

        next_tick = t_meas_start + args.cpu_interval
        end_target = t_meas_start + args.duration
        last_progress = t_meas_start
        while True:
            now = time.perf_counter()
            if now >= end_target:
                break
            sleep_s = min(next_tick - now, end_target - now)
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)
            now = time.perf_counter()
            if now >= next_tick - 1e-3:
                c_1core = proc.cpu_percent(interval=None)
                c_sys = psutil.cpu_percent(interval=None)
                rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
                cpu_samples_1core.append(float(c_1core))
                cpu_samples_sys_norm.append(float(c_1core / logical_cores))
                sys_cpu_samples.append(float(c_sys))
                rss_mb_samples.append(float(rss_mb))
                next_tick += args.cpu_interval
            if now - last_progress >= 10.0:
                elapsed = now - t_meas_start
                print(
                    f"  [{elapsed:5.1f}s / {args.duration:.0f}s] "
                    f"pkts A={len(raw_packets_a)} B={len(raw_packets_b)} | "
                    f"ws_frames={len(ws_records)} | "
                    f"CPU(1-core)={cpu_samples_1core[-1]:.1f}%"
                )
                last_progress = now

        capture_active = False
        ws_capture = False
        t_meas_end = time.perf_counter()
        cpu_times_end = proc.cpu_times()

        ws_stop.set()
        ws_task.cancel()
        try:
            await ws_task
        except asyncio.CancelledError:
            pass
    finally:
        session.stop()
        await runner.cleanup()
        ppg_core.ChannelBuffer.push = orig_push  # type: ignore[method-assign]

    wall_elapsed_s = max(1e-6, t_meas_end - t_meas_start)
    cum_cpu_s = (
        (cpu_times_end.user - cpu_times_start.user) + (cpu_times_end.system - cpu_times_start.system)
        if (cpu_times_start is not None and cpu_times_end is not None)
        else 0.0
    )
    cum_cpu_1core_pct = 100.0 * cum_cpu_s / wall_elapsed_s
    cum_cpu_sys_norm_pct = cum_cpu_1core_pct / logical_cores

    chan_a = analyze_raw_channel(raw_packets_a)
    chan_b = analyze_raw_channel(raw_packets_b)

    # Inter-sensor rate mismatch
    fs_a = chan_a.get("fs_actual_hw_endpoint_hz")
    fs_b = chan_b.get("fs_actual_hw_endpoint_hz")
    inter_sensor: dict[str, Any] = {}
    if fs_a is not None and fs_b is not None:
        mean_fs = 0.5 * (fs_a + fs_b)
        diff_hz = fs_a - fs_b
        mismatch_pct = 100.0 * abs(diff_hz) / mean_fs
        mismatch_ppm = mismatch_pct * 1e4
        inter_sensor = {
            "delta_fs_a_minus_b_hz": diff_hz,
            "mismatch_pct": mismatch_pct,
            "mismatch_ppm": mismatch_ppm,
            "projected_naive_drift_20s_ms": abs(diff_hz) / mean_fs * 20000.0,
            "projected_naive_drift_60s_ms": abs(diff_hz) / mean_fs * 60000.0,
        }

    # WebSocket latency & FPS stats
    build_all = [r["build_ms"] for r in ws_records]
    build_disp = [r["build_ms"] for r in ws_records if not r["features_updated"]]
    build_feat = [r["build_ms"] for r in ws_records if r["features_updated"]]
    transport_all = [r["ws_transport_ms"] for r in ws_records]
    e2e_all = [r["e2e_push_ms"] for r in ws_records]
    intervals = [r["interval_ms"] for r in ws_records if r["interval_ms"] is not None]
    payload_kb = [r["payload_bytes"] / 1024.0 for r in ws_records]
    achieved_fps = (1000.0 / float(np.mean(intervals))) if intervals else 0.0
    both_on_count = sum(1 for r in ws_records if r["both_fingers_on"])
    both_on_pct = (100.0 * both_on_count / len(ws_records)) if ws_records else 0.0

    summary: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "duration_requested_s": args.duration,
        "duration_measured_s": wall_elapsed_s,
        "warmup_s": args.warmup,
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "logical_cores": logical_cores,
            "physical_cores": physical_cores,
            "psutil_version": psutil.__version__,
        },
        "channel_a": chan_a,
        "channel_b": chan_b,
        "inter_sensor_rate": inter_sensor,
        "cpu_memory": {
            "sample_interval_s": args.cpu_interval,
            "process_cpu_1core_pct": _stats_dict(cpu_samples_1core),
            "process_cpu_total_system_norm_pct": _stats_dict(cpu_samples_sys_norm),
            "process_cpu_cumulative_1core_pct": cum_cpu_1core_pct,
            "process_cpu_cumulative_total_system_norm_pct": cum_cpu_sys_norm_pct,
            "system_wide_cpu_pct": _stats_dict(sys_cpu_samples),
            "process_rss_mb": _stats_dict(rss_mb_samples),
        },
        "websocket_20fps": {
            "frames_received": len(ws_records),
            "achieved_fps": achieved_fps,
            "both_fingers_contact_pct": both_on_pct,
            "frame_interval_ms": _stats_dict(intervals),
            "frame_build_all_ms": _stats_dict(build_all),
            "frame_build_display_only_ms": _stats_dict(build_disp),
            "frame_build_with_features_ms": _stats_dict(build_feat),
            "ws_transport_ms": _stats_dict(transport_all),
            "e2e_push_ms": _stats_dict(e2e_all),
            "payload_size_kb": _stats_dict(payload_kb),
        },
    }

    # Persist logs and summary
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = mode.lower()

    raw_csv_path = os.path.join(out_dir, f"raw_serial_{mode_tag}_{ts_tag}.csv")
    with open(raw_csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["slot", "port", "seq", "t_us", "t_pc", "raw_red", "raw_ir"])
        all_raw = sorted(raw_packets_a + raw_packets_b, key=lambda x: x[4])
        for slot, port, seq, t_us_int, t_pc_val, red_v, ir_v in all_raw:
            writer.writerow([
                slot,
                port,
                "" if seq is None else seq,
                "" if t_us_int is None else t_us_int,
                f"{t_pc_val:.6f}",
                f"{red_v:.1f}",
                f"{ir_v:.1f}",
            ])

    ws_csv_path = os.path.join(out_dir, f"ws_frames_{mode_tag}_{ts_tag}.csv")
    with open(ws_csv_path, "w", newline="", encoding="utf-8") as wf:
        writer = csv.writer(wf)
        writer.writerow([
            "frame_seq", "t_build_start", "build_ms", "ws_transport_ms",
            "json_decode_ms", "e2e_push_ms", "interval_ms", "payload_bytes", "features_updated",
        ])
        for row in ws_records:
            writer.writerow([
                row["frame_seq"],
                f"{row['t_build_start']:.6f}",
                f"{row['build_ms']:.3f}",
                f"{row['ws_transport_ms']:.3f}",
                f"{row['json_decode_ms']:.3f}",
                f"{row['e2e_push_ms']:.3f}",
                "" if row["interval_ms"] is None else f"{row['interval_ms']:.3f}",
                row["payload_bytes"],
                int(row["features_updated"]),
            ])

    summary["artifacts"] = {
        "raw_serial_csv": raw_csv_path,
        "ws_frames_csv": ws_csv_path,
    }
    json_path = os.path.join(out_dir, f"benchmark_summary_{mode_tag}_{ts_tag}.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)

    md_path = os.path.join(out_dir, f"benchmark_summary_{mode_tag}_{ts_tag}.md")
    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write(format_summary_markdown(summary))

    summary["artifacts"]["summary_json"] = json_path
    summary["artifacts"]["summary_md"] = md_path
    return summary


def _f(val: float | None, fmt: str = ".2f") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return format(val, fmt)


def format_summary_markdown(s: dict[str, Any]) -> str:
    sys_info = s["system"]
    ca = s["channel_a"]
    cb = s["channel_b"]
    cm = s["cpu_memory"]
    ws = s["websocket_20fps"]
    inter = s["inter_sensor_rate"]

    lines = [
        f"# Runtime & Raw Serial Benchmark Summary ({s['mode']} Mode)",
        "",
        f"- **Timestamp:** {s['timestamp']}",
        f"- **Measured Duration:** {s['duration_measured_s']:.2f} s (warmup {s['warmup_s']:.1f} s)",
        f"- **Host:** {sys_info['platform']} | Python {sys_info['python_version']} | "
        f"{sys_info['physical_cores']} physical / {sys_info['logical_cores']} logical cores | psutil {sys_info['psutil_version']}",
        "",
        "## 1. Raw Serial Telemetry (`fs_actual` & Packet Loss from `seq`)",
        "",
        "| Sensor | Port | Received Pkts | Dropped Pkts (`seq` jumps) | Packet Loss (%) | `fs_actual` Endpoint (Hz) | `fs_actual` OLS (Hz) | Deviation vs 100 Hz (%) | USB Residual P5 / P50 / P95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for label, ch in [("Slot A", ca), ("Slot B", cb)]:
        if ch.get("has_hw_ts"):
            ur = ch["usb_residual_ms"]
            res_str = f"{_f(ur['p5'], '+.2f')} / {_f(ur['median'], '+.2f')} / {_f(ur['p95'], '+.2f')}"
            lines.append(
                f"| {label} | {ch['port']} | {ch['received_packets']} | {ch['dropped_packets']} | "
                f"{ch['packet_loss_pct']:.4f}% | {_f(ch['fs_actual_hw_endpoint_hz'], '.4f')} | "
                f"{_f(ch['fs_actual_hw_ols_hz'], '.4f')} | {_f(ch['fs_deviation_from_100hz_pct'], '+.4f')}% | {res_str} |"
            )
        else:
            lines.append(f"| {label} | {ch.get('port', 'N/A')} | {ch.get('received_packets', 0)} | N/A | N/A | N/A | N/A | N/A | N/A |")

    if inter:
        lines.extend([
            "",
            f"- **Inter-sensor rate mismatch (`A - B`):** `{inter['delta_fs_a_minus_b_hz']:+.4f} Hz` "
            f"(`{inter['mismatch_pct']:.4f}%` / `{inter['mismatch_ppm']:.1f} ppm`), "
            f"equivalent to `{inter['projected_naive_drift_20s_ms']:.1f} ms / 20 s` "
            f"(`{inter['projected_naive_drift_60s_ms']:.1f} ms / 60 s`) under naive 1-to-1 sample pairing.",
        ])

    c1 = cm["process_cpu_1core_pct"]
    cn = cm["process_cpu_total_system_norm_pct"]
    rss = cm["process_rss_mb"]
    lines.extend([
        "",
        "## 2. Host Process CPU & Memory (`psutil`)",
        "",
        "| Metric | Mean ± SD | Median | P95 | Max | Cumulative Avg |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Python Process CPU (1-core basis, %) | {_f(c1['mean'])} ± {_f(c1['sd'])} | {_f(c1['median'])} | {_f(c1['p95'])} | {_f(c1['max'])} | {cm['process_cpu_cumulative_1core_pct']:.2f}% |",
        f"| Python Process CPU (normalized to {sys_info['logical_cores']} logical cores, %) | {_f(cn['mean'])} ± {_f(cn['sd'])} | {_f(cn['median'])} | {_f(cn['p95'])} | {_f(cn['max'])} | {cm['process_cpu_cumulative_total_system_norm_pct']:.2f}% |",
        f"| Process Memory RSS (MB) | {_f(rss['mean'], '.1f')} ± {_f(rss['sd'], '.1f')} | {_f(rss['median'], '.1f')} | {_f(rss['p95'], '.1f')} | {_f(rss['max'], '.1f')} | — |",
        "",
        "## 3. WebSocket 20 FPS Frame Push Latency",
        "",
        f"- **Frames received:** `{ws['frames_received']}` | **Achieved rate:** `{ws['achieved_fps']:.2f} FPS` "
        f"| **Mean payload size:** `{_f(ws['payload_size_kb']['mean'], '.1f')} KB` "
        f"| **Bilateral finger contact:** `{ws['both_fingers_contact_pct']:.1f}%`",
        *(
            [
                "- **WARNING:** Bilateral finger contact was below 80%; Butterworth filtering and "
                "feature extraction were idle on non-contact frames, so CPU/build latency is understated."
            ]
            if ws["both_fingers_contact_pct"] < 80.0
            else []
        ),
        "",
        "| Latency Component (ms) | N | Mean ± SD | Median | P95 | P99 | Max |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, key in [
        ("Frame build — all frames (`get_frame_payload`)", "frame_build_all_ms"),
        ("Frame build — display-only frames", "frame_build_display_only_ms"),
        ("Frame build — feature-update frames (4 s step)", "frame_build_with_features_ms"),
        ("WebSocket transport (JSON send -> client recv)", "ws_transport_ms"),
        ("End-to-end push (build start -> client JSON decode)", "e2e_push_ms"),
        ("Inter-frame arrival interval (ms)", "frame_interval_ms"),
    ]:
        st = ws[key]
        lines.append(
            f"| {name} | {st['n']} | {_f(st['mean'])} ± {_f(st['sd'])} | "
            f"{_f(st['median'])} | {_f(st['p95'])} | {_f(st['p99'])} | {_f(st['max'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1 standalone 60 s raw COM logger + psutil CPU & 20 FPS WebSocket benchmark."
    )
    parser.add_argument("--port-a", type=str, default=None, help="First ESP32-S3 COM port (e.g., COM10). Auto-detected if omitted.")
    parser.add_argument("--port-b", type=str, default=None, help="Second ESP32-S3 COM port (e.g., COM11). Auto-detected if omitted.")
    parser.add_argument("--baud", type=int, default=ppg_core.BAUD_RATE_DEFAULT, help="Serial baud rate (default 115200).")
    parser.add_argument("--duration", type=float, default=60.0, help="Benchmark measurement duration in seconds (default 60.0).")
    parser.add_argument("--warmup", type=float, default=3.0, help="Warmup duration before logging in seconds (default 3.0).")
    parser.add_argument("--cpu-interval", type=float, default=1.0, help="psutil CPU sampling interval in seconds (default 1.0).")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Local WebSocket server host.")
    parser.add_argument("--port", type=int, default=0, help="Local WebSocket server port (0 = auto free port).")
    parser.add_argument("--connect-timeout", type=float, default=15.0, help="Seconds to wait for initial packets from both ports.")
    parser.add_argument("--playback", type=str, default=None, help="Optional CSV file for offline playback dry-run (CPU/WS latency only).")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark_logs"),
        help="Output directory for raw packet CSV and benchmark summaries.",
    )
    args = parser.parse_args()

    summary = asyncio.run(run_benchmark(args))
    print("\n" + "=" * 88)
    print(format_summary_markdown(summary))
    print("=" * 88)
    print("Saved benchmark files:")
    for k, v in summary["artifacts"].items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
