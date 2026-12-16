"""
Real-time acquisition and synchronization core for two independent ESP32-S3 nodes,
automated Left/Right hand identification, zero-phase bandpass filtering (with display
polarity inversion), shared core feature extraction, and timed CSV recording.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import serial
from scipy import integrate, signal
from serial.tools import list_ports


# ==============================================================================
# HẰNG SỐ CẤU HÌNH HỆ THỐNG
# ==============================================================================
TARGET_FS = 100.0                # Common synchronized time grid (100 Hz -> 10 ms/sample)
BAUD_RATE_DEFAULT = 115200
ADC_MAX_18BIT = 262143.0
FINGER_THRESHOLD = 50000.0       # Finger contact detection threshold (18-bit ADC)

DISPLAY_WINDOW_SEC = 5.0         # Trailing live waveform display window (seconds)
FEATURE_WINDOW_SEC = 20.0        # Stable sliding feature window (seconds)
FEATURE_STEP_SEC = 4.0           # Feature update step once 20 s buffer is full (80% overlap)
FEATURE_WARMUP_STEP_SEC = 1.0    # Fast warm-up feature update step (3 s -> 20 s)
FILTER_PAD_SEC = 4.0             # Historical filter padding to suppress IIR boundary transients
CHANNEL_BUFFER_MAXLEN = 4000     # 40 s circular ring buffer per COM port at 100 Hz
SYNC_FIT_MAX_SAMPLES = 2000      # Trailing 20 s window for two-step linear clock-drift regression

BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 8.0
BANDPASS_ORDER = 4

CALIB_CLEAR_HOLD_SEC = 0.4       # Hold time with both sensors empty before entering Step 1
CALIB_FINGER_HOLD_SEC = 0.8      # Hold time required to lock Left / Right hand assignment


# ==============================================================================
# SIGNAL PROCESSING & PHYSIOLOGICAL FEATURE UTILITIES
# ==============================================================================
def list_available_com_ports() -> list[dict[str, str]]:
    """Scan available serial COM ports on the host computer."""
    ports = []
    for p in list_ports.comports():
        ports.append({
            "device": p.device,
            "description": p.description or p.device,
            "hwid": p.hwid or "",
            "is_bluetooth": "BTHENUM" in (p.hwid or "").upper()
                            or "BLUETOOTH" in (p.description or "").upper(),
        })
    # Prioritize USB-Serial ports over Bluetooth COM ports
    ports.sort(key=lambda item: (item["is_bluetooth"], item["device"]))
    return ports


def butter_bandpass_zero_phase(
    data: np.ndarray,
    lowcut: float = BANDPASS_LOW_HZ,
    highcut: float = BANDPASS_HIGH_HZ,
    fs: float = TARGET_FS,
    order: int = BANDPASS_ORDER,
) -> np.ndarray:
    """Zero-phase forward-backward Butterworth bandpass filter."""
    n = len(data)
    if n < 30 or fs <= 2.0 * lowcut + 1.0:
        return np.zeros_like(data, dtype=float)
    nyq = 0.5 * fs
    low = max(1e-4, lowcut / nyq)
    high = min(0.95, highcut / nyq)
    if low >= high:
        return np.zeros_like(data, dtype=float)
    b, a = signal.butter(order, [low, high], btype="band")
    padlen = min(3 * max(len(a), len(b)), n - 1)
    return signal.filtfilt(b, a, data, padlen=padlen)


def smooth_normalize(
    data: np.ndarray,
    current_scale: float,
    alpha: float = 0.08,
) -> tuple[np.ndarray, float]:
    """Smooth zero-centered normalization within [-1.0, 1.0] without abrupt jumps."""
    if len(data) == 0:
        return data, current_scale
    centered = data - np.mean(data)
    # Use 2nd-98th percentile range so single noise spikes do not compress the plot
    p_low, p_high = np.percentile(centered, [2.0, 98.0])
    robust_ptp = float(p_high - p_low)
    if robust_ptp < 1e-4:
        robust_ptp = 1.0

    if current_scale <= 1e-3 or current_scale == 1.0 and robust_ptp > 5.0:
        new_scale = robust_ptp
    else:
        new_scale = (1.0 - alpha) * current_scale + alpha * robust_ptp

    norm = centered / (0.5 * new_scale + 1e-6)
    norm = np.clip(norm, -1.45, 1.45)
    return norm, float(new_scale)


def estimate_spo2_maxim(
    red_raw: np.ndarray,
    ir_raw: np.ndarray,
    red_ac: np.ndarray,
    ir_ac: np.ndarray,
    input_is_inverted: bool = False,
) -> float | None:
    """
    Estimate an uncalibrated SpO2 index via the Maxim Integrated MAXREFDES117# polynomial:
        R = (AC_red / DC_red) / (AC_ir / DC_ir)
        SpO2 = -45.060 * R^2 + 30.354 * R + 94.845
    Uses AC_rms (standard deviation) and uninverted raw optical DC (non-clinical index).
    Returns None if optical DC is invalid (e.g., pre-filtered or normalized input).
    """
    if len(red_raw) < 20 or len(ir_raw) < 20:
        return None

    mean_red = float(np.mean(red_raw))
    mean_ir = float(np.mean(ir_raw))

    if input_is_inverted:
        dc_red = ADC_MAX_18BIT - mean_red
        dc_ir = ADC_MAX_18BIT - mean_ir
    else:
        dc_red = mean_red
        dc_ir = mean_ir

    # Validate positive optical DC baseline (reject normalized [0, 1] inputs)
    if dc_red < 10000.0 or dc_ir < 10000.0:
        return None

    ac_red = float(np.std(red_ac))
    ac_ir = float(np.std(ir_ac))
    if ac_ir < 1e-3 or ac_red <= 0.0:
        return None

    r_ratio = (ac_red / dc_red) / (ac_ir / dc_ir)
    if not (0.05 <= r_ratio <= 2.5):
        return None

    spo2 = -45.060 * (r_ratio ** 2) + 30.354 * r_ratio + 94.845
    return float(np.clip(spo2, 50.0, 100.0))


def detect_systolic_peaks_and_cycles(
    sig_ac: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """
    Detect systolic peaks and extract per-cycle morphology (RT, HPW, PPGA)
    with systolic-window gating to avoid misidentifying diastolic peaks / dicrotic notches.
    """
    n = len(sig_ac)
    if n < int(1.5 * fs):
        return np.array([], dtype=int), []

    # 1. Locate systolic feet (onsets) as cardiac cycle boundaries
    sig_std = float(np.std(sig_ac))
    if sig_std < 1e-6:
        return np.array([], dtype=int), []

    min_beat_dist = max(1, int(0.42 * fs))
    onsets, _ = signal.find_peaks(
        -sig_ac,
        distance=min_beat_dist,
        prominence=0.35 * sig_std,
    )

    cycles: list[dict[str, float]] = []
    peak_indices: list[int] = []

    if len(onsets) >= 2:
        for i in range(len(onsets) - 1):
            st, en = int(onsets[i]), int(onsets[i + 1])
            cyc_len = en - st
            cyc_dur = cyc_len / fs
            # Reject intervals too short (<0.38 s, >158 BPM) or too long (>1.6 s, <37.5 BPM)
            if cyc_dur < 0.38 or cyc_dur > 1.60:
                continue

            cyc = sig_ac[st:en]
            y_min = float(np.min(cyc))
            y_max_global = float(np.max(cyc))
            ptp = y_max_global - y_min
            if ptp < 0.25 * sig_std:
                continue

            # Restrict systolic peak search to the early systolic phase (<= 0.36 s)
            # to avoid locking onto a locally taller reflected diastolic peak.
            cand_peaks, _ = signal.find_peaks(cyc, prominence=0.12 * ptp)
            sys_limit = max(2, int(min(0.36, 0.48 * cyc_dur) * fs))
            sys_cands = [
                int(p) for p in cand_peaks
                if 1 <= p <= sys_limit and (cyc[p] - y_min) >= 0.65 * ptp
            ]

            if sys_cands:
                # Prefer the highest local peak inside the valid systolic window
                p_local = max(sys_cands, key=lambda idx: cyc[idx])
            else:
                p_local = int(np.argmax(cyc))

            # Ensure the peak is not located right at the trailing cycle boundary
            if p_local <= 0 or p_local >= cyc_len - 1:
                continue

            y_peak = float(cyc[p_local])
            amp = y_peak - y_min
            rt_ms = (p_local / fs) * 1000.0

            # Half-Peak Width (width at 50% peak-to-trough amplitude)
            th50 = y_min + 0.5 * amp
            rise_idx = np.where(cyc[: p_local + 1] >= th50)[0]
            fall_idx = np.where(cyc[p_local:] <= th50)[0]
            t_r50 = (float(rise_idx[0]) / fs) if len(rise_idx) > 0 else 0.0
            t_f50 = (
                (float(p_local + fall_idx[0]) / fs)
                if len(fall_idx) > 0
                else (float(cyc_len - 1) / fs)
            )
            hpw_ms = max(0.0, (t_f50 - t_r50) * 1000.0)

            peak_global = st + p_local
            peak_indices.append(peak_global)
            cycles.append({
                "peak_idx": float(peak_global),
                "peak_t": peak_global / fs,
                "amp": amp,
                "rt_ms": rt_ms,
                "hpw_ms": hpw_ms,
            })

    # Fallback for short segments with few onsets: direct peak detection
    if len(peak_indices) < 2:
        pks, _ = signal.find_peaks(
            sig_ac,
            distance=min_beat_dist,
            prominence=0.45 * sig_std,
        )
        return pks.astype(int), cycles

    return np.array(peak_indices, dtype=int), cycles


def compute_sqi_psd_ratio(sig_ac: np.ndarray, fs: float) -> tuple[float, str]:
    """
    Compute online SQI as the Welch PSD power ratio in the cardiac band
    [0.66, 3.4] Hz relative to total bandpass power over [0.5, 8.0] Hz.
    """
    n = len(sig_ac)
    if n < int(2.0 * fs) or float(np.std(sig_ac)) < 1e-6:
        return 0.0, "Low signal"

    nperseg = min(n, int(4.0 * fs))
    freqs, psd = signal.welch(sig_ac, fs=fs, nperseg=nperseg)
    mask_cardio = (freqs >= 0.66) & (freqs <= 3.4)
    mask_band = (freqs >= 0.5) & (freqs <= 8.0)

    p_cardio = float(integrate.trapezoid(psd[mask_cardio], freqs[mask_cardio]))
    p_band = float(integrate.trapezoid(psd[mask_band], freqs[mask_band]))
    ratio = (100.0 * p_cardio / p_band) if p_band > 0 else 0.0
    ratio = float(np.clip(ratio, 0.0, 100.0))

    if ratio >= 75.0:
        label = "Good"
    elif ratio >= 50.0:
        label = "Moderate"
    else:
        label = "Noisy"
    return ratio, label


def compute_single_hand_features(
    ir_raw: np.ndarray,
    red_raw: np.ndarray,
    ir_ac: np.ndarray,
    red_ac: np.ndarray,
    fs: float,
    input_is_inverted: bool = False,
) -> dict[str, Any]:
    """Compute 5 core single-hand features (IR primary channel; Red+IR for SpO2 index)."""
    peaks, cycles = detect_systolic_peaks_and_cycles(ir_ac, fs)

    hr_bpm: float | None = None
    rmssd_ms: float | None = None
    if len(peaks) >= 2:
        rr_sec = np.diff(peaks) / fs
        valid_rr = rr_sec[(rr_sec >= 0.35) & (rr_sec <= 1.80)]
        if len(valid_rr) >= 1:
            med_rr = float(np.median(valid_rr))
            # Filter RR outliers deviating >25% from median to stabilize HR and RMSSD
            clean_rr = valid_rr[np.abs(valid_rr - med_rr) <= 0.25 * med_rr]
            if len(clean_rr) >= 1:
                hr_bpm = 60.0 / float(np.mean(clean_rr))
            if len(clean_rr) >= 2:
                diff_ms = np.diff(clean_rr * 1000.0)
                rmssd_ms = float(np.sqrt(np.mean(diff_ms ** 2)))

    rt_ms = float(np.median([c["rt_ms"] for c in cycles])) if cycles else None
    hpw_ms = float(np.median([c["hpw_ms"] for c in cycles])) if cycles else None
    spo2_pct = estimate_spo2_maxim(
        red_raw=red_raw,
        ir_raw=ir_raw,
        red_ac=red_ac,
        ir_ac=ir_ac,
        input_is_inverted=input_is_inverted,
    )
    sqi_pct, sqi_label = compute_sqi_psd_ratio(ir_ac, fs)

    return {
        "hr_bpm": round(hr_bpm, 1) if hr_bpm is not None else None,
        "spo2_pct": round(spo2_pct, 1) if spo2_pct is not None else None,
        "rmssd_ms": round(rmssd_ms, 1) if rmssd_ms is not None else None,
        "rise_time_ms": round(rt_ms, 1) if rt_ms is not None else None,
        "hpw_ms": round(hpw_ms, 1) if hpw_ms is not None else None,
        "sqi_psd_pct": round(sqi_pct, 1),
        "sqi_label": sqi_label,
        "peaks": peaks,
        "cycles": cycles,
    }


def compute_bilateral_features(
    ir_ac_l: np.ndarray,
    ir_ac_r: np.ndarray,
    feat_l: dict[str, Any],
    feat_r: dict[str, Any],
    fs: float,
) -> dict[str, Any]:
    """
    Compute 4 core bilateral feature groups across Left and Right hands:
      1. Bilateral Peak Latency ΔT = t_Right - t_Left (ms)
         - ΔT > 0 -> Left Hand leads (Right Hand arrives later)
         - ΔT < 0 -> Right Hand leads (Left Hand arrives later)
      2. Zero-lag Cross-Correlation (r) between Left and Right IR channels
      3. Pulse amplitude ratio PPGA (L / R) from matched cardiac cycles
      4. Inter-hand differences |ΔHR| (BPM) and |ΔRT| (ms)
    """
    # 1 & 3. 1-to-1 peak matching within physiological window |t_R - t_L| < 150 ms
    cyc_l: list[dict[str, float]] = feat_l.get("cycles", [])
    cyc_r: list[dict[str, float]] = feat_r.get("cycles", [])

    latencies_ms: list[float] = []
    ppga_ratios: list[float] = []
    used_r: set[int] = set()

    if cyc_l and cyc_r:
        t_r_arr = np.array([c["peak_t"] for c in cyc_r], dtype=float)
        for cl in cyc_l:
            diffs = t_r_arr - cl["peak_t"]  # > 0 => Right lags => Left leads
            best_j = int(np.argmin(np.abs(diffs)))
            if best_j not in used_r and abs(diffs[best_j]) < 0.15:
                used_r.add(best_j)
                latencies_ms.append(float(diffs[best_j] * 1000.0))
                amp_r = cyc_r[best_j]["amp"]
                if amp_r > 1e-6:
                    ppga_ratios.append(float(cl["amp"] / amp_r))
    else:
        # Fallback to raw peaks when full cycles are unavailable
        pks_l = feat_l.get("peaks", np.array([], dtype=int))
        pks_r = feat_r.get("peaks", np.array([], dtype=int))
        if len(pks_l) > 0 and len(pks_r) > 0:
            t_l_arr = pks_l / fs
            t_r_arr = pks_r / fs
            for tl in t_l_arr:
                diffs = t_r_arr - tl
                best_j = int(np.argmin(np.abs(diffs)))
                if best_j not in used_r and abs(diffs[best_j]) < 0.15:
                    used_r.add(best_j)
                    latencies_ms.append(float(diffs[best_j] * 1000.0))

    peak_latency_ms: float | None = None
    lead_text = "Insufficient data"
    if latencies_ms:
        peak_latency_ms = float(np.median(latencies_ms))
        if peak_latency_ms > 0.5:
            lead_text = f"Left leads by {abs(peak_latency_ms):.1f} ms"
        elif peak_latency_ms < -0.5:
            lead_text = f"Right leads by {abs(peak_latency_ms):.1f} ms"
        else:
            lead_text = "In-phase (~0 ms)"

    # 2. Zero-lag Cross-Correlation (r)
    xcorr_r: float | None = None
    if len(ir_ac_l) == len(ir_ac_r) and len(ir_ac_l) >= 20:
        if float(np.std(ir_ac_l)) > 1e-6 and float(np.std(ir_ac_r)) > 1e-6:
            r_val = float(np.corrcoef(ir_ac_l, ir_ac_r)[0, 1])
            if not math.isnan(r_val):
                xcorr_r = r_val

    # 3. PPGA Ratio L/R
    ppga_lr: float | None = float(np.median(ppga_ratios)) if ppga_ratios else None

    # 4. |ΔHR| & |ΔRT|
    hr_l, hr_r = feat_l.get("hr_bpm"), feat_r.get("hr_bpm")
    delta_hr = abs(hr_l - hr_r) if (hr_l is not None and hr_r is not None) else None

    rt_l, rt_r = feat_l.get("rise_time_ms"), feat_r.get("rise_time_ms")
    delta_rt = abs(rt_l - rt_r) if (rt_l is not None and rt_r is not None) else None

    return {
        "peak_latency_ms": round(peak_latency_ms, 1) if peak_latency_ms is not None else None,
        "lead_text": lead_text,
        "matched_beats": len(latencies_ms),
        "xcorr_r": round(xcorr_r, 3) if xcorr_r is not None else None,
        "ppga_ratio_lr": round(ppga_lr, 3) if ppga_lr is not None else None,
        "delta_hr_bpm": round(delta_hr, 1) if delta_hr is not None else None,
        "delta_rt_ms": round(delta_rt, 1) if delta_rt is not None else None,
    }


# ==============================================================================
# INDEPENDENT SERIAL READERS & TWO-STEP CLOCK-DRIFT SYNCHRONIZATION
# ==============================================================================
def parse_esp32_line(line: str) -> tuple[bool, int | None, float | None, float, float] | None:
    """
    Parse one ASCII serial line from ESP32-S3:
      - Current FIFO format (uninverted 18-bit raw): `PPG,<seq>,<t_us>,<rawRed>,<rawIR>`
      - Legacy fallback format: `<red> <ir>`
    Returns (has_hw_ts, seq, t_esp_s, red, ir) or None for boot/invalid lines.
    """
    text = line.strip()
    if not text:
        return None

    if text.startswith("PPG,"):
        parts = text.split(",")
        if len(parts) != 5:
            return None
        try:
            seq = int(parts[1])
            t_us = int(parts[2])
            raw_red = float(parts[3])
            raw_ir = float(parts[4])
            return True, seq, t_us * 1e-6, raw_red, raw_ir
        except ValueError:
            return None

    # Backwards-compatible parser for legacy whitespace-separated Red/IR pairs
    parts = text.split()
    if len(parts) == 2:
        try:
            red = float(parts[0])
            ir = float(parts[1])
            return False, None, None, red, ir
        except ValueError:
            return None

    return None


def map_hw_to_pc_time(t_pc: np.ndarray, t_esp: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Compensate clock-rate mismatch and USB jitter using two-step linear regression
    over the trailing `SYNC_FIT_MAX_SAMPLES` (20 s), then map the full 40 s buffer.
    Returns (t_sync_pc, estimated_fs_hz).
    """
    n = len(t_pc)
    if n < 2:
        return t_pc.copy(), TARGET_FS

    fit_start = max(0, n - SYNC_FIT_MAX_SAMPLES)
    t_esp_ref = float(t_esp[fit_start])
    t_pc_ref = float(t_pc[fit_start])

    x_fit = t_esp[fit_start:] - t_esp_ref
    y_fit = t_pc[fit_start:] - t_pc_ref
    x_span = float(x_fit[-1] - x_fit[0])
    if x_span <= 1e-3:
        return t_pc.copy(), TARGET_FS

    fs_est = (len(x_fit) - 1) / x_span

    # Step 1: Initial OLS fit y = a*x + b over the trailing window
    x_mean = float(np.mean(x_fit))
    y_mean = float(np.mean(y_fit))
    denom = float(np.sum((x_fit - x_mean) ** 2))
    if denom <= 1e-12:
        return t_pc.copy(), fs_est

    slope = float(np.sum((x_fit - x_mean) * (y_fit - y_mean)) / denom)
    intercept = y_mean - slope * x_mean

    # Step 2: Reject slowest 15% OS/USB delay outliers (keep fastest 85% inliers)
    res = y_fit - (slope * x_fit + intercept)
    cutoff = float(np.percentile(res, 85.0))
    inliers = res <= cutoff
    if int(np.sum(inliers)) >= max(10, len(x_fit) // 3):
        xi = x_fit[inliers]
        yi = y_fit[inliers]
        xi_m = float(np.mean(xi))
        yi_m = float(np.mean(yi))
        denom_i = float(np.sum((xi - xi_m) ** 2))
        if denom_i > 1e-12:
            slope = float(np.sum((xi - xi_m) * (yi - yi_m)) / denom_i)
            intercept = yi_m - slope * xi_m

    # Clamp relative clock-rate slope within +/-5%
    slope = float(np.clip(slope, 0.95, 1.05))
    t_sync = t_pc_ref + (slope * (t_esp - t_esp_ref) + intercept)
    return t_sync, fs_est


class ChannelBuffer:
    """Thread-safe circular buffer for one sensor node (one ESP32-S3)."""

    def __init__(self, slot: str, port_name: str) -> None:
        self.slot = slot
        self.port_name = port_name
        self.lock = threading.Lock()
        # Stores tuples: (t_pc, t_esp_or_nan, red, ir, seq_or_minus1)
        self.samples: collections.deque[tuple[float, float, float, float, int]] = (
            collections.deque(maxlen=CHANNEL_BUFFER_MAXLEN)
        )
        self.has_hw_ts: bool = False
        self.last_seq: int | None = None
        self.dropped_packets: int = 0
        self.total_packets: int = 0
        self.last_packet_pc: float = 0.0
        self.last_red: float = 0.0
        self.last_ir: float = 0.0
        self.error_msg: str | None = None
        self.connected: bool = False

    def push(
        self,
        t_pc: float,
        has_hw_ts: bool,
        seq: int | None,
        t_esp: float | None,
        red: float,
        ir: float,
    ) -> None:
        with self.lock:
            # Clear buffer if hardware reset causes t_esp to jump backward or > 2 s
            if has_hw_ts and t_esp is not None and self.samples:
                prev_t_esp = self.samples[-1][1]
                if not math.isnan(prev_t_esp):
                    if t_esp < prev_t_esp - 0.1 or (t_esp - prev_t_esp) > 2.0:
                        self.samples.clear()
                        self.last_seq = None

            if seq is not None and self.last_seq is not None and seq > self.last_seq + 1:
                self.dropped_packets += seq - self.last_seq - 1
            if seq is not None:
                self.last_seq = seq

            self.has_hw_ts = has_hw_ts
            self.total_packets += 1
            self.last_packet_pc = t_pc
            self.last_red = red
            self.last_ir = ir
            self.samples.append((
                t_pc,
                t_esp if (has_hw_ts and t_esp is not None) else math.nan,
                red,
                ir,
                seq if seq is not None else -1,
            ))

    def snapshot(self) -> tuple[np.ndarray, dict[str, Any]]:
        with self.lock:
            arr = np.array(self.samples, dtype=float) if self.samples else np.empty((0, 5), dtype=float)
            info = {
                "slot": self.slot,
                "port": self.port_name,
                "connected": self.connected,
                "has_hw_ts": self.has_hw_ts,
                "total_packets": self.total_packets,
                "dropped_packets": self.dropped_packets,
                "last_packet_pc": self.last_packet_pc,
                "last_red": self.last_red,
                "last_ir": self.last_ir,
                "finger_on": (self.last_red >= FINGER_THRESHOLD and self.last_ir >= FINGER_THRESHOLD),
                "error": self.error_msg,
            }
            return arr, info

    def clear(self) -> None:
        with self.lock:
            self.samples.clear()


class SerialPortThread(threading.Thread):
    """Dedicated blocking serial reader thread for one COM port."""

    def __init__(
        self,
        channel: ChannelBuffer,
        baud_rate: int,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True, name=f"SerialReader-{channel.port_name}")
        self.channel = channel
        self.baud_rate = baud_rate
        self.stop_event = stop_event

    def run(self) -> None:
        ser: serial.Serial | None = None
        try:
            ser = serial.Serial(self.channel.port_name, self.baud_rate, timeout=0.2)
            ser.reset_input_buffer()
            with self.channel.lock:
                self.channel.connected = True
                self.channel.error_msg = None

            while not self.stop_event.is_set():
                raw_bytes = ser.readline()
                if not raw_bytes:
                    continue
                t_pc = time.perf_counter()
                line = raw_bytes.decode("utf-8", errors="ignore")
                parsed = parse_esp32_line(line)
                if parsed is None:
                    continue
                has_hw_ts, seq, t_esp, red, ir = parsed
                self.channel.push(t_pc, has_hw_ts, seq, t_esp, red, ir)
        except Exception as exc:
            with self.channel.lock:
                self.channel.error_msg = str(exc)
                self.channel.connected = False
        finally:
            if ser is not None and ser.is_open:
                try:
                    ser.close()
                except Exception:
                    pass
            with self.channel.lock:
                self.channel.connected = False


class CsvPlaybackThread(threading.Thread):
    """100 Hz CSV playback thread for offline UI testing without hardware."""

    def __init__(
        self,
        csv_path: str,
        ch_a: ChannelBuffer,
        ch_b: ChannelBuffer,
        stop_event: threading.Event,
        fs: float = TARGET_FS,
    ) -> None:
        super().__init__(daemon=True, name="CsvPlaybackThread")
        self.csv_path = csv_path
        self.ch_a = ch_a
        self.ch_b = ch_b
        self.stop_event = stop_event
        self.fs = fs

    def run(self) -> None:
        try:
            df = pd.read_csv(self.csv_path)
            required = {"red1", "ir1", "red2", "ir2"}
            if not required.issubset(df.columns):
                raise ValueError(f"CSV file missing required columns {required}")

            r1 = df["red1"].to_numpy(dtype=float)
            i1 = df["ir1"].to_numpy(dtype=float)
            r2 = df["red2"].to_numpy(dtype=float)
            i2 = df["ir2"].to_numpy(dtype=float)
            n = len(df)
            if n == 0:
                raise ValueError("CSV file is empty")

            with self.ch_a.lock:
                self.ch_a.connected = True
                self.ch_a.error_msg = None
            with self.ch_b.lock:
                self.ch_b.connected = True
                self.ch_b.error_msg = None

            dt = 1.0 / self.fs
            idx = 0
            seq = 0
            t0 = time.perf_counter()

            while not self.stop_event.is_set():
                target_t = t0 + seq * dt
                now = time.perf_counter()
                wait = target_t - now
                if wait > 0:
                    self.stop_event.wait(min(wait, 0.05))
                    if self.stop_event.is_set():
                        break
                    now = time.perf_counter()

                t_esp = seq * dt
                self.ch_a.push(now, True, seq, t_esp, float(r1[idx]), float(i1[idx]))
                self.ch_b.push(now, True, seq, t_esp, float(r2[idx]), float(i2[idx]))
                seq += 1
                idx = (idx + 1) % n
        except Exception as exc:
            with self.ch_a.lock:
                self.ch_a.error_msg = str(exc)
            with self.ch_b.lock:
                self.ch_b.error_msg = str(exc)


# ==============================================================================
# SYSTEM ORCHESTRATOR (HAND-ID WIZARD + SYNCHRONIZATION + CSV RECORDER)
# ==============================================================================
@dataclass
class RecorderState:
    active: bool = False
    phase: str = "IDLE"  # IDLE | DELAY | RECORDING
    delay_s: float = 0.0
    delay_start_pc: float = 0.0
    file_path: str | None = None
    meta_path: str | None = None
    start_wall: str | None = None
    t0_sync: float | None = None
    last_written_t: float = -1.0
    sample_count: int = 0
    target_duration_s: float = 0.0
    target_samples: int = 0
    subject_info: dict[str, Any] = field(default_factory=dict)
    _file_obj: Any = field(default=None, repr=False)
    _writer: Any = field(default=None, repr=False)


class DualPPGSession:
    """Manages a complete bilateral PPG session (Live Serial or CSV Playback)."""

    def __init__(self, recordings_dir: str) -> None:
        self.recordings_dir = recordings_dir
        os.makedirs(self.recordings_dir, exist_ok=True)

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.mode: str = "IDLE"  # IDLE | LIVE | PLAYBACK
        self.input_is_inverted: bool = False

        self.ch_a: ChannelBuffer | None = None
        self.ch_b: ChannelBuffer | None = None
        self.threads: list[threading.Thread] = []

        # Sensor slot -> hand mapping ('A' or 'B')
        self.left_slot: str = "A"
        self.right_slot: str = "B"

        # Automated Left-to-Right hand identification state machine
        # DISCONNECTED | CALIB_WAIT_CLEAR | CALIB_WAIT_LEFT | CALIB_WAIT_RIGHT | MONITORING
        self.state: str = "DISCONNECTED"
        self.state_message: str = "Select 2 COM ports and click Connect to start."
        self.state_warning: str = ""
        self.calib_hold_start: float | None = None
        self.calib_hold_candidate: str | None = None
        self.calib_progress: float = 0.0
        self.connect_time: float = 0.0

        # Smooth display normalization state for the 4 live waveforms
        self.scales: dict[str, float] = {
            "ir_l": 1.0,
            "ir_r": 1.0,
            "red_l": 1.0,
            "red_r": 1.0,
        }

        # Cached features for the 20 s sliding window (4 s step)
        self.cached_features: dict[str, Any] | None = None
        self.last_feat_eval_t: float = -1.0
        self.last_feat_contact: tuple[bool, bool] = (False, False)
        self.last_feat_dur_s: float = 0.0

        # Timed synchronized CSV recorder state
        self.recorder = RecorderState()
        self.last_saved_recording: dict[str, Any] | None = None
        self.playback_file: str | None = None

    # ------------------------------------------------------------------
    # CONNECTION & MODE CONTROLS
    # ------------------------------------------------------------------
    def start_live(
        self,
        port_a: str,
        port_b: str,
        baud_rate: int = BAUD_RATE_DEFAULT,
        auto_identify: bool = True,
        input_is_inverted: bool = False,
    ) -> dict[str, Any]:
        if not port_a or not port_b or port_a == port_b:
            raise ValueError("Please select two distinct COM ports for the two ESP32-S3 boards.")

        self.stop()
        with self.lock:
            self.stop_event = threading.Event()
            self.mode = "LIVE"
            self.input_is_inverted = input_is_inverted
            self.playback_file = None

            self.ch_a = ChannelBuffer("A", port_a)
            self.ch_b = ChannelBuffer("B", port_b)
            self.left_slot = "A"
            self.right_slot = "B"
            self.connect_time = time.perf_counter()
            self._reset_scales_unlocked()

            if auto_identify:
                self._set_calib_state_unlocked(
                    "CALIB_WAIT_CLEAR",
                    "Step 0: Checking both sensors — please LIFT both hands off the sensors.",
                )
            else:
                self._set_calib_state_unlocked(
                    "MONITORING",
                    f"Monitoring continuously (Left: {port_a}, Right: {port_b}).",
                )

            t1 = SerialPortThread(self.ch_a, baud_rate, self.stop_event)
            t2 = SerialPortThread(self.ch_b, baud_rate, self.stop_event)
            self.threads = [t1, t2]
            t1.start()
            t2.start()

        return {"ok": True, "state": self.state}

    def start_playback(self, csv_path: str, input_is_inverted: bool = True) -> dict[str, Any]:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        self.stop()
        with self.lock:
            self.stop_event = threading.Event()
            self.mode = "PLAYBACK"
            self.input_is_inverted = input_is_inverted
            self.playback_file = os.path.basename(csv_path)

            self.ch_a = ChannelBuffer("A", f"CSV-L ({self.playback_file})")
            self.ch_b = ChannelBuffer("B", f"CSV-R ({self.playback_file})")
            self.left_slot = "A"
            self.right_slot = "B"
            self.connect_time = time.perf_counter()
            self._reset_scales_unlocked()
            self._set_calib_state_unlocked(
                "MONITORING",
                f"Offline CSV playback mode: {self.playback_file}",
            )

            t = CsvPlaybackThread(csv_path, self.ch_a, self.ch_b, self.stop_event, fs=TARGET_FS)
            self.threads = [t]
            t.start()

        return {"ok": True, "state": self.state}

    def stop(self) -> dict[str, Any]:
        self.stop_recording()
        self.stop_event.set()
        for t in self.threads:
            if t.is_alive():
                t.join(timeout=1.0)
        with self.lock:
            self.threads = []
            self.ch_a = None
            self.ch_b = None
            self.mode = "IDLE"
            self.state = "DISCONNECTED"
            self.state_message = "Disconnected. Select 2 COM ports and click Connect."
            self.state_warning = ""
            self.calib_progress = 0.0
        return {"ok": True, "state": self.state}

    def restart_calibration(self) -> dict[str, Any]:
        with self.lock:
            if self.mode != "LIVE" or self.ch_a is None or self.ch_b is None:
                return {"ok": False, "error": "Hand identification is only available in live hardware mode."}
            self._reset_scales_unlocked()
            self._set_calib_state_unlocked(
                "CALIB_WAIT_CLEAR",
                "Step 0: Please LIFT both hands off the sensors to re-identify.",
            )
            return {"ok": True, "state": self.state}

    def skip_calibration(self) -> dict[str, Any]:
        with self.lock:
            if self.ch_a is None or self.ch_b is None:
                return {"ok": False, "error": "Sensors are not connected."}
            self._reset_scales_unlocked()
            l_port = self._get_channel_unlocked(self.left_slot).port_name
            r_port = self._get_channel_unlocked(self.right_slot).port_name
            self._set_calib_state_unlocked(
                "MONITORING",
                f"Monitoring continuously (Left: {l_port}, Right: {r_port}).",
            )
            return {"ok": True, "state": self.state}

    def swap_hands(self) -> dict[str, Any]:
        with self.lock:
            if self.ch_a is None or self.ch_b is None:
                return {"ok": False, "error": "Sensors are not connected."}
            self.left_slot, self.right_slot = self.right_slot, self.left_slot
            self._reset_scales_unlocked()
            l_port = self._get_channel_unlocked(self.left_slot).port_name
            r_port = self._get_channel_unlocked(self.right_slot).port_name
            if self.state == "MONITORING":
                self.state_message = f"Hands swapped — Left: {l_port} | Right: {r_port}"
            return {"ok": True, "left_port": l_port, "right_port": r_port}

    # ------------------------------------------------------------------
    # TIMED SYNCHRONIZED CSV RECORDING WITH METADATA & AUTO-STOP
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_field(val: Any, default: str = "0") -> str:
        text = str(val).strip() if val is not None else ""
        return text if text else default

    @staticmethod
    def _safe_token(text: str) -> str:
        cleaned = "".join(c if (c.isalnum() or c in "-.") else "_" for c in text.strip())
        return cleaned.strip("_") or "0"

    def start_recording(
        self,
        duration_s: float,
        delay_s: float = 0.0,
        subject_id: str = "0",
        unit: str = "0",
        age: str = "0",
        height_cm: str = "0",
        weight_kg: str = "0",
        condition: str = "0",
    ) -> dict[str, Any]:
        try:
            dur = float(duration_s)
        except (TypeError, ValueError):
            raise ValueError("Recording duration must be a positive number (seconds).")
        if dur <= 0:
            raise ValueError("Recording duration must be greater than 0 seconds.")

        try:
            delay = float(delay_s) if delay_s not in (None, "") else 0.0
        except (TypeError, ValueError):
            raise ValueError("Preparation delay must be a number >= 0.")
        if delay < 0:
            raise ValueError("Preparation delay cannot be negative.")

        with self.lock:
            if self.state != "MONITORING" or self.ch_a is None or self.ch_b is None:
                return {"ok": False, "error": "Complete bilateral hand identification before recording CSV."}
            if self.recorder.active:
                return {"ok": True, "file": os.path.basename(self.recorder.file_path or "")}

            f_subject_id = self._clean_field(subject_id, "0")
            f_unit = self._clean_field(unit, "0")
            f_age = self._clean_field(age, "0")
            f_height_cm = self._clean_field(height_cm, "0")
            f_weight_kg = self._clean_field(weight_kg, "0")
            f_condition = self._clean_field(condition, "0")

            bmi_val: float | None = None
            try:
                h_cm = float(f_height_cm)
                w_kg = float(f_weight_kg)
                if h_cm > 0 and w_kg > 0:
                    bmi_val = round(w_kg / ((h_cm / 100.0) ** 2), 2)
            except ValueError:
                pass

            subject_info = {
                "duration_s": dur,
                "subject_id": f_subject_id,
                "unit": f_unit,
                "age": f_age,
                "height_cm": f_height_cm,
                "weight_kg": f_weight_kg,
                "bmi": bmi_val if bmi_val is not None else 0,
                "posture_condition": f_condition,
            }

            dur_tag = f"{int(dur)}s" if float(dur).is_integer() else f"{dur:g}s"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = (
                f"{self._safe_token(f_unit)}_{self._safe_token(f_subject_id)}_"
                f"{self._safe_token(f_age)}_{self._safe_token(f_height_cm)}_"
                f"{self._safe_token(f_weight_kg)}_{self._safe_token(f_condition)}_"
                f"{dur_tag}_{ts}"
            )
            csv_name = f"{base_name}.csv"
            meta_name = f"{base_name}_meta.json"
            csv_path = os.path.join(self.recordings_dir, csv_name)
            meta_path = os.path.join(self.recordings_dir, meta_name)

            self.last_saved_recording = None
            if delay > 0.0:
                # Create CSV file only after preparation delay finishes (cancel leaves no orphan file)
                self.recorder = RecorderState(
                    active=True,
                    phase="DELAY",
                    delay_s=delay,
                    delay_start_pc=time.perf_counter(),
                    file_path=csv_path,
                    meta_path=meta_path,
                    target_duration_s=dur,
                    target_samples=max(1, int(round(dur * TARGET_FS))),
                    subject_info=subject_info,
                )
            else:
                f_obj = open(csv_path, "w", newline="", encoding="utf-8")
                writer = csv.writer(f_obj)
                writer.writerow(["t_sync_s", "red1", "ir1", "red2", "ir2"])
                self.recorder = RecorderState(
                    active=True,
                    phase="RECORDING",
                    delay_s=0.0,
                    delay_start_pc=0.0,
                    file_path=csv_path,
                    meta_path=meta_path,
                    start_wall=datetime.now().isoformat(timespec="seconds"),
                    t0_sync=None,
                    last_written_t=-1.0,
                    sample_count=0,
                    target_duration_s=dur,
                    target_samples=max(1, int(round(dur * TARGET_FS))),
                    subject_info=subject_info,
                    _file_obj=f_obj,
                    _writer=writer,
                )
            return {
                "ok": True,
                "phase": self.recorder.phase,
                "delay_s": delay,
                "file": csv_name,
                "path": csv_path,
                "target_duration_s": dur,
            }

    def _finalize_recording_unlocked(self, auto_stopped: bool = False) -> dict[str, Any]:
        rec = self.recorder
        if not rec.active:
            return {"ok": True, "saved": False}

        # Canceling during preparation countdown creates no output file
        if rec.phase == "DELAY" or rec._file_obj is None:
            self.recorder = RecorderState()
            return {"ok": True, "saved": False, "cancelled_during_delay": True}

        file_path = rec.file_path
        meta_path = rec.meta_path
        sample_count = rec.sample_count
        start_wall = rec.start_wall
        subject_info = rec.subject_info
        target_dur = rec.target_duration_s
        try:
            if rec._file_obj is not None:
                rec._file_obj.flush()
                rec._file_obj.close()
        except Exception:
            pass

        l_port = self._get_channel_unlocked(self.left_slot).port_name if self.ch_a else ""
        r_port = self._get_channel_unlocked(self.right_slot).port_name if self.ch_b else ""
        meta = {
            "csv_file": os.path.basename(file_path or ""),
            "started_at": start_wall,
            "stopped_at": datetime.now().isoformat(timespec="seconds"),
            "auto_stopped": auto_stopped,
            "mode": self.mode,
            "target_fs_hz": TARGET_FS,
            "target_duration_s": target_dur,
            "samples": sample_count,
            "duration_s": round(sample_count / TARGET_FS, 2),
            "left_port": l_port,
            "right_port": r_port,
            "polarity": "inverted" if self.input_is_inverted else "raw_uninverted",
            "data_type": "raw_adc_18bit_synchronized",
            "subject_info": subject_info,
        }
        if meta_path:
            try:
                with open(meta_path, "w", encoding="utf-8") as mf:
                    json.dump(meta, mf, ensure_ascii=False, indent=2)
            except Exception:
                pass

        saved_info = {
            "ok": True,
            "saved": True,
            "auto_stopped": auto_stopped,
            "file": os.path.basename(file_path or ""),
            "samples": sample_count,
            "duration_s": round(sample_count / TARGET_FS, 2),
        }
        self.last_saved_recording = saved_info
        self.recorder = RecorderState()
        return saved_info

    def stop_recording(self) -> dict[str, Any]:
        with self.lock:
            return self._finalize_recording_unlocked(auto_stopped=False)

    # ------------------------------------------------------------------
    # CẬP NHẬT TRẠNG THÁI & TẠO KHUNG HÌNH GỬI LÊN WEB (20 FPS)
    # ------------------------------------------------------------------
    def _reset_scales_unlocked(self) -> None:
        self.scales = {"ir_l": 1.0, "ir_r": 1.0, "red_l": 1.0, "red_r": 1.0}
        self.cached_features = None
        self.last_feat_eval_t = -1.0
        self.last_feat_contact = (False, False)
        self.last_feat_dur_s = 0.0

    def _set_calib_state_unlocked(self, new_state: str, msg: str) -> None:
        self.state = new_state
        self.state_message = msg
        self.state_warning = ""
        self.calib_hold_start = None
        self.calib_hold_candidate = None
        self.calib_progress = 0.0

    def _get_channel_unlocked(self, slot: str) -> ChannelBuffer:
        assert self.ch_a is not None and self.ch_b is not None
        return self.ch_a if slot == "A" else self.ch_b

    def _update_calibration_unlocked(
        self,
        now: float,
        info_a: dict[str, Any],
        info_b: dict[str, Any],
    ) -> None:
        alive_a = (now - info_a["last_packet_pc"]) < 1.5 and info_a["total_packets"] > 0
        alive_b = (now - info_b["last_packet_pc"]) < 1.5 and info_b["total_packets"] > 0

        if not (alive_a and alive_b):
            missing = []
            if not alive_a:
                missing.append(info_a["port"])
            if not alive_b:
                missing.append(info_b["port"])
            self.calib_hold_start = None
            self.calib_progress = 0.0
            if (now - self.connect_time) > 2.5:
                self.state_warning = (
                    f"No packets received from {', '.join(missing)}. "
                    "Check USB cable / COM port / IR_R_s3.ino firmware."
                )
            else:
                self.state_warning = f"Waiting for packets from {', '.join(missing)}..."
            return

        self.state_warning = ""
        on_a = bool(info_a["finger_on"])
        on_b = bool(info_b["finger_on"])

        if self.state == "CALIB_WAIT_CLEAR":
            if not on_a and not on_b:
                if self.calib_hold_start is None:
                    self.calib_hold_start = now
                elapsed = now - self.calib_hold_start
                self.calib_progress = min(1.0, elapsed / CALIB_CLEAR_HOLD_SEC)
                if elapsed >= CALIB_CLEAR_HOLD_SEC:
                    self._set_calib_state_unlocked(
                        "CALIB_WAIT_LEFT",
                        "Step 1/2: Place LEFT HAND finger on either sensor (hold steady ~1 s)...",
                    )
            else:
                self.calib_hold_start = None
                self.calib_progress = 0.0
                self.state_warning = "Finger contact detected — please LIFT both hands off first."

        elif self.state == "CALIB_WAIT_LEFT":
            if on_a and on_b:
                self.calib_hold_start = None
                self.calib_hold_candidate = None
                self.calib_progress = 0.0
                self.state_warning = "Both sensors touched simultaneously — place LEFT HAND only first!"
            elif on_a or on_b:
                cand = "A" if on_a else "B"
                if self.calib_hold_candidate != cand:
                    self.calib_hold_candidate = cand
                    self.calib_hold_start = now
                elapsed = now - (self.calib_hold_start or now)
                self.calib_progress = min(1.0, elapsed / CALIB_FINGER_HOLD_SEC)
                cand_port = info_a["port"] if cand == "A" else info_b["port"]
                self.state_message = (
                    f"Step 1/2: Detecting LEFT HAND on {cand_port} — hold steady..."
                )
                if elapsed >= CALIB_FINGER_HOLD_SEC:
                    self.left_slot = cand
                    self.right_slot = "B" if cand == "A" else "A"
                    right_port = info_b["port"] if self.right_slot == "B" else info_a["port"]
                    self._set_calib_state_unlocked(
                        "CALIB_WAIT_RIGHT",
                        f"LEFT HAND locked ({cand_port}). Step 2/2: Keep Left steady and place RIGHT HAND on {right_port}...",
                    )
            else:
                self.calib_hold_start = None
                self.calib_hold_candidate = None
                self.calib_progress = 0.0
                self.state_message = "Step 1/2: Place LEFT HAND finger on either sensor (hold steady ~1 s)..."

        elif self.state == "CALIB_WAIT_RIGHT":
            left_on = on_a if self.left_slot == "A" else on_b
            right_on = on_b if self.right_slot == "B" else on_a
            l_port = info_a["port"] if self.left_slot == "A" else info_b["port"]
            r_port = info_b["port"] if self.right_slot == "B" else info_a["port"]

            if right_on and left_on:
                if self.calib_hold_start is None:
                    self.calib_hold_start = now
                elapsed = now - self.calib_hold_start
                self.calib_progress = min(1.0, elapsed / CALIB_FINGER_HOLD_SEC)
                self.state_message = (
                    f"Step 2/2: Confirming RIGHT HAND on {r_port} — keep both hands steady..."
                )
                if elapsed >= CALIB_FINGER_HOLD_SEC:
                    self._reset_scales_unlocked()
                    self._set_calib_state_unlocked(
                        "MONITORING",
                        f"Both hands confirmed — Left: {l_port} | Right: {r_port}. Monitoring continuously.",
                    )
            elif right_on and not left_on:
                self.calib_hold_start = None
                self.calib_progress = 0.0
                self.state_warning = f"Left Hand ({l_port}) lifted — place both hands again to confirm."
            else:
                self.calib_hold_start = None
                self.calib_progress = 0.0

    def _synchronize_buffers(
        self,
        arr_l: np.ndarray,
        arr_r: np.ndarray,
        hw_ts_l: bool,
        hw_ts_r: bool,
    ) -> dict[str, Any] | None:
        """
        Resample two independent sample streams (arr_l, arr_r) onto a uniform 100 Hz time grid.
        """
        if len(arr_l) < 25 or len(arr_r) < 25:
            return None

        if hw_ts_l and not np.any(np.isnan(arr_l[:, 1])):
            t_sync_l, fs_l = map_hw_to_pc_time(arr_l[:, 0], arr_l[:, 1])
        else:
            t_sync_l = arr_l[:, 0]
            span_l = float(t_sync_l[-1] - t_sync_l[0])
            fs_l = (len(t_sync_l) - 1) / span_l if span_l > 0 else TARGET_FS

        if hw_ts_r and not np.any(np.isnan(arr_r[:, 1])):
            t_sync_r, fs_r = map_hw_to_pc_time(arr_r[:, 0], arr_r[:, 1])
        else:
            t_sync_r = arr_r[:, 0]
            span_r = float(t_sync_r[-1] - t_sync_r[0])
            fs_r = (len(t_sync_r) - 1) / span_r if span_r > 0 else TARGET_FS

        # Enforce strictly increasing timestamps for np.interp
        if np.any(np.diff(t_sync_l) <= 0):
            order_l = np.argsort(t_sync_l)
            t_sync_l, arr_l = t_sync_l[order_l], arr_l[order_l]
        if np.any(np.diff(t_sync_r) <= 0):
            order_r = np.argsort(t_sync_r)
            t_sync_r, arr_r = t_sync_r[order_r], arr_r[order_r]

        t_end = min(float(t_sync_l[-1]), float(t_sync_r[-1])) - 0.015
        t_min_avail = max(float(t_sync_l[0]), float(t_sync_r[0]))
        max_needed = FEATURE_WINDOW_SEC + FILTER_PAD_SEC
        t_start = max(t_min_avail, t_end - max_needed)

        if t_end - t_start < 1.0:
            return None

        dt = 1.0 / TARGET_FS
        # Anchor grid to integer multiples of dt for seamless CSV appends
        k_start = int(math.ceil(t_start / dt))
        k_end = int(math.floor(t_end / dt))
        if k_end - k_start < 50:
            return None

        t_grid = np.arange(k_start, k_end + 1, dtype=float) * dt

        red_l = np.interp(t_grid, t_sync_l, arr_l[:, 2])
        ir_l = np.interp(t_grid, t_sync_l, arr_l[:, 3])
        red_r = np.interp(t_grid, t_sync_r, arr_r[:, 2])
        ir_r = np.interp(t_grid, t_sync_r, arr_r[:, 3])

        return {
            "t_grid": t_grid,
            "red_l": red_l,
            "ir_l": ir_l,
            "red_r": red_r,
            "ir_r": ir_r,
            "fs_l": fs_l,
            "fs_r": fs_r,
            "sync_mode": "HW_TS_RESAMPLED" if (hw_ts_l and hw_ts_r) else "PC_TS_FALLBACK",
        }

    def get_frame_payload(self) -> dict[str, Any]:
        """Build WebSocket JSON frame payload (20 FPS target loop)."""
        now = time.perf_counter()

        with self.lock:
            if self.ch_a is None or self.ch_b is None:
                return {
                    "type": "frame",
                    "mode": self.mode,
                    "state": self.state,
                    "state_message": self.state_message,
                    "state_warning": self.state_warning,
                    "calib_progress": 0.0,
                    "recording": {"active": False, "samples": 0, "file": None},
                    "ports_status": None,
                    "waveforms": None,
                    "features": None,
                }

            arr_a, info_a = self.ch_a.snapshot()
            arr_b, info_b = self.ch_b.snapshot()

            # Advance hand-identification state machine until MONITORING
            if self.state in ("CALIB_WAIT_CLEAR", "CALIB_WAIT_LEFT", "CALIB_WAIT_RIGHT"):
                self._update_calibration_unlocked(now, info_a, info_b)

            info_l = info_a if self.left_slot == "A" else info_b
            info_r = info_b if self.right_slot == "B" else info_a
            arr_l = arr_a if self.left_slot == "A" else arr_b
            arr_r = arr_b if self.right_slot == "B" else arr_a

            ports_status = {
                "slot_a": {
                    "port": info_a["port"],
                    "connected": info_a["connected"],
                    "alive": (now - info_a["last_packet_pc"]) < 1.5 and info_a["total_packets"] > 0,
                    "finger_on": info_a["finger_on"],
                    "raw_red": round(info_a["last_red"], 0),
                    "raw_ir": round(info_a["last_ir"], 0),
                    "has_hw_ts": info_a["has_hw_ts"],
                    "dropped": info_a["dropped_packets"],
                    "error": info_a["error"],
                    "assigned": (
                        "LEFT" if (self.state in ("CALIB_WAIT_RIGHT", "MONITORING") and self.left_slot == "A")
                        else ("RIGHT" if (self.state == "MONITORING" and self.right_slot == "A") else None)
                    ),
                },
                "slot_b": {
                    "port": info_b["port"],
                    "connected": info_b["connected"],
                    "alive": (now - info_b["last_packet_pc"]) < 1.5 and info_b["total_packets"] > 0,
                    "finger_on": info_b["finger_on"],
                    "raw_red": round(info_b["last_red"], 0),
                    "raw_ir": round(info_b["last_ir"], 0),
                    "has_hw_ts": info_b["has_hw_ts"],
                    "dropped": info_b["dropped_packets"],
                    "error": info_b["error"],
                    "assigned": (
                        "LEFT" if (self.state in ("CALIB_WAIT_RIGHT", "MONITORING") and self.left_slot == "B")
                        else ("RIGHT" if (self.state == "MONITORING" and self.right_slot == "B") else None)
                    ),
                },
                "left_port": info_l["port"],
                "right_port": info_r["port"],
                "left_finger_on": info_l["finger_on"],
                "right_finger_on": info_r["finger_on"],
            }

            base_payload: dict[str, Any] = {
                "type": "frame",
                "mode": self.mode,
                "state": self.state,
                "state_message": self.state_message,
                "state_warning": self.state_warning,
                "calib_progress": round(self.calib_progress, 3),
                "ports_status": ports_status,
                "recording": {
                    "active": self.recorder.active,
                    "phase": self.recorder.phase,
                    "delay_remaining_s": (
                        round(max(0.0, self.recorder.delay_s - (now - self.recorder.delay_start_pc)), 1)
                        if (self.recorder.active and self.recorder.phase == "DELAY")
                        else 0.0
                    ),
                    "samples": self.recorder.sample_count,
                    "duration_s": round(self.recorder.sample_count / TARGET_FS, 1),
                    "target_duration_s": self.recorder.target_duration_s,
                    "file": os.path.basename(self.recorder.file_path) if self.recorder.file_path else None,
                    "last_saved": self.last_saved_recording,
                },
                "waveforms": None,
                "features": None,
                "sync_info": None,
            }

            if self.state != "MONITORING":
                return base_payload

            synced = self._synchronize_buffers(
                arr_l, arr_r, info_l["has_hw_ts"], info_r["has_hw_ts"]
            )
            if synced is None:
                return base_payload

            t_grid = synced["t_grid"]
            red_l_raw = synced["red_l"]
            ir_l_raw = synced["ir_l"]
            red_r_raw = synced["red_r"]
            ir_r_raw = synced["ir_r"]

            # Handle preparation countdown (DELAY) -> open CSV once delay expires
            if self.recorder.active and self.recorder.phase == "DELAY":
                rem = self.recorder.delay_s - (now - self.recorder.delay_start_pc)
                if rem <= 0.0 and self.recorder.file_path:
                    f_obj = open(self.recorder.file_path, "w", newline="", encoding="utf-8")
                    writer = csv.writer(f_obj)
                    writer.writerow(["t_sync_s", "red1", "ir1", "red2", "ir2"])
                    self.recorder._file_obj = f_obj
                    self.recorder._writer = writer
                    self.recorder.phase = "RECORDING"
                    self.recorder.start_wall = datetime.now().isoformat(timespec="seconds")
                    self.recorder.t0_sync = float(t_grid[-1])
                    self.recorder.last_written_t = float(t_grid[-1])
                    base_payload["recording"]["phase"] = "RECORDING"
                    base_payload["recording"]["delay_remaining_s"] = 0.0
                else:
                    base_payload["recording"]["phase"] = "DELAY"
                    base_payload["recording"]["delay_remaining_s"] = round(max(0.0, rem), 1)

            # Append new synchronized samples while RECORDING (auto-stop at target duration)
            if self.recorder.active and self.recorder.phase == "RECORDING" and self.recorder._writer is not None:
                if self.recorder.t0_sync is None:
                    self.recorder.t0_sync = float(t_grid[-1])
                    self.recorder.last_written_t = float(t_grid[-1])
                else:
                    mask_new = t_grid > (self.recorder.last_written_t + 1e-6)
                    if np.any(mask_new):
                        t_new = t_grid[mask_new]
                        rows = zip(
                            t_new - self.recorder.t0_sync,
                            red_l_raw[mask_new],
                            ir_l_raw[mask_new],
                            red_r_raw[mask_new],
                            ir_r_raw[mask_new],
                        )
                        for t_rel, r1v, i1v, r2v, i2v in rows:
                            if self.recorder.target_samples > 0 and self.recorder.sample_count >= self.recorder.target_samples:
                                break
                            self.recorder._writer.writerow([
                                f"{t_rel:.4f}",
                                f"{r1v:.2f}",
                                f"{i1v:.2f}",
                                f"{r2v:.2f}",
                                f"{i2v:.2f}",
                            ])
                            self.recorder.sample_count += 1
                        self.recorder.last_written_t = float(t_new[-1])

                        # Auto-stop recording once target duration is reached
                        if self.recorder.target_samples > 0 and self.recorder.sample_count >= self.recorder.target_samples:
                            saved_info = self._finalize_recording_unlocked(auto_stopped=True)
                            base_payload["recording"] = {
                                "active": False,
                                "samples": saved_info["samples"],
                                "duration_s": saved_info["duration_s"],
                                "target_duration_s": 0.0,
                                "file": saved_info["file"],
                                "last_saved": saved_info,
                            }
                        else:
                            base_payload["recording"]["samples"] = self.recorder.sample_count
                            base_payload["recording"]["duration_s"] = round(
                                self.recorder.sample_count / TARGET_FS, 1
                            )

            # Extract contiguous contact segment (prevents IIR step ringing across 0 -> 150,000)
            def _extract_contiguous_on(
                red_arr: np.ndarray, ir_arr: np.ndarray
            ) -> tuple[bool, int]:
                contact = (red_arr >= FINGER_THRESHOLD) & (ir_arr >= FINGER_THRESHOLD)
                tail_check = min(30, len(contact))
                if tail_check == 0 or float(np.mean(contact[-tail_check:])) < 0.8:
                    return False, len(contact)
                off_idx = np.where(~contact)[0]
                start_idx = int(off_idx[-1]) + 1 if len(off_idx) > 0 else 0
                # Skip 0.3 s settling transient right after finger placement
                if start_idx > 0:
                    start_idx = min(len(contact), start_idx + int(0.3 * TARGET_FS))
                return (len(contact) - start_idx) >= int(1.0 * TARGET_FS), start_idx

            left_on, st_l = _extract_contiguous_on(red_l_raw, ir_l_raw)
            right_on, st_r = _extract_contiguous_on(red_r_raw, ir_r_raw)

            # Apply zero-phase bandpass ONLY over contiguous contact segments (with past padding).
            # IMPORTANT: Raw ESP32 counts are UNINVERTED -> multiply AC by -1 after filtering
            # so systolic peaks point UPWARD for display and morphological analysis.
            sign_flip = 1.0 if self.input_is_inverted else -1.0
            n_grid = len(t_grid)

            ir_l_ac_all = np.zeros(n_grid, dtype=float)
            red_l_ac_all = np.zeros(n_grid, dtype=float)
            if left_on:
                ir_l_ac_all[st_l:] = sign_flip * butter_bandpass_zero_phase(ir_l_raw[st_l:], fs=TARGET_FS)
                red_l_ac_all[st_l:] = sign_flip * butter_bandpass_zero_phase(red_l_raw[st_l:], fs=TARGET_FS)

            ir_r_ac_all = np.zeros(n_grid, dtype=float)
            red_r_ac_all = np.zeros(n_grid, dtype=float)
            if right_on:
                ir_r_ac_all[st_r:] = sign_flip * butter_bandpass_zero_phase(ir_r_raw[st_r:], fs=TARGET_FS)
                red_r_ac_all[st_r:] = sign_flip * butter_bandpass_zero_phase(red_r_raw[st_r:], fs=TARGET_FS)

            t_now = float(t_grid[-1])

            # 1) Trailing 5-second display window
            mask_disp = t_grid >= (t_now - DISPLAY_WINDOW_SEC)
            disp_start_idx = int(np.argmax(mask_disp))
            t_disp = t_grid[mask_disp] - (t_now - DISPLAY_WINDOW_SEC)

            ir_l_disp_ac = ir_l_ac_all[mask_disp]
            ir_r_disp_ac = ir_r_ac_all[mask_disp]
            red_l_disp_ac = red_l_ac_all[mask_disp]
            red_r_disp_ac = red_r_ac_all[mask_disp]

            if left_on:
                valid_l_offset = max(0, st_l - disp_start_idx)
                ir_l_norm = np.zeros_like(t_disp)
                red_l_norm = np.zeros_like(t_disp)
                if valid_l_offset < len(t_disp) - 20:
                    ir_l_norm[valid_l_offset:], self.scales["ir_l"] = smooth_normalize(
                        ir_l_disp_ac[valid_l_offset:], self.scales["ir_l"]
                    )
                    red_l_norm[valid_l_offset:], self.scales["red_l"] = smooth_normalize(
                        red_l_disp_ac[valid_l_offset:], self.scales["red_l"]
                    )
            else:
                ir_l_norm = np.zeros_like(t_disp)
                red_l_norm = np.zeros_like(t_disp)
                self.scales["ir_l"] = 1.0
                self.scales["red_l"] = 1.0

            if right_on:
                valid_r_offset = max(0, st_r - disp_start_idx)
                ir_r_norm = np.zeros_like(t_disp)
                red_r_norm = np.zeros_like(t_disp)
                if valid_r_offset < len(t_disp) - 20:
                    ir_r_norm[valid_r_offset:], self.scales["ir_r"] = smooth_normalize(
                        ir_r_disp_ac[valid_r_offset:], self.scales["ir_r"]
                    )
                    red_r_norm[valid_r_offset:], self.scales["red_r"] = smooth_normalize(
                        red_r_disp_ac[valid_r_offset:], self.scales["red_r"]
                    )
            else:
                ir_r_norm = np.zeros_like(t_disp)
                red_r_norm = np.zeros_like(t_disp)
                self.scales["ir_r"] = 1.0
                self.scales["red_r"] = 1.0

            # Systolic peaks in 5 s display window (restricted to active contact segment)
            def _disp_peaks(ac_disp: np.ndarray, is_on: bool, offset: int) -> np.ndarray:
                if not is_on or offset >= len(ac_disp) - 20:
                    return np.array([], dtype=int)
                pks, _ = detect_systolic_peaks_and_cycles(ac_disp[offset:], TARGET_FS)
                return pks + offset

            off_l = max(0, st_l - disp_start_idx) if left_on else len(t_disp)
            off_r = max(0, st_r - disp_start_idx) if right_on else len(t_disp)
            pks_ir_l_disp = _disp_peaks(ir_l_disp_ac, left_on, off_l)
            pks_ir_r_disp = _disp_peaks(ir_r_disp_ac, right_on, off_r)
            pks_red_l_disp = _disp_peaks(red_l_disp_ac, left_on, off_l)
            pks_red_r_disp = _disp_peaks(red_r_disp_ac, right_on, off_r)

            # 2) 20 s sliding feature window, 4 s step (1 s warm-up updates from 3 s -> 20 s)
            feat_base_idx = int(np.argmax(t_grid >= (t_now - FEATURE_WINDOW_SEC)))
            feat_st_l = max(feat_base_idx, st_l)
            feat_st_r = max(feat_base_idx, st_r)
            min_feat_samples = int(3.0 * TARGET_FS)

            left_feat_ready = left_on and (n_grid - feat_st_l) >= min_feat_samples
            right_feat_ready = right_on and (n_grid - feat_st_r) >= min_feat_samples
            feat_st_both = max(feat_st_l, feat_st_r)

            if left_feat_ready and right_feat_ready:
                active_dur_s = float(t_grid[-1] - t_grid[feat_st_both]) if feat_st_both < n_grid else 0.0
            elif left_feat_ready:
                active_dur_s = float(t_grid[-1] - t_grid[feat_st_l]) if feat_st_l < n_grid else 0.0
            elif right_feat_ready:
                active_dur_s = float(t_grid[-1] - t_grid[feat_st_r]) if feat_st_r < n_grid else 0.0
            else:
                active_dur_s = 0.0

            cur_contact = (left_feat_ready, right_feat_ready)
            is_steady_window = active_dur_s >= (FEATURE_WINDOW_SEC - 0.5)
            step_needed = FEATURE_STEP_SEC if is_steady_window else FEATURE_WARMUP_STEP_SEC
            need_recompute = (
                self.cached_features is None
                or cur_contact != self.last_feat_contact
                or self.last_feat_eval_t < 0.0
                or (t_now - self.last_feat_eval_t) >= step_needed
            )

            if need_recompute:
                empty_hand = {
                    "hr_bpm": None,
                    "spo2_pct": None,
                    "rmssd_ms": None,
                    "rise_time_ms": None,
                    "hpw_ms": None,
                    "sqi_psd_pct": 0.0,
                    "sqi_label": "No finger",
                    "peaks": np.array([], dtype=int),
                    "cycles": [],
                }

                feat_l = (
                    compute_single_hand_features(
                        ir_raw=ir_l_raw[feat_st_l:],
                        red_raw=red_l_raw[feat_st_l:],
                        ir_ac=ir_l_ac_all[feat_st_l:],
                        red_ac=red_l_ac_all[feat_st_l:],
                        fs=TARGET_FS,
                        input_is_inverted=self.input_is_inverted,
                    )
                    if left_feat_ready
                    else empty_hand
                )
                feat_r = (
                    compute_single_hand_features(
                        ir_raw=ir_r_raw[feat_st_r:],
                        red_raw=red_r_raw[feat_st_r:],
                        ir_ac=ir_r_ac_all[feat_st_r:],
                        red_ac=red_r_ac_all[feat_st_r:],
                        fs=TARGET_FS,
                        input_is_inverted=self.input_is_inverted,
                    )
                    if right_feat_ready
                    else empty_hand
                )

                # Compute bilateral features on overlapping bilateral contact window
                if left_feat_ready and right_feat_ready and (n_grid - feat_st_both) >= min_feat_samples:
                    feat_l_bi = (
                        feat_l if feat_st_l == feat_st_both
                        else compute_single_hand_features(
                            ir_raw=ir_l_raw[feat_st_both:],
                            red_raw=red_l_raw[feat_st_both:],
                            ir_ac=ir_l_ac_all[feat_st_both:],
                            red_ac=red_l_ac_all[feat_st_both:],
                            fs=TARGET_FS,
                            input_is_inverted=self.input_is_inverted,
                        )
                    )
                    feat_r_bi = (
                        feat_r if feat_st_r == feat_st_both
                        else compute_single_hand_features(
                            ir_raw=ir_r_raw[feat_st_both:],
                            red_raw=red_r_raw[feat_st_both:],
                            ir_ac=ir_r_ac_all[feat_st_both:],
                            red_ac=red_r_ac_all[feat_st_both:],
                            fs=TARGET_FS,
                            input_is_inverted=self.input_is_inverted,
                        )
                    )
                    feat_bi = compute_bilateral_features(
                        ir_ac_l=ir_l_ac_all[feat_st_both:],
                        ir_ac_r=ir_r_ac_all[feat_st_both:],
                        feat_l=feat_l_bi,
                        feat_r=feat_r_bi,
                        fs=TARGET_FS,
                    )
                else:
                    feat_bi = {
                        "peak_latency_ms": None,
                        "lead_text": "Place both hands (>= 3 s) to compute",
                        "matched_beats": 0,
                        "xcorr_r": None,
                        "ppga_ratio_lr": None,
                        "delta_hr_bpm": None,
                        "delta_rt_ms": None,
                    }

                feat_l_json = {k: v for k, v in feat_l.items() if k not in ("peaks", "cycles")}
                feat_r_json = {k: v for k, v in feat_r.items() if k not in ("peaks", "cycles")}
                self.cached_features = {
                    "left": feat_l_json,
                    "right": feat_r_json,
                    "bilateral": feat_bi,
                }
                self.last_feat_eval_t = t_now
                self.last_feat_contact = cur_contact
                self.last_feat_dur_s = round(active_dur_s, 1)

            base_payload["sync_info"] = {
                "target_fs_hz": TARGET_FS,
                "fs_left_hz": round(synced["fs_l"], 2),
                "fs_right_hz": round(synced["fs_r"], 2),
                "sync_mode": synced["sync_mode"],
                "buffer_sec": round(CHANNEL_BUFFER_MAXLEN / TARGET_FS, 0),
                "window_sec": DISPLAY_WINDOW_SEC,
                "feature_window_sec": self.last_feat_dur_s,
                "feature_window_target_sec": FEATURE_WINDOW_SEC,
                "feature_step_sec": FEATURE_STEP_SEC,
            }
            base_payload["waveforms"] = {
                "t": np.round(t_disp, 3).tolist(),
                "ir_l": np.round(ir_l_norm, 3).tolist(),
                "ir_r": np.round(ir_r_norm, 3).tolist(),
                "red_l": np.round(red_l_norm, 3).tolist(),
                "red_r": np.round(red_r_norm, 3).tolist(),
                "peaks_ir_l": pks_ir_l_disp.tolist(),
                "peaks_ir_r": pks_ir_r_disp.tolist(),
                "peaks_red_l": pks_red_l_disp.tolist(),
                "peaks_red_r": pks_red_r_disp.tolist(),
            }
            base_payload["features"] = self.cached_features
            return base_payload
