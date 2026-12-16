"""
Stage 1 Quantitative Analysis on the 5 Frozen Experimental Recordings (ID 1-5 + ID 4 10-30 s).

Produces exact, verified metrics from the unmodified `ppg_core.py` DSP pipeline:
1. Cross-check against Table 4.3 values + Beat-to-beat Mean +/- SD (ddof=1) and Median [IQR]
   for HR, Rise Time (RT), Half-Peak Width (HPW), and Bilateral Peak Latency (Delta-T).
2. Quantitative filter bandwidth comparison: 0.5-8.0 Hz vs 0.5-15.0 Hz (4th-order zero-phase
   Butterworth `filtfilt`) on RT, HPW, dicrotic notch detectability, and respiratory-band
   (0.13-0.48 Hz) attenuation / bleed-through.

Usage:
    python analyze_stage1_metrics.py
    python analyze_stage1_metrics.py --recordings-dir <path> --save-json metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, signal

if sys.platform.startswith("win"):
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
        if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _resolve_paths(recordings_override: str | None = None) -> tuple[str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates_web = [
        os.path.join(script_dir, "web_monitor"),
        os.path.abspath(os.path.join(script_dir, "..", "web_monitor")),
        script_dir,
        os.path.abspath(os.path.join(script_dir, "..", "..", "PP", "4. Theo dõi liên tục", "web_monitor")),
    ]
    web_dir = next((p for p in candidates_web if os.path.isfile(os.path.join(p, "ppg_core.py"))), None)
    if web_dir is None:
        raise FileNotFoundError(f"Could not locate web_monitor/ppg_core.py from {script_dir}")

    if recordings_override:
        rec_dir = os.path.abspath(recordings_override)
    else:
        candidates_rec = [
            os.path.join(script_dir, "recordings"),
            os.path.abspath(os.path.join(script_dir, "..", "recordings")),
            os.path.abspath(os.path.join(script_dir, "..", "..", "PP", "4. Theo dõi liên tục", "recordings")),
        ]
        rec_dir = next((p for p in candidates_rec if os.path.isdir(p)), "")
    if not rec_dir or not os.path.isdir(rec_dir):
        raise FileNotFoundError(f"Could not locate recordings directory (override={recordings_override})")
    return web_dir, rec_dir


RECORDING_SPECS = [
    ("ID 1", "Table, 30s (Trial 1)", "0_1_0_0_0_0_30s_20261205_220931.csv", None),
    ("ID 2", "Table, 30s (Trial 2)", "0_2_0_0_0_0_30s_20261205_221019.csv", None),
    ("ID 3", "Elevated, 30s", "0_3_0_0_0_nang_tay_30s_20261205_221127.csv", None),
    ("ID 4 (full)", "Lowered, 30s (0-30s)", "0_4_0_0_0_thap_tay_30s_20261205_221237.csv", None),
    ("ID 4 (10-30s)", "Lowered, 20s stable (t>10s)", "0_4_0_0_0_thap_tay_30s_20261205_221237.csv", (10.0, 30.0)),
    ("ID 5", "Table, 60s", "0_5_0_0_0_0_60s_20261205_221445.csv", None),
]


def _summary_stats(vals: list[float] | np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "sd_pop": None, "median": None, "q25": None, "q75": None, "min": None, "max": None}
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "sd_pop": float(np.std(arr, ddof=0)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25.0)),
        "q75": float(np.percentile(arr, 75.0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _beat_to_beat_hr(peaks: np.ndarray, fs: float) -> dict[str, Any]:
    """Match ppg_core.compute_single_hand_features RR cleaning exactly, then compute beat-to-beat HR."""
    if len(peaks) < 2:
        return {"hr_table43": None, "hr_beats": _summary_stats([]), "rr_ms": _summary_stats([])}
    rr_sec = np.diff(peaks) / fs
    valid_rr = rr_sec[(rr_sec >= 0.35) & (rr_sec <= 1.80)]
    if len(valid_rr) == 0:
        return {"hr_table43": None, "hr_beats": _summary_stats([]), "rr_ms": _summary_stats([])}
    med_rr = float(np.median(valid_rr))
    clean_rr = valid_rr[np.abs(valid_rr - med_rr) <= 0.25 * med_rr]
    if len(clean_rr) == 0:
        return {"hr_table43": None, "hr_beats": _summary_stats([]), "rr_ms": _summary_stats([])}
    hr_table43 = 60.0 / float(np.mean(clean_rr))
    hr_inst = 60.0 / clean_rr
    return {
        "hr_table43": float(hr_table43),
        "hr_beats": _summary_stats(hr_inst),
        "rr_ms": _summary_stats(clean_rr * 1000.0),
    }


def _matched_bilateral_latencies(cycles_l: list[dict[str, float]], cycles_r: list[dict[str, float]]) -> list[float]:
    """Exact 1-to-1 matching logic from ppg_core.compute_bilateral_features (|t_R - t_L| < 150 ms)."""
    latencies_ms: list[float] = []
    used_r: set[int] = set()
    if not cycles_l or not cycles_r:
        return latencies_ms
    t_r_arr = np.array([c["peak_t"] for c in cycles_r], dtype=float)
    for cl in cycles_l:
        diffs = t_r_arr - cl["peak_t"]
        best_j = int(np.argmin(np.abs(diffs)))
        if best_j not in used_r and abs(diffs[best_j]) < 0.15:
            used_r.add(best_j)
            latencies_ms.append(float(diffs[best_j] * 1000.0))
    return latencies_ms


def _count_dicrotic_notches(sig_ac: np.ndarray, fs: float) -> tuple[int, int]:
    """
    Count cycles with a detectable secondary (diastolic) peak after the systolic peak,
    using the exact prominence/distance criteria in extract_offline_features.py.
    """
    n = len(sig_ac)
    sig_std = float(np.std(sig_ac))
    if n < int(1.5 * fs) or sig_std < 1e-6:
        return 0, 0
    min_beat_dist = max(1, int(0.42 * fs))
    onsets, _ = signal.find_peaks(-sig_ac, distance=min_beat_dist, prominence=0.35 * sig_std)
    total = 0
    with_notch = 0
    for i in range(len(onsets) - 1):
        st, en = int(onsets[i]), int(onsets[i + 1])
        cyc = sig_ac[st:en]
        cyc_len = en - st
        cyc_dur = cyc_len / fs
        if cyc_dur < 0.38 or cyc_dur > 1.60:
            continue
        y_min = float(np.min(cyc))
        ptp = float(np.max(cyc)) - y_min
        if ptp < 0.25 * sig_std:
            continue
        cand_peaks, _ = signal.find_peaks(cyc, prominence=0.12 * ptp)
        sys_limit = max(2, int(min(0.36, 0.48 * cyc_dur) * fs))
        sys_cands = [int(p) for p in cand_peaks if 1 <= p <= sys_limit and (cyc[p] - y_min) >= 0.65 * ptp]
        p_local = max(sys_cands, key=lambda idx: cyc[idx]) if sys_cands else int(np.argmax(cyc))
        if p_local <= 0 or p_local >= cyc_len - 1:
            continue
        amp = float(cyc[p_local]) - y_min
        total += 1
        post_peaks, _ = signal.find_peaks(
            cyc[p_local:],
            distance=max(1, int(fs * 0.08)),
            prominence=0.02 * amp,
        )
        if len(post_peaks) > 0:
            with_notch += 1
    return with_notch, total


def _pair_filter_cycles(
    cycles_a: list[dict[str, float]],
    cycles_b: list[dict[str, float]],
    tol_s: float = 0.08,
) -> tuple[list[float], list[float]]:
    """Pair same-beat cycles between 0.5-8 Hz (a) and 0.5-15 Hz (b) to compute paired (a - b) diffs."""
    if not cycles_a or not cycles_b:
        return [], []
    tb = np.array([c["peak_t"] for c in cycles_b], dtype=float)
    used_b: set[int] = set()
    drt_ms: list[float] = []
    dhpw_ms: list[float] = []
    for ca in cycles_a:
        diffs = np.abs(tb - ca["peak_t"])
        j = int(np.argmin(diffs))
        if j not in used_b and diffs[j] <= tol_s:
            used_b.add(j)
            cb = cycles_b[j]
            drt_ms.append(float(ca["rt_ms"] - cb["rt_ms"]))
            dhpw_ms.append(float(ca["hpw_ms"] - cb["hpw_ms"]))
    return drt_ms, dhpw_ms


def _respiratory_power_share(sig_ac: np.ndarray, fs: float) -> float:
    """Percentage of Welch PSD power in [0.13, 0.48] Hz relative to total [0, fs/2] Hz."""
    n = len(sig_ac)
    nperseg = min(n, int(10.0 * fs))
    freqs, psd = signal.welch(sig_ac, fs=fs, nperseg=nperseg)
    m_resp = (freqs >= 0.13) & (freqs <= 0.48)
    p_resp = float(integrate.trapezoid(psd[m_resp], freqs[m_resp]))
    p_tot = float(integrate.trapezoid(psd, freqs))
    return (100.0 * p_resp / p_tot) if p_tot > 0 else 0.0


def compute_filter_frequency_response(fs: float = 100.0, order: int = 4) -> list[dict[str, float]]:
    """Compute exact zero-phase (`filtfilt`) magnitude response |H(f)|^2 in dB for 0.5-8 vs 0.5-15 Hz."""
    nyq = 0.5 * fs
    b8, a8 = signal.butter(order, [0.5 / nyq, 8.0 / nyq], btype="band")
    b15, a15 = signal.butter(order, [0.5 / nyq, 15.0 / nyq], btype="band")
    test_freqs = [0.10, 0.13, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 1.0, 2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0]
    w = 2.0 * math.pi * np.array(test_freqs) / fs
    _, h8 = signal.freqz(b8, a8, worN=w)
    _, h15 = signal.freqz(b15, a15, worN=w)
    # Zero-phase filtfilt squares the magnitude response: |H_eff(f)| = |H(f)|^2
    mag8_eff = np.abs(h8) ** 2
    mag15_eff = np.abs(h15) ** 2
    rows = []
    for f_hz, m8, m15 in zip(test_freqs, mag8_eff, mag15_eff):
        db8 = 20.0 * math.log10(max(float(m8), 1e-12))
        db15 = 20.0 * math.log10(max(float(m15), 1e-12))
        rows.append({
            "freq_hz": float(f_hz),
            "gain_05_8_linear": float(m8),
            "gain_05_8_db": float(db8),
            "gain_05_15_linear": float(m15),
            "gain_05_15_db": float(db15),
        })
    return rows


def run_analysis(recordings_dir: str | None = None) -> dict[str, Any]:
    web_dir, rec_dir = _resolve_paths(recordings_dir)
    if web_dir not in sys.path:
        sys.path.insert(0, web_dir)

    from ppg_core import (  # noqa: E402
        butter_bandpass_zero_phase,
        compute_bilateral_features,
        compute_single_hand_features,
        detect_systolic_peaks_and_cycles,
    )

    records_out: list[dict[str, Any]] = []
    pooled_drt_all: list[float] = []
    pooled_dhpw_all: list[float] = []

    for rec_id, desc, fname, slice_range in RECORDING_SPECS:
        csv_path = os.path.join(rec_dir, fname)
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Missing experimental CSV: {csv_path}")

        meta_path = csv_path.replace(".csv", "_meta.json")
        meta = {}
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
        input_is_inverted = meta.get("polarity") == "inverted"
        sign_flip = 1.0 if input_is_inverted else -1.0

        df_full = pd.read_csv(csv_path)
        t_full = df_full["t_sync_s"].to_numpy(dtype=float)
        n_full = len(df_full)
        dur_full = float(t_full[-1] - t_full[0])
        fs = (n_full - 1) / dur_full

        r1_full = df_full["red1"].to_numpy(dtype=float)
        i1_full = df_full["ir1"].to_numpy(dtype=float)
        r2_full = df_full["red2"].to_numpy(dtype=float)
        i2_full = df_full["ir2"].to_numpy(dtype=float)

        # Filter full recording first (matches ppg_core.py history-padded zero-phase filtering),
        # then apply optional time slice (e.g., ID 4 stable 10-30 s: t_sync_s > 10.0 s).
        ir1_ac_8_full = sign_flip * butter_bandpass_zero_phase(i1_full, 0.5, 8.0, fs, order=4)
        ir2_ac_8_full = sign_flip * butter_bandpass_zero_phase(i2_full, 0.5, 8.0, fs, order=4)
        red1_ac_8_full = sign_flip * butter_bandpass_zero_phase(r1_full, 0.5, 8.0, fs, order=4)
        red2_ac_8_full = sign_flip * butter_bandpass_zero_phase(r2_full, 0.5, 8.0, fs, order=4)

        ir1_ac_15_full = sign_flip * butter_bandpass_zero_phase(i1_full, 0.5, 15.0, fs, order=4)
        ir2_ac_15_full = sign_flip * butter_bandpass_zero_phase(i2_full, 0.5, 15.0, fs, order=4)

        if slice_range is not None:
            t_lo, t_hi = slice_range
            mask = (t_full > t_lo) & (t_full <= t_hi)
            r1, i1, r2, i2 = r1_full[mask], i1_full[mask], r2_full[mask], i2_full[mask]
            ir1_ac_8, ir2_ac_8 = ir1_ac_8_full[mask], ir2_ac_8_full[mask]
            red1_ac_8, red2_ac_8 = red1_ac_8_full[mask], red2_ac_8_full[mask]
            ir1_ac_15, ir2_ac_15 = ir1_ac_15_full[mask], ir2_ac_15_full[mask]
            n = int(np.sum(mask))
        else:
            r1, i1, r2, i2 = r1_full, i1_full, r2_full, i2_full
            ir1_ac_8, ir2_ac_8 = ir1_ac_8_full, ir2_ac_8_full
            red1_ac_8, red2_ac_8 = red1_ac_8_full, red2_ac_8_full
            ir1_ac_15, ir2_ac_15 = ir1_ac_15_full, ir2_ac_15_full
            n = n_full

        # --- Pipeline A: Frozen online bandpass 0.5-8.0 Hz ---
        feat_l_8 = compute_single_hand_features(i1, r1, ir1_ac_8, red1_ac_8, fs, input_is_inverted=input_is_inverted)
        feat_r_8 = compute_single_hand_features(i2, r2, ir2_ac_8, red2_ac_8, fs, input_is_inverted=input_is_inverted)
        feat_bi_8 = compute_bilateral_features(ir1_ac_8, ir2_ac_8, feat_l_8, feat_r_8, fs)

        hr_l_stats = _beat_to_beat_hr(feat_l_8["peaks"], fs)
        hr_r_stats = _beat_to_beat_hr(feat_r_8["peaks"], fs)
        rt_l_8 = _summary_stats([c["rt_ms"] for c in feat_l_8["cycles"]])
        rt_r_8 = _summary_stats([c["rt_ms"] for c in feat_r_8["cycles"]])
        hpw_l_8 = _summary_stats([c["hpw_ms"] for c in feat_l_8["cycles"]])
        hpw_r_8 = _summary_stats([c["hpw_ms"] for c in feat_r_8["cycles"]])
        dt_vals_8 = _matched_bilateral_latencies(feat_l_8["cycles"], feat_r_8["cycles"])
        dt_8 = _summary_stats(dt_vals_8)

        # --- Pipeline B: Offline bandpass 0.5-15.0 Hz (identical segmentation) ---
        _, cyc_l_15 = detect_systolic_peaks_and_cycles(ir1_ac_15, fs)
        _, cyc_r_15 = detect_systolic_peaks_and_cycles(ir2_ac_15, fs)

        rt_l_15 = _summary_stats([c["rt_ms"] for c in cyc_l_15])
        rt_r_15 = _summary_stats([c["rt_ms"] for c in cyc_r_15])
        hpw_l_15 = _summary_stats([c["hpw_ms"] for c in cyc_l_15])
        hpw_r_15 = _summary_stats([c["hpw_ms"] for c in cyc_r_15])

        paired_drt_l, paired_dhpw_l = _pair_filter_cycles(feat_l_8["cycles"], cyc_l_15)
        paired_drt_r, paired_dhpw_r = _pair_filter_cycles(feat_r_8["cycles"], cyc_r_15)

        if slice_range is None:
            pooled_drt_all.extend(paired_drt_l)
            pooled_drt_all.extend(paired_drt_r)
            pooled_dhpw_all.extend(paired_dhpw_l)
            pooled_dhpw_all.extend(paired_dhpw_r)

        notch_l_8 = _count_dicrotic_notches(ir1_ac_8, fs)
        notch_r_8 = _count_dicrotic_notches(ir2_ac_8, fs)
        notch_l_15 = _count_dicrotic_notches(ir1_ac_15, fs)
        notch_r_15 = _count_dicrotic_notches(ir2_ac_15, fs)

        resp_share_l_8 = _respiratory_power_share(ir1_ac_8, fs)
        resp_share_r_8 = _respiratory_power_share(ir2_ac_8, fs)

        records_out.append({
            "id": rec_id,
            "description": desc,
            "filename": fname,
            "samples": n,
            "fs_hz": round(fs, 2),
            "table43_check": {
                "hr_l": feat_l_8["hr_bpm"],
                "hr_r": feat_r_8["hr_bpm"],
                "spo2_l": feat_l_8["spo2_pct"],
                "spo2_r": feat_r_8["spo2_pct"],
                "rmssd_l": feat_l_8["rmssd_ms"],
                "rmssd_r": feat_r_8["rmssd_ms"],
                "rt_med_l": feat_l_8["rise_time_ms"],
                "rt_med_r": feat_r_8["rise_time_ms"],
                "hpw_med_l": feat_l_8["hpw_ms"],
                "hpw_med_r": feat_r_8["hpw_ms"],
                "sqi_l": feat_l_8["sqi_psd_pct"],
                "sqi_r": feat_r_8["sqi_psd_pct"],
                "matched_beats": feat_bi_8["matched_beats"],
                "dt_med": feat_bi_8["peak_latency_ms"],
                "xcorr_r": feat_bi_8["xcorr_r"],
                "ppga_lr": feat_bi_8["ppga_ratio_lr"],
            },
            "beat_to_beat_05_8": {
                "hr_l": hr_l_stats,
                "hr_r": hr_r_stats,
                "rt_l_ms": rt_l_8,
                "rt_r_ms": rt_r_8,
                "hpw_l_ms": hpw_l_8,
                "hpw_r_ms": hpw_r_8,
                "dt_ms": dt_8,
            },
            "filter_comparison": {
                "rt_l_8_ms": rt_l_8,
                "rt_l_15_ms": rt_l_15,
                "rt_r_8_ms": rt_r_8,
                "rt_r_15_ms": rt_r_15,
                "hpw_l_8_ms": hpw_l_8,
                "hpw_l_15_ms": hpw_l_15,
                "hpw_r_8_ms": hpw_r_8,
                "hpw_r_15_ms": hpw_r_15,
                "paired_drt_l_ms": _summary_stats(paired_drt_l),
                "paired_drt_r_ms": _summary_stats(paired_drt_r),
                "paired_dhpw_l_ms": _summary_stats(paired_dhpw_l),
                "paired_dhpw_r_ms": _summary_stats(paired_dhpw_r),
                "paired_rt_changed_pct_l": (100.0 * sum(abs(x) >= 1e-6 for x in paired_drt_l) / len(paired_drt_l)) if paired_drt_l else 0.0,
                "paired_rt_changed_pct_r": (100.0 * sum(abs(x) >= 1e-6 for x in paired_drt_r) / len(paired_drt_r)) if paired_drt_r else 0.0,
                "paired_hpw_changed_pct_l": (100.0 * sum(abs(x) >= 1e-6 for x in paired_dhpw_l) / len(paired_dhpw_l)) if paired_dhpw_l else 0.0,
                "paired_hpw_changed_pct_r": (100.0 * sum(abs(x) >= 1e-6 for x in paired_dhpw_r) / len(paired_dhpw_r)) if paired_dhpw_r else 0.0,
                "dicrotic_notch_l_8": {"detected": notch_l_8[0], "total": notch_l_8[1]},
                "dicrotic_notch_r_8": {"detected": notch_r_8[0], "total": notch_r_8[1]},
                "dicrotic_notch_l_15": {"detected": notch_l_15[0], "total": notch_l_15[1]},
                "dicrotic_notch_r_15": {"detected": notch_r_15[0], "total": notch_r_15[1]},
                "resp_power_share_05_8_pct": {"left": resp_share_l_8, "right": resp_share_r_8},
            },
        })

    return {
        "recordings_dir": rec_dir,
        "records": records_out,
        "pooled_filter_full5": {
            "paired_drt_ms": _summary_stats(pooled_drt_all),
            "paired_dhpw_ms": _summary_stats(pooled_dhpw_all),
            "rt_changed_pct": (100.0 * sum(abs(x) >= 1e-6 for x in pooled_drt_all) / len(pooled_drt_all)) if pooled_drt_all else 0.0,
            "hpw_changed_pct": (100.0 * sum(abs(x) >= 1e-6 for x in pooled_dhpw_all) / len(pooled_dhpw_all)) if pooled_dhpw_all else 0.0,
        },
        "filter_response": compute_filter_frequency_response(fs=100.0, order=4),
    }


def _fmt_ms(s: dict[str, Any], dec: int = 1) -> str:
    if s["mean"] is None:
        return "N/A"
    return f"{s['mean']:.{dec}f} +/- {s['sd']:.{dec}f}"


def print_report(res: dict[str, Any]) -> None:
    print("=" * 108)
    print("STAGE 1 QUANTITATIVE METRICS — 5 EXPERIMENTAL RECORDINGS (FROZEN 0.5-8.0 Hz PIPELINE)")
    print("=" * 108)

    print("\n[1] CROSS-CHECK AGAINST TABLE 4.3 (ppg_core.py, 0.5-8.0 Hz)")
    hdr = f"{'ID':<14} | {'HR L/R':<11} | {'SpO2* L/R':<11} | {'RMSSD L/R':<11} | {'RTmed L/R':<11} | {'HPWmed L/R':<11} | {'SQI L/R':<11} | {'N':>3} | {'dT med':>6} | {'r0':>5} | {'PPGA':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in res["records"]:
        c = r["table43_check"]
        print(
            f"{r['id']:<14} | "
            f"{c['hr_l']:>4.1f} / {c['hr_r']:<4.1f} | "
            f"{c['spo2_l']:>4.1f} / {c['spo2_r']:<4.1f} | "
            f"{c['rmssd_l']:>4.1f} / {c['rmssd_r']:<4.1f} | "
            f"{c['rt_med_l']:>4.0f} / {c['rt_med_r']:<4.0f} | "
            f"{c['hpw_med_l']:>4.0f} / {c['hpw_med_r']:<4.0f} | "
            f"{c['sqi_l']:>4.1f} / {c['sqi_r']:<4.1f} | "
            f"{c['matched_beats']:>3d} | "
            f"{c['dt_med']:>+6.1f} | "
            f"{c['xcorr_r']:>5.3f} | "
            f"{c['ppga_lr']:>5.3f}"
        )
    print("*SpO2 is an uncalibrated index computed via AC_rms (std) and raw optical DC.")

    print("\n[2] BEAT-TO-BEAT MEAN +/- SD (ddof=1) FOR TABLE 4.3 SUPPLEMENT (0.5-8.0 Hz)")
    hdr2 = (
        f"{'ID':<14} | {'HR L (BPM)':<16} | {'HR R (BPM)':<16} | "
        f"{'RT L (ms)':<16} | {'RT R (ms)':<16} | "
        f"{'HPW L (ms)':<16} | {'HPW R (ms)':<16} | {'Delta-T R-L (ms)':<18} | {'N_L/R/M':<9}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for r in res["records"]:
        b = r["beat_to_beat_05_8"]
        dt = b["dt_ms"]
        dt_str = f"{dt['mean']:+.1f} +/- {dt['sd']:.1f}" if dt["mean"] is not None else "N/A"
        n_str = f"{b['rt_l_ms']['n']}/{b['rt_r_ms']['n']}/{dt['n']}"
        print(
            f"{r['id']:<14} | "
            f"{_fmt_ms(b['hr_l']['hr_beats'], 1):<16} | "
            f"{_fmt_ms(b['hr_r']['hr_beats'], 1):<16} | "
            f"{_fmt_ms(b['rt_l_ms'], 1):<16} | "
            f"{_fmt_ms(b['rt_r_ms'], 1):<16} | "
            f"{_fmt_ms(b['hpw_l_ms'], 1):<16} | "
            f"{_fmt_ms(b['hpw_r_ms'], 1):<16} | "
            f"{dt_str:<18} | {n_str:<9}"
        )

    print("\n[3] FILTER COMPARISON: 0.5-8.0 Hz vs 0.5-15.0 Hz ON RT & HPW (SECTION 3.5.1)")
    hdr3 = (
        f"{'ID':<14} | {'Hand':<4} | "
        f"{'RT 8Hz Mean+/-SD (Med)':<23} | {'RT 15Hz Mean+/-SD (Med)':<23} | {'Paired dRT(8-15)':<18} | "
        f"{'HPW 8Hz Mean+/-SD (Med)':<24} | {'HPW 15Hz Mean+/-SD (Med)':<24} | {'Paired dHPW(8-15)':<18}"
    )
    print(hdr3)
    print("-" * len(hdr3))
    for r in res["records"]:
        fc = r["filter_comparison"]
        for hand, k in [("L", "l"), ("R", "r")]:
            rt8 = fc[f"rt_{k}_8_ms"]
            rt15 = fc[f"rt_{k}_15_ms"]
            drt = fc[f"paired_drt_{k}_ms"]
            hpw8 = fc[f"hpw_{k}_8_ms"]
            hpw15 = fc[f"hpw_{k}_15_ms"]
            dhpw = fc[f"paired_dhpw_{k}_ms"]
            print(
                f"{r['id']:<14} | {hand:<4} | "
                f"{rt8['mean']:5.1f}+/-{rt8['sd']:4.1f} ({rt8['median']:5.1f})   | "
                f"{rt15['mean']:5.1f}+/-{rt15['sd']:4.1f} ({rt15['median']:5.1f})   | "
                f"{drt['mean']:+5.2f}+/-{drt['sd']:4.2f} (n={drt['n']:2d}) | "
                f"{hpw8['mean']:5.1f}+/-{hpw8['sd']:4.1f} ({hpw8['median']:5.1f})    | "
                f"{hpw15['mean']:5.1f}+/-{hpw15['sd']:4.1f} ({hpw15['median']:5.1f})    | "
                f"{dhpw['mean']:+5.2f}+/-{dhpw['sd']:4.2f} (n={dhpw['n']:2d})"
            )

    pf = res["pooled_filter_full5"]
    p_drt = pf["paired_drt_ms"]
    p_dhpw = pf["paired_dhpw_ms"]
    print("-" * len(hdr3))
    print(
        f"POOLED (ID 1-5 full, n={p_drt['n']} beats across L+R): "
        f"Paired dRT(8-15) = {p_drt['mean']:+.2f} +/- {p_drt['sd']:.2f} ms (median {p_drt['median']:+.1f} ms, {pf['rt_changed_pct']:.1f}% beats shifted) | "
        f"Paired dHPW(8-15) = {p_dhpw['mean']:+.2f} +/- {p_dhpw['sd']:.2f} ms (median {p_dhpw['median']:+.1f} ms, {pf['hpw_changed_pct']:.1f}% beats shifted)"
    )

    print("\n[4] DICROTIC NOTCH DETECTABILITY & RESPIRATORY BLEED-THROUGH (0.13-0.48 Hz)")
    hdr4 = f"{'ID':<14} | {'Notch L 8Hz':<13} | {'Notch L 15Hz':<13} | {'Notch R 8Hz':<13} | {'Notch R 15Hz':<13} | {'Resp PSD L/R (8Hz)':<20}"
    print(hdr4)
    print("-" * len(hdr4))
    for r in res["records"]:
        fc = r["filter_comparison"]
        def _npct(d: dict[str, int]) -> str:
            pct = (100.0 * d["detected"] / d["total"]) if d["total"] > 0 else 0.0
            return f"{d['detected']:2d}/{d['total']:2d} ({pct:4.0f}%)"
        resp = fc["resp_power_share_05_8_pct"]
        print(
            f"{r['id']:<14} | "
            f"{_npct(fc['dicrotic_notch_l_8']):<13} | "
            f"{_npct(fc['dicrotic_notch_l_15']):<13} | "
            f"{_npct(fc['dicrotic_notch_r_8']):<13} | "
            f"{_npct(fc['dicrotic_notch_r_15']):<13} | "
            f"{resp['left']:5.2f}% / {resp['right']:5.2f}%"
        )

    print("\n[5] ZERO-PHASE BUTTERWORTH (ORDER 4, filtfilt => |H(f)|^2) MAGNITUDE RESPONSE (fs = 100 Hz)")
    print(f"{'Freq (Hz)':>9} | {'0.5-8.0 Hz (dB)':>16} | {'Gain (linear)':>14} | {'0.5-15.0 Hz (dB)':>17} | {'Gain (linear)':>14}")
    print("-" * 80)
    for row in res["filter_response"]:
        print(
            f"{row['freq_hz']:>9.2f} | "
            f"{row['gain_05_8_db']:>16.2f} | "
            f"{row['gain_05_8_linear']:>14.5f} | "
            f"{row['gain_05_15_db']:>17.2f} | "
            f"{row['gain_05_15_linear']:>14.5f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute Stage 1 beat-to-beat and filter metrics on the 5 experimental CSVs.")
    parser.add_argument("--recordings-dir", type=str, default=None, help="Path to recordings directory.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional JSON path to save raw computed metrics.")
    args = parser.parse_args()

    results = run_analysis(recordings_dir=args.recordings_dir)
    print_report(results)
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as jf:
            json.dump(results, jf, indent=2)
        print(f"\nSaved JSON metrics to: {args.save_json}")
