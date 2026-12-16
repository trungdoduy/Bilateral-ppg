"""
Comprehensive Offline Bilateral PPG Feature Extraction Pipeline (60+ features).

Renamed from `Dac_trung_cho_20s_PPG.py` with identical frozen Stage 1 DSP algorithms:
- Supports raw uninverted (ESP32-S3 FIFO) and legacy inverted 18-bit CSVs (`--polarity auto|raw|inverted`),
  as well as synchronized `t_sync_s` timestamps.
- Zero-phase 4th-order Butterworth bandpass (0.5-15.0 Hz) for morphology + 0.5 Hz low-pass DC.
- Uncalibrated SpO2 index computed via Maxim polynomial using AC_rms (std) and optical DC
  (returns NaN if input lacks valid optical DC).
- Systolic peak selection inside physiological systolic window (<= min(0.36 s, 0.48 * T_cyc)).
- 1-to-1 bilateral cycle pairing within |t_R - t_L| < 150 ms.
- Finite-lag (+/- 0.5 s) cross-correlation P-area / N-area.

Usage:
    python extract_offline_features.py --file ../recordings/0_5_0_0_0_0_60s_20261205_221445.csv --no-show
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, signal, stats

if sys.platform.startswith("win"):
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
        if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ADC_MAX_18BIT = 262143.0


def butter_bandpass_filter(data, lowcut=0.5, highcut=15.0, fs=100.0, order=4):
    """Zero-phase 4th-order Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = max(1e-4, lowcut / nyq)
    high = min(0.95, highcut / nyq)
    if low >= high:
        raise ValueError(f"Sampling rate fs={fs:.2f} Hz is too low for bandpass [{lowcut}, {highcut}] Hz.")
    b, a = signal.butter(order, [low, high], btype="band")
    return signal.filtfilt(b, a, data)


def butter_lowpass_filter(data, cutoff=0.5, fs=100.0, order=4):
    """Zero-phase 4th-order Butterworth low-pass filter (0.5 Hz) for DC extraction."""
    nyq = 0.5 * fs
    normal_cutoff = min(0.95, max(1e-4, cutoff / nyq))
    b, a = signal.butter(order, normal_cutoff, btype="low")
    return signal.filtfilt(b, a, data)


def detect_signal_polarity(df: pd.DataFrame, ir_col: str, fs: float, file_path: str) -> tuple[bool, bool]:
    """
    Determine (input_is_inverted, has_valid_dc):
      - input_is_inverted=True  -> systolic peaks already point UP (262143 - raw or pre-filtered).
      - input_is_inverted=False -> raw uninverted ADC (systolic peaks point DOWN).
      - has_valid_dc=True       -> raw 18-bit ADC still contains optical DC baseline.
    """
    vals = df[ir_col].to_numpy(dtype=float)
    mean_val = float(np.mean(vals))

    if mean_val < 1000.0:
        return True, False

    meta_path = file_path.replace(".csv", "_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            pol = meta.get("polarity", "")
            if pol == "raw_uninverted":
                return False, True
            if pol == "inverted":
                return True, True
        except Exception:
            pass

    ac_test = butter_bandpass_filter(vals, 0.5, min(8.0, 0.4 * fs), fs)
    std_v = float(np.std(ac_test))
    if std_v < 1e-6:
        return False, True

    def _median_rt_ft_ratio(sig_arr: np.ndarray) -> float:
        onsets, _ = signal.find_peaks(-sig_arr, distance=max(1, int(0.45 * fs)), prominence=0.35 * std_v)
        ratios = []
        for i in range(len(onsets) - 1):
            cyc = sig_arr[onsets[i] : onsets[i + 1]]
            if len(cyc) < int(0.38 * fs) or len(cyc) > int(1.6 * fs):
                continue
            p_idx = int(np.argmax(cyc))
            ft = len(cyc) - 1 - p_idx
            if p_idx > 0 and ft > 0:
                ratios.append(p_idx / ft)
        return float(np.median(ratios)) if ratios else 1.0

    r_as_is = _median_rt_ft_ratio(ac_test)
    r_flipped = _median_rt_ft_ratio(-ac_test)
    input_is_inverted = r_as_is <= r_flipped
    return input_is_inverted, True


def compute_sqi_metrics(data, fs, win_sec=2.0, step_sec=1.0):
    """Compute Signal Quality Index (SQI): skewness and Welch cardiac PSD ratio ([0.66, 3.4] Hz / total)."""
    win_len = max(int(win_sec * fs), 10)
    step_len = max(int(step_sec * fs), 5)

    skew_sub = []
    psd_ratio_sub = []

    for start in range(0, len(data) - win_len + 1, step_len):
        seg = data[start : start + win_len]
        skew_sub.append(stats.skew(seg))

        f, psd = signal.welch(seg, fs=fs, nperseg=min(len(seg), int(fs * 1.5)))
        p_cardio = integrate.trapezoid(psd[(f >= 0.66) & (f <= 3.4)], f[(f >= 0.66) & (f <= 3.4)])
        p_total = integrate.trapezoid(psd, f)
        ratio = (p_cardio / p_total * 100.0) if p_total > 0 else 0.0
        psd_ratio_sub.append(ratio)

    overall_skew = float(stats.skew(data))
    f_all, psd_all = signal.welch(data, fs=fs, nperseg=min(len(data), int(fs * 2.0)))
    p_cardio_all = integrate.trapezoid(
        psd_all[(f_all >= 0.66) & (f_all <= 3.4)],
        f_all[(f_all >= 0.66) & (f_all <= 3.4)],
    )
    p_total_all = integrate.trapezoid(psd_all, f_all)
    overall_psd_ratio = (p_cardio_all / p_total_all * 100.0) if p_total_all > 0 else 0.0

    return {
        "overall_skewness": overall_skew,
        "overall_psd_ratio": float(overall_psd_ratio),
        "subwin_skew_mean": float(np.mean(skew_sub)) if skew_sub else overall_skew,
        "subwin_skew_std": float(np.std(skew_sub)) if skew_sub else 0.0,
        "subwin_psd_ratio_mean": float(np.mean(psd_ratio_sub)) if psd_ratio_sub else float(overall_psd_ratio),
        "subwin_psd_ratio_std": float(np.std(psd_ratio_sub)) if psd_ratio_sub else 0.0,
    }


def compute_cross_correlation_features(sig_left, sig_right, fs, area_lag_window_sec=0.5):
    """Compute zero-lag cross-correlation, z-score RMSE, and finite-lag (+/- 0.5 s) P-area / N-area."""
    std_l = float(np.std(sig_left))
    std_r = float(np.std(sig_right))
    if std_l == 0 or std_r == 0:
        return {
            "r_zero_lag": 0.0,
            "rmse": 0.0,
            "p_area": 0.0,
            "n_area": 0.0,
            "max_corr": 0.0,
            "tau_max_ms": 0.0,
            "corr_curve": np.zeros(1),
            "lags": np.zeros(1),
        }

    norm_l = (sig_left - np.mean(sig_left)) / std_l
    norm_r = (sig_right - np.mean(sig_right)) / std_r

    rmse = float(np.sqrt(np.mean((norm_l - norm_r) ** 2)))
    r_zero_lag = float(np.corrcoef(sig_left, sig_right)[0, 1])

    # Convention: correlate(norm_r, norm_l) -> lag > 0 means Right lags Left (Left leads)
    corr = signal.correlate(norm_r, norm_l, mode="full") / len(sig_left)
    lags = signal.correlation_lags(len(sig_left), len(sig_right)) / fs

    mask_win = (lags >= -area_lag_window_sec) & (lags <= area_lag_window_sec)
    corr_win = corr[mask_win]
    lags_win = lags[mask_win]

    dt = 1.0 / fs
    p_area = float(np.sum(corr_win[corr_win > 0]) * dt)
    n_area = float(np.sum(np.abs(corr_win[corr_win < 0])) * dt)

    max_corr_idx = int(np.argmax(corr_win))
    max_corr = float(corr_win[max_corr_idx])
    tau_max_ms = float(lags_win[max_corr_idx] * 1000.0)

    return {
        "r_zero_lag": r_zero_lag,
        "rmse": rmse,
        "p_area": p_area,
        "n_area": n_area,
        "max_corr": max_corr,
        "tau_max_ms": tau_max_ms,
        "corr_curve": corr,
        "lags": lags,
    }


def extract_single_cycle_morphology(cycle, fs):
    """Extract onset-to-onset morphological features for one PPG cardiac cycle."""
    n_samples = len(cycle)
    cyc_dur = (n_samples - 1) / fs
    if n_samples < 5 or cyc_dur < 0.38 or cyc_dur > 1.60:
        return None

    y_start = float(cycle[0])
    y_end = float(cycle[-1])
    y_min = float(np.min(cycle))
    y_max_global = float(np.max(cycle))
    ptp_global = y_max_global - y_min
    if ptp_global <= 1e-8:
        return None

    cand_peaks, _ = signal.find_peaks(cycle, prominence=0.12 * ptp_global)
    sys_limit = max(2, int(min(0.36, 0.48 * cyc_dur) * fs))
    sys_cands = [
        int(p)
        for p in cand_peaks
        if 1 <= p <= sys_limit and (cycle[p] - y_min) >= 0.65 * ptp_global
    ]
    p_idx = max(sys_cands, key=lambda idx: cycle[idx]) if sys_cands else int(np.argmax(cycle))
    if p_idx <= 0 or p_idx >= n_samples - 1:
        return None

    y_max = float(cycle[p_idx])
    amp = y_max - y_min
    if amp <= 1e-8:
        return None

    rt = p_idx / fs
    ft = (n_samples - 1 - p_idx) / fs
    rt_ft_ratio = (rt / ft) if ft > 0 else np.nan
    ft_rt_ratio = (ft / rt) if rt > 0 else np.nan

    th50 = y_min + 0.5 * amp
    rise_indices = np.where(cycle[: p_idx + 1] >= th50)[0]
    t_rise50 = (float(rise_indices[0]) / fs) if len(rise_indices) > 0 else 0.0

    fall_indices = np.where(cycle[p_idx:] <= th50)[0]
    t_fall50 = (
        (float(p_idx + fall_indices[0]) / fs)
        if len(fall_indices) > 0
        else (float(n_samples - 1) / fs)
    )
    hpw = max(0.0, t_fall50 - t_rise50)
    time_to_50_falling = t_fall50

    y_base = cycle - y_min
    auc_total = float(integrate.trapezoid(y_base, dx=1.0 / fs))
    auc_sys = float(integrate.trapezoid(y_base[: p_idx + 1], dx=1.0 / fs))
    auc_dia = float(integrate.trapezoid(y_base[p_idx:], dx=1.0 / fs))
    auc_ratio = (auc_sys / auc_dia) if auc_dia > 1e-8 else np.nan

    upslope = (y_max - y_start) / rt if rt > 0 else np.nan
    downslope = (y_max - y_end) / ft if ft > 0 else np.nan
    slope_ratio = (
        abs(upslope / downslope)
        if (not np.isnan(upslope) and not np.isnan(downslope) and abs(downslope) > 1e-8)
        else np.nan
    )

    fall_seg = cycle[p_idx:]
    end_datum_line = np.linspace(y_max, y_end, len(fall_seg))
    med_end_datum_diff = float(np.median(fall_seg - end_datum_line))

    post_peaks, _ = signal.find_peaks(
        cycle[p_idx:],
        distance=max(1, int(fs * 0.08)),
        prominence=0.02 * amp,
    )
    d_amp, n_amp = np.nan, np.nan
    d_idx, n_idx = None, None
    if len(post_peaks) > 0:
        d_idx = int(post_peaks[0] + p_idx)
        d_amp = float(cycle[d_idx])
        notch_sub = int(np.argmin(cycle[p_idx : d_idx + 1]))
        n_idx = notch_sub + p_idx
        n_amp = float(cycle[n_idx])

    d_height = (d_amp - y_min) if not np.isnan(d_amp) else np.nan
    amp_ratio = (amp / d_height) if (not np.isnan(d_height) and d_height > 1e-6) else np.nan
    time_ratio = (p_idx / (n_samples - 1 - p_idx)) if (n_samples - 1 - p_idx) > 0 else np.nan

    return {
        "amp": amp,
        "rt": rt,
        "ft": ft,
        "rt_ft_ratio": rt_ft_ratio,
        "ft_rt_ratio": ft_rt_ratio,
        "hpw": hpw,
        "time_to_50_falling": time_to_50_falling,
        "auc_total": auc_total,
        "auc_sys": auc_sys,
        "auc_dia": auc_dia,
        "auc_ratio": auc_ratio,
        "upslope": upslope,
        "downslope": downslope,
        "slope_ratio": slope_ratio,
        "datum_diff": med_end_datum_diff,
        "d_amp": d_amp,
        "n_amp": n_amp,
        "d_idx": d_idx,
        "n_idx": n_idx,
        "amp_ratio": amp_ratio,
        "time_ratio": time_ratio,
        "p_idx": p_idx,
        "n_samples": n_samples,
    }


def extract_cycles_for_channel(sig_ac: np.ndarray, fs: float) -> tuple[np.ndarray, list[dict]]:
    """Segment cardiac cycles (onset-to-onset) and extract morphology for one AC channel."""
    std_v = float(np.std(sig_ac))
    min_dist = max(1, int(fs * 0.42))
    onsets, _ = signal.find_peaks(-sig_ac, distance=min_dist, prominence=0.35 * std_v)

    cycles = []
    for i in range(len(onsets) - 1):
        st, en = int(onsets[i]), int(onsets[i + 1])
        seg = sig_ac[st:en]
        morph = extract_single_cycle_morphology(seg, fs)
        if morph is None:
            continue
        morph["start"] = st
        morph["end"] = en
        morph["peak_global"] = st + morph["p_idx"]
        morph["peak_t"] = (st + morph["p_idx"]) / fs
        cycles.append(morph)

    return onsets, cycles


def estimate_spo2_maxim(red_raw, ir_raw, red_ac, ir_ac, input_is_inverted: bool, has_valid_dc: bool) -> float:
    """Uncalibrated SpO2 index via Maxim polynomial (-45.060 R^2 + 30.354 R + 94.845) using AC_rms."""
    if not has_valid_dc:
        return np.nan
    dc_red = (ADC_MAX_18BIT - float(np.mean(red_raw))) if input_is_inverted else float(np.mean(red_raw))
    dc_ir = (ADC_MAX_18BIT - float(np.mean(ir_raw))) if input_is_inverted else float(np.mean(ir_raw))
    if dc_red < 10000.0 or dc_ir < 10000.0:
        return np.nan
    ac_red = float(np.std(red_ac))
    ac_ir = float(np.std(ir_ac))
    if ac_ir <= 1e-6:
        return np.nan
    r_val = (ac_red / dc_red) / (ac_ir / dc_ir)
    if not (0.05 <= r_val <= 2.5):
        return np.nan
    return float(np.clip(-45.060 * (r_val ** 2) + 30.354 * r_val + 94.845, 50.0, 100.0))


def pick_default_input_csv(base_dir: str) -> tuple[str, float | None]:
    """Select the most recent synchronized recording from recordings/ (with legacy fallbacks)."""
    rec_candidates = [
        os.path.abspath(os.path.join(base_dir, "..", "recordings")),
        os.path.abspath(os.path.join(base_dir, "recordings")),
        os.path.abspath(os.path.join(base_dir, "..", "4. Theo dõi liên tục", "recordings")),
    ]
    for rec_dir in rec_candidates:
        if os.path.isdir(rec_dir):
            rec_csvs = sorted(
                [os.path.join(rec_dir, f) for f in os.listdir(rec_dir) if f.lower().endswith(".csv")],
                reverse=True,
            )
            if rec_csvs:
                return rec_csvs[0], None

    human_dir = os.path.abspath(os.path.join(base_dir, "..", "5. Thu người"))
    if os.path.isdir(human_dir):
        human_csvs = sorted(
            [os.path.join(human_dir, f) for f in os.listdir(human_dir) if f.lower().endswith(".csv")],
            reverse=True,
        )
        if human_csvs:
            return human_csvs[0], 30.0

    legacy_file = os.path.abspath(os.path.join(base_dir, "..", "2. Xử lí dữ liệu", "2 tay", "ppg_4_channels_cleaned.csv"))
    return legacy_file, 20.0


def extract_all_20s_ppg_features(
    file_path=None,
    duration_sec=None,
    polarity="auto",
    ir_left="ir1",
    red_left="red1",
    ir_right="ir2",
    red_right="red2",
    output_dir=None,
    show_plots=True,
    save_plots=True,
):
    """
    Full offline feature extraction workflow: load CSV -> detect polarity & DC ->
    0.5-15 Hz zero-phase filtering -> SQI -> bilateral cycle pairing -> export CSVs & 6-panel figure.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if file_path is None:
        file_path, auto_dur = pick_default_input_csv(base_dir)
        if duration_sec is None:
            duration_sec = auto_dur
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input CSV not found: {file_path}")

    if output_dir is None:
        output_dir = os.path.join(base_dir, "offline_outputs")
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(file_path)
    n_samples = len(df)
    required_cols = [red_left, ir_left, red_right, ir_right]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Missing column '{col}'. Found: {list(df.columns)}")

    if "t_sync_s" in df.columns and n_samples >= 2:
        t_col = df["t_sync_s"].to_numpy(dtype=float)
        actual_dur = float(t_col[-1] - t_col[0])
        duration_sec = actual_dur if actual_dur > 0 else (duration_sec or 20.0)
        fs = (n_samples - 1) / duration_sec
    else:
        if duration_sec is None:
            duration_sec = 30.0 if "_30s_" in os.path.basename(file_path).lower() else 20.0
        fs = n_samples / float(duration_sec)

    auto_inv, has_valid_dc = detect_signal_polarity(df, ir_left, fs, file_path)
    if polarity == "raw":
        input_is_inverted = False
    elif polarity == "inverted":
        input_is_inverted = True
    else:
        input_is_inverted = auto_inv

    sign_flip = 1.0 if input_is_inverted else -1.0

    print("=" * 80)
    print(" OFFLINE BILATERAL PPG FEATURE EXTRACTION (0.5-15.0 Hz ZERO-PHASE)")
    print(f" Input File : {file_path}")
    print(f" Samples/Fs : {n_samples} samples | {duration_sec:.2f} s | fs = {fs:.2f} Hz")
    print(
        f" Polarity   : {'Inverted (systolic peak up)' if input_is_inverted else 'Raw uninverted (flipped after bandpass)'}"
        f" | Optical DC valid: {'Yes' if has_valid_dc else 'NO (SpO2 = NaN)'}"
    )
    print("=" * 80)

    highcut_ac = min(15.0, 0.45 * fs)
    sig_ac = {
        "L_IR": sign_flip * butter_bandpass_filter(df[ir_left].to_numpy(dtype=float), 0.5, highcut_ac, fs),
        "L_Red": sign_flip * butter_bandpass_filter(df[red_left].to_numpy(dtype=float), 0.5, highcut_ac, fs),
        "R_IR": sign_flip * butter_bandpass_filter(df[ir_right].to_numpy(dtype=float), 0.5, highcut_ac, fs),
        "R_Red": sign_flip * butter_bandpass_filter(df[red_right].to_numpy(dtype=float), 0.5, highcut_ac, fs),
    }

    def _true_raw(col_name: str) -> np.ndarray:
        vals = df[col_name].to_numpy(dtype=float)
        return (ADC_MAX_18BIT - vals) if (input_is_inverted and has_valid_dc) else vals

    sig_dc = {
        "L_IR": butter_lowpass_filter(_true_raw(ir_left), 0.5, fs),
        "L_Red": butter_lowpass_filter(_true_raw(red_left), 0.5, fs),
        "R_IR": butter_lowpass_filter(_true_raw(ir_right), 0.5, fs),
        "R_Red": butter_lowpass_filter(_true_raw(red_right), 0.5, fs),
    }
    dc_means = {k: (float(np.mean(v)) if has_valid_dc else np.nan) for k, v in sig_dc.items()}

    sqi_report = {k: compute_sqi_metrics(sig_ac[k], fs, win_sec=2.0, step_sec=1.0) for k in ["L_IR", "R_IR", "L_Red", "R_Red"]}

    onsets_l, cycles_l = extract_cycles_for_channel(sig_ac["L_IR"], fs)
    onsets_r, cycles_r = extract_cycles_for_channel(sig_ac["R_IR"], fs)

    peaks_l = np.array([c["peak_global"] for c in cycles_l], dtype=int)
    peaks_r = np.array([c["peak_global"] for c in cycles_r], dtype=int)

    matched_pairs: list[tuple[dict, dict]] = []
    used_r: set[int] = set()
    if cycles_l and cycles_r:
        t_r_arr = np.array([c["peak_t"] for c in cycles_r], dtype=float)
        for cl in cycles_l:
            diffs = t_r_arr - cl["peak_t"]
            best_j = int(np.argmin(np.abs(diffs)))
            if best_j not in used_r and abs(diffs[best_j]) < 0.15:
                used_r.add(best_j)
                matched_pairs.append((cl, cycles_r[best_j]))

    n_cycles = len(matched_pairs)
    print(f" Independent cycles: Left = {len(cycles_l)}, Right = {len(cycles_r)} -> Matched pairs = {n_cycles}")

    if n_cycles == 0:
        raise RuntimeError("No valid matched bilateral cycles found.")

    cycle_records = []
    phi_vectors = []

    for idx_pair, (m_l, m_r) in enumerate(matched_pairs, start=1):
        c_l = sig_ac["L_IR"][m_l["start"] : m_l["end"]]
        c_r = sig_ac["R_IR"][m_r["start"] : m_r["end"]]

        peak_latency_ms = (m_r["peak_t"] - m_l["peak_t"]) * 1000.0
        delta_rt_ms = abs(m_r["rt"] - m_l["rt"]) * 1000.0
        delta_ft_ms = abs(m_r["ft"] - m_l["ft"]) * 1000.0
        delta_hpw_ms = abs(m_r["hpw"] - m_l["hpw"]) * 1000.0
        delta_auc = abs(m_r["auc_total"] - m_l["auc_total"])

        ppga_l_r = (m_l["amp"] / m_r["amp"]) if m_r["amp"] > 1e-8 else np.nan
        ppga_r_l = (m_r["amp"] / m_l["amp"]) if m_l["amp"] > 1e-8 else np.nan

        t_norm = np.linspace(0, 1, 100)
        c_l_norm = (c_l - np.min(c_l)) / max(1e-6, np.ptp(c_l))
        c_r_norm = (c_r - np.min(c_r)) / max(1e-6, np.ptp(c_r))
        c_l_interp = np.interp(t_norm, np.linspace(0, 1, len(c_l)), c_l_norm)
        c_r_interp = np.interp(t_norm, np.linspace(0, 1, len(c_r)), c_r_norm)
        phi = np.abs(c_r_interp - c_l_interp)
        phi_vectors.append(phi)

        cycle_records.append({
            "Cycle": idx_pair,
            "Start_Time_s": round(m_l["start"] / fs, 3),
            "End_Time_s": round(m_l["end"] / fs, 3),
            "Cycle_Duration_s": round((m_l["end"] - m_l["start"]) / fs, 3),
            "L_Systolic_Amp": round(m_l["amp"], 4),
            "L_Rise_Time_s": round(m_l["rt"], 4),
            "L_Decay_Time_s": round(m_l["ft"], 4),
            "L_Rise_Decay_Ratio": round(m_l["rt_ft_ratio"], 3),
            "L_Half_Peak_Width_s": round(m_l["hpw"], 4),
            "L_Time_50_Falling_s": round(m_l["time_to_50_falling"], 4),
            "L_AUC_Total": round(m_l["auc_total"], 4),
            "L_AUC_Sys": round(m_l["auc_sys"], 4),
            "L_AUC_Dia": round(m_l["auc_dia"], 4),
            "L_AUC_Ratio": round(m_l["auc_ratio"], 3) if not np.isnan(m_l["auc_ratio"]) else "",
            "L_Upslope": round(m_l["upslope"], 3),
            "L_Downslope": round(m_l["downslope"], 3),
            "L_Slope_Ratio": round(m_l["slope_ratio"], 3) if not np.isnan(m_l["slope_ratio"]) else "",
            "L_Med_End_Datum_Diff": round(m_l["datum_diff"], 4),
            "L_Amp_Ratio_Sys_Dia": round(m_l["amp_ratio"], 3) if not np.isnan(m_l["amp_ratio"]) else "",
            "R_Systolic_Amp": round(m_r["amp"], 4),
            "R_Rise_Time_s": round(m_r["rt"], 4),
            "R_Decay_Time_s": round(m_r["ft"], 4),
            "R_Rise_Decay_Ratio": round(m_r["rt_ft_ratio"], 3),
            "R_Half_Peak_Width_s": round(m_r["hpw"], 4),
            "R_Time_50_Falling_s": round(m_r["time_to_50_falling"], 4),
            "R_AUC_Total": round(m_r["auc_total"], 4),
            "R_AUC_Sys": round(m_r["auc_sys"], 4),
            "R_AUC_Dia": round(m_r["auc_dia"], 4),
            "R_AUC_Ratio": round(m_r["auc_ratio"], 3) if not np.isnan(m_r["auc_ratio"]) else "",
            "R_Upslope": round(m_r["upslope"], 3),
            "R_Downslope": round(m_r["downslope"], 3),
            "R_Slope_Ratio": round(m_r["slope_ratio"], 3) if not np.isnan(m_r["slope_ratio"]) else "",
            "R_Med_End_Datum_Diff": round(m_r["datum_diff"], 4),
            "R_Amp_Ratio_Sys_Dia": round(m_r["amp_ratio"], 3) if not np.isnan(m_r["amp_ratio"]) else "",
            "Peak_Latency_ms": round(peak_latency_ms, 2),
            "Delta_RT_ms": round(delta_rt_ms, 2),
            "Delta_FT_ms": round(delta_ft_ms, 2),
            "Delta_HPW_ms": round(delta_hpw_ms, 2),
            "Delta_AUC": round(delta_auc, 4),
            "PPGA_L_over_R": round(ppga_l_r, 3),
            "PPGA_R_over_L": round(ppga_r_l, 3),
            "Phi_Mean_Diff": round(float(np.mean(phi)), 4),
            "Phi_Max_Diff": round(float(np.max(phi)), 4),
        })

    df_cycles = pd.DataFrame(cycle_records)

    xcorr_ir = compute_cross_correlation_features(sig_ac["L_IR"], sig_ac["R_IR"], fs, area_lag_window_sec=0.5)
    xcorr_red = compute_cross_correlation_features(sig_ac["L_Red"], sig_ac["R_Red"], fs, area_lag_window_sec=0.5)
    autocorr_l = compute_cross_correlation_features(sig_ac["L_IR"], sig_ac["L_IR"], fs, area_lag_window_sec=0.5)
    autocorr_r = compute_cross_correlation_features(sig_ac["R_IR"], sig_ac["R_IR"], fs, area_lag_window_sec=0.5)

    phi_profile = np.mean(np.array(phi_vectors), axis=0) if phi_vectors else np.zeros(100)

    ssi_l_ms = np.diff(peaks_l) / fs * 1000.0
    ssi_r_ms = np.diff(peaks_r) / fs * 1000.0
    ssi_l_ms = ssi_l_ms[(ssi_l_ms >= 350.0) & (ssi_l_ms <= 1800.0)]
    ssi_r_ms = ssi_r_ms[(ssi_r_ms >= 350.0) & (ssi_r_ms <= 1800.0)]

    mean_hr_l = (60000.0 / float(np.mean(ssi_l_ms))) if len(ssi_l_ms) > 0 else np.nan
    mean_hr_r = (60000.0 / float(np.mean(ssi_r_ms))) if len(ssi_r_ms) > 0 else np.nan
    sdnn_l = float(np.std(ssi_l_ms, ddof=1)) if len(ssi_l_ms) > 1 else 0.0
    sdnn_r = float(np.std(ssi_r_ms, ddof=1)) if len(ssi_r_ms) > 1 else 0.0
    rmssd_l = float(np.sqrt(np.mean(np.diff(ssi_l_ms) ** 2))) if len(ssi_l_ms) > 1 else 0.0
    rmssd_r = float(np.sqrt(np.mean(np.diff(ssi_r_ms) ** 2))) if len(ssi_r_ms) > 1 else 0.0

    spo2_l = estimate_spo2_maxim(
        df[red_left].to_numpy(dtype=float),
        df[ir_left].to_numpy(dtype=float),
        sig_ac["L_Red"],
        sig_ac["L_IR"],
        input_is_inverted=input_is_inverted,
        has_valid_dc=has_valid_dc,
    )
    spo2_r = estimate_spo2_maxim(
        df[red_right].to_numpy(dtype=float),
        df[ir_right].to_numpy(dtype=float),
        sig_ac["R_Red"],
        sig_ac["R_IR"],
        input_is_inverted=input_is_inverted,
        has_valid_dc=has_valid_dc,
    )

    mid_idx = n_samples // 2
    w1_l_norm = stats.zscore(sig_ac["L_IR"][:mid_idx])
    w1_r_norm = stats.zscore(sig_ac["R_IR"][:mid_idx])
    w1_corr = float(np.corrcoef(w1_l_norm, w1_r_norm)[0, 1])
    w1_rmse = float(np.sqrt(np.mean((w1_l_norm - w1_r_norm) ** 2)))

    w2_l_norm = stats.zscore(sig_ac["L_IR"][mid_idx:])
    w2_r_norm = stats.zscore(sig_ac["R_IR"][mid_idx:])
    w2_corr = float(np.corrcoef(w2_l_norm, w2_r_norm)[0, 1])
    w2_rmse = float(np.sqrt(np.mean((w2_l_norm - w2_r_norm) ** 2)))

    seg_25_len = int(2.5 * fs)
    rmse_25_list = []
    for s_idx in range(0, n_samples - seg_25_len + 1, seg_25_len):
        s_l = stats.zscore(sig_ac["L_IR"][s_idx : s_idx + seg_25_len])
        s_r = stats.zscore(sig_ac["R_IR"][s_idx : s_idx + seg_25_len])
        rmse_25_list.append(float(np.sqrt(np.mean((s_l - s_r) ** 2))))
    mean_rmse_25s = float(np.mean(rmse_25_list)) if rmse_25_list else w1_rmse

    bd_hr = abs(mean_hr_l - mean_hr_r) if (not np.isnan(mean_hr_l) and not np.isnan(mean_hr_r)) else np.nan
    bd_amp = abs(float(df_cycles["L_Systolic_Amp"].mean()) - float(df_cycles["R_Systolic_Amp"].mean()))
    bd_auc = abs(float(df_cycles["L_AUC_Total"].mean()) - float(df_cycles["R_AUC_Total"].mean()))
    bd_rt = abs(float(df_cycles["L_Rise_Time_s"].mean()) - float(df_cycles["R_Rise_Time_s"].mean())) * 1000.0
    bd_spo2 = abs(spo2_l - spo2_r) if (not np.isnan(spo2_l) and not np.isnan(spo2_r)) else np.nan

    def _r(val, digits=4):
        return round(float(val), digits) if (val is not None and not np.isnan(val)) else np.nan

    summary_features = {
        "Source_File": os.path.basename(file_path),
        "Signal_Duration_s": _r(duration_sec, 2),
        "Sampling_Frequency_Hz": _r(fs, 2),
        "Total_Cycles_Matched": n_cycles,
        "Has_Valid_DC": has_valid_dc,
        "Bilateral_Peak_Latency_Mean_ms": _r(df_cycles["Peak_Latency_ms"].mean(), 2),
        "Bilateral_Peak_Latency_Median_ms": _r(df_cycles["Peak_Latency_ms"].median(), 2),
        "Bilateral_Peak_Latency_Std_ms": _r(df_cycles["Peak_Latency_ms"].std(), 2),
        "Delta_RT_Mean_ms": _r(df_cycles["Delta_RT_ms"].mean(), 2),
        "Delta_FT_Mean_ms": _r(df_cycles["Delta_FT_ms"].mean(), 2),
        "Zero_Lag_CrossCorr_IR": _r(xcorr_ir["r_zero_lag"], 4),
        "RMSE_Cross_IR": _r(xcorr_ir["rmse"], 4),
        "Max_CrossCorr_IR": _r(xcorr_ir["max_corr"], 4),
        "Lag_at_Max_CrossCorr_IR_ms": _r(xcorr_ir["tau_max_ms"], 2),
        "CrossCorr_P_Area_IR_05s": _r(xcorr_ir["p_area"], 4),
        "CrossCorr_N_Area_IR_05s": _r(xcorr_ir["n_area"], 4),
        "Zero_Lag_CrossCorr_Red": _r(xcorr_red["r_zero_lag"], 4),
        "RMSE_Cross_Red": _r(xcorr_red["rmse"], 4),
        "Autocorr_P_Area_L_05s": _r(autocorr_l["p_area"], 4),
        "Autocorr_N_Area_L_05s": _r(autocorr_l["n_area"], 4),
        "Autocorr_P_Area_R_05s": _r(autocorr_r["p_area"], 4),
        "Autocorr_N_Area_R_05s": _r(autocorr_r["n_area"], 4),
        "PPGA_L_over_R_Mean": _r(df_cycles["PPGA_L_over_R"].mean(), 3),
        "PPGA_R_over_L_Mean": _r(df_cycles["PPGA_R_over_L"].mean(), 3),
        "Phi_Vector_Mean_Deform": _r(np.mean(phi_profile), 4),
        "Phi_Vector_Max_Deform": _r(np.max(phi_profile), 4),
        "L_Systolic_Amp_Mean": _r(df_cycles["L_Systolic_Amp"].mean(), 4),
        "L_Systolic_Amp_Std": _r(df_cycles["L_Systolic_Amp"].std(), 4),
        "R_Systolic_Amp_Mean": _r(df_cycles["R_Systolic_Amp"].mean(), 4),
        "R_Systolic_Amp_Std": _r(df_cycles["R_Systolic_Amp"].std(), 4),
        "L_Rise_Time_Mean_s": _r(df_cycles["L_Rise_Time_s"].mean(), 4),
        "R_Rise_Time_Mean_s": _r(df_cycles["R_Rise_Time_s"].mean(), 4),
        "L_Decay_Time_Mean_s": _r(df_cycles["L_Decay_Time_s"].mean(), 4),
        "R_Decay_Time_Mean_s": _r(df_cycles["R_Decay_Time_s"].mean(), 4),
        "L_Half_Peak_Width_Mean_s": _r(df_cycles["L_Half_Peak_Width_s"].mean(), 4),
        "R_Half_Peak_Width_Mean_s": _r(df_cycles["R_Half_Peak_Width_s"].mean(), 4),
        "L_Time_50_Falling_Mean_s": _r(df_cycles["L_Time_50_Falling_s"].mean(), 4),
        "R_Time_50_Falling_Mean_s": _r(df_cycles["R_Time_50_Falling_s"].mean(), 4),
        "L_AUC_Total_Mean": _r(df_cycles["L_AUC_Total"].mean(), 4),
        "R_AUC_Total_Mean": _r(df_cycles["R_AUC_Total"].mean(), 4),
        "L_Upslope_Mean": _r(df_cycles["L_Upslope"].mean(), 3),
        "R_Upslope_Mean": _r(df_cycles["R_Upslope"].mean(), 3),
        "L_Downslope_Mean": _r(df_cycles["L_Downslope"].mean(), 3),
        "R_Downslope_Mean": _r(df_cycles["R_Downslope"].mean(), 3),
        "L_Med_End_Datum_Diff_Mean": _r(df_cycles["L_Med_End_Datum_Diff"].mean(), 4),
        "R_Med_End_Datum_Diff_Mean": _r(df_cycles["R_Med_End_Datum_Diff"].mean(), 4),
        "L_IR_Skewness": _r(sqi_report["L_IR"]["overall_skewness"], 4),
        "R_IR_Skewness": _r(sqi_report["R_IR"]["overall_skewness"], 4),
        "L_IR_PSD_Ratio_pct": _r(sqi_report["L_IR"]["overall_psd_ratio"], 2),
        "R_IR_PSD_Ratio_pct": _r(sqi_report["R_IR"]["overall_psd_ratio"], 2),
        "L_IR_Subwin_PSD_Ratio_Mean_pct": _r(sqi_report["L_IR"]["subwin_psd_ratio_mean"], 2),
        "R_IR_Subwin_PSD_Ratio_Mean_pct": _r(sqi_report["R_IR"]["subwin_psd_ratio_mean"], 2),
        "L_Heart_Rate_BPM": _r(mean_hr_l, 2),
        "R_Heart_Rate_BPM": _r(mean_hr_r, 2),
        "L_HRV_SDNN_ms": _r(sdnn_l, 2),
        "R_HRV_SDNN_ms": _r(sdnn_r, 2),
        "L_HRV_RMSSD_ms": _r(rmssd_l, 2),
        "R_HRV_RMSSD_ms": _r(rmssd_r, 2),
        "L_DC_Component_IR": _r(dc_means["L_IR"], 2),
        "R_DC_Component_IR": _r(dc_means["R_IR"], 2),
        "L_DC_Component_Red": _r(dc_means["L_Red"], 2),
        "R_DC_Component_Red": _r(dc_means["R_Red"], 2),
        "L_Estimated_SpO2_pct": _r(spo2_l, 2),
        "R_Estimated_SpO2_pct": _r(spo2_r, 2),
        "Win1_CrossCorr": _r(w1_corr, 4),
        "Win1_RMSE": _r(w1_rmse, 4),
        "Win2_CrossCorr": _r(w2_corr, 4),
        "Win2_RMSE": _r(w2_rmse, 4),
        "Segments_2.5s_Mean_RMSE": _r(mean_rmse_25s, 4),
        "BD_Heart_Rate_BPM": _r(bd_hr, 2),
        "BD_Systolic_Amplitude": _r(bd_amp, 4),
        "BD_AUC_Total": _r(bd_auc, 4),
        "BD_Rise_Time_ms": _r(bd_rt, 2),
        "BD_Estimated_SpO2_pct": _r(bd_spo2, 2),
    }

    df_summary = pd.DataFrame([summary_features])

    cycles_csv_path = os.path.join(output_dir, "offline_features_per_cycle.csv")
    summary_csv_path = os.path.join(output_dir, "offline_features_summary.csv")
    df_cycles.to_csv(cycles_csv_path, index=False, encoding="utf-8-sig")
    df_summary.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    print(f"\n [1] Saved per-cycle features : {cycles_csv_path}")
    print(f" [2] Saved summary features   : {summary_csv_path}")

    spo2_str = (
        f"Left = {spo2_l:.1f}% | Right = {spo2_r:.1f}% | |dSpO2| = {bd_spo2:.1f}% (uncalibrated AC_rms)"
        if has_valid_dc and not np.isnan(spo2_l) and not np.isnan(spo2_r)
        else "N/A (input lacks optical DC)"
    )
    print("\n" + "=" * 80)
    print(f" - Heart Rate (HR)        : Left = {mean_hr_l:.2f} BPM | Right = {mean_hr_r:.2f} BPM | |dHR| = {bd_hr:.2f} BPM")
    print(f" - HRV (SDNN / RMSSD)     : Left = {sdnn_l:.1f}/{rmssd_l:.1f} ms | Right = {sdnn_r:.1f}/{rmssd_r:.1f} ms")
    print(f" - SpO2 Index (Maxim)     : {spo2_str}")
    print(f" - SQI (PSD Ratio)        : L_IR = {sqi_report['L_IR']['overall_psd_ratio']:.1f}% | R_IR = {sqi_report['R_IR']['overall_psd_ratio']:.1f}%")
    print(f" - Zero-lag CrossCorr (IR): r = {xcorr_ir['r_zero_lag']:.4f} | RMSE = {xcorr_ir['rmse']:.4f}")
    print(f" - P-area / N-area (+/-0.5s): P = {xcorr_ir['p_area']:.4f} | N = {xcorr_ir['n_area']:.4f}")
    print(f" - Peak Latency (R-L)     : Mean = {df_cycles['Peak_Latency_ms'].mean():.2f} +/- {df_cycles['Peak_Latency_ms'].std():.2f} ms (Median = {df_cycles['Peak_Latency_ms'].median():.2f} ms)")
    print(f" - PPGA (L/R)             : {df_cycles['PPGA_L_over_R'].mean():.3f}")
    print("=" * 80)

    fig = plt.figure(figsize=(16, 12))
    t_full = np.arange(n_samples) / fs
    split_t = duration_sec / 2.0

    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(t_full, sig_ac["L_IR"], label="Left Hand (IR1)", color="tab:blue", alpha=0.85, linewidth=1.2)
    ax1.plot(t_full, sig_ac["R_IR"], label="Right Hand (IR2)", color="tab:cyan", alpha=0.85, linestyle="--", linewidth=1.2)
    ax1.scatter(peaks_l / fs, sig_ac["L_IR"][peaks_l], color="red", s=25, label="L-Peaks", zorder=5)
    ax1.scatter(peaks_r / fs, sig_ac["R_IR"][peaks_r], color="darkorange", s=25, label="R-Peaks", zorder=5)
    ax1.axvline(split_t, color="gray", linestyle=":", label="Half Split")
    ax1.set_title("1. Bilateral IR PPG (0.5-15 Hz Zero-Phase) & Systolic Peaks", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("AC Amplitude")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = plt.subplot(3, 2, 2)
    ax2.plot(t_full, sig_ac["L_Red"], label="Left Hand (Red1)", color="tab:red", alpha=0.85, linewidth=1.2)
    ax2.plot(t_full, sig_ac["R_Red"], label="Right Hand (Red2)", color="tab:orange", alpha=0.85, linestyle="--", linewidth=1.2)
    ax2.axvline(split_t, color="gray", linestyle=":", label="Half Split")
    ax2.set_title("2. Bilateral Red PPG", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("AC Amplitude")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3 = plt.subplot(3, 2, 3)
    sample_idx = min(2, len(matched_pairs) - 1)
    m_ex = matched_pairs[sample_idx][0]
    cyc_ex = sig_ac["L_IR"][m_ex["start"] : m_ex["end"]]
    t_ex = np.arange(len(cyc_ex)) / fs
    p_ex = m_ex["p_idx"]
    y_min_ex = float(np.min(cyc_ex))
    y_max_ex = float(cyc_ex[p_ex])
    th50_ex = y_min_ex + 0.5 * (y_max_ex - y_min_ex)

    ax3.plot(t_ex, cyc_ex, color="purple", label="PPG Cycle", linewidth=2)
    ax3.fill_between(t_ex[: p_ex + 1], y_min_ex, cyc_ex[: p_ex + 1], color="lightcoral", alpha=0.4, label="Systolic AUC")
    ax3.fill_between(t_ex[p_ex:], y_min_ex, cyc_ex[p_ex:], color="lightblue", alpha=0.4, label="Diastolic AUC")
    ax3.axhline(th50_ex, color="green", linestyle="--", alpha=0.7, label="50% Level (HPW)")
    end_datum = np.linspace(y_max_ex, float(cyc_ex[-1]), len(cyc_ex) - p_ex)
    ax3.plot(t_ex[p_ex:], end_datum, color="darkgreen", linestyle=":", linewidth=1.8, label="End Datum Line")
    ax3.set_title(f"3. Cycle {sample_idx + 1} Morphology (HPW, AUC, End Datum)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Cycle Time (s)")
    ax3.set_ylabel("AC Amplitude")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.3)

    ax4 = plt.subplot(3, 2, 4)
    lags_sec = xcorr_ir["lags"]
    corr_vals = xcorr_ir["corr_curve"]
    mask_lag = (lags_sec >= -0.5) & (lags_sec <= 0.5)
    ax4.plot(lags_sec[mask_lag], corr_vals[mask_lag], color="teal", linewidth=1.6, label="Cross-Corr r(tau)")
    ax4.fill_between(lags_sec[mask_lag], 0, corr_vals[mask_lag], where=(corr_vals[mask_lag] > 0), color="mediumseagreen", alpha=0.4, label=f"P-area(+/-0.5s) = {xcorr_ir['p_area']:.3f}")
    ax4.fill_between(lags_sec[mask_lag], 0, corr_vals[mask_lag], where=(corr_vals[mask_lag] < 0), color="crimson", alpha=0.4, label=f"N-area(+/-0.5s) = {xcorr_ir['n_area']:.3f}")
    ax4.axvline(0, color="black", linestyle="--", alpha=0.6, label=f"Zero-lag r = {xcorr_ir['r_zero_lag']:.3f}")
    ax4.set_title("4. Bilateral Cross-Correlation & P-area / N-area (+/-0.5 s)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Lag tau (s)")
    ax4.set_ylabel("Correlation Coefficient")
    ax4.legend(loc="upper right", fontsize=8)
    ax4.grid(True, alpha=0.3)

    ax5 = plt.subplot(3, 2, 5)
    t_pct = np.linspace(0, 100, len(phi_profile))
    ax5.plot(t_pct, phi_profile, color="navy", linewidth=2, label="Difference Profile Phi(t)")
    ax5.fill_between(t_pct, 0, phi_profile, color="royalblue", alpha=0.25)
    ax5.set_title("5. Contralateral Difference Profile Phi(t) = |x_R - x_L|", fontsize=11, fontweight="bold")
    ax5.set_xlabel("Cycle Progress (%)")
    ax5.set_ylabel("Normalized Difference")
    ax5.legend(loc="upper right", fontsize=8)
    ax5.grid(True, alpha=0.3)

    ax6 = plt.subplot(3, 2, 6)
    cycles_axis = df_cycles["Cycle"]
    ax6.plot(cycles_axis, df_cycles["Peak_Latency_ms"], marker="o", color="purple", label="Peak Latency R-L (ms)", linewidth=1.5)
    ax6.axhline(df_cycles["Peak_Latency_ms"].median(), color="purple", linestyle="--", alpha=0.7, label=f"Median = {df_cycles['Peak_Latency_ms'].median():.1f} ms")
    ax6.set_ylabel("Peak Latency R-L (ms)", color="purple")
    ax6.tick_params(axis="y", labelcolor="purple")
    ax6.set_xlabel("Matched Cardiac Cycle")

    ax6_twin = ax6.twinx()
    ax6_twin.plot(cycles_axis, df_cycles["PPGA_L_over_R"], marker="s", color="darkgreen", linestyle=":", label="PPGA (L/R)", linewidth=1.5)
    ax6_twin.set_ylabel("PPGA Ratio (L/R)", color="darkgreen")
    ax6_twin.tick_params(axis="y", labelcolor="darkgreen")
    ax6.set_title("6. Beat-to-Beat Peak Latency & Amplitude Ratio", fontsize=11, fontweight="bold")
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_plots:
        fig_path = os.path.join(output_dir, "offline_features_summary.png")
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        print(f" [3] Saved summary figure     : {fig_path}")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    return df_cycles, df_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Comprehensive offline feature extraction for bilateral PPG CSVs.")
    parser.add_argument("--file", type=str, default=None, help="Path to 4-channel PPG CSV file.")
    parser.add_argument("--duration", type=float, default=None, help="Duration in seconds (only if CSV lacks t_sync_s).")
    parser.add_argument("--polarity", choices=["auto", "raw", "inverted"], default="auto", help="Input signal polarity.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for CSVs and figure.")
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive plot window.")
    parser.add_argument("--no-save-plots", action="store_true", help="Skip saving summary PNG figure.")
    args = parser.parse_args()

    extract_all_20s_ppg_features(
        file_path=args.file,
        duration_sec=args.duration,
        polarity=args.polarity,
        output_dir=args.out_dir,
        show_plots=not args.no_show,
        save_plots=not args.no_save_plots,
    )
