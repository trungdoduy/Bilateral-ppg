"""
Lightweight per-cycle bilateral PPG feature and peak-latency extractor.

Renamed from `Trích xuất 2 tay.py`; imports shared DSP helpers from
`extract_offline_features.py` with identical Stage 1 algorithms.

Usage:
    python extract_bilateral_cycles.py --file ../recordings/0_5_0_0_0_0_60s_20261205_221445.csv --no-show
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from extract_offline_features import (  # noqa: E402
    butter_bandpass_filter,
    detect_signal_polarity,
    extract_cycles_for_channel,
    pick_default_input_csv,
)


def process_dual_arm_with_latency(
    file_path: str,
    duration_sec: float | None = None,
    polarity: str = "auto",
    output_dir: str | None = None,
    show_plots: bool = True,
) -> pd.DataFrame | None:
    df = pd.read_csv(file_path)
    n_samples = len(df)
    if "t_sync_s" in df.columns and n_samples >= 2:
        actual_dur = float(df["t_sync_s"].iloc[-1] - df["t_sync_s"].iloc[0])
        duration_sec = actual_dur if actual_dur > 0 else (duration_sec or 20.0)
        fs = (n_samples - 1) / duration_sec
    else:
        if duration_sec is None:
            duration_sec = 30.0 if "_30s_" in os.path.basename(file_path).lower() else 20.0
        fs = n_samples / float(duration_sec)

    print(f"--- File: {os.path.basename(file_path)} | fs = {fs:.2f} Hz ---")
    if fs < 30.0:
        print("STOP: Sampling frequency < 30 Hz is insufficient for waveform morphology analysis.")
        return None

    auto_inv, _ = detect_signal_polarity(df, "ir1", fs, file_path)
    input_is_inverted = (
        False if polarity == "raw" else (True if polarity == "inverted" else auto_inv)
    )
    sign_flip = 1.0 if input_is_inverted else -1.0

    sig = {
        "L_IR": sign_flip * butter_bandpass_filter(df["ir1"].to_numpy(dtype=float), 0.5, 8.0, fs),
        "L_Red": sign_flip * butter_bandpass_filter(df["red1"].to_numpy(dtype=float), 0.5, 8.0, fs),
        "R_IR": sign_flip * butter_bandpass_filter(df["ir2"].to_numpy(dtype=float), 0.5, 8.0, fs),
        "R_Red": sign_flip * butter_bandpass_filter(df["red2"].to_numpy(dtype=float), 0.5, 8.0, fs),
    }

    _, cycles_l = extract_cycles_for_channel(sig["L_IR"], fs)
    _, cycles_r = extract_cycles_for_channel(sig["R_IR"], fs)

    matched = []
    used_r: set[int] = set()
    if cycles_l and cycles_r:
        t_r_arr = np.array([c["peak_t"] for c in cycles_r], dtype=float)
        for cl in cycles_l:
            diffs = t_r_arr - cl["peak_t"]
            best_j = int(np.argmin(np.abs(diffs)))
            if best_j not in used_r and abs(diffs[best_j]) < 0.15:
                used_r.add(best_j)
                matched.append((cl, cycles_r[best_j]))

    cycle_results = []
    mark_l, mark_r = [], []
    for idx, (m_l, m_r) in enumerate(matched, start=1):
        mark_l.append(m_l["peak_global"])
        mark_r.append(m_r["peak_global"])
        latency_ms = (m_r["peak_t"] - m_l["peak_t"]) * 1000.0
        cycle_results.append({
            "Cycle": idx,
            "Left_Systolic_Amp": round(m_l["amp"], 3),
            "Left_Systolic_Width_s": round(m_l["rt"], 3),
            "Left_Amp_Ratio": round(m_l["amp_ratio"], 2) if not np.isnan(m_l["amp_ratio"]) else "",
            "Left_Time_Ratio": round(m_l["time_ratio"], 2) if not np.isnan(m_l["time_ratio"]) else "",
            "Right_Systolic_Amp": round(m_r["amp"], 3),
            "Right_Systolic_Width_s": round(m_r["rt"], 3),
            "Right_Amp_Ratio": round(m_r["amp_ratio"], 2) if not np.isnan(m_r["amp_ratio"]) else "",
            "Right_Time_Ratio": round(m_r["time_ratio"], 2) if not np.isnan(m_r["time_ratio"]) else "",
            "Peak_Latency_R-L_ms": round(latency_ms, 2),
        })

    if output_dir is None:
        output_dir = os.path.join(CURRENT_DIR, "offline_outputs")
    os.makedirs(output_dir, exist_ok=True)

    df_report = pd.DataFrame(cycle_results)
    report_file = os.path.join(output_dir, "bilateral_cycles_report.csv")
    df_report.to_csv(report_file, index=False, encoding="utf-8-sig")
    print(f"--- Saved bilateral cycle report ({len(df_report)} matched cycles) to: {report_file} ---")

    if show_plots:
        plt.figure(figsize=(14, 9))
        t = np.arange(n_samples) / fs

        plt.subplot(2, 1, 1)
        plt.plot(t, sig["L_IR"], label="Left Hand (IR1)", color="blue", alpha=0.7)
        plt.plot(t, sig["R_IR"], label="Right Hand (IR2)", color="cyan", alpha=0.7, linestyle="--")
        plt.scatter(t[mark_l], sig["L_IR"][mark_l], color="blue", s=28, label="L-Peaks")
        plt.scatter(t[mark_r], sig["R_IR"][mark_r], color="darkcyan", s=28, label="R-Peaks")
        plt.title("Bilateral IR Waveforms & Matched Systolic Peaks")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 1, 2)
        plt.plot(t, sig["L_Red"], label="Left Hand (Red1)", color="red", alpha=0.7)
        plt.plot(t, sig["R_Red"], label="Right Hand (Red2)", color="orange", alpha=0.7, linestyle="--")
        plt.title("Bilateral Red Waveforms")
        plt.xlabel("Time (s)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    return df_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract paired bilateral PPG cycle features and peak latency.")
    parser.add_argument("--file", type=str, default=None, help="Path to 4-channel PPG CSV.")
    parser.add_argument("--duration", type=float, default=None, help="Duration in seconds (if CSV lacks t_sync_s).")
    parser.add_argument("--polarity", choices=["auto", "raw", "inverted"], default="auto")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for CSV report.")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    target_csv, auto_dur = (
        (args.file, args.duration) if args.file else pick_default_input_csv(CURRENT_DIR)
    )
    if os.path.exists(target_csv):
        process_dual_arm_with_latency(
            target_csv,
            duration_sec=args.duration if args.duration is not None else auto_dur,
            polarity=args.polarity,
            output_dir=args.out_dir,
            show_plots=not args.no_show,
        )
    else:
        print(f"File not found: {target_csv}")
