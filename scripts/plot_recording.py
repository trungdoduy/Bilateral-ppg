"""
Standalone viewer and basic feature summary for synchronized 100 Hz bilateral PPG
recordings in `recordings/` (plots filtered IR/Red AC waveforms and raw 18-bit ADC
channels, alongside metadata from `_meta.json`).

Usage:
    python plot_recording.py                       # Opens the most recent CSV in recordings/
    python plot_recording.py --file <path_to_csv>  # Opens a specific CSV recording
    python plot_recording.py --save-png --no-show  # Saves PNG without opening a GUI window
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if sys.platform.startswith("win"):
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
        if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _resolve_dirs() -> tuple[str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    web_candidates = [
        os.path.join(script_dir, "web_monitor"),
        os.path.abspath(os.path.join(script_dir, "..", "web_monitor")),
        script_dir,
        os.path.abspath(os.path.join(script_dir, "..", "..", "PP", "4. Theo dõi liên tục", "web_monitor")),
    ]
    web_dir = next((p for p in web_candidates if os.path.isfile(os.path.join(p, "ppg_core.py"))), None)
    if web_dir is None:
        raise FileNotFoundError(f"Could not locate web_monitor/ppg_core.py from {script_dir}")

    rec_candidates = [
        os.path.join(script_dir, "recordings"),
        os.path.abspath(os.path.join(script_dir, "..", "recordings")),
        os.path.abspath(os.path.join(script_dir, "..", "..", "PP", "4. Theo dõi liên tục", "recordings")),
    ]
    rec_dir = next((p for p in rec_candidates if os.path.isdir(p)), os.path.join(script_dir, "recordings"))
    return web_dir, rec_dir


WEB_MONITOR_DIR, RECORDINGS_DIR = _resolve_dirs()
if WEB_MONITOR_DIR not in sys.path:
    sys.path.insert(0, WEB_MONITOR_DIR)

from ppg_core import (  # noqa: E402
    butter_bandpass_zero_phase,
    compute_bilateral_features,
    compute_single_hand_features,
)


def find_latest_recording(rec_dir: str = RECORDINGS_DIR) -> str:
    if not os.path.isdir(rec_dir):
        raise FileNotFoundError(f"Recordings directory not found: {rec_dir}")
    csvs = [
        os.path.join(rec_dir, f)
        for f in os.listdir(rec_dir)
        if f.lower().endswith(".csv")
    ]
    if not csvs:
        raise FileNotFoundError(f"No CSV recordings found in: {rec_dir}")
    csvs.sort(key=os.path.getmtime, reverse=True)
    return csvs[0]


def view_recording(
    csv_path: str,
    show_plots: bool = True,
    save_png: bool = False,
    out_png: str | None = None,
) -> dict:
    df = pd.read_csv(csv_path)
    required = {"red1", "ir1", "red2", "ir2"}
    if not required.issubset(df.columns):
        raise KeyError(f"CSV is missing required columns {required}. Found: {list(df.columns)}")

    n = len(df)
    if "t_sync_s" in df.columns and n >= 2:
        t = df["t_sync_s"].to_numpy(dtype=float)
        dur = float(t[-1] - t[0])
        fs = (n - 1) / dur if dur > 0 else 100.0
    else:
        fs = 100.0
        t = np.arange(n, dtype=float) / fs
        dur = float(t[-1]) if n > 0 else 0.0

    meta_path = csv_path.replace(".csv", "_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)

    input_is_inverted = meta.get("polarity") == "inverted"
    sign_flip = 1.0 if input_is_inverted else -1.0

    r1 = df["red1"].to_numpy(dtype=float)
    i1 = df["ir1"].to_numpy(dtype=float)
    r2 = df["red2"].to_numpy(dtype=float)
    i2 = df["ir2"].to_numpy(dtype=float)

    # Zero-phase 0.5-8.0 Hz bandpass filter (unchanged Stage 1 pipeline) + systolic-up polarity
    ir1_ac = sign_flip * butter_bandpass_zero_phase(i1, 0.5, 8.0, fs)
    ir2_ac = sign_flip * butter_bandpass_zero_phase(i2, 0.5, 8.0, fs)
    red1_ac = sign_flip * butter_bandpass_zero_phase(r1, 0.5, 8.0, fs)
    red2_ac = sign_flip * butter_bandpass_zero_phase(r2, 0.5, 8.0, fs)

    feat_l = compute_single_hand_features(i1, r1, ir1_ac, red1_ac, fs, input_is_inverted=input_is_inverted)
    feat_r = compute_single_hand_features(i2, r2, ir2_ac, red2_ac, fs, input_is_inverted=input_is_inverted)
    feat_bi = compute_bilateral_features(ir1_ac, ir2_ac, feat_l, feat_r, fs)

    subj = meta.get("subject_info", {})
    print("=" * 72)
    print(f" RECORDING    : {os.path.basename(csv_path)}")
    print(f" Samples / Fs : {n} samples | Duration: {dur:.2f} s | Fs = {fs:.2f} Hz")
    print(f" Polarity     : {'Raw 18-bit uninverted' if not input_is_inverted else 'Raw 18-bit inverted'}")
    if subj:
        print(
            f" Subject Meta : ID={subj.get('ma_so', 0)} | Unit={subj.get('don_vi', 0)} | "
            f"Age={subj.get('tuoi', 0)} | Height={subj.get('chieu_cao_cm', 0)} cm | "
            f"Weight={subj.get('can_nang_kg', 0)} kg | Condition={subj.get('tinh_trang_suc_khoe', 0)}"
        )
    print("-" * 72)
    print(
        f" LEFT HAND    : HR={feat_l['hr_bpm']} BPM | SpO2*(AC_rms)={feat_l['spo2_pct']}% | "
        f"RMSSD={feat_l['rmssd_ms']} ms | RT={feat_l['rise_time_ms']} ms | "
        f"HPW={feat_l['hpw_ms']} ms | SQI={feat_l['sqi_psd_pct']}%"
    )
    print(
        f" RIGHT HAND   : HR={feat_r['hr_bpm']} BPM | SpO2*(AC_rms)={feat_r['spo2_pct']}% | "
        f"RMSSD={feat_r['rmssd_ms']} ms | RT={feat_r['rise_time_ms']} ms | "
        f"HPW={feat_r['hpw_ms']} ms | SQI={feat_r['sqi_psd_pct']}%"
    )
    print(
        f" BILATERAL    : dT(R-L)={feat_bi['peak_latency_ms']} ms ({feat_bi['matched_beats']} beats) | "
        f"r={feat_bi['xcorr_r']} | PPGA(L/R)={feat_bi['ppga_ratio_lr']} | "
        f"|dHR|={feat_bi['delta_hr_bpm']} BPM | |dRT|={feat_bi['delta_rt_ms']} ms"
    )
    print(" *SpO2 is an uncalibrated index computed with AC_rms (std) and raw optical DC.")
    print("=" * 72)

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True, facecolor="white")
    title_info = (
        f"{os.path.basename(csv_path)} | HR: {feat_l['hr_bpm']}/{feat_r['hr_bpm']} BPM | "
        f"SpO2*(AC_rms): {feat_l['spo2_pct']}/{feat_r['spo2_pct']}% | "
        f"dT: {feat_bi['peak_latency_ms']} ms | r={feat_bi['xcorr_r']}"
    )
    fig.suptitle(title_info, fontsize=11.5, fontweight="bold")

    axes[0].plot(t, ir1_ac, color="#0284c7", lw=1.3, label="Left Hand (IR1 filtered & inverted)")
    axes[0].plot(t, ir2_ac, color="#e11d48", lw=1.3, alpha=0.85, label="Right Hand (IR2 filtered & inverted)")
    if len(feat_l["peaks"]) > 0:
        axes[0].scatter(t[feat_l["peaks"]], ir1_ac[feat_l["peaks"]], color="#0284c7", s=22, zorder=5)
    if len(feat_r["peaks"]) > 0:
        axes[0].scatter(t[feat_r["peaks"]], ir2_ac[feat_r["peaks"]], color="#e11d48", s=22, zorder=5)
    axes[0].set_ylabel("IR AC")
    axes[0].set_title("1. IR PPG Waveforms (0.5-8.0 Hz zero-phase bandpass, systolic peak up)", loc="left", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(t, red1_ac, color="#2563eb", lw=1.3, label="Left Hand (Red1 filtered & inverted)")
    axes[1].plot(t, red2_ac, color="#ea580c", lw=1.3, alpha=0.85, label="Right Hand (Red2 filtered & inverted)")
    axes[1].set_ylabel("Red AC")
    axes[1].set_title("2. Red PPG Waveforms (0.5-8.0 Hz zero-phase bandpass, systolic peak up)", loc="left", fontsize=10)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    axes[2].plot(t, i1, color="#0284c7", lw=1.0, label="IR1 Raw")
    axes[2].plot(t, r1, color="#2563eb", lw=1.0, alpha=0.8, label="Red1 Raw")
    axes[2].set_ylabel("ADC 18-bit")
    axes[2].set_title("3. Left Hand Raw ADC (unfiltered)", loc="left", fontsize=10)
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    axes[3].plot(t, i2, color="#e11d48", lw=1.0, label="IR2 Raw")
    axes[3].plot(t, r2, color="#ea580c", lw=1.0, alpha=0.8, label="Red2 Raw")
    axes[3].set_xlabel("Synchronized Time (s)")
    axes[3].set_ylabel("ADC 18-bit")
    axes[3].set_title("4. Right Hand Raw ADC (unfiltered)", loc="left", fontsize=10)
    axes[3].legend(loc="upper right", fontsize=8.5)
    axes[3].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_png or out_png:
        png_path = out_png if out_png else csv_path.replace(".csv", "_plot.png")
        plt.savefig(png_path, dpi=220, bbox_inches="tight")
        print(f" Saved plot image: {png_path}")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    return {"left": feat_l, "right": feat_r, "bilateral": feat_bi}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View and inspect a synchronized bilateral PPG recording.")
    parser.add_argument("--file", type=str, default=None, help="Path to CSV recording (default: latest in recordings/).")
    parser.add_argument("--save-png", action="store_true", help="Save plot PNG next to the CSV file.")
    parser.add_argument("--out-png", type=str, default=None, help="Explicit output path for saved PNG.")
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive plot window.")
    args = parser.parse_args()

    target = args.file if args.file else find_latest_recording()
    view_recording(target, show_plots=not args.no_show, save_png=args.save_png, out_png=args.out_png)
