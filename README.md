# Bilateral Finger PPG Real-Time Acquisition & Analysis Prototype

Pilot prototype (`n = 1`) for synchronized bilateral finger photoplethysmography (PPG) acquisition, real-time offline Web UI monitoring, and offline morphological / bilateral feature extraction using two independent ESP32-S3 SuperMini boards and two MAX30102 optical sensors.

> **Scope & Guardrails (Stage 1 — Frozen Pipeline)**
> - This repository holds the frozen Stage 1 firmware (`IR_R_s3.ino`), online synchronization/DSP core (`ppg_core.py`, `server.py`, `index.html`), offline feature scripts, and the five anonymized pilot recordings (`n = 1`) reported in the Specialized Project report.
> - **SpO2 transparency:** Reported SpO2 values are an **uncalibrated SpO2 index** computed with the Maxim Integrated empirical polynomial using `AC_rms` (standard deviation of bandpass AC) and uninverted raw 18-bit optical DC (`AC_rms` differs from Maxim's `AC_p2p` reference implementation). Values are for technical demonstration only and have no clinical diagnostic validity.
> - **Electrical safety:** When recording on human subjects, run the host laptop on **battery power (AC adapter unplugged)** or connect each microcontroller through a medical-grade **USB isolator** (e.g., `ADuM3160` / `ADuM4160`).

---

## 1. Repository Layout

```text
bilateral-ppg-monitor/
├── firmware/
│   └── IR_R_s3/
│       └── IR_R_s3.ino                 # Unmodified ESP32-S3 + MAX30102 FIFO 100 Hz firmware
├── web_monitor/
│   ├── ppg_core.py                     # Dual-COM reader, 2-step clock regression, 0.5-8 Hz DSP, recorder
│   ├── server.py                       # Local offline aiohttp HTTP + WebSocket server
│   └── index.html                      # Single-page Canvas Web UI (no external CDN dependencies)
├── scripts/
│   ├── run_web_monitor.py              # Launcher for the local Web UI (http://127.0.0.1:8000)
│   ├── plot_recording.py               # Standalone 4-panel viewer for recordings/*.csv
│   ├── extract_offline_features.py     # Offline 60+ feature extractor (0.5-15 Hz bandpass)
│   ├── extract_bilateral_cycles.py     # Lightweight paired per-cycle bilateral extractor
│   ├── analyze_stage1_metrics.py       # Reproduces Table 4.3 beat-to-beat Mean ± SD & filter study
│   └── benchmark_runtime_raw.py        # 60 s raw COM logger (fs_actual, seq loss) + psutil CPU & WS latency
├── recordings/                         # Five anonymized pilot CSV recordings + _meta.json (standardized English filenames)
├── stage1_metrics_summary.md           # Verified Stage 1 numerical tables from the 5 pilot CSVs
├── requirements.txt
├── .gitignore
└── README.md
```

### Scripts Overview

| Script | Role |
| :--- | :--- |
| `scripts/run_web_monitor.py` | Launch local Web UI server (`web_monitor/server.py`) |
| `scripts/plot_recording.py` | Plot & inspect a single synchronized recording |
| `scripts/extract_offline_features.py` | Comprehensive offline feature extraction (0.5–15 Hz) |
| `scripts/extract_bilateral_cycles.py` | Lightweight paired bilateral cycle table & peak latency |
| `scripts/analyze_stage1_metrics.py` | Reproduce beat-to-beat Mean ± SD & filter bandwidth study |
| `scripts/benchmark_runtime_raw.py` | 60 s raw COM logger (`fs_actual`, `seq` loss) + `psutil` CPU & WS latency |

---

## 2. Hardware Setup & Firmware

Both channels (Left hand and Right hand) use identical wiring:

| MAX30102 / Switch Pin | ESP32-S3 SuperMini Pin | Notes |
| :--- | :--- | :--- |
| `VIN` | `3V3` | 3.3 V supply from ESP32-S3 regulator |
| `GND` | `GND` | Common ground |
| `SDA` | `GPIO 5` | Fast-mode I2C (400 kHz) |
| `SCL` | `GPIO 6` | Fast-mode I2C (400 kHz) |
| Reset tactile switch (optional) | `GPIO 1` -> `GND` | `INPUT_PULLUP`, falling-edge ISR triggers `esp_restart()` |

### Firmware (`firmware/IR_R_s3/IR_R_s3.ino`) & Hardware BOM
- Library dependency: **SparkFun MAX3010x Pulse and Proximity Sensor Library** (`MAX30105.h`).
- Acquisition settings: `sampleRate = 400 sps`, `sampleAverage = 4` (nominal `100 Hz` FIFO output), `ledMode = 2` (Red + IR), `pulseWidth = 411 us` (18-bit ADC), `adcRange = 4096 nA`, `ledBrightness = 60`.
- Serial output (`115200 baud`): `PPG,<seq>,<t_us>,<rawRed>,<rawIR>` where `<t_us>` is 64-bit `esp_timer_get_time()` with FIFO burst back-interpolation (`SAMPLE_PERIOD_US = 10000`).
- Live 60 s hardware benchmark (`COM10` & `COM11`, 100% bilateral contact): `fs_actual = 99.7667 Hz` (`-0.2333%`, 5,988 pkts) and `99.6951 Hz` (`-0.3049%`, 5,984 pkts), `0.0000%` packet loss, inter-sensor mismatch `+0.0716 Hz` (`718.2 ppm`, equivalent to `14.4 ms / 20 s` without regression).
- Actual prototype BOM total: **410,000 VND** (`2x ESP32-S3 SuperMini: 180,000`, `2x MAX30102: 140,000`, `2x finger clamps: 50,000`, `wire/perfboard/cables: 40,000`).
- Repository URL: `https://github.com/trungdoduy/Bilateral-ppg`

---

## 3. Experimental Recordings (`recordings/`)

Standardized English filenames for the five synchronized bilateral recordings (matching Table 4.2 in the report; `0_5_...` matches the Web UI screenshots verbatim):

| ID | Filename | Duration / Samples | Posture |
| :--- | :--- | :--- | :--- |
| 1 | `0_1_0_0_0_0_30s_20261205_220931.csv` | 30 s / 3,000 | Both hands resting on table (Trial 1) |
| 2 | `0_2_0_0_0_0_30s_20261205_221019.csv` | 30 s / 3,000 | Both hands resting on table (Trial 2) |
| 3 | `0_3_0_0_0_elevated_30s_20261205_221127.csv` | 30 s / 3,000 | Both hands elevated |
| 4 | `0_4_0_0_0_lowered_30s_20261205_221237.csv` | 30 s / 3,000 | Both hands lowered (`10–30 s` stable window) |
| 5 | `0_5_0_0_0_0_60s_20261205_221445.csv` | 60 s / 6,000 | Both hands resting on table (60 s stability run) |

All five files are synchronized onto a uniform `100.00 Hz` grid (`t_sync_s,red1,ir1,red2,ir2`), store uninverted 18-bit raw ADC counts (`polarity: "raw_uninverted"`), and contain zero personally identifiable subject fields (`0` placeholders in `_meta.json`).

---

## 4. Installation & Reproducibility Commands

Python 3.10+ is recommended (verified on Python 3.14.3, Windows 10 x64):

```bash
pip install -r requirements.txt
```

### 4.1 Launch Real-Time Web Monitor (Live or CSV Playback)
```bash
python scripts/run_web_monitor.py
# Opens http://127.0.0.1:8000 (use --no-browser to keep headless)
```

### 4.2 Reproduce Stage 1 Thesis Metrics (Table 4.3 Beat-to-Beat Mean ± SD & Filter Study)
```bash
python scripts/analyze_stage1_metrics.py
```
This script imports the unmodified `web_monitor/ppg_core.py` functions and prints:
1. Exact cross-check of Table 4.3 across ID 1–5 (including ID 4 stable slice `t_sync_s > 10.0 s`).
2. Beat-to-beat `Mean ± SD` (`ddof = 1`) for `HR`, `RT`, `HPW`, and `ΔT`.
3. Paired comparison of `0.5–8.0 Hz` vs `0.5–15.0 Hz` Butterworth filters on `RT`, `HPW`, dicrotic notch detectability, and zero-phase `filtfilt` attenuation across `0.10–20.0 Hz`.

### 4.3 Run 60-Second Raw Hardware & Runtime Benchmark (No Firmware Changes)
Plug in both ESP32-S3 boards and keep both fingers on the MAX30102 clips during the 60 s window so full DSP + WebSocket load is profiled:
```bash
# Auto-detects 2 USB-Serial COM ports (or pass --port-a COM10 --port-b COM11)
python scripts/benchmark_runtime_raw.py --duration 60
```
Outputs saved to `benchmark_logs/`:
- `raw_serial_live_<timestamp>.csv`: raw `slot,port,seq,t_us,t_pc,raw_red,raw_ir`
- `ws_frames_live_<timestamp>.csv`: per-frame build, WebSocket push, and decode latency (ms)
- `benchmark_summary_live_<timestamp>.json` & `.md`: `fs_actual`, packet loss (%) from `seq` jumps, inter-sensor rate mismatch, `psutil` CPU % / RAM RSS, and WebSocket latency percentiles.

To verify CPU % and WebSocket latency offline without hardware attached (synthetic `seq`/`t_us` only):
```bash
python scripts/benchmark_runtime_raw.py --playback recordings/0_5_0_0_0_0_60s_20261205_221445.csv --duration 25
```

### 4.4 Inspect Individual Recordings & Extract Offline Features
```bash
# 4-panel viewer (0.5-8.0 Hz filtered AC + raw 18-bit ADC)
python scripts/plot_recording.py --file recordings/0_5_0_0_0_0_60s_20261205_221445.csv --no-show

# Comprehensive offline 60+ features (0.5-15.0 Hz bandpass) -> scripts/offline_outputs/
python scripts/extract_offline_features.py --file recordings/0_5_0_0_0_0_60s_20261205_221445.csv --no-show

# Paired per-cycle bilateral table -> scripts/offline_outputs/
python scripts/extract_bilateral_cycles.py --file recordings/0_5_0_0_0_0_60s_20261205_221445.csv --no-show
```
