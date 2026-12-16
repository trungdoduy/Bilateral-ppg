# Stage 1 Quantitative Metrics Summary (`pilot, n = 1`)

- **Generated from:** Unmodified Stage 1 pipeline (`web_monitor/ppg_core.py`, `web_monitor/server.py`, `firmware/IR_R_s3/IR_R_s3.ino`)
- **Verification script:** `bilateral-ppg-monitor/scripts/analyze_stage1_metrics.py`
- **Dataset:** 5 frozen experimental CSV recordings (`fs = 100.00 Hz`, `polarity = raw_uninverted`, `n = 1` pilot subject), including the `10–30 s` stable slice (`t_sync_s > 10.0 s`, 2,000 samples) of ID 4 after full-recording zero-phase filtering.
- **Note on SpO2:** All SpO2 values below are **uncalibrated SpO2 indices** computed with Maxim's empirical polynomial using `AC_rms` (standard deviation) and raw optical DC, not Maxim's `AC_p2p` definition.

---

## 1. Exact Cross-Check Against Report Table 4.3 (`0.5–8.0 Hz`, `ppg_core.py`)

Every cell below matches Table 4.3 in the Specialized Project report verbatim:

| ID | Posture | HR L / R (BPM) | Uncal. SpO2 (`AC_rms`) L / R (%) | RMSSD L / R (ms) | Median RT L / R (ms) | Median HPW L / R (ms) | SQI L / R (%) | Matched Beats | Median ΔT (ms) | Zero-Lag `r` | PPGA (L/R) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID 1** | Table, 30 s (Trial 1) | 81.6 / 81.6 | 99.7 / 95.1 | 26.7 / 26.6 | 140 / 140 | 440 / 420 | 90.7 / 88.6 | 40 | −20.0 | 0.935 | 1.091 |
| **ID 2** | Table, 30 s (Trial 2) | 80.9 / 80.7 | 99.6 / 98.2 | 31.4 / 32.0 | 150 / 140 | 450 / 450 | 90.0 / 86.3 | 39 | −20.0 | 0.937 | 1.213 |
| **ID 3** | Elevated (`nang_tay`), 30 s | 87.5 / 87.5 | 99.3 / 92.5 | 34.2 / 21.3 | 150 / 130 | 410 / 340 | 93.0 / 89.2 | 42 | −40.0 | 0.910 | 1.430 |
| **ID 4 (full)** | Lowered (`thap_tay`), 0–30 s | 85.6 / 85.7 | 97.8 / 99.3 | 38.4 / 37.3 | 130 / 130 | 170 / 180 | 77.7 / 75.6 | 40 | +0.0 | 0.816 | 0.786 |
| **ID 4 (10–30 s)** | Lowered, stable (`t > 10 s`) | 79.9 / 80.0 | 97.8 / 99.5 | 69.3 / 69.4 | 130 / 130 | 170 / 180 | 80.3 / 78.8 | 25 | +0.0 | 0.987 | 0.826 |
| **ID 5** | Table, 60 s | 81.6 / 81.7 | 98.2 / 99.0 | 32.6 / 33.3 | 140 / 150 | 430 / 460 | 89.0 / 91.1 | 80 | +0.0 | 0.976 | 0.813 |

---

## 2. Beat-to-Beat Mean ± SD (`ddof = 1`) — Supplement for Table 4.3 (`0.5–8.0 Hz`)

- **Instantaneous beat-to-beat HR:** computed from cleaned inter-beat intervals `HR_i = 60 / RR_i` (note: by Jensen's inequality, `mean(60 / RR_i)` is `0.2–0.9 BPM` higher than `60 / mean(RR)` shown in Table 4.3, because beat-to-beat respiratory sinus arrhythmia varies `RR_i`).
- **RT, HPW, ΔT:** computed per cardiac cycle on the exact 100 Hz (10 ms step) grid; any `10 ms` shift corresponds to 1 discrete sample and must not be over-interpreted as a physiological difference without sub-sample interpolation.
- **High SD on HPW (35–121 ms):** reflects a **bimodal 50% threshold crossing** across the dicrotic notch — when a beat's dicrotic notch dips slightly below 50% of systolic height, HPW measures only the systolic peak (~170 ms), whereas when the notch stays above 50%, HPW spans both systolic and diastolic lobes (~420–460 ms). This explains why Table 4.3 reports the median alongside beat-to-beat Mean ± SD.

| ID | Beat-to-Beat HR Left (BPM) | Beat-to-Beat HR Right (BPM) | RT Left (ms) | RT Right (ms) | HPW Left (ms) | HPW Right (ms) | ΔT = t_R − t_L (ms) | Cycles (L / R / Matched) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID 1** | 81.9 ± 5.7 | 82.0 ± 5.7 | 144.2 ± 5.5 | 143.8 ± 8.1 | 418.0 ± 85.8 | 395.5 ± 95.6 | −15.5 ± 11.1 | 40 / 40 / 40 |
| **ID 2** | 81.6 ± 7.9 | 81.4 ± 7.8 | 147.2 ± 13.8 | 138.5 ± 24.8 | 421.5 ± 82.9 | 407.4 ± 102.6 | −20.5 ± 11.0 | 39 / 39 / 39 |
| **ID 3** | 87.8 ± 4.3 | 87.7 ± 3.9 | 154.0 ± 11.5 | 129.8 ± 7.5 | 414.5 ± 34.9 | 333.3 ± 72.9 | −38.6 ± 10.0 | 42 / 42 / 42 |
| **ID 4 (full)** | 86.5 ± 8.8 | 86.7 ± 8.9 | 136.2 ± 56.1 | 135.1 ± 23.8 | 204.0 ± 84.1 | 238.8 ± 106.7 | +4.5 ± 8.5 | 40 / 41 / 40 |
| **ID 4 (10–30 s)** | 80.8 ± 8.3 | 80.8 ± 8.3 | 128.4 ± 4.7 | 130.8 ± 4.9 | 224.0 ± 100.7 | 254.8 ± 119.1 | +1.6 ± 3.7 | 25 / 25 / 25 |
| **ID 5** | 82.0 ± 5.6 | 82.1 ± 5.6 | 138.2 ± 5.9 | 150.5 ± 7.3 | 413.4 ± 84.6 | 468.0 ± 40.5 | +2.5 ± 8.2 | 80 / 80 / 80 |

Key observation for ID 4: excluding the 0–5 s posture-change motion artifact reduces RT SD from `56.1 / 23.8 ms` down to `4.7 / 4.9 ms` and reduces ΔT from `+4.5 ± 8.5 ms` to `+1.6 ± 3.7 ms` (`n = 25` beats).

---

## 3. Filter Bandwidth Comparison: `0.5–8.0 Hz` vs `0.5–15.0 Hz` (Section 3.5.1)

Both filters are 4th-order Butterworth zero-phase (`scipy.signal.filtfilt`, effective magnitude response `|H(f)|^2`), evaluated with identical cycle segmentation (`detect_systolic_peaks_and_cycles`). Paired differences are defined as `Δ = Metric(0.5–8.0 Hz) − Metric(0.5–15.0 Hz)` matched beat-by-beat within `80 ms`.

### 3.1 Per-Recording RT & HPW Shifts

| ID | Hand | RT `0.5–8 Hz` Mean ± SD (Med) [ms] | RT `0.5–15 Hz` Mean ± SD (Med) [ms] | Paired ΔRT (8−15 Hz) [ms] | HPW `0.5–8 Hz` Mean ± SD (Med) [ms] | HPW `0.5–15 Hz` Mean ± SD (Med) [ms] | Paired ΔHPW (8−15 Hz) [ms] | Dicrotic Notch Detected (8 Hz vs 15 Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID 1** | L | 144.2 ± 5.5 (140) | 136.2 ± 6.7 (140) | +8.00 ± 5.64 (n=40) | 418.0 ± 85.8 (440) | 428.5 ± 76.4 (445) | −10.50 ± 26.01 | 31/40 (78%) vs 31/40 (78%) |
| **ID 1** | R | 143.8 ± 8.1 (140) | 131.5 ± 10.3 (130) | +12.25 ± 6.60 (n=40) | 395.5 ± 95.6 (420) | 402.0 ± 92.8 (420) | −6.50 ± 25.68 | 36/40 (90%) vs 36/40 (90%) |
| **ID 2** | L | 147.2 ± 13.8 (150) | 139.0 ± 17.1 (140) | +8.21 ± 5.56 (n=39) | 421.5 ± 82.9 (450) | 428.5 ± 79.1 (450) | −6.92 ± 19.49 | 31/39 (79%) vs 31/39 (79%) |
| **ID 2** | R | 138.5 ± 24.8 (140) | 121.8 ± 23.7 (120) | +16.67 ± 7.37 (n=39) | 407.4 ± 102.6 (450) | 415.6 ± 100.6 (450) | −8.21 ± 36.98 | 39/39 (100%) vs 39/39 (100%) |
| **ID 3** | L | 154.0 ± 11.5 (150) | 151.9 ± 14.4 (150) | +2.14 ± 5.65 (n=42) | 414.5 ± 34.9 (410) | 421.4 ± 33.5 (420) | −6.90 ± 7.15 | 0/42 (0%) vs 1/42 (2%) |
| **ID 3** | R | 129.8 ± 7.5 (130) | 115.5 ± 13.1 (120) | +14.29 ± 8.59 (n=42) | 333.3 ± 72.9 (340) | 362.4 ± 67.7 (380) | −29.05 ± 36.41 | 8/42 (19%) vs 9/42 (21%) |
| **ID 4 (full)** | L | 136.2 ± 56.1 (130) | 122.0 ± 58.3 (110) | +14.25 ± 5.94 (n=40) | 204.0 ± 84.1 (170) | 200.0 ± 76.9 (170) | +4.00 ± 30.45 | 40/40 (100%) vs 40/40 (100%) |
| **ID 4 (full)** | R | 135.1 ± 23.8 (130) | 124.4 ± 26.1 (120) | +10.73 ± 6.48 (n=41) | 238.8 ± 106.7 (180) | 237.6 ± 102.8 (180) | +1.22 ± 24.72 | 39/41 (95%) vs 39/41 (95%) |
| **ID 4 (10–30 s)** | L | 128.4 ± 4.7 (130) | 113.6 ± 4.9 (110) | +14.80 ± 5.86 (n=25) | 224.0 ± 100.7 (170) | 217.2 ± 92.4 (180) | +6.80 ± 38.48 | 25/25 (100%) vs 25/25 (100%) |
| **ID 4 (10–30 s)** | R | 130.8 ± 4.9 (130) | 117.2 ± 5.4 (120) | +13.60 ± 4.90 (n=25) | 254.8 ± 119.1 (180) | 249.6 ± 115.0 (180) | +5.20 ± 30.84 | 25/25 (100%) vs 25/25 (100%) |
| **ID 5** | L | 138.2 ± 5.9 (140) | 126.9 ± 8.4 (130) | +11.38 ± 6.51 (n=80) | 413.4 ± 84.6 (430) | 427.2 ± 76.9 (440) | −13.88 ± 33.13 | 66/80 (82%) vs 69/80 (86%) |
| **ID 5** | R | 150.5 ± 7.3 (150) | 143.8 ± 9.5 (140) | +6.75 ± 5.69 (n=80) | 468.0 ± 40.5 (460) | 470.2 ± 41.0 (460) | −2.25 ± 5.03 | 79/80 (99%) vs 79/80 (99%) |
| **Pooled (ID 1–5 full, n = 483)** | L+R | — | — | **+10.21 ± 7.45 (Med +10.0; 82.6% shifted)** | — | — | **−7.99 ± 27.25 (Med 0.0; 43.9% shifted)** | — |

**Technical interpretation for Section 3.5.1:**
1. **Rise Time (`RT`) bias:** Attenuating systolic-upstroke harmonics above `8 Hz` (`-6.02 dB` at `8 Hz`, `-50.95 dB` at `15 Hz`) rounds the systolic foot and peak, systematically lengthening `RT` by **+10.21 ± 7.45 ms** across all `483` full-recording beats (`+2.1` to `+16.7 ms` per channel; median shift `+10.0 ms`, i.e., 1 sample at `100 Hz`).
2. **Half-Peak Width (`HPW`) & dicrotic notch:** Pooled paired shift is **−7.99 ± 27.25 ms** (median `0.0 ms`, `43.9%` of beats shifted). On beats whose dicrotic notch sits close to the 50% threshold (notably ID 3 Right and ID 4), smoothing alters whether the 50% level crosses before or after the notch, producing occasional single-beat jumps; overall dicrotic notch detectability changes only marginally (`0–4%` fewer notches detected at `8 Hz` vs `15 Hz`).

### 3.2 Zero-Phase Frequency Response (`filtfilt`, `|H(f)|^2`) & Respiratory Band (`0.13–0.48 Hz`)

| Frequency (Hz) | `0.5–8.0 Hz` Gain (dB) | `0.5–8.0 Hz` Linear | `0.5–15.0 Hz` Gain (dB) | `0.5–15.0 Hz` Linear | Physiological Band Note |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0.13 | −97.71 | 0.00001 | −95.64 | 0.00002 | Slow breathing (~8 br/min) — strongly suppressed |
| 0.20 | −67.38 | 0.00043 | −65.51 | 0.00053 | Normal breathing (12 br/min) — strongly suppressed |
| 0.30 | −38.44 | 0.01196 | −37.02 | 0.01409 | Upper normal breathing (18 br/min) — `> 38 dB` attenuation |
| 0.35 | −27.44 | 0.04248 | −26.33 | 0.04822 | Transition band — partial bleed-through (~4.2%) |
| 0.40 | −18.25 | 0.12229 | −17.54 | 0.13279 | Transition band — partial bleed-through (~12.2%) |
| 0.45 | −11.04 | 0.28060 | −10.73 | 0.29086 | Transition band — partial bleed-through (~28.1%) |
| 0.48 | −7.76 | 0.40917 | −7.66 | 0.41422 | Fast breathing (~29 br/min) — ~40.9% passes |
| 0.50 | −6.02 | 0.50000 | −6.02 | 0.50000 | Effective `-6 dB` cutoff (`filtfilt` double-pass) |
| 2.00 | −0.00 | 1.00000 | −0.00 | 1.00000 | Passband center (cardiac fundamental/2nd harmonic) |
| 8.00 | −6.02 | 0.50000 | −0.02 | 0.99811 | Online filter upper `-6 dB` cutoff |
| 10.00 | −19.07 | 0.11135 | −0.16 | 0.98165 | High-frequency systolic upstroke harmonics |
| 15.00 | −50.95 | 0.00284 | −6.02 | 0.50000 | Offline filter upper `-6 dB` cutoff |

Empirical Welch PSD share in `[0.13, 0.48] Hz` after `0.5–8.0 Hz` filtering across all 5 pilot recordings: **`0.01%–0.05%`** of total AC power (low during quiet breathing, while acknowledging mathematically that rapid respiration in `0.30–0.48 Hz` is only attenuated by `38.4` to `7.8 dB`).

---

## 4. Runtime Profiling & Raw Hardware Telemetry (`benchmark_runtime_raw.py`)

### 4.1 Offline Playback Dry-Run Verification (NOT Live Hardware)

Measured on `Windows 10 (10.0.19045)`, `Python 3.14.3`, `4 physical / 8 logical cores`, `psutil 7.2.2`, using `0_5_0_0_0_0_60s_20261205_221445.csv` playback for `25.0 s` (`3.0 s` warmup, `100.0%` bilateral finger contact, `357` WebSocket frames, mean payload `18.9 KB`):

| Metric | Mean ± SD | Median | P95 | Max | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Python Process CPU (1-core basis, %) | 5.63 ± 2.35 | 6.20 | 9.08 | 11.00 | Cumulative avg `5.62%` |
| Python Process CPU (norm. to 8 logical cores, %) | 0.70 ± 0.29 | 0.78 | 1.13 | 1.38 | Cumulative avg `0.70%` |
| Process RSS Memory (MB) | 154.6 ± 0.9 | 154.4 | 155.8 | 155.9 | Stable (no drift) |
| Frame build — all frames (`get_frame_payload`, ms) | 6.54 ± 1.92 | 6.18 | 9.86 | 13.32 | Display-only: `6.41 ± 1.84 ms`; Feature-update (4 s): `8.91 ± 2.01 ms` |
| WebSocket transport (JSON send -> client recv, ms) | 1.07 ± 0.33 | 0.97 | 1.78 | 3.36 | Localhost aiohttp WS |
| End-to-end push (build start -> client JSON decode, ms) | 8.08 ± 2.00 | 7.97 | 11.45 | 16.10 | Well within 50 ms budget |
| Inter-frame arrival interval (ms) | 70.20 ± 6.20 | 70.06 | 79.07 | 86.53 | Achieved `14.24 FPS` (post-send `asyncio.sleep(0.05)` + Windows 15.6 ms timer tick) |

### 4.2 Live 60-Second Hardware Benchmark (`benchmark_summary_live_20261216_231458`)

Measured on `Windows 10 (10.0.19045)`, `Intel 4 physical / 8 logical cores`, `Python 3.14.3`, `psutil 7.2.2`, with both ESP32-S3 SuperMini boards (`COM10` and `COM11`) running unmodified `IR_R_s3.ino` for `60.03 s` (`3.0 s` warmup, `100.0%` bilateral finger contact, `639` WebSocket frames, `19.0 KB` mean payload):

| Sensor / Channel | Port | Received Pkts | Dropped (`seq`) | Packet Loss (%) | `fs_actual` Endpoint (Hz) | `fs_actual` OLS (Hz) | Deviation vs 100 Hz | USB Residual P5 / P50 / P85 / P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Slot A** | `COM10` | 5,988 | 0 | 0.0000% | 99.7667 | 99.7660 | −0.2333% | −3.22 / −2.23 / +13.88 / +18.39 |
| **Slot B** | `COM11` | 5,984 | 0 | 0.0000% | 99.6951 | 99.6954 | −0.3049% | −3.44 / −2.39 / +14.59 / +19.68 |

- **Inter-sensor rate mismatch (`COM10 − COM11`):** `+0.0716 Hz` (`0.0718%` / `718.2 ppm`), equivalent to `14.4 ms / 20 s` (`43.1 ms / 60 s`) under naive 1-to-1 sample pairing.
- **Live Python Process CPU (`psutil`):** `65.59 ± 10.95%` (1-core basis, cumulative `65.60%`, P95 `84.75%`, Max `98.40%`) | Normalized to 8 logical cores: `8.20 ± 1.37%` (Max `12.30%`) | RSS Memory: `156.3 ± 1.9 MB`.
- **Live WebSocket Latency (`639` frames):** Frame build `26.21 ± 4.89 ms` (display-only `25.90 ± 4.58 ms`, 4 s feature-update `33.70 ± 6.01 ms`) | WS transport `3.02 ± 0.79 ms` | End-to-end build-to-decode `30.39 ± 5.07 ms` (P95 `37.09 ms`, Max `48.70 ms`) | Inter-frame interval `93.90 ± 9.75 ms` (**Achieved live rate: `10.65 FPS`** vs. `20 FPS` loop target due to post-send 50 ms sleep + Windows 15.625 ms timer tick).

### 4.3 Prototype Bill of Materials (`Price.xlsx`)

| Component | Qty | Unit Cost (VND) | Subtotal (VND) |
| :--- | :---: | :---: | :---: |
| ESP32-S3 SuperMini | 2 | 90,000 | 180,000 |
| MAX30102 Optical Sensor Module | 2 | 70,000 | 140,000 |
| Spring Finger Clamp | 2 | 25,000 | 50,000 |
| Wire, Perfboard, Reset Switch & USB-C Cables | 1 set | 40,000 | 40,000 |
| **Total Prototype BOM** | — | — | **410,000** |
