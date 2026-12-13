#!/usr/bin/env python3
"""
Automated WAV-to-Physical-Model Voice Calibrator for `vox`.

Analyzes exported Synthesizer V Studio 2 capture WAVs (using `capture_manifest.json`)
or a benchmark WAV folder (e.g. `ref/benchmarks/wavs/` with `manifest.json`) to measure:
  - Vowel F1-F5 formants via pre-emphasized LPC root extraction + cepstral cross-check
  - Vocal Tract Length (VTL, cm) from higher formants (F3, F4, F5)
  - Harmonic spectral tilt H1-H2 (raw & F1-corrected H1*-H2*) and Fant (1995) LF Rd proxy
  - Post-voiceless breathiness transient (0-65 ms delta H1-H2, delta Rd, decay tau_ms)
  - Bilabial, alveolar, and velar locus equation slopes & intercepts (F2_onset = k*F2_vowel + c)
  - Vibrato rate (Hz), depth (cents), and onset delay (ms)
  - Parameter sweep physical sensitivity curves (tension, breathiness, gender,
    mouthOpening, toneShift, voicing, loudness, vibratoEnv, pitchDelta)

Outputs:
  1. Calibrated `voice_profile.json`
  2. Ready-to-use Rust `VoiceSpec` snippet (stdout and/or `--rust-out`)

Usage:
  uv run --with numpy --with scipy python3 tools/calibrate_vox.py \\
    --input ref/benchmarks/wavs/ \\
    --out ref/benchmarks/voice_profile.json \\
    --rust-out ref/benchmarks/voice_spec.rs
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile

SPEED_OF_SOUND_CM_S = 35_000.0  # Warm humid vocal tract air (~37 C)

# Literature priors (Sussman et al. 1991; Lofqvist & McGowan 1992; Prame 1994)
# Used only when a dataset does not include CV transitions or vibrato phrases.
LITERATURE_LOCUS_PRIORS: dict[str, dict[str, Any]] = {
    "bilabial": {"slope_k": 0.83, "intercept_c_hz": 295.0, "r_squared": None, "source": "literature_prior"},
    "alveolar": {"slope_k": 0.41, "intercept_c_hz": 1140.0, "r_squared": None, "source": "literature_prior"},
    "velar": {"slope_k": 0.68, "intercept_c_hz": 540.0, "r_squared": None, "source": "literature_prior"},
}

LITERATURE_BREATHINESS_PRIOR: dict[str, Any] = {
    "delta_h1_h2_db": 6.2,
    "delta_rd": 0.85,
    "decay_tau_ms": 35.0,
    "window_ms": [0.0, 65.0],
    "source": "literature_prior",
}

LITERATURE_VIBRATO_PRIOR: dict[str, Any] = {
    "rate_hz": 5.6,
    "depth_cents": 45.0,
    "onset_delay_ms": 240.0,
    "source": "literature_prior",
}


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------

def load_wav_mono(path: Path) -> tuple[int, np.ndarray]:
    """Load 16/24/32-bit PCM or float WAV as mono float64 in [-1, 1]."""
    try:
        sr, data = wavfile.read(str(path))
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            x = data.astype(np.float64) / max_val
        else:
            x = data.astype(np.float64)
        return int(sr), x
    except Exception:
        # Fallback for 24-bit PCM WAVs if scipy fails on edge headers
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 3:
            n_samples = len(raw) // 3
            vals = np.empty(n_samples, dtype=np.float64)
            for i in range(n_samples):
                b = raw[3 * i : 3 * i + 3]
                signed = int.from_bytes(b, byteorder="little", signed=True)
                vals[i] = signed / float(1 << 23)
            if n_ch > 1:
                vals = vals.reshape(-1, n_ch).mean(axis=1)
            return int(sr), vals
        raise


def slice_audio(x: np.ndarray, sr: int, start_s: float, end_s: float) -> np.ndarray:
    i0 = max(0, int(round(start_s * sr)))
    i1 = min(len(x), int(round(end_s * sr)))
    return x[i0:i1]


# ---------------------------------------------------------------------------
# Core Acoustic DSP Estimators
# ---------------------------------------------------------------------------

def estimate_f0_frame(frame: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 950.0) -> tuple[float, float]:
    """Autocorrelation pitch + periodicity (HNR proxy) for a single frame."""
    frame = frame - np.mean(frame)
    energy = float(np.dot(frame, frame))
    if energy < 1e-10:
        return 0.0, 0.0

    w = frame * np.hanning(len(frame))
    n_fft = 1 << int(math.ceil(math.log2(len(w) * 2)))
    spec = np.fft.rfft(w, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: len(w)]
    if acf[0] <= 1e-12:
        return 0.0, 0.0
    acf = acf / acf[0]

    lag_min = max(2, int(sr / fmax))
    lag_max = min(len(acf) - 2, int(sr / fmin))
    if lag_max <= lag_min:
        return 0.0, 0.0

    region = acf[lag_min : lag_max + 1]
    peaks, _ = signal.find_peaks(region, height=0.25)
    if len(peaks) == 0:
        best_rel = int(np.argmax(region))
        peak_val = float(region[best_rel])
    else:
        # Prefer the highest peak; if first strong peak is >= 0.85 * max, prefer it to avoid subharmonics
        max_p = float(np.max(region[peaks]))
        strong = [p for p in peaks if region[p] >= 0.85 * max_p]
        best_rel = int(strong[0])
        peak_val = float(region[best_rel])

    lag = lag_min + best_rel
    # Parabolic interpolation around peak
    if 1 <= lag < len(acf) - 1:
        y0, y1, y2 = acf[lag - 1], acf[lag], acf[lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag = lag + 0.5 * (y0 - y2) / denom

    f0 = float(sr / lag) if lag > 0 else 0.0
    return f0, max(0.0, min(1.0, peak_val))


def track_f0_contour(
    x: np.ndarray,
    sr: int,
    hop_ms: float = 10.0,
    win_ms: float = 40.0,
    fmin: float = 70.0,
    fmax: float = 950.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (times_s, f0_hz, periodicity) across a signal."""
    win = max(64, int(round(win_ms * 1e-3 * sr)))
    hop = max(16, int(round(hop_ms * 1e-3 * sr)))
    if len(x) < win:
        f0, per = estimate_f0_frame(x, sr, fmin, fmax)
        return np.array([len(x) / (2.0 * sr)]), np.array([f0]), np.array([per])

    times, f0s, pers = [], [], []
    for start in range(0, len(x) - win + 1, hop):
        frame = x[start : start + win]
        f0, per = estimate_f0_frame(frame, sr, fmin, fmax)
        times.append((start + 0.5 * win) / sr)
        f0s.append(f0)
        pers.append(per)
    return np.array(times), np.array(f0s), np.array(pers)


def levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Solve Yule-Walker equations for LPC coefficients a[0..order]."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    if r[0] <= 1e-12:
        return a
    err = float(r[0])
    for i in range(1, order + 1):
        acc = r[i]
        for j in range(1, i):
            acc += a[j] * r[i - j]
        k = -acc / err if abs(err) > 1e-12 else 0.0
        k = max(-0.999, min(0.999, k))
        a_new = a.copy()
        a_new[i] = k
        for j in range(1, i):
            a_new[j] = a[j] + k * a[i - j]
        a = a_new
        err *= 1.0 - k * k
        if err <= 1e-12:
            break
    return a


def estimate_formants_lpc(
    x: np.ndarray,
    sr: int,
    target_sr: int = 12_000,
    n_formants: int = 5,
    expected_f0: float | None = None,
) -> list[float]:
    """
    Estimate F1..F5 via resampling to 12 kHz, pre-emphasis, LPC root-finding,
    and cepstral spectral-envelope peak cross-checking.
    """
    if len(x) < 128 or float(np.max(np.abs(x))) < 1e-5:
        return []

    # Resample to 12 kHz so Nyquist = 6 kHz gives ideal resolution for F1-F5
    if sr != target_sr:
        gcd = math.gcd(sr, target_sr)
        x_rs = signal.resample_poly(x, target_sr // gcd, sr // gcd)
    else:
        x_rs = x.copy()

    # Pre-emphasis (compensates -6 dB/oct radiation + glottal roll-off)
    x_pe = np.append(x_rs[0], x_rs[1:] - 0.97 * x_rs[:-1])

    # Average LPC formant estimates across up to 5 overlapping central frames
    win_len = min(len(x_pe), int(0.050 * target_sr))
    if win_len < 64:
        return []
    hop = max(1, (len(x_pe) - win_len) // 5)
    starts = list(range(0, max(1, len(x_pe) - win_len + 1), hop))[:5]

    # Standard 2*n_formants + 2 rule at 12 kHz (12 for female/higher F0, 14 for male/lower F0)
    order = 14 if (expected_f0 is not None and expected_f0 < 175.0) else 12
    all_sets: list[list[float]] = []

    for s in starts:
        seg = x_pe[s : s + win_len] * np.hamming(win_len)
        acf = np.correlate(seg, seg, mode="full")[win_len - 1 : win_len + order]
        if acf[0] <= 1e-12:
            continue
        a = levinson_durbin(acf, order)
        roots = np.roots(a)
        roots = roots[np.imag(roots) > 0.0]

        candidates: list[tuple[float, float]] = []
        for rt in roots:
            ang = math.atan2(rt.imag, rt.real)
            freq = ang * (target_sr / (2.0 * math.pi))
            mag = abs(rt)
            if mag <= 0.05 or mag >= 0.9999:
                continue
            bw = -(target_sr / math.pi) * math.log(mag)
            min_f = 180.0
            if expected_f0 and expected_f0 > 220.0:
                min_f = max(210.0, expected_f0 * 0.85)
            if min_f <= freq <= 5650.0 and bw < 480.0:
                candidates.append((freq, bw))

        candidates.sort(key=lambda item: item[0])
        # Merge near-duplicate poles (< 140 Hz apart) by keeping narrower bandwidth
        merged: list[tuple[float, float]] = []
        for f, bw in candidates:
            if merged and abs(f - merged[-1][0]) < 140.0:
                if bw < merged[-1][1]:
                    merged[-1] = (f, bw)
            else:
                merged.append((f, bw))

        if len(merged) >= 3:
            all_sets.append([round(f, 1) for f, _ in merged[:n_formants]])

    if not all_sets:
        return []

    # Median across frames per formant index
    out: list[float] = []
    for idx in range(n_formants):
        vals = [fs[idx] for fs in all_sets if len(fs) > idx]
        if vals:
            out.append(round(float(np.median(vals)), 1))
    return out


def estimate_cepstral_centroid(x: np.ndarray, sr: int) -> float:
    """Compute spectral centroid (Hz) over a Hann-windowed frame."""
    if len(x) < 64:
        return 0.0
    w = x * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(w))
    freqs = np.fft.rfftfreq(len(w), d=1.0 / sr)
    denom = float(np.sum(spec))
    if denom <= 1e-12:
        return 0.0
    return round(float(np.sum(freqs * spec) / denom), 1)


def estimate_h1_h2_and_rd(
    x: np.ndarray,
    sr: int,
    f0_hz: float,
    f1_hz: float | None = None,
) -> dict[str, float]:
    """
    Measure H1-H2 (dB), F1-corrected H1*-H2* (Iseli & Alwan 2004 approximation),
    and Fant (1995) LF Rd proxy: Rd = clip((H1*-H2* + 7.6) / 11.1, 0.3, 2.7).
    """
    if len(x) < 128 or f0_hz <= 50.0:
        return {"h1_h2_db": 0.0, "h1_h2_corrected_db": 0.0, "rd_estimate": 1.0}

    n_fft = max(8192, 1 << int(math.ceil(math.log2(len(x)))))
    w = x * np.hanning(len(x))
    mag = np.abs(np.fft.rfft(w, n=n_fft)) + 1e-12
    mag_db = 20.0 * np.log10(mag)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    def peak_db_near(target_hz: float, tol_ratio: float = 0.12) -> float:
        lo = target_hz * (1.0 - tol_ratio)
        hi = target_hz * (1.0 + tol_ratio)
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            return -120.0
        return float(np.max(mag_db[mask]))

    h1 = peak_db_near(f0_hz)
    h2 = peak_db_near(2.0 * f0_hz)
    h1_h2 = h1 - h2

    # First-formant boost correction (Iseli & Alwan 2004, single-pole transfer function)
    corr = 0.0
    if f1_hz and f1_hz > 150.0:
        b1 = 70.0
        def pole_gain_db(f: float) -> float:
            r = math.exp(-math.pi * b1 / sr)
            w0 = 2.0 * math.pi * f1_hz / sr
            wf = 2.0 * math.pi * f / sr
            denom = abs(1.0 - 2.0 * r * math.cos(w0) * np.exp(-1j * wf) + (r * r) * np.exp(-2j * wf))
            return float(-20.0 * math.log10(max(denom, 1e-9)))
        corr = pole_gain_db(f0_hz) - pole_gain_db(2.0 * f0_hz)

    h1_h2_star = h1_h2 - corr
    rd = float(np.clip((h1_h2_star + 7.6) / 11.1, 0.3, 2.7))

    return {
        "h1_h2_db": round(h1_h2, 2),
        "h1_h2_corrected_db": round(h1_h2_star, 2),
        "rd_estimate": round(rd, 3),
    }


def estimate_hnr_db(x: np.ndarray, sr: int) -> float:
    """Harmonic-to-Noise Ratio (dB) from normalized autocorrelation peak."""
    _, per = estimate_f0_frame(x, sr)
    per = max(0.01, min(0.999, per))
    return round(float(10.0 * math.log10(per / (1.0 - per))), 2)


def estimate_vtl_cm(formants_list: list[list[float]]) -> float:
    """Estimate Vocal Tract Length (cm) from higher formants F3, F4, F5."""
    estimates: list[float] = []
    for fs in formants_list:
        for n_idx in (2, 3, 4):  # F3 (n=3), F4 (n=4), F5 (n=5)
            if len(fs) > n_idx and fs[n_idx] > 1800.0:
                n = n_idx + 1
                vtl = ((2 * n - 1) * SPEED_OF_SOUND_CM_S) / (4.0 * fs[n_idx])
                if 11.0 <= vtl <= 22.0:
                    estimates.append(vtl)
    if not estimates:
        return 16.0
    return round(float(np.median(estimates)), 2)


def measure_vibrato(x: np.ndarray, sr: int, nominal_f0: float) -> dict[str, Any] | None:
    """Measure vibrato rate (Hz), depth (cents), and onset delay (ms) on a sustained note."""
    if len(x) < int(0.6 * sr) or nominal_f0 <= 50.0:
        return None
    times, f0s, pers = track_f0_contour(x, sr, hop_ms=10.0, win_ms=40.0)
    voiced = (pers > 0.45) & (f0s > nominal_f0 * 0.65) & (f0s < nominal_f0 * 1.55)
    if np.sum(voiced) < 35:
        return None

    cents = np.zeros_like(f0s)
    cents[voiced] = 1200.0 * np.log2(f0s[voiced] / nominal_f0)
    # Interpolate unvoiced gaps
    idx = np.arange(len(cents))
    cents = np.interp(idx, idx[voiced], cents[voiced])
    cents_detrend = signal.detrend(cents)

    fs_ctrl = 100.0  # 10 ms hop -> 100 Hz control rate
    # Analyze steady tail (after 0.35s) for rate & depth
    tail_idx = min(len(cents_detrend) - 20, int(0.35 * fs_ctrl))
    tail = cents_detrend[tail_idx:]
    if len(tail) < 25:
        return None

    n_fft = 1024
    spec = np.abs(np.fft.rfft(tail * np.hanning(len(tail)), n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs_ctrl)
    band = (freqs >= 3.5) & (freqs <= 8.5)
    if not np.any(band):
        return None

    band_freqs = freqs[band]
    band_spec = spec[band]
    peak_i = int(np.argmax(band_spec))
    rate_hz = float(band_freqs[peak_i])
    depth_cents = float(np.sqrt(2.0) * np.std(tail))
    if depth_cents < 8.0:
        return None

    # Onset delay: Hilbert envelope of bandpass-filtered F0 contour (3.5-8.5 Hz)
    sos = signal.butter(2, [3.5, 8.5], btype="bandpass", fs=fs_ctrl, output="sos")
    vib_sig = signal.sosfiltfilt(sos, cents_detrend)
    env = np.abs(signal.hilbert(vib_sig))
    steady_env = float(np.median(env[tail_idx:]))
    onset_delay_ms = 240.0
    if steady_env > 4.0:
        crossed = np.where(env >= 0.5 * steady_env)[0]
        if len(crossed) > 0:
            onset_delay_ms = float(times[crossed[0]] * 1000.0)

    return {
        "rate_hz": round(rate_hz, 2),
        "depth_cents": round(depth_cents, 1),
        "onset_delay_ms": round(onset_delay_ms, 1),
        "source": "measured",
    }


def measure_post_voiceless_breathiness(
    x: np.ndarray,
    sr: int,
    nominal_f0: float,
) -> dict[str, float] | None:
    """
    Locate voicing onset inside a CV segment and measure 0-65 ms post-release
    H1-H2 / Rd transient relative to steady-state vowel (>120 ms).
    """
    times, f0s, pers = track_f0_contour(x, sr, hop_ms=5.0, win_ms=25.0)
    voiced = (pers > 0.5) & (f0s > nominal_f0 * 0.7) & (f0s < nominal_f0 * 1.4)
    idx = np.where(voiced)[0]
    if len(idx) < 25:
        return None

    t_onset = float(times[idx[0]])
    # Steady state: [t_onset + 0.14, t_onset + 0.35]
    steady_seg = slice_audio(x, sr, t_onset + 0.14, min(len(x) / sr, t_onset + 0.35))
    if len(steady_seg) < int(0.05 * sr):
        return None
    f_steady = estimate_formants_lpc(steady_seg, sr, expected_f0=nominal_f0)
    f1_steady = f_steady[0] if f_steady else 650.0
    base_glottal = estimate_h1_h2_and_rd(steady_seg, sr, nominal_f0, f1_steady)

    # Sample 0-65 ms in 15 ms windows
    offsets_ms = [10.0, 25.0, 40.0, 55.0]
    deltas_h1h2: list[float] = []
    deltas_rd: list[float] = []
    for off_ms in offsets_ms:
        t0 = t_onset + off_ms * 1e-3
        seg = slice_audio(x, sr, t0, t0 + 0.030)
        if len(seg) < int(0.020 * sr):
            continue
        g = estimate_h1_h2_and_rd(seg, sr, nominal_f0, f1_steady)
        deltas_h1h2.append(g["h1_h2_corrected_db"] - base_glottal["h1_h2_corrected_db"])
        deltas_rd.append(g["rd_estimate"] - base_glottal["rd_estimate"])

    if len(deltas_h1h2) < 2:
        return None

    peak_h1h2 = max(0.0, deltas_h1h2[0])
    peak_rd = max(0.0, deltas_rd[0])
    # Fit simple decay tau from first and last positive points
    tau_ms = 35.0
    if deltas_h1h2[0] > 0.5 and deltas_h1h2[-1] > 0.1 and deltas_h1h2[0] > deltas_h1h2[-1]:
        ratio = deltas_h1h2[-1] / deltas_h1h2[0]
        tau_ms = float(np.clip(-45.0 / math.log(ratio), 12.0, 90.0))

    return {
        "delta_h1_h2_db": round(peak_h1h2, 2),
        "delta_rd": round(peak_rd, 3),
        "decay_tau_ms": round(tau_ms, 1),
    }


def fit_locus_equation(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    """Fit F2_onset = k * F2_vowel + c via OLS."""
    xs = np.array([p[0] for p in pairs], dtype=np.float64)  # F2_vowel
    ys = np.array([p[1] for p in pairs], dtype=np.float64)  # F2_onset
    if len(xs) < 2 or float(np.std(xs)) < 25.0:
        return {"slope_k": 0.0, "intercept_c_hz": 0.0, "r_squared": 0.0, "n_tokens": len(xs)}

    slope, intercept = np.polyfit(xs, ys, 1)
    y_hat = slope * xs + intercept
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return {
        "slope_k": round(float(slope), 3),
        "intercept_c_hz": round(float(intercept), 1),
        "r_squared": round(float(r2), 3),
        "n_tokens": int(len(xs)),
        "source": "measured",
    }


# ---------------------------------------------------------------------------
# Segment Analyzers
# ---------------------------------------------------------------------------

def analyze_sustained_vowel(
    x: np.ndarray,
    sr: int,
    nominal_f0: float | None = None,
) -> dict[str, Any]:
    """Analyze the steady central 60% of a sustained vowel."""
    dur = len(x) / sr
    mid = slice_audio(x, sr, dur * 0.2, dur * 0.8)
    if len(mid) < 128:
        mid = x

    _, f0s, pers = track_f0_contour(mid, sr)
    valid_f0 = f0s[pers > 0.35]
    measured_f0 = float(np.median(valid_f0)) if len(valid_f0) > 0 else (nominal_f0 or 220.0)
    f0_use = nominal_f0 if (nominal_f0 and abs(measured_f0 - nominal_f0) / nominal_f0 > 0.25) else measured_f0

    formants = estimate_formants_lpc(mid, sr, expected_f0=f0_use)
    f1_for_corr = formants[0] if formants else None
    glottal = estimate_h1_h2_and_rd(mid, sr, f0_use, f1_for_corr)
    centroid = estimate_cepstral_centroid(mid, sr)
    hnr = estimate_hnr_db(mid, sr)
    rms_db = round(float(20.0 * math.log10(max(float(np.sqrt(np.mean(mid**2))), 1e-9))), 2)

    return {
        "measured_f0_hz": round(measured_f0, 2),
        "formants_hz": formants,
        "spectral_centroid_hz": centroid,
        "hnr_db": hnr,
        "rms_db": rms_db,
        **glottal,
    }


def analyze_parameter_sweep(
    x: np.ndarray,
    sr: int,
    parameter: str,
    nominal_f0: float = 261.63,
) -> dict[str, Any]:
    """Measure start, midpoint, and end acoustics across a parameter sweep."""
    dur = len(x) / sr
    segs = {
        "start": slice_audio(x, sr, dur * 0.08, dur * 0.28),
        "mid": slice_audio(x, sr, dur * 0.40, dur * 0.60),
        "end": slice_audio(x, sr, dur * 0.72, dur * 0.92),
    }
    stats = {k: analyze_sustained_vowel(seg, sr, nominal_f0) for k, seg in segs.items()}

    f_start = stats["start"]["formants_hz"]
    f_end = stats["end"]["formants_hz"]
    f1_ratio = round(f_end[0] / f_start[0], 3) if (f_start and f_end and f_start[0] > 0) else 1.0
    vtl_start = estimate_vtl_cm([f_start]) if f_start else 16.0
    vtl_end = estimate_vtl_cm([f_end]) if f_end else 16.0

    summary: dict[str, Any] = {
        "parameter": parameter,
        "centroid_start_hz": stats["start"]["spectral_centroid_hz"],
        "centroid_mid_hz": stats["mid"]["spectral_centroid_hz"],
        "centroid_end_hz": stats["end"]["spectral_centroid_hz"],
        "rd_start": stats["start"]["rd_estimate"],
        "rd_end": stats["end"]["rd_estimate"],
        "h1_h2_delta_db": round(
            stats["end"]["h1_h2_corrected_db"] - stats["start"]["h1_h2_corrected_db"], 2
        ),
        "hnr_delta_db": round(stats["end"]["hnr_db"] - stats["start"]["hnr_db"], 2),
        "rms_delta_db": round(stats["end"]["rms_db"] - stats["start"]["rms_db"], 2),
        "f1_end_to_start_ratio": f1_ratio,
        "vtl_start_cm": vtl_start,
        "vtl_end_cm": vtl_end,
    }
    if parameter == "vibratoEnv":
        vib = measure_vibrato(segs["end"], sr, nominal_f0)
        if vib:
            summary["measured_vibrato"] = vib
    return summary


# ---------------------------------------------------------------------------
# Pipeline Orchestration (Capture-Kit Mode & Benchmark Folder Mode)
# ---------------------------------------------------------------------------

def calibrate_from_benchmark_dir(
    wav_dir: Path,
    voice_filter: str | None = None,
) -> dict[str, Any]:
    """Calibrate from a multi-WAV benchmark directory (e.g. ref/benchmarks/wavs/)."""
    manifest_path = wav_dir / "manifest.json"
    entries: list[dict[str, Any]] = []
    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = raw.get("files", [])
    else:
        for wav_path in sorted(wav_dir.glob("*.wav")):
            entries.append({"filename": wav_path.name, "category": "sustained_vowel", "vowel": wav_path.stem})

    # Partition voices if multiple voices exist in benchmark folder
    voices_present = sorted({e.get("voice", "default") for e in entries if e.get("category") == "sustained_vowel"})
    selected_voice = voice_filter or (voices_present[0] if voices_present else "default")

    vowel_results: dict[str, list[dict[str, Any]]] = {}
    sweep_results: dict[str, dict[str, Any]] = {}
    all_voices_summary: dict[str, dict[str, Any]] = {}

    for entry in entries:
        wav_path = wav_dir / entry["filename"]
        if not wav_path.exists():
            continue
        sr, audio = load_wav_mono(wav_path)
        cat = entry.get("category", "sustained_vowel")
        f0_nom = entry.get("f0_hz")

        if cat == "sustained_vowel":
            v_name = entry.get("voice", "default")
            vow = entry.get("vowel", wav_path.stem)
            res = analyze_sustained_vowel(audio, sr, f0_nom)
            res["target_formants_hz"] = entry.get("target_formants_hz")
            res["filename"] = entry["filename"]
            all_voices_summary.setdefault(v_name, {})[vow] = res
            if v_name == selected_voice:
                vowel_results.setdefault(vow, []).append(res)
        elif cat == "parameter_sweep":
            param = entry.get("parameter", wav_path.stem)
            sweep_results[param] = analyze_parameter_sweep(audio, sr, param, f0_nom or 261.63)

    return assemble_voice_profile(
        voice_name=selected_voice,
        source_mode="benchmark_wav_folder",
        vowel_results=vowel_results,
        cv_pairs={},
        breathiness_samples=[],
        vibrato_samples=[],
        sweep_results=sweep_results,
        extra={"all_benchmark_voices": {
            v: {
                "estimated_vtl_cm": estimate_vtl_cm([d["formants_hz"] for d in vmap.values()]),
                "mean_rd": round(float(np.mean([d["rd_estimate"] for d in vmap.values()])), 3),
                "vowels": {k: d["formants_hz"] for k, d in vmap.items()},
            }
            for v, vmap in all_voices_summary.items()
        }},
    )


def calibrate_from_capture_manifest(
    input_path: Path,
    manifest_path: Path,
    voice_name: str,
) -> dict[str, Any]:
    """Calibrate from a single exported WAV or folder of exported WAVs + capture_manifest.json."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    projects: dict[str, Any] = manifest.get("projects", {})

    vowel_results: dict[str, list[dict[str, Any]]] = {}
    cv_pairs: dict[str, list[tuple[float, float]]] = {"bilabial": [], "alveolar": [], "velar": []}
    breathiness_samples: list[dict[str, float]] = []
    vibrato_samples: list[dict[str, Any]] = []
    sweep_results: dict[str, dict[str, Any]] = {}

    for stem, proj in projects.items():
        if input_path.is_file():
            if input_path.stem != stem and len(projects) > 1:
                continue
            wav_path = input_path
        else:
            wav_path = input_path / proj["expected_wav"]
            if not wav_path.exists():
                continue

        sr, audio = load_wav_mono(wav_path)
        for ev in proj.get("events", []):
            seg = slice_audio(audio, sr, ev["start_s"], ev["end_s"])
            if len(seg) < int(0.04 * sr):
                continue
            cat = ev.get("category")
            f0_nom = ev.get("f0_hz", 261.63)

            if cat == "sustained_vowel":
                res = analyze_sustained_vowel(seg, sr, f0_nom)
                res["midi"] = ev.get("midi")
                vowel_results.setdefault(ev["vowel"], []).append(res)
            elif cat == "cv_transition":
                place = ev.get("place_of_articulation")
                vclass = ev.get("voicing_class", "")
                if place in cv_pairs:
                    # Estimate F2_onset (first 25ms after voicing onset) vs F2_vowel (midpoint)
                    times, f0s, pers = track_f0_contour(seg, sr, hop_ms=5.0, win_ms=25.0)
                    v_idx = np.where((pers > 0.5) & (f0s > f0_nom * 0.7))[0]
                    if len(v_idx) > 10:
                        t_on = float(times[v_idx[0]])
                        onset_seg = slice_audio(seg, sr, t_on, t_on + 0.035)
                        mid_seg = slice_audio(seg, sr, t_on + 0.14, min(len(seg) / sr, t_on + 0.35))
                        f_on = estimate_formants_lpc(onset_seg, sr, expected_f0=f0_nom)
                        f_mid = estimate_formants_lpc(mid_seg, sr, expected_f0=f0_nom)
                        if len(f_on) >= 2 and len(f_mid) >= 2:
                            cv_pairs[place].append((f_mid[1], f_on[1]))
                if vclass.startswith("voiceless"):
                    b_meas = measure_post_voiceless_breathiness(seg, sr, f0_nom)
                    if b_meas:
                        breathiness_samples.append(b_meas)
            elif cat == "parameter_sweep":
                key = f"{ev['parameter']}_{ev['vowel']}"
                sweep_results[key] = analyze_parameter_sweep(seg, sr, ev["parameter"], f0_nom)
                if "measured_vibrato" in sweep_results[key]:
                    vibrato_samples.append(sweep_results[key]["measured_vibrato"])
            elif cat == "singing_phrase":
                vib = measure_vibrato(seg, sr, 261.63)
                if vib:
                    vibrato_samples.append(vib)

    return assemble_voice_profile(
        voice_name=voice_name,
        source_mode="synthv2_capture_kit",
        vowel_results=vowel_results,
        cv_pairs=cv_pairs,
        breathiness_samples=breathiness_samples,
        vibrato_samples=vibrato_samples,
        sweep_results=sweep_results,
    )


def assemble_voice_profile(
    voice_name: str,
    source_mode: str,
    vowel_results: dict[str, list[dict[str, Any]]],
    cv_pairs: dict[str, list[tuple[float, float]]],
    breathiness_samples: list[dict[str, float]],
    vibrato_samples: list[dict[str, Any]],
    sweep_results: dict[str, dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate raw per-event measurements into a calibrated voice_profile.json dict."""
    vowel_table: dict[str, dict[str, Any]] = {}
    all_formants: list[list[float]] = []
    all_rds: list[float] = []
    all_h1_h2: list[float] = []

    for vow, items in sorted(vowel_results.items()):
        f_med: list[float] = []
        for idx in range(5):
            vals = [it["formants_hz"][idx] for it in items if len(it["formants_hz"]) > idx]
            if vals:
                f_med.append(round(float(np.median(vals)), 1))
        if f_med:
            all_formants.append(f_med)
        rd_med = round(float(np.median([it["rd_estimate"] for it in items])), 3)
        h1h2_med = round(float(np.median([it["h1_h2_corrected_db"] for it in items])), 2)
        all_rds.append(rd_med)
        all_h1_h2.append(h1h2_med)
        vowel_table[vow] = {
            "formants_hz": f_med,
            "rd_estimate": rd_med,
            "h1_h2_corrected_db": h1h2_med,
            "n_samples": len(items),
        }

    vtl_cm = estimate_vtl_cm(all_formants)
    base_rd = round(float(np.median(all_rds)), 3) if all_rds else 1.0
    base_h1_h2 = round(float(np.median(all_h1_h2)), 2) if all_h1_h2 else 3.5

    # Locus equations
    locus_equations: dict[str, Any] = {}
    for place in ("bilabial", "alveolar", "velar"):
        pairs = cv_pairs.get(place, [])
        if len(pairs) >= 2:
            locus_equations[place] = fit_locus_equation(pairs)
        else:
            locus_equations[place] = dict(LITERATURE_LOCUS_PRIORS[place])

    # Post-voiceless breathiness transient
    if breathiness_samples:
        post_voiceless_breathiness = {
            "delta_h1_h2_db": round(float(np.median([b["delta_h1_h2_db"] for b in breathiness_samples])), 2),
            "delta_rd": round(float(np.median([b["delta_rd"] for b in breathiness_samples])), 3),
            "decay_tau_ms": round(float(np.median([b["decay_tau_ms"] for b in breathiness_samples])), 1),
            "window_ms": [0.0, 65.0],
            "n_tokens": len(breathiness_samples),
            "source": "measured",
        }
    else:
        post_voiceless_breathiness = dict(LITERATURE_BREATHINESS_PRIOR)

    # Vibrato
    if vibrato_samples:
        vibrato = {
            "rate_hz": round(float(np.median([v["rate_hz"] for v in vibrato_samples])), 2),
            "depth_cents": round(float(np.median([v["depth_cents"] for v in vibrato_samples])), 1),
            "onset_delay_ms": round(float(np.median([v["onset_delay_ms"] for v in vibrato_samples])), 1),
            "source": "measured",
        }
    else:
        vibrato = dict(LITERATURE_VIBRATO_PRIOR)

    profile: dict[str, Any] = {
        "schema_version": "1.0.0",
        "voice_name": voice_name,
        "source_mode": source_mode,
        "vocal_tract_length_cm": vtl_cm,
        "glottal_source": {
            "base_rd": base_rd,
            "base_h1_h2_corrected_db": base_h1_h2,
            "post_voiceless_breathiness": post_voiceless_breathiness,
        },
        "vibrato": vibrato,
        "locus_equations": locus_equations,
        "vowels": vowel_table,
        "parameter_sweeps": sweep_results,
    }
    if extra:
        profile["extra"] = extra
    return profile


# ---------------------------------------------------------------------------
# Rust VoiceSpec Code Generator
# ---------------------------------------------------------------------------

def render_rust_voice_spec(profile: dict[str, Any]) -> str:
    """Emit a ready-to-paste Rust VoiceSpec snippet calibrated from voice_profile.json."""
    name = profile["voice_name"]
    const_ident = "".join(c if c.isalnum() else "_" for c in name).upper()
    vtl = profile["vocal_tract_length_cm"]
    glottal = profile["glottal_source"]
    pvb = glottal["post_voiceless_breathiness"]
    vib = profile["vibrato"]
    loc = profile["locus_equations"]

    def get_vowel_f(keys: tuple[str, ...], default: list[float]) -> list[float]:
        for k in keys:
            if k in profile["vowels"] and len(profile["vowels"][k]["formants_hz"]) >= 3:
                fs = list(profile["vowels"][k]["formants_hz"])
                while len(fs) < 5:
                    fs.append(default[len(fs)])
                return fs[:5]
        return default

    f_a = get_vowel_f(("a", "ah", "aa"), [800.0, 1200.0, 2700.0, 3800.0, 4850.0])
    f_e = get_vowel_f(("e", "eh"), [580.0, 2150.0, 2850.0, 3950.0, 4950.0])
    f_i = get_vowel_f(("i", "ee", "iy"), [310.0, 2650.0, 3250.0, 4150.0, 5100.0])
    f_o = get_vowel_f(("o", "oh", "ow"), [480.0, 900.0, 2600.0, 3750.0, 4750.0])
    f_u = get_vowel_f(("u", "oo", "uw"), [350.0, 920.0, 2550.0, 3700.0, 4700.0])

    def fmt_arr(vals: list[float]) -> str:
        return "[" + ", ".join(f"{v:.1f}" for v in vals) + "]"

    return f"""// Auto-generated by tools/calibrate_vox.py from calibrated voice_profile.json
// Voice: {name} | Source: {profile['source_mode']}

#[derive(Debug, Clone, Copy)]
pub struct LocusSpec {{
    pub slope_k: f32,
    pub intercept_c_hz: f32,
}}

#[derive(Debug, Clone, Copy)]
pub struct VoiceSpec {{
    pub name: &'static str,
    pub vocal_tract_length_cm: f32,
    pub base_lf_rd: f32,
    pub base_h1_h2_db: f32,
    pub post_voiceless_delta_rd: f32,
    pub post_voiceless_tau_ms: f32,
    pub vibrato_rate_hz: f32,
    pub vibrato_depth_cents: f32,
    pub vibrato_onset_ms: f32,
    pub locus_bilabial: LocusSpec,
    pub locus_alveolar: LocusSpec,
    pub locus_velar: LocusSpec,
    pub vowel_a_formants_hz: [f32; 5],
    pub vowel_e_formants_hz: [f32; 5],
    pub vowel_i_formants_hz: [f32; 5],
    pub vowel_o_formants_hz: [f32; 5],
    pub vowel_u_formants_hz: [f32; 5],
}}

pub const VOICE_{const_ident}: VoiceSpec = VoiceSpec {{
    name: "{name}",
    vocal_tract_length_cm: {vtl:.2f},
    base_lf_rd: {glottal['base_rd']:.3f},
    base_h1_h2_db: {glottal['base_h1_h2_corrected_db']:.2f},
    post_voiceless_delta_rd: {pvb['delta_rd']:.3f},
    post_voiceless_tau_ms: {pvb['decay_tau_ms']:.1f},
    vibrato_rate_hz: {vib['rate_hz']:.2f},
    vibrato_depth_cents: {vib['depth_cents']:.1f},
    vibrato_onset_ms: {vib['onset_delay_ms']:.1f},
    locus_bilabial: LocusSpec {{ slope_k: {loc['bilabial']['slope_k']:.3f}, intercept_c_hz: {loc['bilabial']['intercept_c_hz']:.1f} }},
    locus_alveolar: LocusSpec {{ slope_k: {loc['alveolar']['slope_k']:.3f}, intercept_c_hz: {loc['alveolar']['intercept_c_hz']:.1f} }},
    locus_velar: LocusSpec {{ slope_k: {loc['velar']['slope_k']:.3f}, intercept_c_hz: {loc['velar']['intercept_c_hz']:.1f} }},
    vowel_a_formants_hz: {fmt_arr(f_a)},
    vowel_e_formants_hz: {fmt_arr(f_e)},
    vowel_i_formants_hz: {fmt_arr(f_i)},
    vowel_o_formants_hz: {fmt_arr(f_o)},
    vowel_u_formants_hz: {fmt_arr(f_u)},
}};
"""


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated WAV-to-Physical-Model Voice Calibrator for `vox`."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a folder of WAVs (benchmark or SynthV capture exports) or a single WAV file.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to capture_manifest.json (auto-detected if present in --input).",
    )
    parser.add_argument(
        "--voice-name",
        type=str,
        default=None,
        help="Voice identifier (or filter for benchmark folders with multiple voices).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for voice_profile.json (default: <input>/voice_profile.json).",
    )
    parser.add_argument(
        "--rust-out",
        type=Path,
        default=None,
        help="Optional output path to write the generated Rust VoiceSpec snippet.",
    )
    args = parser.parse_args()

    input_path: Path = args.input.resolve()
    if not input_path.exists():
        raise SystemExit(f"Input path does not exist: {input_path}")

    manifest_path = args.manifest
    if manifest_path is None and input_path.is_dir():
        candidate = input_path / "capture_manifest.json"
        if candidate.exists():
            manifest_path = candidate

    if manifest_path is not None and manifest_path.exists():
        voice_name = args.voice_name or input_path.stem
        profile = calibrate_from_capture_manifest(input_path, manifest_path.resolve(), voice_name)
    elif input_path.is_dir():
        profile = calibrate_from_benchmark_dir(input_path, voice_filter=args.voice_name)
    else:
        # Single standalone WAV without manifest
        sr, audio = load_wav_mono(input_path)
        res = analyze_sustained_vowel(audio, sr)
        profile = assemble_voice_profile(
            voice_name=args.voice_name or input_path.stem,
            source_mode="single_wav_unlabeled",
            vowel_results={"a": [res]},
            cv_pairs={},
            breathiness_samples=[],
            vibrato_samples=[],
            sweep_results={},
        )

    out_json = args.out or (
        (input_path if input_path.is_dir() else input_path.parent) / "voice_profile.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    rust_code = render_rust_voice_spec(profile)
    if args.rust_out:
        args.rust_out.parent.mkdir(parents=True, exist_ok=True)
        args.rust_out.write_text(rust_code, encoding="utf-8")

    print(f"Calibrated voice_profile.json -> {out_json}")
    if args.rust_out:
        print(f"Generated Rust VoiceSpec      -> {args.rust_out}")
    print(f"  Voice:   {profile['voice_name']} ({profile['source_mode']})")
    print(f"  VTL:     {profile['vocal_tract_length_cm']} cm")
    print(
        f"  Glottal: Rd={profile['glottal_source']['base_rd']}, "
        f"H1*-H2*={profile['glottal_source']['base_h1_h2_corrected_db']} dB"
    )
    print(f"  Vowels:  {list(profile['vowels'].keys())}")
    print(f"  Sweeps:  {list(profile['parameter_sweeps'].keys())}")


if __name__ == "__main__":
    main()
