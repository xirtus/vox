#!/usr/bin/env python3
"""
Closed-Loop Acoustic Scorer for Moan-Vox vs. Synthesizer V Studio 2 Captures.

Renders matching sustained vowels, CV transitions, and parameter sweeps via
`moan-vox bench` and compares each render against the exact timestamped slice
of the captured SynthV 2 WAVs using:
  - 7-Band Studio EQ MAE & signed (ours - ref) dB gaps
    (Sub 20-80, Warm 80-250, Mud 250-500, Body 500-1.5k, Pres 1.5k-4k, Bril 4k-8k, Air 8k-16k)
  - 1/3-Octave Spectral Envelope MAE (80 Hz - 12 kHz) in dB
  - Harmonic-by-Harmonic (H1..H16) MAE in dB
  - Formant F1-F3 error (Hz) & Spectral Centroid error (Hz)
  - H1*-H2* glottal tilt error (dB)
  - Parameter sweep deltas (tension, breathiness, gender, mouthOpening, toneShift, voicing)

Usage:
  /opt/homebrew/bin/python3.13 tools/score_vox.py [--voices natalie_2,hayden_2,ritchy_2] [--build] [--sweeps] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

VOX_ROOT = Path(__file__).resolve().parent.parent
CAPTURES_DIR = VOX_ROOT / "ref" / "captures"
BIN_PATH = VOX_ROOT / "target" / "release" / "moan-vox"

# Mapping from capture folder -> Moan-Vox voice slug, evaluation MIDI notes, and capture timing
VOICE_MAP: Dict[str, Dict[str, Any]] = {
    "natalie_2": {
        "vox_slug": "soprano_pop",
        "label": "Natalie 2 -> SopranoPop",
        "eval_midis": [60, 67, 72],  # C4, G4, C5
        "time_scale": 1.0,
        "lag_s": 0.0,
    },
    "hayden_2": {
        "vox_slug": "tenor_rock",
        "label": "Hayden 2 -> TenorRock",
        "eval_midis": [48, 55, 60],  # C3, G3, C4
        "time_scale": 1.0,
        "lag_s": 0.0,
    },
    "ritchy_2": {
        "vox_slug": "rap_chant",
        "label": "Ritchy 2 -> RapChant",
        "eval_midis": [48, 55, 60],  # C3, G3, C4
        "time_scale": 1.0,
        "lag_s": 0.0,
    },
    "sheena_2": {
        "vox_slug": "anime_soprano",
        "label": "Sheena 2 -> AnimeSoprano",
        "eval_midis": [48, 55, 60],  # C3, G3, C4 (2x tempo capture)
        "time_scale": 2.0,
        "lag_s": 0.88,
    },
    "mo_xu": {
        "vox_slug": "alto_soul",
        "label": "Mo Xu -> AltoSoul",
        "eval_midis": [48, 55, 60],
        "time_scale": 2.0,
        "lag_s": 0.82,
    },
    "kevin": {
        "vox_slug": "baritone_crooner",
        "label": "Kevin -> BaritoneCrooner",
        "eval_midis": [48, 55, 60],
        "time_scale": 2.0,
        "lag_s": 0.52,
    },
    "nyl_ii": {
        "vox_slug": "bass_choir",
        "label": "NYL II -> BassChoir",
        "eval_midis": [48, 55, 60],
        "time_scale": 2.0,
        "lag_s": 0.99,
    },
    "solaria": {
        "vox_slug": "opera_diva",
        "label": "Solaria -> OperaDiva",
        "eval_midis": [48, 55, 60],
        "time_scale": 2.0,
        "lag_s": -0.73,
    },
}

STUDIO_7_BANDS: List[Tuple[str, float, float]] = [
    ("Sub", 20.0, 80.0),
    ("Warm", 80.0, 250.0),
    ("Mud", 250.0, 500.0),
    ("Body", 500.0, 1500.0),
    ("Pres", 1500.0, 4000.0),
    ("Bril", 4000.0, 8000.0),
    ("Air", 8000.0, 16000.0),
]

# Standard ISO 1/3-octave center frequencies (80 Hz - 12.5 kHz)
THIRD_OCT_CENTERS = np.array([
    80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0,
    800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0,
    6300.0, 8000.0, 10000.0, 12500.0,
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Fast Pure-NumPy WAV Reader (PCM 16/24/32 + IEEE Float 32)
# ---------------------------------------------------------------------------

def read_wav_mono(path: Path) -> Tuple[int, np.ndarray]:
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Invalid WAV: {path}")
    pos = 12
    fmt_tag = 1
    ch = 1
    sr = 48000
    bits = 16
    raw = b""
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        sz = struct.unpack_from("<I", data, pos + 4)[0]
        pos += 8
        end = min(len(data), pos + sz)
        if cid == b"fmt " and end - pos >= 16:
            fmt_tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", data, pos)
            if fmt_tag == 0xFFFE and end - pos >= 40:
                fmt_tag = struct.unpack_from("<H", data, pos + 24)[0]
        elif cid == b"data":
            raw = data[pos:end]
        pos = end + (sz & 1)

    if fmt_tag == 1 and bits == 16:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif fmt_tag == 1 and bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        val = (b[:, 0].astype(np.int32)
               | (b[:, 1].astype(np.int32) << 8)
               | (b[:, 2].astype(np.int32) << 16))
        val = np.where(val & 0x800000, val - 0x1000000, val)
        arr = val.astype(np.float64) / 8388608.0
    elif fmt_tag == 1 and bits == 32:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif fmt_tag == 3 and bits == 32:
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    else:
        raise ValueError(f"Unsupported WAV format tag={fmt_tag} bits={bits} in {path}")

    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return int(sr), arr


def slice_steady(x: np.ndarray, sr: int, start_s: float, end_s: float, trim_frac: float = 0.20) -> np.ndarray:
    dur = end_s - start_s
    s0 = start_s + dur * trim_frac
    s1 = end_s - dur * trim_frac
    i0 = max(0, int(round(s0 * sr)))
    i1 = min(len(x), int(round(s1 * sr)))
    seg = x[i0:i1]
    if len(seg) < 1024:
        return seg
    seg = seg - np.mean(seg)
    return seg


def rms_normalize(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    return x / rms


# ---------------------------------------------------------------------------
# Spectral & Acoustic Feature Extractors (Pure NumPy)
# ---------------------------------------------------------------------------

def avg_power_spectrum(x: np.ndarray, sr: int, nfft: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Welch-averaged power spectrum of an RMS-normalized signal."""
    xn = rms_normalize(x)
    if len(xn) < nfft:
        pad = np.zeros(nfft, dtype=np.float64)
        pad[: len(xn)] = xn
        xn = pad
    hop = nfft // 4
    win = np.hanning(nfft)
    win_pow = float(np.sum(win * win))
    acc = np.zeros(nfft // 2 + 1, dtype=np.float64)
    n_frames = 0
    for s in range(0, len(xn) - nfft + 1, hop):
        spec = np.fft.rfft(xn[s : s + nfft] * win)
        acc += (spec.real * spec.real + spec.imag * spec.imag) / win_pow
        n_frames += 1
    if n_frames > 0:
        acc /= n_frames
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    return freqs, acc


def compute_7band_db(freqs: np.ndarray, psd: np.ndarray, floor_db: float = -70.0) -> np.ndarray:
    total = float(np.sum(psd)) + 1e-18
    out = np.zeros(len(STUDIO_7_BANDS), dtype=np.float64)
    for i, (_, flo, fhi) in enumerate(STUDIO_7_BANDS):
        m = (freqs >= flo) & (freqs < fhi)
        e = float(np.sum(psd[m])) / total if np.any(m) else 0.0
        db = 10.0 * math.log10(max(e, 1e-12))
        out[i] = max(db, floor_db)
    return out


def compute_third_oct_db(freqs: np.ndarray, psd: np.ndarray, floor_db: float = -70.0) -> np.ndarray:
    total = float(np.sum(psd)) + 1e-18
    factor = 2.0 ** (1.0 / 6.0)
    out = np.zeros(len(THIRD_OCT_CENTERS), dtype=np.float64)
    for i, fc in enumerate(THIRD_OCT_CENTERS):
        flo = fc / factor
        fhi = fc * factor
        m = (freqs >= flo) & (freqs < fhi)
        e = float(np.sum(psd[m])) / total if np.any(m) else 0.0
        db = 10.0 * math.log10(max(e, 1e-12))
        out[i] = max(db, floor_db)
    return out


def compute_harmonics_db(freqs: np.ndarray, psd: np.ndarray, f0_hz: float, n_harm: int = 16) -> np.ndarray:
    """Measure H1..H16 peak power in dB (relative to mean harmonic level)."""
    vals = np.full(n_harm, np.nan, dtype=np.float64)
    bw = max(18.0, f0_hz * 0.30)
    for k in range(1, n_harm + 1):
        fk = k * f0_hz
        if fk > 15500.0:
            break
        m = (freqs >= fk - bw) & (freqs <= fk + bw)
        if np.any(m):
            pk = float(np.max(psd[m]))
            vals[k - 1] = 10.0 * math.log10(max(pk, 1e-14))
    valid = np.isfinite(vals)
    if np.any(valid):
        vals[valid] -= np.mean(vals[valid])
    return vals


def compute_centroid_hz(freqs: np.ndarray, psd: np.ndarray, f_lo: float = 80.0, f_hi: float = 12000.0) -> float:
    m = (freqs >= f_lo) & (freqs <= f_hi)
    p = psd[m]
    f = freqs[m]
    tot = float(np.sum(p))
    if tot <= 1e-18:
        return 0.0
    return float(np.sum(f * p) / tot)


def levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = r[0]
    if e <= 1e-14:
        return a
    for k in range(1, order + 1):
        acc = r[k]
        for j in range(1, k):
            acc += a[j] * r[k - j]
        refl = -acc / e
        a_new = a.copy()
        for j in range(1, k):
            a_new[j] = a[j] + refl * a[k - j]
        a_new[k] = refl
        a = a_new
        e *= (1.0 - refl * refl)
        if e <= 1e-14:
            break
    return a


def estimate_formants_lpc(x: np.ndarray, sr: int, n_formants: int = 3) -> np.ndarray:
    """Estimate F1..F3 via pre-emphasized LPC on 4x-decimated signal (~12 kHz)."""
    if len(x) < 1024:
        return np.full(n_formants, np.nan)
    # Anti-alias lowpass + 4x decimate (48 kHz -> 12 kHz)
    decim = max(1, sr // 12000)
    sr_d = sr / decim
    # Simple FFT brickwall lowpass at 0.45 * sr_d
    n = len(x)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    spec[f > 0.45 * sr_d] = 0.0
    xd = np.fft.irfft(spec, n=n)[::decim]
    # Pre-emphasis
    xd = xd[1:] - 0.96 * xd[:-1]
    if len(xd) < 256:
        return np.full(n_formants, np.nan)
    # Take middle 2048 samples
    mid = len(xd) // 2
    half = min(1024, mid)
    seg = xd[mid - half : mid + half] * np.hanning(2 * half)
    order = 14
    nfft = 1 << int(math.ceil(math.log2(len(seg) * 2)))
    s = np.fft.rfft(seg, n=nfft)
    acf = np.fft.irfft(s * np.conj(s), n=nfft)[: order + 1]
    a = levinson_durbin(acf, order)
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 1e-6]
    angs = np.arctan2(np.imag(roots), np.real(roots))
    freqs = angs * (sr_d / (2.0 * math.pi))
    bws = -0.5 * (sr_d / (2.0 * math.pi)) * np.log(np.maximum(np.abs(roots), 1e-9))
    keep = (freqs >= 180.0) & (freqs <= 4600.0) & (bws < 600.0)
    freqs = np.sort(freqs[keep])
    out = np.full(n_formants, np.nan)
    k = min(n_formants, len(freqs))
    out[:k] = freqs[:k]
    return out


def compute_h1_h2_corrected(freqs: np.ndarray, psd: np.ndarray, f0_hz: float, f1_hz: float, f2_hz: float) -> float:
    """Iseli et al. (2007) F1/F2-corrected H1*-H2* in dB."""
    bw = max(16.0, f0_hz * 0.28)
    m1 = (freqs >= f0_hz - bw) & (freqs <= f0_hz + bw)
    m2 = (freqs >= 2.0 * f0_hz - bw) & (freqs <= 2.0 * f0_hz + bw)
    if not (np.any(m1) and np.any(m2)):
        return float("nan")
    h1 = 10.0 * math.log10(max(float(np.max(psd[m1])), 1e-14))
    h2 = 10.0 * math.log10(max(float(np.max(psd[m2])), 1e-14))

    def formant_boost_db(f_hz: float, fm_hz: float, b_hz: float) -> float:
        if not math.isfinite(fm_hz) or fm_hz <= 50.0:
            return 0.0
        # All-pole resonator magnitude relative to DC
        num = fm_hz * fm_hz + (0.5 * b_hz) ** 2
        den = math.hypot(fm_hz * fm_hz - f_hz * f_hz, f_hz * b_hz)
        return 20.0 * math.log10(max(num / max(den, 1e-6), 1e-6))

    b1 = 80.0
    b2 = 110.0
    corr1 = formant_boost_db(f0_hz, f1_hz, b1) + formant_boost_db(f0_hz, f2_hz, b2)
    corr2 = formant_boost_db(2.0 * f0_hz, f1_hz, b1) + formant_boost_db(2.0 * f0_hz, f2_hz, b2)
    return (h1 - corr1) - (h2 - corr2)


# ---------------------------------------------------------------------------
# Main Scoring Loop
# ---------------------------------------------------------------------------

def score_voice(
    voice_key: str,
    bin_path: Path,
    include_sweeps: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    vcfg = VOICE_MAP[voice_key]
    vdir = CAPTURES_DIR / voice_key
    manifest = json.loads((vdir / "capture_manifest.json").read_text())
    profile = json.loads((vdir / "voice_profile.json").read_text())

    sr_ref, ref_vowels_wav = read_wav_mono(vdir / "01_vowels_and_pitch_grid.wav")
    ref_dur_s = len(ref_vowels_wav) / sr_ref
    t_scale = float(vcfg.get("time_scale", 1.0))
    lag_s = float(vcfg.get("lag_s", 0.0))

    vowel_events = []
    for ev in manifest["projects"]["01_vowels_and_pitch_grid"]["events"]:
        if ev["midi"] not in vcfg["eval_midis"]:
            continue
        s0 = ev["start_s"] * t_scale + lag_s
        s1 = ev["end_s"] * t_scale + lag_s
        if s0 < 0.0 or s1 > ref_dur_s:
            continue
        seg = slice_steady(ref_vowels_wav, sr_ref, s0, s1, 0.22)
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-18)))
        if rms_db < -42.0:
            continue
        ev_copy = dict(ev)
        ev_copy["ref_start_s"] = s0
        ev_copy["ref_end_s"] = s1
        vowel_events.append(ev_copy)

    sweep_events = []
    if include_sweeps:
        sr_sw, ref_sweeps_wav = read_wav_mono(vdir / "03_all_9_parameter_sweeps.wav")
        target_params = {"tension", "breathiness", "gender", "mouthOpening", "toneShift", "voicing"}
        sweep_events = [
            ev for ev in manifest["projects"]["03_all_9_parameter_sweeps"]["events"]
            if ev["parameter"] in target_params and ev["vowel"] == "ah"
        ]

    # Map SynthV sweep parameter -> Moan-Vox control & normalized [start, end]
    SWEEP_CTRL_MAP = {
        "tension": ("tension", 0.0, 1.0),
        "breathiness": ("breathiness", 0.0, 1.0),
        "gender": ("gender", 0.0, 1.0),
        "mouthOpening": ("mouth_opening", 0.05, 1.0),
        "toneShift": ("tone_shift", 0.0, 1.0),
        "voicing": ("voicing", 1.0, 0.0),
    }

    with tempfile.TemporaryDirectory(prefix="vox_score_") as tmp:
        tmp_dir = Path(tmp)
        spec_lines = []
        for ev in vowel_events:
            arp = ev["arpabet"].upper()
            spec_lines.append(
                f"{ev['id']}|{vcfg['vox_slug']}|{ev['midi']}|{ev['duration_s']:.3f}|{arp}|1|vibrato_env=0.0;choir_voices=0.0"
            )
        for ev in sweep_events:
            arp = ev["arpabet"].upper()
            ctrl, s_val, e_val = SWEEP_CTRL_MAP[ev["parameter"]]
            spec_lines.append(
                f"{ev['id']}|{vcfg['vox_slug']}|{ev['midi']}|{ev['duration_s']:.3f}|{arp}|1|vibrato_env=0.0;choir_voices=0.0;sweep:{ctrl}:{s_val}:{e_val}"
            )

        spec_file = tmp_dir / "spec.txt"
        spec_file.write_text("\n".join(spec_lines) + "\n")
        out_dir = tmp_dir / "wavs"

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(bin_path), "bench", str(spec_file), str(out_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        render_ms = (time.perf_counter() - t0) * 1000.0

        # Score sustained vowels
        band_diffs_all = []
        third_oct_maes = []
        harm_maes = []
        cent_errs = []
        f13_errs = []
        h1h2_errs = []
        per_vowel_rows: Dict[str, List[Dict[str, Any]]] = {}
        psd_r_acc = None
        psd_o_acc = None
        freqs_ref = None
        h_r_all = []
        h_o_all = []

        for ev in vowel_events:
            ref_seg = slice_steady(ref_vowels_wav, sr_ref, ev["ref_start_s"], ev["ref_end_s"], 0.22)
            sr_o, our_wav = read_wav_mono(out_dir / f"{ev['id']}.wav")
            our_seg = slice_steady(our_wav, sr_o, 0.0, ev["duration_s"], 0.22)

            f_r, psd_r = avg_power_spectrum(ref_seg, sr_ref)
            f_o, psd_o = avg_power_spectrum(our_seg, sr_o)
            freqs_ref = f_r
            psd_r_acc = psd_r.copy() if psd_r_acc is None else psd_r_acc + psd_r
            psd_o_acc = psd_o.copy() if psd_o_acc is None else psd_o_acc + psd_o

            b7_r = compute_7band_db(f_r, psd_r)
            b7_o = compute_7band_db(f_o, psd_o)
            b7_diff = b7_o - b7_r  # signed: ours - ref

            t3_r = compute_third_oct_db(f_r, psd_r)
            t3_o = compute_third_oct_db(f_o, psd_o)
            t3_mae = float(np.mean(np.abs(t3_o - t3_r)))

            f0 = float(ev["f0_hz"])
            h_r = compute_harmonics_db(f_r, psd_r, f0, 16)
            h_o = compute_harmonics_db(f_o, psd_o, f0, 16)
            h_r_all.append(h_r)
            h_o_all.append(h_o)
            h_mask = np.isfinite(h_r) & np.isfinite(h_o)
            h_mae = float(np.mean(np.abs(h_o[h_mask] - h_r[h_mask]))) if np.any(h_mask) else float("nan")

            c_r = compute_centroid_hz(f_r, psd_r)
            c_o = compute_centroid_hz(f_o, psd_o)
            c_err = c_o - c_r

            fm_r = estimate_formants_lpc(ref_seg, sr_ref, 3)
            fm_o = estimate_formants_lpc(our_seg, sr_o, 3)
            # Use calibrated profile formants for F1/F2 correction stability
            prof_f = profile["vowels"].get(ev["vowel"], {}).get("formants_hz", [500.0, 1500.0])
            f1_ref = prof_f[0] if len(prof_f) > 0 else 500.0
            f2_ref = prof_f[1] if len(prof_f) > 1 else 1500.0
            h12_r = compute_h1_h2_corrected(f_r, psd_r, f0, f1_ref, f2_ref)
            h12_o = compute_h1_h2_corrected(f_o, psd_o, f0, f1_ref, f2_ref)
            h12_err = h12_o - h12_r

            fm_err = np.abs(fm_o - fm_r)
            if np.all(np.isfinite(fm_err)):
                f13_errs.append(fm_err)

            band_diffs_all.append(b7_diff)
            third_oct_maes.append(t3_mae)
            if math.isfinite(h_mae):
                harm_maes.append(h_mae)
            cent_errs.append(c_err)
            if math.isfinite(h12_err):
                h1h2_errs.append(h12_err)

            row = {
                "id": ev["id"],
                "vowel": ev["vowel"],
                "midi": ev["midi"],
                "b7_diff": b7_diff.tolist(),
                "b7_mae": float(np.mean(np.abs(b7_diff))),
                "b6_mae": float(np.mean(np.abs(b7_diff[1:]))),  # Warm..Air (80Hz-16kHz)
                "t3_mae": t3_mae,
                "h_mae": h_mae,
                "c_err": c_err,
                "h12_r": h12_r,
                "h12_o": h12_o,
                "h12_err": h12_err,
            }
            per_vowel_rows.setdefault(ev["vowel"], []).append(row)

        # Score sweeps if requested
        sweep_results = []
        for ev in sweep_events:
            sr_o, our_wav = read_wav_mono(out_dir / f"{ev['id']}.wav")
            # Compare first 25% (start) vs last 25% (end)
            dur = ev["duration_s"]
            r_start = slice_steady(ref_sweeps_wav, sr_sw, ev["start_s"] + 0.1, ev["start_s"] + 0.75, 0.05)
            r_end = slice_steady(ref_sweeps_wav, sr_sw, ev["end_s"] - 0.75, ev["end_s"] - 0.1, 0.05)
            o_start = slice_steady(our_wav, sr_o, 0.1, 0.75, 0.05)
            o_end = slice_steady(our_wav, sr_o, dur - 0.75, dur - 0.1, 0.05)

            fr_s, pr_s = avg_power_spectrum(r_start, sr_sw)
            fr_e, pr_e = avg_power_spectrum(r_end, sr_sw)
            fo_s, po_s = avg_power_spectrum(o_start, sr_o)
            fo_e, po_e = avg_power_spectrum(o_end, sr_o)

            ref_dc = compute_centroid_hz(fr_e, pr_e) - compute_centroid_hz(fr_s, pr_s)
            our_dc = compute_centroid_hz(fo_e, po_e) - compute_centroid_hz(fo_s, po_s)

            ref_drms = 20.0 * math.log10((np.sqrt(np.mean(r_end**2)) + 1e-9) / (np.sqrt(np.mean(r_start**2)) + 1e-9))
            our_drms = 20.0 * math.log10((np.sqrt(np.mean(o_end**2)) + 1e-9) / (np.sqrt(np.mean(o_start**2)) + 1e-9))

            prof_f = profile["vowels"]["ah"]["formants_hz"]
            ref_dh12 = (compute_h1_h2_corrected(fr_e, pr_e, ev["f0_hz"], prof_f[0], prof_f[1])
                        - compute_h1_h2_corrected(fr_s, pr_s, ev["f0_hz"], prof_f[0], prof_f[1]))
            our_dh12 = (compute_h1_h2_corrected(fo_e, po_e, ev["f0_hz"], prof_f[0], prof_f[1])
                        - compute_h1_h2_corrected(fo_s, po_s, ev["f0_hz"], prof_f[0], prof_f[1]))

            sweep_results.append({
                "parameter": ev["parameter"],
                "ref_dc": ref_dc,
                "our_dc": our_dc,
                "ref_drms": ref_drms,
                "our_drms": our_drms,
                "ref_dh12": ref_dh12,
                "our_dh12": our_dh12,
            })

    band_arr = np.array(band_diffs_all)  # (N, 7)
    mean_signed_7 = np.mean(band_arr, axis=0)
    mean_abs_7 = np.mean(np.abs(band_arr), axis=0)

    # Unbiased power-averaged Voice-Level Studio 7-Band EQ, 1/3-Octave, and H1..H16 metrics
    n_v = max(1, len(vowel_events))
    b7_voice_diff = compute_7band_db(freqs_ref, psd_o_acc / n_v) - compute_7band_db(freqs_ref, psd_r_acc / n_v)
    t3_voice_mae = float(np.mean(np.abs(
        compute_third_oct_db(freqs_ref, psd_o_acc / n_v) - compute_third_oct_db(freqs_ref, psd_r_acc / n_v)
    )))
    h_voice_diff = np.nanmean(np.array(h_o_all) - np.array(h_r_all), axis=0)
    h_voice_mae = float(np.nanmean(np.abs(h_voice_diff)))

    voice_eq_mae_7 = float(np.mean(np.abs(b7_voice_diff)))
    clip_eq_mae_7 = float(np.mean(mean_abs_7))
    f13_mean = np.mean(f13_errs, axis=0).tolist() if f13_errs else [float("nan")] * 3

    return {
        "voice_key": voice_key,
        "label": vcfg["label"],
        "n_clips": len(vowel_events),
        "render_ms": render_ms,
        "b7_voice_diff": b7_voice_diff.tolist(),
        "mean_signed_7": mean_signed_7.tolist(),
        "mean_abs_7": mean_abs_7.tolist(),
        "voice_eq_mae_7": voice_eq_mae_7,
        "clip_eq_mae_7": clip_eq_mae_7,
        "third_oct_voice_mae": t3_voice_mae,
        "third_oct_mae": float(np.mean(third_oct_maes)),
        "harm_voice_mae": h_voice_mae,
        "harm_mae": float(np.mean(harm_maes)),
        "cent_mae": float(np.mean(np.abs(cent_errs))),
        "cent_bias": float(np.mean(cent_errs)),
        "h12_mae": float(np.mean(np.abs(h1h2_errs))),
        "h12_bias": float(np.mean(h1h2_errs)),
        "f13_mae": f13_mean,
        "per_vowel": per_vowel_rows,
        "sweeps": sweep_results,
    }


def print_report(results: List[Dict[str, Any]], show_vowels: bool = False) -> None:
    band_hdr = " ".join(f"{name:>7s}" for name, _, _ in STUDIO_7_BANDS)
    print("\n" + "=" * 114)
    print("  MOAN-VOX CLOSED-LOOP ACOUSTIC PARITY REPORT (vs. Synthesizer V Studio 2 Captures)")
    print("=" * 114)
    for res in results:
        bv = res["b7_voice_diff"]
        ma = res["mean_abs_7"]
        print(f"\n[{res['label']}] ({res['n_clips']} vowel clips rendered in {res['render_ms']:.0f} ms)")
        print(f"  7-Band Studio EQ (ours - ref dB):  {band_hdr}")
        print("    Voice-Level (Mean-PSD dB)     : " + " ".join(f"{v:+7.2f}" for v in bv))
        print("    Per-Clip    (MAE  dB)         : " + " ".join(f"{v:7.2f}" for v in ma))
        print(
            f"  Summary: 7-Band EQ MAE = {res['voice_eq_mae_7']:.2f} dB (clip {res['clip_eq_mae_7']:.2f}) | "
            f"1/3-Oct MAE = {res['third_oct_voice_mae']:.2f} dB (clip {res['third_oct_mae']:.2f}) | "
            f"H1..H16 MAE = {res['harm_voice_mae']:.2f} dB (clip {res['harm_mae']:.2f})"
        )
        f13 = res["f13_mae"]
        print(
            f"           Centroid MAE = {res['cent_mae']:.0f} Hz (bias {res['cent_bias']:+.0f} Hz) | "
            f"H1*-H2* MAE = {res['h12_mae']:.2f} dB (bias {res['h12_bias']:+.2f} dB) | "
            f"F1/F2/F3 MAE = {f13[0]:.0f}/{f13[1]:.0f}/{f13[2]:.0f} Hz"
        )

        if show_vowels:
            print(f"  Per-Vowel Breakdown (ours - ref dB):")
            print(f"    {'Vowel':6s} {band_hdr} | {'7B-MAE':>6s} {'1/3Oct':>6s} {'H1-16':>6s} {'dH1H2':>6s} {'dCent':>6s}")
            for vw, rows in sorted(res["per_vowel"].items()):
                bd = np.mean([r["b7_diff"] for r in rows], axis=0)
                bmae = np.mean([r["b7_mae"] for r in rows])
                t3 = np.mean([r["t3_mae"] for r in rows])
                hm = np.mean([r["h_mae"] for r in rows])
                h12 = np.mean([r["h12_err"] for r in rows])
                ce = np.mean([r["c_err"] for r in rows])
                bstr = " ".join(f"{v:+7.2f}" for v in bd)
                print(f"    {vw:6s} {bstr} | {bmae:6.2f} {t3:6.2f} {hm:6.2f} {h12:+6.2f} {ce:+6.0f}")

        if res["sweeps"]:
            print("  Parameter Sweeps (start -> end delta, ah @ C4):")
            print(f"    {'Param':14s} | {'Ref dCent':>10s} {'Our dCent':>10s} | {'Ref dRMS':>8s} {'Our dRMS':>8s} | {'Ref dH1H2':>9s} {'Our dH1H2':>9s}")
            for sw in res["sweeps"]:
                print(
                    f"    {sw['parameter']:14s} | {sw['ref_dc']:+10.0f} {sw['our_dc']:+10.0f} | "
                    f"{sw['ref_drms']:+8.2f} {sw['our_drms']:+8.2f} | "
                    f"{sw['ref_dh12']:+9.2f} {sw['our_dh12']:+9.2f}"
                )

    # Grand average across all scored voices
    avg_veq = np.mean([r["voice_eq_mae_7"] for r in results])
    avg_ceq = np.mean([r["clip_eq_mae_7"] for r in results])
    avg_t3v = np.mean([r["third_oct_voice_mae"] for r in results])
    avg_hmv = np.mean([r["harm_voice_mae"] for r in results])
    avg_h12 = np.mean([r["h12_mae"] for r in results])
    print("\n" + "-" * 114)
    print(
        f"  GRAND AVG ({len(results)} voices): 7-Band EQ MAE = {avg_veq:.2f} dB (clip {avg_ceq:.2f}) | "
        f"1/3-Oct MAE = {avg_t3v:.2f} dB | H1..H16 MAE = {avg_hmv:.2f} dB | H1*-H2* MAE = {avg_h12:.2f} dB"
    )
    print("=" * 114 + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop acoustic scorer for Moan-Vox")
    ap.add_argument(
        "--voices",
        default="natalie_2,hayden_2,ritchy_2,sheena_2,mo_xu,kevin,nyl_ii,solaria",
        help="Comma-separated voice keys",
    )
    ap.add_argument("--build", action="store_true", help="Run `cargo build --release` before scoring")
    ap.add_argument("--sweeps", action="store_true", help="Also score parameter sweeps")
    ap.add_argument("--vowels", action="store_true", help="Print per-vowel breakdown table")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    if args.build or not BIN_PATH.exists():
        subprocess.run(["cargo", "build", "--release"], cwd=VOX_ROOT, check=True)

    voice_keys = [v.strip() for v in args.voices.split(",") if v.strip()]
    results = []
    for vk in voice_keys:
        if vk not in VOICE_MAP:
            raise SystemExit(f"Unknown voice key '{vk}'. Available: {list(VOICE_MAP.keys())}")
        results.append(score_voice(vk, BIN_PATH, include_sweeps=args.sweeps))

    print_report(results, show_vowels=args.vowels)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
