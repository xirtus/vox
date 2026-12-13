#!/usr/bin/env python3
"""
Dynamic & Temporal Parity Auditor for Moan-Vox vs. Synthesizer V Studio 2 Captures.

Audits three dynamic dimensions across all eight voice presets:
  1. All 6 Parameter Sweeps (tension, breathiness, voicing, gender, toneShift, mouthOpening)
     on both /a/ (ah) and /i/ (ee) from 03_all_9_parameter_sweeps.wav:
       - Centroid delta (Hz), start -> end
       - High-band (4-16 kHz) dB delta, start -> end
       - Iseli-corrected H1*-H2* dB delta, start -> end
       - RMS dB delta, start -> end
  2. CV Coarticulation Transitions (pa, ta, ka, sa, sha, ma, na) from
     02_cv_vcv_coarticulation_matrix.wav:
       - Consonant burst/fricative spectral centroid (Hz) & consonant-to-vowel RMS ratio (dB)
       - 0-65 ms post-voiceless breathiness (H1*-H2* transient vs. steady vowel, dB)
       - Onset attack-time (10% -> 90%, ms) & aligned envelope correlation (r)
  3. Phrase Dynamics (whisper-to-belt crescendo & rap plosives) from
     04_singing_and_rap_phrases.wav.

Outputs a crisp console comparison table and saves a structured gap report with
exact recommended parameter-scaling tweaks to:
  /Users/xmacbookm5/Projects/vox/ref/captures/phrase_gap_report.json

Usage:
  /opt/homebrew/bin/python3.13 /Users/xmacbookm5/Projects/vox/tools/score_phrases.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from score_vox import VOICE_MAP, audio_dir, score_voice

VOX_ROOT = Path(__file__).resolve().parent.parent
CAPTURES_DIR = VOX_ROOT / "ref" / "captures"
BIN_PATH = VOX_ROOT / "target" / "release" / "moan-vox"
DEFAULT_OUT_JSON = CAPTURES_DIR / "phrase_gap_report.json"

SWEEP_PARAMS: List[str] = [
    "tension",
    "breathiness",
    "voicing",
    "gender",
    "toneShift",
    "mouthOpening",
]

SWEEP_VOWELS: List[str] = ["ah", "ee"]

# Map SynthV sweep parameter -> Moan-Vox control name & normalized [start, end]
SWEEP_CTRL_MAP: Dict[str, Tuple[str, float, float]] = {
    "tension": ("tension", 0.0, 1.0),
    "breathiness": ("breathiness", 0.0, 1.0),
    "voicing": ("voicing", 1.0, 0.0),
    "gender": ("gender", 0.0, 1.0),
    "toneShift": ("tone_shift", 0.0, 1.0),
    "mouthOpening": ("mouth_opening", 0.05, 1.0),
}

CV_SYLLABLES: List[str] = ["pa", "ta", "ka", "sa", "sha", "ma", "na"]

CV_PHONEME_MAP: Dict[str, Tuple[str, str, str]] = {
    "pa": ("P", "AA", "voiceless_stop"),
    "ta": ("T", "AA", "voiceless_stop"),
    "ka": ("K", "AA", "voiceless_stop"),
    "sa": ("S", "AA", "voiceless_fricative"),
    "sha": ("SH", "AA", "voiceless_fricative"),
    "ma": ("M", "AA", "nasal"),
    "na": ("N", "AA", "nasal"),
}


# ---------------------------------------------------------------------------
# Pure-NumPy WAV I/O & Spectral / Temporal DSP Primitives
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
        val = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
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


def slice_window(x: np.ndarray, sr: int, start_s: float, end_s: float) -> np.ndarray:
    i0 = max(0, int(round(start_s * sr)))
    i1 = min(len(x), int(round(end_s * sr)))
    seg = x[i0:i1]
    if len(seg) > 16:
        seg = seg - np.mean(seg)
    return seg


def rms_val(x: np.ndarray) -> float:
    if len(x) == 0:
        return 1e-12
    return float(np.sqrt(np.mean(x * x) + 1e-18))


def rms_normalize(x: np.ndarray) -> np.ndarray:
    return x / rms_val(x)


def avg_power_spectrum(x: np.ndarray, sr: int, nfft: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Welch-averaged PSD of RMS-normalized signal. Handles short windows cleanly."""
    xn = rms_normalize(x)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    if len(xn) < 32:
        return freqs, np.full_like(freqs, 1e-18)
    if len(xn) < nfft:
        win = np.hanning(len(xn))
        win_pow = float(np.sum(win * win)) + 1e-18
        pad = np.zeros(nfft, dtype=np.float64)
        pad[: len(xn)] = xn * win
        spec = np.fft.rfft(pad)
        psd = (spec.real * spec.real + spec.imag * spec.imag) / win_pow
        return freqs, psd

    hop = nfft // 4
    win = np.hanning(nfft)
    win_pow = float(np.sum(win * win)) + 1e-18
    acc = np.zeros(nfft // 2 + 1, dtype=np.float64)
    n_frames = 0
    for s in range(0, len(xn) - nfft + 1, hop):
        spec = np.fft.rfft(xn[s : s + nfft] * win)
        acc += (spec.real * spec.real + spec.imag * spec.imag) / win_pow
        n_frames += 1
    if n_frames > 0:
        acc /= n_frames
    return freqs, acc


def compute_centroid_hz(freqs: np.ndarray, psd: np.ndarray, f_lo: float = 80.0, f_hi: float = 16000.0) -> float:
    m = (freqs >= f_lo) & (freqs <= f_hi)
    p = psd[m]
    f = freqs[m]
    tot = float(np.sum(p))
    if tot <= 1e-18:
        return 0.0
    return float(np.sum(f * p) / tot)


def compute_band_rel_db(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float, floor_db: float = -70.0) -> float:
    """Band energy relative to total spectrum power, in dB."""
    tot = float(np.sum(psd)) + 1e-18
    m = (freqs >= f_lo) & (freqs < f_hi)
    e = float(np.sum(psd[m])) / tot if np.any(m) else 0.0
    return max(10.0 * math.log10(max(e, 1e-12)), floor_db)


def compute_h1_h2_corrected(
    freqs: np.ndarray, psd: np.ndarray, f0_hz: float, f1_hz: float, f2_hz: float
) -> float:
    """Iseli et al. (2007) F1/F2-corrected H1*-H2* in dB."""
    bw = max(18.0, f0_hz * 0.28)
    m1 = (freqs >= f0_hz - bw) & (freqs <= f0_hz + bw)
    m2 = (freqs >= 2.0 * f0_hz - bw) & (freqs <= 2.0 * f0_hz + bw)
    if not (np.any(m1) and np.any(m2)):
        return float("nan")
    h1 = 10.0 * math.log10(max(float(np.max(psd[m1])), 1e-14))
    h2 = 10.0 * math.log10(max(float(np.max(psd[m2])), 1e-14))

    def formant_boost_db(f_hz: float, fm_hz: float, b_hz: float) -> float:
        if not math.isfinite(fm_hz) or fm_hz <= 50.0:
            return 0.0
        num = fm_hz * fm_hz + (0.5 * b_hz) ** 2
        den = math.hypot(fm_hz * fm_hz - f_hz * f_hz, f_hz * b_hz)
        return 20.0 * math.log10(max(num / max(den, 1e-6), 1e-6))

    b1 = 80.0
    b2 = 110.0
    corr1 = formant_boost_db(f0_hz, f1_hz, b1) + formant_boost_db(f0_hz, f2_hz, b2)
    corr2 = formant_boost_db(2.0 * f0_hz, f1_hz, b1) + formant_boost_db(2.0 * f0_hz, f2_hz, b2)
    return float((h1 - corr1) - (h2 - corr2))


def bandpass_rms_envelope(
    x: np.ndarray, sr: int, f_lo: float, f_hi: float, win_ms: float = 10.0, hop_ms: float = 2.0
) -> Tuple[np.ndarray, np.ndarray]:
    """FFT brickwall bandpass + sliding RMS envelope."""
    n = len(x)
    if n < 64:
        return np.array([0.0]), np.array([1e-12])
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    xf = np.fft.irfft(spec * mask, n=n)
    w = max(1, int(round(win_ms * 1e-3 * sr)))
    h = max(1, int(round(hop_ms * 1e-3 * sr)))
    if n <= w:
        return np.array([0.5 * n / sr]), np.array([rms_val(xf)])
    starts = np.arange(0, n - w + 1, h)
    # Vectorized cumulative sum of squares
    sq = xf * xf
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    rms = np.sqrt(np.maximum((csum[starts + w] - csum[starts]) / w, 1e-18))
    t = (starts + 0.5 * w) / sr
    return t, rms


def detect_cv_boundaries(
    seg: np.ndarray,
    sr: int,
    expected_vowel_s: float,
    steady_offset_s: Tuple[float, float] = (0.20, 0.52),
) -> Dict[str, float]:
    """
    Detect consonant onset (t_cons_start) and vowel voicing/oral-release onset (t_vowel_onset)
    within a CV clip segment `seg`.
    """
    t_all, rms_all = bandpass_rms_envelope(seg, sr, 80.0, 16000.0, win_ms=8.0, hop_ms=2.0)
    t_vow, rms_vow = bandpass_rms_envelope(seg, sr, 500.0, 1500.0, win_ms=10.0, hop_ms=2.0)

    s0 = expected_vowel_s + steady_offset_s[0]
    s1 = min(len(seg) / sr - 0.04, expected_vowel_s + steady_offset_s[1])
    st_m = (t_vow >= s0) & (t_vow <= s1)
    if not np.any(st_m):
        st_m = t_vow >= max(0.0, len(seg) / sr * 0.45)
    st_m_all = (t_all >= s0) & (t_all <= s1)
    if not np.any(st_m_all):
        st_m_all = t_all >= max(0.0, len(seg) / sr * 0.45)

    vow_steady = float(np.median(rms_vow[st_m]))
    all_steady = float(np.median(rms_all[st_m_all]))

    # Vowel onset: first crossing of 35% of steady 500-1500 Hz RMS within [-0.06, +0.18] of expected
    search_lo = max(0.0, expected_vowel_s - 0.06)
    search_hi = min(len(seg) / sr - 0.10, expected_vowel_s + 0.18)
    cand = np.where((t_vow >= search_lo) & (t_vow <= search_hi) & (rms_vow >= 0.35 * vow_steady))[0]
    if len(cand) > 0:
        tv = float(t_vow[cand[0]])
    else:
        tv = float(expected_vowel_s)

    # Consonant onset: walk backward from tv to find contiguous energy above 3.5% of steady RMS
    # (immune to previous note's decay tail!)
    idx_tv = int(np.searchsorted(t_all, tv))
    idx_min = int(np.searchsorted(t_all, max(0.0, tv - 0.22)))
    thresh = max(0.035 * all_steady, 1e-4)
    tc = max(0.0, tv - 0.08)
    if idx_tv > idx_min:
        below_run = 0
        last_above = idx_tv
        for i in range(idx_tv - 1, idx_min - 1, -1):
            if rms_all[i] >= thresh:
                last_above = i
                below_run = 0
            else:
                below_run += 1
                # Allow up to 24 ms gap (e.g. stop closure silence between burst and vowel)
                if below_run >= 12 and last_above < idx_tv - 4:
                    break
        tc = float(t_all[last_above])
        if tv - tc < 0.025:
            tc = max(0.0, tv - 0.06)

    # Vowel onset attack time: 10% -> 90% of steady 500-1500 Hz RMS around tv
    atk_lo_t = max(0.0, tv - 0.04)
    atk_hi_t = min(len(seg) / sr, tv + 0.12)
    m_atk = (t_vow >= atk_lo_t) & (t_vow <= atk_hi_t)
    t_sub = t_vow[m_atk]
    r_sub = rms_vow[m_atk]
    t10 = tv
    t90 = tv + 0.02
    if len(r_sub) > 2:
        i10 = np.where(r_sub >= 0.10 * vow_steady)[0]
        i90 = np.where(r_sub >= 0.90 * vow_steady)[0]
        if len(i10) > 0:
            t10 = float(t_sub[i10[0]])
        if len(i90) > 0:
            i90_after = i90[t_sub[i90] >= t10]
            t90 = float(t_sub[i90_after[0]]) if len(i90_after) > 0 else float(t_sub[i90[-1]])
    attack_ms = max(0.0, (t90 - t10) * 1000.0)

    return {
        "t_cons_start": tc,
        "t_vowel_onset": tv,
        "cons_dur_s": max(0.02, tv - tc),
        "attack_ms": attack_ms,
        "steady_rms": all_steady,
    }


def analyze_cv_clip(
    seg: np.ndarray,
    sr: int,
    expected_vowel_s: float,
    f0_hz: float,
    f1_hz: float,
    f2_hz: float,
    voicing_class: str,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Extract consonant centroid, C/V RMS dB, 0-65ms H1*-H2* transient, attack time, and aligned envelope."""
    b = detect_cv_boundaries(seg, sr, expected_vowel_s)
    tc = b["t_cons_start"]
    tv = b["t_vowel_onset"]

    # Consonant window: [tc, tv - 0.004] (at least 15 ms)
    c_end = max(tc + 0.015, tv - 0.004)
    c_seg = slice_window(seg, sr, tc, c_end)
    # For stops, focus spectral centroid on active burst frames (> -18 dB of consonant peak)
    if voicing_class == "voiceless_stop" and len(c_seg) > int(0.020 * sr):
        w = max(1, int(0.006 * sr))
        h = max(1, int(0.002 * sr))
        starts = np.arange(0, len(c_seg) - w + 1, h)
        frm = np.array([rms_val(c_seg[s : s + w]) for s in starts])
        pk = float(np.max(frm)) if len(frm) else 1e-12
        active = np.where(frm >= 0.125 * pk)[0]
        if len(active) > 0:
            i0 = int(starts[active[0]])
            i1 = int(starts[active[-1]] + w)
            c_burst = c_seg[i0:i1]
        else:
            c_burst = c_seg
    else:
        c_burst = c_seg

    fc, pc = avg_power_spectrum(c_burst, sr, nfft=4096)
    cons_centroid_hz = compute_centroid_hz(fc, pc, f_lo=100.0, f_hi=16000.0)
    cons_rms = rms_val(c_burst)

    # Post-consonant vowel onset 0..65 ms
    v_onset = slice_window(seg, sr, tv, tv + 0.065)
    f_on, p_on = avg_power_spectrum(v_onset, sr, nfft=4096)
    h12_onset = compute_h1_h2_corrected(f_on, p_on, f0_hz, f1_hz, f2_hz)

    # Steady vowel 200..500 ms after vowel onset
    v_st_end = min(len(seg) / sr - 0.03, tv + 0.50)
    v_st_start = min(v_st_end - 0.08, tv + 0.20)
    v_steady = slice_window(seg, sr, max(tv + 0.10, v_st_start), v_st_end)
    f_st, p_st = avg_power_spectrum(v_steady, sr, nfft=4096)
    h12_steady = compute_h1_h2_corrected(f_st, p_st, f0_hz, f1_hz, f2_hz)
    steady_rms = rms_val(v_steady)

    h12_transient_db = (
        float(h12_onset - h12_steady)
        if (math.isfinite(h12_onset) and math.isfinite(h12_steady))
        else float("nan")
    )
    cons_to_vowel_db = 20.0 * math.log10(max(cons_rms, 1e-12) / max(steady_rms, 1e-12))

    # Aligned envelope over [-120 ms, +250 ms] around tv at 5 ms grid
    grid_t = np.arange(-0.120, 0.251, 0.005)
    env = np.zeros(len(grid_t), dtype=np.float64)
    half_w = int(0.005 * sr)
    for k, dt_s in enumerate(grid_t):
        center = int(round((tv + dt_s) * sr))
        i0 = max(0, center - half_w)
        i1 = min(len(seg), center + half_w)
        if i1 > i0:
            env[k] = rms_val(seg[i0:i1]) / max(steady_rms, 1e-12)

    metrics = {
        "cons_dur_ms": b["cons_dur_s"] * 1000.0,
        "cons_centroid_hz": cons_centroid_hz,
        "cons_to_vowel_db": cons_to_vowel_db,
        "h12_onset_0_65ms_db": h12_onset,
        "h12_steady_db": h12_steady,
        "h12_transient_db": h12_transient_db,
        "attack_ms": b["attack_ms"],
    }
    return metrics, env


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    if den <= 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / den)


# ---------------------------------------------------------------------------
# Voice Auditor
# ---------------------------------------------------------------------------

# A consonant precedes the score onset. Apply the same pickup on all
# voices, including the baseline, before measuring the fixed 2.5 s interval.
PICKUP = 0.080


def rap_spec(voice_key):
    # The authored 120 BPM project uses 705600000 ticks per quarter.
    project = CAPTURES_DIR / voice_key / "04_singing_and_rap_phrases.svp"
    track = json.loads(project.read_text().rstrip("\0"))["tracks"][0]
    notes = track["mainGroup"]["notes"][-12:]
    seq = []
    for note in notes:
        consonant, vowel = note["phonemes"].upper().split()
        seconds = note["duration"] / 1411200000
        seq.append(f"{consonant}:0.065,{vowel}:{seconds - .065:.5f}")
    lane = ",".join(str(note["pitch"]) for note in notes)
    return (f"phrase_05_rap_plosives|{VOICE_MAP[voice_key]['vox_slug']}|55|{2.5 + PICKUP:.3f}|"
            f"{','.join(seq)}|1|vibrato_env=0.0;choir_voices=0.0;rap_mode=1.0|{lane}")


def envelope_metrics(ref, synth, sr):
    """PMS call analysis cadence. No time warping or fitted delay."""
    hop = round(sr * .004)
    n = min(len(ref), len(synth)) // hop
    def contour(x):
        a = np.sqrt(np.mean(x[:n*hop].reshape(n, hop)**2, axis=1))
        if np.std(a) < 1e-8:
            raise ValueError("Missing envelope dynamics")
        return a / rms_val(a)
    a, b = contour(ref), contour(synth)
    return {"env_r_4ms": float(np.corrcoef(a, b)[0, 1]),
            "relative_rms_mae_4ms": float(np.mean(np.abs(a - b)))}


def audit_voice(voice_key: str, bin_path: Path) -> Dict[str, Any]:
    vcfg = VOICE_MAP[voice_key]
    vdir = CAPTURES_DIR / voice_key
    manifest = json.loads((vdir / "capture_manifest.json").read_text())
    profile = json.loads((vdir / "voice_profile.json").read_text())

    sr_sw, ref_sw_wav = read_wav_mono(audio_dir(voice_key) / "03_all_9_parameter_sweeps.wav")
    sr_cv, ref_cv_wav = read_wav_mono(audio_dir(voice_key) / "02_cv_vcv_coarticulation_matrix.wav")
    sr_ph, ref_ph_wav = read_wav_mono(audio_dir(voice_key) / "04_singing_and_rap_phrases.wav")

    # 1. Gather 12 target sweep events (6 params x 2 vowels: ah, ee)
    sweep_events = [
        ev
        for ev in manifest["projects"]["03_all_9_parameter_sweeps"]["events"]
        if ev["parameter"] in SWEEP_PARAMS and ev["vowel"] in SWEEP_VOWELS
    ]

    # 2. Gather 7 target CV events & pre-measure SynthV consonant duration
    cv_events = [
        ev
        for ev in manifest["projects"]["02_cv_vcv_coarticulation_matrix"]["events"]
        if ev.get("syllable") in CV_SYLLABLES
    ]
    cv_ref_cache: Dict[str, Tuple[Dict[str, Any], np.ndarray, float]] = {}
    ah_f = profile["vowels"]["ah"]["formants_hz"]
    f1_ah = float(ah_f[0]) if len(ah_f) > 0 else 700.0
    f2_ah = float(ah_f[1]) if len(ah_f) > 1 else 1200.0

    for ev in cv_events:
        pad_pre = 0.25
        seg = slice_window(ref_cv_wav, sr_cv, ev["start_s"] - pad_pre, ev["end_s"])
        ref_m, ref_env = analyze_cv_clip(
            seg, sr_cv, expected_vowel_s=pad_pre, f0_hz=float(ev["f0_hz"]),
            f1_hz=f1_ah, f2_hz=f2_ah, voicing_class=ev["voicing_class"]
        )
        # Match consonant duration in moan-vox bench (clamped to realistic range)
        c_dur_s = float(np.clip(ref_m["cons_dur_ms"] / 1000.0, 0.06, 0.17))
        cv_ref_cache[ev["id"]] = (ref_m, ref_env, c_dur_s)

    # 3. Render all sweeps, CVs, and phrase probes in one fast `moan-vox bench` batch
    with tempfile.TemporaryDirectory(prefix=f"vox_phrase_{voice_key}_") as tmp:
        tmp_dir = Path(tmp)
        spec_lines: List[str] = []

        # Sweeps
        for ev in sweep_events:
            arp = ev["arpabet"].upper()
            ctrl, s_val, e_val = SWEEP_CTRL_MAP[ev["parameter"]]
            spec_lines.append(
                f"{ev['id']}|{vcfg['vox_slug']}|{ev['midi']}|{ev['duration_s']:.3f}|{arp}|1|"
                f"vibrato_env=0.0;choir_voices=0.0;sweep:{ctrl}:{s_val}:{e_val}"
            )

        # CV transitions
        for ev in cv_events:
            syl = ev["syllable"]
            c_ph, v_ph, _ = CV_PHONEME_MAP[syl]
            _, _, c_dur_s = cv_ref_cache[ev["id"]]
            v_dur_s = max(0.55, float(ev["duration_s"]) - c_dur_s)
            tot_dur = c_dur_s + v_dur_s
            spec_lines.append(
                f"{ev['id']}|{vcfg['vox_slug']}|{ev['midi']}|{tot_dur:.3f}|"
                f"{c_ph}:{c_dur_s:.3f},{v_ph}:{v_dur_s:.3f}|1|vibrato_env=0.0;choir_voices=0.0"
            )

        # Phrase 04: whisper-to-belt crescendo (G4=67, 4.0s, sweep voicing 0.15->1.0, tension 0.1->0.95, breathiness 0.85->0.08, loudness 0.2->0.95)
        spec_lines.append(
            f"phrase_04_whisper_to_belt|{vcfg['vox_slug']}|67|4.000|AA|1|"
            f"vibrato_env=0.0;choir_voices=0.0;sweep:voicing:0.15:1.0;sweep:tension:0.10:0.95;sweep:breathiness:0.85:0.08;sweep:loudness:0.20:0.95"
        )
        spec_lines.append(rap_spec(voice_key))

        spec_file = tmp_dir / "spec.txt"
        spec_file.write_text("\n".join(spec_lines) + "\n")
        out_dir = tmp_dir / "wavs"

        t0 = time.perf_counter()
        subprocess.run(
            [str(bin_path), "bench", str(spec_file), str(out_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        render_ms = (time.perf_counter() - t0) * 1000.0

        # --- Score Parameter Sweeps ---
        sweep_rows: List[Dict[str, Any]] = []
        for ev in sweep_events:
            sr_o, our_wav = read_wav_mono(out_dir / f"{ev['id']}.wav")
            dur = float(ev["duration_s"])

            r_start = slice_window(ref_sw_wav, sr_sw, ev["start_s"] + 0.15, ev["start_s"] + 0.75)
            r_end = slice_window(ref_sw_wav, sr_sw, ev["end_s"] - 0.75, ev["end_s"] - 0.15)
            o_start = slice_window(our_wav, sr_o, 0.15, 0.75)
            o_end = slice_window(our_wav, sr_o, dur - 0.75, dur - 0.15)

            fr_s, pr_s = avg_power_spectrum(r_start, sr_sw)
            fr_e, pr_e = avg_power_spectrum(r_end, sr_sw)
            fo_s, po_s = avg_power_spectrum(o_start, sr_o)
            fo_e, po_e = avg_power_spectrum(o_end, sr_o)

            ref_dc = compute_centroid_hz(fr_e, pr_e) - compute_centroid_hz(fr_s, pr_s)
            our_dc = compute_centroid_hz(fo_e, po_e) - compute_centroid_hz(fo_s, po_s)

            ref_dhi = compute_band_rel_db(fr_e, pr_e, 4000.0, 16000.0) - compute_band_rel_db(fr_s, pr_s, 4000.0, 16000.0)
            our_dhi = compute_band_rel_db(fo_e, po_e, 4000.0, 16000.0) - compute_band_rel_db(fo_s, po_s, 4000.0, 16000.0)

            prof_f = profile["vowels"].get(ev["vowel"], {}).get("formants_hz", [500.0, 1500.0])
            f1 = float(prof_f[0]) if len(prof_f) > 0 else 500.0
            f2 = float(prof_f[1]) if len(prof_f) > 1 else 1500.0
            f0 = float(ev["f0_hz"])

            ref_dh12 = (
                compute_h1_h2_corrected(fr_e, pr_e, f0, f1, f2)
                - compute_h1_h2_corrected(fr_s, pr_s, f0, f1, f2)
            )
            our_dh12 = (
                compute_h1_h2_corrected(fo_e, po_e, f0, f1, f2)
                - compute_h1_h2_corrected(fo_s, po_s, f0, f1, f2)
            )

            ref_drms = 20.0 * math.log10(rms_val(r_end) / rms_val(r_start))
            our_drms = 20.0 * math.log10(rms_val(o_end) / rms_val(o_start))

            sweep_rows.append(
                {
                    "id": ev["id"],
                    "parameter": ev["parameter"],
                    "vowel": ev["vowel"],
                    "ref_d_centroid_hz": round(ref_dc, 1),
                    "our_d_centroid_hz": round(our_dc, 1),
                    "gap_d_centroid_hz": round(our_dc - ref_dc, 1),
                    "ref_d_high_4_16k_db": round(ref_dhi, 2),
                    "our_d_high_4_16k_db": round(our_dhi, 2),
                    "gap_d_high_4_16k_db": round(our_dhi - ref_dhi, 2),
                    "ref_d_h1_h2_db": round(ref_dh12, 2) if math.isfinite(ref_dh12) else None,
                    "our_d_h1_h2_db": round(our_dh12, 2) if math.isfinite(our_dh12) else None,
                    "gap_d_h1_h2_db": round(our_dh12 - ref_dh12, 2)
                    if (math.isfinite(ref_dh12) and math.isfinite(our_dh12))
                    else None,
                    "ref_d_rms_db": round(ref_drms, 2),
                    "our_d_rms_db": round(our_drms, 2),
                    "gap_d_rms_db": round(our_drms - ref_drms, 2),
                }
            )

        # --- Score CV Coarticulation Transitions ---
        cv_rows: List[Dict[str, Any]] = []
        for ev in cv_events:
            ref_m, ref_env, c_dur_s = cv_ref_cache[ev["id"]]
            sr_o, our_wav = read_wav_mono(out_dir / f"{ev['id']}.wav")
            our_m, our_env = analyze_cv_clip(
                our_wav, sr_o, expected_vowel_s=c_dur_s, f0_hz=float(ev["f0_hz"]),
                f1_hz=f1_ah, f2_hz=f2_ah, voicing_class=ev["voicing_class"]
            )
            env_corr = pearson_corr(our_env, ref_env)
            # Log-envelope correlation (sensitive to consonant burst/frication relative to vowel)
            log_corr = pearson_corr(np.log10(our_env + 0.02), np.log10(ref_env + 0.02))

            cv_rows.append(
                {
                    "id": ev["id"],
                    "syllable": ev["syllable"],
                    "voicing_class": ev["voicing_class"],
                    "ref_cons_centroid_hz": round(ref_m["cons_centroid_hz"], 1),
                    "our_cons_centroid_hz": round(our_m["cons_centroid_hz"], 1),
                    "gap_cons_centroid_hz": round(our_m["cons_centroid_hz"] - ref_m["cons_centroid_hz"], 1),
                    "ref_cons_to_vowel_db": round(ref_m["cons_to_vowel_db"], 2),
                    "our_cons_to_vowel_db": round(our_m["cons_to_vowel_db"], 2),
                    "gap_cons_to_vowel_db": round(our_m["cons_to_vowel_db"] - ref_m["cons_to_vowel_db"], 2),
                    "ref_h12_transient_db": round(ref_m["h12_transient_db"], 2)
                    if math.isfinite(ref_m["h12_transient_db"])
                    else None,
                    "our_h12_transient_db": round(our_m["h12_transient_db"], 2)
                    if math.isfinite(our_m["h12_transient_db"])
                    else None,
                    "gap_h12_transient_db": round(our_m["h12_transient_db"] - ref_m["h12_transient_db"], 2)
                    if (math.isfinite(ref_m["h12_transient_db"]) and math.isfinite(our_m["h12_transient_db"]))
                    else None,
                    "ref_attack_ms": round(ref_m["attack_ms"], 1),
                    "our_attack_ms": round(our_m["attack_ms"], 1),
                    "gap_attack_ms": round(our_m["attack_ms"] - ref_m["attack_ms"], 1),
                    "env_corr": round(env_corr, 3),
                    "log_env_corr": round(log_corr, 3),
                }
            )

        # --- Score Phrase 04 (Whisper-to-Belt) & Phrase 05 (Rap Plosives) ---
        phrase_events = {
            ev["id"]: ev for ev in manifest["projects"]["04_singing_and_rap_phrases"]["events"]
        }
        phrases_summary: Dict[str, Any] = {}

        if "phrase_04_whisper_to_belt" in phrase_events:
            ev4 = phrase_events["phrase_04_whisper_to_belt"]
            sr_o4, our_p4 = read_wav_mono(out_dir / "phrase_04_whisper_to_belt.wav")
            r4_s = slice_window(ref_ph_wav, sr_ph, ev4["start_s"] + 0.20, ev4["start_s"] + 1.00)
            r4_e = slice_window(ref_ph_wav, sr_ph, ev4["end_s"] - 1.00, ev4["end_s"] - 0.20)
            o4_s = slice_window(our_p4, sr_o4, 0.20, 1.00)
            o4_e = slice_window(our_p4, sr_o4, 3.00, 3.80)
            fr4_s, pr4_s = avg_power_spectrum(r4_s, sr_ph)
            fr4_e, pr4_e = avg_power_spectrum(r4_e, sr_ph)
            fo4_s, po4_s = avg_power_spectrum(o4_s, sr_o4)
            fo4_e, po4_e = avg_power_spectrum(o4_e, sr_o4)
            phrases_summary["whisper_to_belt"] = {
                "ref_dyn_range_db": round(20.0 * math.log10(rms_val(r4_e) / rms_val(r4_s)), 2),
                "our_dyn_range_db": round(20.0 * math.log10(rms_val(o4_e) / rms_val(o4_s)), 2),
                "ref_d_centroid_hz": round(compute_centroid_hz(fr4_e, pr4_e) - compute_centroid_hz(fr4_s, pr4_s), 1),
                "our_d_centroid_hz": round(compute_centroid_hz(fo4_e, po4_e) - compute_centroid_hz(fo4_s, po4_s), 1),
            }

        if "phrase_05_rap_plosives" in phrase_events:
            ev5 = phrase_events["phrase_05_rap_plosives"]
            sr_o5, our_p5 = read_wav_mono(out_dir / "phrase_05_rap_plosives.wav")
            r5 = slice_window(ref_ph_wav, sr_ph, ev5["start_s"], ev5["end_s"])
            o5 = slice_window(our_p5, sr_o5, PICKUP, PICKUP + ev5["duration_s"])
            if sr_o5 != sr_ph or len(r5) != len(o5):
                raise ValueError("Rap sample count or sample rate mismatch")
            # Measure crest factor (peak/RMS dB) and 4-16 kHz high-band proportion across rap plosives
            fr5, pr5 = avg_power_spectrum(r5, sr_ph)
            fo5, po5 = avg_power_spectrum(o5, sr_o5)
            r5_crest = 20.0 * math.log10(float(np.max(np.abs(r5)) + 1e-12) / rms_val(r5))
            o5_crest = 20.0 * math.log10(float(np.max(np.abs(o5)) + 1e-12) / rms_val(o5))
            phrases_summary["rap_plosives"] = {
                **envelope_metrics(r5, o5, sr_ph),
                "ref_crest_db": round(r5_crest, 2),
                "our_crest_db": round(o5_crest, 2),
                "ref_high_4_16k_db": round(compute_band_rel_db(fr5, pr5, 4000.0, 16000.0), 2),
                "our_high_4_16k_db": round(compute_band_rel_db(fo5, po5, 4000.0, 16000.0), 2),
                "ref_centroid_hz": round(compute_centroid_hz(fr5, pr5), 1),
                "our_centroid_hz": round(compute_centroid_hz(fo5, po5), 1),
            }

    def grid(notes):
        scores = score_voice(voice_key, bin_path, midis=notes)
        return {"midi": notes, **{k: v for k, v in scores.items()
                                 if k.endswith("mae") or k.endswith("mae_7") or k == "n_clips"}}

    calibration = vcfg["eval_midis"]
    extra = sorted({48, 55, 60, 67, 72} - set(calibration))
    return {
        "vowel_grid": grid(calibration),
        "additional_pitches": grid(extra),
        "capture_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(audio_dir(voice_key).glob("0*.wav"))},
        "voice_key": voice_key,
        "audio_dir": str(audio_dir(voice_key).relative_to(VOX_ROOT)),
        "label": vcfg["label"],
        "render_ms": round(render_ms, 1),
        "sweeps": sweep_rows,
        "cv_coarticulation": cv_rows,
        "phrases": phrases_summary,
    }


# ---------------------------------------------------------------------------
# Aggregation & Automated >20% Gap Recommendation Engine
# ---------------------------------------------------------------------------

def aggregate_and_recommend(voice_results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    # 1. Aggregate Sweeps across voices by (parameter, vowel) and by parameter
    sweep_by_param_vowel: Dict[str, Dict[str, Any]] = {}
    sweep_by_param: Dict[str, Dict[str, Any]] = {}
    recommendations: List[Dict[str, Any]] = []

    for param in SWEEP_PARAMS:
        p_rows_all = []
        for vw in SWEEP_VOWELS:
            rows = [
                r
                for v in voice_results
                for r in v["sweeps"]
                if r["parameter"] == param and r["vowel"] == vw
            ]
            p_rows_all.extend(rows)
            key = f"{param}_{vw}"
            ref_dc = float(np.mean([r["ref_d_centroid_hz"] for r in rows]))
            our_dc = float(np.mean([r["our_d_centroid_hz"] for r in rows]))
            ref_dhi = float(np.mean([r["ref_d_high_4_16k_db"] for r in rows]))
            our_dhi = float(np.mean([r["our_d_high_4_16k_db"] for r in rows]))
            h12_r = [r["ref_d_h1_h2_db"] for r in rows if r["ref_d_h1_h2_db"] is not None]
            h12_o = [r["our_d_h1_h2_db"] for r in rows if r["our_d_h1_h2_db"] is not None]
            ref_dh12 = float(np.mean(h12_r)) if h12_r else float("nan")
            our_dh12 = float(np.mean(h12_o)) if h12_o else float("nan")
            ref_drms = float(np.mean([r["ref_d_rms_db"] for r in rows]))
            our_drms = float(np.mean([r["our_d_rms_db"] for r in rows]))

            sweep_by_param_vowel[key] = {
                "parameter": param,
                "vowel": vw,
                "ref_d_centroid_hz": round(ref_dc, 1),
                "our_d_centroid_hz": round(our_dc, 1),
                "gap_d_centroid_hz": round(our_dc - ref_dc, 1),
                "ref_d_high_4_16k_db": round(ref_dhi, 2),
                "our_d_high_4_16k_db": round(our_dhi, 2),
                "gap_d_high_4_16k_db": round(our_dhi - ref_dhi, 2),
                "ref_d_h1_h2_db": round(ref_dh12, 2) if math.isfinite(ref_dh12) else None,
                "our_d_h1_h2_db": round(our_dh12, 2) if math.isfinite(our_dh12) else None,
                "gap_d_h1_h2_db": round(our_dh12 - ref_dh12, 2)
                if (math.isfinite(ref_dh12) and math.isfinite(our_dh12))
                else None,
                "ref_d_rms_db": round(ref_drms, 2),
                "our_d_rms_db": round(our_drms, 2),
                "gap_d_rms_db": round(our_drms - ref_drms, 2),
            }

        # Combined across both /a/ and /i/
        ref_dc = float(np.mean([r["ref_d_centroid_hz"] for r in p_rows_all]))
        our_dc = float(np.mean([r["our_d_centroid_hz"] for r in p_rows_all]))
        ref_dhi = float(np.mean([r["ref_d_high_4_16k_db"] for r in p_rows_all]))
        our_dhi = float(np.mean([r["our_d_high_4_16k_db"] for r in p_rows_all]))
        h12_r = [r["ref_d_h1_h2_db"] for r in p_rows_all if r["ref_d_h1_h2_db"] is not None]
        h12_o = [r["our_d_h1_h2_db"] for r in p_rows_all if r["our_d_h1_h2_db"] is not None]
        ref_dh12 = float(np.mean(h12_r)) if h12_r else 0.0
        our_dh12 = float(np.mean(h12_o)) if h12_o else 0.0
        ref_drms = float(np.mean([r["ref_d_rms_db"] for r in p_rows_all]))
        our_drms = float(np.mean([r["our_d_rms_db"] for r in p_rows_all]))

        sweep_by_param[param] = {
            "ref_d_centroid_hz": round(ref_dc, 1),
            "our_d_centroid_hz": round(our_dc, 1),
            "ref_d_high_4_16k_db": round(ref_dhi, 2),
            "our_d_high_4_16k_db": round(our_dhi, 2),
            "ref_d_h1_h2_db": round(ref_dh12, 2),
            "our_d_h1_h2_db": round(our_dh12, 2),
            "ref_d_rms_db": round(ref_drms, 2),
            "our_d_rms_db": round(our_drms, 2),
        }

        # Check >20% slope mismatch on primary physical axis for each sweep
        def check_slope(metric_name: str, ref_v: float, our_v: float, min_ref_mag: float, knob_hint: str) -> None:
            if abs(ref_v) < min_ref_mag and abs(our_v) < min_ref_mag * 2.0:
                return
            if abs(ref_v) < min_ref_mag:
                # Our sweep moves significantly where SynthV barely moves
                recommendations.append(
                    {
                        "category": "parameter_sweep",
                        "target": param,
                        "metric": metric_name,
                        "ref_value": round(ref_v, 2),
                        "our_value": round(our_v, 2),
                        "rel_error_pct": None,
                        "status": "over_sensitive",
                        "recommended_tweak": f"Reduce {param} coupling on {knob_hint} (ours {our_v:+.2f} vs ref {ref_v:+.2f}).",
                    }
                )
                return
            ratio = our_v / ref_v
            rel_err = abs(ratio - 1.0)
            if rel_err > 0.20:
                scale = ref_v / our_v if abs(our_v) > 1e-6 else 0.0
                if ratio < 0.0:
                    status = "wrong_sign"
                    tweak = f"Invert/re-examine {param} polarity on {knob_hint} (ours {our_v:+.2f} vs ref {ref_v:+.2f})."
                elif ratio > 1.20:
                    status = "too_strong"
                    tweak = f"Scale {knob_hint} by {scale:.2f}x (ours {our_v:+.2f} vs ref {ref_v:+.2f}, {ratio:.2f}x target)."
                else:
                    status = "too_weak"
                    tweak = f"Scale {knob_hint} by {scale:.2f}x (ours {our_v:+.2f} vs ref {ref_v:+.2f}, {ratio:.2f}x target)."
                recommendations.append(
                    {
                        "category": "parameter_sweep",
                        "target": param,
                        "metric": metric_name,
                        "ref_value": round(ref_v, 2),
                        "our_value": round(our_v, 2),
                        "slope_ratio": round(ratio, 2),
                        "rel_error_pct": round(rel_err * 100.0, 1),
                        "status": status,
                        "recommended_tweak": tweak,
                    }
                )

        if param == "tension":
            check_slope("d_centroid_hz", ref_dc, our_dc, 120.0, "rd_base (-0.65*tension) & singer_fmt_eff (+0.25*tension)")
            check_slope("d_h1_h2_db", ref_dh12, our_dh12, 1.5, "LF Rd tension slope (-0.65 * tension)")
            check_slope("d_rms_db", ref_drms, our_drms, 2.0, "effort_gain tension exponent (2.0^(0.85 * tension))")
        elif param == "breathiness":
            check_slope("d_high_4_16k_db", ref_dhi, our_dhi, 2.0, "asp_gain breathiness coeff (0.32 * breathiness)")
            check_slope("d_h1_h2_db", ref_dh12, our_dh12, 1.5, "rd_base breathiness slope (+0.28 * breath_ctrl)")
            check_slope("d_rms_db", ref_drms, our_drms, 2.0, "effort_gain breathiness attenuation (-0.46 * breath_ctrl)")
        elif param == "voicing":
            check_slope("d_high_4_16k_db", ref_dhi, our_dhi, 2.0, "whisper aspiration HF filter / rolloff")
            if abs(our_drms - ref_drms) > 2.0:
                db_gap = ref_drms - our_drms  # negative means whisper is too loud
                lin_scale = 10.0 ** (db_gap / 20.0)
                recommendations.append(
                    {
                        "category": "parameter_sweep",
                        "target": "voicing",
                        "metric": "d_rms_db",
                        "ref_value": round(ref_drms, 2),
                        "our_value": round(our_drms, 2),
                        "gap_db": round(our_drms - ref_drms, 2),
                        "status": "whisper_too_loud" if db_gap < 0 else "whisper_too_quiet",
                        "recommended_tweak": (
                            f"Scale whisper_gain (0.085 * (1 - voicing)) by {lin_scale:.2f}x ({db_gap:+.1f} dB; "
                            f"ours {our_drms:+.2f} dB vs ref {ref_drms:+.2f} dB)."
                        ),
                    }
                )
        elif param == "gender":
            check_slope("d_centroid_hz", ref_dc, our_dc, 120.0, "effective_tract_cm gender span (base + gender * 3.5 cm)")
            check_slope("d_high_4_16k_db", ref_dhi, our_dhi, 1.5, "gender formant/tract scaling & high-band radiation")
        elif param == "toneShift":
            check_slope("d_centroid_hz", ref_dc, our_dc, 120.0, "tone_shift tilt_db (5.5*tone_shift) & rd_base (-0.38*tone_shift)")
            check_slope("d_high_4_16k_db", ref_dhi, our_dhi, 1.5, "tone_shift tilt shelf (5.5 dB * tone_shift)")
            check_slope("d_h1_h2_db", ref_dh12, our_dh12, 1.5, "rd_base tone_shift slope (-0.38 * tone_shift)")
        elif param == "mouthOpening":
            check_slope("d_centroid_hz", ref_dc, our_dc, 100.0, "jaw_factor (0.55+1.15*m) & lip_scale / tilt_db (3.5*m_dev)")
            check_slope("d_high_4_16k_db", ref_dhi, our_dhi, 1.5, "mouth_opening tilt_db (3.5 * m_dev) & lip radiation")

    # 2. Aggregate CV Coarticulation across voices by syllable
    cv_by_syl: Dict[str, Dict[str, Any]] = {}
    for syl in CV_SYLLABLES:
        rows = [r for v in voice_results for r in v["cv_coarticulation"] if r["syllable"] == syl]
        vclass = rows[0]["voicing_class"]
        ref_cc = float(np.mean([r["ref_cons_centroid_hz"] for r in rows]))
        our_cc = float(np.mean([r["our_cons_centroid_hz"] for r in rows]))
        ref_cvdb = float(np.mean([r["ref_cons_to_vowel_db"] for r in rows]))
        our_cvdb = float(np.mean([r["our_cons_to_vowel_db"] for r in rows]))
        t_r = [r["ref_h12_transient_db"] for r in rows if r["ref_h12_transient_db"] is not None]
        t_o = [r["our_h12_transient_db"] for r in rows if r["our_h12_transient_db"] is not None]
        ref_tr = float(np.mean(t_r)) if t_r else 0.0
        our_tr = float(np.mean(t_o)) if t_o else 0.0
        ref_atk = float(np.mean([r["ref_attack_ms"] for r in rows]))
        our_atk = float(np.mean([r["our_attack_ms"] for r in rows]))
        env_r = float(np.mean([r["env_corr"] for r in rows]))
        log_r = float(np.mean([r["log_env_corr"] for r in rows]))

        cv_by_syl[syl] = {
            "syllable": syl,
            "voicing_class": vclass,
            "ref_cons_centroid_hz": round(ref_cc, 1),
            "our_cons_centroid_hz": round(our_cc, 1),
            "gap_cons_centroid_hz": round(our_cc - ref_cc, 1),
            "ref_cons_to_vowel_db": round(ref_cvdb, 2),
            "our_cons_to_vowel_db": round(our_cvdb, 2),
            "gap_cons_to_vowel_db": round(our_cvdb - ref_cvdb, 2),
            "ref_h12_transient_db": round(ref_tr, 2),
            "our_h12_transient_db": round(our_tr, 2),
            "gap_h12_transient_db": round(our_tr - ref_tr, 2),
            "ref_attack_ms": round(ref_atk, 1),
            "our_attack_ms": round(our_atk, 1),
            "env_corr": round(env_r, 3),
            "log_env_corr": round(log_r, 3),
        }

        # Flag consonant centroid >20% off or consonant-to-vowel level >20% amplitude (>1.6 dB) off
        if ref_cc > 100.0 and abs(our_cc - ref_cc) / ref_cc > 0.20:
            ratio = our_cc / ref_cc
            knob_desc = (
                "nasal murmur LP / oral antiformant damping"
                if vclass == "nasal"
                else "fric_freq/burst center"
            )
            recommendations.append(
                {
                    "category": "cv_consonant_centroid",
                    "target": syl,
                    "metric": "cons_centroid_hz",
                    "ref_value": round(ref_cc, 1),
                    "our_value": round(our_cc, 1),
                    "slope_ratio": round(ratio, 2),
                    "rel_error_pct": round(abs(ratio - 1.0) * 100.0, 1),
                    "status": "too_bright" if our_cc > ref_cc else "too_dark",
                    "recommended_tweak": (
                        f"Adjust Phoneme::{CV_PHONEME_MAP[syl][0]} {knob_desc} toward "
                        f"{ref_cc:.0f} Hz (currently {our_cc:.0f} Hz, {ratio:.2f}x)."
                    ),
                }
            )

        cv_db_gap = our_cvdb - ref_cvdb
        # >20% linear amplitude corresponds to |dB| > 1.6 dB (20*log10(1.2) = 1.58 dB)
        if abs(cv_db_gap) > 2.5:
            lin_scale = 10.0 ** (-cv_db_gap / 20.0)
            recommendations.append(
                {
                    "category": "cv_consonant_level",
                    "target": syl,
                    "metric": "cons_to_vowel_db",
                    "ref_value": round(ref_cvdb, 2),
                    "our_value": round(our_cvdb, 2),
                    "gap_db": round(cv_db_gap, 2),
                    "status": "too_loud" if cv_db_gap > 0 else "too_quiet",
                    "recommended_tweak": (
                        f"Scale Phoneme::{CV_PHONEME_MAP[syl][0]} burst/frication/nasal gain by "
                        f"{lin_scale:.2f}x ({-cv_db_gap:+.1f} dB; ours {our_cvdb:+.1f} dB vs ref {ref_cvdb:+.1f} dB)."
                    ),
                }
            )

    # Check post-voiceless 0-65 ms abduction breathiness across voiceless stops & fricatives
    vl_rows = [cv_by_syl[s] for s in ["pa", "ta", "ka", "sa", "sha"]]
    ref_vl_tr = float(np.mean([r["ref_h12_transient_db"] for r in vl_rows]))
    our_vl_tr = float(np.mean([r["our_h12_transient_db"] for r in vl_rows]))
    if abs(ref_vl_tr) > 0.8 and abs(our_vl_tr - ref_vl_tr) / abs(ref_vl_tr) > 0.20:
        ratio = our_vl_tr / ref_vl_tr
        scale = ref_vl_tr / our_vl_tr if abs(our_vl_tr) > 0.1 else 0.0
        recommendations.append(
            {
                "category": "cv_abduction_breathiness",
                "target": "voiceless_onset_0_65ms",
                "metric": "h12_transient_db",
                "ref_value": round(ref_vl_tr, 2),
                "our_value": round(our_vl_tr, 2),
                "slope_ratio": round(ratio, 2),
                "rel_error_pct": round(abs(ratio - 1.0) * 100.0, 1),
                "status": "too_strong" if our_vl_tr > ref_vl_tr else "too_weak",
                "recommended_tweak": (
                    f"Scale post-voiceless abduction_env breath/Rd coupling by {scale:.2f}x "
                    f"(ours {our_vl_tr:+.2f} dB vs ref {ref_vl_tr:+.2f} dB over 0-65 ms)."
                ),
            }
        )

    return sweep_by_param_vowel, cv_by_syl, recommendations


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_tables(
    voice_results: List[Dict[str, Any]],
    sweep_summary: Dict[str, Dict[str, Any]],
    cv_summary: Dict[str, Dict[str, Any]],
    recommendations: List[Dict[str, Any]],
) -> None:
    print("\n" + "=" * 116)
    print("  MOAN-VOX DYNAMIC & TEMPORAL PARITY AUDIT (vs. Synthesizer V Studio 2)")
    print("=" * 116)

    print("\n[1] PARAMETER SWEEPS — Selected Voice Average (start -> end delta on /a/ and /i/)")
    print(
        f"  {'Param':13s} {'Vwl':3s} | {'Ref dCent':>9s} {'Our dCent':>9s} | "
        f"{'Ref d4-16k':>10s} {'Our d4-16k':>10s} | {'Ref dH1H2':>9s} {'Our dH1H2':>9s} | "
        f"{'Ref dRMS':>8s} {'Our dRMS':>8s}"
    )
    print("  " + "-" * 110)
    for param in SWEEP_PARAMS:
        for vw in SWEEP_VOWELS:
            r = sweep_summary[f"{param}_{vw}"]
            rh = f"{r['ref_d_h1_h2_db']:+9.2f}" if r["ref_d_h1_h2_db"] is not None else f"{'nan':>9s}"
            oh = f"{r['our_d_h1_h2_db']:+9.2f}" if r["our_d_h1_h2_db"] is not None else f"{'nan':>9s}"
            print(
                f"  {param:13s} {vw:3s} | {r['ref_d_centroid_hz']:+9.0f} {r['our_d_centroid_hz']:+9.0f} | "
                f"{r['ref_d_high_4_16k_db']:+10.2f} {r['our_d_high_4_16k_db']:+10.2f} | "
                f"{rh} {oh} | {r['ref_d_rms_db']:+8.2f} {r['our_d_rms_db']:+8.2f}"
            )

    print("\n[2] CV COARTICULATION TRANSITIONS — Selected Voice Average (02_cv_vcv_coarticulation_matrix.wav)")
    print(
        f"  {'Syl':4s} {'Class':19s} | {'Ref Cent':>8s} {'Our Cent':>8s} | "
        f"{'Ref C/V':>7s} {'Our C/V':>7s} | {'Ref dH12':>8s} {'Our dH12':>8s} | "
        f"{'Ref Atk':>7s} {'Our Atk':>7s} | {'Env r':>6s}"
    )
    print("  " + "-" * 112)
    for syl in CV_SYLLABLES:
        r = cv_summary[syl]
        print(
            f"  {syl:4s} {r['voicing_class']:19s} | {r['ref_cons_centroid_hz']:8.0f} {r['our_cons_centroid_hz']:8.0f} | "
            f"{r['ref_cons_to_vowel_db']:+7.1f} {r['our_cons_to_vowel_db']:+7.1f} | "
            f"{r['ref_h12_transient_db']:+8.2f} {r['our_h12_transient_db']:+8.2f} | "
            f"{r['ref_attack_ms']:6.1f}m {r['our_attack_ms']:6.1f}m | {r['env_corr']:6.3f}"
        )

    print("\n[3] SINGING & RAP PHRASE PROBES (04_singing_and_rap_phrases.wav)")
    for v in voice_results:
        ph = v["phrases"]
        w2b = ph.get("whisper_to_belt", {})
        rap = ph.get("rap_plosives", {})
        print(
            f"  {v['voice_key']:10s} | Whisper->Belt dRMS: Ref {w2b.get('ref_dyn_range_db', 0):+5.1f} vs Our {w2b.get('our_dyn_range_db', 0):+5.1f} dB, "
            f"dCent: Ref {w2b.get('ref_d_centroid_hz', 0):+5.0f} vs Our {w2b.get('our_d_centroid_hz', 0):+5.0f} Hz | "
            f"Rap Crest: Ref {rap.get('ref_crest_db', 0):4.1f} vs Our {rap.get('our_crest_db', 0):4.1f} dB"
        )

    print(f"\n[4] RECOMMENDED PARAMETER & CONSONANT TWEAKS (>20% gap flagged: {len(recommendations)})")
    for rec in recommendations:
        print(f"  - [{rec['category']}:{rec['target']}] ({rec['status']}) {rec['recommended_tweak']}")
    print("=" * 116 + "\n")


def summarize(rows):
    rap = [row["phrases"]["rap_plosives"] for row in rows]
    cv = [item for row in rows for item in row["cv_coarticulation"]]
    metrics = {key + "_mae": float(np.mean([abs(r["ref_"+key] - r["our_"+key]) for r in rap]))
               for key in ("crest_db", "high_4_16k_db", "centroid_hz")}
    metrics.update({key: float(np.mean([r[key] for r in rap]))
                    for key in ("env_r_4ms", "relative_rms_mae_4ms")})
    metrics["cv_env_r"] = float(np.mean([c["env_corr"] for c in cv]))
    metrics["cv_level_mae_db"] = float(np.mean([abs(c["gap_cons_to_vowel_db"]) for c in cv]))
    for key in ("clip_eq_mae_7", "third_oct_mae", "harm_mae", "cent_mae"):
        metrics[key] = float(np.mean([r["vowel_grid"][key] for r in rows]))
    metrics["additional_pitch_eq_mae_7"] = float(np.mean(
        [r["additional_pitches"]["clip_eq_mae_7"] for r in rows]))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Moan-Vox dynamic phrase, CV coarticulation, and sweep parity auditor")
    ap.add_argument("--before", type=Path, help="Baseline report on the same score and captures")
    ap.add_argument("--binary", type=Path, default=BIN_PATH)
    ap.add_argument("--voices", default=",".join(VOICE_MAP), help="Comma-separated voice keys")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON gap report path")
    args = ap.parse_args()

    if not args.binary.exists():
        raise SystemExit(f"Release binary not found at {args.binary}. Build with `cargo build --release` first.")

    voice_keys = [v.strip() for v in args.voices.split(",") if v.strip()]
    if args.out == DEFAULT_OUT_JSON and voice_keys != list(VOICE_MAP):
        raise SystemExit("Use --out for a partial audit to preserve the eight-voice report")
    voice_results = [audit_voice(vk, args.binary.resolve()) for vk in voice_keys]
    sweep_summary, cv_summary, recommendations = aggregate_and_recommend(voice_results)

    print_tables(voice_results, sweep_summary, cv_summary, recommendations)

    report = {
        "schema_version": "2.0.0",
        "protocol": {"additional_pitches": True, "rap_pickup_s": PICKUP, "envelope_hop_ms": 4, "seed": 2026,
                     "scope": "Calibration probes only. No blind perceptual or identity test."},
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "voices_audited": voice_keys,
        "summary": {
            "sweeps_by_param_vowel": sweep_summary,
            "cv_by_syllable": cv_summary,
            "n_recommendations": len(recommendations),
        },
        "recommendations": recommendations,
        "per_voice": voice_results,
    }
    baseline = None
    if args.before:
        baseline = json.loads(args.before.read_text())
    elif args.out == DEFAULT_OUT_JSON and args.out.exists():
        previous = json.loads(args.out.read_text())
        if previous.get("protocol") == report["protocol"]:
            baseline = {**previous, **previous.get("before", {})}
    if baseline:
        if baseline["protocol"] != report["protocol"] or baseline["voices_audited"] != voice_keys:
            raise ValueError("Baseline protocol or voice mismatch")
        for old, new in zip(baseline["per_voice"], voice_results, strict=True):
            if old["voice_key"] != new["voice_key"] or old["capture_sha256"] != new["capture_sha256"]:
                raise ValueError("Baseline reference mismatch")
        report["before"] = {k: baseline[k] for k in ("binary_sha256", "summary", "per_voice")}
        report["comparison"] = {name: summarize(rows) for name, rows in
                                [("before", baseline["per_voice"]), ("after", voice_results)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=args.out.parent, delete=False) as tmp:
        tmp.write(payload)
    Path(tmp.name).chmod(0o644)
    Path(tmp.name).replace(args.out)
    print(f"Saved structured gap report -> {args.out}")


if __name__ == "__main__":
    main()
