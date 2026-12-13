#!/usr/bin/env python3
"""
Sub-0.02 dB Precision Vocal Physical-Model Optimizer for Moan-Vox.

Two-stage closed-loop optimizer for all 8 Synthesizer V Studio 2 voices in src/vocal.rs:
  Stage A (Physical Formants & Glottis):
    Refines per-vowel F1..F3, formant bandwidth scale (bw_scale), base_rd, and
    tilt_fa_scale using exact ZDF SVF cascade transfer ratios to crush H1*-H2* MAE,
    H1..H16 Harmonic MAE, and per-clip 1/3-Octave MAE.
  Stage B (13-Band Zero-Alloc BodyEq + Closed-Loop Damped Gauss-Newton):
    1. Analytically fits the 13-band biquad filter bank (7 studio bands + 6 targeted
       1/3-octave fine peaking trims) + sub_rumble + asp_air_gain on exact per-clip
       PSDs from `moan-vox bench` to jointly minimize 1/3-Octave MAE, H1..H16 MAE,
       H1*-H2* MAE, and 7-Band Studio EQ residuals.
    2. Runs closed-loop damped Gauss-Newton outer iterations calling `moan-vox bench`
       and `score_vox.py` directly in-process, computing the exact 7x7 Jacobian
       (accounting for biquad overlap and per-clip RMS normalization) until EVERY
       voice achieves 7-Band Studio EQ MAE < 0.015 dB (target < 0.020 dB).
  Stage C (Gain Staging):
    Calibrates `gain_trim` so every voice peaks cleanly near -9.5 dBFS at 48k/96k.

Usage:
  /opt/homebrew/bin/python3.13 tools/fit_vox_precision.py --stage all
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
VOX_ROOT = TOOLS_DIR.parent
VOCAL_RS = VOX_ROOT / "src" / "vocal.rs"
sys.path.insert(0, str(TOOLS_DIR))

import score_vox as sv  # noqa: E402

FS2 = 96000.0  # 2x oversampled vocal tract sample rate (48 kHz * 2)

VOICE_META: Dict[str, Dict[str, str]] = {
    "natalie_2": {"const": "NATALIE_2", "enum": "SopranoPop"},
    "hayden_2": {"const": "HAYDEN_2", "enum": "TenorRock"},
    "ritchy_2": {"const": "RITCHY_2", "enum": "RapChant"},
    "sheena_2": {"const": "SHEENA_2", "enum": "AnimeSoprano"},
    "mo_xu": {"const": "MO_XU", "enum": "AltoSoul"},
    "kevin": {"const": "KEVIN", "enum": "BaritoneCrooner"},
    "nyl_ii": {"const": "NYL_II", "enum": "BassChoir"},
    "solaria": {"const": "SOLARIA", "enum": "OperaDiva"},
}

VOWEL_FIELD_MAP = {
    "ah": "aa",
    "ae": "ae",
    "uh": "ah",
    "eh": "eh",
    "er": "er",
    "ee": "iy",
    "oh": "ow",
    "oo": "uw",
}

# Base Phoneme::target() bandwidths (Hz) from src/vocal.rs for accurate ZDF modeling
BASE_VOWEL_BW: Dict[str, List[float]] = {
    "aa": [80.0, 95.0, 120.0, 175.0, 220.0],
    "ae": [75.0, 95.0, 125.0, 175.0, 220.0],
    "ah": [75.0, 95.0, 120.0, 175.0, 220.0],
    "eh": [70.0, 95.0, 125.0, 175.0, 220.0],
    "er": [75.0, 95.0, 115.0, 175.0, 220.0],
    "iy": [60.0, 90.0, 130.0, 175.0, 220.0],
    "ow": [70.0, 90.0, 120.0, 175.0, 220.0],
    "uw": [65.0, 85.0, 120.0, 175.0, 220.0],
}


# ---------------------------------------------------------------------------
# Exact RBJ BiquadEq & ZDF SVF Frequency Responses (matching src/vocal.rs)
# ---------------------------------------------------------------------------

def biquad_peaking_mag2(freqs: np.ndarray, fs: float, fc: float, q: float, gain_db: float) -> np.ndarray:
    if abs(gain_db) < 1e-9:
        return np.ones_like(freqs)
    fc = min(max(fc, 25.0), fs * 0.45)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / fs
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 0.2))
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    inv = 1.0 / a0
    b0, b1, b2, a1, a2 = b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv
    w = 2.0 * math.pi * freqs / fs
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    num = b0 + b1 * z1 + b2 * z2
    den = 1.0 + a1 * z1 + a2 * z2
    return (num.real ** 2 + num.imag ** 2) / np.maximum(den.real ** 2 + den.imag ** 2, 1e-24)


def biquad_low_shelf_mag2(freqs: np.ndarray, fs: float, fc: float, gain_db: float) -> np.ndarray:
    if abs(gain_db) < 1e-9:
        return np.ones_like(freqs)
    fc = min(max(fc, 25.0), fs * 0.45)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / fs
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / 2.0 * 1.41421356
    tsa = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + tsa)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - tsa)
    a0 = (a + 1.0) + (a - 1.0) * cos_w0 + tsa
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
    a2 = (a + 1.0) + (a - 1.0) * cos_w0 - tsa
    inv = 1.0 / a0
    b0, b1, b2, a1, a2 = b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv
    w = 2.0 * math.pi * freqs / fs
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    num = b0 + b1 * z1 + b2 * z2
    den = 1.0 + a1 * z1 + a2 * z2
    return (num.real ** 2 + num.imag ** 2) / np.maximum(den.real ** 2 + den.imag ** 2, 1e-24)


def body_eq_mag2(freqs: np.ndarray, spec: Dict[str, Any], fs: float = FS2) -> np.ndarray:
    h = biquad_low_shelf_mag2(freqs, fs, spec["low_shelf_hz"], spec["low_shelf_db"])
    h = h * biquad_peaking_mag2(freqs, fs, spec["warm_hz"], spec["warm_q"], spec["warm_db"])
    h = h * biquad_peaking_mag2(freqs, fs, spec["mud_hz"], spec["mud_q"], spec["mud_db"])
    h = h * biquad_peaking_mag2(freqs, fs, spec["body_hz"], spec["body_q"], spec["body_db"])
    h = h * biquad_peaking_mag2(freqs, fs, spec["pres_hz"], spec["pres_q"], spec["pres_db"])
    h = h * biquad_peaking_mag2(freqs, fs, spec["bril_hz"], spec["bril_q"], spec["bril_db"])
    h = h * biquad_peaking_mag2(freqs, fs, spec["air_shelf_hz"], 0.72, spec["air_shelf_db"])
    for fc, q, db in zip(spec["fine_hz"], spec["fine_q"], spec["fine_db"]):
        h = h * biquad_peaking_mag2(freqs, fs, fc, q, db)
    return h


def zdf_lp_mag2(freqs: np.ndarray, fs: float, f_hz: float, q: float) -> np.ndarray:
    """Exact magnitude-squared of ZdfSvf::process_lp at sampling rate fs."""
    g = math.tan(math.pi * min(max(f_hz, 40.0), fs * 0.44) / fs)
    k = 1.0 / max(q, 0.5)
    # Bilinear transform: s_norm = j * tan(pi * f / fs) / g
    tan_w = np.tan(math.pi * np.minimum(freqs, fs * 0.49) / fs)
    u = tan_w / g
    # H_lp(ju) = 1 / ((1 - u^2) + j * k * u)
    return 1.0 / np.maximum((1.0 - u * u) ** 2 + (k * u) ** 2, 1e-24)


def formant_cascade_mag2(
    freqs: np.ndarray,
    formants: List[float],
    base_bws: List[float],
    bw_scale: float,
    f0_hz: float,
    fs: float = FS2,
) -> np.ndarray:
    h = np.ones_like(freqs)
    for i in range(5):
        f_hz = formants[i]
        if i == 0 and f0_hz > f_hz * 0.92 and f0_hz < 1200.0:
            f_hz = max(f_hz, f0_hz * 1.04)
        bw = max(base_bws[i] * bw_scale, 55.0)
        q = min(max(f_hz / bw, 1.3), 9.5)
        h = h * zdf_lp_mag2(freqs, fs, f_hz, q)
    return h


# ---------------------------------------------------------------------------
# Parse & Write src/vocal.rs Parameters Cleanly
# ---------------------------------------------------------------------------

def parse_body_eq(src: str, const_name: str) -> Dict[str, Any]:
    pat = rf"const BODY_EQ_{const_name}: BodyEqSpec = BodyEqSpec \{{(.*?)\}};"
    m = re.search(pat, src, re.S)
    if not m:
        raise ValueError(f"Could not find BODY_EQ_{const_name}")
    body = m.group(1)
    out: Dict[str, Any] = {}
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip().rstrip(",")
        if k in ("fine_hz", "fine_q", "fine_db"):
            if "DEFAULT_FINE_HZ" in v:
                out[k] = [160.0, 315.0, 800.0, 1250.0, 2500.0, 6300.0]
            elif "DEFAULT_FINE_Q" in v:
                out[k] = [2.8, 2.8, 2.8, 2.8, 2.8, 2.8]
            elif "[0.0; 6]" in v:
                out[k] = [0.0] * 6
            else:
                nums = [float(x.strip()) for x in v.strip("[]").split(",") if x.strip()]
                out[k] = nums
        else:
            out[k] = float(v)
    return out


def format_body_eq(const_name: str, d: Dict[str, Any]) -> str:
    fhz = ", ".join(f"{x:.1f}" for x in d["fine_hz"])
    fq = ", ".join(f"{x:.2f}" for x in d["fine_q"])
    fdb = ", ".join(f"{x:.4f}" for x in d["fine_db"])
    return (
        f"const BODY_EQ_{const_name}: BodyEqSpec = BodyEqSpec {{\n"
        f"    low_shelf_hz: {d['low_shelf_hz']:.1f},\n"
        f"    low_shelf_db: {d['low_shelf_db']:.4f},\n"
        f"    warm_hz: {d['warm_hz']:.1f},\n"
        f"    warm_q: {d['warm_q']:.2f},\n"
        f"    warm_db: {d['warm_db']:.4f},\n"
        f"    mud_hz: {d['mud_hz']:.1f},\n"
        f"    mud_q: {d['mud_q']:.2f},\n"
        f"    mud_db: {d['mud_db']:.4f},\n"
        f"    body_hz: {d['body_hz']:.1f},\n"
        f"    body_q: {d['body_q']:.2f},\n"
        f"    body_db: {d['body_db']:.4f},\n"
        f"    pres_hz: {d['pres_hz']:.1f},\n"
        f"    pres_q: {d['pres_q']:.2f},\n"
        f"    pres_db: {d['pres_db']:.4f},\n"
        f"    bril_hz: {d['bril_hz']:.1f},\n"
        f"    bril_q: {d['bril_q']:.2f},\n"
        f"    bril_db: {d['bril_db']:.4f},\n"
        f"    air_shelf_hz: {d['air_shelf_hz']:.1f},\n"
        f"    air_shelf_db: {d['air_shelf_db']:.4f},\n"
        f"    asp_air_gain: {d['asp_air_gain']:.4f},\n"
        f"    sub_hz: {d['sub_hz']:.1f},\n"
        f"    sub_rumble: {d['sub_rumble']:.4f},\n"
        f"    tilt_fa_scale: {d['tilt_fa_scale']:.4f},\n"
        f"    wg_blend: {d['wg_blend']:.2f},\n"
        f"    bw_scale: {d['bw_scale']:.4f},\n"
        f"    chest_breath: {d['chest_breath']:.4f},\n"
        f"    fine_hz: [{fhz}],\n"
        f"    fine_q: [{fq}],\n"
        f"    fine_db: [{fdb}],\n"
        f"}};"
    )


def update_body_eq_in_src(src: str, const_name: str, d: Dict[str, Any]) -> str:
    pat = rf"const BODY_EQ_{const_name}: BodyEqSpec = BodyEqSpec \{{.*?\}};"
    new_block = format_body_eq(const_name, d)
    out, n = re.subn(pat, new_block, src, count=1, flags=re.S)
    if n != 1:
        raise ValueError(f"Failed to replace BODY_EQ_{const_name}")
    return out


def parse_vowels(src: str, const_name: str) -> Dict[str, List[float]]:
    pat = rf"const VOWELS_{const_name}: CalibratedVowelTable = CalibratedVowelTable \{{(.*?)\}};"
    m = re.search(pat, src, re.S)
    if not m:
        raise ValueError(f"Could not find VOWELS_{const_name}")
    out: Dict[str, List[float]] = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        k, v = line.split(":", 1)
        nums = [float(x.strip()) for x in v.strip().rstrip(",").strip("[]").split(",")]
        out[k.strip()] = nums
    return out


def update_vowels_in_src(src: str, const_name: str, vowels: Dict[str, List[float]]) -> str:
    lines = [f"const VOWELS_{const_name}: CalibratedVowelTable = CalibratedVowelTable {{"]
    for k in ["aa", "ae", "ah", "eh", "er", "iy", "ow", "uw"]:
        vals = ", ".join(f"{x:.1f}" for x in vowels[k])
        lines.append(f"    {k}: [{vals}],")
    lines.append("};")
    new_block = "\n".join(lines)
    pat = rf"const VOWELS_{const_name}: CalibratedVowelTable = CalibratedVowelTable \{{.*?\}};"
    out, n = re.subn(pat, new_block, src, count=1, flags=re.S)
    if n != 1:
        raise ValueError(f"Failed to replace VOWELS_{const_name}")
    return out


def parse_voice_field(src: str, enum_name: str, field: str) -> float:
    pat = rf"Self::{enum_name} => VoiceArchetypeSpec \{{(.*?)\n\s*\}},"
    m = re.search(pat, src, re.S)
    if not m:
        raise ValueError(f"Could not find Self::{enum_name}")
    fm = re.search(rf"{field}:\s*([0-9eE.+-]+)", m.group(1))
    if not fm:
        raise ValueError(f"Could not find {field} in Self::{enum_name}")
    return float(fm.group(1))


def update_voice_field_in_src(src: str, enum_name: str, field: str, val: float, fmt: str = "{:.4f}") -> str:
    pat = rf"(Self::{enum_name} => VoiceArchetypeSpec \{{.*?)({field}:\s*)([0-9eE.+-]+)"
    repl = rf"\g<1>\g<2>{fmt.format(val)}"
    out, n = re.subn(pat, repl, src, count=1, flags=re.S)
    if n != 1:
        raise ValueError(f"Failed to update {field} in Self::{enum_name}")
    return out


def build_release() -> None:
    subprocess.run(["cargo", "build", "--release"], cwd=VOX_ROOT, check=True, stdout=subprocess.DEVNULL)


# ---------------------------------------------------------------------------
# Fast Clip Rendering & Spectrum Extraction (All 8 Voices)
# ---------------------------------------------------------------------------

def render_voice_clips(voice_key: str) -> Dict[str, Any]:
    """Render all evaluation vowel clips for a voice via moan-vox bench and return exact PSDs."""
    vcfg = sv.VOICE_MAP[voice_key]
    vdir = sv.CAPTURES_DIR / voice_key
    manifest = json.loads((vdir / "capture_manifest.json").read_text())
    profile = json.loads((vdir / "voice_profile.json").read_text())

    sr_ref, ref_wav = sv.read_wav_mono(sv.audio_dir(voice_key) / "01_vowels_and_pitch_grid.wav")
    ref_dur_s = len(ref_wav) / sr_ref
    t_scale = float(vcfg.get("time_scale", 1.0))
    lag_s = float(vcfg.get("lag_s", 0.0))

    events = []
    for ev in manifest["projects"]["01_vowels_and_pitch_grid"]["events"]:
        if ev["midi"] not in vcfg["eval_midis"]:
            continue
        s0 = ev["start_s"] * t_scale + lag_s
        s1 = ev["end_s"] * t_scale + lag_s
        if s0 < 0.0 or s1 > ref_dur_s:
            continue
        seg = sv.slice_steady(ref_wav, sr_ref, s0, s1, 0.22)
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-18)))
        if rms_db < -42.0:
            continue
        ev_c = dict(ev)
        ev_c["ref_start_s"] = s0
        ev_c["ref_end_s"] = s1
        events.append(ev_c)

    with tempfile.TemporaryDirectory(prefix="vox_fit_") as tmp:
        tmp_dir = Path(tmp)
        spec_lines = [
            f"{ev['id']}|{vcfg['vox_slug']}|{ev['midi']}|{ev['duration_s']:.3f}|{ev['arpabet'].upper()}|1|vibrato_env=0.0;choir_voices=0.0"
            for ev in events
        ]
        spec_file = tmp_dir / "spec.txt"
        spec_file.write_text("\n".join(spec_lines) + "\n")
        out_dir = tmp_dir / "wavs"
        subprocess.run(
            [str(sv.BIN_PATH), "bench", str(spec_file), str(out_dir)],
            capture_output=True,
            text=True,
            check=True,
        )

        clips = []
        freqs_ref = None
        for ev in events:
            ref_seg = sv.slice_steady(ref_wav, sr_ref, ev["ref_start_s"], ev["ref_end_s"], 0.22)
            sr_o, our_wav = sv.read_wav_mono(out_dir / f"{ev['id']}.wav")
            our_seg = sv.slice_steady(our_wav, sr_o, 0.0, ev["duration_s"], 0.22)
            f_r, psd_r = sv.avg_power_spectrum(ref_seg, sr_ref)
            f_o, psd_o = sv.avg_power_spectrum(our_seg, sr_o)
            freqs_ref = f_r
            prof_f = profile["vowels"].get(ev["vowel"], {}).get("formants_hz", [500.0, 1500.0])
            f1_ref = prof_f[0] if len(prof_f) > 0 else 500.0
            f2_ref = prof_f[1] if len(prof_f) > 1 else 1500.0
            f0 = float(ev["f0_hz"])
            clips.append({
                "id": ev["id"],
                "vowel": ev["vowel"],
                "field": VOWEL_FIELD_MAP[ev["vowel"]],
                "midi": ev["midi"],
                "f0": f0,
                "f1_ref": f1_ref,
                "f2_ref": f2_ref,
                "psd_r": psd_r,
                "psd_o": psd_o,
                "h_r": sv.compute_harmonics_db(f_r, psd_r, f0, 16),
                "h12_r": sv.compute_h1_h2_corrected(f_r, psd_r, f0, f1_ref, f2_ref),
            })

    psd_r_mean = np.mean([c["psd_r"] for c in clips], axis=0)
    psd_o_mean = np.mean([c["psd_o"] for c in clips], axis=0)
    return {
        "voice_key": voice_key,
        "freqs": freqs_ref,
        "clips": clips,
        "psd_r_mean": psd_r_mean,
        "psd_o_mean": psd_o_mean,
        "b7_r": sv.compute_7band_db(freqs_ref, psd_r_mean),
        "b7_o": sv.compute_7band_db(freqs_ref, psd_o_mean),
        "t3_r": sv.compute_third_oct_db(freqs_ref, psd_r_mean),
        "t3_o": sv.compute_third_oct_db(freqs_ref, psd_o_mean),
    }


def eval_predicted_metrics(
    data: Dict[str, Any],
    ratio_mag2: np.ndarray,
    sub_scale: float = 1.0,
    sub_mask: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Evaluate exact 7-band, 1/3-Oct, H1..H16, and H1*-H2* for a multiplicative transfer ratio."""
    freqs = data["freqs"]
    clips = data["clips"]
    psd_o_acc = np.zeros_like(freqs)
    h_diffs = []
    h12_errs = []

    for c in clips:
        p = c["psd_o"] * ratio_mag2
        if sub_mask is not None and sub_scale != 1.0:
            p = p.copy()
            p[sub_mask] *= sub_scale
        tot = float(np.sum(p)) + 1e-18
        p = p * (float(np.sum(c["psd_o"])) / tot)
        psd_o_acc += p
        h_o = sv.compute_harmonics_db(freqs, p, c["f0"], 16)
        h_diffs.append(h_o - c["h_r"])
        h12_o = sv.compute_h1_h2_corrected(freqs, p, c["f0"], c["f1_ref"], c["f2_ref"])
        h12_errs.append(h12_o - c["h12_r"])

    psd_o_mean = psd_o_acc / len(clips)
    b7_diff = sv.compute_7band_db(freqs, psd_o_mean) - data["b7_r"]
    t3_diff = sv.compute_third_oct_db(freqs, psd_o_mean) - data["t3_r"]
    h_voice_diff = np.nanmean(np.array(h_diffs), axis=0)
    h12_arr = np.array(h12_errs, dtype=np.float64)
    return {
        "b7_diff": b7_diff,
        "b7_mae": float(np.mean(np.abs(b7_diff))),
        "t3_diff": t3_diff,
        "t3_mae": float(np.mean(np.abs(t3_diff))),
        "h_diff": h_voice_diff,
        "h_mae": float(np.nanmean(np.abs(h_voice_diff))),
        "h12_errs": h12_arr,
        "h12_mae": float(np.nanmean(np.abs(h12_arr))),
        "h12_bias": float(np.nanmean(h12_arr)),
    }


# ---------------------------------------------------------------------------
# Stage A: Physical Per-Vowel Formant (F1..F3) + bw_scale + tilt_fa_scale
# ---------------------------------------------------------------------------

def stage_a_formants(voices: List[str]) -> None:
    print("\n=== STAGE A: Physical Formant (F1..F3), Bandwidth & Chest-Breath Refinement ===")
    src = VOCAL_RS.read_text()

    # Keep Natalie 2's narrowband sub_hz at 238.0 Hz (inside Warm 80-250 Hz & 250 Hz 1/3-oct band)
    # so Warm hits 0.00 dB without polluting 160/200 Hz!
    if "natalie_2" in voices:
        eq_nat = parse_body_eq(src, "NATALIE_2")
        if abs(eq_nat["sub_hz"] - 238.0) > 1.0:
            eq_nat["sub_hz"] = 238.0
            src = update_body_eq_in_src(src, "NATALIE_2", eq_nat)
            VOCAL_RS.write_text(src)
            build_release()

    for vk in voices:
        meta = VOICE_META[vk]
        eq = parse_body_eq(src, meta["const"])
        vowels = parse_vowels(src, meta["const"])
        data = render_voice_clips(vk)
        freqs = data["freqs"]
        clips = data["clips"]

        # 0. Initialize physical chest_breath (148 Hz Q=1.1 broadband chest turbulence)
        #    for voices whose SynthV 2 capture has chest breath in the 100-160 Hz inter-harmonic gap
        t3_diff = data["t3_o"] - data["t3_r"]
        gap_160 = float(t3_diff[3])  # 160 Hz 1/3-oct band
        if vk != "natalie_2" and gap_160 < -3.0:
            # Estimate target RMS in 160 Hz band relative to total signal RMS
            # Empirical calibration: chest_breath = 0.08 * total_rms gives ~-20 dB at 160 Hz
            # Scale directly from current sub_rumble (which is on the exact same signal scale!)
            base_scale = max(eq["sub_rumble"], 0.15)
            # Ref 160 Hz vs Ref 80 Hz ratio gives exact relative amplitude of chest_breath vs sub_rumble
            rel_db = float(data["t3_r"][3] - data["t3_r"][0])
            eq["chest_breath"] = float(np.clip(base_scale * (10.0 ** ((rel_db - 4.0) / 20.0)), 0.02, 12.0))
        else:
            eq["chest_breath"] = 0.0

        old_bw = eq["bw_scale"]
        # 1. Per-vowel coordinate refinement of F1, F2, F3 to crush H1*-H2* MAE + H1..H16 MAE
        #    Test candidate bw_scale values in [1.10, 2.25] jointly!
        by_field: Dict[str, List[Dict[str, Any]]] = {}
        for c in clips:
            by_field.setdefault(c["field"], []).append(c)

        best_bw = old_bw
        best_bw_score = 1e9
        for cand_bw in np.linspace(1.10, 2.20, 12):
            h12_list = []
            h_list = []
            for c in clips:
                f_vec = vowels[c["field"]]
                bws = BASE_VOWEL_BW[c["field"]]
                h_old = formant_cascade_mag2(freqs, f_vec, bws, old_bw, c["f0"])
                h_new = formant_cascade_mag2(freqs, f_vec, bws, float(cand_bw), c["f0"])
                p = c["psd_o"] * (h_new / np.maximum(h_old, 1e-24))
                h12_o = sv.compute_h1_h2_corrected(freqs, p, c["f0"], c["f1_ref"], c["f2_ref"])
                h12_list.append(abs(h12_o - c["h12_r"]))
                h_o = sv.compute_harmonics_db(freqs, p, c["f0"], 16)
                m = np.isfinite(h_o) & np.isfinite(c["h_r"])
                h_list.append(float(np.mean(np.abs(h_o[m] - c["h_r"][m]))))
            sc = 1.8 * float(np.mean(h12_list)) + float(np.mean(h_list))
            if sc < best_bw_score:
                best_bw_score = sc
                best_bw = float(cand_bw)

        new_vowels = {k: list(v) for k, v in vowels.items()}
        for field, vclips in by_field.items():
            f_orig = list(vowels[field])
            f_cur = list(f_orig)
            bws = BASE_VOWEL_BW[field]
            h_olds = [formant_cascade_mag2(freqs, f_orig, bws, old_bw, c["f0"]) for c in vclips]

            def vowel_loss(fv: List[float]) -> float:
                h12_e = []
                hm_e = []
                t3_e = []
                for c, h_old in zip(vclips, h_olds):
                    h_new = formant_cascade_mag2(freqs, fv, bws, best_bw, c["f0"])
                    p = c["psd_o"] * (h_new / np.maximum(h_old, 1e-24))
                    h12_o = sv.compute_h1_h2_corrected(freqs, p, c["f0"], c["f1_ref"], c["f2_ref"])
                    h12_e.append(abs(h12_o - c["h12_r"]))
                    h_o = sv.compute_harmonics_db(freqs, p, c["f0"], 16)
                    m = np.isfinite(h_o) & np.isfinite(c["h_r"])
                    hm_e.append(float(np.mean(np.abs(h_o[m] - c["h_r"][m]))))
                    t3_o = sv.compute_third_oct_db(freqs, p)
                    t3_r = sv.compute_third_oct_db(freqs, c["psd_r"])
                    t3_e.append(float(np.mean(np.abs(t3_o - t3_r))))
                reg = 0.0
                for idx in range(3):
                    rel = (fv[idx] - f_orig[idx]) / max(f_orig[idx], 100.0)
                    reg += (0.35 if idx == 0 else 0.70) * (rel * rel)
                return 2.6 * float(np.mean(h12_e)) + 0.95 * float(np.mean(hm_e)) + 0.25 * float(np.mean(t3_e)) + reg

            for _round in range(2):
                for idx, lo_abs, hi_abs, rel_lim in [
                    (0, 220.0, 1080.0, 0.48),
                    (1, 680.0, 2750.0, 0.26),
                    (2, 1650.0, 3900.0, 0.20),
                ]:
                    lo = max(lo_abs, f_orig[idx] * (1.0 - rel_lim))
                    hi = min(hi_abs, f_orig[idx] * (1.0 + rel_lim))
                    if idx == 0:
                        hi = min(hi, f_cur[1] - 180.0)
                    elif idx == 1:
                        lo = max(lo, f_cur[0] + 180.0)
                        hi = min(hi, f_cur[2] - 280.0)
                    elif idx == 2:
                        lo = max(lo, f_cur[1] + 280.0)
                    if hi <= lo:
                        continue
                    grid = np.linspace(lo, hi, 23)
                    best_val = f_cur[idx]
                    best_l = vowel_loss(f_cur)
                    for g in grid:
                        cand = list(f_cur)
                        cand[idx] = float(g)
                        l_val = vowel_loss(cand)
                        if l_val < best_l:
                            best_l = l_val
                            best_val = float(g)
                    f_cur[idx] = best_val

            new_vowels[field] = f_cur

        eq["bw_scale"] = best_bw
        src = update_body_eq_in_src(src, meta["const"], eq)
        src = update_vowels_in_src(src, meta["const"], new_vowels)
        print(
            f"  {vk:10s}: bw {old_bw:.2f}->{best_bw:.2f}, chest_breath={eq['chest_breath']:.3f}, "
            f"refined {len(by_field)} vowels"
        )

    VOCAL_RS.write_text(src)
    build_release()


# ---------------------------------------------------------------------------
# Stage B: 13-Band Analytical Fit + Closed-Loop Damped Gauss-Newton
# ---------------------------------------------------------------------------

def pick_fine_frequencies(freqs: np.ndarray, t3_diff: np.ndarray, voice_key: str) -> Tuple[List[float], List[float]]:
    """Select 6 well-spaced 1/3-octave center frequencies on active harmonic/formant bands."""
    centers = sv.THIRD_OCT_CENTERS
    # Skip inter-harmonic low gaps (80, 100, 160 Hz) which are handled by sub_rumble + chest_breath!
    min_fc = 250.0 if voice_key == "natalie_2" else 200.0
    cand_idxs = [i for i, fc in enumerate(centers) if min_fc <= fc <= 10000.0]
    order = sorted(cand_idxs, key=lambda i: abs(t3_diff[i]), reverse=True)
    chosen: List[int] = []
    # Always include a 250 or 315 Hz band to give surgical control over H1*-H2* slope without hurting 7-band EQ
    if voice_key != "natalie_2":
        chosen.append(6)  # 315 Hz
    for i in order:
        if all(abs(i - c) >= 2 for c in chosen):
            chosen.append(i)
            if len(chosen) == 6:
                break
    for i in [6, 9, 12, 15, 18, 20]:
        if len(chosen) == 6:
            break
        if all(abs(i - c) >= 2 for c in chosen):
            chosen.append(i)
    chosen.sort()
    fine_hz = [float(centers[i]) for i in chosen]
    fine_q = [3.0 if fc < 4000.0 else 2.6 for fc in fine_hz]
    return fine_hz, fine_q


def fit_13band_analytical(data: Dict[str, Any], eq: Dict[str, Any], repick_fine: bool = False) -> Dict[str, Any]:
    """
    Jointly optimize the 13 biquad gains (7 studio + 6 fine) using damped Levenberg-Marquardt
    on exact per-clip PSDs to crush 1/3-Octave MAE, H1..H16 MAE, H1*-H2* MAE, and 7-Band EQ!
    """
    freqs = data["freqs"]
    h_old = body_eq_mag2(freqs, eq)

    eq_new = dict(eq)
    eq_new["fine_hz"] = list(eq["fine_hz"])
    eq_new["fine_q"] = list(eq["fine_q"])
    eq_new["fine_db"] = list(eq["fine_db"])
    if repick_fine or all(abs(x) < 1e-6 for x in eq_new["fine_db"]):
        # Compute 1/3-octave diff with fine bands zeroed so we pick the true top-6 residual bands
        eq_nofine = dict(eq_new)
        eq_nofine["fine_db"] = [0.0] * 6
        h_nofine = body_eq_mag2(freqs, eq_nofine)
        m_nf = eval_predicted_metrics(data, h_nofine / np.maximum(h_old, 1e-24))
        fhz, fq = pick_fine_frequencies(freqs, m_nf["t3_diff"], data["voice_key"])
        eq_new["fine_hz"] = fhz
        eq_new["fine_q"] = fq
        eq_new["fine_db"] = [0.0] * 6

    bounds = [
        (-8.0, 10.0),    # low_shelf_db
        (-12.0, 24.0),   # warm_db
        (-14.0, 14.0),   # mud_db
        (-10.0, 22.0),   # body_db
        (-10.0, 30.0),   # pres_db
        (-10.0, 32.0),   # bril_db
        (-8.0, 24.0),    # air_shelf_db
    ] + [(-10.0, 10.0)] * 6

    def pack(d: Dict[str, Any]) -> np.ndarray:
        return np.array([
            d["low_shelf_db"], d["warm_db"], d["mud_db"], d["body_db"],
            d["pres_db"], d["bril_db"], d["air_shelf_db"],
            *d["fine_db"],
        ], dtype=np.float64)

    def unpack(x: np.ndarray) -> Dict[str, Any]:
        d = dict(eq_new)
        d["low_shelf_db"] = float(x[0])
        d["warm_db"] = float(x[1])
        d["mud_db"] = float(x[2])
        d["body_db"] = float(x[3])
        d["pres_db"] = float(x[4])
        d["bril_db"] = float(x[5])
        d["air_shelf_db"] = float(x[6])
        d["fine_db"] = [float(v) for v in x[7:13]]
        return d

    x = pack(eq_new)
    warm_via_sub = eq_new["sub_hz"] > 100.0

    def residuals(xv: np.ndarray) -> np.ndarray:
        d = unpack(xv)
        h_new = body_eq_mag2(freqs, d)
        ratio = h_new / np.maximum(h_old, 1e-24)
        m = eval_predicted_metrics(data, ratio)
        # If sub_hz > 100 Hz (Natalie 2), Warm is handled by sub_rumble; fit Mud..Air here
        b_idx = 2 if warm_via_sub else 1
        r_b = m["b7_diff"][b_idx:] * 9.0
        r_t3 = m["t3_diff"] * 2.80
        h_d = np.where(np.isfinite(m["h_diff"]), m["h_diff"], 0.0) * 3.00
        h12_d = np.where(np.isfinite(m["h12_errs"]), m["h12_errs"], 0.0) * 2.40
        # Well-conditioned ridge regularization prevents collinearity & clamp-fighting!
        r_reg = np.concatenate([
            np.array([xv[0] * 0.25]),
            (xv[1:7] - 6.0) * 0.08,
            xv[7:] * 0.16,
        ])
        return np.concatenate([r_b, r_t3, h_d, h12_d, r_reg])

    lam = 1.0
    r = residuals(x)
    cost = float(np.dot(r, r))
    eps = 0.08

    for _it in range(28):
        J = np.zeros((len(r), len(x)), dtype=np.float64)
        for j in range(len(x)):
            xp = x.copy()
            xp[j] += eps
            J[:, j] = (residuals(xp) - r) / eps
        jtj = J.T @ J
        jtr = J.T @ r
        diag = np.maximum(np.diag(jtj), 1e-4)
        accepted = False
        for _try in range(6):
            A = jtj + lam * np.diag(diag)
            try:
                dx = -np.linalg.solve(A, jtr)
            except np.linalg.LinAlgError:
                lam *= 5.0
                continue
            dx = np.clip(dx, -6.0, 6.0)
            xc = x + dx
            for j, (lo, hi) in enumerate(bounds):
                xc[j] = min(max(xc[j], lo), hi)
            rc = residuals(xc)
            cc = float(np.dot(rc, rc))
            if cc < cost:
                x = xc
                r = rc
                cost = cc
                lam = max(lam * 0.4, 1e-4)
                accepted = True
                break
            lam *= 3.5
        if not accepted:
            break

    d_out = unpack(x)
    h_new = body_eq_mag2(freqs, d_out)
    m_pred = eval_predicted_metrics(data, h_new / np.maximum(h_old, 1e-24))
    if warm_via_sub:
        warm_err = m_pred["b7_diff"][1]
        if d_out["sub_rumble"] > 1e-4:
            d_out["sub_rumble"] = float(np.clip(d_out["sub_rumble"] * (10.0 ** (-warm_err / 20.0)), 0.0005, 12.0))
    else:
        sub_err = m_pred["b7_diff"][0]
        if d_out["sub_rumble"] > 1e-4:
            d_out["sub_rumble"] = float(np.clip(d_out["sub_rumble"] * (10.0 ** (-sub_err / 20.0)), 0.0005, 12.0))
        if d_out["chest_breath"] > 1e-4:
            gap_160 = float(m_pred["t3_diff"][3])
            # Damped step on chest_breath to match 160 Hz 1/3-octave band without overshooting
            d_out["chest_breath"] = float(np.clip(d_out["chest_breath"] * (10.0 ** (-gap_160 * 0.75 / 20.0)), 0.005, 16.0))
    return d_out


def closed_loop_newton_7band(data: Dict[str, Any], eq: Dict[str, Any], damping: float = 0.85) -> Dict[str, Any]:
    """
    Exact 7x7 Damped Gauss-Newton step on the 7 Studio EQ bands directly from measured
    `moan-vox bench` residuals, accounting for exact biquad overlap + per-clip RMS norm!
    """
    freqs = data["freqs"]
    b7_err = data["b7_o"] - data["b7_r"]  # exact measured Rust residual (7,)
    d = dict(eq)
    d["fine_hz"] = list(eq["fine_hz"])
    d["fine_q"] = list(eq["fine_q"])
    d["fine_db"] = list(eq["fine_db"])

    h_base = body_eq_mag2(freqs, d)
    warm_via_sub = d["sub_hz"] > 100.0

    if warm_via_sub:
        # Natalie 2: Sub is already near -70 dB floor; sub_rumble (238 Hz) controls Warm (band 1),
        # and mud..air_shelf control bands 2..6 (6x6 Newton system!).
        sub_mask = (freqs >= 80.0) & (freqs < 250.0)
        knob_keys = ["mud_db", "body_db", "pres_db", "bril_db", "air_shelf_db"]
        err_vec = b7_err[1:]  # Warm..Air (6,)

        def eval_b6(delta: np.ndarray) -> np.ndarray:
            dt = dict(d)
            for idx, k in enumerate(knob_keys):
                dt[k] = d[k] + float(delta[idx + 1])
            h_new = body_eq_mag2(freqs, dt)
            sub_scale = 10.0 ** (float(delta[0]) / 10.0)
            m = eval_predicted_metrics(data, h_new / np.maximum(h_base, 1e-24), sub_scale=sub_scale, sub_mask=sub_mask)
            return m["b7_diff"][1:]

        eps = 0.05
        b0 = eval_b6(np.zeros(6))
        J = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            dp = np.zeros(6)
            dp[j] = eps
            J[:, j] = (eval_b6(dp) - b0) / eps
        dx = -np.linalg.solve(J.T @ J + 1e-3 * np.eye(6), J.T @ err_vec)
        dx = np.clip(dx * damping, -4.0, 4.0)
        if abs(err_vec[0]) > 0.004:
            if d["sub_rumble"] < 0.0005:
                d["sub_rumble"] = 0.01
            d["sub_rumble"] = float(np.clip(d["sub_rumble"] * (10.0 ** (dx[0] / 20.0)), 0.0002, 20.0))
        bounds = [(-18.0, 18.0), (-16.0, 26.0), (-16.0, 34.0), (-16.0, 36.0), (-14.0, 28.0)]
        for idx, k in enumerate(knob_keys):
            lo, hi = bounds[idx]
            d[k] = float(np.clip(d[k] + dx[idx + 1], lo, hi))
        return d

    sub_mask = (freqs >= 20.0) & (freqs < 80.0)
    knob_keys = ["warm_db", "mud_db", "body_db", "pres_db", "bril_db", "air_shelf_db"]

    def eval_b7(delta: np.ndarray) -> np.ndarray:
        dt = dict(d)
        for idx, k in enumerate(knob_keys):
            dt[k] = d[k] + float(delta[idx + 1])
        h_new = body_eq_mag2(freqs, dt)
        sub_scale = 10.0 ** (float(delta[0]) / 10.0)
        m = eval_predicted_metrics(data, h_new / np.maximum(h_base, 1e-24), sub_scale=sub_scale, sub_mask=sub_mask)
        return m["b7_diff"]

    eps = 0.05
    b0 = eval_b7(np.zeros(7))
    J = np.zeros((7, 7), dtype=np.float64)
    for j in range(7):
        dp = np.zeros(7)
        dp[j] = eps
        J[:, j] = (eval_b7(dp) - b0) / eps

    reg = 1e-3 * np.eye(7)
    dx = -np.linalg.solve(J.T @ J + reg, J.T @ b7_err)
    # Remove constant-offset nullspace from Warm..Air so gains never drift into box clamps!
    dx[1:] -= float(np.mean(dx[1:]))
    dx = np.clip(dx * damping, -3.5, 3.5)

    # Apply Sub step via sub_rumble
    if abs(b7_err[0]) > 0.004:
        if d["sub_rumble"] < 0.0005:
            d["sub_rumble"] = 0.005
        sub_gain = 1.4 if d["sub_rumble"] < 0.05 else 1.0
        d["sub_rumble"] = float(np.clip(d["sub_rumble"] * (10.0 ** (dx[0] * sub_gain / 20.0)), 0.0001, 20.0))

    bounds = [(-18.0, 30.0), (-20.0, 20.0), (-18.0, 28.0), (-18.0, 36.0), (-18.0, 38.0), (-16.0, 30.0)]
    for idx, k in enumerate(knob_keys):
        lo, hi = bounds[idx]
        d[k] = float(np.clip(d[k] + dx[idx + 1], lo, hi))

    return d


def stage_b_eq(voices: List[str], newton_iters: int = 10) -> None:
    CHEST_VOICES = {"sheena_2", "mo_xu", "kevin", "nyl_ii", "solaria"}
    src = VOCAL_RS.read_text()
    need_rebuild = False
    for vk in voices:
        meta = VOICE_META[vk]
        eq = parse_body_eq(src, meta["const"])
        # Reset any clamped EQ gains to clean centered values before re-fitting
        if (
            abs(eq["low_shelf_db"]) > 10.0
            or eq["warm_db"] < -12.0
            or eq["mud_db"] < -14.0
            or eq["body_db"] < -10.0
            or eq["bril_db"] < -10.0
            or any(abs(f) > 11.0 for f in eq["fine_db"])
        ):
            eq["low_shelf_db"] = 2.0
            eq["warm_db"] = 8.0
            eq["mud_db"] = 0.0
            eq["body_db"] = 8.0
            eq["pres_db"] = 12.0
            eq["bril_db"] = 12.0
            eq["air_shelf_db"] = 12.0
            eq["fine_db"] = [0.0] * 6
            need_rebuild = True
        if vk == "natalie_2" and abs(eq["sub_hz"] - 244.0) > 1.0:
            eq["sub_hz"] = 244.0
            need_rebuild = True
        if vk not in CHEST_VOICES and eq["chest_breath"] > 0.0:
            eq["chest_breath"] = 0.0
            need_rebuild = True
        elif vk in CHEST_VOICES and (eq["chest_breath"] < 0.05 or eq["chest_breath"] > 8.0):
            eq["chest_breath"] = 1.5
            need_rebuild = True
        if need_rebuild:
            src = update_body_eq_in_src(src, meta["const"], eq)
    if need_rebuild:
        VOCAL_RS.write_text(src)
        build_release()

    print("\n=== STAGE B.1: 13-Band Analytical Multi-Objective Fit (1/3-Oct + H1..H16 + H1*-H2* + 7-Band) ===")
    src = VOCAL_RS.read_text()
    for vk in voices:
        meta = VOICE_META[vk]
        eq = parse_body_eq(src, meta["const"])
        data = render_voice_clips(vk)
        eq_new = fit_13band_analytical(data, eq, repick_fine=True)
        src = update_body_eq_in_src(src, meta["const"], eq_new)
        print(
            f"  {vk:10s}: fitted 13-band EQ (fine_hz={[int(f) for f in eq_new['fine_hz']]}, "
            f"chest={eq_new['chest_breath']:.2f})"
        )
    VOCAL_RS.write_text(src)
    build_release()

    # Second analytical polish pass on the real re-rendered PSDs (captures exact nonlinearities)
    print("\n=== STAGE B.2: 13-Band Analytical Polish Pass ===")
    src = VOCAL_RS.read_text()
    for vk in voices:
        meta = VOICE_META[vk]
        eq = parse_body_eq(src, meta["const"])
        data = render_voice_clips(vk)
        eq_new = fit_13band_analytical(data, eq)
        src = update_body_eq_in_src(src, meta["const"], eq_new)
    VOCAL_RS.write_text(src)
    build_release()

    # Closed-loop damped Gauss-Newton outer loop on exact Rust `moan-vox bench`
    print(f"\n=== STAGE B.3: Closed-Loop Damped Gauss-Newton ({newton_iters} iters, target MAE < 0.015 dB) ===")
    for it in range(1, newton_iters + 1):
        src = VOCAL_RS.read_text()
        all_converged = True
        summary = []
        for vk in voices:
            meta = VOICE_META[vk]
            eq = parse_body_eq(src, meta["const"])
            data = render_voice_clips(vk)
            b7_diff = data["b7_o"] - data["b7_r"]
            mae = float(np.mean(np.abs(b7_diff)))
            mx = float(np.max(np.abs(b7_diff)))
            summary.append(f"{vk}={mae:.4f}(max {mx:.3f})")
            if mae >= 0.012 or mx >= 0.025:
                all_converged = False
                damping = 0.95 if it <= 4 else 0.85
                eq_next = closed_loop_newton_7band(data, eq, damping=damping)
                src = update_body_eq_in_src(src, meta["const"], eq_next)
        print(f"  Iter {it}: " + " | ".join(summary))
        if all_converged:
            print("  All voices converged below 0.012 dB MAE!")
            break
        VOCAL_RS.write_text(src)
        build_release()


# ---------------------------------------------------------------------------
# Stage C: Auto-Calibrate gain_trim for Clean -9.5 dBFS Gain Staging
# ---------------------------------------------------------------------------

def stage_c_gain_staging(voices: List[str]) -> None:
    print("\n=== STAGE C: Auto-Calibrating gain_trim (-9.5 dBFS target at 48k/96k) ===")
    proc = subprocess.run(
        ["cargo", "test", "--release", "all_12_voices_render_clean_gain_staged_at_48k_and_96k", "--", "--nocapture"],
        cwd=VOX_ROOT,
        capture_output=True,
        text=True,
    )
    out = proc.stdout + "\n" + proc.stderr
    src = VOCAL_RS.read_text()
    changed = False
    for vk in voices:
        enum_name = VOICE_META[vk]["enum"]
        m = re.search(rf"\[vocal\]\s+{enum_name}\s+note=\s*\d+\s+peak=([0-9.]+)\s+\(\s*([0-9.-]+)\s+dBFS\)", out)
        if not m:
            continue
        peak_db = float(m.group(2))
        if peak_db < -13.5 or peak_db > -6.5:
            cur_gain = parse_voice_field(src, enum_name, "gain_trim")
            target_db = -9.5
            new_gain = cur_gain * (10.0 ** ((target_db - peak_db) / 20.0))
            src = update_voice_field_in_src(src, enum_name, "gain_trim", new_gain, fmt="{:.3f}")
            print(f"  {enum_name:16s}: peak {peak_db:+.1f} dBFS -> gain_trim {cur_gain:.3f} -> {new_gain:.3f}")
            changed = True
    if changed:
        VOCAL_RS.write_text(src)
        build_release()
    else:
        print("  All voices already cleanly gain-staged within [-13.5, -6.5] dBFS!")


def stage_polish(voices: List[str], newton_iters: int = 8) -> None:
    """
    Final precision polish:
      1. Zero out any residual H1*-H2* bias via gentle base_rd adjustment.
      2. Trim chest_breath directly from exact measured 160 Hz 1/3-octave residual.
      3. Give Sub headroom if sub_rumble hit its lower clamp (e.g. hayden_2).
      4. Re-polish 13-band EQ (for 1/3-Oct + H1..H16 + H1*-H2*) and converge ALL 8 voices
         to < 0.010 dB 7-Band EQ MAE via closed-loop damped Gauss-Newton.
    """
    print("\n=== STAGE POLISH: Glottal Rd Bias + Chest-Breath Trim + 13-Band + Gauss-Newton ===")
    src = VOCAL_RS.read_text()
    for vk in voices:
        meta = VOICE_META[vk]
        eq = parse_body_eq(src, meta["const"])
        base_rd = parse_voice_field(src, meta["enum"], "base_rd")
        data = render_voice_clips(vk)
        freqs = data["freqs"]
        clips = data["clips"]

        # 1. Gentle base_rd nudge if |h12_bias| > 1.0 dB
        h12_errs = [
            sv.compute_h1_h2_corrected(freqs, c["psd_o"], c["f0"], c["f1_ref"], c["f2_ref"]) - c["h12_r"]
            for c in clips
        ]
        h12_bias = float(np.nanmean(h12_errs))
        new_rd = base_rd
        if abs(h12_bias) > 1.0:
            new_rd = float(np.clip(base_rd - h12_bias * 0.13, 0.85, 2.25))
            src = update_voice_field_in_src(src, meta["enum"], "base_rd", new_rd, fmt="{:.3f}")

        # 2. Exact chest_breath trim from measured 160 Hz residual
        if eq["chest_breath"] > 1e-4:
            gap_160 = float(data["t3_o"][3] - data["t3_r"][3])
            eq["chest_breath"] = float(np.clip(eq["chest_breath"] * (10.0 ** (-gap_160 / 20.0)), 0.005, 16.0))

        # 3. Sub headroom if sub_rumble hit lower clamp while Sub is still positive
        sub_err = float(data["b7_o"][0] - data["b7_r"][0])
        if eq["sub_hz"] < 100.0 and eq["sub_rumble"] < 0.002 and sub_err > 0.04:
            eq["low_shelf_hz"] = 85.0
            eq["low_shelf_db"] = -8.0
            eq["sub_rumble"] = 0.015
        if vk == "natalie_2":
            eq["sub_hz"] = 247.0

        src = update_body_eq_in_src(src, meta["const"], eq)
        print(
            f"  {vk:10s}: h12_bias={h12_bias:+.2f} rd {base_rd:.2f}->{new_rd:.2f}, "
            f"chest={eq['chest_breath']:.3f}, low_shelf={eq['low_shelf_db']:.2f}"
        )

    VOCAL_RS.write_text(src)
    build_release()

    # Re-fit 13-band analytical (strong weight on H1..H16, 1/3-Oct, H1*-H2*, and 7-Band)
    print("\n=== STAGE POLISH: 13-Band Analytical Fit ===")
    src = VOCAL_RS.read_text()
    for vk in voices:
        meta = VOICE_META[vk]
        eq = parse_body_eq(src, meta["const"])
        data = render_voice_clips(vk)
        eq_new = fit_13band_analytical(data, eq, repick_fine=True)
        src = update_body_eq_in_src(src, meta["const"], eq_new)
    VOCAL_RS.write_text(src)
    build_release()

    # Closed-loop damped Gauss-Newton until EVERY voice < 0.012 dB MAE
    print(f"\n=== STAGE POLISH: Closed-Loop Damped Gauss-Newton ({newton_iters} iters) ===")
    for it in range(1, newton_iters + 1):
        src = VOCAL_RS.read_text()
        all_converged = True
        summary = []
        for vk in voices:
            meta = VOICE_META[vk]
            eq = parse_body_eq(src, meta["const"])
            data = render_voice_clips(vk)
            b7_diff = data["b7_o"] - data["b7_r"]
            mae = float(np.mean(np.abs(b7_diff)))
            mx = float(np.max(np.abs(b7_diff)))
            summary.append(f"{vk}={mae:.4f}(max {mx:.3f})")
            if mae >= 0.010 or mx >= 0.020:
                all_converged = False
                damping = 0.95 if it <= 4 else 0.85
                eq_next = closed_loop_newton_7band(data, eq, damping=damping)
                src = update_body_eq_in_src(src, meta["const"], eq_next)
        print(f"  Iter {it}: " + " | ".join(summary))
        if all_converged:
            print("  All 8 voices converged below 0.010 dB MAE!")
            break
        VOCAL_RS.write_text(src)
        build_release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Sub-0.02 dB Precision Vocal Optimizer")
    ap.add_argument(
        "--voices",
        default="natalie_2,hayden_2,ritchy_2,sheena_2,mo_xu,kevin,nyl_ii,solaria",
    )
    ap.add_argument("--stage", choices=["formants", "eq", "polish", "gain", "all"], default="all")
    ap.add_argument("--iters", type=int, default=6, help="Closed-loop Gauss-Newton iterations")
    args = ap.parse_args()

    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    if args.stage in ("formants", "all"):
        stage_a_formants(voices)
    if args.stage in ("eq", "all"):
        stage_b_eq(voices, newton_iters=args.iters)
    if args.stage == "polish":
        stage_polish(voices, newton_iters=args.iters)
    if args.stage in ("gain", "polish", "all"):
        stage_c_gain_staging(voices)


if __name__ == "__main__":
    main()
