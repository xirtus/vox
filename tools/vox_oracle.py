#!/usr/bin/env python3
"""
Perceptual Audio Oracle (`vox-oracle`) & Clean Physical Vocal Anatomy Extractor
for Moan-Vox vs. Synthesizer V Studio 2 Captures.

Evaluates rendered `moan-vox` WAVs against clean SynthV 2 captures across all 8 voices
on 5 perceptual metrics that cannot be gamed by coarse 7-band EQ:
  L1: Multi-Resolution STFT (Spectral Convergence + Log-Mag L1) over FFT [256, 512, 1024, 2048, 4096]
  L2: Mel-Cepstral Distortion (MCD, dB) using 24-order log-Mel cepstral coefficients (c1..c24)
  L3: 3-Band Pitch-Synchronous Aperiodicity / HNR Error (<1.5 kHz, 1.5-4 kHz, 4-12 kHz)
  L4: 2D Temporal Modulation Spectrum Distance (4-12 Hz vibrato/AM & 15-60 Hz glottal roughness)
  L5: Pretrained Neural Perceptual Cosine Distance (local cached HF audio encoder if present,
      otherwise clean multi-scale `local_mel_embedding`)

Also extracts Clean Physical Vocal Anatomy from the 8 SynthV 2 reference captures:
  - Pitch-dependent H1*-H2* & spectral tilt slope across C3 -> G3 -> C4 -> G4 -> C5 (register shift)
  - Piriform-fossa antiformant notch frequency (3.8-5.5 kHz), depth (dB), and Q/bandwidth per voice
  - Real 3-band HNR(f) (dB) per voice (<1.5 kHz, 1.5-4 kHz, 4-12 kHz)

Usage:
  "$HOME/Library/Application Support/MOSSlanding/venv/bin/python" tools/vox_oracle.py \\
      --binary target/release/moan-vox \\
      --out ref/captures/vox_oracle_baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Optional accelerators (PyTorch / SciPy / Transformers) with pure-NumPy fallback
try:
    import torch  # type: ignore

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    HAS_TORCH = False

try:
    from scipy.signal import savgol_filter  # type: ignore

    HAS_SCIPY = True
except Exception:
    savgol_filter = None  # type: ignore
    HAS_SCIPY = False

VOX_ROOT = Path(__file__).resolve().parent.parent
CAPTURES_DIR = VOX_ROOT / "ref" / "captures"
DEFAULT_BIN = VOX_ROOT / "target" / "release" / "moan-vox"
DEFAULT_OUT = CAPTURES_DIR / "vox_oracle_baseline.json"

RECAPTURE_VOICES = ("kevin", "sheena_2", "solaria", "nyl_ii", "mo_xu")

VOICE_MAP: Dict[str, Dict[str, Any]] = {
    "natalie_2": {"vox_slug": "soprano_pop", "label": "Natalie 2 -> SopranoPop", "eval_midis": [60, 67, 72]},
    "hayden_2": {"vox_slug": "tenor_rock", "label": "Hayden 2 -> TenorRock", "eval_midis": [48, 55, 60]},
    "ritchy_2": {"vox_slug": "rap_chant", "label": "Ritchy 2 -> RapChant", "eval_midis": [48, 55, 60]},
    "sheena_2": {"vox_slug": "anime_soprano", "label": "Sheena 2 -> AnimeSoprano", "eval_midis": [48, 55, 60]},
    "mo_xu": {"vox_slug": "alto_soul", "label": "Mo Xu -> AltoSoul", "eval_midis": [48, 55, 60]},
    "kevin": {"vox_slug": "baritone_crooner", "label": "Kevin -> BaritoneCrooner", "eval_midis": [48, 55, 60]},
    "nyl_ii": {"vox_slug": "bass_choir", "label": "NYL II -> BassChoir", "eval_midis": [48, 55, 60]},
    "solaria": {"vox_slug": "opera_diva", "label": "Solaria -> OperaDiva", "eval_midis": [48, 55, 60]},
}

ALL_MIDIS = [48, 55, 60, 67, 72]
MIDI_NAMES = {48: "C3", 55: "G3", 60: "C4", 67: "G4", 72: "C5"}
MR_STFT_FFTS = [256, 512, 1024, 2048, 4096]
HNR_BANDS = [
    ("low_lt1.5k", 0.0, 1500.0),
    ("mid_1.5k_4k", 1500.0, 4000.0),
    ("high_4k_12k", 4000.0, 12000.0),
]


def audio_dir(voice_key: str) -> Path:
    return VOX_ROOT / "ref" / ("realtime" if voice_key in RECAPTURE_VOICES else "captures") / voice_key


# ---------------------------------------------------------------------------
# Pure-NumPy WAV Reader & Windowing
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


def slice_steady(x: np.ndarray, sr: int, start_s: float, end_s: float, trim_frac: float = 0.22) -> np.ndarray:
    dur = end_s - start_s
    s0 = start_s + dur * trim_frac
    s1 = end_s - dur * trim_frac
    i0 = max(0, int(round(s0 * sr)))
    i1 = min(len(x), int(round(s1 * sr)))
    seg = x[i0:i1]
    if len(seg) > 16:
        seg = seg - np.mean(seg)
    return seg


def rms_db(x: np.ndarray) -> float:
    return 20.0 * math.log10(float(np.sqrt(np.mean(x * x) + 1e-18)))


def rms_normalize(x: np.ndarray) -> np.ndarray:
    r = float(np.sqrt(np.mean(x * x) + 1e-18))
    return x / r


def stft_mag(x: np.ndarray, n_fft: int, hop: int, window: Optional[np.ndarray] = None) -> np.ndarray:
    """Return STFT magnitude matrix of shape (n_frames, n_fft // 2 + 1)."""
    if len(x) < n_fft:
        pad = np.zeros(n_fft, dtype=np.float64)
        pad[: len(x)] = x
        x = pad
    if window is None:
        window = np.hanning(n_fft)
    if HAS_TORCH and torch is not None:
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        wt = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))
        spec = torch.stft(
            xt,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=wt,
            center=False,
            return_complex=True,
        )
        return spec.abs().transpose(0, 1).numpy().astype(np.float64)

    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    return np.abs(spec)


# ---------------------------------------------------------------------------
# Mel Filterbank & DCT-II (Pure NumPy, Cached)
# ---------------------------------------------------------------------------

_MEL_CACHE: Dict[Tuple[int, int, int, float, float], np.ndarray] = {}


def hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def get_mel_filterbank(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    key = (sr, n_fft, n_mels, f_min, f_max)
    if key in _MEL_CACHE:
        return _MEL_CACHE[key]
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    m_min = float(hz_to_mel(np.array([f_min]))[0])
    m_max = float(hz_to_mel(np.array([min(f_max, sr * 0.5)]))[0])
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = mel_to_hz(m_pts)

    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for i in range(n_mels):
        fl, fc, fr = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (freqs - fl) / max(fc - fl, 1e-9)
        dn = (fr - freqs) / max(fr - fc, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
        s = float(np.sum(fb[i]))
        if s > 0.0:
            fb[i] /= s
    _MEL_CACHE[key] = fb
    return fb


def dct_cepstrum(log_mel_power: np.ndarray, order: int = 24) -> np.ndarray:
    """
    Compute Fourier cosine cepstral coefficients c_1..c_order from natural log Mel power
    of shape (..., n_mels). Matches Kubichek (1993) normalization:
      c_k = (1 / M) * sum_m L_m * cos(pi * k * (m + 0.5) / M)
    """
    m = log_mel_power.shape[-1]
    k = np.arange(1, order + 1, dtype=np.float64)[:, None]  # (order, 1)
    n = (np.arange(m, dtype=np.float64) + 0.5)[None, :]  # (1, M)
    basis = np.cos(math.pi * k * n / m) / m  # (order, M)
    return log_mel_power @ basis.T


# ---------------------------------------------------------------------------
# L1: Multi-Resolution STFT Loss (SC + Log-Mag L1)
# ---------------------------------------------------------------------------

def compute_mr_stft(ref: np.ndarray, our: np.ndarray, fft_sizes: List[int] = MR_STFT_FFTS) -> Dict[str, float]:
    n = min(len(ref), len(our))
    xr = rms_normalize(ref[:n])
    xo = rms_normalize(our[:n])
    eps = 1e-5

    sc_list: List[float] = []
    lm_list: List[float] = []
    for nfft in fft_sizes:
        hop = max(1, nfft // 4)
        mr = stft_mag(xr, nfft, hop)
        mo = stft_mag(xo, nfft, hop)
        nf = min(mr.shape[0], mo.shape[0])
        mr = mr[:nf]
        mo = mo[:nf]
        sc = float(np.linalg.norm(mr - mo) / (np.linalg.norm(mr) + 1e-9))
        lm = float(np.mean(np.abs(np.log(mr + eps) - np.log(mo + eps))))
        sc_list.append(sc)
        lm_list.append(lm)

    mean_sc = float(np.mean(sc_list))
    mean_lm = float(np.mean(lm_list))
    return {
        "mr_stft_sc": mean_sc,
        "mr_stft_logmag": mean_lm,
        "mr_stft_total": mean_sc + mean_lm,
    }


# ---------------------------------------------------------------------------
# L2: Mel-Cepstral Distortion (MCD, dB) - 24-order log-Mel cepstrum
# ---------------------------------------------------------------------------

def compute_mcd_db(ref: np.ndarray, our: np.ndarray, sr: int, order: int = 24) -> float:
    n = min(len(ref), len(our))
    xr = rms_normalize(ref[:n])
    xo = rms_normalize(our[:n])
    nfft = 2048
    hop = 512
    fb = get_mel_filterbank(sr, nfft, n_mels=80, f_min=40.0, f_max=16000.0)

    pr = stft_mag(xr, nfft, hop) ** 2
    po = stft_mag(xo, nfft, hop) ** 2
    nf = min(pr.shape[0], po.shape[0])
    pr = pr[:nf]
    po = po[:nf]

    mel_r = np.log(pr @ fb.T + 1e-10)
    mel_o = np.log(po @ fb.T + 1e-10)

    cr = dct_cepstrum(mel_r, order=order)
    co = dct_cepstrum(mel_o, order=order)

    # Kubichek (1993): (10 * sqrt(2) / ln(10)) * sqrt(sum_{k=1..24} (c_o - c_r)^2)
    scale = (10.0 * math.sqrt(2.0)) / math.log(10.0)
    diff = co - cr
    frame_mcd = scale * np.sqrt(np.sum(diff * diff, axis=1) + 1e-18)
    return float(np.mean(frame_mcd))


# ---------------------------------------------------------------------------
# L3: 3-Band Pitch-Synchronous Aperiodicity / HNR (<1.5k, 1.5-4k, 4-12k)
# ---------------------------------------------------------------------------

def blackman_harris_window(n: int) -> np.ndarray:
    """4-term Blackman-Harris window (-92 dB sidelobes for clean HNR floor)."""
    idx = np.arange(n, dtype=np.float64)
    w = (
        0.35875
        - 0.48829 * np.cos(2.0 * math.pi * idx / (n - 1))
        + 0.14128 * np.cos(4.0 * math.pi * idx / (n - 1))
        - 0.01168 * np.cos(6.0 * math.pi * idx / (n - 1))
    )
    return w


def refine_f0_frame(freqs: np.ndarray, psd: np.ndarray, nominal_f0: float) -> float:
    """Refine frame F0 within +/-4.5% of nominal using harmonic comb sum."""
    cand = np.linspace(nominal_f0 * 0.955, nominal_f0 * 1.045, 37)
    df = freqs[1] - freqs[0]
    best_f0 = nominal_f0
    best_score = -1.0
    max_h = min(10, int(4500.0 / max(nominal_f0, 50.0)))
    for f0 in cand:
        score = 0.0
        for k in range(1, max_h + 1):
            idx = int(round((k * f0) / df))
            if 1 <= idx < len(psd) - 1:
                score += float(psd[idx - 1] + psd[idx] + psd[idx + 1])
        if score > best_score:
            best_score = score
            best_f0 = float(f0)
    return best_f0


def compute_3band_hnr_db(x: np.ndarray, sr: int, nominal_f0: float) -> Dict[str, float]:
    """
    Pitch-synchronous 3-band Harmonic-to-Noise Ratio (dB) using a -92 dB sidelobe
    4-term Blackman-Harris window and per-frame F0 tracking.
    """
    xn = rms_normalize(x)
    # Use 8192 for low pitches (<180 Hz) so harmonics are separated by >= 22 bins
    nfft = 8192 if nominal_f0 < 180.0 else 4096
    if len(xn) < nfft:
        pad = np.zeros(nfft, dtype=np.float64)
        pad[: len(xn)] = xn
        xn = pad
    hop = nfft // 4
    win = blackman_harris_window(nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    df = freqs[1] - freqs[0]

    frames = np.lib.stride_tricks.sliding_window_view(xn, nfft)[::hop]
    specs = np.fft.rfft(frames * win[None, :], axis=1)
    psds = (specs.real * specs.real + specs.imag * specs.imag)

    band_h = np.zeros(3, dtype=np.float64)
    band_n = np.zeros(3, dtype=np.float64)

    for psd in psds:
        f0 = refine_f0_frame(freqs, psd, nominal_f0)
        # Mainlobe half-width of 4-term Blackman-Harris is ~4 bins
        harm_hw = max(3.5 * df, min(0.26 * f0, 45.0))
        valley_hw = max(1.5 * df, 0.14 * f0)

        max_k = int(12000.0 / f0)
        for k in range(1, max_k + 1):
            fk = k * f0
            if fk > 12000.0:
                break
            if fk < 1500.0:
                b = 0
            elif fk < 4000.0:
                b = 1
            else:
                b = 2

            h_lo = max(0, int(math.floor((fk - harm_hw) / df)))
            h_hi = min(len(psd), int(math.ceil((fk + harm_hw) / df)) + 1)
            n_h_bins = max(1, h_hi - h_lo)

            # Inter-harmonic valleys at (k - 0.5)*f0 and (k + 0.5)*f0
            v_vals: List[np.ndarray] = []
            for fv in ((k - 0.5) * f0, (k + 0.5) * f0):
                if fv < 40.0 or fv > sr * 0.48:
                    continue
                v_lo = max(0, int(math.floor((fv - valley_hw) / df)))
                v_hi = min(len(psd), int(math.ceil((fv + valley_hw) / df)) + 1)
                if v_hi > v_lo:
                    v_vals.append(psd[v_lo:v_hi])
            if not v_vals:
                continue
            noise_bin = float(np.median(np.concatenate(v_vals)))
            slot_bins = max(float(n_h_bins), f0 / df)

            harm_tot = float(np.sum(psd[h_lo:h_hi]))
            e_h = max(0.0, harm_tot - noise_bin * n_h_bins)
            e_n = max(1e-18, noise_bin * slot_bins)

            band_h[b] += e_h
            band_n[b] += e_n

    out: Dict[str, float] = {}
    for idx, (name, _, _) in enumerate(HNR_BANDS):
        if band_n[idx] <= 1e-17 and band_h[idx] <= 1e-17:
            out[name] = 0.0
        else:
            val = 10.0 * math.log10((band_h[idx] + 1e-18) / (band_n[idx] + 1e-18))
            out[name] = float(max(-15.0, min(45.0, val)))
    return out


# ---------------------------------------------------------------------------
# L4: 2D Temporal Modulation Spectrum Distance (4-12 Hz & 15-60 Hz)
# ---------------------------------------------------------------------------

def compute_mod_spectrum(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 2D temporal modulation magnitude spectrum (in dB) of shape (n_bands, n_mod_bins).
    Uses 24 Mel-spaced acoustic bands (100-12000 Hz) at 375 Hz envelope frame rate.
    """
    xn = rms_normalize(x)
    nfft = 512
    hop = 128  # 375 Hz modulation sample rate at 48 kHz
    fb = get_mel_filterbank(sr, nfft, n_mels=24, f_min=100.0, f_max=12000.0)
    mag = stft_mag(xn, nfft, hop)  # (T, F)
    band_env = np.log10(np.sqrt((mag * mag) @ fb.T + 1e-12) + 1e-6)  # (T, 24)
    # Remove DC per band
    band_env = band_env - np.mean(band_env, axis=0, keepdims=True)
    t_len = band_env.shape[0]
    win = np.hanning(t_len)[:, None]
    n_mod = max(256, 1 << int(math.ceil(math.log2(max(t_len, 64)))))
    mod_spec = np.fft.rfft(band_env * win, n=n_mod, axis=0)
    mod_mag = np.abs(mod_spec) / (float(np.sum(win)) + 1e-9)
    mod_db = 20.0 * np.log10(mod_mag + 1e-6)  # (n_mod//2+1, 24)
    fs_mod = sr / float(hop)
    f_mod = np.fft.rfftfreq(n_mod, 1.0 / fs_mod)
    return f_mod, mod_db.T  # (24, n_mod_bins)


def compute_modulation_distance(ref: np.ndarray, our: np.ndarray, sr: int) -> Dict[str, float]:
    n = min(len(ref), len(our))
    f_r, m_r = compute_mod_spectrum(ref[:n], sr)
    f_o, m_o = compute_mod_spectrum(our[:n], sr)

    m_vib = (f_r >= 4.0) & (f_r <= 12.0)
    m_rgh = (f_r >= 15.0) & (f_r <= 60.0)

    d_vib = float(np.mean(np.abs(m_o[:, m_vib] - m_r[:, m_vib]))) if np.any(m_vib) else 0.0
    d_rgh = float(np.mean(np.abs(m_o[:, m_rgh] - m_r[:, m_rgh]))) if np.any(m_rgh) else 0.0
    return {
        "mod_vib_4_12hz_db": d_vib,
        "mod_rough_15_60hz_db": d_rgh,
        "mod_2d_dist_db": 0.5 * (d_vib + d_rgh),
    }


# ---------------------------------------------------------------------------
# L5: Pretrained Neural Perceptual Cosine Distance (or local_mel_embedding)
# ---------------------------------------------------------------------------

class PerceptualEmbedder:
    """
    Uses a locally cached HuggingFace audio encoder (WavLM / HuBERT / Wav2Vec2) if present
    with local_files_only=True (zero network downloads). Otherwise cleanly falls back to
    `local_mel_embedding` (64-band log-Mel mean + std + temporal-delta std + spectral-slope).
    """

    CANDIDATES = [
        "microsoft/wavlm-base-plus",
        "microsoft/wavlm-base",
        "facebook/hubert-base-ls960",
        "facebook/wav2vec2-base",
    ]

    def __init__(self, mode: str = "auto") -> None:
        self.model_name = "local_mel_embedding"
        self._hf_model = None
        self._target_sr = 16000
        if mode == "auto" and HAS_TORCH:
            self._try_load_cached_hf()

    def _try_load_cached_hf(self) -> None:
        try:
            from transformers import AutoModel  # type: ignore
        except Exception:
            return
        for cand in self.CANDIDATES:
            try:
                mdl = AutoModel.from_pretrained(cand, local_files_only=True)
                mdl.eval()
                self._hf_model = mdl
                self.model_name = cand
                return
            except Exception:
                continue

    def embed(self, x: np.ndarray, sr: int) -> np.ndarray:
        xn = rms_normalize(x)
        if self._hf_model is not None and HAS_TORCH and torch is not None:
            # Simple linear resample to 16 kHz for HF speech encoders
            if sr != self._target_sr:
                new_len = max(16, int(round(len(xn) * self._target_sr / sr)))
                idx = np.linspace(0, len(xn) - 1, new_len)
                x16 = np.interp(idx, np.arange(len(xn)), xn)
            else:
                x16 = xn
            with torch.no_grad():
                inp = torch.from_numpy(x16.astype(np.float32))[None, :]
                out = self._hf_model(inp).last_hidden_state[0].mean(dim=0).numpy().astype(np.float64)
            norm = float(np.linalg.norm(out)) + 1e-12
            return out / norm

        # local_mel_embedding: rich multi-scale 64-band log-Mel perceptual representation
        nfft = 2048
        hop = 256
        fb = get_mel_filterbank(sr, nfft, n_mels=64, f_min=40.0, f_max=16000.0)
        p = stft_mag(xn, nfft, hop) ** 2
        lm = np.log(p @ fb.T + 1e-10)  # (T, 64)
        # Subtract per-frame global mean so embedding is invariant to overall loudness
        lm_c = lm - np.mean(lm, axis=1, keepdims=True)
        mean_v = np.mean(lm_c, axis=0)
        std_v = np.std(lm_c, axis=0)
        dt_std = np.std(np.diff(lm_c, axis=0), axis=0) if lm_c.shape[0] > 2 else np.zeros(64)
        df_mean = np.mean(np.diff(lm_c, axis=1), axis=0)
        vec = np.concatenate([mean_v, std_v, dt_std, df_mean])
        norm = float(np.linalg.norm(vec)) + 1e-12
        return vec / norm

    def cosine_distance(self, ref: np.ndarray, our: np.ndarray, sr: int) -> float:
        er = self.embed(ref, sr)
        eo = self.embed(our, sr)
        return float(max(0.0, 1.0 - float(np.dot(er, eo))))


# ---------------------------------------------------------------------------
# Clean Physical Vocal Anatomy Extractors (Reference Captures)
# ---------------------------------------------------------------------------

def welch_psd(x: np.ndarray, sr: int, nfft: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    xn = rms_normalize(x)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    mag = stft_mag(xn, nfft, nfft // 4, window=np.hanning(nfft))
    win_pow = float(np.sum(np.hanning(nfft) ** 2)) + 1e-18
    psd = np.mean((mag * mag) / win_pow, axis=0)
    return freqs, psd


def compute_h1_h2_corrected(freqs: np.ndarray, psd: np.ndarray, f0_hz: float, f1_hz: float, f2_hz: float) -> float:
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

    corr1 = formant_boost_db(f0_hz, f1_hz, 80.0) + formant_boost_db(f0_hz, f2_hz, 110.0)
    corr2 = formant_boost_db(2.0 * f0_hz, f1_hz, 80.0) + formant_boost_db(2.0 * f0_hz, f2_hz, 110.0)
    return float((h1 - corr1) - (h2 - corr2))


def compute_harmonic_tilt_db_per_oct(freqs: np.ndarray, psd: np.ndarray, f0_hz: float) -> float:
    """Linear regression slope (dB/octave) of harmonic peaks between 300 Hz and 4500 Hz."""
    bw = max(18.0, f0_hz * 0.25)
    xs: List[float] = []
    ys: List[float] = []
    for k in range(1, 32):
        fk = k * f0_hz
        if fk < 250.0:
            continue
        if fk > 4500.0:
            break
        m = (freqs >= fk - bw) & (freqs <= fk + bw)
        if np.any(m):
            pk = 10.0 * math.log10(max(float(np.max(psd[m])), 1e-14))
            xs.append(math.log2(fk))
            ys.append(pk)
    if len(xs) < 3:
        return float("nan")
    x_arr = np.array(xs, dtype=np.float64)
    y_arr = np.array(ys, dtype=np.float64)
    slope = float(np.polyfit(x_arr, y_arr, 1)[0])
    return slope


def extract_piriform_notch(freqs: np.ndarray, pooled_log_psd_db: np.ndarray) -> Dict[str, float]:
    """
    Detect the hypopharyngeal piriform-fossa antiformant notch in [3800, 5500] Hz
    from the voice-averaged log-PSD (averaging across vowels cancels F2/F3 variance).
    """
    df = freqs[1] - freqs[0]
    # Smooth with ~220 Hz window to remove individual harmonic ripple
    win_bins = max(5, int(round(220.0 / df)) | 1)
    if HAS_SCIPY and savgol_filter is not None and win_bins >= 5:
        smooth = savgol_filter(pooled_log_psd_db, window_length=win_bins, polyorder=2)
    else:
        kernel = np.hanning(win_bins)
        kernel /= np.sum(kernel)
        smooth = np.convolve(pooled_log_psd_db, kernel, mode="same")

    # Left shoulder peak in [2600, 3800] Hz (F3/F4 region)
    m_left = (freqs >= 2600.0) & (freqs <= 3800.0)
    idx_left = int(np.where(m_left)[0][np.argmax(smooth[m_left])])
    f_left = float(freqs[idx_left])
    y_left = float(smooth[idx_left])

    # Right shoulder peak in [5500, 7600] Hz
    m_right = (freqs >= 5500.0) & (freqs <= 7600.0)
    idx_right = int(np.where(m_right)[0][np.argmax(smooth[m_right])])
    f_right = float(freqs[idx_right])
    y_right = float(smooth[idx_right])

    # Linear shoulder-to-shoulder baseline in log-frequency
    m_notch = (freqs >= 3800.0) & (freqs <= 5500.0)
    notch_idxs = np.where(m_notch)[0]
    t = (np.log2(freqs[notch_idxs]) - math.log2(f_left)) / max(math.log2(f_right) - math.log2(f_left), 1e-6)
    baseline = y_left + t * (y_right - y_left)
    deficit = baseline - smooth[notch_idxs]  # positive = dip below baseline

    best_rel = int(np.argmax(deficit))
    idx_notch = int(notch_idxs[best_rel])
    f_notch = float(freqs[idx_notch])
    depth_db = float(max(0.0, deficit[best_rel]))

    # Estimate FWHM bandwidth around the notch
    half_d = 0.5 * depth_db
    bw_hz = 600.0
    if depth_db > 1.0:
        # Walk left & right on full spectrum relative to interpolated baseline
        full_t = (np.log2(np.maximum(freqs, 100.0)) - math.log2(f_left)) / max(
            math.log2(f_right) - math.log2(f_left), 1e-6
        )
        full_def = (y_left + full_t * (y_right - y_left)) - smooth
        lo_i = idx_notch
        while lo_i > idx_left and full_def[lo_i] > half_d:
            lo_i -= 1
        hi_i = idx_notch
        while hi_i < idx_right and full_def[hi_i] > half_d:
            hi_i += 1
        bw_hz = float(max(150.0, freqs[hi_i] - freqs[lo_i]))

    q_est = float(f_notch / max(bw_hz, 1.0))
    return {
        "notch_hz": round(f_notch, 1),
        "depth_db": round(depth_db, 2),
        "bandwidth_hz": round(bw_hz, 1),
        "q_est": round(q_est, 2),
        "left_shoulder_hz": round(f_left, 1),
        "right_shoulder_hz": round(f_right, 1),
    }


# ---------------------------------------------------------------------------
# Voice Evaluation & Anatomy Pipeline
# ---------------------------------------------------------------------------

def evaluate_voice(
    voice_key: str,
    bin_path: Path,
    embedder: PerceptualEmbedder,
    midis: List[int],
) -> Dict[str, Any]:
    vcfg = VOICE_MAP[voice_key]
    vdir = CAPTURES_DIR / voice_key
    manifest = json.loads((vdir / "capture_manifest.json").read_text())
    profile = json.loads((vdir / "voice_profile.json").read_text())

    wav_path = audio_dir(voice_key) / "01_vowels_and_pitch_grid.wav"
    sr_ref, ref_wav = read_wav_mono(wav_path)
    ref_dur_s = len(ref_wav) / sr_ref

    events = []
    skipped_quiet = 0
    for ev in manifest["projects"]["01_vowels_and_pitch_grid"]["events"]:
        if ev["midi"] not in midis:
            continue
        s0, s1 = ev["start_s"], ev["end_s"]
        if s0 < 0.0 or s1 > ref_dur_s:
            continue
        seg = slice_steady(ref_wav, sr_ref, s0, s1, 0.22)
        if len(seg) < 2048 or rms_db(seg) < -42.0:
            skipped_quiet += 1
            continue
        events.append(ev)

    if not events:
        raise ValueError(f"No usable vowel events for {voice_key}")

    with tempfile.TemporaryDirectory(prefix=f"vox_oracle_{voice_key}_") as tmp:
        tmp_dir = Path(tmp)
        spec_lines = []
        for ev in events:
            arp = ev["arpabet"].upper()
            spec_lines.append(
                f"{ev['id']}|{vcfg['vox_slug']}|{ev['midi']}|{ev['duration_s']:.3f}|{arp}|1|vibrato_env=0.0;choir_voices=0.0"
            )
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

        clip_rows: List[Dict[str, Any]] = []
        pooled_ref_log_psd: List[np.ndarray] = []
        freqs_ref: Optional[np.ndarray] = None
        by_midi_h12: Dict[int, List[float]] = {m: [] for m in ALL_MIDIS}
        by_midi_tilt: Dict[int, List[float]] = {m: [] for m in ALL_MIDIS}
        by_midi_hnr: Dict[int, List[Dict[str, float]]] = {m: [] for m in ALL_MIDIS}

        for ev in events:
            ref_seg = slice_steady(ref_wav, sr_ref, ev["start_s"], ev["end_s"], 0.22)
            sr_o, our_wav = read_wav_mono(out_dir / f"{ev['id']}.wav")
            our_seg = slice_steady(our_wav, sr_o, 0.0, ev["duration_s"], 0.22)

            f0 = float(ev["f0_hz"])
            midi = int(ev["midi"])

            # L1: MR-STFT
            l1 = compute_mr_stft(ref_seg, our_seg)
            # L2: MCD
            mcd = compute_mcd_db(ref_seg, our_seg, sr_ref, order=24)
            # L3: 3-Band HNR
            hnr_r = compute_3band_hnr_db(ref_seg, sr_ref, f0)
            hnr_o = compute_3band_hnr_db(our_seg, sr_o, f0)
            hnr_err = {k: abs(hnr_o[k] - hnr_r[k]) for k in hnr_r}
            hnr_signed = {k: hnr_o[k] - hnr_r[k] for k in hnr_r}
            hnr_mae = float(np.mean(list(hnr_err.values())))
            # L4: 2D Temporal Modulation
            l4 = compute_modulation_distance(ref_seg, our_seg, sr_ref)
            # L5: Neural / Local Mel Cosine Distance
            l5_cos = embedder.cosine_distance(ref_seg, our_seg, sr_ref)

            # Reference Vocal Anatomy measurements
            fr, psd_r = welch_psd(ref_seg, sr_ref, nfft=4096)
            freqs_ref = fr
            pooled_ref_log_psd.append(10.0 * np.log10(np.maximum(psd_r, 1e-14)))

            prof_f = profile.get("vowels", {}).get(ev["vowel"], {}).get("formants_hz", [500.0, 1500.0])
            f1_ref = prof_f[0] if len(prof_f) > 0 else 500.0
            f2_ref = prof_f[1] if len(prof_f) > 1 else 1500.0
            h12_r = compute_h1_h2_corrected(fr, psd_r, f0, f1_ref, f2_ref)
            tilt_r = compute_harmonic_tilt_db_per_oct(fr, psd_r, f0)
            if math.isfinite(h12_r):
                by_midi_h12[midi].append(h12_r)
            if math.isfinite(tilt_r):
                by_midi_tilt[midi].append(tilt_r)
            by_midi_hnr[midi].append(hnr_r)

            clip_rows.append(
                {
                    "id": ev["id"],
                    "vowel": ev["vowel"],
                    "midi": midi,
                    "in_eval_grid": midi in vcfg["eval_midis"],
                    "mr_stft_total": l1["mr_stft_total"],
                    "mr_stft_sc": l1["mr_stft_sc"],
                    "mr_stft_logmag": l1["mr_stft_logmag"],
                    "mcd_db": mcd,
                    "hnr_3band_mae_db": hnr_mae,
                    "hnr_err_low": hnr_err["low_lt1.5k"],
                    "hnr_err_mid": hnr_err["mid_1.5k_4k"],
                    "hnr_err_high": hnr_err["high_4k_12k"],
                    "hnr_signed_low": hnr_signed["low_lt1.5k"],
                    "hnr_signed_mid": hnr_signed["mid_1.5k_4k"],
                    "hnr_signed_high": hnr_signed["high_4k_12k"],
                    "hnr_ref": hnr_r,
                    "hnr_our": hnr_o,
                    "mod_2d_dist_db": l4["mod_2d_dist_db"],
                    "mod_vib_4_12hz_db": l4["mod_vib_4_12hz_db"],
                    "mod_rough_15_60hz_db": l4["mod_rough_15_60hz_db"],
                    "neural_cos_dist": l5_cos,
                }
            )

    def agg_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {}
        keys = [
            "mr_stft_total",
            "mr_stft_sc",
            "mr_stft_logmag",
            "mcd_db",
            "hnr_3band_mae_db",
            "hnr_err_low",
            "hnr_err_mid",
            "hnr_err_high",
            "hnr_signed_low",
            "hnr_signed_mid",
            "hnr_signed_high",
            "mod_2d_dist_db",
            "mod_vib_4_12hz_db",
            "mod_rough_15_60hz_db",
            "neural_cos_dist",
        ]
        res: Dict[str, Any] = {"n_clips": len(rows)}
        for k in keys:
            res[k] = round(float(np.mean([r[k] for r in rows])), 4)
        return res

    # Register shift (H1*-H2* and harmonic tilt vs pitch in octaves)
    pitch_profile: Dict[str, Any] = {}
    oct_xs_h12: List[float] = []
    ys_h12: List[float] = []
    oct_xs_tilt: List[float] = []
    ys_tilt: List[float] = []
    for m in ALL_MIDIS:
        note = MIDI_NAMES[m]
        oct_pos = (m - 48) / 12.0  # 0.0 at C3, 2.0 at C5
        h12_m = float(np.mean(by_midi_h12[m])) if by_midi_h12[m] else float("nan")
        tilt_m = float(np.mean(by_midi_tilt[m])) if by_midi_tilt[m] else float("nan")
        if math.isfinite(h12_m):
            oct_xs_h12.append(oct_pos)
            ys_h12.append(h12_m)
        if math.isfinite(tilt_m):
            oct_xs_tilt.append(oct_pos)
            ys_tilt.append(tilt_m)
        hnr_m = {}
        if by_midi_hnr[m]:
            for bname, _, _ in HNR_BANDS:
                hnr_m[bname] = round(float(np.mean([d[bname] for d in by_midi_hnr[m]])), 2)
        pitch_profile[note] = {
            "midi": m,
            "n_vowels": len(by_midi_hnr[m]),
            "h1_h2_corr_db": round(h12_m, 2) if math.isfinite(h12_m) else None,
            "harmonic_tilt_db_per_oct": round(tilt_m, 2) if math.isfinite(tilt_m) else None,
            "hnr_3band_db": hnr_m,
        }

    h12_slope_oct = float(np.polyfit(oct_xs_h12, ys_h12, 1)[0]) if len(oct_xs_h12) >= 2 else float("nan")
    tilt_slope_oct = float(np.polyfit(oct_xs_tilt, ys_tilt, 1)[0]) if len(oct_xs_tilt) >= 2 else float("nan")

    # Piriform-fossa notch from pooled reference log-PSD
    assert freqs_ref is not None
    mean_log_psd = np.mean(np.stack(pooled_ref_log_psd, axis=0), axis=0)
    piriform = extract_piriform_notch(freqs_ref, mean_log_psd)

    # Overall reference 3-band HNR
    ref_hnr_mean = {
        bname: round(float(np.mean([r["hnr_ref"][bname] for r in clip_rows])), 2)
        for bname, _, _ in HNR_BANDS
    }
    our_hnr_mean = {
        bname: round(float(np.mean([r["hnr_our"][bname] for r in clip_rows])), 2)
        for bname, _, _ in HNR_BANDS
    }

    eval_rows = [r for r in clip_rows if r["in_eval_grid"]]
    oof_rows = [r for r in clip_rows if not r["in_eval_grid"]]

    return {
        "voice_key": voice_key,
        "vox_slug": vcfg["vox_slug"],
        "label": vcfg["label"],
        "audio_source": str(wav_path.relative_to(VOX_ROOT)),
        "render_ms": round(render_ms, 1),
        "skipped_quiet": skipped_quiet,
        "eval_grid": agg_rows(eval_rows),
        "out_of_fit_pitches": agg_rows(oof_rows),
        "all_pitches": agg_rows(clip_rows),
        "ref_anatomy": {
            "register_shift": {
                "h1_h2_slope_db_per_oct": round(h12_slope_oct, 2) if math.isfinite(h12_slope_oct) else None,
                "harmonic_tilt_slope_db_per_oct": round(tilt_slope_oct, 2) if math.isfinite(tilt_slope_oct) else None,
                "by_pitch": pitch_profile,
            },
            "piriform_fossa": piriform,
            "hnr_3band_ref_db": ref_hnr_mean,
            "hnr_3band_our_db": our_hnr_mean,
        },
    }


def aggregate_across_voices(voice_results: Dict[str, Dict[str, Any]], split: str) -> Dict[str, Any]:
    rows = [v[split] for v in voice_results.values() if v.get(split)]
    if not rows:
        return {}
    keys = [k for k in rows[0].keys() if k != "n_clips"]
    out: Dict[str, Any] = {
        "n_voices": len(rows),
        "total_clips": int(sum(r["n_clips"] for r in rows)),
    }
    for k in keys:
        out[k] = round(float(np.mean([r[k] for r in rows])), 4)
    return out


def print_console_report(report: Dict[str, Any]) -> None:
    s_eval = report["summary_eval_grid"]
    s_all = report["summary_all_pitches"]
    print("\n" + "=" * 98)
    print(f"VOX-ORACLE PERCEPTUAL BENCHMARK  |  binary: {report['binary']}  |  L5: {report['neural_model']}")
    print("=" * 98)
    print(
        f"{'Voice':<26} | {'MR-STFT':>7} | {'MCD dB':>6} | {'HNR MAE':>7} | "
        f"{'Mod2D':>6} | {'Cos L5':>6} | {'Clips':>5}"
    )
    print("-" * 98)
    for vk, v in report["voices"].items():
        g = v["eval_grid"]
        print(
            f"{v['label']:<26} | {g['mr_stft_total']:7.3f} | {g['mcd_db']:6.2f} | "
            f"{g['hnr_3band_mae_db']:7.2f} | {g['mod_2d_dist_db']:6.2f} | "
            f"{g['neural_cos_dist']:6.4f} | {g['n_clips']:5d}"
        )
    print("-" * 98)
    print(
        f"{'MEAN (Eval Grid, 3 pitch)':<26} | {s_eval['mr_stft_total']:7.3f} | {s_eval['mcd_db']:6.2f} | "
        f"{s_eval['hnr_3band_mae_db']:7.2f} | {s_eval['mod_2d_dist_db']:6.2f} | "
        f"{s_eval['neural_cos_dist']:6.4f} | {s_eval['total_clips']:5d}"
    )
    print(
        f"{'MEAN (All 5 Pitches C3-C5)':<26} | {s_all['mr_stft_total']:7.3f} | {s_all['mcd_db']:6.2f} | "
        f"{s_all['hnr_3band_mae_db']:7.2f} | {s_all['mod_2d_dist_db']:6.2f} | "
        f"{s_all['neural_cos_dist']:6.4f} | {s_all['total_clips']:5d}"
    )

    print("\n" + "=" * 98)
    print("CLEAN SYNTHV 2 PHYSICAL VOCAL ANATOMY (8 VOICES, C3 -> C5)")
    print("=" * 98)
    print(
        f"{'Voice':<12} | {'H1*-H2*':>9} | {'Tilt':>8} | {'Piriform':>15} | "
        f"{'Ref HNR (<1.5k / 1.5-4k / 4-12k) dB':>36}"
    )
    print(
        f"{'':<12} | {'dB/oct':>9} | {'dB/oct':>8} | {'Hz / Depth / Q':>15} | "
        f"{'(vs Our HNR in parentheses)':>36}"
    )
    print("-" * 98)
    for vk, v in report["voices"].items():
        an = v["ref_anatomy"]
        rs = an["register_shift"]
        pf = an["piriform_fossa"]
        hr = an["hnr_3band_ref_db"]
        ho = an["hnr_3band_our_db"]
        h12_s = f"{rs['h1_h2_slope_db_per_oct']:+.2f}" if rs["h1_h2_slope_db_per_oct"] is not None else "n/a"
        t_s = f"{rs['harmonic_tilt_slope_db_per_oct']:+.2f}" if rs["harmonic_tilt_slope_db_per_oct"] is not None else "n/a"
        pf_s = f"{pf['notch_hz']:.0f}/{pf['depth_db']:.1f}dB/Q{pf['q_est']:.1f}"
        hnr_s = (
            f"{hr['low_lt1.5k']:5.1f}/{hr['mid_1.5k_4k']:5.1f}/{hr['high_4k_12k']:5.1f}  "
            f"({ho['low_lt1.5k']:4.1f}/{ho['mid_1.5k_4k']:4.1f}/{ho['high_4k_12k']:4.1f})"
        )
        print(f"{vk:<12} | {h12_s:>9} | {t_s:>8} | {pf_s:>15} | {hnr_s:>36}")
    print("=" * 98 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Perceptual Audio Oracle (vox-oracle) for Moan-Vox")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN, help="Path to moan-vox binary")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Path to output JSON report")
    parser.add_argument(
        "--voices",
        type=str,
        default=",".join(VOICE_MAP.keys()),
        help="Comma-separated voice keys to evaluate",
    )
    parser.add_argument(
        "--neural",
        type=str,
        choices=["auto", "mel"],
        default="auto",
        help="L5 backend: auto (use locally cached HF encoder if found, else local_mel_embedding) or mel",
    )
    args = parser.parse_args()

    bin_path = args.binary.resolve()
    if not bin_path.exists():
        raise FileNotFoundError(f"Binary not found: {bin_path}")

    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    embedder = PerceptualEmbedder(mode=args.neural)

    t0 = time.perf_counter()
    voice_results: Dict[str, Dict[str, Any]] = {}
    for vk in voices:
        voice_results[vk] = evaluate_voice(vk, bin_path, embedder, ALL_MIDIS)
    elapsed_s = time.perf_counter() - t0

    report: Dict[str, Any] = {
        "schema": "vox.oracle/1.0",
        "binary": str(bin_path),
        "python": sys.executable,
        "torch_enabled": HAS_TORCH,
        "scipy_enabled": HAS_SCIPY,
        "neural_model": embedder.model_name,
        "elapsed_s": round(elapsed_s, 2),
        "summary_eval_grid": aggregate_across_voices(voice_results, "eval_grid"),
        "summary_out_of_fit_pitches": aggregate_across_voices(voice_results, "out_of_fit_pitches"),
        "summary_all_pitches": aggregate_across_voices(voice_results, "all_pitches"),
        "voices": voice_results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print_console_report(report)
    print(f"Saved oracle report to {args.out} ({elapsed_s:.2f}s)")


if __name__ == "__main__":
    main()
