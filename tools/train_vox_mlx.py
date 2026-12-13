#!/usr/bin/env python3
"""
MLX Acoustic Trajectory Trainer for moan-vox (Apple Silicon Metal).

Trains a compact weight-based acoustic trajectory predictor from dry
Synthesizer V Studio 2 reference captures (or a synthetic smoke-test signal)
and exports `.safetensors` + `soma.craft/0.1` metadata.

Run with the Sex/sexwork MLX venv:
  /Users/xmacbookm5/Projects/Sex/sexwork/zebra-lora-venv/bin/python tools/train_vox_mlx.py \
      ref/captures/<voice_name> --out ref/models/<voice_name>
"""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


def read_wav_mono_48k(path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return sr, arr


def extract_4ms_frames(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract 4 ms frame features & targets:
      inputs  X: [T, 4] = [pitch_norm, time_norm, log_rms, spec_centroid_norm]
      targets Y: [T, 50] = [rd_proxy, nhr_proxy, 48-band log spectral envelope]
    """
    hop = max(1, int(round(sr * 0.004)))
    nfft = 2048
    win = np.hanning(nfft).astype(np.float32)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr).astype(np.float32)
    edges = np.geomspace(55.0, min(16000.0, sr * 0.48), 49)

    band_masks = [(freqs >= edges[b]) & (freqs < edges[b + 1]) for b in range(48)]
    lo_mask = (freqs >= 80.0) & (freqs < 1000.0)
    hi_mask = (freqs >= 2500.0) & (freqs < 9000.0)

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    total_frames = max(1, (len(x) - nfft) // hop)
    for idx, start in enumerate(range(0, max(0, len(x) - nfft + 1), hop)):
        seg = x[start : start + nfft]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms < 1e-4:
            continue
        mag = np.abs(np.fft.rfft(seg * win)) + 1e-7
        mag2 = mag * mag

        # 48-band normalized log energy
        b_e = np.array([mag2[m].sum() if np.any(m) else 1e-12 for m in band_masks], dtype=np.float32)
        b_e = b_e / (b_e.sum() + 1e-12)
        b_log = np.log10(b_e + 1e-6)

        # Spectral tilt proxy for Fant Rd (0.4..2.5) and NHR proxy (0..1)
        e_lo = float(mag2[lo_mask].sum()) + 1e-12
        e_hi = float(mag2[hi_mask].sum()) + 1e-12
        tilt = float(np.clip(0.8 + 0.35 * np.log10(e_lo / e_hi), 0.35, 2.7))
        nhr = float(np.clip(e_hi / (e_lo + e_hi), 0.0, 1.0))

        # Rough pitch & centroid proxies
        peak_bin = int(np.argmax(mag[1 : len(mag) // 4])) + 1
        f0_est = float(freqs[peak_bin])
        pitch_norm = float(np.clip((np.log2(max(f0_est, 55.0) / 55.0)) / 4.5, 0.0, 1.0))
        centroid = float((freqs * mag).sum() / (mag.sum() + 1e-9))
        cent_norm = float(np.clip(centroid / 6000.0, 0.0, 1.0))
        log_rms = float(np.clip((np.log10(rms) + 4.0) / 4.0, 0.0, 1.0))
        t_norm = float(idx / max(1, total_frames))

        xs.append(np.array([pitch_norm, t_norm, log_rms, cent_norm], dtype=np.float32))
        ys.append(np.concatenate(([tilt, nhr], b_log)).astype(np.float32))

    if not xs:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 50), dtype=np.float32)
    return np.stack(xs), np.stack(ys)


class VoxTrajectoryMLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 128, out_dim: int = 50):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.h1 = nn.Linear(hidden, hidden)
        self.h2 = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.silu(self.in_proj(x))
        h = h + nn.silu(self.h1(h))
        h = h + nn.silu(self.h2(h))
        return self.out_proj(h)


def train_model(X: np.ndarray, Y: np.ndarray, epochs: int = 60, lr: float = 2e-3) -> Tuple[VoxTrajectoryMLP, float]:
    model = VoxTrajectoryMLP()
    mx.eval(model.parameters())
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-4)

    xm = mx.array(X)
    ym = mx.array(Y)

    def loss_fn(m: VoxTrajectoryMLP, bx: mx.array, by: mx.array) -> mx.array:
        pred = m(bx)
        # Weighted loss: Rd + NHR physics controls + 48-band spectral envelope
        phys_loss = mx.mean((pred[:, :2] - by[:, :2]) ** 2)
        env_loss = mx.mean((pred[:, 2:] - by[:, 2:]) ** 2)
        return 2.0 * phys_loss + env_loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    batch_size = min(256, len(X))
    rng = np.random.default_rng(2026)

    final_loss = 0.0
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        ep_loss = 0.0
        steps = 0
        for s in range(0, len(X), batch_size):
            idx = mx.array(perm[s : s + batch_size])
            loss, grads = loss_and_grad(model, xm[idx], ym[idx])
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            ep_loss += float(loss.item())
            steps += 1
        final_loss = ep_loss / max(1, steps)
        if ep % 15 == 0 or ep == epochs - 1:
            print(f"epoch {ep+1:3d}/{epochs}  loss={final_loss:.5f}")
    return model, final_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir", nargs="?", type=Path, help="Directory of dry SynthV 2 WAVs")
    ap.add_argument("--out", type=Path, default=Path("ref/models/smoke"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--smoke-test", action="store_true", help="Train on synthetic vocal-like frames to verify MLX")
    args = ap.parse_args()

    if args.smoke_test:
        sr = 48000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        f0 = 220.0 * (1.0 + 0.02 * np.sin(2 * np.pi * 5.5 * t))
        phase = np.cumsum(f0 / sr) * 2 * np.pi
        sig = (0.5 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)).astype(np.float32)
        X, Y = extract_4ms_frames(sig, sr)
    else:
        if not args.capture_dir or not args.capture_dir.is_dir():
            raise SystemExit("Provide a valid capture_dir of SynthV 2 WAVs or pass --smoke-test")
        xs, ys = [], []
        for wp in sorted(args.capture_dir.glob("*.wav")):
            sr, arr = read_wav_mono_48k(wp)
            fx, fy = extract_4ms_frames(arr, sr)
            if len(fx) > 0:
                xs.append(fx)
                ys.append(fy)
                print(f"Loaded {wp.name}: {len(fx)} frames")
        if not xs:
            raise SystemExit(f"No valid audio frames found in {args.capture_dir}")
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)

    print(f"Training VoxTrajectoryMLP on {len(X)} 4ms frames ({mx.default_device()})...")
    model, final_loss = train_model(X, Y, epochs=args.epochs)

    args.out.mkdir(parents=True, exist_ok=True)
    weights_path = args.out / "vox_trajectory.safetensors"
    model.save_weights(str(weights_path))
    meta = {
        "schema": "soma.craft/0.1",
        "model": "VoxTrajectoryMLP",
        "in_dim": 4,
        "hidden": 128,
        "out_dim": 50,
        "frames": int(len(X)),
        "final_loss": float(final_loss),
        "weights_file": "vox_trajectory.safetensors",
    }
    (args.out / "craft.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved weights -> {weights_path}")


if __name__ == "__main__":
    main()
