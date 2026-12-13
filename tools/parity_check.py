#!/usr/bin/env python3
"""
48-band spectral parity checker & blind A/B listening desk for moan-vox.

Mirrors the pms-education CALL_AND_PARITY.md (< 0.02 total-variation distance)
methodology for SynthV Studio 2 reference captures vs. moan-vox renders.

Usage:
  python3 tools/parity_check.py <ref_wav_or_dir> <test_wav_or_dir> [--out out/vocal-pass/listen]
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import random
import struct
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def read_wav_mono(path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        val = (b[:, 0].astype(np.int32)
               | (b[:, 1].astype(np.int32) << 8)
               | (b[:, 2].astype(np.int32) << 16))
        val = np.where(val & 0x800000, val - 0x1000000, val)
        arr = val.astype(np.float64) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return sr, arr


def band_energy_shares_48(x: np.ndarray, sr: int, fmin: float = 55.0, fmax: float = 16000.0) -> np.ndarray:
    """Compute 48 log-spaced normalized mono spectral energy shares (CALL_AND_PARITY.md metric)."""
    if len(x) < 1024:
        return np.full(48, 1.0 / 48.0)
    nfft = 4096
    hop = 1024
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    edges = np.geomspace(fmin, min(fmax, sr * 0.49), 49)

    band_e = np.zeros(48, dtype=np.float64)
    for start in range(0, len(x) - nfft + 1, hop):
        frame = x[start : start + nfft] * win
        mag2 = np.abs(np.fft.rfft(frame)) ** 2
        for b in range(48):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if np.any(m):
                band_e[b] += mag2[m].sum()
    total = band_e.sum()
    if total <= 1e-18:
        return np.full(48, 1.0 / 48.0)
    return band_e / total


def tv_distance_48(ref: np.ndarray, test: np.ndarray, sr_ref: int, sr_test: int) -> float:
    p = band_energy_shares_48(ref, sr_ref)
    q = band_energy_shares_48(test, sr_test)
    return float(0.5 * np.abs(p - q).sum())


def mr_stft_loss(ref: np.ndarray, test: np.ndarray) -> float:
    n = min(len(ref), len(test))
    if n < 512:
        return 0.0
    r = ref[:n] / (np.max(np.abs(ref[:n])) + 1e-9)
    t = test[:n] / (np.max(np.abs(test[:n])) + 1e-9)
    loss = 0.0
    for nfft in (512, 1024, 2048):
        hop = nfft // 4
        if n < nfft:
            continue
        win = np.hanning(nfft)
        sr_l = []
        st_l = []
        for s in range(0, n - nfft + 1, hop):
            sr_l.append(np.abs(np.fft.rfft(r[s : s + nfft] * win)))
            st_l.append(np.abs(np.fft.rfft(t[s : s + nfft] * win)))
        mr = np.stack(sr_l)
        mt = np.stack(st_l)
        sc = np.linalg.norm(mr - mt) / (np.linalg.norm(mr) + 1e-9)
        lm = np.mean(np.abs(np.log(mr + 1e-5) - np.log(mt + 1e-5)))
        loss += float(sc + lm)
    return loss / 3.0


def build_blind_html(rows: List[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    cards = []
    for row in rows:
        swap = rng.random() < 0.5
        a_src = row["test_rel"] if swap else row["ref_rel"]
        b_src = row["ref_rel"] if swap else row["test_rel"]
        a_lbl = "moan-vox" if swap else "SynthV 2 Reference"
        b_lbl = "SynthV 2 Reference" if swap else "moan-vox"
        badge = "PASS" if row["tv48"] < 0.02 else "GAP"
        cards.append(
            f"""<div class="card">
  <div class="hdr"><strong>{html.escape(row['name'])}</strong>
  <span class="badge {'pass' if badge=='PASS' else 'gap'}">{badge} · TV48={row['tv48']:.4f} · MR-STFT={row['mr_stft']:.3f}</span></div>
  <div class="row">
    <div><div class="lbl">Clip A</div><audio controls src="{html.escape(a_src)}"></audio></div>
    <div><div class="lbl">Clip B</div><audio controls src="{html.escape(b_src)}"></audio></div>
  </div>
  <details><summary>Reveal identity</summary><p>A = {a_lbl} | B = {b_lbl}</p></details>
</div>"""
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Moan-Vox Blind Parity Desk</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0b0e14;color:#e6edf3;max-width:960px;margin:24px auto;padding:0 16px}}
.card{{background:#151b26;border:1px solid #263042;border-radius:10px;padding:14px;margin:12px 0}}
.hdr{{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}}
.row{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.lbl{{font-size:12px;color:#8b949e;margin-bottom:4px}}
.badge{{font-size:12px;padding:2px 8px;border-radius:99px;font-weight:600}}
.pass{{background:#123d28;color:#4ade80}} .gap{{background:#3f1b1e;color:#f87171}}
audio{{width:100%}} summary{{cursor:pointer;color:#7dd3fc;font-size:13px;margin-top:8px}}
</style></head><body>
<h1>Moan-Vox 1:1 Parity Listening Desk</h1>
<p>Gate: 48-band normalized spectral total-variation distance &lt; 0.0200 ({sum(1 for r in rows if r['tv48'] < 0.02)}/{len(rows)} passing).</p>
{''.join(cards)}
</body></html>"""
    (out_dir / "index.html").write_text(doc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path, help="Reference WAV or directory")
    ap.add_argument("test", type=Path, help="Test WAV or directory")
    ap.add_argument("--out", type=Path, default=Path("out/vocal-pass/listen"))
    args = ap.parse_args()

    pairs: List[Tuple[str, Path, Path]] = []
    if args.ref.is_file() and args.test.is_file():
        pairs.append((args.ref.stem, args.ref, args.test))
    elif args.ref.is_dir() and args.test.is_dir():
        for rp in sorted(args.ref.glob("*.wav")):
            tp = args.test / rp.name
            if tp.exists():
                pairs.append((rp.stem, rp, tp))
    else:
        raise SystemExit("ref and test must both be files or both be directories")

    if not pairs:
        raise SystemExit("No matching WAV pairs found.")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, rp, tp in pairs:
        sr_r, xr = read_wav_mono(rp)
        sr_t, xt = read_wav_mono(tp)
        tv = tv_distance_48(xr, xt, sr_r, sr_t)
        stft = mr_stft_loss(xr, xt)
        ref_rel = os.path.relpath(rp.resolve(), args.out.resolve())
        test_rel = os.path.relpath(tp.resolve(), args.out.resolve())
        rows.append({"name": name, "tv48": tv, "mr_stft": stft, "ref_rel": ref_rel, "test_rel": test_rel})
        status = "PASS" if tv < 0.02 else "GAP "
        print(f"[{status}] {name:32s}  TV48={tv:.5f}  MR-STFT={stft:.4f}")

    csv_path = args.out / "parity.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "tv48", "mr_stft", "ref_rel", "test_rel"])
        w.writeheader()
        w.writerows(rows)

    build_blind_html(rows, args.out)
    passes = sum(1 for r in rows if r["tv48"] < 0.02)
    print(f"\nSummary: {passes}/{len(rows)} clear TV48 < 0.02 | Desk: {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
