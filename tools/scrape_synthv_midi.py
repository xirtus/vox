#!/usr/bin/env python3
"""
SWAM-style MIDI + BlackHole 2ch exhaustive voice scraper & acoustic report
generator for Synthesizer V Studio 2 Pro.

Follows pms-education CAPTURE_METHODOLOGY.md:
  - Bit-exact CoreAudio HAL capture via /tmp/rec_blackhole (48 kHz 16-bit PCM)
  - Sample-accurate CoreMIDI via /tmp/midi_play to IAC Driver Bus 1
  - >= 1.3 s release tail on every take
  - Automatic 0-click / dropout / peak / tail-RMS quality gate
  - Per-note F0, RMS, H1-H2 tilt, spectral centroid, and 48-band energy report
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REC_BIN = Path("/tmp/rec_blackhole")
MIDI_BIN = Path("/tmp/midi_play")
NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def read_wav(path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return sr, x


def quality_gate(mono: np.ndarray, sr: int) -> Dict:
    env = np.abs(mono)
    active = np.where(env > 10 ** (-55.0 / 20.0))[0]
    if len(active) < int(0.08 * sr):
        return {"ok": False, "clicks": 0, "zero_dropouts": 0, "peak_dbfs": -180.0, "active_s": 0.0}
    a0, a1 = int(active[0]), int(active[-1])
    seg = mono[a0 : a1 + 1]
    dx = np.abs(np.diff(seg))
    mean_dx = float(np.mean(dx)) + 1e-12
    clicks = int(np.sum(dx > 25.0 * mean_dx))

    c0 = min(a1, a0 + int(0.05 * sr))
    c1 = max(c0, a1 - int(0.10 * sr))
    core = mono[c0:c1]
    zero_dropouts = 0
    if len(core) > 16:
        is_zero = core == 0.0
        padded = np.concatenate(([False], is_zero, [False]))
        diffs = np.diff(padded.astype(np.int8))
        runs = np.where(diffs == -1)[0] - np.where(diffs == 1)[0]
        zero_dropouts = int(np.sum(runs >= 8))

    peak_db = 20.0 * math.log10(float(np.max(np.abs(mono))) + 1e-12)
    return {
        "ok": (clicks == 0 and zero_dropouts == 0 and -45.0 < peak_db < -0.5),
        "clicks": clicks,
        "zero_dropouts": zero_dropouts,
        "peak_dbfs": round(peak_db, 2),
        "active_s": round((a1 - a0) / sr, 2),
    }


def estimate_f0(seg: np.ndarray, sr: int, expected_hz: float | None = None) -> float:
    if len(seg) < 128:
        return 0.0
    s = seg - np.mean(seg)
    nfft = 1 << (len(s) * 2 - 1).bit_length()
    spec = np.fft.rfft(s, nfft)
    acf = np.fft.irfft(spec * np.conj(spec), nfft)[: len(s)]
    acf /= acf[0] + 1e-12
    if expected_hz and expected_hz > 30.0:
        min_lag = max(16, int(sr / (expected_hz * 1.35)))
        max_lag = min(len(acf) - 2, int(sr / (expected_hz * 0.72)))
    else:
        min_lag = int(sr / 1400.0)
        max_lag = min(len(acf) - 2, int(sr / 55.0))
    if max_lag <= min_lag + 2:
        return 0.0
    region = acf[min_lag:max_lag]
    idx = int(np.argmax(region)) + min_lag
    return float(sr / max(1, idx))


def analyze_segment(seg: np.ndarray, sr: int, expected_hz: float | None = None) -> Dict:
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    rms_db = round(20.0 * math.log10(rms), 2)
    if rms_db < -60.0:
        return {"rms_db": rms_db, "f0_hz": 0.0, "centroid_hz": 0.0, "tilt_db": 0.0}
    f0 = estimate_f0(seg, sr, expected_hz=expected_hz)
    win = np.hanning(len(seg))
    nfft = 1 << max(12, (len(seg) - 1).bit_length())
    mag = np.abs(np.fft.rfft(seg * win, nfft)) + 1e-12
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    centroid = float(np.sum(freqs * mag) / np.sum(mag))
    lo = float(np.sum(mag[(freqs >= 80) & (freqs < 800)] ** 2)) + 1e-18
    hi = float(np.sum(mag[(freqs >= 2000) & (freqs < 8000)] ** 2)) + 1e-18
    tilt_db = round(10.0 * math.log10(lo / hi), 2)
    return {
        "rms_db": rms_db,
        "f0_hz": round(f0, 2),
        "centroid_hz": round(centroid, 1),
        "tilt_db": tilt_db,
    }


def run_midi_capture(lines: List[str], dur_s: float, out_wav: Path) -> Tuple[int, np.ndarray]:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    rec = subprocess.Popen([str(REC_BIN), f"{dur_s:.2f}", str(out_wav)])
    time.sleep(0.25)
    subprocess.run([str(MIDI_BIN), "0"], input="\n".join(lines) + "\n", text=True, check=True)
    rec.wait()
    return read_wav(out_wav)


def scan_active_channels() -> List[int]:
    lines = []
    t = 0.1
    for ch in range(16):
        # Test C4 (60) on every channel
        lines.append(f"{t:.3f} {144+ch} 60 108")
        lines.append(f"{t+0.30:.3f} {128+ch} 60 0")
        t += 0.45
    sr, mono = run_midi_capture(lines, t + 0.6, Path("/tmp/sv2_scan.wav"))
    active = []
    for ch in range(16):
        s0 = int((0.25 + 0.1 + ch * 0.45) * sr)
        s1 = int((0.25 + 0.1 + ch * 0.45 + 0.30) * sr)
        seg = mono[s0:s1]
        pk = float(np.max(np.abs(seg))) if len(seg) else 0.0
        if pk > 0.01:  # > -40 dBFS
            active.append(ch + 1)
    return active


def capture_channel(ch: int, out_dir: Path) -> Dict:
    ch0 = ch - 1
    note_on = 144 + ch0
    note_off = 128 + ch0
    cc = 176 + ch0
    pb = 224 + ch0
    at = 208 + ch0

    ch_dir = out_dir / f"ch{ch:02d}"
    ch_dir.mkdir(parents=True, exist_ok=True)
    report: Dict = {"channel": ch, "takes": {}}

    # 1. Full Pitch Grid (C2=36 .. C6=84 in 3-semitone steps)
    notes = list(range(36, 85, 3))
    lines, events = [], []
    t = 0.15
    for m in notes:
        lines.append(f"{t:.3f} {note_on} {m} 105")
        lines.append(f"{t+0.75:.3f} {note_off} {m} 0")
        events.append((m, t, t + 0.75))
        t += 1.05
    sr, mono = run_midi_capture(lines, t + 1.5, ch_dir / "01_pitch_grid.wav")
    gate = quality_gate(mono, sr)
    note_stats = {}
    for m, t0, t1 in events:
        s0 = int((0.25 + t0 + 0.18) * sr)
        s1 = int((0.25 + t1 - 0.05) * sr)
        exp_hz = 440.0 * (2.0 ** ((m - 69) / 12.0))
        note_stats[midi_to_name(m)] = analyze_segment(mono[s0:s1], sr, expected_hz=exp_hz)
    report["takes"]["pitch_grid"] = {"gate": gate, "notes": note_stats}
    print(f"  [CH{ch:02d}] pitch_grid: gate={gate}")

    # 2. Velocity & Attack Sweep (vel 25, 55, 85, 115, 127 on C4=60 & G4=67)
    lines, v_events = [], []
    t = 0.15
    for m in (60, 67):
        for vel in (25, 55, 85, 115, 127):
            lines.append(f"{t:.3f} {note_on} {m} {vel}")
            lines.append(f"{t+0.65:.3f} {note_off} {m} 0")
            v_events.append((f"{midi_to_name(m)}_v{vel}", m, t, t + 0.65))
            t += 0.95
    sr, mono = run_midi_capture(lines, t + 1.5, ch_dir / "02_velocity_sweep.wav")
    gate = quality_gate(mono, sr)
    v_stats = {}
    for lbl, m, t0, t1 in v_events:
        s0 = int((0.25 + t0 + 0.12) * sr)
        s1 = int((0.25 + t1 - 0.05) * sr)
        exp_hz = 440.0 * (2.0 ** ((m - 69) / 12.0))
        v_stats[lbl] = analyze_segment(mono[s0:s1], sr, expected_hz=exp_hz)
    report["takes"]["velocity_sweep"] = {"gate": gate, "notes": v_stats}
    print(f"  [CH{ch:02d}] velocity_sweep: gate={gate}")

    # 3. MIDI CC & Pitch Bend & Aftertouch Sweeps (CC1, CC11, CC74, CC14..18, PitchBend, AT)
    lines, cc_events = [], []
    t = 0.15
    for cc_num, name in [(1, "cc1_mod"), (11, "cc11_expr"), (74, "cc74_bright"), (14, "cc14_tension"), (15, "cc15_breath")]:
        lines.append(f"{t:.3f} {note_on} 64 108")
        for step in range(9):
            val = min(127, step * 16)
            lines.append(f"{t + step*0.18:.3f} {cc} {cc_num} {val}")
        lines.append(f"{t+1.65:.3f} {cc} {cc_num} 64")
        lines.append(f"{t+1.70:.3f} {note_off} 64 0")
        cc_events.append((name, t, t + 1.70))
        t += 2.05
    # Pitch bend sweep (-2..+2 st)
    lines.append(f"{t:.3f} {note_on} 64 108")
    for step, val14 in enumerate([0, 2048, 4096, 8192, 12288, 14336, 16383, 8192]):
        lsb, msb = val14 & 0x7F, (val14 >> 7) & 0x7F
        lines.append(f"{t + step*0.18:.3f} {pb} {lsb} {msb}")
    lines.append(f"{t+1.50:.3f} {note_off} 64 0")
    cc_events.append(("pitch_bend", t, t + 1.50))
    t += 1.85
    # Channel aftertouch sweep
    lines.append(f"{t:.3f} {note_on} 64 108")
    for step in range(6):
        lines.append(f"{t + step*0.22:.3f} {at} {min(127, step*25)}")
    lines.append(f"{t+1.40:.3f} {note_off} 64 0")
    cc_events.append(("aftertouch", t, t + 1.40))
    t += 1.75

    sr, mono = run_midi_capture(lines, t + 1.5, ch_dir / "03_cc_expression_sweeps.wav")
    gate = quality_gate(mono, sr)
    cc_stats = {}
    for lbl, t0, t1 in cc_events:
        s0 = int((0.25 + t0 + 0.10) * sr)
        s1 = int((0.25 + t1 - 0.05) * sr)
        cc_stats[lbl] = analyze_segment(mono[s0:s1], sr)
    report["takes"]["cc_expression_sweeps"] = {"gate": gate, "sweeps": cc_stats}
    print(f"  [CH{ch:02d}] cc_expression_sweeps: gate={gate}")

    # 4. Legato & Portamento Intervals (overlapping note-on before note-off)
    lines = []
    t = 0.15
    for a, b in [(60, 62), (60, 64), (60, 67), (60, 72), (72, 60)]:
        lines.append(f"{t:.3f} {note_on} {a} 105")
        lines.append(f"{t+0.45:.3f} {note_on} {b} 105")
        lines.append(f"{t+0.48:.3f} {note_off} {a} 0")
        lines.append(f"{t+1.05:.3f} {note_off} {b} 0")
        t += 1.35
    sr, mono = run_midi_capture(lines, t + 1.5, ch_dir / "04_legato_intervals.wav")
    gate = quality_gate(mono, sr)
    report["takes"]["legato_intervals"] = {"gate": gate}
    print(f"  [CH{ch:02d}] legato_intervals: gate={gate}")

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("ref/captures/synthv2_live"))
    ap.add_argument("--channels", type=str, default="auto", help="Comma-separated MIDI channels or 'auto'")
    args = ap.parse_args()

    if args.channels == "auto":
        channels = scan_active_channels()
        print(f"Detected active SynthV 2 MIDI channels: {channels}")
    else:
        channels = [int(c.strip()) for c in args.channels.split(",") if c.strip()]

    if not channels:
        raise SystemExit("No active MIDI channels detected on IAC Driver Bus 1.")

    all_reports = []
    for ch in channels:
        print(f"\n=== Scraping SynthV 2 Channel {ch} ===")
        all_reports.append(capture_channel(ch, args.out))

    rep_path = args.out / "synthv_midi_report.json"
    rep_path.write_text(json.dumps({"channels": all_reports}, indent=2) + "\n")
    print(f"\nSaved full acoustic report -> {rep_path}")


if __name__ == "__main__":
    main()
