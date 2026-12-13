#!/usr/bin/env python3
"""
Bit-exact CoreAudio HAL (BlackHole 2ch) + CoreMIDI capture harness for
Synthesizer V Studio 2 Pro, following pms-education CAPTURE_METHODOLOGY.md.

Modes:
  1) --svp <file.svp> --out <out.wav> --dur <secs>
     Starts /tmp/rec_blackhole, focuses Synthesizer V Studio 2 Pro, triggers
     Spacebar playback from start (Home + Space), records full phrase + tail,
     and runs the 0-click / peak / tail-RMS quality gate.

  2) --midi-grid --out <out.wav>
     Sends a calibrated MIDI pitch + CC expression sweep to IAC Driver Bus 1
     via /tmp/midi_play while recording BlackHole 2ch via /tmp/rec_blackhole.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import time
import wave
from pathlib import Path
from typing import Tuple

import numpy as np

REC_BIN = Path("/tmp/rec_blackhole")
MIDI_BIN = Path("/tmp/midi_play")
REC_SRC = Path("/Users/xmacbookm5/Projects/pms-education/tools/rec_blackhole.swift")
MIDI_SRC = Path("/Users/xmacbookm5/Projects/pms-education/tools/midi_play.swift")


def ensure_binaries() -> None:
    if not REC_BIN.exists():
        subprocess.run(["swiftc", "-O", str(REC_SRC), "-o", str(REC_BIN)], check=True)
    if not MIDI_BIN.exists():
        subprocess.run(["swiftc", "-O", str(MIDI_SRC), "-o", str(MIDI_BIN)], check=True)


def quality_gate(wav_path: Path) -> Tuple[bool, dict]:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        mono = arr.reshape(-1, ch).mean(axis=1)
    else:
        mono = arr

    peak = float(np.max(np.abs(mono)) + 1e-12)
    peak_db = 20.0 * math.log10(peak)
    diff = np.abs(np.diff(mono))
    mean_diff = float(np.mean(diff) + 1e-12)
    clicks = int(np.sum(diff > 25.0 * mean_diff))

    tail = mono[-int(sr * 0.1) :] if len(mono) > int(sr * 0.1) else mono
    tail_rms = float(np.sqrt(np.mean(tail * tail) + 1e-12))
    tail_db = 20.0 * math.log10(tail_rms)

    ok = (clicks == 0) and (-45.0 < peak_db < -0.5) and (tail_db < -55.0)
    return ok, {
        "clicks": clicks,
        "peak_dbfs": round(peak_db, 2),
        "tail_rms_dbfs": round(tail_db, 2),
        "duration_s": round(len(mono) / sr, 2),
    }


def trigger_synthv_play() -> None:
    script = """
    tell application "Synthesizer V Studio 2 Pro" to activate
    delay 0.2
    tell application "System Events"
        key code 115 -- Home (return to start)
        delay 0.1
        key code 49  -- Space (Play)
    end tell
    """
    subprocess.run(["osascript", "-e", script], check=True)


def trigger_synthv_stop() -> None:
    script = """
    tell application "System Events"
        key code 49 -- Space (Stop)
    end tell
    """
    subprocess.run(["osascript", "-e", script], check=False)


def build_midi_grid_script() -> Tuple[str, float]:
    """Build a 12-note pitch + vibrato/loudness sweep script for IAC Bus 1."""
    lines = []
    t = 0.2
    notes = [48, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76]
    for n in notes:
        lines.append(f"{t:.3f} 144 {n} 104")
        # Gentle CC11 loudness swell
        lines.append(f"{t+0.02:.3f} 176 11 95")
        lines.append(f"{t+0.35:.3f} 176 11 118")
        lines.append(f"{t+0.80:.3f} 128 {n} 0")
        t += 1.05
    total_dur = t + 1.5  # >= 1.3s tail
    return "\n".join(lines) + "\n", total_dur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dur", type=float, default=28.0, help="Recording duration in seconds (for --transport)")
    ap.add_argument("--transport", action="store_true", help="Record SynthV 2 Pro playback via Home+Space")
    ap.add_argument("--midi-grid", action="store_true", help="Send MIDI grid over IAC Driver Bus 1")
    args = ap.parse_args()

    ensure_binaries()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.midi_grid:
        script, dur = build_midi_grid_script()
        rec = subprocess.Popen([str(REC_BIN), f"{dur:.2f}", str(args.out)])
        time.sleep(0.25)
        subprocess.run([str(MIDI_BIN), "0"], input=script, text=True, check=True)
        rec.wait()
    else:
        rec = subprocess.Popen([str(REC_BIN), f"{args.dur:.2f}", str(args.out)])
        time.sleep(0.25)
        trigger_synthv_play()
        rec.wait()
        trigger_synthv_stop()

    ok, stats = quality_gate(args.out)
    print(f"Captured {args.out} | gate={'PASS' if ok else 'WARN'} | {stats}")


if __name__ == "__main__":
    main()
