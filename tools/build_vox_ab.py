#!/usr/bin/env python3
"""Build local matched pairs for the eight voice presets and optional sibling PMS studio."""
import hashlib
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from score_phrases import (BIN_PATH, CAPTURES_DIR, DEFAULT_OUT_JSON, PICKUP, VOICE_MAP,
                           VOX_ROOT, audio_dir, rap_spec, read_wav_mono)

DOCS = VOX_ROOT / "docs"
PMS = VOX_ROOT.parent / "pms-education/docs/pms-studio"
LABELS = ["Natalie 2", "Hayden 2", "Ritchy 2", "Sheena 2", "Mo Xu", "Kevin", "NYL II", "SOLARIA"]
SR = 48000


def samples(path):
    rate, x = read_wav_mono(path)
    if rate != SR or not np.isfinite(x).all() or max(abs(x)) < 1e-6:
        raise ValueError(f"Invalid clip {path}")
    return x


def save(name, x):
    pcm = np.rint(x * 32767).astype("<i2")
    path = DOCS / "ab_clips" / f"vox_{name}.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((2, 2, SR, 0, "NONE", "NONE"))
        w.writeframes(pcm.repeat(2).tobytes())
    if PMS.exists():
        shutil.copy2(path, PMS / "ab_clips")
    return f"ab_clips/{path.name}?v={hashlib.sha256(pcm.tobytes()).hexdigest()[:10]}"


def pair(key, tag, title, ref, ours):
    if len(ref) != len(ours):
        raise ValueError(f"Unequal durations for {key} {tag}")
    # Equal integrated RMS, common headroom. No compression or EQ in the player.
    a, b = [x / np.sqrt(np.mean(x*x)) for x in (ref, ours)]
    gain = 0.7079 / max(np.max(abs(a)), np.max(abs(b)))
    prefix = key + "_" + tag
    left = save(prefix + "ref", a * gain)
    right = save(prefix + "pms", b * gain)
    return f'''<h3>{title}</h3><div class="pair">
    <label>SynthV 2<audio controls preload="none" src="{left}"></audio></label>
    <label>Moan-Vox<audio controls preload="none" src="{right}"></audio></label>
    </div>'''


def vowels(parts):
    out = []
    for part in parts:
        x = part.copy()
        fade = np.linspace(0, 1, 200)
        x[:200] *= fade
        x[-200:] *= fade[::-1]
        out.extend([x, np.zeros(5760)])
    return np.concatenate(out)


def card(folder, key, label, result):
    slug = VOICE_MAP[key]["vox_slug"]
    note = 60 if key in ("natalie_2", "sheena_2", "mo_xu", "solaria") else 55
    projects = json.loads((CAPTURES_DIR / key / "capture_manifest.json").read_text())["projects"]
    specs = [f"{key}_{ph}|{slug}|{note}|0.85|{ph}|1|vibrato_env=0;choir_voices=0" for ph in ("aa","iy","uw")]
    specs.append(rap_spec(key))
    spec = folder / "spec.txt"
    spec.write_text("\n".join(specs))
    subprocess.run([BIN_PATH, "bench", spec, folder], check=True)
    grid = "01_vowels_and_pitch_grid"
    raw = samples(audio_dir(key) / (grid + ".wav"))
    ref = []
    for vowel in ("ah","ee","oo"):
        ev = next(e for e in projects[grid]["events"] if e["vowel"] == vowel and e["midi"] == note)
        start = round(ev["start_s"] * SR)
        ref.append(raw[start:start+40800])
    ours = [samples(folder / f"{key}_{ph}.wav") for ph in ("aa","iy","uw")]
    v = pair(key, "", f"Vowels · /a/ /i/ /u/ · MIDI {note}", vowels(ref), vowels(ours))
    project = "04_singing_and_rap_phrases"
    rap = "phrase_05_rap_plosives"
    ev = next(e for e in projects[project]["events"] if e["id"] == rap)
    original = samples(audio_dir(key) / (project + ".wav"))
    rendered = samples(folder / (rap + ".wav"))
    r = pair(key, "rap_", "Rap · 12 syllables", original[round(ev["start_s"]*SR):round(ev["end_s"]*SR)],
             rendered[round(PICKUP*SR):])
    demo = folder / "phrase.wav"
    subprocess.run([BIN_PATH, "phrase", slug, demo], check=True)
    x = samples(demo)
    url = save(key + "_phrase", x * .7079 / np.max(abs(x)))
    corr = result["phrases"]["rap_plosives"]["env_r_4ms"]
    err = result["vowel_grid"]["clip_eq_mae_7"]
    return f'''<article><h2>{label} <small>{slug}</small></h2>
    <p>Rap envelope r = {corr:.3f} · Vowel grid error {err:.2f} dB</p>{r}{v}
    <details><summary>Moan-Vox singing demo</summary><audio controls preload="none" src="{url}"></audio></details></article>'''


def main():
    report = json.loads(DEFAULT_OUT_JSON.read_text())
    if hashlib.sha256(BIN_PATH.read_bytes()).hexdigest() != report["binary_sha256"]:
        raise ValueError("Run score_phrases.py with this release build first")
    rows = {v["voice_key"]: v for v in report["per_voice"]}
    destinations = [DOCS]
    if PMS.exists():
        destinations.append(PMS)
        studio = PMS / "moan-vox"
        studio.mkdir(exist_ok=True)
        for name in ("index.html", "moan_vox.wasm", "vox-worklet.js"):
            shutil.copy2(DOCS / name, studio)
    for dst in destinations:
        (dst / "ab_clips").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cards = "\n".join(card(Path(tmp), key, label, rows[key])
                          for key, label in zip(VOICE_MAP, LABELS, strict=True))
    template = (VOX_ROOT / "tools/vox_ab.template.html").read_text()
    for dst in destinations:
        link = "moan-vox/index.html" if dst == PMS else "index.html"
        (dst / "vox_ab.html").write_text(template.replace("{{studio}}", link).replace("{{cards}}", cards))


if __name__ == "__main__":
    main()
