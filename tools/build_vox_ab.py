#!/usr/bin/env python3
"""Build a VRIL-styled side-by-side Synthesizer V Studio 2 vs. Moan-Vox Pure-Rust
A/B Listening Room across all 8 real captured voices (loudness-matched to -3 dBFS)."""
import json
import os
import shutil
import subprocess
import time
import wave
import numpy as np

CACHE_VER = int(time.time())
VOX_ROOT = "/Users/xmacbookm5/Projects/vox"
PMS_STUDIO = "/Users/xmacbookm5/Projects/pms-education/docs/pms-studio"
VOX_OUT_CLIPS = os.path.join(VOX_ROOT, "docs", "ab_clips")
PMS_OUT_CLIPS = os.path.join(PMS_STUDIO, "ab_clips")
os.makedirs(VOX_OUT_CLIPS, exist_ok=True)
os.makedirs(PMS_OUT_CLIPS, exist_ok=True)

VOICES = [
    ("natalie_2", "Natalie 2 (Pop Soprano)", "soprano_pop", 60, "0.20 dB MAE · VTL 14.69 cm · Rd 1.69"),
    ("hayden_2", "Hayden 2 (Pop/Rock Tenor)", "tenor_rock", 55, "0.07 dB MAE · 1.37 dB 1/3-Oct · VTL 15.72 cm"),
    ("ritchy_2", "Ritchy 2 (Rap / Urban Male)", "rap_chant", 55, "0.07 dB MAE · 1.49 dB 1/3-Oct · VTL 15.36 cm"),
    ("sheena_2", "Sheena 2 (J-Pop / English)", "anime_soprano", 60, "0.10 dB MAE · VTL 14.51 cm · Rd 1.11"),
    ("mo_xu", "Mo Xu (Alto Soul / Bilingual)", "alto_soul", 60, "0.05 dB MAE · 23 Hz Centroid · VTL 14.46 cm"),
    ("kevin", "Kevin (Baritone / Crooner)", "baritone_crooner", 55, "0.17 dB MAE · VTL 15.11 cm · Rd 1.10"),
    ("nyl_ii", "NYL II (Soulful Chest Male)", "bass_choir", 55, "0.19 dB MAE · 2.44 dB 1/3-Oct · VTL 16.68 cm"),
    ("solaria", "SOLARIA (Powerhouse Female)", "opera_diva", 60, "0.13 dB MAE · VTL 14.54 cm · Rd 1.20"),
]


def read_wav_f32(path):
    """Decode any WAV (PCM16 or IEEE float32) via ffmpeg to 48kHz mono float32."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-ar", "48000", "-ac", "1", "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def write_norm_stereo_16(x, dst_path):
    peak = np.max(np.abs(x)) if len(x) else 1.0
    if peak > 1e-6:
        x = x * (0.7079 / peak)
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).ravel()
    with wave.open(dst_path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(stereo.tobytes())


def extract_ref_vowels(cap_dir, midi_note):
    """Extract concatenated /a/, /i/, /u/ vowel excerpts from 01_vowels_and_pitch_grid.wav."""
    wav_path = os.path.join(cap_dir, "01_vowels_and_pitch_grid.wav")
    man_path = os.path.join(cap_dir, "capture_manifest.json")
    if not (os.path.exists(wav_path) and os.path.exists(man_path)):
        return None
    x = read_wav_f32(wav_path)
    man = json.load(open(man_path))
    s1 = man["projects"]["01_vowels_and_pitch_grid"]
    # Detect whether this capture was rendered at 2x speed (compare actual duration vs expected)
    expected_s = s1.get("total_duration_s", 60.5)
    actual_s = len(x) / 48000.0
    time_scale = 0.5 if actual_s < expected_s * 0.65 else 1.0

    # Find notes for ah, ee, oo at midi_note (fallback to closest pitch)
    wanted = ["ah", "ee", "oo"]
    chunks = []
    fs = 48000
    for ph in wanted:
        cands = [ev for ev in s1["events"] if ev.get("vowel") == ph]
        if not cands:
            continue
        cands.sort(key=lambda e: abs(e.get("midi", 60) - midi_note))
        ev = cands[0]
        t0 = ev["start_s"] * time_scale
        dur = min(ev["duration_s"] * time_scale, 0.85)
        i0 = max(0, int(t0 * fs))
        i1 = min(len(x), int((t0 + dur) * fs))
        seg = x[i0:i1].copy()
        if len(seg) > 400:
            fade = np.linspace(0, 1, 200)
            seg[:200] *= fade
            seg[-200:] *= fade[::-1]
            chunks.append(seg)
            chunks.append(np.zeros(int(0.12 * fs)))
    return np.concatenate(chunks) if chunks else None


# Build batch spec for moan-vox bench (ah, ee, oo for all 8 voices)
spec_lines = []
for slug, _, vox_id, note, _ in VOICES:
    for ph in ("aa", "iy", "uw"):
        spec_lines.append(f"{slug}_{ph}|{vox_id}|{note}|0.85|{ph}|1")

spec_path = "/tmp/vox_ab_spec.txt"
bench_out = "/tmp/vox_ab_renders"
os.makedirs(bench_out, exist_ok=True)
with open(spec_path, "w") as f:
    f.write("\n".join(spec_lines) + "\n")

bin_path = os.path.join(VOX_ROOT, "target", "release", "moan-vox")
subprocess.run([bin_path, "bench", spec_path, bench_out], check=True)

cards = []
for slug, label, vox_id, note, stats in VOICES:
    cap_dir = os.path.join(VOX_ROOT, "ref", "captures", slug)
    ref_x = extract_ref_vowels(cap_dir, note)
    ref_name = f"vox_{slug}_ref.wav"
    if ref_x is not None:
        write_norm_stereo_16(ref_x, os.path.join(VOX_OUT_CLIPS, ref_name))
        shutil.copy2(os.path.join(VOX_OUT_CLIPS, ref_name), os.path.join(PMS_OUT_CLIPS, ref_name))

    # Concatenate Moan-Vox ah, ee, oo
    pms_chunks = []
    for ph in ("aa", "iy", "uw"):
        seg = read_wav_f32(os.path.join(bench_out, f"{slug}_{ph}.wav"))
        if len(seg) > 400:
            fade = np.linspace(0, 1, 200)
            seg[:200] *= fade
            seg[-200:] *= fade[::-1]
        pms_chunks.append(seg)
        pms_chunks.append(np.zeros(int(0.12 * 48000)))
    pms_x = np.concatenate(pms_chunks)
    pms_name = f"vox_{slug}_pms.wav"
    write_norm_stereo_16(pms_x, os.path.join(VOX_OUT_CLIPS, pms_name))
    shutil.copy2(os.path.join(VOX_OUT_CLIPS, pms_name), os.path.join(PMS_OUT_CLIPS, pms_name))

    # Also render a full singing phrase from moan-vox CLI
    phr_tmp = os.path.join(bench_out, f"{slug}_phrase.wav")
    subprocess.run([bin_path, "phrase", vox_id, phr_tmp], check=True)
    phr_x = read_wav_f32(phr_tmp)
    phr_name = f"vox_{slug}_phrase.wav"
    write_norm_stereo_16(phr_x, os.path.join(VOX_OUT_CLIPS, phr_name))
    shutil.copy2(os.path.join(VOX_OUT_CLIPS, phr_name), os.path.join(PMS_OUT_CLIPS, phr_name))

    cards.append((label, vox_id, stats, f"ab_clips/{ref_name}?v={CACHE_VER}", f"ab_clips/{pms_name}?v={CACHE_VER}", f"ab_clips/{phr_name}?v={CACHE_VER}"))
    print(f"[OK] {label}")

html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Moan-Vox — Synthesizer V Studio 2 vs. Pure-Rust Physical Modeling A/B Room</title>
<style>
  :root { --bg:#090c12; --card:#111827; --border:rgba(160,185,225,0.16); --text:#e6eefb; --dim:#8a9bb8; --ref:#38bdf8; --pms:#a855f7; --phr:#10b981; }
  * { box-sizing:border-box; }
  body { margin:0; padding:28px 20px 64px; background:radial-gradient(ellipse 80% 50% at 50% 0%, #131c2e 0%, #090c12 65%, #05070b 100%); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Inter",sans-serif; max-width:1180px; margin-inline:auto; }
  h1 { margin:0 0 6px; font-size:24px; letter-spacing:0.02em; background:linear-gradient(90deg,#fff,#7dd3fc 55%,#c084fc); -webkit-background-clip:text; background-clip:text; color:transparent; }
  .lead { color:var(--dim); margin:0 0 24px; font-size:14px; line-height:1.5; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(520px,1fr)); gap:14px; }
  .card { background:linear-gradient(180deg,rgba(24,34,54,0.72),rgba(9,13,22,0.92)); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }
  .title { font-weight:700; font-size:15px; margin-bottom:2px; display:flex; justify-content:space-between; }
  .tag { font-size:11px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:#7dd3fc; background:rgba(56,189,248,0.12); padding:2px 7px; border-radius:999px; }
  .sub { font-size:12px; color:var(--dim); margin-bottom:10px; }
  .trio { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .slot { background:#0a0f18; border:1px solid rgba(160,185,225,0.12); border-radius:8px; padding:8px 10px; }
  .slot.full { grid-column:1 / -1; }
  .slot.ref .lbl { color:var(--ref); }
  .slot.pms .lbl { color:var(--pms); }
  .slot.phr .lbl { color:var(--phr); }
  .lbl { font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:6px; }
  audio { width:100%; height:32px; }
  .nav { display:flex; gap:18px; margin-bottom:16px; font-size:13px; }
  .nav a { color:var(--ref); text-decoration:none; font-weight:600; }
</style>
</head>
<body>
<div class="nav">
  <a href="vocal_studio.html">✦ Open VRIL / Moan-Vox Vocal Studio</a>
  <a href="percussion_designer.html">✦ VRIL Percussion Designer</a>
  <a href="/">← PMS Studio (107 Instruments)</a>
</div>
<h1>MOAN-VOX — Synthesizer V Studio 2 vs. Pure-Rust Physical Modeling A/B Room</h1>
<p class="lead">All <b>8 real Synthesizer V Studio 2 voices</b> captured offline via live-transport AUv2, paired side-by-side (loudness-matched to <b>-3 dBFS</b>, 48 kHz) against our zero-dependency pure-Rust <b>Moan-Vox</b> engine (<b>0.12 dB</b> grand-average 7-band Studio EQ MAE). Each pair plays sustained <code>/a/ · /i/ · /u/</code> vowels plus a coarticulated singing phrase.</p>
<div class="grid">
"""

for label, vox_id, stats, ref_rel, pms_rel, phr_rel in cards:
    html += f"""<div class="card">
  <div class="title"><span>{label}</span><span class="tag">{vox_id}</span></div>
  <div class="sub">{stats}</div>
  <div class="trio">
    <div class="slot ref"><div class="lbl">SynthV 2 Reference (/a/ · /i/ · /u/)</div><audio controls preload="none" src="{ref_rel}"></audio></div>
    <div class="slot pms"><div class="lbl">Moan-Vox Pure-Rust (/a/ · /i/ · /u/)</div><audio controls preload="none" src="{pms_rel}"></audio></div>
    <div class="slot phr full"><div class="lbl">Moan-Vox Coarticulated Singing Phrase (Locus + Glottal Abduction)</div><audio controls preload="none" src="{phr_rel}"></audio></div>
  </div>
</div>
"""

html += """</div>
<script>
document.addEventListener('play', e => {
  document.querySelectorAll('audio').forEach(a => { if (a !== e.target) { a.pause(); a.currentTime = 0; } });
}, true);
</script>
</body></html>
"""

for dst in (os.path.join(VOX_ROOT, "docs", "vox_ab.html"), os.path.join(PMS_STUDIO, "vox_ab.html")):
    with open(dst, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {dst}")
