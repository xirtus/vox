# vox-20261213-transport-articulation

- **Timestamp:** `2026-12-13T16:10:09Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=unspecified`)
- **Domain:** `audio_dsp_physical_modeling`
- **Verifier:** `PASS` via `bash /tmp/voxpass/gate.sh` (repaired=True)

## Task
Improve Moan-Vox realism and keep a reproducible eight-voice SynthV 2 acoustic comparison in the PMS listening room.

## Context
vox at 5ceaee9 plus local changes. See docs/VOICE_AUDIT.md for reproduction. Only public engineering observations and measured results are recorded.

## Trajectory
### Turn 1
**Action:**
```
lsof -p 59881 | grep cwd; inspect tools/score_vox.py, tools/score_phrases.py and tools/build_vox_ab.py
```
**Observation:**
```
PMS serves the room. The Rust engine lives in ../vox. Three voices had phrase coverage. Five vowel sets had scale 2 and separate offsets. The page showed hard-coded statistics.
```

### Turn 2
**Action:**
```
python3.13 tools/score_phrases.py --out /tmp/voxpass/base.json (first eight-voice extension)
```
**Observation:**
```
Kevin reference crescendo read +150.4 dB. Legacy onset gaps invalidated the timing windows. Excluded this run from the comparison.
```

### Turn 3
**Action:**
```
Compile tools/synthv2_au_render.m with clang -fobjc-arc -framework Foundation -framework AudioToolbox -framework CoreAudio. Render Kevin project 04 at 120 BPM with default pacing, --offline, then --realtime.
```
**Observation:**
```
First nonzero at 1.5041 s with fast pacing, 0.7327 s offline with 16 s warmup and 0.4340 s real time. Shorter offline trials showed gaps. Retained real-time captures separately.
```

### Turn 4
**Action:**
```
python3.13 /tmp/voxpass/realtime.py (same per-render arguments as tools/recapture.py, four concurrent workers)
```
**Observation:**
```
20 WAVs generated across five presets. Original files retained. Corrected Kevin reference crescendo +34.5 dB. WAV checksums in the report.
```

### Turn 5
**Action:**
```
Extend src/main.rs bench with pitch lane and use authored CV durations. Compare queue variants with PYTHONPATH=tools python3.13 /tmp/voxpass/rap.py and lead.py.
```
**Observation:**
```
Neutral rate was 1.275 with cumulative retake scaling. Without pickup, mean 4 ms RMS correlation went from 0.08101 to -0.43867 with the new clock. Observed 68–96 ms delays. Applying one 80 ms pickup to both builds gave -0.04217 to 0.54013. The live scheduler itself does not pre-roll the musician’s notes.
```

### Turn 6
**Action:**
```
Render the same eight scores after each DSP change. Recompute intermediate metrics with PYTHONPATH=tools python3.13 /tmp/voxpass/trial.py.
```
**Observation:**
```
Intermediate rap means, raw windows before DC removal. Columns are correlation, normalized RMS MAE, crest MAE in dB, centroid MAE in Hz and high-band MAE in dB.
prior queue, no pickup  0.08101  0.56787  5.45187  131.09939  6.20233
score clock only, no pickup  -0.43867  0.76917  5.48423  122.67026  6.28523
prior queue  -0.04217  0.60035  5.53666  128.98314  6.22659
score clock  0.54013  0.39423  5.56681  116.24445  6.29590
smooth closure and inverse trim jet  0.53652  0.39580  4.02621  194.51450  4.15509
8 ms F2 approach  0.54668  0.39524  2.90663  182.58917  4.21932
square root jet compensation  0.55356  0.39403  3.03177  122.04330  4.71120
5 presets with rumble x0.03, chest x0.05  0.56037  0.38940  3.41053  124.68898  4.71577
bounded EQ, initial constriction and calibrated onset jet  0.57162  0.38272  3.06482  151.44860  1.82990
broad rap body Q 0.95  0.58199  0.37878  2.43203  119.56632  1.54123
lower center frequency variant  0.58475  0.37661  2.46435  111.63307  1.43673
selected Q 1.8 speech emphasis  0.58423  0.37720  2.47867  100.47962  1.17275
```

### Turn 7
**Action:**
```
Reduce sub and chest noise on recaptured presets, run python3.13 tools/fit_clip_balance.py, then test fresh constriction, pressure envelope and rap resonator variants.
```
**Observation:**
```
Inverse gain compensation raised centroid error. The 8 ms F2 ramp reduced transient crest error. A square-root correction reduced centroid error. Individual-clip EQ improved vowels while worsening the rap centroid. The selected Q 1.8 speech emphasis reduced that error with a small crest tradeoff against Q 0.95. Per-voice trial data is stored in acoustic_trials.
```

### Turn 8
**Action:**
```
python3.13 tools/score_phrases.py --binary /tmp/voxpass/before --out /tmp/voxpass/reference.json && python3.13 tools/score_phrases.py --before /tmp/voxpass/reference.json
```
**Observation:**
```
Baseline is 5ceaee9 vocal.rs with the same updated CLI. Final metrics use mean-removed windows. Per-voice means below are prior → current.
Voice | grid dB | other pitches dB | rap r | rap crest error dB
natalie_2 | 5.9344 → 5.9344 | 8.2063 → 8.2063 | -0.0486 → 0.5807 | 1.0000 → 0.6200
hayden_2 | 2.9828 → 2.9828 | 4.6426 → 4.6426 | -0.0118 → 0.4501 | 0.5200 → 2.8900
ritchy_2 | 3.9417 → 3.9417 | 5.5561 → 5.5561 | -0.0708 → 0.5230 | 3.8600 → 3.2300
sheena_2 | 7.5910 → 3.3262 | 13.9644 → 6.2645 | -0.0144 → 0.5599 | 15.5600 → 1.9200
mo_xu | 7.8459 → 3.9306 | 15.1509 → 5.7782 | 0.0028 → 0.6547 | 6.4100 → 6.7600
kevin | 9.1903 → 5.3362 | 11.7457 → 7.1725 | -0.2063 → 0.6108 | 5.8100 → 1.4500
nyl_ii | 7.9347 → 3.5359 | 16.2509 → 7.9927 | 0.0374 → 0.6913 | 8.5800 → 0.8300
solaria | 8.2215 → 4.2877 | 15.5963 → 8.6145 | -0.0257 → 0.6034 | 2.5600 → 2.1300
```

### Turn 9
**Action:**
```
Correct voiceIdx, selectedMode, CC scaling, held notes and lyric bytes in docs/index.html and docs/vox-worklet.js. Run python3.13 tools/build_vox_ab.py and bash /tmp/voxpass/gate.sh.
```
**Observation:**
```
The controller had used absent state.voiceId and fallen back to index 0.
test result: ok. 13 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.30s
12 studio presets routed, 12 distinct non-silent stereo renders
Repeated 8-voice results match exactly excluding render time
8 voice reports, 40 HTTP clips, 16 RMS-matched pairs and 3 studio files verified
```

## Verifier Notes
The gate checks engineering behavior and reproducibility. Nineteen diagnostic flags remain. No blind human listening or identity test was performed.
