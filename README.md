# MOAN-VOX

[Current eight-voice audit and reproduction steps](docs/VOICE_AUDIT.md) · [Local A/B room](docs/vox_ab.html)

**Pure-Rust, Zero-Dependency Physical Modeling Human Voice Synthesizer**

`moan-vox` is a standalone, real-time vocal physical-modeling engine written in 100% safe, dependency-free Rust (`[dependencies]` is empty) with zero audio-thread heap allocations, native CLI rendering, a `136 KB` `wasm32-unknown-unknown` AudioWorklet binary, and an interactive **VRIL Obsidian-Glass Vocal Studio** web workstation (`docs/index.html`).

---

## Core Acoustic Architecture

Instead of sample playback or neural vocoders, Moan-Vox synthesizes singing and speech directly from first-principles vocal-tract and glottal physics at **2× internal oversampling** (96 kHz / 192 kHz):

1. **Physiological Liljencrants-Fant (LF) Glottal Source (`GlottalSource`)**
   - Parameterized continuously by Fant's `Rd` (`0.30` pressed belt ↔ `1.0` modal ↔ `2.50` breathy/falsetto), coupled to `Tension`, `Loudness`, `VocalMode`, and velocity.
   - 1/f pink-filtered per-cycle micro-jitter and shimmer, subharmonic vocal fry / diplophonia, and glottal-cycle-modulated turbulent aspiration noise peaking during the open phase.
2. **Coupled 48-Section Kelly-Lochbaum Vocal & Nasal Tract Waveguide (`VocalTract`)**
   - Continuous fractional-length 1D acoustic tube (`13.0–21.5 cm`, physically scaled by `Gender`) with visco-thermal wall losses and Levine-Schwinger lip & nostril radiation.
   - Coupled parallel nasal tract branch via a 3-way velopharyngeal scattering junction (`M, N, NG`).
   - Epilaryngeal Singer's Formant (`2.8–3.2 kHz`) + 5-band ZDF formant precision reinforcer (`F1–F5`).
3. **33 IPA / ARPAbet Phonemes & Expressive Channel Strip**
   - 12 core vowels, 3 nasals, 4 liquids/glides, 7 fricatives, 6 plosives (closure + burst release), and breath intake (`BR`), plus continuous `vowel_x / vowel_y` quadrilateral morphing.
   - 8 expressive `VocalMode` presets, deterministic retake seeds (`seed_duration`, `seed_pitch`, `seed_timbre`), 1–8 voice stereo-seated Choir Ensemble, and a built-in `.svp`-parity vocal FX strip (Early Reflections, 3-band EQ, Compressor, Stereo Chorus, Delay, Algorithmic Reverb).

---

## Coarticulation, Glottal-Abduction & Micro-Prosody Science

Moan-Vox implements three published vocal-acoustics realism models directly in `src/vocal.rs`:

- **Locus Equations & Anticipatory Coarticulation** *(Lindblom 1963; Öhman 1966; Sussman 1991)*
  - On every consonant → vowel transition, computes the exact place-of-articulation locus equation $F_{2,\text{onset}} = k \cdot F_{2,\text{vowel}} + c$:
    - **Bilabial (`P, B, M`):** $k = 0.72,\ c = 450\text{ Hz}$
    - **Alveolar (`T, D, N, L, S, Z`):** $k = 0.42,\ c = 1150\text{ Hz}$
    - **Velar (`K, G, NG`):** $k = 0.85,\ c = 300\text{ Hz}$
  - Smoothly ramps $F_2$ over a $35\text{–}55\text{ ms}$ $C^2$ cubic-spline transition.
  - **Anticipatory Lip-Rounding:** When a fricative (`S, SH, F, TH, Z, V`) precedes a rounded vowel (`/u, o, ao/`), lowers the fricative constriction resonance by **−12% to −18%** (`−18%` before `UW`, `−15%` before `OW`, `−12%` before `AO`).
- **Consonant-Induced Glottal Abduction Breathiness** *(Löfqvist & McGowan 1992; Hanson & Stevens 2002)*
  - Immediately following any voiceless stop or fricative (`P, T, K, S, SH, F, TH, H`), injects an exponential glottal re-adduction envelope ($\tau = 45\text{–}55\text{ ms}$) that transiently raises LF `Rd` (`+0.35`) and aspiration turbulence (`+0.28`), giving CV onsets organic breathy release rather than synthetic hard switches.
  - Adds subtle phrase-final breathiness and glottal fry/creak onset during note release tails.
- **Micro-Prosody** *(House & Fairbanks 1953; Sundberg 1987)*
  - **Intrinsic Vowel $F_0$:** High vowels `/i, u/` shift `+18 cents` (`IH, UH` `+10 cents`); low vowels `/a, ae/` shift `−8 cents`.
  - **Post-Stop $F_0$ Perturbation:** Voiceless stops (`P, T, K`) lift vowel onset $F_0$ by `+25 cents` decaying over `40 ms`; voiced stops (`B, D, G`) dip onset $F_0$ by `−12 cents`.
  - **Singing Pitch Gestures:** Underdamped preparation scoop, melodic leap overshoot on wide legato intervals, and a natural `180 ms` delayed vibrato onset ramp.

See [`docs/VOCAL_PHYSICS_AND_COARTICULATION.md`](docs/VOCAL_PHYSICS_AND_COARTICULATION.md) for the full acoustic derivations and literature references.

---

## 12 Calibrated Voice Archetypes

| # | Slug | Archetype | Default MIDI | Tract Length |
|---:|---|---|---:|---:|
| 0 | `soprano_pop` | Soprano Pop | C5 (`72`) | 14.4 cm |
| 1 | `alto_soul` | Alto Soul | E4 (`64`) | 15.6 cm |
| 2 | `tenor_rock` | Tenor Rock | D4 (`62`) | 16.8 cm |
| 3 | `baritone_crooner` | Baritone Crooner | G3 (`55`) | 17.8 cm |
| 4 | `bass_choir` | Bass Choir | C3 (`48`) | 19.2 cm |
| 5 | `anime_soprano` | Anime Soprano | E5 (`76`) | 13.8 cm |
| 6 | `opera_diva` | Opera Diva | D5 (`74`) | 15.2 cm |
| 7 | `whisper_asmr` | Whisper ASMR | E4 (`64`) | 15.8 cm |
| 8 | `choir_ensemble` | Choir Ensemble | C4 (`60`) | 16.6 cm |
| 9 | `rap_chant` | Rap Chant | A3 (`57`) | 17.2 cm |
| 10 | `falsetto_ethereal` | Falsetto Ethereal | D5 (`74`) | 14.8 cm |
| 11 | `chimera_hybrid` | Chimera Hybrid | C4 (`60`) | 16.4 cm |

---

## Quick Start (CLI, Library & WASM)

```bash
# Run all acoustic, coarticulation, glottal-abduction & micro-prosody tests
cargo test --release

# List all 12 voice archetypes
cargo run --release -- voices

# Render a sustained vocal note to 48 kHz 16-bit stereo WAV
cargo run --release -- render soprano_pop C5 2.0 soprano_c5.wav

# Render a multi-phoneme coarticulated singing phrase [S-AA T-IY S-UW P-AA]
cargo run --release -- phrase alto_soul phrase_alto.wav

# Build the zero-dependency WebAssembly AudioWorklet library
cargo build --release --lib --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/moan_vox.wasm docs/moan_vox.wasm
```

---

## A voice with a body (`vox-sing`)

Beside the light tube engine, Vox can sing with a simulated body: lungs push air through vibrating vocal folds into a 3D throat, tongue, jaw and lips measured from MRI scans. It lives in its own crate, `crates/body`, so the light engine keeps its empty dependency list and small WebAssembly file.

```bash
# "Amazing grace", as a woman. A note is: sounds, MIDI pitch, beats. "-" holds the vowel.
cargo run --release -p vox-body -- body alto \
  "AH0 62 1; M EY1 67 2; Z IH0 NG 71 .5; - 67 .5; - 71 2; G R EY1 S 69 1," grace.wav --bpm 84

# The same notes from the tube engine, to compare
cargo run --release -p vox-body -- tube 1 "..." grace-tube.wav --bpm 84

# Also write how the lips and tongue moved, 60 times a second, for a face to follow
cargo run --release -p vox-body -- body tenor "..." song.wav --mouth mouth.csv
```

Two voices so far: `alto` and `tenor`. A `,` after a note takes a breath, out of the end of that note. The singer first rehearses the song four times to learn how far to stretch the folds for each note, so a song takes about three times its own length on one x86 cloud core. `--rehearse 0` skips that: faster, but the pitch swings past each new note.

The physics is [Glassvoice](https://github.com/nicholaslocascio/glassvoice) by Nicholas LoCascio, on top of Chimera by Jameson Hodge, with throats from the Dresden Vocal Tract Dataset (Birkholz et al. 2020). Credits, licenses and our changes: [`crates/glassvoice`](crates/glassvoice/README.md).

---

## VRIL Vocal Studio UI (`docs/index.html`)

Open `docs/index.html` in any modern browser (zero build step, zero external assets) for the **MOAN-VOX // PHYSICAL VOCAL SYNTHESIS** workstation:

- Interactive 2D vowel-quadrilateral & phoneme articulation pad with live midsagittal vocal-tract visualizer.
- Full SynthV Studio 2 expressive parameter bank (`Gender`, `Tension`, `Breathiness`, `Voicing`, `Tone Shift`, `Mouth Opening`, `Loudness`, `Phoneme Timing`, `Consonant Strength`, `Rap Mode`, `Choir Voices`, and 8 `Vocal Modes`).
- Piano roll, phrase sequencer, retake seed controls, and built-in vocal channel FX strip.

---

## SynthV 2 `.svp` Capture & Calibration Workflow

Moan-Vox is designed for objective acoustic benchmarking against **Synthesizer V Studio 2** (`.svp`) vocal tracks:

1. **Generate Reference `.svp` Fixtures:** Author or export canonical sustained vowels, CV locus transitions (`P/T/K/B/D/G + AA/IY/UW`), fricative rounding pairs (`S + IY` vs `S + UW`), and singing phrases in `.svp` format inside `ref/`.
2. **Render & Compare:** Render matching gestures via `moan-vox` CLI and compare formant trajectories ($F_1\text{–}F_3$), spectral tilt (`H1-H2`, `Rd`), post-voiceless aspiration bursts, and $F_0$ micro-prosody curves using the calibration scripts in `tools/`.
3. **Iterate & Lock Invariants:** Encode calibrated physical invariants directly as `cargo test --release` acoustic unit tests in `src/vocal.rs`.

---

## License

Dual-licensed under `MIT OR Apache-2.0`. The code in `crates/glassvoice` is MIT, by its own authors.
