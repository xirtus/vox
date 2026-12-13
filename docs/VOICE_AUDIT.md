# Moan-Vox voice audit · 13 December 2026

[Listening room](vox_ab.html) · [Structured results](../ref/captures/phrase_gap_report.json) · [Experiment record](trajectories/notes/vox-20261213-transport-articulation.md)

## What changed

Five legacy captures have irregular gaps and energy in the wrong score windows. The older vowel scorer applied a factor of two plus one offset per voice. The phrase scorer used only three voices. We rendered all four projects again for Sheena 2, Mo Xu, Kevin, NYL II and SOLARIA with the installed AU at real-time pacing and seven seconds of warmup. The other three retain their original references. The comparison uses the same corrected WAVs on both sides. It cannot validate the identity of the installed voicebanks independently of their authored project assignments.

The Rust engine now preserves queued durations at neutral timing. Retake duration affects transitions. A fresh consonant starts with its constriction in place. Voiced stops approach the F2 locus over 8 ms. Oral noise pressure follows closure and release, with separate onset and sustained gains. A broad resonator blends in with the rap control for six presets. The five recaptured voices also use reduced rumble and chest noise plus a bounded per-clip EQ fit.

The rap test follows all twelve MIDI pitches and durations in the authored project. Both builds get the same 80 ms pre-roll, chosen after inspecting timing on this phrase, so the vowel can fall on the beat. We measure a fixed 2.5 s interval after the pickup. The PMS didgeridoo work informed the 4 ms measurement cadence. The synthesizer uses no reference waveform playback. This pass did not transfer a measured partial bank.

## Reading the report

Each voice has equal weight. The calibration grid covers 187 clips across eight voices. Five quiet SOLARIA clips fell below the existing −42 dBFS gate. The two other MIDI pitches per voice add 128 clips outside this pass's EQ fit. They come from the same projects and may have contributed to earlier development. Seven-band error is the mean absolute difference in relative band energy per clip in dB. Pooling spectra before taking the error can conceal differences across notes.

| Measure | Prior DSP | Current DSP |
|---|---:|---:|
| Vowel grid error, dB | 6.705 | 4.159 |
| Additional pitches, dB | 11.389 | 6.778 |
| Vowel harmonic error, dB | 4.824 | 4.728 |
| Consonant to vowel level error, dB | 7.850 | 5.953 |
| Rap RMS envelope correlation | −0.042 | 0.584 |
| Rap crest factor error, dB | 5.538 | 2.479 |
| Rap centroid error, Hz | 128.99 | 100.48 |

The RMS correlation uses non-overlapping 4 ms windows without per-voice shifts. The consonant audit uses reference-derived durations and aligns the onset. The crescendo approximates the source automation. These measures assess different properties. They do not measure human preference or prove perceptual equivalence. Nineteen diagnostic flags remain, including attack and spectral differences. A publication-quality evaluation still needs independent lyrics and melodies, randomized blinded listening with human listeners, and uncertainty estimates.

## Reproduction

Use Python 3.13 with NumPy, Rust with the wasm32-unknown-unknown target, and Node. Keep local reference audio out of source distributions. The original three capture sets, the other five project files, manifests and profiles are inputs. With the matching installed AU and banks, run `python3.13 tools/recapture.py` once to recreate the five local sets. Re-rendering can change checksums. Re-score the baseline and candidate together when replacing recordings.

To compare the previous Rust engine under the same CLI score, run from the vox checkout in a fresh shell. The prior engine is built in a temporary directory.

```sh
set -e
trial=$(mktemp -d)
git archive 5ceaee99230a2ea283423f652f73dce9a6b3605f Cargo.toml Cargo.lock src | tar -x -C "$trial"
cp src/main.rs "$trial/src/main.rs"
cargo build --release --manifest-path "$trial/Cargo.toml"
python3.13 tools/score_phrases.py --binary "$trial/target/release/moan-vox" --out "$trial/before.json"
cargo test --release
cargo build --release
cargo build --release --lib --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/moan_vox.wasm docs/
python3.13 tools/score_phrases.py --before "$trial/before.json"
python3.13 tools/build_vox_ab.py
node tools/test_studio.mjs
```

The builder mirrors the room into a sibling PMS checkout when present. With its studio served at port 8765, run `python3.13 tools/verify_ab.py`. The Node test exercises the controller and real WASM with a simulated audio port. The HTTP check verifies all files, durations and RMS matching. Neither test substitutes for listening.
