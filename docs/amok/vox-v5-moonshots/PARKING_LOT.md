# Parking Lot & Honest Deferred Items — `xirtus/vox` V5 AMOK

| Item | Status | Notes |
|---|---|---|
| **Merge `xirtus/vox#1`..`#8`** | Held | PR `#1` waits for Andreas's ear-check; `#3`–`#8` stay cleanly stacked until `#1` clears. |
| **Scored `Performance::sample` `R1-f0` auto-jaw** | Deferred (`LiveSinger` shipped) | `score.rs:500` overwrites `c.set(Jaw, ...)` every control step. `LiveSinger` already ships Sundberg (1975) `R1-f0` (`+10.7 dB` on C5 `/i/`, `+8.9 dB` on E5 `/u/`). Wiring into scored `Performance::sample` belongs in a small `crates/glassvoice/biomechanics/` follow-up PR. |
| **Live `EVXC2` (`24 kHz`) OS daemon pipe to `Foreplay`** | Ready for wiring | `StreamFrame::from_pcm_resampled` and `VOXS1_SPEC.md` verify exact `960 smp` + `0..=14` viseme round-trip. Connecting a running `EVXC2` CLI daemon waits on Andreas's choice of runtime speech weights. |
| **3rd+ scanned MRI heads (child / baritone / opera)** | External data | `morph_controls` bridges the existing 2 MRI heads smoothly across `bass -> soprano` with anatomical warping; additional real MRI scans require external acquisition. |
| **`VoiceHealth` O(N·F) DFT optimization** | Low priority (CLI/test only) | Runs in ~8 ms offline in CLI/tests and is never called in `BodyStreamer::next_frame_into` or `LiveSinger::render_frame_into`. |
