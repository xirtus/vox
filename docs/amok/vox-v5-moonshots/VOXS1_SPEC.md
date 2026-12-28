# `VOXS1` Unified Streaming Wire Format (`xirtus/vox` ↔ `Foreplay` ↔ `VOX-Eris`)

License-clean (`MIT OR Apache-2.0` / `MPL-2.0`, **zero GPL**). Exact binary layout for `20 ms` (`960`-sample @ `48 kHz`) mono PCM packets carrying inline `0..=14` Foreplay/Ursula visemes.

## Frame Layout (Little-Endian)
| Offset | Size | Field | Invariant |
|---|---|---|---|
| `0` | `8` | `magic` | Exact ASCII `b"VOXS1\0\0\0"` |
| `8` | `8` | `epoch: u64` | Monotonic wrapping barge-in generation (`epoch != cur_epoch` drops stale frames) |
| `16` | `2` | `sample_count: u16` | `<= 960` (`VOICE_FRAME_SAMPLES`) |
| `18` | `1` | `viseme_count: u8` | `<= 8` (`MAX_FRAME_VISEMES`) |
| `19` | `1` | `reserved: u8` | `0` |
| `20` | `8 * viseme_count` | `visemes: [u64]` | `offset_samples: u16 (bits 0..15) < sample_count`, `phoneme_id: u8 (bits 16..23) in 0..=14`, `amp: u16 (bits 24..39) / 65535.0` |
| `20 + 8*nv` | `4 * sample_count` | `pcm: [f32]` | Finite mono PCM at `48 kHz`, clamped `[-1.0, 1.0]` |

## Unified Producers
- **`xirtus/vox` (`vox-body`):** `BodyStreamer::next_frame_into` (scored singing, `2.44–3.38× RT`) and `LiveSinger::render_frame_into` (real-time MIDI/MPE, 0 rehearsals).
- **`VOX-Eris` (`Apache-2.0` `EVXC2`):** `24 kHz → 48 kHz` linear/cubic upsample via `StreamFrame::from_pcm_resampled` (`30.3× RT` Apple M5, `35–48 ms` TTFA, `7.3 µs` barge-in).
- **Consumer (`Foreplay` `MPL-2.0`):** `crates/foreplay-audio/src/voice_stream.rs` (`VoiceStreamProducer` / `VoiceStreamPool`, `p50 = 14.9 µs`, `p99 = 30.4 µs`, `barge_in p99 = 42 ns`).
