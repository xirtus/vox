//! Lock-free-compatible `20 ms` (`960`-sample @ `48 kHz`) streaming singer
//! aligned field-for-field to Foreplay's `foreplay-audio::voice_stream` contract.
//!
//! Avoids allocating a whole-song `Vec<f32>`, supports instant O(1) `barge_in`
//! cancellation via epoch increment, and encodes/decodes compact `VOXS1` frames
//! for zero-GPL pipe or socket transport.

use crate::{
    mouth::{active_ipa_at, ipa_to_foreplay_viseme_id, Mouth, VisemeFrame},
    score::Note,
    sing::{analytic_stretch, learn_stretch, Body, RATE},
};
use chimera::math::smoothstep;
use chimera::phonetics::PlannedSegment;
use chimera_biomechanics::{controls::Controls, Voice};

/// Samples in one `20 ms` mono frame at `48 kHz` (matches Foreplay `VOICE_FRAME_SAMPLES`).
pub const FRAME_SAMPLES: usize = 960;
/// Maximum inline `0..=14` viseme events carried per `20 ms` frame (matches Foreplay `MAX_FRAME_VISEMES`).
pub const MAX_FRAME_VISEMES: usize = 8;
/// Magic header for binary `VOXS1` framed stream packets.
pub const VOXS1_MAGIC: &[u8; 8] = b"VOXS1\0\0\0";

/// One sample-locked `0..=14` viseme transition inside a `20 ms` frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamViseme {
    /// Sample offset strictly within `[0, frame_len)`.
    pub offset_samples: u16,
    /// Canonical `0..=14` Foreplay/Ursula viseme ID (`0=Sil .. 14=OU`).
    pub phoneme_id: u8,
    /// Normalized amplitude in `[0.0, 1.0]`.
    pub amp: f32,
}

impl StreamViseme {
    #[inline]
    #[must_use]
    pub fn pack(self) -> u64 {
        let id = u64::from(self.phoneme_id.min(14));
        let amp = if self.amp.is_finite() {
            (self.amp.clamp(0.0, 1.0) * 65_535.0).round() as u64
        } else {
            0
        };
        u64::from(self.offset_samples) | (id << 16) | (amp << 24)
    }

    #[inline]
    #[must_use]
    pub fn unpack(bits: u64) -> Self {
        let offset_samples = (bits & 0xFFFF) as u16;
        let phoneme_id = ((bits >> 16) & 0xFF).min(14) as u8;
        let amp = ((bits >> 24) & 0xFFFF) as f32 / 65_535.0;
        Self { offset_samples, phoneme_id, amp }
    }
}

/// One `20 ms` streamed audio + inline viseme packet.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamFrame {
    pub epoch: u64,
    pub samples: Vec<f32>,
    pub visemes: Vec<StreamViseme>,
    pub mouth: Mouth,
    pub full_viseme: VisemeFrame,
}

impl StreamFrame {
    /// Encodes this frame as a self-delimiting `VOXS1` binary packet.
    ///
    /// Layout (little-endian):
    /// - `[0..8]`   magic `b"VOXS1\0\0\0"`
    /// - `[8..16]`  `epoch: u64`
    /// - `[16..18]` `sample_count: u16` (`<= FRAME_SAMPLES`)
    /// - `[18..19]` `viseme_count: u8` (`<= MAX_FRAME_VISEMES`)
    /// - `[19..20]` reserved `0u8`
    /// - `[20..20 + 8*viseme_count]` packed `StreamViseme` u64 entries
    /// - `[.. + 4*sample_count]` `f32` PCM samples
    #[must_use]
    pub fn encode_voxs1(&self) -> Vec<u8> {
        let ns = self.samples.len().min(FRAME_SAMPLES);
        let nv = self.visemes.len().min(MAX_FRAME_VISEMES);
        let mut out = Vec::with_capacity(20 + nv * 8 + ns * 4);
        out.extend_from_slice(VOXS1_MAGIC);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&(ns as u16).to_le_bytes());
        out.push(nv as u8);
        out.push(0);
        for v in &self.visemes[..nv] {
            out.extend_from_slice(&v.pack().to_le_bytes());
        }
        for &s in &self.samples[..ns] {
            let clean = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            out.extend_from_slice(&clean.to_le_bytes());
        }
        out
    }

    /// Parses and bounds-checks a single `VOXS1` packet from the front of `bytes`.
    /// Returns `(epoch, samples, visemes, bytes_consumed)` or an explicit error.
    pub fn decode_voxs1(bytes: &[u8]) -> Result<(u64, Vec<f32>, Vec<StreamViseme>, usize), &'static str> {
        if bytes.len() < 20 {
            return Err("VOXS1 header truncated");
        }
        if &bytes[..8] != VOXS1_MAGIC {
            return Err("VOXS1 bad magic");
        }
        let epoch = u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| "VOXS1 epoch")?);
        let ns = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
        let nv = bytes[18] as usize;
        if ns > FRAME_SAMPLES {
            return Err("VOXS1 sample_count exceeds FRAME_SAMPLES");
        }
        if nv > MAX_FRAME_VISEMES {
            return Err("VOXS1 viseme_count exceeds MAX_FRAME_VISEMES");
        }
        let total = 20 + nv * 8 + ns * 4;
        if bytes.len() < total {
            return Err("VOXS1 payload truncated");
        }
        let mut cur = 20;
        let mut visemes = Vec::with_capacity(nv);
        for _ in 0..nv {
            let bits = u64::from_le_bytes(bytes[cur..cur + 8].try_into().map_err(|_| "VOXS1 viseme")?);
            let v = StreamViseme::unpack(bits);
            if usize::from(v.offset_samples) >= ns && ns > 0 {
                return Err("VOXS1 viseme offset out of bounds");
            }
            visemes.push(v);
            cur += 8;
        }
        let mut samples = Vec::with_capacity(ns);
        for _ in 0..ns {
            let s = f32::from_le_bytes(bytes[cur..cur + 4].try_into().map_err(|_| "VOXS1 sample")?);
            samples.push(if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 });
            cur += 4;
        }
        Ok((epoch, samples, visemes, total))
    }
}

/// Incremental `20 ms` singing streamer driving a live simulated vocal tract.
pub struct BodyStreamer {
    voice: Voice,
    segments: Vec<PlannedSegment>,
    first: f64,
    last: f64,
    total_samples: usize,
    pos: usize,
    epoch: u64,
    cancelled: bool,
    last_viseme: Option<u8>,
}

impl BodyStreamer {
    /// Creates a ready-to-stream singer at sample `0`, using `analytic_stretch`
    /// (plus optional `rehearsals`) without allocating a whole-song output buffer.
    pub fn new(body: &Body, notes: &[Note], bpm: f64, controls: Controls, seed: u32, rehearsals: usize) -> Self {
        let plan = body.plan(notes, bpm);
        let first = plan.segments.first().map_or(0., |s| s.t0);
        let last = plan.segments.last().map_or(0., |s| s.t1);
        let segments = plan.segments.clone();
        let (mut voice, seconds) = body.sing(plan.clone(), controls.clone(), seed);
        let step = voice.control_seconds();
        let mut stretch = analytic_stretch(&plan, &controls, body.woman, step, seconds);
        for r in 0..rehearsals {
            if r > 0 {
                (voice, _) = body.sing(plan.clone(), controls.clone(), seed);
            }
            voice.rehearse(stretch);
            voice.render(&mut vec![0f32; (seconds * RATE) as usize]);
            stretch = learn_stretch(voice.take(), voice.control_seconds());
        }
        if rehearsals > 0 {
            (voice, _) = body.sing(plan, controls, seed);
        }
        voice.rehearse(stretch);
        let total_samples = (seconds * RATE).max(0.0) as usize;
        Self {
            voice,
            segments,
            first,
            last,
            total_samples,
            pos: 0,
            epoch: 1,
            cancelled: false,
            last_viseme: None,
        }
    }

    #[inline]
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    #[must_use]
    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    #[inline]
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.cancelled || self.pos >= self.total_samples
    }

    /// O(1) barge-in cancellation: stops further frame emission and advances `epoch`.
    pub fn barge_in(&mut self) -> u64 {
        self.cancelled = true;
        self.epoch = self.epoch.wrapping_add(1);
        self.epoch
    }

    /// Zero-allocation hot path: fills caller-owned `pcm[..n]` and `visemes`,
    /// returning `(n, epoch, mouth, full_viseme)` or `None` when finished/cancelled.
    pub fn next_frame_into(
        &mut self,
        pcm: &mut [f32; FRAME_SAMPLES],
        visemes: &mut Vec<StreamViseme>,
    ) -> Option<(usize, u64, Mouth, VisemeFrame)> {
        if self.is_done() {
            return None;
        }
        let n = (self.total_samples - self.pos).min(FRAME_SAMPLES);
        self.voice.render(&mut pcm[..n]);
        for s in &mut pcm[..n] {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        let rms = (pcm[..n].iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / n.max(1) as f64).sqrt();
        let amp = (rms * 5.0).clamp(0.0, 1.0) as f32;

        let t_start = self.pos as f64 / RATE;
        let t_end = (self.pos + n) as f64 / RATE;
        let t_mid = 0.5 * (t_start + t_end);
        let busy = smoothstep(self.first - 0.45, self.first - 0.15, t_mid)
            * (1. - smoothstep(self.last, self.last + 0.35, t_mid));
        let mouth = Mouth::of(&self.voice, t_mid, busy);
        let mid_ipa = active_ipa_at(&self.segments, t_mid);
        let full_viseme = mouth.to_viseme_frame(mid_ipa, amp);

        visemes.clear();
        let push_transition = |out: &mut Vec<StreamViseme>, last_id: &mut Option<u8>, off: usize, id: u8, a: f32| {
            if out.len() >= MAX_FRAME_VISEMES || off >= n {
                return;
            }
            if *last_id != Some(id) {
                out.push(StreamViseme { offset_samples: off as u16, phoneme_id: id.min(14), amp: a.clamp(0.0, 1.0) });
                *last_id = Some(id);
            }
        };

        let mut matched_seg = false;
        for seg in &self.segments {
            if seg.t1 <= t_start || seg.t0 >= t_end {
                continue;
            }
            matched_seg = true;
            let id = if seg.kind == "breath" { 0 } else { ipa_to_foreplay_viseme_id(&seg.ipa) };
            let off = if seg.t0 <= t_start {
                0
            } else {
                ((seg.t0 - t_start) * RATE).round().clamp(0.0, (n.saturating_sub(1)) as f64) as usize
            };
            push_transition(visemes, &mut self.last_viseme, off, id, amp);
        }
        if !matched_seg && busy <= 0.01 {
            push_transition(visemes, &mut self.last_viseme, 0, 0, 0.0);
        } else if visemes.is_empty() && self.last_viseme.is_none() {
            push_transition(visemes, &mut self.last_viseme, 0, full_viseme.phoneme_id, amp);
        }

        self.pos += n;
        Some((n, self.epoch, mouth, full_viseme))
    }

    /// Renders the next `<= FRAME_SAMPLES` (`20 ms`) mono PCM chunk with inline
    /// sample-offset `0..=14` viseme transitions. Returns `None` once finished or cancelled.
    pub fn next_frame(&mut self) -> Option<StreamFrame> {
        let mut buf = [0.0_f32; FRAME_SAMPLES];
        let mut visemes = Vec::with_capacity(MAX_FRAME_VISEMES);
        let (n, epoch, mouth, full_viseme) = self.next_frame_into(&mut buf, &mut visemes)?;
        Some(StreamFrame {
            epoch,
            samples: buf[..n].to_vec(),
            visemes,
            mouth,
            full_viseme,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxs1_roundtrips_and_rejects_corrupt_packets() {
        let f = StreamFrame {
            epoch: 42,
            samples: (0..FRAME_SAMPLES).map(|i| (i as f32 * 0.01).sin() * 0.5).collect(),
            visemes: vec![
                StreamViseme { offset_samples: 0, phoneme_id: 1, amp: 0.7 },
                StreamViseme { offset_samples: 480, phoneme_id: 10, amp: 0.9 },
            ],
            mouth: Mouth::default(),
            full_viseme: VisemeFrame::default(),
        };
        let bytes = f.encode_voxs1();
        let (epoch, pcm, vis, used) = StreamFrame::decode_voxs1(&bytes).expect("valid packet");
        assert_eq!(used, bytes.len());
        assert_eq!(epoch, 42);
        assert_eq!(pcm.len(), FRAME_SAMPLES);
        assert_eq!(vis.len(), 2);
        assert_eq!(vis[0].phoneme_id, 1);
        assert_eq!(vis[1].offset_samples, 480);
        assert!((vis[1].amp - 0.9).abs() < 1e-4);

        // Corrupt magic, truncated header, out-of-bounds offset, oversized count.
        assert!(StreamFrame::decode_voxs1(b"SHORT").is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(StreamFrame::decode_voxs1(&bad_magic).is_err());
        let mut bad_ns = bytes.clone();
        bad_ns[16..18].copy_from_slice(&(FRAME_SAMPLES as u16 + 1).to_le_bytes());
        assert!(StreamFrame::decode_voxs1(&bad_ns).is_err());
        let mut bad_nv = bytes.clone();
        bad_nv[18] = (MAX_FRAME_VISEMES as u8) + 1;
        assert!(StreamFrame::decode_voxs1(&bad_nv).is_err());
        let mut bad_off = bytes.clone();
        let bad_v = StreamViseme { offset_samples: FRAME_SAMPLES as u16, phoneme_id: 5, amp: 0.5 }.pack();
        bad_off[20..28].copy_from_slice(&bad_v.to_le_bytes());
        assert!(StreamFrame::decode_voxs1(&bad_off).is_err());
    }
}
