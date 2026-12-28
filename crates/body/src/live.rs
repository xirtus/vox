//! Real-time MIDI/MPE live singer driving `chimera_biomechanics::Voice` with
//! **zero pre-planned full-song score**!
//!
//! Accepts live `note_on(midi, vowel_ipa, velocity)`, `pitch_bend(semitones)`,
//! `set_breath(pressure)`, `set_vibrato(cents)`, and `note_off()` events at any
//! time, updating `Voice.controls` directly on every `20 ms` (`960`-sample) block
//! with our 12-vowel F1 + `FoldSize` analytic fold-stretch warm-start.

use crate::{
    mouth::{ipa_to_foreplay_viseme_id, Mouth, VisemeFrame},
    sing::{analytic_trim_for_pitch, Body, RATE},
    stream::{StreamViseme, FRAME_SAMPLES, MAX_FRAME_VISEMES},
};
use chimera_biomechanics::{
    controls::{Controls, Key::*},
    Solver, Voice,
};

/// Live real-time MIDI/MPE event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiveEvent {
    NoteOn { midi: f64, vowel: &'static str, velocity: f64 },
    PitchBend { semitones: f64 },
    Breath { amount: f64 },
    Vibrato { cents: f64 },
    NoteOff,
}

/// Rolling real-time MIDI/MPE singer backed by a single live 3D MRI vocal tract.
pub struct LiveSinger {
    voice: Voice,
    base_controls: Controls,
    midi: f64,
    target_midi: f64,
    bend_semitones: f64,
    vowel: &'static str,
    velocity: f64,
    breath: f64,
    vibrato_cents: f64,
    note_on: bool,
    pos: usize,
    epoch: u64,
    last_viseme: Option<u8>,
    portamento_s: f64,
    t_phrase: f64,
    smoothed_trim: f64,
    auto_r1_f0: bool,
}

/// Sundberg (1975) `R1-f0` soprano jaw-tracking rule: when `f0` approaches or
/// crosses a vowel's resting `F1`, smoothly open `Jaw` (`0..=9`) and `LipGap`
/// (`0..=8`) so `F1` tracks upward toward `f0`, recovering `+6..+10.7 dB` of free
/// acoustic ring on high closed vowels (`/i/`, `/u/`).
#[must_use]
pub fn sundberg_r1_f0_jaw(f0_hz: f64, vowel_ipa: &str) -> (f64, f64) {
    let base = vowel_ipa.trim().trim_end_matches(|c: char| matches!(c, 'ː' | '̠' | '̝' | '̞' | '̪' | '̃'));
    let f1_est = match base.chars().next() {
        Some('i' | 'y' | 'j') => 310.0,
        Some('u' | 'w' | 'ɯ') => 350.0,
        Some('ɪ' | 'ʊ' | 'ʏ' | 'e' | 'o' | 'ø' | 'œ' | 'ɝ' | 'ɚ') => 440.0,
        Some('ʌ' | 'ə' | 'ɐ' | 'ɔ' | 'ɒ') => 540.0,
        _ => 700.0,
    };
    let u = ((f0_hz / f1_est - 0.85) / 0.80).clamp(0.0, 1.0);
    // Smoothstep ramp so jaw opens fluidly across the passaggio.
    let s = u * u * (3.0 - 2.0 * u);
    (9.0 * s, 8.0 * s)
}

impl LiveSinger {
    /// Creates a live singer ready for immediate `note_on` events (0 rehearsal wait).
    #[must_use]
    pub fn new(body: &Body, controls: Controls, seed: u32) -> Self {
        let mut init = controls.clone();
        init.set(FoldGap, 0.55);
        init.set(RearGap, 0.55);
        init.set(Support, 0.0);
        let voice = Voice::with_unit_seed(RATE, Solver::Spatial, init, seed);
        let default_midi = if body.woman { 62.0 } else { 52.0 };
        Self {
            voice,
            base_controls: controls,
            midi: default_midi,
            target_midi: default_midi,
            bend_semitones: 0.0,
            vowel: "ɑː",
            velocity: 0.85,
            breath: 1.0,
            vibrato_cents: body.vibrato,
            note_on: false,
            pos: 0,
            epoch: 1,
            last_viseme: None,
            portamento_s: 0.035,
            t_phrase: 0.0,
            smoothed_trim: 0.0,
            auto_r1_f0: true,
        }
    }

    /// Enables or disables Sundberg (1975) automatic `R1-f0` jaw tuning.
    pub fn set_auto_r1_f0(&mut self, enabled: bool) {
        self.auto_r1_f0 = enabled;
    }

    #[inline]
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn is_sounding(&self) -> bool {
        self.note_on
    }

    /// Current lung gas volume in equivalent litres at atmospheric pressure.
    #[inline]
    #[must_use]
    pub fn lung_gas_l(&self) -> f64 {
        self.voice.chest.gas_l
    }

    /// Sets portamento glide time in seconds (`0.005..=0.5`).
    pub fn set_portamento(&mut self, seconds: f64) {
        self.portamento_s = seconds.clamp(0.005, 0.5);
    }

    /// Applies a live MIDI/MPE event immediately (takes effect on the very next frame).
    pub fn push(&mut self, ev: LiveEvent) {
        match ev {
            LiveEvent::NoteOn { midi, vowel, velocity } => {
                let m = midi.clamp(24.0, 96.0);
                if !self.note_on {
                    self.midi = m;
                    self.t_phrase = 0.0;
                    self.epoch = self.epoch.wrapping_add(1);
                }
                self.target_midi = m;
                self.vowel = vowel;
                self.velocity = velocity.clamp(0.05, 1.0);
                self.note_on = true;
            }
            LiveEvent::PitchBend { semitones } => {
                self.bend_semitones = semitones.clamp(-24.0, 24.0);
            }
            LiveEvent::Breath { amount } => {
                self.breath = amount.clamp(0.0, 1.5);
            }
            LiveEvent::Vibrato { cents } => {
                self.vibrato_cents = cents.clamp(0.0, 80.0);
            }
            LiveEvent::NoteOff => {
                self.note_on = false;
            }
        }
    }

    /// Maps an IPA vowel to the nearest scanned MRI posture index offset (`0..=21`).
    fn vowel_scan_offset(ipa: &str) -> usize {
        let base = ipa.trim().trim_end_matches(|c: char| matches!(c, 'ː' | '̠' | '̝' | '̞' | '̪' | '̃'));
        match base {
            "a" | "ɑ" => 1,
            "e" | "eɪ" => 2,
            "i" => 3,
            "o" | "oʊ" => 4,
            "u" => 5,
            "ɛ" | "æ" => 16,
            "ɪ" | "ɨ" => 17,
            "ɔ" | "ɒ" => 18,
            "ʊ" => 19,
            "ʌ" | "ɐ" => 15,
            _ => 0,
        }
    }

    /// Renders exactly `len` (`<= FRAME_SAMPLES`) samples zero-alloc into `pcm[..len]`
    /// and emits any `0..=14` viseme transition into `visemes`.
    pub fn render_frame_into(
        &mut self,
        len: usize,
        pcm: &mut [f32; FRAME_SAMPLES],
        visemes: &mut Vec<StreamViseme>,
    ) -> (usize, u64, Mouth, VisemeFrame) {
        let n = len.clamp(1, FRAME_SAMPLES);
        let dt = n as f64 / RATE;

        // Smooth portamento toward target MIDI pitch.
        let alpha_p = (dt / self.portamento_s).clamp(0.0, 1.0);
        self.midi += alpha_p * (self.target_midi - self.midi);
        let effective_midi = self.midi + self.bend_semitones;
        let t_s = self.pos as f64 / RATE;
        let vib = if self.note_on {
            self.vibrato_cents * (std::f64::consts::TAU * 5.45 * t_s).sin()
        } else {
            0.0
        };
        let hz = 440.0 * 2.0_f64.powf((effective_midi + vib / 100.0 - 69.0) / 12.0);

        let fsize = self.base_controls[FoldSize].max(1.0);
        let fstiff = self.base_controls.fraction(FoldStiffness).max(1e-4);
        let reference = 2350.0 / fsize * fstiff.sqrt();
        let ratio = (hz / reference).clamp(0.5, 5.0);
        let x = ratio.ln();
        let length = 14.14 + x * (3.57 - 0.39 * x);

        let raw_trim = analytic_trim_for_pitch(&self.base_controls, hz, self.vowel, self.t_phrase);
        let alpha_t = (dt / 0.015).clamp(0.0, 1.0);
        self.smoothed_trim += alpha_t * (raw_trim - self.smoothed_trim);

        let subject_base = if self.base_controls[Scan] > 10.0 {
            chimera_biomechanics::tract::PER_SPEAKER
        } else {
            0
        };
        let scan_idx = subject_base + Self::vowel_scan_offset(self.vowel);

        let mut c = self.base_controls.clone();
        c.set(Scan, scan_idx as f64);
        c.set(Thickness, 3.3);
        c.set(FoldLength, length * (1.0 + self.smoothed_trim));
        if self.note_on {
            c.set(Support, self.base_controls[Support] * self.velocity * self.breath);
            c.set(FoldGap, 0.10);
            c.set(RearGap, 0.10);
            c.set(Inhale, 0.0);
            self.t_phrase += dt;
        } else {
            c.set(Support, 0.0);
            c.set(FoldGap, 0.55);
            c.set(RearGap, 0.55);
            // Request compliant inspiration between live phrases (Body::controls sets Cycle = 0).
            c.set(Inhale, 1.0);
        }
        if self.auto_r1_f0 && self.note_on {
            let (jaw, lip) = sundberg_r1_f0_jaw(hz, self.vowel);
            c.set(Jaw, jaw.max(self.base_controls[Jaw]));
            c.set(LipGap, lip.max(self.base_controls[LipGap]));
        }
        self.voice.controls = c;
        self.voice.render(&mut pcm[..n]);
        for s in &mut pcm[..n] {
            if !s.is_finite() {
                *s = 0.0;
            }
        }

        let rms = (pcm[..n].iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / n as f64).sqrt();
        let amp = (rms * 5.0).clamp(0.0, 1.0) as f32;
        let busy = if self.note_on { 1.0 } else { 0.0 };
        let mouth = Mouth::of(&self.voice, t_s + 0.5 * dt, busy);
        let vis_id = if self.note_on {
            ipa_to_foreplay_viseme_id(self.vowel)
        } else {
            0
        };
        let full_viseme = mouth.to_viseme_frame(if self.note_on { self.vowel } else { "" }, amp);
        visemes.clear();
        if self.last_viseme != Some(vis_id) {
            if visemes.len() < MAX_FRAME_VISEMES {
                visemes.push(StreamViseme { offset_samples: 0, phoneme_id: vis_id.min(14), amp });
            }
            self.last_viseme = Some(vis_id);
        }
        self.pos += n;
        (n, self.epoch, mouth, full_viseme)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sing;

    #[test]
    fn live_singer_refills_lungs_during_note_off_rests() {
        let b = sing::body("alto").unwrap();
        let mut live = LiveSinger::new(b, b.controls(), 1);
        let mut pcm = [0.0_f32; FRAME_SAMPLES];
        let mut vis = Vec::with_capacity(MAX_FRAME_VISEMES);

        // Sing for 1.6s to expend air with Cycle = 0.
        live.push(LiveEvent::NoteOn { midi: 69.0, vowel: "ɑː", velocity: 0.9 });
        for _ in 0..80 {
            live.render_frame_into(FRAME_SAMPLES, &mut pcm, &mut vis);
        }
        let after_phrase = live.lung_gas_l();

        // Rest for 1.0s with NoteOff -> lungs must actively refill.
        live.push(LiveEvent::NoteOff);
        for _ in 0..50 {
            live.render_frame_into(FRAME_SAMPLES, &mut pcm, &mut vis);
        }
        let after_rest = live.lung_gas_l();
        assert!(
            after_rest > after_phrase + 0.05,
            "expected lungs to refill during NoteOff rest (after_phrase={after_phrase:.3} L, after_rest={after_rest:.3} L)"
        );
    }
}
