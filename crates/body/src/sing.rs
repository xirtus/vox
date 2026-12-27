use crate::{
    mouth::{active_ipa_at, Mouth, VisemeFrame},
    score::Note,
};
use chimera::{
    anatomy::human::BodyMix,
    control::score::{activation, ControlKey, Gesture, Targets},
    math::smoothstep,
    phonetics::{
        english::arpabet_to_segments,
        sing::{plan_song, SongOptions, SungNote},
        syllables::syllabify_segments,
        Plan, PlannedSegment, Syllable,
    },
};
use chimera_biomechanics::{
    controls::{Controls, Key, Key::*, SPECS},
    score::Heard,
    tract::PER_SPEAKER,
    Solver, Voice,
};

pub const RATE: f64 = 48_000.0;
/// A breath between two lines, s. It may take up to 40 percent of a short note.
const BREATH: f64 = 0.55;
/// Time before the first beat: the breath in and the first consonants.
pub const LEAD_IN: f64 = 0.6;

/// A person: which scanned head, and what their folds and throat are like.
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub name: &'static str,
    pub about: &'static str,
    /// The scanned woman's head, or the scanned man's.
    pub woman: bool,
    pub settings: &'static [(Key, f64)],
    /// Vibrato depth in cents.
    pub vibrato: f64,
}

/// The settings were found by search: close, sound by sound, to recordings of one
/// sung line, but only as far as words on other songs stay clear.
pub const BODIES: &[Body] = &[
    Body {
        name: "alto",
        about: "Woman, middle voice",
        woman: true,
        settings: &[
            (FoldSize, 11.8),
            (ReturnPhase, 79.8),
            (GlottalChink, 12.0),
            (TractScale, 93.4),
            (JetMouth, 188.0),
            (JetGlottis, 97.6),
            (TractDamping, 11.1),
            (JetClarity, 153.3),
            (ArticSpeed, 160.4),
            (PharynxWidth, 88.0),
            (OralWidth, 109.1),
            (Epilarynx, 22.1),
            (Support, 8.4),
            (FoldDamping, 6.9),
            (ContactDamping, 37.1),
            (ConstrictionLoss, 60.5),
            (WallSound, 34.8),
            (FoldTaper, 1.7),
            (FoldStiffness, 76.8),
            (Larynx, -3.6),
            (IncisorJet, 0.0),
            (FoldBulk, 110.2),
            (JetLoad, 15.0),
        ],
        vibrato: 12.,
    },
    Body {
        name: "tenor",
        about: "Man, high voice",
        woman: false,
        settings: &[
            (FoldSize, 17.2),
            (ReturnPhase, 12.0),
            (GlottalChink, 12.2),
            (TractScale, 83.0),
            (JetMouth, 56.4),
            (JetGlottis, 105.8),
            (TractDamping, 18.6),
            (JetClarity, 69.7),
            (ArticSpeed, 222.0),
            (PharynxWidth, 98.8),
            (OralWidth, 112.0),
            (Epilarynx, 40.7),
            (Support, 11.1),
            (FoldDamping, 0.0),
            (ContactDamping, 53.0),
            (ConstrictionLoss, 100.0),
            (WallSound, 0.0),
            (FoldTaper, -0.1),
            (FoldStiffness, 76.0),
            (Larynx, 4.2),
            (IncisorJet, 31.1),
            (FoldBulk, 120.3),
            (JetLoad, 15.0),
        ],
        vibrato: 12.,
    },
];

pub fn body(name: &str) -> Option<&'static Body> {
    BODIES.iter().find(|b| b.name == name)
}

/// Look up one of the engine's own settings by its name, such as `GlottalChink`.
pub fn setting(name: &str) -> Option<usize> {
    SPECS.iter().position(|s| s.key.eq_ignore_ascii_case(name))
}

impl Body {
    pub fn controls(&self) -> Controls {
        let mut c = Controls::default();
        if self.woman {
            c.set(Scan, (1 + PER_SPEAKER) as f64);
        }
        c.set(FoldLayers, 2.);
        c.set(NeckContact, 1.);
        // Breathe where the song says so, not in the middle of a word when air runs low.
        c.set(Cycle, 0.);
        for k in [StripDetail, JetGlottis, JetMouth, ConstrictionLoss] {
            c.set(k, 100.);
        }
        for &(k, x) in self.settings {
            c.set(k, x);
        }
        c
    }

    pub fn plan(&self, notes: &[Note], bpm: f64) -> Plan {
        let beat = 60. / bpm;
        let mix = if self.woman { BodyMix::FEMALE } else { BodyMix::MALE };
        let mut song = Plan::default();
        let mut start = LEAD_IN;
        let mut lines = notes.split_inclusive(|n| n.breath).peekable();
        while let Some(line) = lines.next() {
            let mut sung: Vec<SungNote> = Vec::with_capacity(line.len());
            for n in line {
                let syl = if n.phones.is_empty() {
                    Syllable { melisma: Some(true), ..sung.last().map(|s| s.syl.clone()).unwrap_or_default() }
                } else {
                    let mut parts = syllabify_segments(&arpabet_to_segments(&n.phones.join(" ")));
                    let p = parts.remove(0);
                    Syllable { onset: p.onset, nucleus: p.nucleus, coda: p.coda, ..Default::default() }
                };
                sung.push(SungNote { midi: n.midi, beats: n.beats, syl });
            }
            let beats: f64 = line.iter().map(|n| n.beats).sum();
            if let Some(last) = sung.last_mut() {
                last.syl.phrase_end = true;
                // The breath comes out of the note before it, so the next line is on time.
                if lines.peek().is_some() {
                    last.beats -= (BREATH / beat).min(0.4 * last.beats);
                }
            }
            let plan = plan_song(&sung, &SongOptions { body: mix, bpm, t0: start, vibrato: self.vibrato });
            if let (Some(before), Some(after)) = (song.segments.last(), plan.segments.first()) {
                let (from, to) = (before.t1 + 0.1, after.t0 - 0.08);
                if to > from {
                    let open = Targets::default().with(ControlKey::BREATH, -1.).with(ControlKey::ABDUCTION, 0.6);
                    song.gestures.push(Gesture::new(from, to, 0.05, 0.05, 1., open).label("inhale"));
                }
            }
            song.gestures.extend(plan.gestures);
            song.segments.extend(plan.segments);
            song.end = plan.end;
            start += beats * beat;
        }
        song
    }

    /// A singer ready to perform a plan, and how long that takes in seconds.
    pub fn sing(&self, plan: Plan, controls: Controls, seed: u32) -> (Voice, f64) {
        let end = plan.end + 0.4;
        let mut voice = Voice::with_unit_seed(RATE, Solver::Spatial, controls, seed);
        assert!(voice.perform(plan), "a parsed score always has sounds");
        (voice, end)
    }

    /// Sing the notes, warm-starting fold stretch analytically (plus optional
    /// rehearsal takes), and note the shape of the mouth `fps` times a second.
    pub fn perform(&self, notes: &[Note], bpm: f64, controls: Controls, seed: u32, fps: f64, rehearsals: usize) -> (Vec<f32>, Vec<Mouth>) {
        let (audio, mouths, _) = self.perform_with_visemes(notes, bpm, controls, seed, fps, rehearsals);
        (audio, mouths)
    }

    /// Sing the notes, returning audio plus both raw 3D mouth geometry and
    /// Ursula/Foreplay-compatible `0..=14` [`VisemeFrame`] rows at `fps`.
    pub fn perform_with_visemes(
        &self,
        notes: &[Note],
        bpm: f64,
        controls: Controls,
        seed: u32,
        fps: f64,
        rehearsals: usize,
    ) -> (Vec<f32>, Vec<Mouth>, Vec<VisemeFrame>) {
        let plan = self.plan(notes, bpm);
        let first = plan.segments.first().map_or(0., |s| s.t0);
        let last = plan.segments.last().map_or(0., |s| s.t1);
        let segments = plan.segments.clone();
        // Probe the exact control step without running physics.
        let (probe_voice, seconds) = self.sing(plan.clone(), controls.clone(), seed);
        let step = probe_voice.control_seconds();
        drop(probe_voice);
        let mut stretch = analytic_stretch(&plan, &controls, self.woman, step, seconds);
        for _ in 0..rehearsals {
            let (mut voice, seconds) = self.sing(plan.clone(), controls.clone(), seed);
            voice.rehearse(stretch);
            voice.render(&mut vec![0f32; (seconds * RATE) as usize]);
            stretch = learn(voice.take(), voice.control_seconds());
        }
        let (mut voice, seconds) = self.sing(plan, controls, seed);
        voice.rehearse(stretch);
        let mut audio = vec![0f32; (seconds * RATE) as usize];
        let mut mouths = Vec::new();
        let mut visemes = Vec::new();
        let mut from = 0;
        while from < audio.len() {
            let to = (((mouths.len() + 1) as f64 / fps * RATE) as usize).clamp(from + 1, audio.len());
            voice.render(&mut audio[from..to]);
            let frame = &audio[from..to];
            let rms = (frame.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / frame.len().max(1) as f64).sqrt();
            let amp = (rms * 5.0).clamp(0.0, 1.0) as f32;
            // The middle of the frame, near enough.
            let at = 0.5 * (from + to) as f64 / RATE;
            let busy = smoothstep(first - 0.45, first - 0.15, at) * (1. - smoothstep(last, last + 0.35, at));
            let mouth = Mouth::of(&voice, at, busy);
            let ipa = active_ipa_at(&segments, at);
            visemes.push(mouth.to_viseme_frame(ipa, amp));
            mouths.push(mouth);
            from = to;
        }
        (audio, mouths, visemes)
    }
}

/// Default rehearsal takes after analytic fold-stretch warm-start.
/// Previously 4 (rendering the song 5x); with the F1-vowel-class warm-start,
/// 1 quick ear-feedback pass renders the song 2x (2.5x fewer renders) and
/// lands well under 8 cents across `alto`/`tenor` and unseen vowel leaps.
pub const REHEARSALS: usize = 1;

/// Smoothly interpolates `y` over sorted `(x, y)` knots, clamping at endpoints.
fn interp_knots(knots: &[(f64, f64)], x: f64) -> f64 {
    if x <= knots[0].0 {
        return knots[0].1;
    }
    for w in knots.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if x <= x1 {
            let t = (x - x0) / (x1 - x0);
            return y0 + t * (y1 - y0);
        }
    }
    knots[knots.len() - 1].1
}

/// F1-height vowel class controlling Titze source-filter pitch pulling.
/// Supraglottal reactance flips sharply near `F1`: high vowels (`/i/`, `/u/`)
/// pull flat by up to 220–365 cents above `F1` on the 3-cover vocal fold model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VowelClass {
    Open,      // /a ɑ æ ɛ ʌ ɐ ə ɝ/ (high F1)
    HighFront, // /i y j/ (low F1, front)
    HighBack,  // /u w ɯ/ (low F1, rounded)
    Mid,       // /e o ɔ ø œ ɒ ɪ ʊ ʏ/ (mid F1)
}

fn classify_vowel_ipa(ipa: &str) -> Option<VowelClass> {
    if ipa.is_empty() {
        return None;
    }
    let ch = ipa.chars().next()?;
    match ch {
        // Only true close vowels (/i y/ and /u ɯ/) have F1 < 350 Hz where Titze
        // pulling reaches 220–365 cents; mid/lax vowels (/e o ɔ ɪ ʊ/) sit near 400–480 Hz.
        'i' | 'y' | 'j' => Some(VowelClass::HighFront),
        'u' | 'w' | 'ɯ' => Some(VowelClass::HighBack),
        'e' | 'o' | 'ɔ' | 'ø' | 'œ' | 'ɒ' | 'ɪ' | 'ʊ' | 'ʏ' => Some(VowelClass::Mid),
        'a' | 'ɑ' | 'æ' | 'ɛ' | 'ʌ' | 'ɐ' | 'ə' | 'ɝ' | 'ɤ' | 'ɨ' => Some(VowelClass::Open),
        _ => None,
    }
}

/// Active vowel class at `t`, holding the current/previous vowel through consonants
/// and looking slightly ahead during pre-vowel onset consonants.
fn vowel_class_at(segments: &[PlannedSegment], t: f64) -> VowelClass {
    let mut prev: Option<VowelClass> = None;
    for seg in segments {
        if let Some(vc) = classify_vowel_ipa(&seg.ipa) {
            if t >= seg.t0 && t <= seg.t1 {
                return vc;
            }
            if seg.t0 > t {
                return match prev {
                    Some(p) if seg.t0 - t > 0.12 => p,
                    _ => vc,
                };
            }
            prev = Some(vc);
        }
    }
    prev.unwrap_or(VowelClass::Open)
}

/// Analytic initial fold-stretch `trim` curve for every control step of `plan`,
/// eliminating blind rehearsal renders required to converge from 66 cents.
///
/// Uses the exact `ControlKey::F0` pitch schedule (cosine `activation` with the
/// +29 ms mechanical lookahead from `chimera_biomechanics::score`) and body- +
/// F1-vowel-class-calibrated `(ln(f0/ref), trim)` knots measured on the 3-cover
/// vocal fold model (`FoldSize` blends smoothly across bodies).
pub fn analytic_stretch(plan: &Plan, controls: &Controls, woman: bool, step: f64, seconds: f64) -> Vec<f64> {
    // Alto `ref = 2350 / 11.8 * sqrt(0.768) = 174.5286 Hz`; measured at m = 62, 64, 66, 69, 71.
    // Anchored at low/high ends by the open-vowel slope for smooth clamping.
    const ALTO_OPEN: &[(f64, f64)] = &[
        (0.00049, 0.00434),
        (0.23154, 0.00658),
        (0.52035, 0.00960),
        (0.63587, 0.01010),
        (0.75140, 0.00890),
        (0.92469, 0.00790),
        (1.04021, 0.00900),
        (1.15574, 0.01396),
    ];
    const ALTO_HIGH_FRONT: &[(f64, f64)] = &[
        (0.52035, 0.00460),
        (0.63587, 0.01250),
        (0.75140, 0.02610),
        (0.92469, 0.04660),
        (1.04021, 0.05290),
    ];
    const ALTO_HIGH_BACK: &[(f64, f64)] = &[
        (0.52035, 0.00370),
        (0.63587, 0.00360),
        (0.75140, 0.00430),
        (0.92469, 0.02350),
        (1.04021, 0.04080),
    ];
    const ALTO_MID: &[(f64, f64)] = &[
        (0.52035, 0.00310),
        (0.63587, 0.00270),
        (0.75140, 0.00220),
        (0.92469, 0.00540),
        (1.04021, 0.01560),
    ];

    // Tenor `ref = 2350 / 17.2 * sqrt(0.760) = 119.1088 Hz`; measured at m = 50, 52, 54, 57, 59.
    const TENOR_OPEN: &[(f64, f64)] = &[
        (-0.07956, -0.00517),
        (0.20925, -0.00070),
        (0.32477, 0.00240),
        (0.44029, 0.00630),
        (0.61358, 0.01160),
        (0.72911, 0.01770),
        (0.96016, 0.02040),
        (1.19121, 0.02013),
    ];
    const TENOR_HIGH_FRONT: &[(f64, f64)] = &[
        (0.20925, 0.00950),
        (0.32477, 0.01010),
        (0.44029, 0.00800),
        (0.61358, 0.00780),
        (0.72911, 0.01020),
    ];
    const TENOR_HIGH_BACK: &[(f64, f64)] = &[
        (0.20925, 0.00920),
        (0.32477, 0.00950),
        (0.44029, 0.00710),
        (0.61358, 0.00660),
        (0.72911, 0.00870),
    ];
    const TENOR_MID: &[(f64, f64)] = &[
        (0.20925, 0.00390),
        (0.32477, 0.01150),
        (0.44029, 0.01530),
        (0.61358, 0.00990),
        (0.72911, 0.00920),
    ];

    if step <= 0.0 || !step.is_finite() || seconds <= 0.0 {
        return Vec::new();
    }
    let fsize = controls[FoldSize].max(1.0);
    let fstiff = controls.fraction(FoldStiffness).max(1e-4);
    let reference = 2350.0 / fsize * fstiff.sqrt();
    // Smooth blend weight by FoldSize (alto=11.8 -> 1.0, tenor=17.2 -> 0.0) so custom
    // `--set FoldSize=...` voices interpolate smoothly instead of snapping.
    let w_alto = ((17.2 - fsize) / (17.2 - 11.8)).clamp(0.0, 1.0);
    let _ = woman;

    let n = ((seconds / step).ceil() as usize).saturating_add(4);
    let mut f0 = reference;
    let mut stretch = Vec::with_capacity(n);
    // Low-pass the target trim across vowel boundaries (~15 ms) so step jumps don't ring.
    let alpha = (step / 0.015).clamp(0.0, 1.0);
    let mut smoothed = 0.0;
    for i in 0..n {
        let t = i as f64 * step;
        let t_look = t + 0.029;
        let (mut sum, mut wsum) = (0.0, 0.0);
        for g in &plan.gestures {
            if let Some(hz) = g.targets.get(ControlKey::F0) {
                let w = activation(g, t_look) * g.strength;
                if w > 0.0 {
                    sum += w * hz;
                    wsum += w;
                }
            }
        }
        if wsum > 0.03 {
            f0 = sum / wsum;
        }
        let ratio = (f0 / reference).clamp(0.5, 5.0);
        let ln_r = ratio.ln();
        let vc = vowel_class_at(&plan.segments, t_look);
        let (alto_tbl, tenor_tbl) = match vc {
            VowelClass::Open => (ALTO_OPEN, TENOR_OPEN),
            VowelClass::HighFront => (ALTO_HIGH_FRONT, TENOR_HIGH_FRONT),
            VowelClass::HighBack => (ALTO_HIGH_BACK, TENOR_HIGH_BACK),
            VowelClass::Mid => (ALTO_MID, TENOR_MID),
        };
        let raw = (w_alto * interp_knots(alto_tbl, ln_r) + (1.0 - w_alto) * interp_knots(tenor_tbl, ln_r))
            .clamp(-0.12, 0.16);
        smoothed = if i == 0 { raw } else { smoothed + alpha * (raw - smoothed) };
        stretch.push(smoothed);
    }
    stretch
}

/// The stretch for the next take: that of the last one, corrected where it was off.
fn learn(take: &[Heard], step: f64) -> Vec<f64> {
    /// A change of stretch is heard this much later, s.
    const LATE: f64 = 0.05;
    /// Median measured `d(trim) / d(ln f0)` across alto/tenor vowels (slope ~7,870 c/trim).
    const STRETCH: f64 = 0.22;
    const BLUR: f64 = 0.012;
    let n = take.len();
    let late = (LATE / step).round() as usize;
    let off: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let h = take.get(i + late)?;
            (h.heard > 0.).then(|| (h.wanted / h.heard).ln()).filter(|e| e.abs() < 0.5)
        })
        .collect();
    let blur = (BLUR / step).round().max(1.) as isize;
    let mut last = 0.;
    let mut stretch = Vec::with_capacity(n);
    for i in 0..n as isize {
        let (mut sum, mut weight) = (0., 0.);
        for d in -2 * blur..=2 * blur {
            if let Some(Some(e)) = usize::try_from(i + d).ok().and_then(|k| off.get(k)) {
                let w = (-0.5 * (d as f64 / blur as f64).powi(2)).exp();
                sum += w * e;
                weight += w;
            }
        }
        if weight > 0. {
            last = sum / weight;
        }
        stretch.push((take[i as usize].trim + STRETCH * last).clamp(-0.25, 0.25));
    }
    stretch
}
