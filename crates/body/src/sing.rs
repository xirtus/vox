use crate::{
    mouth::{active_ipa_at, format_sounds_csv, Mouth, VisemeFrame},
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
        name: "soprano",
        about: "Woman, high voice",
        woman: true,
        settings: &[
            (FoldSize, 9.8),
            (ReturnPhase, 54.0),
            (GlottalChink, 9.5),
            (TractScale, 84.0),
            (JetMouth, 180.0),
            (JetGlottis, 98.0),
            (TractDamping, 8.5),
            (JetClarity, 175.0),
            (ArticSpeed, 168.0),
            (PharynxWidth, 86.0),
            (OralWidth, 107.0),
            (Epilarynx, 40.0),
            (Support, 11.2),
            (FoldDamping, 5.2),
            (ContactDamping, 34.0),
            (ConstrictionLoss, 60.5),
            (WallSound, 26.0),
            (FoldTaper, 1.5),
            (FoldStiffness, 82.0),
            (Larynx, 2.5),
            (IncisorJet, 0.0),
            (FoldBulk, 96.0),
            (JetLoad, 15.0),
        ],
        vibrato: 14.,
    },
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
    Body {
        name: "baritone",
        about: "Man, middle voice",
        woman: false,
        settings: &[
            (FoldSize, 19.8),
            (ReturnPhase, 16.0),
            (GlottalChink, 13.0),
            (TractScale, 102.0),
            (JetMouth, 62.0),
            (JetGlottis, 104.0),
            (TractDamping, 19.5),
            (JetClarity, 65.0),
            (ArticSpeed, 210.0),
            (PharynxWidth, 104.0),
            (OralWidth, 114.0),
            (Epilarynx, 34.0),
            (Support, 11.6),
            (FoldDamping, 1.5),
            (ContactDamping, 56.0),
            (ConstrictionLoss, 100.0),
            (WallSound, 4.0),
            (FoldTaper, -0.3),
            (FoldStiffness, 74.0),
            (Larynx, -2.0),
            (IncisorJet, 24.0),
            (FoldBulk, 128.0),
            (JetLoad, 15.0),
        ],
        vibrato: 11.,
    },
    Body {
        name: "bass",
        about: "Man, low voice",
        woman: false,
        settings: &[
            (FoldSize, 22.4),
            (ReturnPhase, 20.0),
            (GlottalChink, 14.0),
            (TractScale, 112.0),
            (JetMouth, 66.0),
            (JetGlottis, 102.0),
            (TractDamping, 21.0),
            (JetClarity, 60.0),
            (ArticSpeed, 196.0),
            (PharynxWidth, 109.0),
            (OralWidth, 116.0),
            (Epilarynx, 28.0),
            (Support, 12.2),
            (FoldDamping, 2.5),
            (ContactDamping, 58.0),
            (ConstrictionLoss, 100.0),
            (WallSound, 8.0),
            (FoldTaper, -0.6),
            (FoldStiffness, 68.0),
            (Larynx, -5.5),
            (IncisorJet, 18.0),
            (FoldBulk, 138.0),
            (JetLoad, 15.0),
        ],
        vibrato: 10.,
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

    /// Sing the notes, returning audio plus raw 3D mouth geometry,
    /// Ursula/Foreplay-compatible `0..=14` [`VisemeFrame`] rows at `fps`, and
    /// Foreplay `sound,start_s,end_s` ARPAbet CSV (`FP_VOICES`).
    pub fn perform_with_visemes(
        &self,
        notes: &[Note],
        bpm: f64,
        controls: Controls,
        seed: u32,
        fps: f64,
        rehearsals: usize,
    ) -> (Vec<f32>, Vec<Mouth>, Vec<VisemeFrame>) {
        let (audio, mouths, visemes, _) = self.perform_all(notes, bpm, controls, seed, fps, rehearsals);
        (audio, mouths, visemes)
    }

    /// Sing the notes, returning audio, raw 3D mouth geometry, `0..=14` visemes,
    /// and a Foreplay-compatible `sound,start_s,end_s` CSV timeline.
    pub fn perform_all(
        &self,
        notes: &[Note],
        bpm: f64,
        controls: Controls,
        seed: u32,
        fps: f64,
        rehearsals: usize,
    ) -> (Vec<f32>, Vec<Mouth>, Vec<VisemeFrame>, String) {
        let plan = self.plan(notes, bpm);
        let first = plan.segments.first().map_or(0., |s| s.t0);
        let last = plan.segments.last().map_or(0., |s| s.t1);
        let segments = plan.segments.clone();
        // Reuse the first Voice instead of constructing and dropping a probe head.
        let (mut voice, seconds) = self.sing(plan.clone(), controls.clone(), seed);
        let step = voice.control_seconds();
        let mut stretch = analytic_stretch(&plan, &controls, self.woman, step, seconds);
        for r in 0..rehearsals {
            if r > 0 {
                (voice, _) = self.sing(plan.clone(), controls.clone(), seed);
            }
            voice.rehearse(stretch);
            voice.render(&mut vec![0f32; (seconds * RATE) as usize]);
            stretch = learn_stretch(voice.take(), voice.control_seconds());
        }
        if rehearsals > 0 {
            (voice, _) = self.sing(plan, controls, seed);
        }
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
        let sounds_csv = format_sounds_csv(&segments, seconds);
        (audio, mouths, visemes, sounds_csv)
    }
}

/// Default rehearsal takes after analytic fold-stretch warm-start.
/// Previously 4 (rendering the song 5x); with the 12-vowel F1-resonance warm-start
/// plus Titze (1989) breath-droop compensation, take 0 lands at 0.74–3.77 cents
/// on 7/8 test phrases (5x fewer renders). Pass `--rehearse 1` for custom `--set`
/// voices or long unbreathed post-inhale leaps.
pub const REHEARSALS: usize = 0;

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

/// Exact measured English vowel nucleus table for Titze (2008) source-filter
/// pitch pulling on the 3-cover vocal fold + 3D MRI vocal tract model.
///
/// Using per-nucleus 5-knot curves (12 vowels x 5 pitches x 2 bodies = 120 knots,
/// ~1.9 KiB) avoids blurring closing diphthongs (`/eɪ/`, `/oʊ/`) or rhotics (`/ɝ/`)
/// against monophthongs (`/ɪ/`, `/ʌ/`, `/ɔ/`), which differ by 30–60 cents near `F1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VowelClass {
    Aa, // /a ɑ/
    Eh, // /ɛ/
    Ae, // /æ/
    Ah, // /ʌ ə ɐ/
    Ao, // /ɔ ɒ/
    Ow, // /o oʊ ø œ ɤ/
    Er, // /ɝ ɚ/
    Ey, // /e eɪ/
    Ih, // /ɪ ɨ/
    Uh, // /ʊ ʏ/
    Uw, // /u w ɯ/
    Iy, // /i y j/
}

fn classify_vowel_ipa(ipa: &str) -> Option<VowelClass> {
    let base = ipa.trim().trim_end_matches(|c: char| matches!(c, 'ː' | '̠' | '̝' | '̞' | '̪' | '̃'));
    if base.is_empty() {
        return None;
    }
    match base {
        "aɪ" | "aʊ" => Some(VowelClass::Aa),
        "eɪ" => Some(VowelClass::Ey),
        "oʊ" | "əʊ" => Some(VowelClass::Ow),
        "ɔɪ" => Some(VowelClass::Ao),
        _ => match base.chars().next()? {
            'a' | 'ɑ' => Some(VowelClass::Aa),
            'ɛ' => Some(VowelClass::Eh),
            'æ' => Some(VowelClass::Ae),
            'ʌ' | 'ə' | 'ɐ' => Some(VowelClass::Ah),
            'ɔ' | 'ɒ' => Some(VowelClass::Ao),
            'o' | 'ø' | 'œ' | 'ɤ' => Some(VowelClass::Ow),
            'ɝ' | 'ɚ' => Some(VowelClass::Er),
            'e' => Some(VowelClass::Ey),
            'ɪ' | 'ɨ' => Some(VowelClass::Ih),
            'ʊ' | 'ʏ' => Some(VowelClass::Uh),
            'u' | 'w' | 'ɯ' => Some(VowelClass::Uw),
            'i' | 'y' | 'j' => Some(VowelClass::Iy),
            _ => None,
        },
    }
}

/// Active vowel IPA at `t`, holding the current/previous vowel through consonants
/// and looking slightly ahead during pre-vowel onset consonants and vowel-to-vowel
/// glides (so diphthong offglides like `/eɪ/` -> `/i/` pre-stretch before the tongue rises).
fn vowel_ipa_at(segments: &[PlannedSegment], t: f64) -> &str {
    let mut prev: Option<&str> = None;
    for (idx, seg) in segments.iter().enumerate() {
        if let Some(vc) = classify_vowel_ipa(&seg.ipa) {
            if t >= seg.t0 && t <= seg.t1 {
                if seg.t1 - t < 0.08 {
                    if let Some(next_seg) = segments.get(idx + 1) {
                        if let Some(next_vc) = classify_vowel_ipa(&next_seg.ipa) {
                            if matches!(next_vc, VowelClass::Iy | VowelClass::Uw) && next_vc != vc {
                                return &next_seg.ipa;
                            }
                        }
                    }
                }
                return &seg.ipa;
            }
            if seg.t0 > t {
                return match prev {
                    Some(p) if seg.t0 - t > 0.12 => p,
                    _ => &seg.ipa,
                };
            }
            prev = Some(&seg.ipa);
        }
    }
    prev.unwrap_or("ɑ")
}

/// Single-point analytic fold-stretch `trim` lookup shared by `analytic_stretch`
/// (scored singing) and `LiveSinger` (real-time MIDI/MPE singing).
#[must_use]
pub fn analytic_trim_for_pitch(controls: &Controls, f0_hz: f64, vowel_ipa: &str, t_phrase: f64) -> f64 {
    // Alto `ref = 2350 / 11.8 * sqrt(0.768) = 174.5286 Hz`; knots at m = 62, 64, 66, 69, 71.
    const AX: [f64; 5] = [0.52035, 0.63587, 0.75140, 0.92469, 1.04021];
    // Tenor `ref = 2350 / 17.2 * sqrt(0.760) = 119.1088 Hz`; knots at m = 50, 52, 54, 57, 59.
    const TX: [f64; 5] = [0.20925, 0.32477, 0.44029, 0.61358, 0.72911];

    fn interp5(xs: &[f64; 5], ys: &[f64; 5], x: f64) -> f64 {
        if x <= xs[0] {
            return ys[0];
        }
        for i in 0..4 {
            if x <= xs[i + 1] {
                let t = (x - xs[i]) / (xs[i + 1] - xs[i]);
                return ys[i] + t * (ys[i + 1] - ys[i]);
            }
        }
        ys[4]
    }

    const ALTO_AA_EXT: &[(f64, f64)] = &[
        (0.00049, 0.00434),
        (0.23154, 0.00658),
        (0.52035, 0.00960),
        (0.63587, 0.01010),
        (0.75140, 0.00890),
        (0.92469, 0.00790),
        (1.04021, 0.00900),
        (1.15574, 0.01396),
    ];
    const TENOR_AA_EXT: &[(f64, f64)] = &[
        (-0.07956, -0.00517),
        (0.20925, -0.00070),
        (0.32477, 0.00240),
        (0.44029, 0.00630),
        (0.61358, 0.01160),
        (0.72911, 0.01770),
        (0.96016, 0.02040),
        (1.19121, 0.02013),
    ];

    let fsize = controls[FoldSize].max(1.0);
    let fstiff = controls.fraction(FoldStiffness).max(1e-4);
    let reference = 2350.0 / fsize * fstiff.sqrt();
    let w_alto = ((17.2 - fsize) / (17.2 - 11.8)).clamp(0.0, 1.0);
    let ratio = (f0_hz.max(40.0) / reference).clamp(0.5, 5.0);
    let ln_r = ratio.ln();
    let vc = classify_vowel_ipa(vowel_ipa).unwrap_or(VowelClass::Aa);
    let (ta, tt) = match vc {
        VowelClass::Aa => (interp_knots(ALTO_AA_EXT, ln_r), interp_knots(TENOR_AA_EXT, ln_r)),
        VowelClass::Eh => (
            interp5(&AX, &[0.0112, 0.0101, 0.0089, 0.0111, 0.0139], ln_r),
            interp5(&TX, &[-0.0005, 0.0032, 0.0063, 0.0159, 0.0186], ln_r),
        ),
        VowelClass::Ae => (
            interp5(&AX, &[0.0114, 0.0111, 0.0099, 0.0121, 0.0151], ln_r),
            interp5(&TX, &[0.0002, 0.0030, 0.0072, 0.0110, 0.0191], ln_r),
        ),
        VowelClass::Ah => (
            interp5(&AX, &[0.0079, 0.0043, 0.0026, 0.0020, 0.0061], ln_r),
            interp5(&TX, &[-0.0017, 0.0014, 0.0052, 0.0108, 0.0224], ln_r),
        ),
        VowelClass::Ao => (
            interp5(&AX, &[0.0035, 0.0022, 0.0017, 0.0027, 0.0083], ln_r),
            interp5(&TX, &[0.0008, 0.0033, 0.0092, 0.0194, 0.0156], ln_r),
        ),
        VowelClass::Ow => (
            interp5(&AX, &[0.0031, 0.0027, 0.0022, 0.0054, 0.0156], ln_r),
            interp5(&TX, &[0.0039, 0.0115, 0.0153, 0.0099, 0.0092], ln_r),
        ),
        VowelClass::Er => (
            interp5(&AX, &[0.0042, 0.0044, 0.0049, 0.0075, 0.0173], ln_r),
            interp5(&TX, &[0.0006, 0.0080, 0.0145, 0.0134, 0.0109], ln_r),
        ),
        VowelClass::Ey => (
            interp5(&AX, &[0.0033, 0.0028, 0.0030, 0.0175, 0.0351], ln_r),
            interp5(&TX, &[0.0040, 0.0115, 0.0157, 0.0105, 0.0095], ln_r),
        ),
        VowelClass::Ih => (
            interp5(&AX, &[0.0066, 0.0066, 0.0063, 0.0107, 0.0326], ln_r),
            interp5(&TX, &[0.0006, 0.0077, 0.0149, 0.0150, 0.0121], ln_r),
        ),
        VowelClass::Uh => (
            interp5(&AX, &[0.0030, 0.0026, 0.0017, 0.0063, 0.0293], ln_r),
            interp5(&TX, &[0.0051, 0.0126, 0.0153, 0.0088, 0.0093], ln_r),
        ),
        VowelClass::Uw => (
            interp5(&AX, &[0.0037, 0.0036, 0.0043, 0.0235, 0.0408], ln_r),
            interp5(&TX, &[0.0092, 0.0095, 0.0071, 0.0066, 0.0087], ln_r),
        ),
        VowelClass::Iy => (
            interp5(&AX, &[0.0046, 0.0125, 0.0261, 0.0466, 0.0529], ln_r),
            interp5(&TX, &[0.0095, 0.0101, 0.0080, 0.0078, 0.0102], ln_r),
        ),
    };
    let breath_comp = (0.00030 * (t_phrase - 0.5).max(0.0).powi(2)).min(0.0045);
    (w_alto * ta + (1.0 - w_alto) * tt + breath_comp).clamp(-0.12, 0.16)
}

/// Analytic initial fold-stretch `trim` curve for every control step of `plan`,
/// eliminating blind rehearsal renders required to converge from 66 cents.
///
/// Uses the exact `ControlKey::F0` pitch schedule (cosine `activation` with the
/// +29 ms mechanical lookahead from `chimera_biomechanics::score`) and body- +
/// per-vowel `(ln(f0/ref), trim)` knots measured on the 3-cover vocal fold model
/// (`FoldSize` blends smoothly across bodies).
pub fn analytic_stretch(plan: &Plan, controls: &Controls, woman: bool, step: f64, seconds: f64) -> Vec<f64> {
    if step <= 0.0 || !step.is_finite() || seconds <= 0.0 {
        return Vec::new();
    }
    let fsize = controls[FoldSize].max(1.0);
    let fstiff = controls.fraction(FoldStiffness).max(1e-4);
    let reference = 2350.0 / fsize * fstiff.sqrt();
    let _ = woman;

    let n = ((seconds / step).ceil() as usize).saturating_add(4);
    let mut f0 = reference;
    let mut t_phrase = 0.0;
    let mut stretch = Vec::with_capacity(n);
    // Low-pass the target trim across vowel boundaries (~15 ms) so step jumps don't ring.
    let alpha = (step / 0.015).clamp(0.0, 1.0);
    let mut smoothed = 0.0;
    for i in 0..n {
        let t = i as f64 * step;
        let t_look = t + 0.029;
        let (mut sum, mut wsum) = (0.0, 0.0);
        let mut inhaling = false;
        for g in &plan.gestures {
            if g.label_str() == "inhale" && activation(g, t_look) > 0.2 {
                inhaling = true;
            }
            if let Some(hz) = g.targets.get(ControlKey::F0) {
                let w = activation(g, t_look) * g.strength;
                if w > 0.0 {
                    sum += w * hz;
                    wsum += w;
                }
            }
        }
        if inhaling || t < LEAD_IN {
            t_phrase = 0.0;
        } else {
            t_phrase += step;
        }
        if wsum > 0.03 {
            f0 = sum / wsum;
        }
        let ipa = vowel_ipa_at(&plan.segments, t_look);
        let raw = analytic_trim_for_pitch(controls, f0, ipa, t_phrase);
        smoothed = if i == 0 { raw } else { smoothed + alpha * (raw - smoothed) };
        stretch.push(smoothed);
    }
    stretch
}

/// Renders multiple independent vocal parts in parallel using `std::thread::scope`
/// and mixes them with equal-power stereo panning (`pan` in `[-1.0, 1.0]`).
/// Each part gets a distinct deterministic seed (`seed + part_idx`) for natural ensemble shimmer.
pub fn sing_choir(parts: &[(&Body, Vec<Note>, f32)], bpm: f64, seed: u32, rehearsals: usize) -> Vec<[f32; 2]> {
    if parts.is_empty() {
        return Vec::new();
    }
    let rendered: Vec<(Vec<f32>, f32)> = std::thread::scope(|s| {
        let handles: Vec<_> = parts
            .iter()
            .enumerate()
            .map(|(i, &(b, ref notes, pan))| {
                let seed_i = seed.wrapping_add(i as u32 * 7919);
                s.spawn(move || {
                    let (audio, _, _, _) = b.perform_all(notes, bpm, b.controls(), seed_i, 60., rehearsals);
                    (audio, pan.clamp(-1.0, 1.0))
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let max_len = rendered.iter().map(|(a, _)| a.len()).max().unwrap_or(0);
    let scale = 1.0 / (rendered.len() as f32).sqrt().max(1.0);
    let mut stereo = vec![[0.0_f32; 2]; max_len];
    for (mono, pan) in rendered {
        let peak = mono.iter().fold(0.0_f32, |m, x| if x.is_finite() { m.max(x.abs()) } else { m });
        let norm = if peak > 1e-6 { 0.85 * scale / peak } else { 0.0 };
        let theta = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
        let gl = theta.cos() * norm;
        let gr = theta.sin() * norm;
        for (dst, &src) in stereo.iter_mut().zip(&mono) {
            if src.is_finite() {
                dst[0] += src * gl;
                dst[1] += src * gr;
            }
        }
    }
    let out_peak = stereo.iter().fold(0.0_f32, |m, s| m.max(s[0].abs()).max(s[1].abs()));
    if out_peak > 0.95 {
        let k = 0.95 / out_peak;
        for s in &mut stereo {
            s[0] *= k;
            s[1] *= k;
        }
    }
    stereo
}

/// The stretch for the next take: that of the last one, corrected where it was off.
pub fn learn_stretch(take: &[Heard], step: f64) -> Vec<f64> {
    /// A change of stretch is heard this much later, s.
    const LATE: f64 = 0.05;
    /// Damped `d(trim) / d(ln f0)` step gain (`0.22` overshot alto by ~27% on settled
    /// notes when `r0` started within 2 c of target; `0.17` converges monotonically).
    const STRETCH: f64 = 0.17;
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
