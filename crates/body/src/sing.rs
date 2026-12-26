use crate::{mouth::Mouth, score::Note};
use chimera::{
    anatomy::human::BodyMix,
    control::score::{ControlKey, Gesture, Targets},
    math::smoothstep,
    phonetics::{
        english::arpabet_to_segments,
        sing::{plan_song, SongOptions, SungNote},
        syllables::syllabify_segments,
        Plan, Syllable,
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

    /// Sing the notes, after some takes to learn them, and note the shape of the
    /// mouth `fps` times a second.
    pub fn perform(&self, notes: &[Note], bpm: f64, controls: Controls, seed: u32, fps: f64, rehearsals: usize) -> (Vec<f32>, Vec<Mouth>) {
        let plan = self.plan(notes, bpm);
        let first = plan.segments.first().map_or(0., |s| s.t0);
        let last = plan.segments.last().map_or(0., |s| s.t1);
        let mut stretch = Vec::new();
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
        let mut from = 0;
        while from < audio.len() {
            let to = (((mouths.len() + 1) as f64 / fps * RATE) as usize).clamp(from + 1, audio.len());
            voice.render(&mut audio[from..to]);
            // The middle of the frame, near enough.
            let at = 0.5 * (from + to) as f64 / RATE;
            let busy = smoothstep(first - 0.45, first - 0.15, at) * (1. - smoothstep(last, last + 0.35, at));
            mouths.push(Mouth::of(&voice, at, busy));
            from = to;
        }
        (audio, mouths)
    }
}

/// Takes sung to learn how far the folds must stretch for each note. The pitch is
/// off by 66 cents on average before the first and by 7 after the fourth.
pub const REHEARSALS: usize = 4;

/// The stretch for the next take: that of the last one, corrected where it was off.
fn learn(take: &[Heard], step: f64) -> Vec<f64> {
    /// A change of stretch is heard this much later, s.
    const LATE: f64 = 0.05;
    /// Relative stretch for a pitch higher by a factor of e.
    const STRETCH: f64 = 0.25;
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
