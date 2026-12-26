use crate::{mouth::Mouth, score::Note};
use chimera::{
    anatomy::human::BodyMix,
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
    tract::PER_SPEAKER,
    Solver, Voice,
};

pub const RATE: f64 = 48_000.0;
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

pub const BODIES: &[Body] = &[
    Body { name: "alto", about: "Woman, middle voice", woman: true, settings: &[(FoldSize, 12.5), (ReturnPhase, 60.), (GlottalChink, 30.), (TractScale, 85.), (JetMouth, 170.)], vibrato: 25. },
    Body { name: "tenor", about: "Man, high voice", woman: false, settings: &[(FoldSize, 13.), (ReturnPhase, 30.), (GlottalChink, 8.), (TractScale, 92.), (JetMouth, 70.)], vibrato: 25. },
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
        for k in [StripDetail, JetGlottis, JetMouth, ConstrictionLoss] {
            c.set(k, 100.);
        }
        for (k, x) in [(TractDamping, 4.), (JetClarity, 150.), (ArticSpeed, 180.), (ContactDamping, 50.)] {
            c.set(k, x);
        }
        for &(k, x) in self.settings {
            c.set(k, x);
        }
        c
    }

    pub fn plan(&self, notes: &[Note], bpm: f64) -> Plan {
        let mut sung: Vec<SungNote> = Vec::with_capacity(notes.len());
        for n in notes {
            let syl = if n.phones.is_empty() {
                Syllable { melisma: Some(true), ..sung.last().map(|s| s.syl.clone()).unwrap_or_default() }
            } else {
                let mut parts = syllabify_segments(&arpabet_to_segments(&n.phones.join(" ")));
                let p = parts.remove(0);
                Syllable { onset: p.onset, nucleus: p.nucleus, coda: p.coda, ..Default::default() }
            };
            sung.push(SungNote { midi: n.midi, beats: n.beats, syl: Syllable { phrase_end: n.breath, ..syl } });
        }
        if let Some(last) = sung.last_mut() {
            last.syl.phrase_end = true;
        }
        let body = if self.woman { BodyMix::FEMALE } else { BodyMix::MALE };
        plan_song(&sung, &SongOptions { body, bpm, t0: LEAD_IN, vibrato: self.vibrato })
    }

    /// A singer ready to perform a plan, and how long that takes in seconds.
    pub fn sing(&self, plan: Plan, controls: Controls, seed: u32) -> (Voice, f64) {
        let end = plan.end + 0.4;
        let mut voice = Voice::with_unit_seed(RATE, Solver::Spatial, controls, seed);
        assert!(voice.perform(plan), "a parsed score always has sounds");
        (voice, end)
    }

    /// Sing the notes, and note the shape of the mouth `fps` times a second.
    pub fn perform(&self, notes: &[Note], bpm: f64, controls: Controls, seed: u32, fps: f64) -> (Vec<f32>, Vec<Mouth>) {
        let plan = self.plan(notes, bpm);
        let first = plan.segments.first().map_or(0., |s| s.t0);
        let last = plan.segments.last().map_or(0., |s| s.t1);
        let (mut voice, seconds) = self.sing(plan, controls, seed);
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
