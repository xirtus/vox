//! Convert CHIMERA gestures to position commands for a measured speaker.
//! The speech planner's absolute jaw and tongue coordinates are in a different
//! anatomy. Use its timing, relative landmarks, place, manner and target areas.
//! No legacy waveform, imposed glottal pulse or prerecorded speech.
use crate::{
    controls::{Controls, Key::*},
    tract::{PER_SPEAKER, SECTIONS},
};
use core::f64::consts::LN_2;
use chimera::{
    anatomy::human::{ArticKey as A, BodyMix},
    control::score::{ControlKey as K, Gesture, activation},
    math::{PI, Rng, exp, ln, pow, sin, smoothstep, sqrt},
    phonetics::{
        Plan,
        inventory::{self, Manner},
        vowel_data::VOWELS,
    },
};

/// Vowel targets with a nearby sustained scan. Other vowels use small
/// departures in tongue, jaw and lip coordinates from that scan.
pub fn anchor(ipa: &str) -> Option<usize> {
    Some(match ipa {
        "ə" | "ɝ" | "ɤ" => 0,
        "a" | "ɑ" | "ɑ̠" => 1,
        "e" => 2,
        "i" => 3,
        "o" => 4,
        "u" | "u̠" | "u̝" | "ɯ" => 5,
        "s" | "z" | "ɿ" => 6,
        "ʃ" | "ʒ" | "ʅ" => 7,
        "ɛː" => 8,
        "ø" => 9,
        "y" => 10,
        "l" | "ɫ" | "l̪" => 11,
        "f" | "v" => 12,
        "ç" | "ʝ" => 13,
        "x" | "ɣ" => 14,
        "ɐ" | "ʌ" => 15,
        "ɛ" | "æ" | "æ̞" => 16,
        "ɪ" | "ɨ" => 17,
        "ɔ" | "ɒ" => 18,
        "ʊ" | "ʊ̠" => 19,
        "ʏ" => 20,
        "œ" => 21,
        _ => return None,
    })
}

#[derive(Clone, Copy)]
struct Oral {
    station: usize,
    area: f64,
    manner: Manner,
    anchor: Option<usize>,
    place: &'static str,
}

#[derive(Clone, Copy)]
enum Motion {
    Vowel(&'static str, usize),
    Oral(Oral),
    Other,
}
fn motion(g: &Gesture, body: BodyMix, beat: bool) -> Motion {
    let mut label = g.label_str();
    let t = &g.targets;
    // Release the last oral constriction while taking a marked song
    // breath. Otherwise a line ending in /ʃ/ keeps drawing through a
    // narrow slit for the entire rest. Use the scanned neutral posture.
    if !beat && label == "inhale" && t.get(K::BREATH).is_some_and(|v| v < 0.) {
        return Motion::Vowel("", 0);
    }
    if !beat
        && let Some(v) = VOWELS.iter().find(|v| v.ipa == label)
        && t.has(A::TbX)
    {
        return Motion::Vowel(v.ipa, anchor(v.ipa).unwrap_or(0));
    }
    if g.strength < 10. || !(t.has(A::LipAp) || t.has(A::TtY) || t.has(A::TbY)) {
        return Motion::Other;
    }
    if beat {
        label = if let Some(ap) = t.get(A::LipAp) {
            if label == "m" {
                "m"
            } else if ap < 0. {
                "p"
            } else {
                "f"
            }
        } else if let Some(y) = t.get(A::TtY) {
            if label == "kch" {
                "ʃ"
            } else if y > 9.4 {
                "t"
            } else {
                "s"
            }
        } else if t.get(A::TbY).is_some_and(|v| v > 7.55) {
            "k"
        } else {
            "x"
        };
    }
    let Some(mut d) = inventory::phoneme(label, body) else {
        return Motion::Other;
    };
    // The two halves of an affricate carry the same label. The stop
    // anticipates release, the following frication runs to the segment end.
    if d.manner == Manner::Affricate
        && g.speed.is_some_and(|s| s < 1.8)
        && let Some(release) = d.release.and_then(|s| inventory::phoneme(s, body))
    {
        d = release;
    }
    if d.manner == Manner::Trill && g.release_hold.is_none() {
        return Motion::Other;
    }
    let site = match d.place {
        "bilabial" => 31,
        "labiodental" => 30,
        "dental" => 28,
        "alveolar" => 27,
        "postalveolar" => 25,
        "retroflex" => 24,
        "alveolo-palatal" => 24,
        "palatal" => 22,
        "velar" => 18,
        "uvular" => 14,
        "pharyngeal" => 10,
        "labial-velar" | "labial-palatal" => 30,
        _ => return Motion::Other,
    };
    let area = match d.manner {
        Manner::Fricative => d.area.unwrap_or(0.16) * 100.,
        Manner::Approximant => {
            if site >= 30 {
                35.
            } else {
                46.
            }
        }
        Manner::Lateral => 49.,
        _ => 0.,
    };
    let pose = match d.ipa {
        "j" => Some(3),
        "w" | "ɰ" => Some(5),
        "ɥ" => Some(10),
        "ʂ" | "ʐ" | "ɕ" | "ʑ" => Some(7),
        _ => anchor(d.ipa),
    };
    Motion::Oral(Oral {
        station: site,
        area,
        manner: d.manner,
        anchor: pose,
        place: d.place,
    })
}

#[derive(Default)]
struct Blend {
    sum: f64,
    weight: f64,
}
impl Blend {
    fn add(&mut self, w: f64, target: Option<f64>) {
        if let Some(v) = target {
            self.sum += v * w;
            self.weight += w;
        }
    }
    fn active(&self) -> f64 {
        self.sum / self.weight.max(1.)
    }
    fn pitch(&self) -> Option<f64> {
        (self.weight > 0.03).then(|| self.sum / self.weight)
    }
}

/// A sub-section aperture constraint for unresolved teeth, lips and contact
/// between tongue samples. It only narrows an opening. Overlapping seals can
/// isolate a pocket, including the front/back pair of a click.
#[derive(Clone, Copy, Default)]
pub(crate) struct Limit {
    area: f64,
    weight: f64,
}
#[derive(Default)]
pub(crate) struct Guide {
    limit: [Limit; SECTIONS],
}
impl Guide {
    fn add(&mut self, site: usize, area: f64, amount: f64) {
        for j in site.saturating_sub(2)..=(site + 2).min(SECTIONS - 1) {
            let w = amount * [1., 0.48, 0.10][j.abs_diff(site)];
            if w > self.limit[j].weight || (w == self.limit[j].weight && area < self.limit[j].area)
            {
                self.limit[j] = Limit { area, weight: w };
            }
        }
    }
    pub(crate) fn opening(&self, j: usize, free: f64, base: f64) -> f64 {
        // Do not let a coarse, linearized height field produce extra
        // watertight contacts either side of a planned seal. For small gaps
        // retain a lateral slit (at most 8 mm²) until local contact is
        // resolved by the guide. Distinct planned seals can still coexist.
        let film = (0.08 * base).min(8.);
        let free = if film > 0. && free < 2. * film {
            film + free * free / (4. * film)
        } else {
            free
        };
        let l = self.limit[j];
        free - (free - l.area).max(0.) * l.weight
    }
}

#[derive(Clone, Copy)]
struct Action {
    g: Gesture,
    motion: Motion,
}

pub(crate) struct Performance {
    base: Controls,
    events: Vec<Action>,
    first: usize,
    offset: usize,
    target: usize,
    f0: f64,
    trim: f64,
    /// Vox: unsteadiness of a held note, as two slow random walks (natural log of pitch).
    wander: [f64; 2],
    rng: Rng,
    /// Vox: what each control step wanted, heard and did about it.
    pub(crate) take: Vec<Heard>,
    /// Vox: fold stretch learned in an earlier take, one per control step.
    pub(crate) rehearsed: Vec<f64>,
    pub(crate) guide: Guide,
}

/// Vox: one control step of a performance, for the next take to learn from.
#[derive(Clone, Copy, Debug, Default)]
pub struct Heard {
    /// The pitch in the score, with drift and vibrato, Hz.
    pub wanted: f64,
    /// The pitch of the last cycles, Hz. 0 while there is no clear voice.
    pub heard: f64,
    /// Relative stretch added to the folds.
    pub trim: f64,
}
impl Performance {
    pub(crate) fn new(plan: Plan, params: &Controls, seed: u32) -> Self {
        let beat = plan.segments.first().is_some_and(|s| s.kind == "beat");
        let offset = (params[Scan] as usize / PER_SPEAKER) * PER_SPEAKER;
        let body = if offset == 0 {
            BodyMix::MALE
        } else {
            BodyMix::FEMALE
        };
        let mut base = Controls::default();
        for key in [
            FoldSize,
            FoldStiffness,
            FoldBulk,
            RestDescent,
            PharynxWidth,
            OralWidth,
            NasalWidth,
            PinchRight,
            PinchLeft,
            WallSound,
            WallLocality,
            NeckContact,
            FoldLayers,
            AxialLoss,
            StripDetail,
            JetGlottis,
            JetWake,
            JetMouth,
            ConstrictionLoss,
            JetLoad,
            Asymmetry,
            Support,
            Cycle,
            // Vox: a sung phrase keeps the rest of the chosen body and voice.
            TractScale,
            TractDamping,
            ContactDamping,
            FoldDamping,
            FoldTaper,
            BodyLoad,
            CoverFlow,
            IncisorJet,
            JetClarity,
            ReturnPhase,
            GlottalChink,
            ArticSpeed,
            SupportVariation,
            Epilarynx,
        ] {
            base.set(key, params[key]);
        }
        let mut events = plan
            .gestures
            .into_iter()
            .map(|g| Action {
                motion: motion(&g, body, beat),
                g,
            })
            .collect::<Vec<_>>();
        // A phrase-initial stop can be prepared during silence. Form the
        // seal before building lung pressure, keeping the planned release
        // time. Otherwise a short voiced chirp precedes initial /p t k/.
        if !beat {
            let mut last = -1.;
            for seg in &plan.segments {
                // The melody explicitly schedules the inspiratory gesture.
                // Do not start a full automatic refill halfway through the
                // last word. A breath also counts as a gap for preparing
                // the onset. Gas still only enters through the airway.
                if seg.kind == "breath" {
                    base.set(Cycle, 0.);
                    continue;
                }
                if seg.t0 - last > 0.105 {
                    for e in &mut events {
                        if let Motion::Oral(d) = e.motion
                            && matches!(d.manner, Manner::Stop | Manner::Affricate)
                            && e.g.label_str() == seg.ipa
                            && (e.g.t0 - seg.t0).abs() <= 0.045
                        {
                            e.g.t0 = (e.g.t0 - 0.057).max(last + 0.015);
                            e.g.ramp_in = 0.048;
                        }
                    }
                }
                last = seg.t1;
            }
        }
        events.sort_by(|a, b| (a.g.t0 - a.g.ramp_in).total_cmp(&(b.g.t0 - b.g.ramp_in)));
        let target = events
            .iter()
            .find_map(|e| match e.motion {
                Motion::Vowel(_, at) => Some(at),
                Motion::Oral(d) => d.anchor,
                _ => None,
            })
            .unwrap_or(0);
        Self {
            base,
            events,
            first: 0,
            offset,
            target,
            f0: if offset == 0 { 136. } else { 205. },
            trim: 0.,
            wander: [0.; 2],
            rng: Rng::new(seed ^ 0x51f1),
            take: Vec::new(),
            rehearsed: Vec::new(),
            guide: Guide::default(),
        }
    }

    pub(crate) fn sample(&mut self, time: f64, dt: f64, measured: f64) -> Controls {
        let mut c = self.base.clone();
        self.guide = Guide::default();
        let mut breath = Blend::default();
        let mut opening = Blend::default();
        let mut closure = Blend::default();
        let mut pitch = Blend::default();
        let mut vibrato = Blend::default();
        let mut nasal = Blend::default();
        let mut vowel = ("", 0.);
        let mut pose_weight = 0.;
        let mut tip = 0.;
        let mut back = 0.;
        let mut lip = 0.;
        let mut lift = 0.;
        let mut hollow = 0.;
        while self.first < self.events.len() && self.events[self.first].g.end() < time {
            self.first += 1;
        }
        for Action { g, motion } in &self.events[self.first..] {
            if g.t0 - g.ramp_in > time + 0.075 {
                break;
            }
            let t = &g.targets;
            // Compensate for the different mechanical rise times. The opening
            // and pitch actually reached still depend on pressure and inertia.
            let w = activation(g, time + 0.021);
            let weight = w * g.strength;
            pitch.add(activation(g, time + 0.029) * g.strength, t.get(K::F0));
            vibrato.add(weight, t.get(K::VIBRATO));
            opening.add(activation(g, time + 0.039), t.get(K::ABDUCTION));
            closure.add(w, t.get(K::CLOSURE));
            breath.add(activation(g, time + 0.055), t.get(K::BREATH));
            nasal.add(activation(g, time + 0.030), t.get(A::Velum));
            if g.strength >= 10. {
                if let Some(y) = t.get(A::Larynx) {
                    lift += w * y * 6.;
                }
                if let Some(d) = t.get(A::Dorsum) {
                    hollow += w * d;
                }
            }
            if w <= 0. && activation(g, time + 0.005) <= 0. {
                continue;
            }
            match *motion {
                Motion::Vowel(s, at) => {
                    if w > pose_weight {
                        pose_weight = w;
                        self.target = at;
                    }
                    if w > vowel.1 {
                        vowel = (s, w);
                    }
                }
                Motion::Oral(d) => {
                    if let Some(at) = d.anchor
                        && 1.75 * w > pose_weight
                    {
                        pose_weight = 1.75 * w;
                        self.target = at;
                    }
                    let local = activation(g, time + 0.005);
                    let contact = smoothstep(0., 0.96, local);
                    self.guide.add(d.station, d.area, contact);
                    let close = if d.area == 0. {
                        1.0
                    } else if d.anchor.is_some() {
                        0.12
                    } else {
                        0.42
                    };
                    if d.station >= 30 {
                        if w * close > lip {
                            lip = w * close;
                            // Vox: the scanned woman's open vowels part her lips more
                            // than twice as far as the man's; 10.5 never closed them.
                            let reach = if self.offset > 0 { 22. } else { 10.5 };
                            c.set(LipGap, -reach * lip);
                            c.set(
                                LipRound,
                                if d.manner == Manner::Approximant {
                                    26. * w
                                } else {
                                    9. * lip
                                },
                            );
                        }
                    } else if d.station >= 24 && d.place != "alveolo-palatal" {
                        if w * close > tip {
                            tip = w * close;
                            c.set(TipY, 9. * tip);
                            c.set(TipX, (d.station as f64 - 26.) * 2.5 * w);
                            if d.manner == Manner::Fricative {
                                c.set(Groove, 1.15 * w);
                            }
                        }
                    } else if w * close > back {
                        back = w * close;
                        c.set(
                            TongueX,
                            ((d.station as f64 - 18.) * 1.1).clamp(-6., 6.) * back,
                        );
                        c.set(TongueY, 6.3 * back);
                        if d.station < 16 {
                            c.set(RootX, -7. * back);
                        }
                    }
                }
                Motion::Other => {}
            }
        }
        // Use the silent interval between phrases to move toward the
        // upcoming oral configuration. Abruptly collapsing the long /u/
        // passage under pressure sounds like a second consonant.
        if pose_weight == 0.
            && breath.active().abs() < 0.02
            && let Some(next) = self.events[self.first..]
                .iter()
                .take_while(|a| a.g.t0 - a.g.ramp_in < time + 0.25)
                .filter(|a| a.g.t0 > time)
                .find_map(|a| match a.motion {
                    Motion::Vowel(_, at) => Some(at),
                    Motion::Oral(d) => d.anchor,
                    Motion::Other => None,
                })
        {
            self.target = next;
        }
        c.set(Scan, (self.offset + self.target) as f64);
        c.set(Jaw, -1.7 * lip.max(tip).max(back) + 6. * hollow);
        c.set(Larynx, lift);
        c.set(Velum, nasal.active() * 100.);
        c.set(TongueY, c[TongueY] - 7. * hollow);
        let (symbol, w) = vowel;
        if w > 0. {
            let b = w * (1. - back);
            let u = w * (1. - tip);
            let l = w * (1. - lip);
            match symbol {
                "ɑ" | "ɑ̠" => {
                    c.set(RootX, if symbol == "ɑ" { -2.3 * b } else { -3.8 * b });
                    c.set(TongueX, -2. * b);
                }
                "ɒ" => {
                    c.set(Jaw, c[Jaw] + 6. * l);
                    c.set(TongueY, -5. * b);
                }
                "æ" | "æ̞" => {
                    c.set(Jaw, c[Jaw] + if symbol == "æ" { 5. * l } else { 8. * l });
                    c.set(TongueY, -4. * b);
                    c.set(TongueX, 2.2 * b);
                }
                "ʌ" => {
                    c.set(TongueX, -3. * b);
                    c.set(TongueY, 2. * b);
                }
                "ɐ" => c.set(TongueX, 2.5 * b),
                "ɝ" => {
                    c.set(TipX, -7. * u);
                    c.set(TipY, 8.5 * u);
                    c.set(RootX, -2. * b);
                    c.set(Protrude, 2. * l);
                }
                "ɯ" | "ɤ" => {
                    c.set(LipRound, -38. * l);
                    c.set(Protrude, -3. * l);
                    c.set(LipGap, c[LipGap] + 3. * l);
                    c.set(TongueX, -3. * b);
                }
                "u̠" | "ʊ̠" => c.set(TongueX, -3. * b),
                "u̝" => {
                    c.set(TongueY, 2.8 * b);
                    c.set(LipRound, 18. * l);
                }
                "ɨ" => {
                    c.set(TongueX, -6. * b);
                    c.set(TongueY, 2.8 * b);
                }
                "ʅ" | "ɿ" => {
                    c.set(TipY, -2. * u);
                    c.set(Groove, 2. * u);
                }
                _ => {}
            }
        }
        let air = breath.active();
        let abduction = opening.active();
        let shut = closure.active();
        let support = self.base[Support];
        c.set(Inhale, f64::from(air < -0.05));
        c.set(Support, air * support);
        if let Some(hz) = pitch.pitch() {
            self.f0 = hz;
        }
        let hz = self.f0 * pow(2., vibrato.active() * sin(2. * PI * 5.45 * time) / 1200.);
        // Vox: singers never hold a pitch exactly. A slow drift and a faster tremor,
        // both first-order noise, stay within a few cents.
        for (x, (tau, cents)) in self.wander.iter_mut().zip([(0.55, 6.), (0.045, 4.)]) {
            let k = exp(-dt / tau);
            *x = *x * k + sqrt(1. - k * k) * cents * (LN_2 / 1200.) * self.rng.gauss();
        }
        let hz = hz * exp(self.wander[0] + self.wander[1]);
        let reference = 2350. / self.base[FoldSize] * sqrt(self.base.fraction(FoldStiffness));
        let ratio = hz / reference;
        let layered = self.base[FoldLayers] > 0.;
        let (length, thickness, gap) = if layered {
            // The 3-cover model recruits tissue with strain. Invert the
            // approximate log slope measured on sustained /a/ at 8 cm H2O.
            // This sets longitudinal stretch only. The oscillation can fail,
            // bifurcate or drift away from the requested musical interval.
            let x = ln(ratio.clamp(0.5, 5.));
            (14.14 + x * (3.57 - 0.39 * x), 3.3, 0.10)
        } else {
            // Standard strip stiffness varies as stretch^4.
            let thin = smoothstep(1.35, 2.12, ratio);
            let thickness = 3. - 0.95 * thin;
            (
                15. * sqrt(ratio * sqrt(thickness / 3.)),
                thickness,
                0.21 - 0.14 * smoothstep(1.15, 1.48, ratio),
            )
        };
        c.set(Thickness, thickness);
        // A slow, limited correction based on *measured* cycles improves
        // intonation without exciting silent or abducted folds.
        let voiced = measured > 60.
            && abduction < 0.07
            && shut < 0.1
            && air > 0.5
            && pitch.weight > 0.1;
        let err = if voiced {
            (hz / measured - 1.).clamp(-0.12, 0.12)
        } else {
            0.
        };
        // Vox: hold the note by ear. The upstream correction leaks, so it stays flat or
        // sharp by up to a semitone and more on high notes. Keep correcting instead,
        // slowly enough to leave the vibrato alone.
        let gain = if layered { 0.85 } else { 0.5 };
        self.trim = (self.trim + dt * gain * err / 0.25).clamp(-0.12, 0.16);
        // Correcting by ear is late at every change of note and overshoots. A singer
        // who has rehearsed knows the stretch beforehand.
        if let Some(&t) = self.rehearsed.get(self.take.len()) {
            self.trim = t;
        }
        self.take.push(Heard { wanted: hz, heard: if voiced { measured } else { 0. }, trim: self.trim });
        c.set(FoldLength, length * (1. + self.trim));
        let quiet = if air.abs() < 0.02 { 0.55 } else { 0. };
        // The planner's normalized abduction is not a gap in mm. A modest
        // opening of both the posterior and membranous parts is sufficient.
        let apart = abduction * 1.9 + 2.2 * (abduction - 0.1).max(0.);
        c.set(FoldGap, (gap + apart + quiet) * (1. - shut) - 0.6 * shut);
        c.set(RearGap, (gap + apart * 1.3 + quiet) * (1. - shut));
        c
    }
}
