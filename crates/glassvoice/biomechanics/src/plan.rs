//! The original instrument owns pronunciation, rhythm, coarticulation and
//! note timing. This adapter runs before synthesis. No planning on audio ticks.
use chimera::{
    anatomy::human::BodyMix,
    control::beat_player::BeatPlayer,
    phonetics::{
        Intonation, Plan, PlannedSegment, Segment, beatbox,
        english::{EnglishG2P, Phrase},
        finnish, inventory, ipa,
        mandarin::MandarinLexicon,
        planner::{self, PhraseInput, PlanOptions},
        sing::{self, SongOptions, SungNote},
        songs,
        syllables::{self, Lang},
        turkish, vowel_data,
    },
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Default)]
pub struct Planner {
    pub english: EnglishG2P,
    pub mandarin: MandarinLexicon,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum Request {
    Catalog,
    Resonance {
        index: usize,
        area: Vec<f64>,
        length: f64,
        aperture: f64,
        #[serde(default)]
        model: crate::resonance::Model,
        weights: Option<Vec<f64>>,
        strips: Option<Vec<f64>>,
        #[serde(default)]
        locality: f64,
        nose: Option<[f64; 3]>,
        rate: Option<f64>,
        probe: Option<f64>,
    },
    Dictionary {
        language: String,
        text: String,
    },
    Phone {
        ipa: String,
        speaker: u8,
    },
    Speak {
        text: String,
        language: String,
        speaker: u8,
        rate: f64,
    },
    Syllables {
        text: String,
        language: Lang,
    },
    Sing {
        notes: Vec<SungNote>,
        speaker: u8,
        bpm: f64,
        vibrato: f64,
    },
    Beat {
        text: String,
        speaker: u8,
        bpm: f64,
        swing: f64,
    },
}

fn body(speaker: u8) -> BodyMix {
    if speaker == 2 {
        BodyMix::FEMALE
    } else {
        BodyMix::MALE
    }
}

fn options(speaker: u8) -> PlanOptions {
    PlanOptions {
        body: body(speaker),
        t0: 0.14,
        f0: Some(if speaker == 2 { 205. } else { 136. }),
        ..PlanOptions::default()
    }
}

/// Give consonants audible transitions on either side, including a pressure
/// build-up before a stop. Keep the segment whole (even for multi-codepoint IPA).
pub fn phone(ipa: &str, speaker: u8) -> Plan {
    let mut o = options(speaker);
    o.intonation = Some(Intonation::Flat);
    let timed = |ipa: &str, dur: f64| Segment {
        dur: Some(dur),
        ..Segment::new(ipa)
    };
    if planner::is_vowel(ipa, o.body) {
        planner::plan_utterance(&[timed(ipa, 0.78)], &o)
    } else if let Some(c) = inventory::phoneme(ipa, o.body) {
        let dur = (c.dur * 1.65).min(0.22);
        planner::plan_utterance(&[timed("a", 0.275), timed(ipa, dur), timed("a", 0.33)], &o)
    } else {
        Plan::default()
    }
}

pub fn beat(text: &str, speaker: u8, bpm: f64, swing: f64) -> Plan {
    let steps = beatbox::parse_beat(text);
    let mut player = BeatPlayer::new();
    player.body = body(speaker);
    player.set_tempo(bpm, swing);
    let step = player.step_dur();
    let hit = |i: usize| 0.24 + step * (i as f64 + (i % 2) as f64 * player.swing * 0.5);
    let mut plan = Plan {
        end: hit(steps.len()),
        ..Plan::default()
    };
    for (i, item) in steps.iter().enumerate() {
        let Some(cell) = item else { continue };
        let t0 = hit(i);
        let t1 = hit(i + 1);
        player.gestures(cell, t0, t1 - t0, &mut plan.gestures);
        plan.segments.push(PlannedSegment {
            ipa: cell.id.as_str().to_owned(),
            t0,
            t1,
            kind: "beat".into(),
            stress: None,
        });
    }
    plan
}

impl Planner {
    pub fn speak(&self, text: &str, language: &str, speaker: u8, rate: f64) -> Plan {
        let mut o = options(speaker);
        o.english_speech = matches!(language, "en" | "ipa");
        o.rate = Some(rate.clamp(0.35, 1.8));
        let phrases = match language {
            "ipa" => text
                .split(['|', '.', '?', '!'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| Phrase {
                    segments: ipa::tokenize_ipa(s),
                    intonation: Intonation::Statement,
                    pause: 0.3,
                    words: vec![],
                })
                .collect(),
            "tr" => turkish::to_phrases(text),
            "fi" => finnish::to_phrases(text),
            _ => self.english.to_phrases(text),
        };
        let input = phrases
            .into_iter()
            .filter(|p| !p.segments.is_empty())
            .map(|p| PhraseInput {
                segments: p.segments,
                intonation: Some(p.intonation),
                pause: Some(p.pause),
            })
            .collect::<Vec<_>>();
        planner::plan_phrases(&input, &o)
    }

    fn answer(&mut self, req: Request) -> Value {
        let mut warnings = Vec::new();
        let plan = match req {
            Request::Resonance {
                index,
                area,
                length,
                aperture,
                model,
                weights,
                strips,
                locality,
                nose,
                rate,
                probe,
            } => {
                let fs = rate.unwrap_or(96000.);
                if !(88000.0..=384000.0).contains(&fs)
                    || !(0.0..=1.0).contains(&locality)
                    || !(0.0..=1000.0).contains(&aperture)
                    || area.iter().any(|a| !(0.0..=10000.).contains(a))
                    || index >= crate::tract::N_SCAN
                    || area.len() != crate::tract::SECTIONS
                    || !(60.0..300.).contains(&length)
                {
                    return json!({"error":"Invalid tract geometry"});
                }
                let mut shape = crate::tract::Shape::new(index);
                if let Some(weights) = weights.as_deref() {
                    let Some(fossae) = crate::fossae::Fossae::blend(weights) else {
                        return json!({"error":"Invalid posture blend"});
                    };
                    if model.uses_spatial_pose() {
                        // The live aperture fractions are relative to the
                        // registered resting wall at this exact instant.
                        let mut total = 0.;
                        for (i, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.) {
                            if i / crate::tract::PER_SPEAKER != shape.subject {
                                return json!({"error":"Cannot blend different speakers"});
                            }
                            total += w;
                            shape.approach(i, w / total);
                        }
                    }
                    shape.fossae = fossae;
                }
                shape.wall_locality = locality;
                if let Some(data) = strips {
                    if !model.uses_spatial_pose()
                        || data.len() != 1 + crate::tract::SECTIONS * 6
                        || !(0.0..=1.).contains(&data[0])
                    {
                        return json!({"error":"Invalid transverse geometry"});
                    }
                    shape.detail = data[0];
                    for (j, row) in data[1..].chunks_exact(6).enumerate() {
                        if !(0.001..=20.).contains(&row[0])
                            || row[1..].iter().any(|v| !(0.0..=1.).contains(v))
                            || (row[1..].iter().sum::<f64>() - 1.).abs() > 1e-4
                        {
                            return json!({"error":"Invalid strip fractions"});
                        }
                        shape.span[j] = row[0];
                        shape.opening[j].copy_from_slice(&row[1..]);
                    }
                }
                if let Some([width, right, left]) = nose {
                    // Single precision poses may round 120% slightly upwards.
                    if !(0.799999..=1.200001).contains(&width)
                        || !(0.0..=1.).contains(&right)
                        || !(0.0..=1.).contains(&left)
                    {
                        return json!({"error":"Invalid nasal geometry"});
                    }
                    shape.nasal_width = width.clamp(0.8, 1.2);
                    shape.pinch = [right, left];
                }
                shape.area.copy_from_slice(&area);
                shape.length = length;
                let peaks = |hz: &[f64], levels: &[f64]| {
                    chimera::airway::frequency::find_peaks(hz, levels, 80.)
                        .into_iter()
                        .take(4)
                        .map(|p| p.freq.round())
                        .collect::<Vec<_>>()
                };
                if let Some(pitch) = probe {
                    if !matches!(model, crate::resonance::Model::Branched)
                        || !(50.0..=700.0).contains(&pitch)
                    {
                        return json!({"error":"Invalid source for the branched tract"});
                    }
                    let (hz, actual, harmonics) = crate::airway::probe(&shape, aperture, fs, pitch);
                    return json!({"hz":hz,"actual":actual,"peaks":peaks(&hz,&actual),"harmonics":harmonics});
                }
                let (hz, actual, sealed) = crate::resonance::evaluate(
                    model,
                    index,
                    &shape,
                    aperture,
                    fs,
                    weights.as_deref(),
                );
                return json!({"hz":hz,"actual":actual,"sealed":sealed,"peaks":peaks(&hz,&actual),"oral":peaks(&hz,&sealed)});
            }
            Request::Catalog => {
                return json!({
                    "vowels":vowel_data::VOWELS,
                    "consonants":inventory::consonants(),
                    "songs":songs::DEMO_SONGS,
                    "beats":beatbox::BEAT_SOUNDS,
                    "presets":beatbox::BEAT_PRESETS,
                });
            }
            Request::Dictionary { language, text } => {
                match language.as_str() {
                    "en" => self.english.load_dict(&text),
                    "zh" => self.mandarin.load(&text),
                    _ => return json!({"error":"Unknown dictionary"}),
                }
                return json!({"loaded":true});
            }
            Request::Syllables { text, language } => {
                return json!(syllables::lyrics_in(
                    &text,
                    &self.english,
                    &self.mandarin,
                    language
                ));
            }
            Request::Phone { ipa, speaker } => phone(&ipa, speaker),
            Request::Speak {
                text,
                language,
                speaker,
                rate,
            } => {
                if language == "ipa" {
                    warnings = ipa::skipped_ipa(&text).warnings();
                }
                self.speak(&text, &language, speaker, rate)
            }
            Request::Sing {
                notes,
                speaker,
                bpm,
                vibrato,
            } => sing::plan_song(
                &notes,
                &SongOptions {
                    body: body(speaker),
                    bpm: bpm.clamp(40., 240.),
                    t0: 0.32,
                    vibrato: vibrato.clamp(0., 100.),
                },
            ),
            Request::Beat {
                text,
                speaker,
                bpm,
                swing,
            } => beat(&text, speaker, bpm, swing),
        };
        if plan.segments.is_empty() || plan.gestures.is_empty() {
            return json!({"error":"No playable sounds found. Check the input or choose another example."});
        }
        json!({"plan":plan,"warnings":warnings})
    }

    pub fn query(&mut self, input: &[u8]) -> Vec<u8> {
        let out = match serde_json::from_slice(input) {
            Ok(req) => self.answer(req),
            Err(e) => json!({"error": e.to_string()}),
        };
        serde_json::to_vec(&out).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_bounded_source_frequency_can_drive_the_filter_comparison() {
        let mut p = Planner::default();
        let pose = crate::tract::Shape::new(1);
        let request = |pitch| Request::Resonance {
            index: 1,
            area: pose.area.to_vec(),
            length: pose.length,
            aperture: 14.,
            model: crate::resonance::Model::Branched,
            weights: None,
            strips: None,
            locality: 0.,
            nose: None,
            rate: None,
            probe: Some(pitch),
        };
        for f in [0., 49., 701., f64::NAN] {
            assert!(p.answer(request(f))["error"].is_string());
        }
        let v = p.answer(request(120.));
        assert_eq!(v["harmonics"].as_array().unwrap().len(), 50);
        assert_eq!(v["actual"].as_array().unwrap().len(), 601);
        assert!(v["peaks"].as_array().unwrap().len() >= 3);
    }

    #[test]
    fn planner_round_trips_all_pads() {
        let mut p = Planner::default();
        let catalog = p.answer(Request::Catalog);
        for kind in ["vowels", "consonants"] {
            for row in catalog[kind].as_array().unwrap() {
                let label = row["ipa"].as_str().unwrap();
                for s in [1, 2] {
                    let bytes = p.query(
                        &serde_json::to_vec(&json!({"kind":"phone","ipa":label,"speaker":s}))
                            .unwrap(),
                    );
                    let mut v: Value = serde_json::from_slice(&bytes).unwrap();
                    let plan: Plan = serde_json::from_value(v["plan"].take()).unwrap();
                    assert!(plan.segments.iter().any(|g| g.ipa == label), "{label} {s}");
                    assert!(
                        plan.gestures.iter().any(|g| g.label_str() == label),
                        "{label} {s}"
                    );
                }
            }
        }
    }
}
