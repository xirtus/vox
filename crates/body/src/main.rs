//! `vox-sing`: the same melody, sung by either Vox engine.
use moan_vox::{pronounce::arpabet_token_to_phonemes, PhonemeEvent, PmsInstrument, VocalSynth, VocalVoiceKind};
use std::{path::Path, process::ExitCode, time::Instant};
use vox_body::{
    mouth::{Mouth, VisemeFrame},
    score::{self, is_vowel, Note},
    sing::{self, LEAD_IN, RATE},
};

const USAGE: &str = "vox-sing: sing a melody with a simulated body

  vox-sing voices
  vox-sing body <voice> <score.txt | \"notes\"> <out.wav> [--bpm N] [--seed N] [--set Name=value]... [--vibrato cents] [--rehearse takes] [--mouth out.csv] [--visemes out.csv] [--sounds out.csv]
  vox-sing tube <voice> <score.txt | \"notes\"> <out.wav> [--bpm N]

`body` is the simulated body; `tube` is Vox's lighter engine, for comparison.
`--mouth` writes how the lips and tongue moved, 60 times a second, for a face to follow.
`--visemes` writes Ursula/Foreplay-compatible 0..=14 viseme rows, 60 times a second.
`--sounds` writes Foreplay FP_VOICES `sound,start_s,end_s` ARPAbet rows.
A note is `PHONES midi beats`, and notes are separated by `;`:
  \"AH0 62 1; M EY1 67 2; Z IH0 71 .5; - 67 .5\"";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let [engine, voice, notes, out, rest @ ..] = args.as_slice() else {
        if args == ["voices"] {
            for b in sing::BODIES {
                println!("body  {:<12} {}", b.name, b.about);
            }
            for (k, name) in VocalVoiceKind::ALL.iter().zip(VocalVoiceKind::NAMES) {
                println!("tube  {:<12} {name}", *k as usize);
            }
            return Ok(());
        }
        return Err(USAGE.into());
    };
    let text = if Path::new(notes).is_file() {
        std::fs::read_to_string(notes).map_err(|e| format!("{notes}: {e}"))?
    } else {
        notes.to_string()
    };
    let notes = score::parse(&text)?;
    let (mut bpm, mut seed, mut set, mut mouth_file, mut visemes_file, mut sounds_file, mut vibrato, mut rehearsals) =
        (90.0, 1, Vec::new(), None, None, None, None, sing::REHEARSALS);
    for pair in rest.chunks(2) {
        let [flag, value] = pair else { return Err(format!("{} needs a value", pair[0])) };
        let number = |v: &str| v.parse::<f64>().map_err(|_| format!("{flag}: {v} is not a number"));
        match *flag {
            "--bpm" => bpm = number(value)?.clamp(20., 300.),
            "--seed" => seed = number(value)? as u32,
            "--rehearse" => rehearsals = number(value)?.clamp(0., 20.) as usize,
            "--vibrato" => vibrato = Some(number(value)?.clamp(0., 100.)),
            "--mouth" => mouth_file = Some(*value),
            "--visemes" => visemes_file = Some(*value),
            "--sounds" => sounds_file = Some(*value),
            "--set" => {
                let (name, x) = value.split_once('=').ok_or("--set needs Name=value")?;
                set.push((sing::setting(name).ok_or(format!("unknown setting {name}"))?, number(x)?));
            }
            _ => return Err(format!("unknown option {flag}\n\n{USAGE}")),
        }
    }
    let clock = Instant::now();
    let mut audio = match *engine {
        "body" => {
            let mut b = *sing::body(voice).ok_or(format!("unknown voice {voice}; try `vox-sing voices`"))?;
            b.vibrato = vibrato.unwrap_or(b.vibrato);
            let mut c = b.controls();
            for (i, x) in set {
                c.set_index(i, x);
            }
            let (audio, mouths, visemes, sounds_csv) = b.perform_all(&notes, bpm, c, seed, 60., rehearsals);
            if let Some(file) = mouth_file {
                let rows = std::iter::once(Mouth::COLUMNS.to_string()).chain(mouths.iter().map(Mouth::row));
                std::fs::write(file, rows.collect::<Vec<_>>().join("\n") + "\n").map_err(|e| format!("{file}: {e}"))?;
            }
            if let Some(file) = visemes_file {
                let rows = std::iter::once(VisemeFrame::COLUMNS.to_string()).chain(visemes.iter().map(VisemeFrame::row));
                std::fs::write(file, rows.collect::<Vec<_>>().join("\n") + "\n").map_err(|e| format!("{file}: {e}"))?;
            }
            if let Some(file) = sounds_file {
                std::fs::write(file, sounds_csv).map_err(|e| format!("{file}: {e}"))?;
            }
            audio
        }
        "tube" => {
            let kind = voice
                .parse::<usize>()
                .ok()
                .and_then(|i| VocalVoiceKind::ALL.get(i))
                .ok_or(format!("unknown voice {voice}; try `vox-sing voices`"))?;
            tube(*kind, &notes, bpm)
        }
        _ => return Err(USAGE.into()),
    };
    let peak = audio.iter().fold(0f32, |m, x| m.max(x.abs()));
    if peak <= 0. || !peak.is_finite() {
        return Err("the voice made no sound".into());
    }
    audio.iter_mut().for_each(|x| *x *= 0.8 / peak);
    moan_vox::wav::write_wav_mono_f32(Path::new(out), RATE as u32, &audio)?;
    let (made, took) = (audio.len() as f64 / RATE, clock.elapsed().as_secs_f64());
    println!("{out}: {made:.1} s sung in {took:.1} s");
    Ok(())
}

/// Sing the score with the lighter engine. Consonants come before the beat, as in `body`.
fn tube(kind: VocalVoiceKind, notes: &[Note], bpm: f64) -> Vec<f32> {
    const CONSONANT: f64 = 0.075;
    let beat = 60. / bpm;
    let split = |n: &Note| {
        let v = n.phones.iter().position(|p| is_vowel(p)).unwrap_or(0);
        (v as f64 * CONSONANT, (n.phones.len().saturating_sub(v + 1)) as f64 * CONSONANT)
    };
    let mut start = LEAD_IN;
    let mut starts = Vec::new();
    for n in notes {
        starts.push(start - split(n).0);
        start += n.beats * beat;
    }
    let total = ((start + 0.5) * RATE) as usize;
    let mut s = VocalSynth::new(kind, RATE, 2026);
    // Above 0.35 the notes are joined, one voice throughout.
    s.set_control("portamento", 0.4);
    let (mut l, mut r) = (vec![0f32; total], vec![0f32; total]);
    let mut pos = 0;
    let mut play = |s: &mut VocalSynth, to: usize| {
        while pos < to {
            let end = (pos + 256).min(to);
            s.render(&mut l[pos..end], &mut r[pos..end]);
            pos = end;
        }
    };
    for (i, n) in notes.iter().enumerate() {
        play(&mut s, (starts[i] * RATE) as usize);
        let end = starts.get(i + 1).copied().unwrap_or(start);
        s.note_on(n.midi.round() as u8, 106);
        if !n.phones.is_empty() {
            // A held syllable's last sounds wait for the end of the notes it is held over.
            let held = notes[i + 1..].iter().take_while(|n| n.phones.is_empty()).count();
            let last = starts.get(i + held + 1).copied().unwrap_or(start);
            let (before, after) = split(n);
            let vowel = (last.max(end) - starts[i] - before - after).max(0.05);
            let mut first = true;
            for p in &n.phones {
                let parts = arpabet_token_to_phonemes(p);
                for (k, &phoneme) in parts.iter().enumerate() {
                    let duration_s = match (is_vowel(p), parts.len(), k) {
                        (true, 1, _) => vowel,
                        (true, _, 0) => vowel * 0.75,
                        (true, ..) => vowel * 0.25,
                        _ => CONSONANT / parts.len() as f64,
                    };
                    if std::mem::take(&mut first) {
                        s.set_phoneme_for(phoneme, duration_s);
                    } else {
                        s.queue_phoneme(PhonemeEvent { phoneme, duration_s, strength: 0.9 });
                    }
                }
            }
        }
    }
    play(&mut s, (start * RATE) as usize);
    s.note_off(notes[notes.len() - 1].midi.round() as u8);
    play(&mut s, total);
    l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)).collect()
}
