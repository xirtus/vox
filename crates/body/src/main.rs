//! `vox-sing`: the same melody, sung by either Vox engine.
use moan_vox::{pronounce::arpabet_token_to_phonemes, PhonemeEvent, PmsInstrument, VocalSynth, VocalVoiceKind};
use std::{path::Path, process::ExitCode, time::Instant};
use vox_body::{
    cast::CastCatalog,
    health::VoiceHealth,
    morph::{morph_controls, MorphSpec},
    mouth::{Mouth, VisemeFrame},
    score::{self, is_vowel, Note},
    sing::{self, LEAD_IN, RATE},
    stream::BodyStreamer,
};

const USAGE: &str = "vox-sing: sing a melody with a simulated body

  vox-sing voices
  vox-sing body <voice> <score.txt | \"notes\"> <out.wav> [--bpm N] [--seed N] [--set Name=value]... [--vibrato cents] [--rehearse takes] [--mouth out.csv] [--visemes out.csv] [--sounds out.csv]
  vox-sing morph <0.0..=1.0 | seed:N> <score.txt | \"notes\"> <out.wav> [--tract N] [--bright N] [--breath N] [--bpm N] [--seed N]
  vox-sing cast <catalog.csv> <id> <score.txt | \"notes\"> <out.wav> [--bpm N] [--seed N] [--rehearse takes]
  vox-sing stream <voice> <score.txt | \"notes\"> <out.voxs1> [--bpm N] [--seed N] [--rehearse takes]
  vox-sing choir <\"voice:notes|voice:notes|...\"> <out.wav> [--bpm N] [--seed N] [--rehearse takes]
  vox-sing health <voice> <score.txt | \"notes\"> [--bpm N] [--seed N] [--rehearse takes]
  vox-sing tube <voice> <score.txt | \"notes\"> <out.wav> [--bpm N]

`body` is the simulated body; `tube` is Vox's lighter engine, for comparison.
`--mouth` writes how the lips and tongue moved, 60 times a second, for a face to follow.
`--visemes` writes Ursula/Foreplay-compatible 0..=14 viseme rows, 60 times a second.
`--sounds` writes Foreplay FP_VOICES `sound,start_s,end_s` ARPAbet rows.
`stream` emits 20 ms (960-sample) `VOXS1` chunks with inline 0..=14 visemes.
`choir` renders multiple voices in parallel with equal-power stereo panning.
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
    if args == ["voices"] {
        for b in sing::BODIES {
            println!("body  {:<12} {}", b.name, b.about);
        }
        for (k, name) in VocalVoiceKind::ALL.iter().zip(VocalVoiceKind::NAMES) {
            println!("tube  {:<12} {name}", *k as usize);
        }
        return Ok(());
    }
    if let ["cast", catalog_path, id, notes, out, rest @ ..] = args.as_slice() {
        return run_cast(catalog_path, id, notes, out, rest);
    }
    if let ["choir", spec, out, rest @ ..] = args.as_slice() {
        return run_choir(spec, out, rest);
    }
    if let ["health", voice, notes, rest @ ..] = args.as_slice() {
        return run_health(voice, notes, rest);
    }
    let [engine, voice, notes, out, rest @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    if *engine == "stream" {
        return run_stream(voice, notes, out, rest);
    }
    if *engine == "morph" {
        return run_morph(voice, notes, out, rest);
    }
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

fn parse_common_flags(rest: &[&str]) -> Result<(f64, u32, usize), String> {
    let (mut bpm, mut seed, mut rehearsals) = (90.0, 1u32, sing::REHEARSALS);
    for pair in rest.chunks(2) {
        let [flag, value] = pair else { return Err(format!("{} needs a value", pair[0])) };
        let number = |v: &str| v.parse::<f64>().map_err(|_| format!("{flag}: {v} is not a number"));
        match *flag {
            "--bpm" => bpm = number(value)?.clamp(20., 300.),
            "--seed" => seed = number(value)? as u32,
            "--rehearse" => rehearsals = number(value)?.clamp(0., 20.) as usize,
            _ => return Err(format!("unknown option {flag}\n\n{USAGE}")),
        }
    }
    Ok((bpm, seed, rehearsals))
}

fn read_score_arg(arg: &str) -> Result<Vec<Note>, String> {
    let text = if Path::new(arg).is_file() {
        std::fs::read_to_string(arg).map_err(|e| format!("{arg}: {e}"))?
    } else {
        arg.to_string()
    };
    score::parse(&text)
}

fn run_stream(voice: &str, notes_arg: &str, out: &str, rest: &[&str]) -> Result<(), String> {
    let (bpm, seed, rehearsals) = parse_common_flags(rest)?;
    let notes = read_score_arg(notes_arg)?;
    let b = sing::body(voice).ok_or(format!("unknown voice {voice}; try `vox-sing voices`"))?;
    let t0 = Instant::now();
    let mut streamer = BodyStreamer::new(b, &notes, bpm, b.controls(), seed, rehearsals);
    let mut bytes = Vec::new();
    let mut frame_ms = Vec::new();
    let mut total_samples = 0usize;
    let mut total_visemes = 0usize;
    let mut ttfa_ms = None;
    loop {
        let ft = Instant::now();
        let Some(frame) = streamer.next_frame() else { break };
        let ms = ft.elapsed().as_secs_f64() * 1000.0;
        if ttfa_ms.is_none() {
            ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        frame_ms.push(ms);
        total_samples += frame.samples.len();
        total_visemes += frame.visemes.len();
        bytes.extend_from_slice(&frame.encode_voxs1());
    }
    std::fs::write(out, &bytes).map_err(|e| format!("{out}: {e}"))?;
    frame_ms.sort_by(f64::total_cmp);
    let p50 = frame_ms.get(frame_ms.len() / 2).copied().unwrap_or(0.0);
    let p99 = frame_ms.get(((frame_ms.len() * 99) / 100).min(frame_ms.len().saturating_sub(1))).copied().unwrap_or(0.0);
    let took = t0.elapsed().as_secs_f64();
    let made = total_samples as f64 / RATE;
    println!(
        "{out}: {} frames, {total_visemes} visemes, {} bytes, {made:.2}s in {took:.2}s ({:.2}x RT) ttfa={:.1}ms p50={p50:.2}ms p99={p99:.2}ms",
        frame_ms.len(),
        bytes.len(),
        made / took.max(1e-6),
        ttfa_ms.unwrap_or(0.0)
    );
    Ok(())
}

fn run_choir(spec: &str, out: &str, rest: &[&str]) -> Result<(), String> {
    let (bpm, seed, rehearsals) = parse_common_flags(rest)?;
    let raw_parts: Vec<&str> = spec.split('|').map(str::trim).filter(|s| !s.is_empty()).collect();
    if raw_parts.is_empty() {
        return Err("choir needs at least one voice:notes part".into());
    }
    let mut parts = Vec::with_capacity(raw_parts.len());
    for (i, part) in raw_parts.iter().enumerate() {
        let (vname, notes_str) = part.split_once(':').ok_or(format!("choir part '{part}' needs voice:notes"))?;
        let b = sing::body(vname.trim()).ok_or(format!("unknown voice {vname}; try `vox-sing voices`"))?;
        let notes = read_score_arg(notes_str.trim())?;
        let pan = if raw_parts.len() == 1 {
            0.0
        } else {
            -0.7 + 1.4 * (i as f32 / (raw_parts.len() - 1) as f32)
        };
        parts.push((b, notes, pan));
    }
    let clock = Instant::now();
    let stereo = sing::sing_choir(&parts, bpm, seed, rehearsals);
    let (left, right): (Vec<f32>, Vec<f32>) = stereo.into_iter().map(|s| (s[0], s[1])).unzip();
    moan_vox::wav::write_wav_stereo_f32(Path::new(out), RATE as u32, &left, &right)?;
    let made = left.len() as f64 / RATE;
    let took = clock.elapsed().as_secs_f64();
    println!("{out}: {} voices, {made:.1}s stereo sung in {took:.2}s ({:.2}x RT)", parts.len(), made / took.max(1e-6));
    Ok(())
}

fn run_morph(spec_arg: &str, notes_arg: &str, out: &str, rest: &[&str]) -> Result<(), String> {
    let mut spec = if let Some(seed_s) = spec_arg.strip_prefix("seed:") {
        let seed: u64 = seed_s.parse().map_err(|_| format!("invalid seed: {seed_s}"))?;
        MorphSpec::from_seed(seed)
    } else {
        let reg: f64 = spec_arg.parse().map_err(|_| format!("expected 0.0..=1.0 or seed:N, got {spec_arg}"))?;
        MorphSpec { register: reg.clamp(0.0, 1.0), ..Default::default() }
    };
    let (mut bpm, mut seed, mut rehearsals) = (90.0, 1u32, sing::REHEARSALS);
    for pair in rest.chunks(2) {
        let [flag, value] = pair else { return Err(format!("{} needs a value", pair[0])) };
        let number = |v: &str| v.parse::<f64>().map_err(|_| format!("{flag}: {v} is not a number"));
        match *flag {
            "--tract" => spec.tract_scale = number(value)?,
            "--bright" => spec.brightness = number(value)?,
            "--breath" => spec.breathiness = number(value)?,
            "--bpm" => bpm = number(value)?.clamp(20., 300.),
            "--seed" => seed = number(value)? as u32,
            "--rehearse" => rehearsals = number(value)?.clamp(0., 20.) as usize,
            _ => return Err(format!("unknown option {flag}\n\n{USAGE}")),
        }
    }
    let notes = read_score_arg(notes_arg)?;
    let (anchor, controls) = morph_controls(spec);
    let clock = Instant::now();
    let (mut audio, _, _, _) = anchor.perform_all(&notes, bpm, controls, seed, 60., rehearsals);
    let peak = audio.iter().fold(0f32, |m, x| m.max(x.abs()));
    if peak <= 0. || !peak.is_finite() {
        return Err("the morphed voice made no sound".into());
    }
    audio.iter_mut().for_each(|x| *x *= 0.8 / peak);
    moan_vox::wav::write_wav_mono_f32(Path::new(out), RATE as u32, &audio)?;
    let (made, took) = (audio.len() as f64 / RATE, clock.elapsed().as_secs_f64());
    println!(
        "{out}: reg={:.2} anchor={} tract={:.2} bright={:+.2} breath={:+.2} {made:.1}s in {took:.2}s ({:.2}x RT)",
        spec.register,
        anchor.name,
        spec.tract_scale,
        spec.brightness,
        spec.breathiness,
        made / took.max(1e-6)
    );
    Ok(())
}

fn run_cast(catalog_path: &str, id: &str, notes_arg: &str, out: &str, rest: &[&str]) -> Result<(), String> {
    let (bpm, seed, rehearsals) = parse_common_flags(rest)?;
    let cat = CastCatalog::from_file(Path::new(catalog_path))?;
    let voice = cat.by_id(id).ok_or(format!("unknown cast id '{id}' in {catalog_path}"))?;
    let notes = read_score_arg(notes_arg)?;
    let (anchor, controls) = voice.materialize();
    let clock = Instant::now();
    let (mut audio, _, _, _) = anchor.perform_all(&notes, bpm, controls, seed, 60., rehearsals);
    let peak = audio.iter().fold(0f32, |m, x| m.max(x.abs()));
    if peak <= 0. || !peak.is_finite() {
        return Err("the cast voice made no sound".into());
    }
    audio.iter_mut().for_each(|x| *x *= 0.8 / peak);
    moan_vox::wav::write_wav_mono_f32(Path::new(out), RATE as u32, &audio)?;
    let (made, took) = (audio.len() as f64 / RATE, clock.elapsed().as_secs_f64());
    println!(
        "{out}: id={} ({}, {}, {}) reg={:.2} anchor={} {made:.1}s in {took:.2}s ({:.2}x RT)",
        voice.id,
        voice.source,
        voice.accent,
        voice.license,
        voice.spec.register,
        anchor.name,
        made / took.max(1e-6)
    );
    Ok(())
}

fn run_health(voice: &str, notes_arg: &str, rest: &[&str]) -> Result<(), String> {
    let (bpm, seed, rehearsals) = parse_common_flags(rest)?;
    let notes = read_score_arg(notes_arg)?;
    let b = sing::body(voice).ok_or(format!("unknown voice {voice}; try `vox-sing voices`"))?;
    let (audio, _, _, _) = b.perform_all(&notes, bpm, b.controls(), seed, 60., rehearsals);
    let beat = 60.0 / bpm;
    let first_hz = 440.0 * f64::powf(2.0, (notes[0].midi - 69.0) / 12.0);
    let h = VoiceHealth::measure(&audio, LEAD_IN + 0.25 * beat, LEAD_IN + 0.85 * beat, first_hz);
    println!(
        "{voice}: rms={:.4} peak={:.4} dc={:+.5} crest={:.1}dB r={:.3} centroid={:.0}Hz non_finite={} clipped={}",
        h.rms, h.peak, h.dc_offset, h.crest_db, h.harmonicity_r, h.centroid_hz, h.non_finite, h.clipped
    );
    h.check()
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
