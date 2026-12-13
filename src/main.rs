//! `moan-vox` CLI — Pure-Rust physical modeling human voice synthesizer.
//!
//! Usage:
//!   moan-vox voices
//!   moan-vox render <voice> <note> <secs> <out.wav>
//!   moan-vox phrase <voice> <out.wav>

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use moan_vox::pronounce::text_to_phoneme_events;
use moan_vox::wav::{write_wav_mono_f32, write_wav_stereo_f32};
use moan_vox::{Phoneme, PhonemeEvent, PmsInstrument, VocalSynth, VocalVoiceKind};

const SAMPLE_RATE: f64 = 48_000.0;

fn voice_slug(kind: VocalVoiceKind) -> &'static str {
    match kind {
        VocalVoiceKind::SopranoPop => "soprano_pop",
        VocalVoiceKind::AltoSoul => "alto_soul",
        VocalVoiceKind::TenorRock => "tenor_rock",
        VocalVoiceKind::BaritoneCrooner => "baritone_crooner",
        VocalVoiceKind::BassChoir => "bass_choir",
        VocalVoiceKind::AnimeSoprano => "anime_soprano",
        VocalVoiceKind::OperaDiva => "opera_diva",
        VocalVoiceKind::WhisperASMR => "whisper_asmr",
        VocalVoiceKind::ChoirEnsemble => "choir_ensemble",
        VocalVoiceKind::RapChant => "rap_chant",
        VocalVoiceKind::FalsettoEthereal => "falsetto_ethereal",
        VocalVoiceKind::ChimeraHybrid => "chimera_hybrid",
    }
}

fn parse_voice(arg: &str) -> Option<VocalVoiceKind> {
    if let Ok(idx) = arg.parse::<usize>() {
        return VocalVoiceKind::ALL.get(idx).copied();
    }
    let norm = arg.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    for (i, &kind) in VocalVoiceKind::ALL.iter().enumerate() {
        let slug = voice_slug(kind);
        let display = VocalVoiceKind::NAMES[i].to_ascii_lowercase().replace(' ', "_");
        if norm == slug || norm == display {
            return Some(kind);
        }
    }
    None
}

fn parse_note(arg: &str) -> Option<u8> {
    if let Ok(n) = arg.parse::<u8>() {
        return (n <= 127).then_some(n);
    }
    let s = arg.trim().to_ascii_uppercase();
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let base: i32 = match bytes[0] {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => return None,
    };
    let (acc, oct_str) = match bytes[1] {
        b'#' => (1, &s[2..]),
        b'B' => (-1, &s[2..]),
        _ => (0, &s[1..]),
    };
    let oct: i32 = oct_str.parse().ok()?;
    let midi = (oct + 1) * 12 + base + acc;
    (0..=127).contains(&midi).then_some(midi as u8)
}

fn print_usage() {
    eprintln!("moan-vox — Pure-Rust Physical Modeling Human Voice Synthesizer");
    eprintln!();
    eprintln!("Commands:");
    eprintln!("  moan-vox voices");
    eprintln!("  moan-vox render <voice> <note> <secs> <out.wav>");
    eprintln!("  moan-vox phrase <voice> <out.wav>");
    eprintln!("  moan-vox sing <voice> <note> <secs> \"<lyrics>\" <out.wav>");
    eprintln!("  moan-vox bench <spec.txt> <out_dir>");
}

fn parse_phoneme(arg: &str) -> Option<Phoneme> {
    match arg.trim().to_ascii_uppercase().as_str() {
        "AA" => Some(Phoneme::AA),
        "AE" => Some(Phoneme::AE),
        "AH" => Some(Phoneme::AH),
        "AO" => Some(Phoneme::AO),
        "EH" => Some(Phoneme::EH),
        "ER" => Some(Phoneme::ER),
        "EY" => Some(Phoneme::EY),
        "IH" => Some(Phoneme::IH),
        "IY" => Some(Phoneme::IY),
        "OW" => Some(Phoneme::OW),
        "UH" => Some(Phoneme::UH),
        "UW" => Some(Phoneme::UW),
        "M" => Some(Phoneme::M),
        "N" => Some(Phoneme::N),
        "NG" => Some(Phoneme::NG),
        "L" => Some(Phoneme::L),
        "R" => Some(Phoneme::R),
        "W" => Some(Phoneme::W),
        "Y" => Some(Phoneme::Y),
        "S" => Some(Phoneme::S),
        "SH" => Some(Phoneme::SH),
        "F" => Some(Phoneme::F),
        "TH" => Some(Phoneme::TH),
        "H" | "HH" => Some(Phoneme::H),
        "Z" => Some(Phoneme::Z),
        "V" => Some(Phoneme::V),
        "P" => Some(Phoneme::P),
        "T" => Some(Phoneme::T),
        "K" => Some(Phoneme::K),
        "B" => Some(Phoneme::B),
        "D" => Some(Phoneme::D),
        "G" => Some(Phoneme::G),
        "BR" => Some(Phoneme::BR),
        _ => None,
    }
}

fn cmd_bench(spec_path: &str, out_dir: &str) -> Result<(), String> {
    let text = fs::read_to_string(spec_path).map_err(|e| format!("read {spec_path}: {e}"))?;
    let out_root = Path::new(out_dir);
    fs::create_dir_all(out_root).map_err(|e| format!("mkdir {out_dir}: {e}"))?;

    let mut count = 0usize;
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('|').collect();
        if cols.len() < 6 {
            return Err(format!("Line {}: expected at least 6 pipe-separated fields", line_no + 1));
        }
        let id = cols[0].trim();
        let kind = parse_voice(cols[1].trim())
            .ok_or_else(|| format!("Line {}: unknown voice '{}'", line_no + 1, cols[1]))?;
        let note = parse_note(cols[2].trim())
            .ok_or_else(|| format!("Line {}: invalid note '{}'", line_no + 1, cols[2]))?;
        let dur_s: f64 = cols[3]
            .trim()
            .parse()
            .map_err(|_| format!("Line {}: invalid duration '{}'", line_no + 1, cols[3]))?;
        let phon_str = cols[4].trim();
        let dry = cols[5].trim() == "1" || cols[5].trim().eq_ignore_ascii_case("true");
        let extra = cols.get(6).map(|s| s.trim()).unwrap_or("");

        let mut synth = VocalSynth::new(kind, SAMPLE_RATE, 2026);
        if dry {
            synth.set_control("reverb_dry_wet", 0.0);
            synth.set_control("room_reflection_gain", 0.0);
            synth.set_control("comp_amount", 0.0);
        }

        // Optional eighth field: MIDI pitches, one per consonant/vowel pair.
        // Move the pitch through closure without retriggering the glottis.
        let pitches = cols.get(7).map_or(Ok(Vec::new()), |lane| {
            lane.split(',').map(|v| v.parse::<u8>().map_err(|_| "Invalid pitch lane")).collect()
        })?;
        let mut sweeps: Vec<(String, f64, f64)> = Vec::new();
        if !extra.is_empty() {
            for item in extra.split(';') {
                let item = item.trim();
                if item.is_empty() {
                    continue;
                }
                if let Some(rest) = item.strip_prefix("sweep:") {
                    let parts: Vec<&str> = rest.split(':').collect();
                    if parts.len() == 3 {
                        let k = parts[0].trim().to_string();
                        let s: f64 = parts[1].trim().parse().map_err(|_| format!("Line {}: bad sweep start", line_no + 1))?;
                        let e: f64 = parts[2].trim().parse().map_err(|_| format!("Line {}: bad sweep end", line_no + 1))?;
                        synth.set_control(&k, s);
                        sweeps.push((k, s, e));
                    }
                } else if let Some((k, v)) = item.split_once('=') {
                    let val: f64 = v.trim().parse().map_err(|_| format!("Line {}: bad control val '{v}'", line_no + 1))?;
                    synth.set_control(k.trim(), val);
                }
            }
        }

        // Parse phoneme sequence: either "AA" or "P:0.08,AA:0.67"
        let mut seq: Vec<(Phoneme, f64)> = Vec::new();
        for tok in phon_str.split(',') {
            let tok = tok.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some((p_s, d_s)) = tok.split_once(':') {
                let p = parse_phoneme(p_s)
                    .ok_or_else(|| format!("Line {}: unknown phoneme '{p_s}'", line_no + 1))?;
                let d: f64 = d_s.trim().parse().map_err(|_| format!("Line {}: bad phoneme dur '{d_s}'", line_no + 1))?;
                seq.push((p, d));
            } else {
                let p = parse_phoneme(tok)
                    .ok_or_else(|| format!("Line {}: unknown phoneme '{tok}'", line_no + 1))?;
                seq.push((p, dur_s));
            }
        }

        let mut pitch_events = Vec::new();
        if !pitches.is_empty() {
            if seq.len() != pitches.len() * 2 {
                return Err("Pitch lane requires one note per CV pair".into());
            }
            let mut time = 0.0;
            for (pair, pitch) in seq.chunks_exact(2).zip(pitches) {
                let delta = pitch as f64 - note as f64;
                if delta.abs() > 2.0 {
                    return Err("Bench pitch lane exceeds ±2 semitones".into());
                }
                pitch_events.push(((time * SAMPLE_RATE).round() as usize, 0.5 + delta / 4.0));
                time += pair[0].1 + pair[1].1;
            }
        }
        let mut lane = pitch_events.into_iter().peekable();
        let total_frames = (dur_s * SAMPLE_RATE).round() as usize;
        let mut out_l = vec![0.0_f32; total_frames];
        let mut out_r = vec![0.0_f32; total_frames];

        if let Some(&(first_p, _)) = seq.first() {
            synth.set_phoneme(first_p);
        }
        synth.note_on(note, 108);
        if let Some(&(_, first_d)) = seq.first() {
            if seq.len() > 1 {
                synth.set_phoneme_for(seq[0].0, first_d);
                for &(p, d) in &seq[1..] {
                    synth.queue_phoneme(PhonemeEvent {
                        phoneme: p,
                        duration_s: d,
                        strength: 0.90,
                    });
                }
            }
        }

        let mut pos = 0usize;
        while pos < total_frames {
            if !sweeps.is_empty() {
                let frac = (pos as f64 / total_frames.max(1) as f64).clamp(0.0, 1.0);
                for (k, s, e) in &sweeps {
                    synth.set_control(k, s + (e - s) * frac);
                }
            }
            while let Some(&(frame, value)) = lane.peek() {
                if frame > pos { break; }
                synth.set_control("pitch_delta", value);
                lane.next();
            }
            let boundary = lane.peek().map_or(total_frames, |p| p.0);
            let end = (pos + 256).min(total_frames).min(boundary);
            synth.render(&mut out_l[pos..end], &mut out_r[pos..end]);
            pos = end;
        }

        let mut mono = vec![0.0_f32; total_frames];
        for i in 0..total_frames {
            mono[i] = 0.5 * (out_l[i] + out_r[i]);
        }
        let out_file = out_root.join(format!("{id}.wav"));
        write_wav_mono_f32(&out_file, SAMPLE_RATE as u32, &mono)?;
        count += 1;
    }

    println!("Rendered {count} bench clips -> {out_dir}");
    Ok(())
}

fn cmd_voices() {
    println!("INDEX  SLUG                NAME                DEFAULT_MIDI");
    for (i, &kind) in VocalVoiceKind::ALL.iter().enumerate() {
        println!(
            "{:<6} {:<19} {:<19} {}",
            i,
            voice_slug(kind),
            VocalVoiceKind::NAMES[i],
            kind.default_midi_note()
        );
    }
}

fn cmd_render(voice_arg: &str, note_arg: &str, secs_arg: &str, out_path: &str) -> Result<(), String> {
    let kind = parse_voice(voice_arg)
        .ok_or_else(|| format!("Unknown voice '{voice_arg}'. Run `moan-vox voices` to list."))?;
    let note = parse_note(note_arg)
        .ok_or_else(|| format!("Invalid MIDI note '{note_arg}' (use 0..127 or e.g. C4, A4)."))?;
    let secs: f64 = secs_arg
        .parse()
        .map_err(|_| format!("Invalid duration '{secs_arg}'."))?;
    if !secs.is_finite() || secs <= 0.05 || secs > 60.0 {
        return Err("Duration must be between 0.05 and 60.0 seconds.".into());
    }

    let mut synth = VocalSynth::new(kind, SAMPLE_RATE, 2026);
    let release_s = 0.35;
    let total_frames = ((secs + release_s) * SAMPLE_RATE) as usize;
    let gate_frames = (secs * SAMPLE_RATE) as usize;

    let mut out_l = vec![0.0_f32; total_frames];
    let mut out_r = vec![0.0_f32; total_frames];

    synth.note_on(note, 108);
    let mut pos = 0;
    let mut released = false;
    while pos < total_frames {
        if !released && pos >= gate_frames {
            synth.note_off(note);
            released = true;
        }
        let end = (pos + 256).min(total_frames);
        synth.render(&mut out_l[pos..end], &mut out_r[pos..end]);
        pos = end;
    }

    write_wav_stereo_f32(Path::new(out_path), SAMPLE_RATE as u32, &out_l, &out_r)?;
    println!(
        "Rendered {} (MIDI {}, {:.2}s) -> {}",
        VocalVoiceKind::NAMES[kind as usize],
        note,
        secs,
        out_path
    );
    Ok(())
}

fn cmd_phrase(voice_arg: &str, out_path: &str) -> Result<(), String> {
    let kind = parse_voice(voice_arg)
        .ok_or_else(|| format!("Unknown voice '{voice_arg}'. Run `moan-vox voices` to list."))?;
    let root = kind.default_midi_note();
    let mut synth = VocalSynth::new(kind, SAMPLE_RATE, 2026);
    // Enable smooth legato portamento for expressive singing phrase
    synth.set_control("portamento", 0.48);

    // 4-syllable singing phrase demonstrating:
    //  - "SAA" (voiceless fricative -> low vowel, abduction breathiness)
    //  - "TIY" (voiceless alveolar stop -> high front vowel, alveolar locus F2 + +25c onset + +18c intrinsic F0)
    //  - "SUW" (anticipatory lip-rounding -18% on /s/ before /u/)
    //  - "PAA" (bilabial locus F2 + voiceless abduction + natural phrase-final release tail)
    struct Syllable {
        semi_offset: i8,
        phonemes: &'static [(Phoneme, f64)],
        dur_s: f64,
    }
    let phrase = [
        Syllable { semi_offset: 0, phonemes: &[(Phoneme::S, 0.09), (Phoneme::AA, 0.46)], dur_s: 0.55 },
        Syllable { semi_offset: 4, phonemes: &[(Phoneme::T, 0.08), (Phoneme::IY, 0.47)], dur_s: 0.55 },
        Syllable { semi_offset: 7, phonemes: &[(Phoneme::S, 0.09), (Phoneme::UW, 0.46)], dur_s: 0.55 },
        Syllable { semi_offset: 5, phonemes: &[(Phoneme::P, 0.08), (Phoneme::AA, 0.72)], dur_s: 0.80 },
    ];

    let total_s: f64 = phrase.iter().map(|s| s.dur_s).sum::<f64>() + 0.55;
    let total_frames = (total_s * SAMPLE_RATE) as usize;
    let mut out_l = vec![0.0_f32; total_frames];
    let mut out_r = vec![0.0_f32; total_frames];

    let mut pos = 0usize;
    let mut last_note = root;
    for (idx, syl) in phrase.iter().enumerate() {
        let note = (root as i32 + syl.semi_offset as i32).clamp(24, 108) as u8;
        let (first_p, first_dur) = syl.phonemes[0];
        if idx > 0 {
            synth.note_on(note, 106);
        } else {
            synth.note_on(note, 108);
        }
        synth.set_phoneme_for(first_p, first_dur);
        // Queue the remaining phonemes in this syllable (enabling anticipatory rounding)
        for &(p, dur) in &syl.phonemes[1..] {
            synth.queue_phoneme(PhonemeEvent {
                phoneme: p,
                duration_s: dur,
                strength: 0.90,
            });
        }
        let frames = (syl.dur_s * SAMPLE_RATE) as usize;
        let target_end = (pos + frames).min(total_frames);
        while pos < target_end {
            let chunk_end = (pos + 256).min(target_end);
            synth.render(&mut out_l[pos..chunk_end], &mut out_r[pos..chunk_end]);
            pos = chunk_end;
        }
        last_note = note;
    }

    synth.note_off(last_note);
    while pos < total_frames {
        let chunk_end = (pos + 256).min(total_frames);
        synth.render(&mut out_l[pos..chunk_end], &mut out_r[pos..chunk_end]);
        pos = chunk_end;
    }

    write_wav_stereo_f32(Path::new(out_path), SAMPLE_RATE as u32, &out_l, &out_r)?;
    println!(
        "Rendered singing phrase [S-AA T-IY S-UW P-AA] with {} -> {}",
        VocalVoiceKind::NAMES[kind as usize],
        out_path
    );
    Ok(())
}

fn cmd_sing(
    voice_arg: &str,
    note_arg: &str,
    secs_arg: &str,
    lyrics: &str,
    out_path: &str,
) -> Result<(), String> {
    let kind = parse_voice(voice_arg)
        .ok_or_else(|| format!("Unknown voice '{voice_arg}'. Run `moan-vox voices` to list."))?;
    let note = parse_note(note_arg)
        .ok_or_else(|| format!("Invalid MIDI note '{note_arg}' (use 0..127 or e.g. C4, A4)."))?;
    let secs: f64 = secs_arg
        .parse()
        .map_err(|_| format!("Invalid duration '{secs_arg}'."))?;
    if !secs.is_finite() || secs <= 0.08 || secs > 30.0 {
        return Err("Duration must be between 0.08 and 30.0 seconds.".into());
    }

    let events = text_to_phoneme_events(lyrics, secs);
    let mut synth = VocalSynth::new(kind, SAMPLE_RATE, 2026);
    synth.set_control("portamento", 0.35);

    let release_s = 0.45;
    let total_frames = ((secs + release_s) * SAMPLE_RATE) as usize;
    let gate_frames = (secs * SAMPLE_RATE) as usize;
    let mut out_l = vec![0.0_f32; total_frames];
    let mut out_r = vec![0.0_f32; total_frames];

    synth.note_on(note, 108);
    if let Some((first, rest)) = events.split_first() {
        synth.set_phoneme_for(first.phoneme, first.duration_s);
        for ev in rest {
            synth.queue_phoneme(*ev);
        }
    }

    let mut pos = 0;
    let mut released = false;
    while pos < total_frames {
        if !released && pos >= gate_frames {
            synth.note_off(note);
            released = true;
        }
        let end = (pos + 256).min(total_frames);
        synth.render(&mut out_l[pos..end], &mut out_r[pos..end]);
        pos = end;
    }

    write_wav_stereo_f32(Path::new(out_path), SAMPLE_RATE as u32, &out_l, &out_r)?;
    println!(
        "Sang \"{}\" ({} phonemes, {} MIDI {}, {:.2}s) -> {}",
        lyrics,
        events.len(),
        VocalVoiceKind::NAMES[kind as usize],
        note,
        secs,
        out_path
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let res = match args[1].as_str() {
        "voices" => {
            cmd_voices();
            Ok(())
        }
        "render" if args.len() == 6 => cmd_render(&args[2], &args[3], &args[4], &args[5]),
        "phrase" if args.len() == 4 => cmd_phrase(&args[2], &args[3]),
        "sing" if args.len() == 7 => cmd_sing(&args[2], &args[3], &args[4], &args[5], &args[6]),
        "bench" if args.len() == 4 => cmd_bench(&args[2], &args[3]),
        _ => {
            print_usage();
            Err("Invalid arguments.".into())
        }
    };

    if let Err(err) = res {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}
