//! `moan-vox` CLI — Pure-Rust physical modeling human voice synthesizer.
//!
//! Usage:
//!   moan-vox voices
//!   moan-vox render <voice> <note> <secs> <out.wav>
//!   moan-vox phrase <voice> <out.wav>

use std::env;
use std::path::Path;
use std::process;

use moan_vox::wav::write_wav_stereo_f32;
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
