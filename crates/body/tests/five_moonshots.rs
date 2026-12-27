use vox_body::{
    health::VoiceHealth,
    live::{sundberg_r1_f0_jaw, LiveEvent, LiveSinger},
    morph::{morph_controls, MorphSpec},
    score,
    sing::{self, LEAD_IN, RATE},
    stream::{StreamFrame, StreamViseme, FRAME_SAMPLES},
};

#[test]
fn m1_morph_manifold_generates_healthy_intermediate_voices() {
    for reg in [0.125, 0.375, 0.625, 0.875] {
        let spec = MorphSpec { register: reg, tract_scale: 1.0, brightness: 0.2, breathiness: 0.0, vibrato: 12.0 };
        let (anchor, controls) = morph_controls(spec);
        let midi = spec.comfort_midi().round();
        let notes = score::parse(&format!("M AA1 {midi} 0.9")).unwrap();
        let (audio, _, _, _) = anchor.perform_all(&notes, 60., controls, 1, 60., 0);
        let want = 440.0 * 2.0_f64.powf((midi - 69.0) / 12.0);
        let h = VoiceHealth::measure(&audio, LEAD_IN + 0.3, LEAD_IN + 0.7, want);
        eprintln!("[M1] reg={reg:.3} anchor={} midi={midi:.0} r={:.3} centroid={:.0}Hz rms={:.4}", anchor.name, h.harmonicity_r, h.centroid_hz, h.rms);
        assert!(h.check().is_ok(), "morph reg={reg} failed health: {h:?}");
    }
}

#[test]
fn m2_live_singer_responds_to_midi_mpe_with_zero_rehearsals() {
    let b = sing::body("alto").unwrap();
    let mut live = LiveSinger::new(b, b.controls(), 1);
    let mut pcm = [0.0_f32; FRAME_SAMPLES];
    let mut vis = Vec::with_capacity(8);
    let cap = vis.capacity();
    let mut audio = Vec::new();
    let mut seen_ids = std::collections::BTreeSet::new();

    // Note on A4 /ɑː/, switch to C5 /i/ with +1 semitone pitch bend, then release.
    live.push(LiveEvent::NoteOn { midi: 69.0, vowel: "ɑː", velocity: 0.9 });
    for f in 0..45 {
        if f == 20 {
            live.push(LiveEvent::NoteOn { midi: 72.0, vowel: "i", velocity: 0.95 });
            live.push(LiveEvent::PitchBend { semitones: 1.0 });
        }
        if f == 38 {
            live.push(LiveEvent::NoteOff);
        }
        let (n, _, _, _) = live.render_frame_into(FRAME_SAMPLES, &mut pcm, &mut vis);
        assert_eq!(n, FRAME_SAMPLES);
        assert_eq!(vis.capacity(), cap);
        for v in &vis {
            seen_ids.insert(v.phoneme_id);
        }
        audio.extend_from_slice(&pcm[..n]);
    }
    assert!(audio.iter().all(|s| s.is_finite()));
    let h = VoiceHealth::measure(&audio, 0.16, 0.36, 440.0);
    eprintln!("[M2] live midi/mpe r={:.3} rms={:.4} seen_visemes={seen_ids:?}", h.harmonicity_r, h.rms);
    assert!(h.rms > 0.005 && h.harmonicity_r > 0.85, "{h:?}");
    assert!(seen_ids.contains(&10) && seen_ids.contains(&11) && seen_ids.contains(&0), "seen={seen_ids:?}");
}

#[test]
fn m3_sundberg_r1_f0_auto_jaw_boosts_soprano_high_closed_vowels() {
    let b = sing::body("soprano").unwrap();
    let (j_low, _) = sundberg_r1_f0_jaw(260.0, "i");
    let (j_high, _) = sundberg_r1_f0_jaw(523.3, "i");
    assert!(j_low == 0.0 && j_high > 6.0, "low={j_low} high={j_high}");

    for (vowel, midi, min_gain_db) in [("i", 72.0, 6.0), ("u", 76.0, 5.0)] {
        let rms_of = |auto: bool| {
            let mut live = LiveSinger::new(b, b.controls(), 1);
            live.set_auto_r1_f0(auto);
            live.push(LiveEvent::NoteOn { midi, vowel, velocity: 0.9 });
            let mut pcm = [0.0_f32; FRAME_SAMPLES];
            let mut vis = Vec::with_capacity(8);
            let mut audio = Vec::with_capacity(FRAME_SAMPLES * 45);
            for _ in 0..45 {
                let (n, _, _, _) = live.render_frame_into(FRAME_SAMPLES, &mut pcm, &mut vis);
                audio.extend_from_slice(&pcm[..n]);
            }
            let want = 440.0 * 2.0_f64.powf((midi - 69.0) / 12.0);
            VoiceHealth::measure(&audio, 0.35, 0.80, want)
        };
        let off = rms_of(false);
        let on = rms_of(true);
        let gain_db = 20.0 * (on.rms.max(1e-9) / off.rms.max(1e-9)).log10();
        eprintln!("[M3] soprano {vowel} m={midi:.0}: gain={gain_db:+.2} dB (r: {:.3} -> {:.3})", off.harmonicity_r, on.harmonicity_r);
        assert!(gain_db >= min_gain_db, "expected >= {min_gain_db} dB gain, got {gain_db:.2} dB");
        assert!(on.harmonicity_r >= 0.98, "low harmonicity {}", on.harmonicity_r);
    }
}

#[test]
fn m5_evxc2_24khz_resamples_cleanly_to_48khz_voxs1() {
    // Simulated 24 kHz Apache-2.0 VOX-Eris EVXC2 chunk (1,200 smp = 50 ms).
    let src_rate = 24_000.0;
    let src_pcm: Vec<f32> = (0..1_200)
        .map(|i| (std::f64::consts::TAU * 220.0 * i as f64 / src_rate).sin() as f32 * 0.4)
        .collect();
    let src_vis = [
        StreamViseme { offset_samples: 0, phoneme_id: 1, amp: 0.7 },
        StreamViseme { offset_samples: 600, phoneme_id: 10, amp: 0.9 },
    ];
    let frames = StreamFrame::from_pcm_resampled(9, src_rate, &src_pcm, &src_vis);
    assert_eq!(frames.len(), 3); // 2,400 @ 48 kHz = 960 + 960 + 480
    assert_eq!(frames[0].samples.len(), FRAME_SAMPLES);
    assert_eq!(frames[1].samples.len(), FRAME_SAMPLES);
    assert_eq!(frames[2].samples.len(), 480);
    assert_eq!(frames[0].visemes[0].phoneme_id, 1);
    assert_eq!(frames[1].visemes[0].phoneme_id, 10);
    assert_eq!(frames[1].visemes[0].offset_samples, 240); // 600*2 - 960 = 240

    // Encode all 3 frames and decode back end-to-end.
    let mut wire = Vec::new();
    for f in &frames {
        wire.extend_from_slice(&f.encode_voxs1());
    }
    let mut cur = 0;
    let mut total = 0;
    while cur < wire.len() {
        let (ep, pcm, _, used) = StreamFrame::decode_voxs1(&wire[cur..]).expect("valid VOXS1");
        assert_eq!(ep, 9);
        total += pcm.len();
        cur += used;
    }
    assert_eq!(total, 2_400);
    let _ = RATE;
}
