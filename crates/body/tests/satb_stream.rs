use vox_body::{
    health::VoiceHealth,
    score,
    sing::{self, LEAD_IN, RATE},
    stream::{BodyStreamer, StreamFrame, FRAME_SAMPLES},
};

fn pitch(x: &[f32], near: f64) -> f64 {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let x: Vec<f64> = x.iter().map(|v| f64::from(v - mean)).collect();
    let (a, b) = ((RATE / near / 1.35) as usize, (RATE / near * 1.35) as usize);
    let n = x.len() - b - 1;
    let same = |lag: usize| {
        let (mut ab, mut aa, mut bb) = (0., 0., 0.);
        for i in 0..n {
            ab += x[i] * x[i + lag];
            aa += x[i] * x[i];
            bb += x[i + lag] * x[i + lag];
        }
        ab / f64::sqrt(aa * bb)
    };
    let c: Vec<f64> = (a - 1..=b + 1).map(same).collect();
    let k = (1..c.len() - 1).max_by(|&i, &j| c[i].total_cmp(&c[j])).unwrap();
    let bend = 0.5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2. * c[k] + c[k + 1]);
    RATE / ((a - 1 + k) as f64 + bend)
}

#[test]
fn satb_roster_sings_clean_distinct_registers_and_passes_health_oracle() {
    let roster = [
        ("bass", 43.0),     // G2 (98 Hz)
        ("baritone", 48.0), // C3 (131 Hz)
        ("tenor", 55.0),    // G3 (196 Hz)
        ("alto", 62.0),     // D4 (294 Hz)
        ("soprano", 69.0),  // A4 (440 Hz)
    ];
    let mut prev_centroid = 0.0;
    for (name, midi) in roster {
        let b = sing::body(name).expect("voice exists");
        let notes = score::parse(&format!("M AA1 {midi} 1.2")).unwrap();
        let (audio, _, _, _) = b.perform_all(&notes, 60., b.controls(), 1, 60., 1);
        let want = 440.0 * f64::powf(2.0, (midi - 69.0) / 12.0);
        let h = VoiceHealth::measure(&audio, LEAD_IN + 0.35, LEAD_IN + 0.85, want);
        let at = |s: f64| ((LEAD_IN + s) * RATE) as usize;
        let cents = 1200.0 * (pitch(&audio[at(0.45)..at(0.55)], want) / want).log2();
        eprintln!(
            "[SATB] {name:8} midi={midi:.0} ({want:.1}Hz) off={cents:+5.1}c r={:.3} centroid={:.0}Hz rms={:.4}",
            h.harmonicity_r, h.centroid_hz, h.rms
        );
        assert!(h.check().is_ok(), "{name} failed VoiceHealth: {h:?}");
        assert!(cents.abs() < 35.0, "{name} pitch {cents:.1} c off");
        assert!(
            h.centroid_hz > prev_centroid,
            "{name} centroid {:.0} Hz did not rise above prior register {:.0} Hz",
            h.centroid_hz,
            prev_centroid
        );
        assert!(h.rms >= 0.025, "{name} too quiet: rms={:.4}", h.rms);
        prev_centroid = h.centroid_hz;
    }
}

#[test]
fn streamer_zero_alloc_into_matches_next_frame() {
    let b = sing::body("alto").unwrap();
    let notes = score::parse("M AA1 62 0.6").unwrap();
    let mut s1 = BodyStreamer::new(b, &notes, 90., b.controls(), 7, 0);
    let mut s2 = BodyStreamer::new(b, &notes, 90., b.controls(), 7, 0);
    let mut buf = [0.0_f32; FRAME_SAMPLES];
    let mut vis = Vec::with_capacity(8);
    let cap_before = vis.capacity();
    while let Some(f1) = s1.next_frame() {
        let (n, ep, _, _) = s2.next_frame_into(&mut buf, &mut vis).expect("frame parity");
        assert_eq!(ep, f1.epoch);
        assert_eq!(n, f1.samples.len());
        assert_eq!(&buf[..n], f1.samples.as_slice());
        assert_eq!(vis, f1.visemes);
        assert_eq!(vis.capacity(), cap_before);
    }
    assert!(s2.next_frame_into(&mut buf, &mut vis).is_none());
}

#[test]
fn streamer_emits_bounded_20ms_voxs1_packets_and_supports_barge_in() {
    let b = sing::body("alto").unwrap();
    let notes = score::parse("M AA1 62 0.8; T UW1 66 0.8").unwrap();
    let mut streamer = BodyStreamer::new(b, &notes, 90., b.controls(), 1, 0);
    assert_eq!(streamer.epoch(), 1);
    let mut all_bytes = Vec::new();
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut total_samples = 0usize;
    let mut frames = 0usize;
    while let Some(frame) = streamer.next_frame() {
        assert_eq!(frame.epoch, 1);
        assert!(!frame.samples.is_empty() && frame.samples.len() <= FRAME_SAMPLES);
        assert!(frame.samples.iter().all(|s| s.is_finite()));
        for v in &frame.visemes {
            assert!(usize::from(v.offset_samples) < frame.samples.len());
            assert!(v.phoneme_id <= 14);
            assert!((0.0..=1.0).contains(&v.amp));
            seen_ids.insert(v.phoneme_id);
        }
        all_bytes.extend_from_slice(&frame.encode_voxs1());
        total_samples += frame.samples.len();
        frames += 1;
    }
    assert_eq!(total_samples, streamer.total_samples());
    assert!(frames >= 80, "expected >=80 20ms frames, got {frames}");
    assert!(seen_ids.contains(&1) && seen_ids.contains(&10) && seen_ids.contains(&4) && seen_ids.contains(&14), "seen={seen_ids:?}");

    // Decode full VOXS1 byte stream back end-to-end.
    let mut cur = 0;
    let mut decoded_frames = 0usize;
    while cur < all_bytes.len() {
        let (ep, pcm, _vis, used) = StreamFrame::decode_voxs1(&all_bytes[cur..]).expect("valid stream frame");
        assert_eq!(ep, 1);
        assert!(!pcm.is_empty() && pcm.len() <= FRAME_SAMPLES);
        cur += used;
        decoded_frames += 1;
    }
    assert_eq!(decoded_frames, frames);

    // Mid-stream O(1) barge-in cancels immediately and bumps epoch.
    let mut cut = BodyStreamer::new(b, &notes, 90., b.controls(), 2, 0);
    assert!(cut.next_frame().is_some());
    assert_eq!(cut.barge_in(), 2);
    assert!(cut.is_done() && cut.next_frame().is_none());
}

#[test]
fn satb_choir_renders_parallel_stereo_without_clipping() {
    let parts = [
        (sing::body("soprano").unwrap(), score::parse("L AA1 69 0.7").unwrap(), -0.6f32),
        (sing::body("alto").unwrap(), score::parse("L AA1 64 0.7").unwrap(), -0.2f32),
        (sing::body("tenor").unwrap(), score::parse("L AA1 60 0.7").unwrap(), 0.2f32),
        (sing::body("bass").unwrap(), score::parse("L AA1 53 0.7").unwrap(), 0.6f32),
    ];
    let stereo = sing::sing_choir(&parts, 90., 1, 0);
    assert!(!stereo.is_empty());
    let (mut peak, mut l_sq, mut r_sq) = (0.0f32, 0.0f64, 0.0f64);
    for [l, r] in &stereo {
        assert!(l.is_finite() && r.is_finite());
        peak = peak.max(l.abs()).max(r.abs());
        l_sq += f64::from(*l) * f64::from(*l);
        r_sq += f64::from(*r) * f64::from(*r);
    }
    let rms_l = (l_sq / stereo.len() as f64).sqrt();
    let rms_r = (r_sq / stereo.len() as f64).sqrt();
    assert!(peak > 0.05 && peak <= 0.96, "peak={peak}");
    assert!(rms_l > 0.01 && rms_r > 0.01, "rms_l={rms_l} rms_r={rms_r}");
}
