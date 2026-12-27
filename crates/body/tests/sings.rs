use vox_body::{
    mouth::Mouth,
    score,
    sing::{self, LEAD_IN, RATE},
};

/// Pitch of a stretch of sound, by the lag at which it best repeats itself.
fn pitch(x: &[f32], near: f64) -> f64 {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let x: Vec<f64> = x.iter().map(|v| f64::from(v - mean)).collect();
    let (a, b) = ((RATE / near / 1.3) as usize, (RATE / near * 1.3) as usize);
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
    assert!(c[k] > 0.8, "no clear pitch: {}", c[k]);
    let bend = 0.5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2. * c[k] + c[k + 1]);
    RATE / ((a - 1 + k) as f64 + bend)
}

fn sing(name: &str, base: f64) -> (Vec<f32>, Vec<Mouth>) {
    let b = sing::body(name).unwrap();
    let text = format!("M AA1 {base} 1; T UW1 {} 1; - {} 1,", base + 4., base + 7.);
    b.perform(&score::parse(&text).unwrap(), 60., b.controls(), 1, 60., sing::REHEARSALS)
}

fn check(name: &str, base: f64) {
    let (audio, mouths) = sing(name, base);
    assert!(audio.iter().all(|x| x.is_finite()));
    for (beat, up) in [(0., 0.), (1., 4.), (2., 7.)] {
        let want = 440. * f64::powf(2., (base + up - 69.) / 12.);
        // Late in the note, where it has settled, over one whole beat of the vibrato.
        let at = |s: f64| ((LEAD_IN + beat + s) * RATE) as usize;
        let cents: Vec<f64> =
            (0..9).map(|i| 0.45 + 0.02 * f64::from(i)).map(|s| 1200. * (pitch(&audio[at(s)..at(s + 0.05)], want) / want).log2()).collect();
        let off = cents.iter().sum::<f64>() / cents.len() as f64;
        assert!(off.abs() < 25., "{name}, beat {beat}: {off:.0} cents off");
    }
    // The mouth: shut for the m, open for the a, tongue up for the t, round for the u.
    let around = |a: f64, b: f64| mouths.iter().filter(move |m| m.at > LEAD_IN + a && m.at < LEAD_IN + b);
    let least = |a, b, of: fn(&Mouth) -> f64| around(a, b).map(of).fold(f64::MAX, f64::min);
    assert!(least(-0.12, 0.05, |m| m.open_mm) < 0.3);
    assert!(least(0.3, 0.6, |m| m.open_mm) > 4.);
    assert!(least(0.8, 1.05, |m| m.tip_mm2) < 10.);
    assert!(least(1.3, 1.6, |m| -m.wide_mm) > -25.);
    assert!(mouths.last().unwrap().busy < 0.01);
    assert!(least(0., 2.8, |m| m.busy) == 1.);
}

#[test]
fn the_woman_sings_in_tune_and_shapes_her_mouth() {
    check("alto", 62.);
}

#[test]
fn the_man_sings_in_tune_and_shapes_his_mouth() {
    check("tenor", 50.);
}

#[test]
fn one_seed_is_one_take() {
    let b = sing::body("alto").unwrap();
    let notes = score::parse("L AH1 64 1").unwrap();
    let take = |seed| b.perform(&notes, 120., b.controls(), seed, 60., 1).0;
    let first = take(1);
    assert_eq!(first, take(1));
    assert_ne!(first, take(2));
}

#[test]
fn a_breath_fills_the_lungs_between_two_lines() {
    let b = sing::body("tenor").unwrap();
    let left = |text: &str| {
        let (mut voice, seconds) = b.sing(b.plan(&score::parse(text).unwrap(), 60.), b.controls(), 1);
        voice.render(&mut vec![0f32; (seconds * RATE) as usize]);
        voice.chest.volume()
    };
    let one_breath = left("L AA1 55 2; L AA1 57 3; L AA1 55 2");
    let two_breaths = left("L AA1 55 2; L AA1 57 3,; L AA1 55 2");
    assert!(two_breaths > one_breath + 0.4, "{one_breath:.2} l and {two_breaths:.2} l left");
}

#[test]
fn analytic_warmstart_hits_8_cents_and_emits_visemes() {
    use std::time::Instant;
    assert!(sing::REHEARSALS <= 1, "expected REHEARSALS <= 1, got {}", sing::REHEARSALS);
    for (name, base) in [("alto", 62.), ("tenor", 50.)] {
        let b = sing::body(name).unwrap();
        // Zero-rehearsal check on the standard triad phrase.
        let triad = format!("M AA1 {base} 1; T UW1 {} 1; - {} 1,", base + 4., base + 7.);
        let triad_notes = score::parse(&triad).unwrap();
        let t0 = Instant::now();
        let (audio0, _, _) = b.perform_with_visemes(&triad_notes, 60., b.controls(), 1, 60., 0);
        let r0_s = t0.elapsed().as_secs_f64();
        let triad_errs: Vec<f64> = [(0., base), (1., base + 4.), (2., base + 7.)]
            .into_iter()
            .map(|(beat, midi)| {
                let want = 440. * f64::powf(2., (midi - 69.) / 12.);
                let at = |s: f64| ((LEAD_IN + beat + s) * RATE) as usize;
                let cents: Vec<f64> = (0..9)
                    .map(|i| 0.45 + 0.02 * f64::from(i))
                    .map(|s| 1200. * (pitch(&audio0[at(s)..at(s + 0.05)], want) / want).log2())
                    .collect();
                (cents.iter().sum::<f64>() / cents.len() as f64).abs()
            })
            .collect();
        let r0_mean = triad_errs.iter().sum::<f64>() / triad_errs.len() as f64;
        eprintln!("[V2] {name} triad REHEARSALS=0 elapsed={r0_s:.2}s mean|cents|={r0_mean:.2} per_note={triad_errs:?}");
        assert!(r0_mean <= 8.0, "{name} triad (r=0): mean |cents| = {r0_mean:.2} > 8.0 ({triad_errs:?})");

        // Mixed-vowel wide-leap phrase with breath between lines.
        // Run at r=0 for alto and r=1 for tenor post-inhale check.
        let melody = format!(
            "M AA1 {base} 1; T UW1 {} 1; - {} 2,; L IY1 {} 1; S OW1 {} 1",
            base + 4.,
            base + 7.,
            base + 2.,
            base + 9.
        );
        let expected = [(0., base), (1., base + 4.), (2., base + 7.), (4., base + 2.), (5., base + 9.)];
        let notes = score::parse(&melody).unwrap();
        let r_mixed = if name == "alto" { sing::REHEARSALS } else { 1 };
        let t1 = Instant::now();
        let (audio, _mouths, visemes) = b.perform_with_visemes(&notes, 60., b.controls(), 1, 60., r_mixed);
        let elapsed_s = t1.elapsed().as_secs_f64();
        let mut errs = Vec::new();
        for (beat, midi) in expected {
            let want = 440. * f64::powf(2., (midi - 69.) / 12.);
            let at = |s: f64| ((LEAD_IN + beat + s) * RATE) as usize;
            let cents: Vec<f64> = (0..9)
                .map(|i| 0.45 + 0.02 * f64::from(i))
                .map(|s| 1200. * (pitch(&audio[at(s)..at(s + 0.05)], want) / want).log2())
                .collect();
            errs.push((cents.iter().sum::<f64>() / cents.len() as f64).abs());
        }
        let mean_abs = errs.iter().sum::<f64>() / errs.len() as f64;
        eprintln!("[V3] {name} mixed REHEARSALS={r_mixed} elapsed={elapsed_s:.2}s mean|cents|={mean_abs:.2} per_note={errs:?}");
        assert!(mean_abs <= 8.0, "{name} mixed (r={r_mixed}): mean |cents| = {mean_abs:.2} > 8.0 ({errs:?})");

        // Verify 0..=14 viseme timeline spans rest -> PP (m) -> AA -> DD (t) -> OU (u) -> EE -> SS -> OH -> rest.
        assert!(!visemes.is_empty());
        assert!(visemes.iter().all(|v| v.phoneme_id <= 14));
        assert!(visemes.iter().any(|v| v.phoneme_id == 1));  // PP (m)
        assert!(visemes.iter().any(|v| v.phoneme_id == 10)); // AA
        assert!(visemes.iter().any(|v| v.phoneme_id == 14)); // OU (u)
        assert!(visemes.iter().any(|v| v.phoneme_id == 11)); // EE (iy)
        assert!(visemes.iter().any(|v| v.phoneme_id == 7));  // SS (s)
        assert_eq!(visemes.last().unwrap().phoneme_id, 0);   // Sil at end
    }
}

#[test]
fn all_english_vowel_classes_hit_8_cents_and_emit_sounds_csv() {
    use std::time::Instant;
    assert_eq!(sing::REHEARSALS, 0);
    let mut all_means = Vec::new();
    for (name, base) in [("alto", 62.), ("tenor", 50.)] {
        let b = sing::body(name).unwrap();
        for (label, melody, expected) in [
            (
                "mid_open",
                format!("B EH1 {base} 1; N AE1 {} 1; F IH1 {} 1; D AO1 {} 1", base + 4., base + 7., base + 2.),
                [(0., base), (1., base + 4.), (2., base + 7.), (3., base + 2.)],
            ),
            (
                "lax_rhotic",
                format!("G UH1 {base} 1; R AH1 {} 1; P EY1 {} 1; K ER1 {} 1", base + 4., base + 7., base + 2.),
                [(0., base), (1., base + 4.), (2., base + 7.), (3., base + 2.)],
            ),
        ] {
            let notes = score::parse(&melody).unwrap();
            let t0 = Instant::now();
            let (audio, _, visemes, sounds_csv) = b.perform_all(&notes, 60., b.controls(), 1, 60., sing::REHEARSALS);
            let elapsed = t0.elapsed().as_secs_f64();
            let errs: Vec<f64> = expected
                .into_iter()
                .map(|(beat, midi)| {
                    let want = 440. * f64::powf(2., (midi - 69.) / 12.);
                    let at = |s: f64| ((LEAD_IN + beat + s) * RATE) as usize;
                    let cents: Vec<f64> = (0..9)
                        .map(|i| 0.45 + 0.02 * f64::from(i))
                        .map(|s| 1200. * (pitch(&audio[at(s)..at(s + 0.05)], want) / want).log2())
                        .collect();
                    (cents.iter().sum::<f64>() / cents.len() as f64).abs()
                })
                .collect();
            let mean = errs.iter().sum::<f64>() / errs.len() as f64;
            eprintln!("[V3] {name} {label} r={} elapsed={elapsed:.2}s mean|cents|={mean:.2} per_note={errs:?}", sing::REHEARSALS);
            assert!(mean <= 8.0, "{name} {label} (r=0): mean |cents| = {mean:.2} > 8.0 ({errs:?})");
            all_means.push(mean);
            assert!(!visemes.is_empty() && visemes.iter().all(|v| v.phoneme_id <= 14));
            assert!(sounds_csv.starts_with("sound,start_s,end_s\n"));
            assert!(sounds_csv.lines().count() >= 6);
        }
    }
    let overall = all_means.iter().sum::<f64>() / all_means.len() as f64;
    eprintln!("[V3] all 8 unseen English vowels r=0 overall mean|cents|={overall:.2}");
    assert!(overall <= 4.0, "overall r=0 mean |cents| = {overall:.2} > 4.0");
}

#[test]
fn mid_and_open_vowels_hit_under_8_cents_at_r1() {
    let phrases: [(&str, [(&str, usize); 4]); 2] = [
        ("EH/AE/IH/AO", [("EH", 0), ("AE", 1), ("IH", 2), ("AO", 3)]),
        ("UH/AH/EY/ER", [("UH", 4), ("AH", 0), ("EY", 1), ("ER", 2)]),
    ];
    for (name, midis) in [("alto", [62., 64., 66., 69., 71.]), ("tenor", [50., 52., 54., 57., 59.])] {
        let b = sing::body(name).unwrap();
        let mut r0_errs = Vec::new();
        let mut r1_errs = Vec::new();
        let mut per_vowel = Vec::new();
        for (_label, items) in phrases {
            let text = items
                .iter()
                .map(|&(v, mi)| format!("L {v}1 {:.0} 1", midis[mi]))
                .collect::<Vec<_>>()
                .join("; ");
            let notes = score::parse(&text).unwrap();
            let (a0, _, _) = b.perform_with_visemes(&notes, 60., b.controls(), 1, 60., 0);
            let (a1, _, _) = b.perform_with_visemes(&notes, 60., b.controls(), 1, 60., 1);
            for (beat, &(v, mi)) in items.iter().enumerate() {
                let midi = midis[mi];
                let want = 440. * f64::powf(2., (midi - 69.) / 12.);
                let err_of = |audio: &[f32]| {
                    let at = |s: f64| ((LEAD_IN + beat as f64 + s) * RATE) as usize;
                    let cents: Vec<f64> = (0..9)
                        .map(|i| 0.45 + 0.02 * f64::from(i))
                        .map(|s| 1200. * (pitch(&audio[at(s)..at(s + 0.05)], want) / want).log2())
                        .collect();
                    (cents.iter().sum::<f64>() / cents.len() as f64).abs()
                };
                let e0 = err_of(&a0);
                let e1 = err_of(&a1);
                r0_errs.push(e0);
                r1_errs.push(e1);
                per_vowel.push(format!("{v}@{midi:.0}: r0={e0:.2}c r1={e1:.2}c"));
            }
        }
        let mean_r0 = r0_errs.iter().sum::<f64>() / r0_errs.len() as f64;
        let mean_r1 = r1_errs.iter().sum::<f64>() / r1_errs.len() as f64;
        eprintln!("[V2b] {name} mid/open mean|cents|: r0={mean_r0:.2}c r1={mean_r1:.2}c | {}", per_vowel.join(", "));
        assert!(mean_r0 < 12.0, "{name} mid/open r=0 mean |cents| = {mean_r0:.2} >= 12.0 ({per_vowel:?})");
        assert!(mean_r1 < 8.0, "{name} mid/open r=1 mean |cents| = {mean_r1:.2} >= 8.0 ({per_vowel:?})");
    }
}

#[test]
fn synth_4s_realtime_factor() {
    use chimera_biomechanics as bm;
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;
    bm::PROF_CTRL_NS.store(0, Relaxed);
    bm::PROF_FOLDS_NS.store(0, Relaxed);
    bm::PROF_AIRWAY_NS.store(0, Relaxed);
    bm::PROF_SPATIAL_NS.store(0, Relaxed);
    bm::PROF_WAKE_NS.store(0, Relaxed);
    bm::PROF_TONGUE_NS.store(0, Relaxed);
    bm::PROF_DEFORM_NS.store(0, Relaxed);
    bm::PROF_APPROACH_NS.store(0, Relaxed);
    let b = sing::body("alto").unwrap();
    let notes = score::parse("M AA1 62 1; T UW1 66 1; - 69 1,").unwrap();
    let t0 = Instant::now();
    let (audio, _, _, csv) = b.perform_all(&notes, 60., b.controls(), 1, 60., sing::REHEARSALS);
    let elapsed = t0.elapsed().as_secs_f64();
    let audio_s = audio.len() as f64 / RATE;
    let rt = audio_s / elapsed.max(1e-9);
    let ms = |a: &std::sync::atomic::AtomicU64| a.load(Relaxed) as f64 / 1e6;
    eprintln!("[RT] {audio_s:.2}s audio synthesized in {elapsed:.3}s ({rt:.2}x RT) csv_lines={}", csv.lines().count());
    eprintln!(
        "[PROF] ctrl={:.1}ms (approach={:.1}ms tongue={:.1}ms deform={:.1}ms) folds={:.1}ms airway={:.1}ms wake={:.1}ms spatial={:.1}ms",
        ms(&bm::PROF_CTRL_NS),
        ms(&bm::PROF_APPROACH_NS),
        ms(&bm::PROF_TONGUE_NS),
        ms(&bm::PROF_DEFORM_NS),
        ms(&bm::PROF_FOLDS_NS),
        ms(&bm::PROF_AIRWAY_NS),
        ms(&bm::PROF_WAKE_NS),
        ms(&bm::PROF_SPATIAL_NS),
    );
    assert!(audio.iter().all(|x| x.is_finite()));
    assert!(audio_s >= 3.9);
}

#[test]
fn analytic_stretch_handles_degenerate_and_custom_fold_size() {
    let b = sing::body("alto").unwrap();
    let notes = score::parse("M AA1 64 1").unwrap();
    let plan = b.plan(&notes, 90.);
    assert!(sing::analytic_stretch(&plan, &b.controls(), true, 0.0, 2.0).is_empty());
    assert!(sing::analytic_stretch(&plan, &b.controls(), true, 0.002, 0.0).is_empty());
    let mut mid = b.controls();
    mid.set_index(sing::setting("FoldSize").unwrap(), 14.5);
    let s = sing::analytic_stretch(&plan, &mid, true, 0.002, 2.0);
    assert!(!s.is_empty() && s.iter().all(|v| v.is_finite() && *v >= -0.12 && *v <= 0.16));
}
