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
