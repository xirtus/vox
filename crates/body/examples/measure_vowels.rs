use std::{env, thread};
use vox_body::{
    score,
    sing::{self, LEAD_IN, RATE},
};

fn pitch(x: &[f32], near: f64) -> Option<f64> {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let x: Vec<f64> = x.iter().map(|v| f64::from(v - mean)).collect();
    let (a, b) = ((RATE / near / 1.3) as usize, (RATE / near * 1.3) as usize);
    if x.len() <= b + 2 || a < 2 {
        return None;
    }
    let n = x.len() - b - 1;
    let same = |lag: usize| {
        let (mut ab, mut aa, mut bb) = (0., 0., 0.);
        for i in 0..n {
            ab += x[i] * x[i + lag];
            aa += x[i] * x[i];
            bb += x[i + lag] * x[i + lag];
        }
        if aa <= 0. || bb <= 0. {
            return 0.;
        }
        ab / f64::sqrt(aa * bb)
    };
    let c: Vec<f64> = (a - 1..=b + 1).map(same).collect();
    let k = (1..c.len() - 1).max_by(|&i, &j| c[i].total_cmp(&c[j]))?;
    if c[k] <= 0.7 {
        return None;
    }
    let denom = c[k - 1] - 2. * c[k] + c[k + 1];
    let bend = if denom.abs() > 1e-12 {
        0.5 * (c[k - 1] - c[k + 1]) / denom
    } else {
        0.0
    };
    Some(RATE / ((a - 1 + k) as f64 + bend))
}

fn note_cents(audio: &[f32], beat: f64, midi: f64) -> f64 {
    let want = 440. * f64::powf(2., (midi - 69.) / 12.);
    let at = |s: f64| ((LEAD_IN + beat + s) * RATE) as usize;
    let mut vals = Vec::new();
    for i in 0..9 {
        let s = 0.45 + 0.02 * f64::from(i);
        let a = at(s);
        let b = at(s + 0.05);
        if b <= audio.len() {
            if let Some(f0) = pitch(&audio[a..b], want) {
                vals.push(1200. * (f0 / want).log2());
            }
        }
    }
    if vals.is_empty() {
        f64::NAN
    } else {
        vals.iter().sum::<f64>() / vals.len() as f64
    }
}

fn learn_local<T>(
    take: &[T],
    step: f64,
    gain: f64,
    heard_fn: fn(&T) -> f64,
    wanted_fn: fn(&T) -> f64,
    trim_fn: fn(&T) -> f64,
) -> Vec<f64> {
    const LATE: f64 = 0.05;
    const BLUR: f64 = 0.012;
    let n = take.len();
    let late = (LATE / step).round() as usize;
    let off: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let h = take.get(i + late)?;
            let hd = heard_fn(h);
            (hd > 0.).then(|| (wanted_fn(h) / hd).ln()).filter(|e| e.abs() < 0.5)
        })
        .collect();
    let blur = (BLUR / step).round().max(1.) as isize;
    let mut last = 0.;
    let mut stretch = Vec::with_capacity(n);
    for i in 0..n as isize {
        let (mut sum, mut weight) = (0., 0.);
        for d in -2 * blur..=2 * blur {
            if let Some(Some(e)) = usize::try_from(i + d).ok().and_then(|k| off.get(k)) {
                let w = (-0.5 * (d as f64 / blur as f64).powi(2)).exp();
                sum += w * e;
                weight += w;
            }
        }
        if weight > 0. {
            last = sum / weight;
        }
        stretch.push((trim_fn(&take[i as usize]) + gain * last).clamp(-0.25, 0.25));
    }
    stretch
}

fn measure_vowel_trim(body_name: &str, vowel: &str, midi: f64) -> (f64, f64, f64, f64, f64) {
    let b = sing::body(body_name).unwrap();
    let controls = b.controls();
    let reference = if b.woman { 174.5286 } else { 119.1088 };
    let freq = 440.0 * f64::powf(2.0, (midi - 69.0) / 12.0);
    let ln_r = (freq / reference).ln();

    let text = format!("L {vowel}1 {midi} 1");
    let notes = score::parse(&text).unwrap();
    let plan = b.plan(&notes, 60.0);

    let (probe, seconds) = b.sing(plan.clone(), controls.clone(), 1);
    let step = probe.control_seconds();
    drop(probe);

    let mut stretch = sing::analytic_stretch(&plan, &controls, b.woman, step, seconds);
    let mut c0 = f64::NAN;
    let mut c1 = f64::NAN;
    let mut converged_trim = f64::NAN;
    let mut converged_cents = f64::NAN;

    let fast = env::var("MEASURE_FAST").is_ok();
    let max_iter = if fast { 2 } else { 6 };
    for iter in 0..max_iter {
        let (mut voice, seconds) = b.sing(plan.clone(), controls.clone(), 1);
        voice.rehearse(stretch.clone());
        let mut audio = vec![0f32; (seconds * RATE) as usize];
        voice.render(&mut audio);
        let c = note_cents(&audio, 0.0, midi);
        if iter == 0 {
            c0 = c;
        } else if iter == 1 {
            c1 = c;
        }
        if iter == max_iter - 1 || (!fast && iter >= 1 && c.abs() < 0.8) {
            let take = voice.take();
            let i0 = ((LEAD_IN + 0.45) / step) as usize;
            let i1 = ((LEAD_IN + 0.70) / step).min(take.len() as f64) as usize;
            if i1 > i0 {
                converged_trim = take[i0..i1].iter().map(|h| h.trim).sum::<f64>() / (i1 - i0) as f64;
            }
            converged_cents = c;
            break;
        }
        stretch = learn_local(voice.take(), step, 0.22, |h| h.heard, |h| h.wanted, |h| h.trim);
    }
    if c1.is_nan() {
        c1 = c0;
    }
    (ln_r, c0, c1, converged_trim, converged_cents)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let body_filter = args.get(1).map(|s| s.as_str()).unwrap_or("alto");
    let vowels: Vec<&str> = args
        .get(2)
        .map(|s| s.split(',').collect())
        .unwrap_or_else(|| {
            vec![
                "EH", "AE", "IH", "AO", "UH", "AH", "EY", "ER", "AA", "IY", "UW", "OW", "AW", "AY", "OY",
            ]
        });
    let midis: &[f64] = if body_filter == "alto" {
        &[62.0, 64.0, 66.0, 69.0, 71.0]
    } else {
        &[50.0, 52.0, 54.0, 57.0, 59.0]
    };

    let jobs: Vec<(&str, &str, f64)> = vowels
        .iter()
        .flat_map(|&v| midis.iter().map(move |&m| (body_filter, v, m)))
        .collect();

    let nthreads = thread::available_parallelism().map_or(2, |n| n.get()).min(4);
    let chunk = (jobs.len() + nthreads - 1) / nthreads;
    let results: Vec<_> = thread::scope(|s| {
        let handles: Vec<_> = jobs
            .chunks(chunk)
            .map(|slice| {
                s.spawn(move || {
                    slice
                        .iter()
                        .map(|&(b, v, m)| (b, v, m, measure_vowel_trim(b, v, m)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });

    println!("body,vowel,midi,ln_r,r0_cents,r1_cents,trim,final_cents");
    for (b, v, m, (ln_r, c0, c1, trim, fc)) in results {
        println!("{b},{v},{m:.0},{ln_r:.5},{c0:.2},{c1:.2},{trim:.5},{fc:.2}");
    }
}
