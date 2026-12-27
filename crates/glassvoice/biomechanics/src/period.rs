//! Live period of the more complex fold surface. A threshold crossing
//! counts alternate large and small pulses as two notes. Look instead for
//! an entire repeating waveform, and return zero for ambiguous windows.
//! No pitch command enters the estimator. Time is in seconds, area in cm².
use chimera::math::{PI, cos, sin};

const RATE: f64 = 12000.;
const N: usize = 600;
const FIRST: usize = 8;
const LAST: usize = 240;
const HOP: usize = 192;

pub(crate) struct Period {
    history: [f64; N],
    index: usize,
    filled: usize,
    bin: f64,
    fraction: f64,
    hop: usize,
}
impl Default for Period {
    fn default() -> Self {
        Self {
            history: [0.; N],
            index: 0,
            filled: 0,
            bin: 0.,
            fraction: 0.,
            hop: 0,
        }
    }
}
impl Period {
    #[inline]
    pub fn push(&mut self, area: f64, dt: f64) -> Option<f64> {
        let step = dt * RATE;
        // Fractional box integration also at rates such as 88.2 kHz.
        if self.fraction + step < 1. {
            self.bin += area * step;
            self.fraction += step;
            return None;
        }
        self.history[self.index] = self.bin + (1. - self.fraction) * area;
        self.fraction += step - 1.;
        self.bin = area * self.fraction;
        self.index = (self.index + 1) % N;
        self.filled = (self.filled + 1).min(N);
        self.hop += 1;
        if self.hop < HOP || self.filled < N {
            return None;
        }
        self.hop = 0;
        Some(analyze(&self.history, self.index))
    }
}
fn analyze(ring: &[f64; N], first: usize) -> f64 {
    let mean = ring.iter().sum::<f64>() / N as f64;
    let x: [f64; N] = std::array::from_fn(|i| ring[(i + first) % N] - mean);
    let power = x.iter().map(|v| v * v).sum::<f64>();
    if power < 0.00018 * 0.00018 * N as f64 {
        return 0.;
    }
    let mut scores = [0.; LAST + 2];
    let mut both = 2. * power;
    for lag in 1..=LAST + 1 {
        both -= x[lag - 1] * x[lag - 1] + x[N - lag] * x[N - lag];
        if lag < FIRST - 1 {
            continue;
        }
        let a_slice = &x[lag..N];
        let b_slice = &x[..N - lag];
        let mut s = [0.0f64; 4];
        let (ac, ar) = a_slice.as_chunks::<4>();
        let (bc, br) = b_slice.as_chunks::<4>();
        for (av, bv) in ac.iter().zip(bc) {
            s[0] += av[0] * bv[0];
            s[1] += av[1] * bv[1];
            s[2] += av[2] * bv[2];
            s[3] += av[3] * bv[3];
        }
        let mut dot = (s[0] + s[1]) + (s[2] + s[3]);
        for (&av, &bv) in ar.iter().zip(br) {
            dot += av * bv;
        }
        scores[lag] = 2. * dot / both.max(1e-12);
    }
    let peak = |i: usize| scores[i] > scores[i - 1] && scores[i] >= scores[i + 1];
    let best = (FIRST..=LAST)
        .filter(|&i| peak(i))
        .map(|i| scores[i])
        .fold(0., f64::max);
    if best < 0.8 {
        return 0.;
    }
    let Some(k) = (FIRST..=LAST).find(|&i| peak(i) && scores[i] >= 0.935 * best) else {
        return 0.;
    };
    let (a, b, c) = (scores[k - 1], scores[k], scores[k + 1]);
    let period = k as f64 + 0.5 * (a - c) / (a - 2. * b + c);
    // A near-common period of several inharmonic modes may have an
    // impressive autocorrelation but little energy at that fundamental.
    let w = 2. * PI / period;
    let (s, c) = (sin(w), cos(w));
    let (mut u, mut v, mut re, mut im) = (1., 0., 0., 0.);
    for a in x {
        re += a * u;
        im += a * v;
        (u, v) = (c * u - s * v, s * u + c * v);
    }
    if 4. * (re * re + im * im) < 0.15 * 0.15 * N as f64 * power {
        0.
    } else {
        RATE / period
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alternating_openings_and_radiation_free_silence() {
        for fs in [88200., 96000., 176400., 192000., 288000.] {
            let mut m = Period::default();
            for (frequency, strong) in [(133.4, false), (293.8, true), (641.2, false), (0., false)]
            {
                let mut estimate = None;
                for j in 0..(fs * 0.12) as usize {
                    let w = 2. * PI * frequency * j as f64 / fs;
                    let area =
                        0.06 + 0.014 * sin(w) + if strong { 0.028 * sin(2. * w) } else { 0. };
                    if let Some(f) = m.push(area, 1. / fs) {
                        estimate = Some(f);
                    }
                }
                assert!(
                    (estimate.unwrap() - frequency).abs() < 1.,
                    "{fs} {frequency} {estimate:?}"
                );
            }
        }
    }
}
