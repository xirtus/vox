//! A late stretch reflex between antagonists, motivated by Titze, Story,
//! Smith and Long, JASA 111, 2272–2282 (2002), doi:10.1121/1.1434945.
//! A hypothesis for the origin of vibrato. Delay, saturation, adaptation
//! and relative muscle gains are model assumptions. The loop senses the
//! length at the cartilage joints, never acoustic pitch or audio samples.
use chimera::math::{exp, tanh};
const N: usize = 64;

pub(super) struct Reflex {
    memory: [f64; N],
    next: usize,
    mean: f64,
    age: f64,
}
impl Reflex {
    pub fn new() -> Self {
        Self {
            memory: [0.; N],
            next: 0,
            mean: 0.,
            age: 0.,
        }
    }
    pub fn reset(&mut self) {
        if self.age > 0. {
            *self = Self::new();
        }
    }
    pub fn apply(
        &mut self,
        dt: f64,
        drive: &mut [f64; 5],
        length: f64,
        gain: f64,
        delay: f64,
        limit: f64,
    ) {
        if gain <= 1e-8 || limit <= 1e-8 {
            self.reset();
            return;
        }
        // Track slow posture changes. Establish a local reference before
        // closing the loop around a newly adopted laryngeal configuration.
        if self.age == 0. {
            self.mean = length;
        }
        let ready = ((self.age - 0.10) / 0.16).clamp(0., 1.);
        let tau = 0.018 + 0.165 * ready;
        self.mean += (1. - exp(-dt / tau)) * (length - self.mean);
        let offset = (delay / dt).clamp(1., (N - 1) as f64);
        let hi = (self.next + N - offset as usize) % N;
        let lo = (hi + N - 1) % N;
        let error = self.memory[hi] + (self.memory[lo] - self.memory[hi]) * offset.fract();
        self.memory[self.next] = ready * (length - self.mean) / 14.7;
        self.next = (self.next + 1) % N;
        self.age += dt;
        let correction = limit * tanh(gain * error / limit);
        // Reduce the lengthener and recruit the shortener after stretch.
        // Opposite signs for shortening. Gate by underlying tonic effort.
        let ct = drive[0];
        let ta = drive[1];
        drive[0] = (ct - correction * (ct / 0.25).min(1.)).clamp(0., 1.);
        drive[1] = (ta + 0.70 * correction * (ta / 0.25).min(1.)).clamp(0., 1.);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stretch_recruits_the_shortener_only_after_the_selected_delay() {
        for ticks in [20, 31, 50] {
            let mut r = Reflex::new();
            let baseline = [0.4, 0.5, 0.3, 0.5, 0.];
            for i in 0..=250 + ticks {
                let mut u = baseline;
                r.apply(
                    0.002,
                    &mut u,
                    if i < 250 { 15. } else { 16. },
                    16.,
                    0.002 * ticks as f64,
                    0.06,
                );
                if i < 250 + ticks {
                    assert_eq!(u, baseline);
                } else {
                    assert!(u[0] < 0.35 && u[0] >= 0.34);
                    assert!(u[1] > 0.53 && u[1] <= 0.542);
                    assert_eq!(&u[2..], &baseline[2..]);
                }
            }
            r.reset();
            let mut u = baseline;
            r.apply(0.002, &mut u, 14., 16., 0.04, 0.06);
            assert_eq!(u, baseline);
        }
    }
}
