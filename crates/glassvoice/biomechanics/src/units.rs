//! Recruitment and twitches of cricothyroid and thyroarytenoid motor units.
//!
//! After Galindo et al., "Neurophysiological Muscle Activation Scheme for
//! Controlling Vocal Fold Models", Table I (PMC6557719). This adaptation
//! drives the existing laryngeal joints, not pitch or audio. A slider sets
//! mean recruitment. Firing rate, rather than the slider itself, is obtained
//! by inverting the saturated pool response. Each motor unit has its own
//! renewal clock. No clock is locked to the glottal cycle.
mod reflex;
use chimera::math::{Rng, exp};

const GROUPS: usize = 10;
const MAX_HZ: f64 = 150.;
const TIME: [f64; 2] = [0.035, 0.015];

// Two cascaded integrators with unit area impulse response
// h(t) = t exp(-t/tau) / tau². Sum spikes before applying the second
// integrator. The weights below integrate the individual firing offsets
// within each control tick. No waveform-sized buffers are needed.
#[derive(Default)]
struct Twitch {
    first: f64,
    force: f64,
}
impl Twitch {
    fn decay(&mut self, age: f64) {
        let e = exp(-age);
        self.force = (self.force + self.first * age) * e;
        self.first *= e;
    }
    fn impulse(&mut self, age: f64, weight: f64) {
        let u = weight * exp(-age);
        self.first += u;
        self.force += age * u;
    }
}

struct Pool<const M: usize> {
    rng: Rng,
    intervals: [[f64; M]; GROUPS],
    threshold: [f64; GROUPS],
    slow: usize,
    fibers: [Twitch; 2],
}
impl<const M: usize> Pool<M> {
    fn new(seed: u32, slow: f64) -> Self {
        let mut rng = Rng::new(seed);
        let mut threshold = [0.; GROUPS];
        for i in 1..GROUPS {
            // A given recruitment order is drawn once per voice.
            threshold[i] = threshold[i - 1] + (5. + 2. * rng.gauss()).max(0.);
        }
        let intervals = std::array::from_fn(|_| std::array::from_fn(|_| rng.next()));
        Self {
            rng,
            intervals,
            threshold,
            slow: (slow * (M * GROUPS) as f64).round() as usize,
            fibers: Default::default(),
        }
    }

    // Solve sum(clamp(f - threshold[i],0,150)) = request * 150 * N.
    // The recruitment thresholds span less than 150 Hz, so at most one
    // end of the population can be clipped. Remove groups at that end
    // until the remaining linear solution is in range.
    fn rates(&self, request: f64) -> [f64; GROUPS] {
        let mut remaining = request * MAX_HZ * GROUPS as f64;
        let mut thresholds = self.threshold.as_slice();
        let f = loop {
            let frequency = (remaining + thresholds.iter().sum::<f64>()) / thresholds.len() as f64;
            if thresholds.len() == 1 {
                break frequency;
            }
            if frequency < thresholds[thresholds.len() - 1] {
                thresholds = &thresholds[..thresholds.len() - 1];
            } else if frequency > MAX_HZ + thresholds[0] {
                thresholds = &thresholds[1..];
                remaining -= MAX_HZ;
            } else {
                break frequency;
            }
        };
        self.threshold.map(|t| (f - t).clamp(0., MAX_HZ))
    }

    fn step(&mut self, dt: f64, request: f64) -> f64 {
        let rates = self.rates(request);
        let ratio = TIME.map(|tau| dt / tau);
        let weight = TIME.map(|tau| 1. / ((M * GROUPS) as f64 * MAX_HZ * tau));
        for (fiber, t) in self.fibers.iter_mut().zip(ratio) {
            fiber.decay(t);
        }
        for (i, hz) in rates.into_iter().enumerate() {
            if hz == 0. {
                continue;
            }
            // Linear interpolation between the reported low and high
            // interval CVs. Bounded standardized draws preserve order.
            let cv = 0.2 - 0.1 * hz / MAX_HZ;
            let ticks = hz * dt;
            for (k, left) in self.intervals[i].iter_mut().enumerate() {
                *left -= ticks;
                if *left <= 0. {
                    let j = usize::from(i * M + k >= self.slow);
                    let age = -*left / (hz * TIME[j]);
                    self.fibers[j].impulse(age, weight[j]);
                    *left += 1. + cv * self.rng.gauss();
                    // With a 500 Hz control clock, even the shortest
                    // possible interval cannot contain a second impulse.
                    debug_assert!(*left > 0.);
                }
            }
        }
        (self.fibers[0].force + self.fibers[1].force).clamp(0., 1.)
    }
}

// A low-frequency signal shared by the motor units of one muscle.
// A first-order process with a time step independent stationary variance.
// The bandwidth and effort scale are hypotheses, not measured EMG.
struct Drive {
    rng: Rng,
    state: f64,
}
impl Drive {
    fn new(seed: u32) -> Self {
        Self {
            rng: Rng::new(seed),
            state: 0.,
        }
    }
    fn scale(&mut self, dt: f64, tau: f64, deviation: f64) -> f64 {
        if deviation <= 1e-8 {
            self.state = 0.;
            return 1.;
        }
        let memory = exp(-dt / tau);
        self.state =
            memory * self.state + chimera::math::sqrt(1. - memory * memory) * self.rng.gauss();
        1. + deviation * self.state.clamp(-3., 3.)
    }
}

pub(crate) struct Recruitment {
    ct: Pool<44>,
    ta: Pool<35>,
    shared: [Drive; 2],
    breath: Drive,
    reflex: reflex::Reflex,
}
impl Recruitment {
    pub fn new(seed: u32) -> Self {
        Self {
            ct: Pool::new(seed ^ 0xf21d_4413, 0.47),
            ta: Pool::new(seed ^ 0x17ac_c257, 0.35),
            shared: [
                Drive::new(seed ^ 0x5b89_22ba),
                Drive::new(seed ^ 0x2567_fa87),
            ],
            reflex: reflex::Reflex::new(),
            breath: Drive::new(seed ^ 0xc39a_4681),
        }
    }

    pub fn breath(&mut self, dt: f64, deviation: f64) -> f64 {
        self.breath.scale(dt, 0.14, deviation)
    }

    pub fn feedback(
        &mut self,
        dt: f64,
        drive: &mut [f64; 5],
        length: f64,
        c: &crate::controls::Controls,
    ) {
        use crate::controls::Key::*;
        self.reflex.apply(
            dt,
            drive,
            length,
            c[ReflexGain],
            c[ReflexDelay] * 0.001,
            c.fraction(ReflexLimit),
        );
    }
    pub fn rest(&mut self) {
        self.reflex.reset();
        self.ct.fibers = Default::default();
        self.ta.fibers = Default::default();
        for source in &mut self.shared {
            source.state = 0.;
        }
    }

    pub fn recruit(&mut self, dt: f64, drive: &mut [f64; 5], amount: f64, deviation: f64) {
        for (activation, source) in drive.iter_mut().zip(&mut self.shared) {
            *activation = (*activation * source.scale(dt, 0.08, deviation)).clamp(0., 1.);
        }
        if amount <= 1e-8 {
            self.ct.fibers = Default::default();
            self.ta.fibers = Default::default();
            return;
        }
        let ct = self.ct.step(dt, drive[0]);
        let ta = self.ta.step(dt, drive[1]);
        drive[0] += (ct - drive[0]) * amount;
        drive[1] += (ta - drive[1]) * amount;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_recruitment_preserves_effort_at_both_saturation_limits() {
        for seed in 1..=20 {
            let pool = Pool::<44>::new(seed, 0.47);
            for k in 0..=200 {
                let command = k as f64 / 200.;
                let rates = pool.rates(command);
                assert!(rates.windows(2).all(|w| w[0] >= w[1]));
                assert!(rates.iter().all(|v| (0. ..=MAX_HZ).contains(v)));
                let mean = rates.iter().sum::<f64>() / (GROUPS as f64 * MAX_HZ);
                assert!((mean - command).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_twitch_has_unit_integral_and_peaks_at_its_time_constant() {
        let mut t = Twitch::default();
        t.impulse(0., 1.);
        let mut sum = 0.;
        let mut peak = (0., 0);
        for i in 1..=20_000 {
            t.decay(0.001);
            sum += t.force;
            if t.force > peak.0 {
                peak = (t.force, i);
            }
        }
        assert_eq!(peak.1, 1000);
        assert!((sum * 0.001 - 1.).abs() < 2e-7);
    }

    #[test]
    fn motor_units_change_force_without_shifting_its_mean_or_activating_a_resting_muscle() {
        let mut pool = Recruitment::new(11);
        let mut drive = [0., 0., 0.43, 0.37, 0.01];
        for _ in 0..1200 {
            pool.recruit(0.002, &mut drive, 1., 0.05);
            assert_eq!(drive, [0., 0., 0.43, 0.37, 0.01]);
        }
        for command in [0.04, 0.35, 0.75] {
            let mut sums = [[0.; 2]; 2];
            for i in 0..2500 {
                let mut drive = [command, command, 0.43, 0.37, 0.01];
                pool.recruit(0.002, &mut drive, 1., 0.);
                assert_eq!(drive[2..], [0.43, 0.37, 0.01]);
                if i >= 500 {
                    for k in 0..2 {
                        sums[k][0] += drive[k];
                        sums[k][1] += drive[k] * drive[k];
                    }
                }
            }
            for [total, squares] in sums {
                let mean = total / 2000.;
                let variance = squares / 2000. - mean * mean;
                assert!((mean - command).abs() < 0.002, "{mean} vs {command}");
                assert!((1e-9..0.001).contains(&variance), "{variance}");
            }
        }
        for _ in 0..500 {
            drive[0] = 0.;
            drive[1] = 0.;
            pool.recruit(0.002, &mut drive, 1., 0.);
        }
        assert!(drive[0].abs().max(drive[1].abs()) < 1e-10);
    }
}
