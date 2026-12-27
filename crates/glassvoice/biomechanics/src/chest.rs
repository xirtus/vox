//! Two chest-wall compartments and five finite, compressible lobar reservoirs.
//! Work-conjugate generalized variables are pressure (cmH2O) and swept volume
//! (litres). Positive displacement is caudal diaphragm motion / rib expansion.
//! Absolute gas content is tracked separately from the geometrical volume.
use crate::muscle::active;
use chimera::math::{PI, asin, exp, sqrt};
// Normalized averages of two illustrative adult reference equations for
// inspiratory lobar volume. See tools/anatomy/chest.py. Left upper, left
// lower, right upper, right middle, right lower. Same calibration for both
// speakers. The inspiratory fractions are an approximation at smaller volumes.
pub const LUNGS: [f64; 2] = [0.4665, 0.5335];
pub const SIDE: [usize; 5] = [0, 0, 1, 1, 1];
pub const SHARES: [f64; 5] = [0.4977, 0.5023, 0.3476, 0.1646, 0.4878];

fn recoil(x: f64) -> f64 {
    let upper = (x - 2.0).max(0.);
    let lower = (-1.0 - x).max(0.);
    5. + 5. * x + 25. * upper * upper - 72. * lower * lower
}

pub const FRC: f64 = 2.6; // L at relaxed end-expiration
const ATM: f64 = 1033.2;
const FRACTION: [f64; 2] = [0.62, 0.38];
// Swept litres per mm of caudal descent, outward rib-cage excursion.
pub const SWEEP: [f64; 2] = [0.030, 0.046];

// Each hemidiaphragm is a translating spherical cap plus a costal zone
// of apposition. A fixed central tendon excludes the unlengthed central
// part from the fiber path. A common swept volume and a differential
// coordinate exactly partition space between the two lungs.
const DIFFERENTIAL: f64 = SWEEP[0] * LUNGS[0] * LUNGS[1];
const TETHER: f64 = 86.; // cmH2O / L of differential motion
fn resting_path(weight: f64) -> f64 {
    let radius = sqrt(SWEEP[0] * 1e6 * weight / PI);
    let height = 0.45 * radius;
    let curvature = (radius * radius + height * height) / (2. * height);
    let arc = curvature * (asin(radius / curvature) - asin(0.31 * radius / curvature));
    73. + arc
}

#[derive(Clone, Copy, Debug)]
pub enum Drive {
    /// Pressure support: recruit inspiratory or expiratory muscles with feedback.
    Support(f64),
    /// Paired song-breath trials. Control pressure and the relative sweep
    /// of the two compartments independently, through motor activation.
    Balance {
        pressure: f64,
        offset: f64,
        speed: f64,
    },
    /// Impedance control of diaphragm and chest positions (mm from FRC).
    Position([f64; 2]),
    /// Diaphragm, external intercostals, abdominal wall, internal intercostals.
    Muscle([f64; 4]),
}

/// Kinematic targets derived from Salomoni et al. (2016), S1 Dataset,
/// first singing task. The pneumatic model approximates the abdominal
/// compartment by diaphragm sweep. These are not measured muscle drives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SongBreath {
    Untrained,
    Classical,
}

impl SongBreath {
    const START: f64 = 0.65;
    pub fn prepare(self, wall: &mut Chest) {
        // Both groups begin with the same gas at ambient pressure and the
        // same static muscle load. From here on only the bronchi move gas.
        wall.preview(Drive::Position(std::array::from_fn(|i| {
            Self::START * FRACTION[i] / SWEEP[i]
        })));
    }
    pub fn inhale(self, t: f64) -> bool {
        t < 1. - 1e-8
    }
    pub fn drive(self, c: &Chest, t: f64, wanted: f64) -> Drive {
        // Reconstruct one smooth inspiratory ramp and one transient shift
        // between compartments. Rounded parameters fit rib contribution,
        // inspiratory duration and time between maxima on the reference
        // vowel. No measured pressure, level or F0 enters that calibration.
        let (rib, rise, center, width, amplitude) = match self {
            Self::Untrained => (0.87, 0.83, 1.13, 0.125, 0.056),
            Self::Classical => (0.65, 0.72, 0.63, 0.27, 0.11),
        };
        let x = c.volume() - FRC - Self::START;
        let v = c.speed.iter().sum::<f64>();
        let u = ((t - 1. + rise) / rise).clamp(0., 1.);
        let pressure = if self.inhale(t) {
            24. * (x - 0.68 * u * u * (3. - 2. * u))
        } else {
            wanted
        };
        let h = (t - center) / width;
        let shift = amplitude * exp(-2. * h * h);
        let share = FRACTION[1] - rib;
        Drive::Balance {
            pressure,
            offset: share * x + shift,
            speed: share * v - 4. * h * shift / width,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Chest {
    pub gas_l: f64, // amount of gas in equivalent litres at atmospheric pressure
    pub gas: [f64; 2],
    pub pressures: [f64; 2],
    pub lobar_gas: [f64; 5],
    pub lobar_pressure: [f64; 5],
    shift: f64,
    // Positive differential motion lowers the left dome.
    dome_delta: f64,
    dome_speed: f64,
    difference: f64,
    rest_path: [f64; 2],
    dome_effort: [f64; 2],
    pub position_offset: f64,
    pub muscle_bias: f64,
    pub dome_activation: [f64; 2],
    pub abdominal: f64,
    shift_speed: f64,
    effort: [f64; 2],
    pub swept: [f64; 2],
    speed: [f64; 2],
    pub activation: [f64; 4],
    /// Excitations before the activation and force-length dynamics. Record
    /// the bilateral support controller to replay one muscle at a time.
    pub excitation: [f64; 4],
    /// Generalized pressures from the active respiratory groups, before
    /// opposing actions cancel. Units are cm H2O.
    pub group_pressures: [f64; 4],
    pub alveolar: f64,
    pub pleural: f64,
    pub recoil: f64,
    pub exhaled_l: f64, // signed integral at the bronchial boundary
    pub inhaling: bool,
}
impl Default for Chest {
    fn default() -> Self {
        // Begin with a prepared breath and matching inspiratory effort.
        let fill = 1.5;
        Self {
            gas_l: FRC + fill,
            gas: LUNGS.map(|w| w * (FRC + fill)),
            shift: 0.,
            dome_delta: 0.,
            dome_speed: 0.,
            difference: 0.,
            rest_path: LUNGS.map(resting_path),
            dome_effort: [15.; 2],
            group_pressures: [0.; 4],
            position_offset: 0.,
            muscle_bias: 0.,
            dome_activation: [15. / 32.; 2],
            abdominal: 2. + 5. * fill,
            shift_speed: 0.,
            pressures: [0.; 2],
            lobar_gas: std::array::from_fn(|i| LUNGS[SIDE[i]] * (FRC + fill) * SHARES[i]),
            lobar_pressure: [0.; 5],
            effort: [15.; 2],
            swept: FRACTION.map(|r| r * fill),
            speed: [0.; 2],
            excitation: [0.; 4],
            activation: [10. * fill / 32., 10. * fill / 27., 0., 0.],
            alveolar: 0.,
            pleural: -5. - 5. * fill,
            recoil: 5. + 5. * fill,
            exhaled_l: 0.,
            inhaling: false,
        }
    }
}
impl Chest {
    pub fn compartment_volumes(&self) -> [f64; 2] {
        self.swept
    }
    pub fn volume(&self) -> f64 {
        FRC + self.swept[0] + self.swept[1]
    }
    pub fn lung_volumes(&self) -> [f64; 2] {
        [
            self.volume() * LUNGS[0] + self.shift + self.dome_delta,
            self.volume() * LUNGS[1] - self.shift - self.dome_delta,
        ]
    }
    /// Lower lobes are closer to the diaphragm. Relative to uniform
    /// expansion, divert part of the diaphragmatic share to the lower lobes.
    /// This bounded partition sums to the left and right volumes exactly.
    pub fn lobe_volumes(&self) -> [f64; 5] {
        let [l, r] = self.lung_volumes();
        let x = self.swept[0] - FRACTION[0] * (self.swept[0] + self.swept[1]);
        let dl = (0.23 * (x * LUNGS[0] + self.dome_delta)).clamp(-0.16 * l, 0.16 * l);
        let dr = (0.23 * (x * LUNGS[1] - self.dome_delta)).clamp(-0.16 * r, 0.16 * r);
        [
            l * SHARES[0] - dl,
            l * SHARES[1] + dl,
            r * SHARES[2] - 0.72 * dr,
            r * SHARES[3] - 0.28 * dr,
            r * SHARES[4] + dr,
        ]
    }
    pub fn mm(&self) -> [f64; 2] {
        [self.swept[0] / SWEEP[0], self.swept[1] / SWEEP[1]]
    }
    pub fn dome_mm(&self) -> [f64; 2] {
        let mean = self.swept[0] / SWEEP[0];
        let diff = self.dome_delta / DIFFERENTIAL;
        [mean + LUNGS[1] * diff, mean - LUNGS[0] * diff]
    }
    pub fn fiber_mm(&self) -> [f64; 2] {
        let dome = self.dome_mm();
        std::array::from_fn(|i| self.rest_path[i] - dome[i])
    }
    pub fn dome_forces(&self) -> [f64; 2] {
        // Effective caudal force in N, cmH2O × the projected area in m².
        std::array::from_fn(|i| self.dome_effort[i] * 98.0665 * SWEEP[0] * LUNGS[i])
    }
    /// Set muscle excitation. The automatic reflex is optional. With manual
    /// control the only way to refill is inward flow through the open tract.
    pub fn recruit(&mut self, dt: f64, drive: Drive, inhale: bool, auto: bool) {
        if !auto || self.gas_l >= FRC + 1.48 {
            self.inhaling = false;
        }
        if auto && self.gas_l < FRC + 0.12 {
            self.inhaling = true;
        }
        let x = self.volume() - FRC;
        let rest = 10. * x;
        let drive = if inhale || self.inhaling {
            // The hold is compliant, so a long button press doesn't add gas indefinitely.
            Drive::Support((-9.0 * (1.63 - x)).clamp(-15., 1.))
        } else {
            drive
        };
        // The inspiratory fibers shorten as volume increases. Antagonists
        // lengthen. The pressure controller compensates for this leverage,
        // whereas a direct muscle command specifies activation itself.
        let length = self.fiber_mm();
        let speeds = [
            self.speed[0] + self.dome_speed / LUNGS[0],
            self.speed[0] - self.dome_speed / LUNGS[1],
        ];
        let contractility: [f64; 2] = std::array::from_fn(|i| {
            let optimal = self.rest_path[i] - 12.;
            32. * active(length[i] / optimal, -speeds[i] / SWEEP[0] / optimal)
        });
        let mut capacity: [f64; 4] = std::array::from_fn(|i| {
            let j = i % 2;
            let gradient = if i < 2 { -0.085 } else { 0.085 };
            let strain = gradient * (self.swept[j] / FRACTION[j] - 1.5);
            let rate = gradient * self.speed[j] / FRACTION[j];
            [32., 27., 28., 23.][i] * active(1. + strain, rate)
        });
        let mean = |effort: [f64; 2]| effort[0] * LUNGS[0] + effort[1] * LUNGS[1];
        capacity[0] = mean(contractility);
        let mut recruit = match drive {
            Drive::Muscle(a) => a,
            d => {
                let pressure = match d {
                    Drive::Balance {
                        pressure,
                        offset,
                        speed,
                    } => {
                        let [a, b] = FRACTION;
                        let z = self.swept[0] - a * x;
                        let dz = self.speed[0] * b - self.speed[1] * a;
                        let target = pressure
                            .clamp((-12. + 6. * x).min(0.), (14. * (x + 1.)).clamp(0., 18.));
                        let mean = rest - target + 0.22 * (self.alveolar - target);
                        // Subtract a times the total wall equation from the
                        // diaphragm equation. Pleural pressure cancels and
                        // 0.018 z'' + 1.35 z' + 5 z = a b (u0-u1).
                        let diff =
                            (5. * offset + 1.35 * speed + 9. * (offset - z) + 0.3 * (speed - dz))
                                / (a * b);
                        [mean + b * diff, mean - a * diff]
                    }
                    Drive::Support(wanted) => {
                        // Feed-forward compensation for relaxation pressure, plus
                        // feedback. Ease out of expiration near the residual volume.
                        let target =
                            wanted.clamp((-12. + 6. * x).min(0.), (14. * (x + 1.)).clamp(0., 18.));
                        [rest - target + 0.22 * (self.alveolar - target); 2]
                    }
                    Drive::Position(mm) => std::array::from_fn(|i| {
                        let target = mm[i] * SWEEP[i];
                        recoil(x) - 5.
                            + 5. * self.swept[i] / FRACTION[i]
                            + 15. * (target - self.swept[i]) / FRACTION[i]
                            - 0.9 * self.speed[i]
                    }),
                    _ => unreachable!(),
                };
                std::array::from_fn(|i| {
                    pressure[i % 2] * (if i < 2 { 1. } else { -1. }) / capacity[i].max(1.)
                })
            }
        };
        let target = match drive {
            Drive::Muscle(_) => [
                recruit[0] + LUNGS[1] * self.muscle_bias,
                recruit[0] - LUNGS[0] * self.muscle_bias,
            ],
            Drive::Position(_) => {
                // A shared abdominal load permits bilateral actuation even
                // when one of the requested inward efforts would be negative.
                let wanted = DIFFERENTIAL * self.position_offset;
                let delta =
                    wanted * TETHER + 100. * (wanted - self.dome_delta) - 1.6 * self.dome_speed;
                let common = recruit[0].max(0.) * capacity[0];
                let left = common + delta * LUNGS[1];
                let right = common - delta * LUNGS[0];
                let extra = (-left.min(right)).max(0.);
                recruit[2] = recruit[2].max(0.) + extra / capacity[2].max(1.);
                [
                    (left + extra) / contractility[0].max(1.),
                    (right + extra) / contractility[1].max(1.),
                ]
            }
            Drive::Support(_) | Drive::Balance { .. } => [recruit[0]; 2],
        };
        self.excitation = recruit.map(|x| x.clamp(0., 1.));
        for (i, goal) in target.into_iter().enumerate() {
            let a = &mut self.dome_activation[i];
            let tau = if goal > *a { 0.038 } else { 0.065 };
            *a += (1. - exp(-dt / tau)) * (goal.clamp(0., 1.) - *a);
            self.dome_effort[i] = contractility[i] * *a;
        }
        for (a, r) in self.activation.iter_mut().zip(recruit).skip(1) {
            let tau = if r > *a { 0.038 } else { 0.065 };
            *a += (1. - exp(-dt / tau)) * (r.clamp(0., 1.) - *a);
        }
        self.activation[0] = mean(self.dome_activation);
        let abdomen = capacity[2] * self.activation[2];
        self.group_pressures = [
            mean(self.dome_effort),
            capacity[1] * self.activation[1],
            abdomen,
            capacity[3] * self.activation[3],
        ];
        self.abdominal = 2. + 5. * self.swept[0] / FRACTION[0] + abdomen;
        self.effort[0] = mean(self.dome_effort) - abdomen;
        self.effort[1] = capacity[1] * self.activation[1] - capacity[3] * self.activation[3];
        self.difference = self.dome_effort[0] - self.dome_effort[1];
    }

    /// Static display only. Each new playback starts with a prepared breath.
    /// A position target displays directly. Muscle mode settles against
    /// tissue recoil with open ends at atmospheric pressure.
    pub fn preview(&mut self, drive: Drive) {
        match drive {
            Drive::Support(_) | Drive::Balance { .. } => return,
            Drive::Position(mm) => {
                self.dome_delta = DIFFERENTIAL * self.position_offset;
                self.swept = std::array::from_fn(|i| mm[i] * SWEEP[i]);
                for _ in 0..250 {
                    self.recruit(0.002, drive, false, false);
                }
            }
            Drive::Muscle(a) => {
                self.activation = a;
                for _ in 0..500 {
                    self.recruit(0.002, drive, false, false);
                    self.pleural = -recoil(self.volume() - FRC);
                    self.advance_wall(0.002, 0.);
                }
            }
        }
        self.recoil = recoil(self.volume() - FRC);
        self.pleural = -self.recoil;
        self.speed = [0.; 2];
        self.dome_speed = 0.;
        self.gas = self.lung_volumes();
        self.lobar_gas = self.lobe_volumes();
        self.gas_l = self.volume();
    }
    /// Coupled at the acoustic rate. Separate bronchial fluxes are the only
    /// source of gas. A passive mediastinal coordinate lets the two lungs
    /// redistribute available space without exchanging their contents.
    #[inline]
    pub fn step(&mut self, dt: f64, flows: [f64; 2]) -> [f64; 2] {
        self.step_lobes(dt, std::array::from_fn(|i| flows[SIDE[i]] * SHARES[i]));
        self.pressures
    }
    #[inline]
    pub fn step_lobes(&mut self, dt: f64, flows: [f64; 5]) -> [f64; 5] {
        let vols = self.lung_volumes();
        let lobes = self.lobe_volumes();
        let mut elastic = [0.; 2];
        for i in 0..5 {
            let dv = flows[i] * dt * 0.001;
            self.lobar_gas[i] -= dv;
            self.gas[SIDE[i]] -= dv;
            self.exhaled_l += dv;
            self.lobar_pressure[i] = ATM * (self.lobar_gas[i] - lobes[i]) / lobes[i];
        }
        for i in 0..2 {
            self.pressures[i] = ATM * (self.gas[i] - vols[i]) / vols[i];
            elastic[i] = recoil(vols[i] / LUNGS[i] - FRC);
        }
        self.gas_l = self.gas[0] + self.gas[1];
        self.alveolar = LUNGS[0] * self.pressures[0] + LUNGS[1] * self.pressures[1];
        self.recoil = LUNGS[0] * elastic[0] + LUNGS[1] * elastic[1];
        self.pleural = self.alveolar - self.recoil;
        let imbalance = (self.pressures[0] - elastic[0]) - (self.pressures[1] - elastic[1]);
        self.shift_speed += dt * (imbalance - 2.8 * self.shift_speed - 14. * self.shift) / 0.025;
        self.shift += dt * self.shift_speed;
        self.advance_wall(dt, imbalance);
        self.lobar_pressure
    }
    #[inline]
    fn advance_wall(&mut self, dt: f64, pleural_difference: f64) {
        // Differential caudal motion is opposed by the central tendon and
        // by the left-right pleural pressure difference. Gas cannot cross it.
        let endstop = 240. * (self.dome_delta - self.dome_delta.clamp(-0.15, 0.15));
        let load = self.difference + pleural_difference - TETHER * self.dome_delta - endstop;
        self.dome_speed += dt * (load - 8.8 * self.dome_speed) / 0.117;
        self.dome_delta += dt * self.dome_speed;
        for (i, &fraction) in FRACTION.iter().enumerate() {
            // Add the outward chest-wall recoil at FRC. Elastance of the two
            // compartments in parallel is 5 cmH2O/L. Mass and friction damp motion.
            let s = self.swept[i] / fraction;
            let limit = 45. * ((s - 2.55).max(0.) + (s + 1.45).min(0.));
            let force = self.effort[i] + self.pleural + 5. - 5. * s - limit;
            let a = (force * fraction - 1.35 * self.speed[i]) / 0.018;
            self.speed[i] += dt * a;
            self.swept[i] += dt * self.speed[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn breathe(d: Drive, open: bool) -> Chest {
        let mut c = Chest::default();
        for i in 0..96000 {
            if i % 96 == 0 {
                c.recruit(0.001, d, false, false);
            }
            let q = if open { c.alveolar * 150. } else { 0. };
            c.step(1. / 96000., LUNGS.map(|w| w * q));
        }
        assert!((c.gas_l + c.exhaled_l - FRC - 1.5).abs() < 1e-9);
        c
    }
    #[test]
    fn left_and_right_balance_independently() {
        let mut c = Chest::default();
        let v = c.gas;
        for _ in 0..4800 {
            c.step(1. / 48000., [300., 0.]);
        }
        assert!((v[0] - c.gas[0] - 0.03).abs() < 1e-9);
        assert_eq!(v[1], c.gas[1]);
        assert!(c.shift < 0. && c.pressures[0] < c.pressures[1]);
        let [l, r] = c.lung_volumes();
        assert!((l + r - c.volume()).abs() < 1e-10);
    }
    #[test]
    fn gas_moves_only_through_the_connected_lobe() {
        for n in 0..5 {
            let mut c = Chest::default();
            let initial = c.lobar_gas;
            let mut flow = [0.; 5];
            flow[n] = 100.;
            for _ in 0..9600 {
                c.step_lobes(1. / 96000., flow);
            }
            let v = c.lobe_volumes();
            for (j, before) in initial.iter().enumerate() {
                let lost = if n == j { 0.01 } else { 0. };
                assert!((before - c.lobar_gas[j] - lost).abs() < 1e-10);
                assert!(v[j] > 0.);
            }
            assert!((v.iter().sum::<f64>() - c.volume()).abs() < 1e-10);
            assert!((c.lobar_gas.iter().sum::<f64>() - c.gas_l).abs() < 1e-10);
        }
    }
    #[test]
    fn domes_exchange_space_only() {
        let mut c = Chest {
            position_offset: 14.,
            ..Chest::default()
        };
        c.preview(Drive::Position([12., 4.]));
        let [l, r] = c.dome_mm();
        assert!((l - r - 14.).abs() < 1e-10 && (l * LUNGS[0] + r * LUNGS[1] - 12.).abs() < 1e-10);
        let mut c = Chest {
            muscle_bias: 0.55,
            ..Chest::default()
        };
        let start = c.gas;
        for t in 0..24000 {
            if t % 192 == 0 {
                c.recruit(0.002, Drive::Muscle([0.5, 0.4, 0., 0.]), false, false);
            }
            c.step(1. / 96000., [0.; 2]);
        }
        let [l, r] = c.dome_mm();
        assert!(l > r + 3. && c.dome_activation[0] > c.dome_activation[1]);
        assert_eq!(c.gas, start);
        assert!((c.lung_volumes().iter().sum::<f64>() - c.volume()).abs() < 1e-12);
        assert!(c.fiber_mm()[0] < c.rest_path[0]);
    }

    #[test]
    fn muscles_and_seal() {
        let full = breathe(Drive::Muscle([1., 1., 0., 0.]), true);
        let blown = breathe(Drive::Muscle([0., 0., 0.4, 0.4]), true);
        let sealed = breathe(Drive::Muscle([0., 0., 0.4, 0.4]), false);
        assert!(full.exhaled_l < -0.4 && blown.exhaled_l > 0.8);
        assert!(sealed.alveolar > 10. && sealed.exhaled_l == 0.);
        assert!(full.mm()[0] > blown.mm()[0] && full.mm()[1] > blown.mm()[1]);
    }
}
