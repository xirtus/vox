//! An optional stochastic closure for unresolved throat velocity fluctuations.
//! This is a force on the cover, separate from the radiating noise source.
//! The relative intensity and correlation length are exploratory parameters.
use crate::folds::Folds;
use chimera::{
    math::{Rng, smoothstep, sqrt},
    physics::{NU, RE_CRIT, RHO},
};

pub(crate) struct Jet {
    rng: Rng,
    state: f64,
}
impl Jet {
    pub fn new(seed: u32) -> Self {
        Self {
            rng: Rng::new(0xb57a_38c5 ^ seed),
            state: 0.,
        }
    }
    /// Previous staggered flow and aperture, in cm³/s and cm². The
    /// change in kinetic pressure is rho v v' to first order. Positive
    /// velocity fluctuations lower the pressure acting on the tissue.
    pub fn load(&mut self, dt: f64, flow: f64, folds: &Folds, drop: f64, intensity: f64) -> f64 {
        let a = folds.area_cm2;
        if intensity <= 0. || a <= 1e-6 || flow * drop <= 0. {
            self.state = 0.;
            return 0.;
        }
        let w = folds.hydraulic_width_cm.max(1e-4);
        let speed = flow.abs() / a;
        let re = 2. * flow.abs() / (NU * (w + a / w));
        let onset = smoothstep(0.5 * RE_CRIT, 1.5 * RE_CRIT, re);
        if onset <= 0. {
            self.state = 0.;
            return 0.;
        }
        // Random velocity with a one-fold-thickness convection time.
        // Backward Euler decay, normalized innovations for unit variance.
        let travel = 0.1 * folds.posture.thickness_mm * folds.scale;
        let z = travel / (travel + speed * dt);
        self.state = z * self.state + sqrt(3. * (1. - z * z)) * self.rng.bipolar();
        // CGS -> Pa. No fluctuating load on a choked, stagnant or
        // reversing jet. Bound the contribution near rapid closures.
        let pressure = 0.05 * RHO * speed * speed;
        -onset * pressure.min(drop.abs()) * (2. * intensity * self.state).clamp(-0.75, 0.75)
    }
}

/// A compact source at the first transverse cut above the glottis.
/// This estimates fluctuations in the axial momentum lost as an exhaled
/// jet expands. It is a stochastic closure, not a resolved vortex field.
pub(crate) struct Wake {
    rng: Rng,
    small: f64,
    large: f64,
    hp: f64,
    lp: f64,
    hp_hz_cache: f64,
    hp_a_cache: f64,
    lp_hz_cache: f64,
    lp_a_cache: f64,
    dt_cache: f64,
}

impl Wake {
    pub fn new(seed: u32) -> Self {
        Self {
            rng: Rng::new(0x3c09_0251 ^ seed),
            small: 0.,
            large: 0.,
            hp: 0.,
            lp: 0.,
            hp_hz_cache: -1.,
            hp_a_cache: 0.,
            lp_hz_cache: -1.,
            lp_a_cache: 0.,
            dt_cache: -1.,
        }
    }

    /// Difference between two convected scales of one random field. For
    /// retention a and b and unit-variance input, the stationary variance
    /// of the difference is 2 (a-b)² / ((1+a)(1+b)(1-ab)). Normalize
    /// here so changing the acoustic time step does not change the drive.
    #[inline]
    fn eddies(&mut self, dt: f64, travel: f64) -> f64 {
        let a = travel / (travel + 3. * dt);
        let b = travel / (travel + 0.4 * dt);
        let w = sqrt(3.) * self.rng.bipolar();
        self.small += (1. - a) * (w - self.small);
        self.large += (1. - b) * (w - self.large);
        let norm = sqrt(0.5 * (1. + a) * (1. + b) * (1. - a * b));
        ((self.small - self.large) * norm / (b - a).max(1e-8)).clamp(-3., 3.)
    }

    /// Drop and result in Pa. Slit dimensions in cm, flow in mL/s.
    #[inline]
    pub fn pressure(
        &mut self,
        dt: f64,
        flow: f64,
        folds: &Folds,
        drop: f64,
        receiver: f64,
        level: f64,
    ) -> f64 {
        self.pressure_shaped(dt, flow, folds, drop, receiver, level, 0., 0.)
    }

    /// Full-band 48 kHz glottal wake with optional posterior chink bypass area (cm²)
    /// and rumble-free convective eddy shaping when `clarity > 0` (`clarity == 0` and
    /// `chink_area == 0` are bit-exact with `pressure`).
    #[inline]
    pub fn pressure_shaped(
        &mut self,
        dt: f64,
        flow: f64,
        folds: &Folds,
        drop: f64,
        receiver: f64,
        level: f64,
        clarity: f64,
        chink_area: f64,
    ) -> f64 {
        let area = folds.area_cm2 + chink_area;
        let fullband = clarity > 0. || chink_area > 0.;
        if level <= 0.
            || area <= 1e-6
            || (!fullband && receiver <= area)
            || (fullband && receiver <= 1e-6)
            || flow <= 0.
            || drop <= 0.
        {
            self.small = 0.;
            self.large = 0.;
            self.hp = 0.;
            self.lp = 0.;
            return 0.;
        }
        let width = folds.hydraulic_width_cm.max(1e-4);
        let diameter = 2. * area / (width + area / width);
        let speed = flow / area;
        let re = speed * diameter / NU;
        let onset = smoothstep(0.5 * RE_CRIT, 1.5 * RE_CRIT, re);
        let raw_travel = diameter / speed;
        let chink_w = (chink_area / 0.06).min(1.);
        let travel = if chink_area > 0. && clarity > 0. {
            // Real human glottal/ventricular whisper shear layer rolls off warmly
            // above ~1.2 kHz so after +6 dB/oct lip radiation, F1/F2/F3 formants
            // carry rich human vowel body rather than thin high-frequency hiss.
            raw_travel.clamp(4.5e-4, 9.5e-4)
        } else if clarity > 0. {
            raw_travel.min(2.8e-4)
        } else {
            raw_travel
        };
        let eddy_raw = self.eddies(dt, travel);
        let eddy = if clarity > 0. {
            if dt != self.dt_cache {
                self.dt_cache = dt;
                self.hp_hz_cache = -1.;
                self.lp_hz_cache = -1.;
            }
            let hp_hz = if chink_area > 0. {
                110. + 60. * clarity.min(1.5)
            } else {
                160. + 140. * clarity.min(1.5)
            };
            if hp_hz != self.hp_hz_cache {
                self.hp_hz_cache = hp_hz;
                self.hp_a_cache = 1. - chimera::math::exp(-2. * chimera::math::PI * hp_hz * dt);
            }
            self.hp += self.hp_a_cache * (eddy_raw - self.hp);
            let mut e = eddy_raw - self.hp;
            if chink_area > 0. {
                // Warm convective turbulence roll-off (~1.6 kHz) matching human
                // whispered breath (-6 dB/oct above F2 after lip diffraction).
                let lp_hz = 1550. + 550. * (1. - chink_w);
                if lp_hz != self.lp_hz_cache {
                    self.lp_hz_cache = lp_hz;
                    self.lp_a_cache = 1. - chimera::math::exp(-2. * chimera::math::PI * lp_hz * dt);
                }
                self.lp += self.lp_a_cache * (e - self.lp);
                e = self.lp * 2.1;
            }
            e * (1. + 0.35 * clarity.min(1.5))
        } else {
            eddy_raw
        };
        // rho Q (U_slit - U_airway) / A_airway. CGS -> Pa. Limit the
        // dynamic head by the driving pressure near contact. In full-band
        // whisper mode (abducted folds or posterior chink), the jet expands
        // past the ventricular/false folds into the wider pharynx rather than
        // shutting off when glottal area approaches the epilarynx inlet.
        let eff_receiver = if fullband {
            receiver.max(area * 1.45)
        } else {
            receiver
        };
        let ratio = area / eff_receiver;
        let dyn_head = if chink_area > 0. && clarity > 0. {
            // During open-glottis / chink whisper, shear turbulence scales with
            // transglottal + ventricular pressure drop even when folds are abducted.
            (0.1 * RHO * speed * speed)
                .max(0.55 * chink_w * drop)
                .min(2. * drop)
        } else {
            (0.1 * RHO * speed * speed).min(2. * drop)
        };
        let momentum = dyn_head * ratio * (1. - ratio);
        // Posterior cartilaginous chink whisper is ~-20 dB below voiced speech
        // (rms ~0.006-0.012), cleanly above moving-geometry acoustic floor.
        let gain = if fullband {
            0.02 * (1. + 18.0 * chink_w * chink_w)
        } else {
            0.02
        };
        level * gain * onset * momentum * eddy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_wake_needs_an_open_expanding_exhaled_jet() {
        let mut j = Wake::new(5);
        let mut a = Folds::default();
        let dt = 1. / 96000.;
        assert_eq!(j.pressure(dt, 400., &a, 900., 1., 1.), 0.);
        a.area_cm2 = 0.12;
        a.hydraulic_width_cm = 1.5;
        for (q, drop, throat, level) in [
            (400., 900., 1., 0.),
            (400., 900., 0.12, 1.),
            (410., 0., 1., 1.),
            (0., 900., 1., 1.),
            (12., 900., 1., 1.),
            (-400., -900., 1., 1.),
        ] {
            assert_eq!(j.pressure(dt, q, &a, drop, throat, level), 0.);
        }
        let v = j.pressure(dt, 410., &a, 900., 1., 1.);
        assert!(v != 0. && v.abs() <= 0.06 * 1800. * 0.12 * 0.88);
    }

    #[test]
    fn sampling_clock_does_not_set_the_fluctuation_power() {
        for fs in [88200., 96000., 192000., 384000.] {
            let mut j = Wake::new(1524);
            let n = fs as usize;
            let mut mean = 0.;
            let mut power = 0.;
            for _ in 0..n {
                let x = j.eddies(1. / fs, 0.000059);
                mean += x;
                power += x * x;
            }
            assert!(mean.abs() < 0.002 * fs);
            assert!((power / fs - 1.).abs() < 0.05, "{fs} Hz {}", power / fs);
        }
    }

    #[test]
    fn stagnant_or_smooth_flow_cannot_apply_a_fluctuating_load() {
        let mut j = Jet::new(1);
        let mut a = Folds::default();
        let dt = 1. / 96000.;
        assert_eq!(j.load(dt, 400., &a, 900., 0.2), 0.);
        a.area_cm2 = 0.1;
        assert_eq!(j.load(dt, 400., &a, 900., 0.), 0.);
        assert_eq!(j.load(dt, 20., &a, 900., 0.2), 0.);
        assert_eq!(j.load(dt, -400., &a, 900., 0.2), 0.);
        let v = j.load(dt, 400., &a, 900., 0.2);
        assert!(v.abs() > 0. && v.abs() <= 675.);
    }
}
