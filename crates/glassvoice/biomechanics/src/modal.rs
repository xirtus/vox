//! Fixed-geometry 3D reference solver. Pressure and conjugate fluid momentum
//! evolve in an orthogonal basis of the actual 3D tetrahedral domain. The
//! acoustic inlet is bidirectional, never a recording or a formant filter.
use crate::tract::scans;
use chimera::math::{PI, sin, sqrt};
use serde::Deserialize;
use std::sync::OnceLock;

const N: usize = 32;
#[derive(Deserialize)]
pub(crate) struct Modes {
    pub k2: [f64; N],
    pub inlet: [f64; N],
    pub outlet: [f64; N],
    pub wall: [f64; N],
}
pub(crate) fn models() -> &'static [Modes] {
    static DATA: OnceLock<Vec<Modes>> = OnceLock::new();
    DATA.get_or_init(|| serde_json::from_str(include_str!("../data/modes.json")).unwrap())
}

pub struct Field {
    p: [f64; N], // Pa
    u: [f64; N], // conjugate staggered velocity times characteristic impedance
    s: [f64; N],
    decay: [f64; N],
    kick: [f64; N],
    inlet: [f64; N],
    outlet: [f64; N],
    pub below: f64, // input pressure at the supraglottal plane in Pa
    pub lips: f64,  // outlet pressure in Pa
    pub flow: f64,  // mL/s
    react: f64,
    mobility: f64,
    admittance: f64,
    compliance_inv: f64,
    gain: f64,
    pub index: usize,
}

impl Field {
    pub fn new(index: usize, fs: f64) -> Self {
        let mesh = &scans()[index];
        let modes = &models()[index];
        let dt = 1. / fs;
        let rho = 1.14;
        let c = 350.;
        // Flanagan parallel RL radiation at lips. Inertance in Pa s²/mL.
        let area = mesh.lips * 1e-6;
        let l = 8. * rho / (3. * PI * sqrt(PI * area)) * 1e-6;
        let r = 128. * rho * c / (9. * PI * PI * area) * 1e-6;
        let compliance_inv = rho * c * c * dt / mesh.volume;
        let gain = compliance_inv * modes.outlet.iter().map(|x| x * x).sum::<f64>();
        let s = modes.k2.map(|k2| 2. * sin(0.5 * c * 1000. * sqrt(k2) * dt));
        let loss = modes.wall.map(|w| dt * 0.5 * (w * c * 1000. / 500. + 50.));
        let decay = loss.map(|x| (1. - x) / (1. + x));
        let kick = std::array::from_fn(|i| s[i] / (1. + loss[i]));
        Self {
            index,
            p: [0.; N],
            u: [0.; N],
            s,
            decay,
            kick,
            inlet: modes.inlet,
            outlet: modes.outlet,
            below: 0.,
            lips: 0.,
            flow: 0.,
            react: 0.,
            mobility: dt / l,
            admittance: 1. / r + dt / (2. * l),
            compliance_inv,
            gain,
        }
    }
    /// Leapfrog in the interior. The parallel radiation load is solved implicitly
    /// as a scalar rank-one correction at the physical lip opening.
    pub fn step(&mut self, inlet_ml_s: f64) -> f64 {
        let mut free = 0.;
        let pulse = inlet_ml_s * self.compliance_inv;
        for i in 0..N {
            self.u[i] = self.decay[i] * self.u[i] + self.kick[i] * self.p[i];
            self.p[i] += self.inlet[i] * pulse - self.s[i] * self.u[i];
            free += self.p[i] * self.outlet[i];
        }
        let mid = (0.5 * (self.lips + free - self.gain * self.react))
            / (1. + 0.5 * self.gain * self.admittance);
        let out = self.react + self.admittance * mid;
        self.react += self.mobility * mid;
        self.lips = free - self.gain * out;
        self.below = 0.;
        for i in 0..N {
            self.p[i] -= self.outlet[i] * (out * self.compliance_inv);
            self.below += self.p[i] * self.inlet[i];
        }
        let y = out - self.flow;
        self.flow = out;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dc_continuity() {
        for i in 0..scans().len() {
            let mut f = Field::new(i, 96000.);
            let mut flow = 0.;
            for j in 0..48000 {
                f.step(100.);
                if j > 24000 {
                    flow += f.flow;
                }
            }
            assert!((flow / 23999. - 100.).abs() < 0.1, "{i}: {}", flow / 23999.);
        }
    }
}
