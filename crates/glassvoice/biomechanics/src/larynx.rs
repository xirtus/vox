//! Reduced laryngeal skeleton inspired by Titze & Hunter (2007).
//! Two rotational and two translational coordinates, symmetric across sides.
//! Each muscle produces tension along a path, not a commanded aperture.
//! The levers, inertias and force capacities are model estimates for a
//! 15 mm fold. Coordinates use radians and mm, tension N, moments N mm.
use crate::{
    folds::Posture,
    muscle::{active, loaded_force},
};
use chimera::math::{asin, cos, sin};

#[derive(Default, Clone, Copy, Debug)]
pub struct Joints {
    /// CT tilt, arytenoid adduction, medial slide, TA bulge.
    pub q: [f64; 4],
    v: [f64; 4],
    /// CT, TA, LCA, IA, PCA. Tensions in the reference-sized larynx.
    pub tension: [f64; 5],
    /// Recruitment after the inhalation reflex.
    pub activation: [f64; 5],
}

const THYROID: f64 = 14.;
const PROCESS: f64 = 4.6;
const REST: f64 = 14.7;

impl Joints {
    // Geometric inverse, used only when an external position command sets
    // the supports. Starting muscle mode from these joints avoids jumps.
    pub fn set_posture(&mut self, p: Posture) {
        let b = p.thickness_mm - 2.5 + 0.13 * (p.length_mm - REST);
        let y = 3.3 - p.rear_mm;
        let a = (2.65 - p.gap_mm - 0.19 * y - 0.5 * b) / (2. * PROCESS - 0.19 * 2.8);
        let adduction = asin(a.clamp(-0.52, 0.43));
        let slide = 0.5 * (y - 2.8 * sin(adduction));
        let tilt = asin(
            ((p.length_mm - REST - 0.5 * PROCESS * (cos(adduction) - 1.)) / THYROID)
                .clamp(-0.18, 0.39),
        );
        self.q = [tilt, adduction, slide, b];
        self.v = [0.; 4];
        self.tension = [0.; 5];
        self.activation = [0.; 5];
    }
    pub fn posture(&self, asymmetry: f64) -> Posture {
        let [tilt, adduction, slide, bulge] = self.q;
        let length = REST + THYROID * sin(tilt) + 0.5 * PROCESS * (cos(adduction) - 1.);
        Posture {
            length_mm: length.clamp(12.5, 19.5),
            gap_mm: (2.65 - 2. * PROCESS * sin(adduction) - 0.38 * slide - 0.5 * bulge)
                .clamp(-0.6, 6.),
            rear_mm: (3.3 - 2. * slide - 2.8 * sin(adduction)).clamp(0., 7.),
            thickness_mm: (2.5 + bulge - 0.13 * (length - REST)).clamp(1.85, 4.4),
            asymmetry,
        }
    }
    // Length and derivative of the same path. Virtual work gives Q = -Jᵀ F.
    // IA is a single transverse muscle spanning both arytenoids.
    pub(crate) fn paths(&self) -> [(f64, [f64; 4]); 5] {
        let [tilt, ang, x, b] = self.q;
        let (s, c) = (sin(ang), cos(ang));
        let (st, ct) = (sin(tilt), cos(tilt));
        [
            (18. - 12. * st, [-12. * ct, 0., 0., 0.]),
            (
                REST + THYROID * st + 0.5 * PROCESS * (c - 1.) - 0.56 * b,
                [THYROID * ct, -0.5 * PROCESS * s, 0., -0.56],
            ),
            (13. - 4.4 * s - 0.08 * x, [0., -4.4 * c, -0.08, 0.]),
            (14. - 2. * x, [0., 0., -2., 0.]),
            (17. + 4.1 * s + 0.75 * x, [0., 4.1 * c, 0.75, 0.]),
        ]
    }
    pub fn step(&mut self, dt: f64, mut excitation: [f64; 5], inhale: f64, opening_force: f64) {
        // Inspiratory recruitment releases adductors and drives abduction.
        excitation[2] *= 1. - inhale;
        excitation[3] *= 1. - inhale;
        excitation[4] += inhale * (0.92 - excitation[4]);
        self.activation = excitation;
        let sub = (dt * 2000.).ceil() as usize;
        let h = dt / sub as f64;
        for _ in 0..sub {
            let path = self.paths();
            let mut generalized = [0.; 4];
            // Parallel vocal ligament becomes stiffer at higher elongation.
            let extended = (self.posture(0.).length_mm - 16.2).max(0.);
            let passive = 0.024 * extended * extended;
            generalized[0] -= passive * THYROID * cos(self.q[0]);
            generalized[1] += passive * 0.5 * PROCESS * sin(self.q[1]);
            // Mean medial-surface reaction over the previous control period.
            generalized[1] -= opening_force * PROCESS * cos(self.q[1]);
            generalized[2] -= 0.19 * opening_force;
            generalized[3] -= 0.25 * opening_force;
            // Backward Euler for spring, damping and active muscle rate.
            let inertia = [0.00095, 0.00004, 0.000004, 0.0000015];
            let stiffness = [82., 19., 1.05, 0.32];
            let limits = [(-0.18, 0.39), (-0.52, 0.43), (-1.8, 1.85), (-0.25, 1.85)];
            let mut adm = [0.; 4];
            for k in 0..4 {
                let mass = inertia[k] / h;
                let spring = stiffness[k];
                let damper = spring * [0.012, 0.009, 0.009, 0.011][k];
                adm[k] = 1. / (mass + damper + h * spring);
                self.v[k] = (mass * self.v[k] + generalized[k] - spring * self.q[k]) * adm[k];
            }
            // Effective compliance seen by each contractile element. Solve
            // the five scalar implicit Hill equations by successive updates.
            // Explicit use of the previous shortening speed makes the small
            // arytenoid joints chatter even under a constant excitation.
            let optimal = [18., REST, 13., 14., 17.];
            let mut iso = [0.; 5];
            let mut compliance = [0.; 5];
            for (i, (length, jac)) in path.into_iter().enumerate() {
                iso[i] = excitation[i]
                    * [2.24, 0.94, 1.25, 0.84, 2.22][i]
                    * active(length / optimal[i], 0.);
                for k in 0..4 {
                    compliance[i] += jac[k] * jac[k] * adm[k] / optimal[i];
                    self.v[k] -= jac[k] * adm[k] * self.tension[i];
                }
            }
            for _ in 0..12 {
                let mut error = 0f64;
                for (i, (_, jac)) in path.into_iter().enumerate() {
                    let rate = jac.iter().zip(self.v).map(|(j, v)| j * v).sum::<f64>() / optimal[i];
                    let free = rate + compliance[i] * self.tension[i];
                    let next = loaded_force(iso[i], free, compliance[i]);
                    let change = next - self.tension[i];
                    self.tension[i] = next;
                    error = error.max(change.abs());
                    for k in 0..4 {
                        self.v[k] -= jac[k] * adm[k] * change;
                    }
                }
                if error < 1e-9 {
                    break;
                }
            }
            for (k, (min, max)) in limits.into_iter().enumerate() {
                let raw = self.q[k] + h * self.v[k];
                self.q[k] = raw.clamp(min, max);
                if self.q[k] != raw {
                    self.v[k] = 0.;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn activate(a: [f64; 5]) -> Joints {
        let mut j = Joints::default();
        for _ in 0..300 {
            j.step(0.002, a, 0., 0.);
        }
        assert!(
            j.v.iter().all(|v| v.abs() < 0.03),
            "drift at {a:?} -> {:?}",
            j.v
        );
        println!(
            "{a:.2?} -> {:.3?}, force {:.3?}, {:.3?}",
            j.q,
            j.tension,
            j.posture(0.)
        );
        j
    }
    #[test]
    fn virtual_work() {
        let mut j = Joints::default();
        j.set_posture(Posture::default());
        let p = j.posture(0.);
        assert!(
            (p.gap_mm - 0.24).abs() < 1e-9
                && (p.rear_mm - 0.24).abs() < 1e-9
                && (p.length_mm - 15.).abs() < 1e-9
        );
        for (i, (_, gradient)) in j.paths().into_iter().enumerate() {
            for (k, expected) in gradient.into_iter().enumerate() {
                let mut l = j;
                let mut r = j;
                l.q[k] -= 1e-6;
                r.q[k] += 1e-6;
                assert!(((r.paths()[i].0 - l.paths()[i].0) / 2e-6 - expected).abs() < 1e-7);
            }
        }
    }
    #[test]
    fn muscle_directions_and_reaction() {
        let resting = Joints::default().posture(0.);
        let [ct, ta, lca, ia, pca] = [0, 1, 2, 3, 4].map(|i| {
            let mut x = [0.; 5];
            x[i] = 0.8;
            activate(x).posture(0.)
        });
        assert!(ct.length_mm > resting.length_mm + 2.);
        assert!(
            ta.length_mm < resting.length_mm - 1. && ta.thickness_mm > resting.thickness_mm + 0.9
        );
        assert!(lca.gap_mm < resting.gap_mm - 1.5);
        assert!(ia.rear_mm < resting.rear_mm - 1.5);
        assert!(pca.gap_mm > resting.gap_mm + 1.5 && pca.rear_mm > resting.rear_mm + 1.5);
        let drive = [0.22, 0.34, 0.64, 0.84, 0.];
        let mut j = activate(drive);
        let p = j.posture(0.);
        for _ in 0..100 {
            j.step(0.002, drive, 0., 0.05);
        }
        assert!(j.posture(0.).gap_mm > p.gap_mm);
        for _ in 0..100 {
            j.step(0.002, drive, 1., 0.);
        }
        assert!(j.posture(0.).gap_mm > 4.);
    }
}
