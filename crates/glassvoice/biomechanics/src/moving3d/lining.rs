//! Pressure-driven motion on equal-area bands of the vocal tract wall.
//!
//! Each band has the same mechanical impedance per unit area as the shared
//! lining. Their areas add up to the original mobile area. Acoustic pressure
//! does work on the tissue through the same surface integral that returns
//! displaced air to the pressure field. This is an internal load. Turning
//! off the wall microphone leaves the load in place.
use super::{Lining, Matrix, N, N_SCAN, Vector, dot, inverse, mul};

const BANDS: usize = 8;
type Flows = [f64; BANDS];
type Weights = [Vector; BANDS];
const BYTES: usize = BANDS * N * 4;
const DATA: &[u8; BYTES * N_SCAN] = include_bytes!("../../data/lining.bin");

// Surface pressure integrals from tools/anatomy/lining.py. Each average
// includes the uniform mode with coefficient 1, so a steady litre of air
// cannot disappear through cancellation of positive and negative modes.
fn weights(index: usize) -> Weights {
    let mut bytes = DATA[index * BYTES..(index + 1) * BYTES].chunks_exact(4);
    std::array::from_fn(|_| {
        std::array::from_fn(|_| {
            f32::from_le_bytes(bytes.next().unwrap().try_into().unwrap()) as f64
        })
    })
}

#[inline]
fn product(x: &Flows, y: &Flows) -> f64 {
    x.iter().zip(y).map(|(u, v)| u * v).sum()
}

pub(super) struct Surface {
    sense: Weights,
    flow: Flows,
    volume: Flows,
    free: Flows,
    // Exponential mean square of local volume velocity, for the 100 Hz
    // display only. Sampling instantaneous velocity would alias phonation.
    motion: Flows,
    shared: f64,
}

impl Surface {
    pub(super) fn new(index: usize) -> Self {
        Self {
            sense: weights(index),
            flow: [0.; BANDS],
            volume: [0.; BANDS],
            free: [0.; BANDS],
            motion: [0.; BANDS],
            shared: 0.,
        }
    }

    pub(super) fn shared_motion(&mut self, q: f64, dt: f64) {
        let per_band = q / BANDS as f64;
        self.shared += (dt * 100.) * (per_band * per_band - self.shared);
    }

    pub(super) fn rms(&self, active: bool) -> Flows {
        if active {
            self.motion.map(chimera::math::sqrt)
        } else {
            [chimera::math::sqrt(self.shared); BANDS]
        }
    }

    pub(super) fn rotate(&mut self, r: &Matrix) {
        for b in &mut self.sense {
            *b = mul(r, b);
        }
    }

    pub(super) fn approach(&mut self, index: usize, fraction: f64) {
        for (band, target) in self.sense.iter_mut().zip(weights(index)) {
            for (v, y) in band.iter_mut().zip(target) {
                *v = *v * (1. - fraction) + fraction * y;
            }
        }
    }

    // Eliminate the eight simultaneous wall flows before the nonlinear
    // lip solve. Return the pressure reduction at a closed mouth and its
    // sensitivity to the outgoing lip flow, in Pa and Pa/(mL/s).
    #[inline]
    pub(super) fn load(&mut self, a: &Operator, p: &Vector) -> (f64, f64) {
        let forces = std::array::from_fn(|i| {
            dot(&a.sense[i], p) + a.inertia * self.flow[i] - a.stiffness * self.volume[i]
        });
        for (i, row) in a.admittance.iter().enumerate() {
            self.free[i] = product(row, &forces);
        }
        (product(&a.lip, &self.free), product(&a.lip, &a.feedback))
    }

    #[inline]
    pub(super) fn advance(&mut self, a: &Operator, p: &mut Vector, out: f64, dt: f64) -> f64 {
        let mut total = 0.;
        for j in 0..BANDS {
            let q = self.free[j] - a.feedback[j] * out;
            self.flow[j] = q;
            self.motion[j] += (dt * 100.) * (q * q - self.motion[j]);
            self.volume[j] += dt * q;
            total += q;
            for (sample, response) in p.iter_mut().zip(&a.wave[j]) {
                *sample -= response * q;
            }
        }
        total
    }
}

#[derive(Clone, Default)]
pub(super) struct Operator {
    pub(super) active: bool,
    sense: Weights,
    wave: Weights,
    admittance: [Flows; BANDS],
    lip: Flows,
    feedback: Flows,
    inertia: f64,
    stiffness: f64,
}

impl Operator {
    pub(super) fn assemble(
        &mut self,
        surface: &mut Surface,
        lining: Option<&Lining>,
        locality: f64,
        inv: &Matrix,
        g: f64,
        [mean, outlet]: [&Vector; 2],
    ) {
        let Some(wall) = lining.filter(|_| locality > 1e-7) else {
            if self.active {
                surface.shared = surface.motion.iter().sum::<f64>() / BANDS as f64;
            }
            self.active = false;
            return;
        };
        let n = BANDS as f64;
        if !self.active {
            surface.motion.fill(surface.shared);
            surface.flow.fill(wall.flow / n);
            surface.volume.fill(wall.volume / n);
        }
        self.active = true;
        self.inertia = wall.inertia * n;
        self.stiffness = wall.stiffness * n;
        // Let B average pressure at the walls, and E = g M^-1 B^T.
        // The new pressure is p_free - E q - radiation * q_lips.
        // Backward Euler gives (Z + B E) q = B p_free + memory
        // - B radiation * q_lips. Factor once per geometry update.
        let mut system = [[0.; BANDS]; BANDS];
        for i in 0..BANDS {
            let b = std::array::from_fn(|k| mean[k] + locality * (surface.sense[i][k] - mean[k]));
            self.sense[i] = b;
            self.wave[i] = mul(inv, &b).map(|x| x * g);
            self.lip[i] = dot(outlet, &self.wave[i]);
            for j in 0..=i {
                system[i][j] = dot(&b, &self.wave[j]);
            }
            system[i][i] += n * wall.impedance;
        }
        self.admittance = inverse(system);
        self.feedback = self.admittance.map(|row| product(&row, &self.lip));
    }

    pub(super) fn rotate(&mut self, r: &Matrix) {
        if self.active {
            for x in self.sense.iter_mut().chain(self.wave.iter_mut()) {
                *x = mul(r, x);
            }
        }
    }

    // Follow the same substep clock as the moving inlet and lips. The
    // mechanical state is attached to bands, independent of modal coordinates.
    pub(super) fn apply(&mut self, other: &Self, f: &impl Fn(f64, f64) -> f64) {
        if !self.active {
            return;
        }
        fn zip<const K: usize>(x: &mut [f64; K], y: &[f64; K], f: &impl Fn(f64, f64) -> f64) {
            for i in 0..K {
                x[i] = f(x[i], y[i]);
            }
        }
        for i in 0..BANDS {
            zip(&mut self.sense[i], &other.sense[i], f);
            zip(&mut self.wave[i], &other.wave[i], f);
            zip(&mut self.admittance[i], &other.admittance[i], f);
        }
        zip(&mut self.lip, &other.lip, f);
        zip(&mut self.feedback, &other.feedback, f);
        self.inertia = f(self.inertia, other.inertia);
        self.stiffness = f(self.stiffness, other.stiffness);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{moving3d::MovingField, tract::Shape};

    #[test]
    fn surface_quadrature_preserves_uniform_pressure_and_resolves_local_loads() {
        for index in 0..N_SCAN {
            let bands = weights(index);
            assert!(bands.iter().flatten().all(|v| v.is_finite()));
            assert!(bands.iter().all(|b| b[0] == 1.));
            // The first non-constant mode has opposite signs along the airway.
            assert!(bands.iter().any(|b| b[1] < 0.) && bands.iter().any(|b| b[1] > 0.));
        }
    }

    #[test]
    fn simultaneous_lip_and_wall_solve_pays_for_tissue_energy_and_dissipation() {
        for index in [1, 3, 5, 15, 22, 25, 27, 43] {
            let mut air = MovingField::new(index, 96000.);
            let mut shape = Shape::new(index);
            shape.wall_locality = 1.;
            shape.area[10] *= 0.58;
            air.deform(&shape, 192);
            let op = &air.op;
            let a = &op.bands;
            let wall = air.lining.as_ref().unwrap();
            let dt = air.step;
            let q0 = std::array::from_fn(|i| (i as f64 - 3.1) * 0.2);
            let x0 = std::array::from_fn(|i| (i as f64 - 4.8) * 0.0001);
            let mut p = std::array::from_fn(|i| 48. / (i as f64 + 1.));
            let surface = &mut air.surface;
            surface.flow = q0;
            surface.volume = x0;
            let (relief, slope) = surface.load(a, &p);
            assert!(slope >= 0. && slope < op.gain);
            let out = 91.;
            let predicted = dot(&op.outlet, &p) - relief - (op.gain - slope) * out;
            let total = surface.advance(a, &mut p, out, dt);
            for (v, r) in p.iter_mut().zip(op.radiate) {
                *v -= out * r;
            }
            assert!((dot(&op.outlet, &p) - predicted).abs() < 1e-9);
            assert!((total - surface.flow.iter().sum::<f64>()).abs() < 1e-10);
            let m = dt * a.inertia;
            let k = a.stiffness;
            let r = BANDS as f64 * wall.impedance - a.inertia - dt * k;
            assert!(r > 0.);
            for i in 0..BANDS {
                let pressure = dot(&a.sense[i], &p);
                let x = surface.volume[i];
                let q = surface.flow[i];
                let kinetic = 0.5 * m * (q * q - q0[i] * q0[i]);
                let elastic = 0.5 * k * (x * x - x0[i] * x0[i]);
                // Backward Euler dissipates an additional nonnegative term.
                let loss = dt * r * q * q
                    + 0.5 * m * (q - q0[i]) * (q - q0[i])
                    + 0.5 * k * (x - x0[i]) * (x - x0[i]);
                let work = dt * pressure * q;
                assert!(
                    (work - kinetic - elastic - loss).abs() < 1e-12,
                    "{index}/{i}"
                );
            }
        }
    }

    #[test]
    fn local_motion_needs_no_wall_microphone_and_is_not_a_leak() {
        for i in [1, 3, 5, 23, 25, 27] {
            let mut shape = Shape::new(i);
            shape.wall_locality = 1.;
            let mut a = MovingField::frozen(i, 96000., &shape, None);
            let mut shared = MovingField::new(i, 96000.);
            let mut diff = 0.;
            let mut sum = 0.;
            for n in 0..24000 {
                a.step(133., 33.);
                if n < 960 {
                    shared.step(133., 33.);
                    diff += (shared.below - a.below).abs();
                }
                if n >= 12000 {
                    sum += a.flow;
                }
            }
            assert!(diff > 1.);
            assert!((sum / 12000. - 100.).abs() < 0.05);
            assert!((a.surface.volume.iter().sum::<f64>() - a.lining_motion().0).abs() < 1e-10);
            // No activity for a rigid cast, even if a saved pose enabled it.
            let mut cast = MovingField::rigid_pose(i, 96000., &shape, None);
            let mut reference = MovingField::rigid(i, 96000.);
            for n in 0..160 {
                let u = if n == 0 { 12. } else { 0. };
                assert_eq!(cast.step(u, 0.), reference.step(u, 0.));
            }
        }
    }
}
