//! Near incompressibility for a coarse muscular hydrostat. Solve one
//! pressure constraint on the whole organ. Constraining every linear
//! tetrahedron to exactly constant volume would also suppress shear.
//! A local unilateral limit resists collapse under opposed commands.
use super::{Boundary, COUNT, Tongue, V, ZERO};

// Six times the signed volume and its four position gradients.
fn gradient([a, b, c, d]: [V; 4]) -> (f64, [V; 4]) {
    let (u, v, w) = (b - a, c - a, d - a);
    let (p, q, r) = (v.cross(w), w.cross(u), u.cross(v));
    (u.dot(p), [ZERO - p - q - r, p, q, r])
}

impl Tongue {
    // The force pass sees positions from the start of its substep.
    // Sample the actual displaced geometry once per control block.
    pub(crate) fn measure_volume(&mut self) {
        let mut sum = 0.;
        let mut least = 1f64;
        for t in &self.tets {
            let vol = gradient(t.n.map(|i| self.x[i])).0 / 6.;
            sum += vol;
            least = least.min(vol / t.volume);
        }
        self.volume_ratio = sum * 1e6 / self.rest_ml;
        self.min_j = least;
    }

    pub(super) fn preserve_volume(&mut self, b: &Boundary, dt: f64) -> f64 {
        let mut grad = [ZERO; COUNT];
        let mut sum = 0.;
        let mut squeezed = false;
        const LOWER: f64 = 6. * 0.74;
        for t in &self.tets {
            let (vol, g) = gradient(t.n.map(|i| self.x[i]));
            sum += vol;
            squeezed |= vol < LOWER * t.volume;
            for (i, v) in t.n.into_iter().zip(g) {
                grad[i] += v;
            }
        }
        // Linearized volume equation. Move by inverse lumped mass. The
        // same displacement contributes to velocity and tissue damping.
        let den = grad
            .iter()
            .zip(self.mass)
            .map(|(g, m)| g.dot(*g) / m)
            .sum::<f64>();
        let multiplier = (self.rest_ml * 6e-6 - sum) / den.max(1e-18);
        let rate = 1. / dt;
        for (i, g) in grad.into_iter().enumerate() {
            let dx = g * (multiplier / self.mass[i]);
            self.x[i] += dx;
            self.v[i] += dx * rate;
        }
        if squeezed {
            self.resist_collapse(b, dt, LOWER)
        } else {
            0.
        }
    }

    pub(super) fn resist_collapse(&mut self, b: &Boundary, dt: f64, limit: f64) -> f64 {
        let rate = 1. / dt;
        let normal = self.stop.normal;
        let origin = self.origins[2] + b.supports[1];
        let mut reaction = 0.;
        for t in self.tets.iter().chain(self.tets.iter().rev()) {
            let x = t.n.map(|i| self.x[i]);
            let (vol, g) = gradient(x);
            let lower = t.volume * limit;
            if vol >= lower {
                continue;
            }
            let mut den = 0.;
            let mut max_sq = 0f64;
            let mut blocked = 0.;
            // A force into a closed contact cannot expand the element.
            // The rejected normal force is supported by the hyoid.
            let available = std::array::from_fn::<_, 4, _>(|k| {
                let d = (x[k] - origin).dot(normal) - self.stop.gap;
                let split = if d < 0.00018 {
                    g[k].dot(normal).min(0.)
                } else {
                    0.
                };
                let free = g[k] - normal * split;
                blocked -= split;
                let correction = free * (1. / self.mass[t.n[k]]);
                den += free.dot(correction);
                max_sq = max_sq.max(correction.dot(correction));
                correction
            });
            if den <= 1e-18 {
                continue;
            }
            let mut lambda = (lower - vol) / den;
            // Bound the linearization step with a shared factor. Independent
            // vertex clips could inject momentum into a free element.
            if lambda * lambda * max_sq > 0.00016 * 0.00016 {
                lambda = 0.00016 / chimera::math::sqrt(max_sq);
            }
            for (i, p) in t.n.into_iter().zip(available) {
                let dx = p * lambda;
                self.x[i] += dx;
                self.v[i] += dx * rate;
            }
            reaction += blocked * lambda;
        }
        reaction * rate * rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tract::Transition;

    #[test]
    fn signed_volume_gradient_matches_all_twelve_differences() {
        let x = [
            V(0.4, -0.2, 0.3),
            V(1., 0., 0.),
            V(0., 1.2, 0.),
            V(0., 0., 0.7),
        ];
        let (v, g) = gradient(x);
        assert!(v > 0.);
        for (i, derivative) in g.into_iter().enumerate() {
            for axis in [V(1., 0., 0.), V(0., 1., 0.), V(0., 0., 1.)] {
                let h = 1e-5;
                let mut p = x;
                p[i] += axis * h;
                let estimate = (gradient(p).0 - v) / h;
                assert!((estimate - derivative.dot(axis)).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn pressure_and_contact_return_the_whole_normal_impulse() {
        let mut t = Tongue::new(23);
        t.register(&Transition::new(23), true, true);
        let n = t.stop.normal;
        let dt = 0.00025;
        let b = Boundary {
            supports: [ZERO, n * 0.002],
            gap_mm: [[100.; super::super::NZ]; super::super::NX],
            ..Boundary::default()
        };
        t.v.fill(n * (-0.11));
        let before = t.v;
        t.contact_pressure(&b, dt);
        let mut balance = t.bone_load() * dt;
        assert!(t.bone_load().dot(n) < -0.1);
        for (i, v) in before.into_iter().enumerate() {
            balance += (t.v[i] - v) * t.mass[i];
        }
        assert!(balance.len() < 1e-12, "{balance:?}");
        assert!(t.root_contact(b.supports[1])[1] >= -1e-6);
    }
}
