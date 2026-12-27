//! Projected contact across both medial surfaces. This is a geometric
//! observation of the penalty model, not an electrical current simulation.
//! Use the same triangle diagonal and level spacing as head-model.ts, but
//! intersect the signed gaps before the renderer removes interpenetration.
use super::{Folds, STRIPS};

// Exact fraction of a triangle with a strictly negative, piecewise linear
// gap. A zero at just one vertex (e.g. the commissure) has zero measure.
#[inline]
fn covered(a: f64, b: f64, c: f64) -> f64 {
    let lo = a.min(b).min(c);
    let hi = a.max(b).max(c);
    if lo >= 0. {
        return 0.;
    }
    if hi <= 0. {
        return 1.;
    }
    let mid = a.min(b).max(a.max(b).min(c));
    if mid >= 0. {
        (lo / (lo - hi)) * (lo / (lo - mid))
    } else {
        1. - (hi / (hi - lo)) * (hi / (hi - mid))
    }
}

#[inline]
fn panel(a: f64, b: f64, c: f64, d: f64) -> f64 {
    0.5 * (covered(a, b, d) + covered(a, d, c))
}

impl Folds {
    /// Area on the sagittal projection, counted once for the pair in mm².
    /// Strip centers 0.1, 0.3, ..., 0.9 and the two boundary half-strips.
    /// No contribution from the body behind the cover or from the cartilages.
    pub fn contact_area_mm2(&self) -> f64 {
        let mut a = [0.; 3];
        let mut sum = 0.;
        for i in 0..=STRIPS {
            let b = if i == STRIPS {
                [self.posture.rear_mm * 1e-3; 3]
            } else {
                let rest = self.rest_levels(i);
                let [l, r] = self.strips[i];
                [0, 3, 1].map(|k| rest[k] + l.x[k] + r.x[k])
            };
            let w = if i == 0 || i == STRIPS { 0.5 } else { 1. };
            sum += w * if self.layered {
                (2. * panel(a[0], a[1], b[0], b[1]) + panel(a[1], a[2], b[1], b[2])) / 3.
            } else {
                panel(a[0], a[2], b[0], b[2])
            };
            a = b;
        }
        let p = self.physical_posture();
        sum * p.length_mm * p.thickness_mm / STRIPS as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sloping_contact_front_cuts_triangle_area_quadratically() {
        assert_eq!(covered(0., 0., 0.), 0.);
        assert_eq!(covered(0., 0., -1.), 1.);
        for (x, y, z) in [(-1., 3., 1.), (1., -1., 3.), (3., 1., -1.)] {
            assert_eq!(covered(x, y, z), 0.125);
            assert_eq!(covered(-x, -y, -z), 0.875);
        }
        assert!((panel(-1., 2., -1., 2.) - 1. / 3.).abs() < 1e-14);
    }

    #[test]
    fn projection_uses_the_whole_fold_and_preserves_area_under_scaling() {
        let mut folds = Folds::default();
        assert_eq!(folds.contact_area_mm2(), 0.);
        folds.posture.gap_mm = 0.;
        folds.posture.rear_mm = 0.;
        for strip in &mut folds.strips {
            strip[0].x = [-0.0003, -0.0003, 0., 0.0003];
        }
        assert_eq!(folds.contact_area_mm2(), 45.);
        folds.select_layers(true);
        for strip in &mut folds.strips {
            strip[0].x[3] = 0.0003;
        }
        // Half of the lower/upper panels, and triangles anchored at the
        // ends. The two end corrections cancel each other.
        assert!((folds.contact_area_mm2() - 22.5).abs() < 1e-12);
        folds.scale = 0.8;
        assert!((folds.contact_area_mm2() - 14.4).abs() < 1e-12);
        folds.strips[STRIPS / 2][0].x = [0.001; 4];
        assert!(folds.central_gaps().iter().all(|&g| g > 0.));
        assert!(folds.contact_area_mm2() > 0.);
    }
}
