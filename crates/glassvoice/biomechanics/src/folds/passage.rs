//! Constriction along the length of the moving folds. Use the same signed
//! triangular cover as contact.rs. At each longitudinal position a narrow
//! parallel slit runs through the depth of the cover. Integrate its minimum
//! open width and its cube for kinetic area and viscous conductance.
//! This is still a single aerodynamic port with common end pressures.

/// Integrals of max(h, 0) and max(h, 0)^3 on a linear interval.
#[inline]
fn segment(a: f64, b: f64, length: f64) -> [f64; 2] {
    if a <= 0. && b <= 0. {
        return [0.; 2];
    }
    let fraction = if a < 0. {
        b / (b - a)
    } else if b < 0. {
        a / (a - b)
    } else {
        1.
    };
    let x = a.max(0.);
    let y = b.max(0.);
    let area = 0.5 * length * fraction * (x + y);
    [area, 0.5 * area * (x * x + y * y)]
}

#[inline]
fn lowest(h: [f64; 3]) -> usize {
    if h[0] <= h[1] && h[0] <= h[2] {
        0
    } else if h[1] <= h[2] {
        1
    } else {
        2
    }
}

/// One panel of unit length between two successive stations. Signed gaps
/// are in inferior, intermediate, superior order. A section at fraction t
/// cuts three horizontal edges and two diagonals. The latter run from
/// a[k] to b[k+1], the same diagonal as the projected contact triangles.
/// For the two lines sharing a start, only the lower end can set the
/// minimum. Thus five candidates reduce to three straight lines.
#[inline]
pub(super) fn passage(a: [f64; 3], b: [f64; 3]) -> [f64; 2] {
    let b = [b[0].min(b[1]), b[1].min(b[2]), b[2]];
    let i = lowest(a);
    let j = lowest(b);
    if i == j || a[i] == a[j] || b[i] == b[j] {
        return segment(a[i], b[j], 1.);
    }
    // The two end minima exchange places at t. A third line matters
    // only if it passes below their intersection. Differences in the
    // denominators then have the same sign, even near a tied minimum.
    let k = 3 - i - j;
    let x = a[j] - a[i];
    let t = x / (x + (b[i] - b[j]));
    let y = a[i] + (b[i] - a[i]) * t;
    if a[k] >= a[j] || b[k] >= b[i] || y <= a[k] + (b[k] - a[k]) * t {
        let p = segment(a[i], y, t);
        let q = segment(y, b[j], 1. - t);
        return [p[0] + q[0], p[1] + q[1]];
    }
    let left = a[k] - a[i];
    let right = b[k] - b[j];
    let lo = left / (left + (b[i] - b[k]));
    let hi = (a[j] - a[k]) / ((a[j] - a[k]) + right);
    let p0 = a[i] + lo * (b[i] - a[i]);
    let p1 = b[j] + (1. - hi) * (a[j] - b[j]);
    let p = segment(a[i], p0, lo);
    let q = segment(p0, p1, (hi - lo).max(0.));
    let r = segment(p1, b[j], 1. - hi);
    [p[0] + q[0] + r[0], p[1] + q[1] + r[1]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folds::Folds;

    #[test]
    fn a_contact_front_can_close_inside_a_panel_or_leave_an_interior_opening() {
        assert_eq!(passage([2.; 3], [2.; 3]), [2., 8.]);
        assert_eq!(passage([1.; 3], [-1.; 3]), [0.25, 0.125]);
        // The inferior edge closes on the left, the superior edge on
        // the right. Both centers report zero flow. With an open middle
        // layer the diagonal edges still leave a triangular passage.
        assert_eq!(passage([0., 2., 2.], [2., 2., 0.]), [0.5, 0.25]);
        // Move the right contact to the intermediate edge. The diagonal
        // from the first inferior edge now blocks the whole panel.
        assert_eq!(passage([0., 2., 2.], [2., 0., 2.]), [0., 0.]);
    }

    #[test]
    fn compare_with_independent_sections_through_both_triangles() {
        let mut seed = 512566u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 28) as f64 / 4. - 1.25
        };
        const N: usize = 4096;
        for _ in 0..1000 {
            let a = [draw(), draw(), draw()];
            let b = [draw(), draw(), draw()];
            let [area, cube] = passage(a, b);
            let mut measured = 0.;
            let mut cubic = 0.;
            for i in 0..N {
                let t = (i as f64 + 0.5) / N as f64;
                let edge = |x, y| a[x] * (1. - t) + b[y] * t;
                let h = edge(0, 0)
                    .min(edge(1, 1))
                    .min(edge(2, 2))
                    .min(edge(0, 1))
                    .min(edge(1, 2))
                    .max(0.);
                measured += h;
                cubic += h * h * h;
            }
            assert!((measured / N as f64 - area).abs() < 2e-7, "{a:?}, {b:?}");
            assert!((cubic / N as f64 - cube).abs() < 3e-6, "{a:?}, {b:?}");
        }
    }

    #[test]
    fn both_anchors_and_posterior_path_enter_the_port_once() {
        let mut f = Folds::default();
        f.cover_model(2., true);
        f.posture.gap_mm = 0.;
        f.posture.rear_mm = 0.;
        for strip in &mut f.strips {
            strip[0].x = [0.001; 4];
        }
        // Five points at 1 mm. Two end ramps each span 10% of the length.
        let area = f.step(0., 0., 0.);
        assert!((area - 0.135).abs() < 1e-12);
        // Mean width = 0.9 mm. Mean cube = 0.85 mm³.
        let w = f.hydraulic_width_cm;
        assert!((w * w - 1.5 * 1.5 * 0.9 * 0.9 * 0.9 / 0.85).abs() < 1e-12);
        f.scale = 0.8;
        assert!((f.step(0., 0., 0.) / area - 0.64).abs() < 1e-12);
        assert!((f.hydraulic_width_cm / w - 0.8).abs() < 1e-12);
        f.scale = 1.;
        f.posture.rear_mm = 1.;
        // Remove the resting width to isolate the rear anchor and port.
        for i in 0..super::super::STRIPS {
            f.strips[i][0].x = [-f.resting_width(i); 4];
        }
        assert!((f.step(0., 0., 0.) - 0.15 * (0.05 + 0.085)).abs() < 1e-12);
    }

    #[test]
    fn changing_a_running_voice_moves_the_geometry_without_resetting_the_tissue() {
        let mut f = Folds::default();
        f.cover_model(1., true);
        f.strips[1][1].x[3] = -0.00031;
        f.cover_model(2., false);
        assert_eq!(f.strips[1][1].x[3], -0.00031);
        assert_eq!(f.surface_fraction, 0.);
        for _ in 0..480 {
            f.step(1. / 96000., 700., 20.);
        }
        assert!((f.surface_fraction - 0.5).abs() < 1e-10);
        f.cover_model(1., false);
        for _ in 0..481 {
            f.step(1. / 96000., 700., 20.);
        }
        assert_eq!(f.surface_fraction, 0.);
    }
}
