//! Optional cross-section targets for acoustic inversion. These describe
//! effective air space left after the biomechanical deformation. They
//! are not forces, position measurements, or observations of a muscle.
//! Applying them here makes both the captured geometry and the load
//! seen by the folds change in the very same simulation.
use super::{PER_SPEAKER, SECTIONS, scans};
use crate::lips::CHANNEL;
use chimera::math::exp;

#[derive(Clone, Default)]
pub(super) struct Contour {
    target: [f64; SECTIONS],
    drive: [f64; SECTIONS],
    offset: [f64; SECTIONS],
}

impl Contour {
    pub(super) fn set(&mut self, section: usize, value: f64) -> bool {
        if !(1..CHANNEL).contains(&section) || !value.is_finite() {
            return false;
        }
        self.target[section] = value.clamp(-1.1, 1.1);
        true
    }

    // Two poles on the 500 Hz control clock. The ordinary wall speed
    // bound in Shape::deform_guided still governs the final area.
    pub(super) fn advance(&mut self) {
        for i in 1..CHANNEL {
            self.drive[i] += 0.26 * (self.target[i] - self.drive[i]);
            self.offset[i] += 0.26 * (self.drive[i] - self.offset[i]);
        }
    }

    pub(super) fn area(&self, head: usize, section: usize, free: f64) -> f64 {
        let offset = self.offset[section];
        if offset == 0. || free <= 0. {
            return free;
        }
        let proposed = free * exp(offset);
        if proposed <= free {
            return proposed;
        }
        // The scans are held vowels, so using the smallest observed
        // opening as a floor would erase closures. Bound only *added*
        // widening. Never cut back an opening the muscles already made.
        let start = head * PER_SPEAKER;
        let maximum = scans()[start..start + PER_SPEAKER]
            .iter()
            .map(|pose| pose.area[section])
            .fold(free, f64::max);
        proposed.min(maximum)
    }
}

/// Top-6 orthonormal PCA eigenmodes of the 22 MRI log-area shapes (stations 1..31),
/// scaled so +/-1.0 (+/-100%) spans 1.35x the full observed MRI excursion (97.8% variance).
pub(super) const TRACT_MODES: [[f64; 30]; 6] = [
    [0.026059, 0.177538, 0.025242, -0.300890, -0.013252, 0.992732, 1.026626, 1.013713, 0.761912, 1.113425, 2.104434, 2.059080, 1.936084, 1.799263, 1.845959, 1.621042, 1.122772, 0.654393, 0.128797, -0.555178, -1.499368, -2.267321, -2.606779, -2.806769, -2.809951, -2.872382, -2.632796, -1.878138, -0.804791, -0.016543],
    [-0.654486, -0.968544, -1.464389, -1.747058, -1.083329, -0.496781, -0.946574, -1.218712, -1.782449, -1.635722, -0.529468, -0.435752, -0.298312, -0.171934, -0.231352, -0.184827, 0.040072, 0.375688, 0.517766, 0.428805, 0.100186, -0.268367, -0.468951, -0.605946, -0.599882, -0.796213, -0.887141, -0.175699, 1.152712, 1.259820],
    [-0.135542, -0.302956, 0.048308, 1.022612, 0.459763, -0.663542, -0.417304, -0.171894, 0.389111, 0.721331, -0.665288, -1.004324, -0.858448, -0.904821, -1.204138, -1.033460, -1.150544, -1.740631, -1.731211, -1.554825, -1.375401, -1.272374, -1.260094, -1.200381, -1.135559, -0.608216, 0.447734, 1.034875, 0.531619, 0.621805],
    [-0.512551, -0.373462, 0.235709, 1.627221, 0.445627, -0.936046, -0.495410, -0.320685, 0.059433, 0.607685, -1.307132, -1.079450, -0.734916, -0.614810, -0.500290, 0.326889, 0.163587, -0.116395, 0.268244, 0.733344, 1.103270, 1.101741, 0.782445, 0.136704, -1.092430, -1.691133, -1.701051, -1.500335, -1.383609, -0.599161],
    [0.081500, 0.057842, -0.143373, -0.638607, -0.214868, 0.378177, 0.229729, 0.191229, 0.135825, -0.054883, 0.591039, 0.253442, -0.137367, -0.414912, -0.570925, -0.683939, -0.620142, -0.389349, -0.341801, -0.313626, -0.180184, 0.107679, 0.304459, 0.327079, 0.288405, 0.075633, -0.603974, -1.104911, -0.283776, 0.075505],
    [0.358843, 0.377404, 0.384281, 0.203179, -0.129959, 0.266510, 0.220412, 0.197543, 0.133019, -0.198234, 0.029761, -0.011491, -0.104794, -0.177803, 0.027795, -0.066670, -0.214162, 0.004025, 0.135908, 0.220767, 0.254398, 0.164331, 0.046723, -0.057406, -0.149633, -0.275673, -0.186210, 0.158826, 0.491959, 0.515230],
];

pub(super) fn mode_area(head: usize, section: usize, free: f64, modes: &[f64; 6]) -> f64 {
    if !(1..CHANNEL).contains(&section) || free <= 0. {
        return free;
    }
    let idx = section - 1;
    let mut offset = 0.;
    for (m, &w) in modes.iter().enumerate() {
        offset += w * TRACT_MODES[m][idx];
    }
    if offset == 0. {
        return free;
    }
    let proposed = free * exp(offset.clamp(-1.35, 1.35));
    if proposed <= free {
        return proposed;
    }
    let start = head * PER_SPEAKER;
    let maximum = scans()[start..start + PER_SPEAKER]
        .iter()
        .map(|pose| pose.area[section])
        .fold(free, f64::max);
    proposed.min(maximum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fitted_section_cannot_open_a_seal_or_take_over_the_lips() {
        let mut c = Contour::default();
        for i in [0, CHANNEL, SECTIONS - 1, SECTIONS, usize::MAX] {
            assert!(!c.set(i, 1.));
        }
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!c.set(12, v));
        }
        assert!(c.set(12, 100.));
        assert!(c.set(22, -100.));
        assert_eq!(c.area(0, 12, 10.), 10.);
        c.advance();
        let first = c.area(0, 12, 10.);
        assert!(first > 10. && first < 11.);
        for _ in 0..240 {
            c.advance();
        }
        assert!(c.area(0, 12, 10.) > first);
        assert_eq!(c.area(0, 12, 0.), 0.);
        assert_eq!(c.area(0, 31, 48.), 48.);
        assert!((c.area(0, 22, 15.) - 15. * exp(-1.1)).abs() < 1e-9);
        for head in 0..2 {
            let ceiling = scans()
                .chunks_exact(PER_SPEAKER)
                .nth(head)
                .unwrap()
                .iter()
                .map(|v| v.area[12])
                .fold(0., f64::max);
            assert_eq!(c.area(head, 12, ceiling * 0.9), ceiling);
            assert_eq!(c.area(head, 12, ceiling + 2.), ceiling + 2.);
        }
    }
}
