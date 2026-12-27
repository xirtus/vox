//! Normalized active contractile-element law. The length scale is the optimal
//! fiber length. The rate is positive for eccentric (lengthening) motion.
//! Muscle-specific force levels and moment arms are set at each attachment.
#[inline]
pub fn active(stretch: f64, rate: f64) -> f64 {
    // Smooth, bounded force-length curve around the reference configuration.
    let dev = (stretch - 1.) / 0.66;
    let length = (1. - dev * dev).max(0.);
    // Hill-type shortening hyperbola with a separate eccentric plateau.
    // Vmax is expressed in optimal lengths / second.
    let v = (rate / 8.).max(-1.);
    let velocity = if v < 0. {
        (1. + v) / (1. - 3. * v)
    } else {
        1. + 0.45 * v / (v + 0.16)
    };
    length * length * velocity
}

/// Solve F = F₀ V(b - a F) for one path coupled to a yielding joint.
/// The free rate b is in optimal lengths/s and a is its decrease per newton.
/// Both branches of the Hill law reduce to a quadratic in the loaded rate.
#[inline]
pub fn loaded_force(isometric: f64, free: f64, mobility: f64) -> f64 {
    use chimera::math::sqrt;
    let b = free / 8.;
    if b <= -1. || isometric == 0. {
        return 0.;
    }
    let alpha = isometric * mobility / 8.;
    let velocity = if b < alpha {
        let k = 1. + alpha + 3. * b;
        (k - sqrt(k * k + 12. * (alpha - b))) / 6.
    } else {
        let k = 0.16 + 1.45 * alpha - b;
        (sqrt(k * k + 0.64 * (b - alpha)) - k) / 2.
    };
    isometric * active(1., 8. * velocity)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn implicit_velocity_satisfies_hill_law() {
        for b in [-90., -8., -6., -2., 0., 2., 16., 45., 120.] {
            for a in [0., 0.1, 2., 20., 100., 300.] {
                let force = loaded_force(1.23, b, a);
                assert!((force - 1.23 * active(1., b - a * force)).abs() < 1e-9);
            }
        }
    }
    #[test]
    fn isometric_peak_and_passive_bounds() {
        assert_eq!(active(1., 0.), 1.);
        assert_eq!(active(1., -8.), 0.);
        assert!(active(1., -2.) < 1. && active(1., 2.) > 1.);
        assert!(active(0.8, 0.) < 1. && active(1.2, 0.) < 1.);
        assert!(active(1., 100.) < 1.45);
    }
}
