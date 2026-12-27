//! A mean area fixes air volume but can hide a narrow passage between
//! stations. Carry the resolved opening separately into the nonlinear
//! losses and the Reynolds number, leaving the acoustic compliance alone.
use crate::tract::{SECTIONS, Shape, scans};
use chimera::airway::network::{AirwayNetwork, NoiseSpec, Tube};
use chimera::math::{PI, smoothstep, sqrt};
use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Clone, Copy, Deserialize)]
pub(crate) struct Throats {
    // mm² on disk, dimensionless fraction of mean area at runtime.
    minimum: [f64; SECTIONS],
    // Projected station of the upper central incisors, and signed jet
    // travel from each narrowest slice to that projection in mm.
    incisor: f64,
    distance: [f64; SECTIONS],
}

impl Throats {
    pub fn ratio(&self, i: usize) -> f64 {
        self.minimum[i]
    }
    pub fn at(index: usize) -> Self {
        static DATA: OnceLock<Vec<Throats>> = OnceLock::new();
        DATA.get_or_init(|| {
            let mut profiles: Vec<Self> =
                serde_json::from_str(include_str!("../data/throats.json")).unwrap();
            assert_eq!(profiles.len(), scans().len());
            for (t, scan) in profiles.iter_mut().zip(scans()) {
                for (v, mean) in t.minimum.iter_mut().zip(scan.area) {
                    *v = (*v / mean).min(1.);
                }
                // The inlet is a separate, variable glottal port.
                t.minimum[0] = 1.;
            }
            profiles
        })[index]
    }

    pub fn approach(&mut self, to: Self, k: f64) {
        self.incisor += k * (to.incisor - self.incisor);
        for j in 0..SECTIONS {
            self.minimum[j] += k * (to.minimum[j] - self.minimum[j]);
            self.distance[j] += k * (to.distance[j] - self.distance[j]);
        }
    }
}

impl Shape {
    /// Assume unresolved features deform in proportion to their local
    /// area. The result has the same units as the supplied tube.
    pub fn minima(&self, a: &[f64; SECTIONS]) -> [f64; SECTIONS] {
        std::array::from_fn(|j| a[j] * self.throats.minimum[j])
    }

    /// Oral turbulence for the moving network and the rigid replica
    /// fixture. Areas in cm². Slot zero holds the upstream source.
    pub(crate) fn jets(
        &self,
        net: &AirwayNetwork,
        t: Tube,
        a: &[f64; SECTIONS],
        src: &mut [NoiseSpec; 3],
    ) -> usize {
        self.jet_map(t.branch(0), a, net.port_area[src[0].src], |k| net.u[k], src)
    }

    /// Share the MRI contraction and obstacle calculation with the 3D
    /// modal solver. Its faces start at zero instead of a tube offset.
    pub(crate) fn jet_map(
        &self,
        offset: usize,
        a: &[f64; SECTIONS],
        slit: f64,
        flow: impl FnOnce(usize) -> f64,
        src: &mut [NoiseSpec; 3],
    ) -> usize {
        let face = |k| offset + k;
        // The broad supply of a breath or cast has a much longer
        // eddy turnover time than a vibrating glottal slit.
        let wide = smoothstep(0.2, 0.55, slit);
        src[0].gain *= 1. + 5. * wide;
        src[0].lowpass_hz -= wide * 2840.;
        src[0].highpass_hz -= wide * 120.;
        let j = (7..SECTIONS)
            .min_by(|&i, &j| a[i].total_cmp(&a[j]))
            .unwrap();
        let open = a[j];
        let w = 1. - smoothstep(0.48, 1.1, open);
        if w <= 0. || open <= 0. {
            return 1;
        }
        let jet = face(j.min(SECTIONS - 2));
        let back = face(j - 2);
        let down = face((j + 1).min(SECTIONS - 2));
        let jc = self.jet_clarity.clamp(0., 2.);
        let diameter = 2. * sqrt(open / PI);
        let speed = flow(jet).abs() / open.max(0.01);
        let corner = (0.32 * speed / diameter).clamp(850., 2900. + 4600. * jc);
        let hp1 = 160. + 640. * jc;
        let gain1 = 7.0e-6 * w * (1. + 0.45 * jc);
        src[1] = NoiseSpec::new(jet, down, back, gain1).band(corner, hp1);
        // A distant or already external jet misses the teeth.
        let distance = self.throats.distance[j] * 0.1;
        let impact = smoothstep(-0.65, -0.2, distance)
            * (1. - smoothstep(2., 3.5, distance))
            * (1. - smoothstep(0.21, 0.45, open));
        if impact < 1e-3 {
            return 2;
        }
        // With a second contraction beyond the teeth the jet can also
        // strike the lip. Look for the strongest convergent wall.
        let tooth = (self.throats.incisor as usize).min(SECTIONS - 2);
        let first = tooth.max(j).min(SECTIONS - 2);
        let mut barrier = first;
        let mut depth = 0.06;
        for i in first..SECTIONS - 1 {
            let d = 1. - self.area[i + 1] / self.area[i].max(0.01);
            if d > depth {
                barrier = i;
                depth = d;
            }
        }
        // Same spreading-jet scaling as the instrument's human airway:
        // beyond the core the velocity scales as D / eddy diameter.
        let travel = distance + (barrier - tooth) as f64 * self.length * (0.1 / SECTIONS as f64);
        // At a short slit the thickness of the channel sets the
        // velocity gradient. Use the hydraulic diameter of a rectangular
        // slot with the measured lateral span, capped by the equal-area
        // circular diameter.
        let width = (self.width[j] * 0.1).max(0.1);
        let hydraulic = diameter.min(2. * open / (width + open / width));
        let eddy = hydraulic.max(0.29 * travel);
        let direct = 1. - smoothstep(0.35, 1.9, travel);
        let freq = if jc > 0. {
            (0.75 * speed * hydraulic / (eddy * eddy))
                .clamp(5000. + 1600. * jc.min(1.5), 11800.)
        } else {
            (0.60 * speed * hydraulic / (eddy * eddy)).clamp(1700., 6400.)
        };
        // At high speeds the turbulent mixing layer contributes
        // broadband energy alongside the compact obstacle source.
        let edge = direct * (1. - smoothstep(3200., 5700., speed));
        // Leave independent histories for the pressure sources at the
        // channel and obstacle, even in a very short anterior cavity.
        if down == face(barrier) {
            src[1].fwd = if down == jet {
                face(j.min(SECTIONS - 2) - 1)
            } else {
                jet
            };
        }
        let suppress = if jc > 0. {
            (0.75 * edge + 0.72 * jc.min(1.0) * (1. - edge)) * impact
        } else {
            0.75 * edge * impact
        };
        src[1].gain *= 1. - suppress.min(0.92);
        src[1].highpass_hz += 1200. * edge + 1200. * jc.min(1.5) * impact;
        src[0].gain *= 1. - 0.88 * edge * impact;
        let strength = (speed / 4700.).clamp(0.45 + 0.5 * direct, 1.5);
        let hp2 = if jc > 0. {
            (180. + 2800. * edge).max(2300. + 1100. * jc.min(1.5))
        } else {
            180. + 2800. * edge
        };
        src[2] = NoiseSpec::new(
            jet,
            face(barrier),
            back,
            11.0e-6 * impact * strength * sqrt(5000. / freq) * (1. + 1.35 * jc),
        )
        .band(freq, hp2);
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_throat_never_creates_air_or_opens_a_closed_section() {
        let mut shape = Shape::new(0);
        for i in 0..scans().len() {
            for k in [0.25, 0.5, 1.] {
                shape.approach(i, k);
                let a = &shape.base;
                let min = shape.minima(a);
                assert_eq!(min[0], a[0]);
                assert!(min.iter().zip(a).all(|(&x, &mean)| x > 0. && x <= mean));
                assert_eq!(shape.minima(&[0.; SECTIONS]), [0.; SECTIONS]);
                assert!((18. ..32.).contains(&shape.throats.incisor));
            }
        }
    }

    #[test]
    fn obstacle_and_channel_sources_have_separate_filter_histories() {
        use crate::airway::Airway;
        for scan in 0..scans().len() {
            let shape = Shape::new(scan);
            let mut a = Airway::branched(96000., &shape, true);
            a.set_shape(&shape, 0., 192);
            let sources = a.net.noise_sources();
            for s in sources {
                for k in [s.src, s.fwd, s.bwd] {
                    assert!(k < a.net.u.len());
                }
            }
            if matches!(scan, 6 | 7 | 28 | 29) {
                assert_eq!(sources.len(), 3);
                assert_ne!(sources[1].fwd, sources[2].fwd);
                assert!(sources[2].fwd >= a.tract.unwrap().branch(25));
            }
        }
    }

    #[test]
    fn volume_average_hides_the_groove_of_s() {
        let s = Shape::new(6);
        let a = s.minima(&s.area);
        assert!((a[27] - 14.44).abs() < 0.02 && s.area[27] > 32.);
        assert!((s.throats.distance[27] - 3.71).abs() < 0.02);
    }
}
