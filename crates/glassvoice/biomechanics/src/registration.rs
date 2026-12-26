//! Head-fixed landmarks in mm. The tongue, velum and subglottal tube
//! must share the current rigid registration during a change of scan.
use crate::tract::{N_SCAN, Transition};
use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct Registration {
    pub glottis: [f64; 2],
    pub angle: f64,
}
impl Registration {
    pub fn at(index: usize) -> Self {
        static FRAMES: OnceLock<[Registration; N_SCAN]> = OnceLock::new();
        FRAMES.get_or_init(|| {
            let rows: Vec<Self> =
                serde_json::from_str(include_str!("../data/head-frame.json")).unwrap();
            rows.try_into().unwrap()
        })[index]
    }
    pub fn blend(t: &Transition) -> Self {
        let mut m = Self::default();
        for (i, &w) in t.weights.iter().enumerate() {
            if w == 0. {
                continue;
            }
            let row = Self::at(i);
            m.glottis[0] += w * row.glottis[0];
            m.glottis[1] += w * row.glottis[1];
            m.angle += w * row.angle;
        }
        m
    }
}

/// Fourteen 1D sections from the carina to the glottis. Coordinates
/// are ordered from inferior to superior, like the network nodes.
pub const CELLS: usize = 14;
#[derive(Debug)]
pub struct Windpipe {
    pub section: [[f64; 3]; CELLS + 1], // x, y, equivalent radius in mm
    pub area: [f64; CELLS],             // cm²
    pub length: f64,                    // mm
}
impl Windpipe {
    pub fn new(m: Registration, subject: usize, lift: f64) -> Self {
        Self::fitted(m, subject, lift, None)
    }
    pub fn fitted(m: Registration, subject: usize, lift: f64, rest_length: Option<f64>) -> Self {
        use chimera::math::{PI, sqrt};
        // The carina is outside the field of view. Place it approximately
        // 128 / 120 mm below the typical glottis in these two registrations
        // (PMC6886829). The tracheal cross sections are adult CT priors
        // (PMID 6548761). The last two cells taper into the subglottis.
        let (x0, y0, area) = [(-48., -238., 2.72), (-44., -197., 1.94)][subject];
        let dx = m.glottis[0] - x0;
        let dy = m.glottis[1] + lift - y0;
        let r = sqrt(area * 100. / PI);
        // A small larynx cannot accommodate a full adult trachea all
        // the way to the glottis. Join the existing taper to the smaller
        // cricoid over the last four cells. Leave a larger bore limited
        // by the tracheal prior. The direction is consistent with PMID
        // 41079912. The ramp and its slope are model assumptions.
        let ratio = rest_length.map_or(1., |length| (length / [17.5, 11.4][subject]).min(1.));
        let section: [[f64; 3]; CELLS + 1] = std::array::from_fn(|j| {
            let u = j as f64 / CELLS as f64;
            let taper = if j == CELLS {
                0.49
            } else if j == CELLS - 1 {
                0.84
            } else {
                1.
            };
            let blend = ((j as f64 - (CELLS - 4) as f64) * 0.5).clamp(0., 1.);
            let radius = r * taper * (1. + blend * (ratio - 1.));
            [x0 + dx * u - 12. * u * (1. - u), y0 + dy * u, radius]
        });
        let mut length = 0.;
        let area = std::array::from_fn(|i| {
            let a = section[i];
            let b = section[i + 1];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            length += sqrt(dx * dx + dy * dy);
            // Mean area of this short conical frustum.
            PI * (a[2] * a[2] + a[2] * b[2] + b[2] * b[2]) / 300.
        });
        Self {
            section,
            area,
            length,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_smaller_larynx_changes_both_visible_bore_and_acoustic_area() {
        for (speaker, neutral) in [17.5, 11.4].into_iter().enumerate() {
            let frame = Registration::at(speaker * crate::tract::PER_SPEAKER + 1);
            let original = Windpipe::new(frame, speaker, 0.);
            let same = Windpipe::fitted(frame, speaker, 0., Some(neutral));
            assert_eq!(original.area, same.area);
            assert_eq!(original.section, same.section);
            let small = Windpipe::fitted(frame, speaker, 0., Some(10.5));
            assert_eq!(original.length, small.length);
            assert_eq!(original.area[..10], small.area[..10]);
            let ratio = 10.5 / neutral;
            for i in 12..CELLS {
                assert!((small.area[i] / original.area[i] - ratio * ratio).abs() < 1e-10);
                assert!((small.section[i][2] / original.section[i][2] - ratio).abs() < 1e-10);
            }
        }
    }
}
