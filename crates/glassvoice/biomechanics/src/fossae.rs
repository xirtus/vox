//! A pair of closed airways beside the larynx. In the ordinary area
//! function their air is part of the main tube. Here that air is moved,
//! once, into two tapered paths with their own inertance and wall load.
//! This reduction is for the moving tube only. The 3D domains already
//! include the recesses in the mesh.
use crate::tract::{N_SCAN, SECTIONS};
use chimera::physics::C_SOUND;
use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Clone, Copy, Default, Deserialize)]
pub(crate) struct Fossae {
    // Arc lengths in mm, cell volumes and their original bins in mm³.
    length: [f64; 2],
    volume: [[f64; 2]; 2],
    section: [f64; SECTIONS],
}

impl Fossae {
    pub fn at(index: usize) -> Self {
        static DATA: OnceLock<Vec<Fossae>> = OnceLock::new();
        DATA.get_or_init(|| serde_json::from_str(include_str!("../data/fossae.json")).unwrap())
            [index]
    }

    pub fn approach(&mut self, to: Self, k: f64) {
        for j in 0..SECTIONS {
            self.section[j] += k * (to.section[j] - self.section[j]);
        }
        for i in 0..2 {
            self.length[i] += k * (to.length[i] - self.length[i]);
            for j in 0..2 {
                self.volume[i][j] += k * (to.volume[i][j] - self.volume[i][j]);
            }
        }
    }

    pub fn blend(weights: &[f64]) -> Option<Self> {
        if weights.len() != N_SCAN || !weights.iter().all(|w| (0. ..=1.).contains(w)) {
            return None;
        }
        let mut total = 0.;
        let mut result = Self::default();
        for (i, &w) in weights.iter().enumerate() {
            if w > 0. {
                total += w;
                result.approach(Self::at(i), w / total);
            }
        }
        ((total - 1.).abs() < 1e-4).then_some(result)
    }

    /// Take the recess air out of the moving tube, preserving total
    /// instantaneous volume. Work in the network's cm and cm² at this
    /// interface. Retain a through path if the user narrows a station.
    pub fn partition(
        &self,
        areas: &mut [f64; SECTIONS],
        length: f64,
        fs: f64,
    ) -> [(f64, [f64; 2]); 2] {
        let dx = length / SECTIONS as f64;
        let mut moved = 0.;
        for (a, &v) in areas.iter_mut().zip(self.section.iter()) {
            let take = (v * 0.001 / dx).min(0.84 * *a);
            *a -= take;
            moved += take * dx;
        }
        let total = self.volume.iter().flatten().sum::<f64>();
        std::array::from_fn(|i| {
            // Effective open-end correction after Birkholz et al. (2021).
            // If the recess is very short, cap the Courant number by
            // increasing length AND decreasing area at constant volume.
            let l = (0.15 * self.length[i]).max(2. * C_SOUND / (0.80 * fs));
            (l, self.volume[i].map(|v| 2. * moved * v / (l * total)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tract::{Shape, Transition};

    #[test]
    fn the_branches_neither_create_air_nor_seal_the_main_tube() {
        for i in 0..N_SCAN {
            let shape = Shape::new(i);
            let data = Fossae::at(i);
            let v = data.volume.iter().flatten().sum::<f64>();
            assert!((v - data.section.iter().sum::<f64>()).abs() < 0.001);
            assert!((100. ..4000.).contains(&v));
            for gain in [0., 0.05, 1.] {
                let length = shape.length * 0.1;
                let mut area = shape.area.map(|x| 0.01 * x * gain);
                let original = area.iter().sum::<f64>() * length / SECTIONS as f64;
                let pockets = data.partition(&mut area, length, 88200.);
                let mut after = area.iter().sum::<f64>() * length / SECTIONS as f64;
                for (l, a) in pockets {
                    assert!(l * 0.5 * 88200. > C_SOUND);
                    assert!(a.iter().all(|v| *v >= 0.));
                    after += l * (a[0] + a[1]) * 0.5;
                }
                assert!(
                    area.iter()
                        .all(|&x| if gain == 0. { x == 0. } else { x > 0. })
                );
                assert!((after - original).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn the_frozen_probe_reconstructs_the_moving_branches() {
        let mut shape = Shape::new(1);
        let mut path = Transition::new(1);
        for i in [3, 19, 1, 7, 18] {
            for _ in 0..27 {
                shape.approach(i, path.step(i, 0.002, 0.145));
                let expected = Fossae::blend(&path.weights).unwrap();
                let mut x = shape.area.map(|a| a * 0.01);
                let mut y = x;
                let a = expected.partition(&mut x, 18., 96000.);
                let b = shape.fossae.partition(&mut y, 18., 96000.);
                for side in 0..2 {
                    assert!((a[side].0 - b[side].0).abs() < 1e-8);
                    for j in 0..2 {
                        assert!((a[side].1[j] - b[side].1[j]).abs() < 1e-8);
                    }
                }
            }
        }
        assert!(Fossae::blend(&[0.; N_SCAN]).is_none());
    }
}
