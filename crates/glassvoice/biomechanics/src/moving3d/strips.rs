//! Transverse correction to the section-averaged Piola transform.
//!
//! Keep the standing waves of the *whole* MRI airway. In sections 5..31
//! integrate local mass and the squared depth and lateral velocities
//! separately on each of the five strips sampled by the tongue and palate.
//! Neither five independent tubes nor a change to the rest resonances.
use super::{BULK, MAX_RATIO, MIN_RATIO, Matrix, N, Slice, Vector, ZERO, dot, glide};
use crate::{
    tongue::NZ,
    tract::{SECTIONS, Shape},
};
use chimera::math::sqrt;

const DATA: &[u8] = include_bytes!("../../data/strips.bin");
const LO: usize = 5;
const HI: usize = 31;
const PACKED: usize = N * (N + 1) / 2;
type Packed = [f32; PACKED];

// Data generated from the same eigenvectors as the pressure modes in
// modes.json. Expand quantized positive factors once, before rendering.
fn read(data: &mut &[u8]) -> Packed {
    let n = data[0] as usize;
    *data = &data[1..];
    let mut gram = [0f32; PACKED];
    for i in 0..n {
        let step = f32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
        let mut v = [0f32; N];
        let at = 4 * n + 2 * i * N;
        for (x, pair) in v.iter_mut().zip(data[at..].chunks_exact(2)) {
            *x = step * i16::from_le_bytes([pair[0], pair[1]]) as f32;
        }
        let mut p = 0;
        for j in 0..N {
            let vj = v[j];
            for k in 0..=j {
                gram[p] += vj * v[k];
                p += 1;
            }
        }
    }
    *data = &data[n * (4 + 2 * N)..];
    gram
}

struct Patch {
    mass: Packed,
    depth: Packed,
    side: Packed,
    mean: Vector,
    // Change in the local Jacobian relative to uniform dilation.
    difference: f64,
    local: f64,
}
pub(super) struct Strips {
    patches: Vec<Patch>,
    detail: f64,
    pub(super) bounded: usize,
}
impl Strips {
    pub(super) fn reserve() -> Self {
        Self {
            patches: Vec::with_capacity((HI - LO) * NZ),
            detail: 0.,
            bounded: 0,
        }
    }
    pub(super) fn new(index: usize) -> Self {
        let mut result = Self::reserve();
        result.read_into(index);
        result
    }
    pub(super) fn read_into(&mut self, index: usize) {
        let mut data = DATA;
        for _ in 0..index {
            let n = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
            data = &data[n + 4..];
        }
        let n = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
        data = &data[4..4 + n];
        self.patches.clear();
        self.patches.extend((0..(HI - LO) * NZ).map(|_| {
            let mass = read(&mut data);
            let mean = if mass[0] > 1e-10 {
                std::array::from_fn(|i| mass[i * (i + 1) / 2] as f64 / mass[0] as f64)
            } else {
                ZERO
            };
            // Axial energy is assembled once per section, so skip its
            // original individual strip factors in the asset.
            data = &data[1 + data[0] as usize * (4 + 2 * N)..];
            Patch {
                mass,
                depth: read(&mut data),
                side: read(&mut data),
                mean,
                difference: 0.,
                local: 0.,
            }
        }));
        assert!(data.is_empty());
    }
    pub(super) fn rotate(&mut self, r: &Matrix) {
        for p in &mut self.patches {
            p.mean = super::mul(r, &p.mean);
            for packed in [&mut p.mass, &mut p.depth, &mut p.side] {
                let mut a = super::EMPTY;
                for (i, row) in a.iter_mut().enumerate() {
                    let at = i * (i + 1) / 2;
                    for (dst, &src) in row[..=i].iter_mut().zip(&packed[at..=at + i]) {
                        *dst = src as f64;
                    }
                }
                glide::rotate(&mut a, r);
                for (i, row) in a.iter().enumerate() {
                    let at = i * (i + 1) / 2;
                    for (dst, &src) in packed[at..=at + i].iter_mut().zip(&row[..=i]) {
                        *dst = src as f32;
                    }
                }
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn approach(
        &mut self,
        target: &Self,
        k: f64,
        [old, new]: [f64; 2],
        jacobian: &[f64; SECTIONS],
        sections: &[Slice],
        scale: f64,
        sweep: &mut Vector,
    ) {
        for (slot, (a, b)) in self.patches.iter_mut().zip(&target.patches).enumerate() {
            let j = LO + slot / NZ;
            let prev = old * a.mass[0] as f64;
            for (x, y) in [
                (&mut a.mass, &b.mass),
                (&mut a.depth, &b.depth),
                (&mut a.side, &b.side),
            ] {
                let kf = k as f32;
                for (u, &v) in x.iter_mut().zip(y) {
                    *u = if k == 1. { v } else { *u + kf * (v - *u) };
                }
            }
            let am0 = a.mass[0] as f64;
            let dv = scale * (new * am0 - prev);
            for (i, q) in sweep.iter_mut().enumerate() {
                let mean = if am0 > 1e-10 {
                    a.mass[i * (i + 1) / 2] as f64 / am0
                } else {
                    0.
                };
                // Redistributing air across a section must not create any
                // net flow. The section mean is already in the base term.
                let local = if prev <= 1e-10 {
                    mean
                } else if am0 <= 1e-10 {
                    a.mean[i]
                } else {
                    0.5 * (mean + a.mean[i])
                };
                *q += dv
                    * (self.detail * jacobian[j] * (local - sections[j].mean[i])
                        + a.difference * local);
                a.mean[i] = mean;
            }
        }
    }
    pub(super) fn load(&mut self, integrated: &Vector, count: usize, section: &[f64; SECTIONS]) {
        if self.detail == 0. {
            return;
        }
        for (idx, patch) in self.patches.iter_mut().enumerate() {
            let j = LO + idx / NZ;
            let total = patch.mass[0] as f64;
            let avg = dot(integrated, &patch.mean) / count as f64;
            let local = if total > 1e-10 {
                (avg - section[j]) * self.detail
            } else {
                0.
            };
            patch.local += 0.27 * (local - patch.local);
        }
    }
    pub(super) fn pressure(&self, j: usize) -> [f64; NZ] {
        if !(LO..HI).contains(&j) || self.detail == 0. {
            return [0.; NZ];
        }
        std::array::from_fn(|k| self.patches[(j - LO) * NZ + k].local)
    }
    pub(super) fn begin(&mut self, detail: f64) {
        self.bounded = 0;
        self.detail = detail;
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        shape: &Shape,
        j: usize,
        r: f64,
        l: f64,
        count: usize,
        mass: &mut Matrix,
        flux: &mut Matrix,
        sweep: &mut Vector,
    ) {
        if !(LO..HI).contains(&j) || self.detail == 0. {
            return;
        }
        let a = self.detail;
        let patches = &mut self.patches[(j - LO) * NZ..(j + 1 - LO) * NZ];
        let weights: [f64; NZ] = std::array::from_fn(|k| patches[k].mass[0] as f64);
        let (ratio, bounded) = ratios(&weights, &shape.lateral[j], &shape.opening[j], r, a);
        self.bounded += usize::from(bounded);
        // Interpolate continuously from the original sqrt(area) stretch
        // towards the width measured from the loaded lateral boundaries.
        let w0 = sqrt(r);
        let w = w0 + a * (shape.span[j].clamp(0.45, 1.8) - w0);
        let w2 = w * w;
        for (p, local) in patches.iter_mut().zip(ratio) {
            // F diagonal in the local tangent frame, entries l, d, w.
            // J=l*d*w=l*local. Kinetic metric is F^t F / J.
            // Only add the difference from the existing uniform metric.
            let dm = l * (local - r);
            // Parallel strips in a short section see the same axial
            // pressure drop. Their mobilities add before inversion.
            // The resulting inertia l/r is already in the section term.
            // Using l/local here forces finite flux through a closing
            // side and gives the whole section excessive inertia.
            let dd = (local / w2 - 1.) / l;
            let dw = (w2 / local - 1.) / l;
            let change = -BULK * (dm - p.difference) / count as f64;
            p.difference = dm;
            if dm == 0. && dd == 0. && dw == 0. && change == 0. {
                continue;
            }
            for i in 0..N {
                let at = i * (i + 1) / 2;
                sweep[i] += p.mass[at] as f64 * change;
                let mrow = &p.mass[at..=at + i];
                let drow = &p.depth[at..=at + i];
                let srow = &p.side[at..=at + i];
                let mass_row = &mut mass[i][..=i];
                let flux_row = &mut flux[i][..=i];
                for k in 0..=i {
                    mass_row[k] += mrow[k] as f64 * dm;
                    flux_row[k] += drow[k] as f64 * dd + srow[k] as f64 * dw;
                }
            }
        }
    }
}

/// Change the distribution of the existing area. Subtract the *integrated*
/// mean with exactly the same quadrature as the pressure mass operator.
/// At a total seal use the previous operator's minimum area. A limited
/// projection preserves volume even when a side touches the palate.
fn ratios(
    weights: &[f64; NZ],
    baseline: &[f64; NZ],
    gaps: &[f64; NZ],
    area: f64,
    a: f64,
) -> ([f64; NZ], bool) {
    let mut delta = [0.; NZ];
    let mut total = 0.;
    let mut shift = 0.;
    for k in 0..NZ {
        // Avoid unbounded stretch where a reference strip contains little
        // air, for example in a thin central groove.
        delta[k] = area * a * (gaps[k] - baseline[k]) / (baseline[k] + 0.012);
        total += weights[k];
        shift += weights[k] * delta[k];
    }
    if total <= 1e-10 {
        return ([area; NZ], false);
    }
    shift /= total;
    let mut scale = 1_f64;
    for (x, weight) in delta.iter_mut().zip(weights) {
        *x -= shift;
        if *weight < 1e-14 {
            *x = 0.;
        }
        if *x > 0. {
            scale = scale.min((MAX_RATIO - area) / *x);
        }
        if *x < 0. {
            scale = scale.min((MIN_RATIO - area) / *x);
        }
    }
    (delta.map(|x| area + scale * x), scale < 1.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        moving3d::MovingField,
        resonance::{Model, evaluate},
        tract::N_SCAN,
    };
    use chimera::airway::frequency::find_peaks;
    use chimera::math::ln;

    #[test]
    fn redistribution_keeps_the_integrated_air_volume() {
        for i in 0..N_SCAN {
            let strips = Strips::new(i);
            let shape = Shape::new(i);
            for (j, patches) in strips.patches.chunks(NZ).enumerate() {
                let weights = std::array::from_fn(|k| patches[k].mass[0]);
                let base = shape.lateral[j + LO];
                for r in [MIN_RATIO, 0.12, 0.18, 0.5, 1., 1.7, 4.8, MAX_RATIO] {
                    for gaps in [
                        base,
                        [0.5, 0., 0., 0., 0.5],
                        [0., 0., 1., 0., 0.],
                        [0., 1., 0., 0., 0.],
                    ] {
                        let (result, _) = ratios(&weights, &base, &gaps, r, 1.);
                        assert!(result
                            .iter()
                            .all(|v| *v >= MIN_RATIO - 1e-9 && *v <= MAX_RATIO + 1e-9));
                        let lost: f64 = result.iter().zip(weights).map(|(x, m)| m * (x - r)).sum();
                        assert!(lost.abs() < 1e-13);
                        if gaps == base {
                            assert_eq!(result, [r; NZ]);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn all_original_rest_operators_are_unchanged() {
        for i in 0..N_SCAN {
            let mut shape = Shape::new(i);
            let base = MovingField::new(i, 96000.);
            let mut a = MovingField::new(i, 96000.);
            shape.detail = 1.;
            a.deform(&shape, 192);
            assert_eq!(a.op.momentum, base.op.momentum);
            assert_eq!(a.op.compression, base.op.compression);
            assert_eq!(a.wall_delta, ZERO);
        }
    }
    #[test]
    fn same_area_central_and_lateral_passages_produce_different_sound() {
        let mut left = Shape::new(1);
        let mut right = left.clone();
        for j in 19..26 {
            left.opening[j] = [0.32, 0.15, 0.06, 0.15, 0.32];
            right.opening[j] = [0.06, 0.15, 0.58, 0.15, 0.06];
        }
        assert_eq!(left.area, right.area);
        let mut distances = Vec::new();
        for detail in [0., 1.] {
            left.detail = detail;
            right.detail = detail;
            let (hz, x, _) = evaluate(Model::Spatial, 1, &left, 0., 96000., None);
            let (_, y, _) = evaluate(Model::Spatial, 1, &right, 0., 96000., None);
            let peaks = |v: &Vec<f64>| {
                find_peaks(&hz, v, 80.)
                    .iter()
                    .take(4)
                    .map(|p| p.freq.round() as usize)
                    .collect::<Vec<_>>()
            };
            let gap = x
                .iter()
                .zip(&y)
                .map(|(a, b)| 8.685889638 * ln(a.max(1e-10) / b.max(1e-10)).abs())
                .sum::<f64>()
                / hz.len() as f64;
            println!(
                "detail={detail} MAE {gap:.5} dB  left/right {:?} {:?}",
                peaks(&x),
                peaks(&y)
            );
            distances.push(gap);
        }
        assert_eq!(distances[0], 0.);
        assert!(distances[1] > 0.5);
    }
}
