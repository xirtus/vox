//! Transport a single acoustic state between registered tetrahedral bases.
//!
//! A mode index by itself has no spatial meaning across two different meshes.
//! Express the old pressure AND velocity in destination coordinates first,
//! then interpolate symmetric quadrature in proportion to physical volume.
//! No field reset, special midpoint or output crossfade. A new target may
//! arrive at any time. After arrival the original diagonal equations apply.
use super::{
    BULK, EMPTY, Lining, Matrix, MovingField, N, N_SCAN, SECTIONS, Slice, Vector, ZERO, dot,
    models, mul, scans, slices, strips,
};
use crate::tract::PER_SPEAKER;

const BYTES: usize = (N - 1) * (N - 1) * 8;
const ATLAS: &[u8; BYTES * N_SCAN] = include_bytes!("../../data/alignment.bin");

// Maps common coefficients to the coordinates of a particular eigensolve.
fn basis(index: usize) -> Matrix {
    let mut result = EMPTY;
    result[0][0] = 1.;
    let mut data = ATLAS[index * BYTES..(index + 1) * BYTES].chunks_exact(8);
    for row in &mut result[1..] {
        for x in &mut row[1..] {
            *x = f64::from_le_bytes(data.next().unwrap().try_into().unwrap());
        }
    }
    result
}

fn rotation(from: usize, to: usize) -> Matrix {
    let a = basis(from);
    let b = basis(to);
    std::array::from_fn(|i| mul(&a, &b[i]))
}

pub(super) fn mix(x: f64, y: f64, k: f64) -> f64 {
    if k == 1. { y } else { x + k * (y - x) }
}

fn vector(x: &mut Vector, target: &Vector, k: f64) {
    for (a, &b) in x.iter_mut().zip(target) {
        *a = mix(*a, b, k);
    }
}

// Read/write the lower triangle. Work in the full symmetric matrix for
// the two products R A R^T so we never mix a filled row with a stale row.
pub(super) fn rotate(a: &mut Matrix, r: &Matrix) {
    for i in 0..N {
        for j in 0..i {
            a[j][i] = a[i][j];
        }
    }
    let mut temp = EMPTY;
    for i in 0..N {
        temp[i] = mul(a, &r[i]);
    }
    for (row, t) in a.iter_mut().zip(&temp) {
        *row = mul(r, t);
    }
}

pub(super) struct Reference {
    pub(super) length: f64,
    pub(super) lips: f64,
    pub(super) volume: f64,
    pub(super) area: [f64; SECTIONS],
    pub(super) sweep: Vector,
    lining: f64,
}
impl Reference {
    pub(super) fn at(i: usize) -> Self {
        let scan = &scans()[i];
        Self {
            length: scan.length,
            volume: scan.volume,
            lips: scan.lips,
            area: scan.area,
            sweep: ZERO,
            lining: 0.55 * models()[i].wall[0] * scan.volume * 10.,
        }
    }

    fn advance(&mut self, index: usize, k: f64) -> f64 {
        let b = Self::at(index);
        let length = mix(self.length, b.length, k);
        for j in 0..SECTIONS {
            self.area[j] = if k == 1. {
                b.area[j]
            } else {
                ((1. - k) * self.area[j] * self.length + k * b.area[j] * b.length) / length
            };
        }
        self.length = length;
        self.volume = mix(self.volume, b.volume, k);
        self.lips = mix(self.lips, b.lips, k);
        self.lining = mix(self.lining, b.lining, k);
        // The pressure integral must follow surface area, not air volume.
        if k == 1. {
            1.
        } else {
            (k * b.lining / self.lining).min(1.)
        }
    }
}

/// Storage reserved before rendering. The target and the current mixture
/// suffice even for a partially completed or interrupted move.
pub(super) struct Glide {
    pub(super) moving: bool,
    pub(super) divergence: Matrix,
    pub(super) decay: Matrix,
    elements: Vec<Slice>,
    strips: strips::Strips,
}

impl Glide {
    // Same staggered step as in MovingField::deform, with dense symmetric
    // divergence S and damping D instead of their diagonal special cases.
    pub(super) fn prepare(&self, inv: &Matrix, mass: &mut Matrix, momentum: &mut Matrix) {
        let mut up = EMPTY;
        for i in 0..N {
            up[i] = mul(inv, &self.divergence[i]);
        }
        for i in 0..N {
            for k in 0..N {
                momentum[i][k] = 0.5 * (up[k][i] + dot(&self.decay[i], &up[k]));
                mass[i][k] += 0.25 * dot(&self.divergence[i], &up[k]);
            }
        }
    }
}

fn diagonal(v: &Vector) -> Matrix {
    let mut m = EMPTY;
    for i in 0..N {
        m[i][i] = v[i];
    }
    m
}

impl MovingField {
    pub(crate) fn allow_motion(&mut self) {
        self.ramp = Some(Box::default());
        self.glide = Some(Box::new(Glide {
            moving: false,
            divergence: diagonal(&self.s),
            decay: diagonal(&self.decay),
            elements: Vec::with_capacity(SECTIONS),
            strips: strips::Strips::reserve(),
        }));
    }

    fn retarget(&mut self, index: usize) {
        let g = self.glide.as_mut().unwrap();
        g.elements.clear();
        g.elements.extend(slices(index));
        g.strips.read_into(index);

        let r = rotation(self.index, index);
        if self.continuous {
            self.ramp.as_mut().unwrap().rotate(&r);
        }
        for v in [
            &mut self.pressure,
            &mut self.velocity,
            &mut self.accum,
            &mut self.wall,
            &mut self.op.inlet,
            &mut self.op.outlet,
        ] {
            *v = mul(&r, v);
        }
        for slice in &mut self.elements {
            rotate(&mut slice.mass, &r);
            rotate(&mut slice.axial, &r);
            slice.mean = mul(&r, &slice.mean);
        }
        self.surface.rotate(&r);
        self.strips.rotate(&r);
        self.passage.rotate(&r);
        rotate(&mut g.divergence, &r);
        rotate(&mut g.decay, &r);
        (self.s, self.decay) = Self::parameters_damped(index, self.step, self.tract_damping);
        self.index = index;
    }

    /// Called immediately before the normal deformation assembly. Previous
    /// J captures the loaded wall, not just the interpolated rest anatomy.
    pub(crate) fn approach(&mut self, index: usize, k: f64, count: usize) {
        if k <= 0. {
            return;
        }
        debug_assert_eq!(index / PER_SPEAKER, self.index / PER_SPEAKER);
        if self.index != index {
            self.retarget(index);
        }
        let g = self.glide.as_mut().unwrap();
        if g.elements.is_empty() {
            return;
        }
        let old = self.reference.volume;
        let wall_fraction = self.reference.advance(index, k);
        self.surface.approach(index, wall_fraction);
        let new = self.reference.volume;
        let ratio = if k == 1. {
            1.
        } else {
            (k * scans()[index].volume / new).min(1.)
        };
        let m = &models()[index];
        vector(&mut self.op.inlet, m.inlet[..N].try_into().unwrap(), k);
        vector(&mut self.op.outlet, m.outlet[..N].try_into().unwrap(), k);
        if let Some(lining) = &mut self.lining {
            *lining = Lining {
                flow: lining.flow,
                volume: lining.volume,
                ..Lining::with_area(self.reference.lining, self.step)
            };
        }
        g.moving = k < 1.;
        for i in 0..N {
            for j in 0..N {
                g.divergence[i][j] = mix(
                    g.divergence[i][j],
                    if i == j { self.s[i] } else { 0. },
                    ratio,
                );
                g.decay[i][j] = mix(
                    g.decay[i][j],
                    if i == j { self.decay[i] } else { 0. },
                    ratio,
                );
            }
        }

        // Continuity: d(V J) = J_old dV + V_new dJ. The normal deform call
        // already adds the second term. A basis rotation is NOT wall motion.
        let gain = -BULK / (new * count as f64);
        for (j, (a, b)) in self.elements.iter_mut().zip(&g.elements).enumerate() {
            let prev = old * a.mass[0][0];
            for i in 0..N {
                vector(&mut a.mass[i], &b.mass[i], ratio);
                vector(&mut a.axial[i], &b.axial[i], ratio);
            }
            let dv = (new * a.mass[0][0] - prev) * self.last_j[j];
            for i in 0..N {
                let mean = a.mass[i][0] / a.mass[0][0];
                self.reference.sweep[i] += gain * dv * 0.5 * (a.mean[i] + mean);
                a.mean[i] = mean;
            }
        }
        self.strips.approach(
            &g.strips,
            ratio,
            [old, new],
            &self.last_j,
            &self.elements,
            gain,
            &mut self.reference.sweep,
        );
        self.op.nose = self.elements[15].mean;
        self.passage.project(
            new,
            &self.elements,
            &g.divergence,
            &self.op.inlet,
            &self.op.outlet,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tract::Shape;

    #[test]
    fn snapshot_weights_recover_the_mid_gesture_response_in_either_direction() {
        for (base, locality) in [(0, 0.), (PER_SPEAKER, 0.), (0, 1.), (PER_SPEAKER, 1.)] {
            let mut weights = [0.; N_SCAN];
            for (i, w) in [(1, 0.25), (3, 0.35), (5, 0.40)] {
                weights[base + i] = w;
            }
            // Approach the same combined vowel in reverse index order.
            // The live field ends in different coordinates from the snapshot.
            let mut shape = Shape::new(base + 5);
            shape.wall_locality = locality;
            let mut live = MovingField::new(base + 5, 96000.);
            live.allow_motion();
            for (j, k) in [(3, 0.35 / 0.75), (1, 0.25)] {
                shape.approach(base + j, k);
                live.approach(base + j, k, 192);
                live.deform(&shape, 192);
            }
            live.wall_delta = ZERO;
            let mut frozen = MovingField::frozen(base + 1, 96000., &shape, Some(&weights));
            for n in 0..2048 {
                let q = if n < 12 { 115. } else { 0. };
                let a = live.step(q, 0.);
                let b = frozen.step(q, 0.);
                assert!((a - b).abs() < 1e-7, "sample {n}: {a} vs {b}");
                assert!((live.below - frozen.below).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn changing_coordinates_alone_cannot_emit_a_sound_or_lose_an_existing_wave() {
        for (i, j) in [(1, 3), (3, 5), (5, 11), (23, 26), (34, 36), (43, 22)] {
            let shape = Shape::new(i);
            let mut a = MovingField::new(i, 96000.);
            let mut b = MovingField::new(i, 96000.);
            b.allow_motion();
            for q in 0..293 {
                let x = if q < 24 { 133. } else { 19. };
                a.step(x, 1.);
                b.step(x, 1.);
            }
            assert!(b.below.abs() > 0.001);
            b.approach(j, f64::MIN_POSITIVE, 192);
            b.deform(&shape, 192);
            for n in 0..384 {
                let out = a.step(18., 4.);
                let y = b.step(18., 4.);
                assert!(
                    (out - y).abs() < 1e-8,
                    "{i} -> {j} radiation at {n}: {out} vs {y}"
                );
                assert!(
                    (a.below - b.below).abs() < 1e-8,
                    "{i} -> {j} pressure at {n}: {} vs {}",
                    a.below,
                    b.below
                );
                assert!((a.through(21, 18., 4.) - b.through(21, 18., 4.)).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn interrupted_move_lands_on_the_freshly_assembled_3d_system() {
        for i in 0..N_SCAN {
            let start = i / PER_SPEAKER * PER_SPEAKER;
            let mut moving = MovingField::new(start + (i + 5) % PER_SPEAKER, 96000.);
            moving.allow_motion();
            let mut shape = Shape::new(i);
            shape.detail = 1.;
            shape.area[17] *= 0.74;
            shape.span[17] = 1.07;
            shape.opening[17] = [0.08, 0.1, 0.61, 0.12, 0.09];
            moving.approach(start + (i + 3) % PER_SPEAKER, 0.6, 192);
            moving.approach(i, 0.25, 192);
            moving.approach(i, 1., 192);
            // Compare the operators under the same loading. Clear the
            // prescribed motion impulse only for this isolated impulse test.
            moving.deform(&shape, 192);
            moving.wall_delta = ZERO;
            let mut direct = MovingField::frozen(i, 96000., &shape, None);
            assert_eq!(moving.op.compression, direct.op.compression, "scan {i}");
            assert_eq!(moving.op.momentum, direct.op.momentum, "scan {i}");
            for n in 0..2048 {
                let inlet = if n < 16 { 100. } else { 0. };
                assert_eq!(
                    moving.step(inlet, 0.),
                    direct.step(inlet, 0.),
                    "scan {i}, sample {n}"
                );
            }
        }
    }
}
