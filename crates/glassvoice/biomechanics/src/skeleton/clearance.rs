//! Three conservative support planes fitted to the registered larynx surfaces.
//! The hyoid is suspended above the thyroid rim and in front of the blade
//! of the epiglottis. These dimensions are engineering fits in mm, not
//! measurements of the two speakers or a contact law for swallowing.
use super::{LIMITS, MASS, Skeleton, V};
use chimera::math::{cos, sin};

pub(crate) struct Clearance {
    planes: [([f64; 4], f64); 3],
    advance: V,
    stretch: f64,
    second: bool,
}

impl Clearance {
    pub(crate) fn new(
        hyoid: V,
        angle: f64,
        subject: usize,
        scale: f64,
        length: f64,
        tilt: f64,
    ) -> Self {
        // The muscle attachment coordinates are in a rotated MRI frame.
        // The larynx travels vertically in the common skull frame.
        let (s, c) = (sin(angle), cos(angle));
        let rim = if subject == 0 {
            (10. * scale + 3.7).max(14.)
        } else {
            // S2's fitted body sits farther anterior. The previous rim
            // lifted the hyoid at rest in scan 36 and displaced the airway.
            8.3 * scale + 2.3 + 1.1 * ((length - 15.) / 4.5).clamp(0., 1.)
        };
        let plane = |x: f64, y: f64, gap: f64| {
            let n = [0., x * c + y * s, y * c - x * s, -y];
            (n, gap - 1000. * (n[1] * hyoid.0 + n[2] * hyoid.1))
        };
        // The superior end of the epiglottis can extend beyond the
        // hyoid tangent, especially with a large larynx on the smaller
        // head. Use the blade's most upright angle (0.10 rad) and its
        // moving thyroid attachment to bound that projection.
        let second = subject == 1;
        let (x, y, gap) = Self::root_plane(second);
        let peak = if second { 22.8 } else { 22.2 };
        let stem_x = 0.5 * length - 2. * cos(tilt) + 2.65 * sin(tilt);
        let stem_y = 2. * sin(tilt) + 2.65 * cos(tilt);
        let blade = scale * (x * stem_x + y * stem_y + peak);
        Self {
            second,
            advance: V(c, -s, 0.),
            stretch: ((length - 15.) / 4.5).clamp(0., 1.),
            planes: [
                plane(0., 1., rim),
                plane(1., 0.58, 3.9 + scale * (0.5 * length + 0.58 * 7.)),
                plane(x, y, blade + 0.15 - gap),
            ],
        }
    }

    // Skull-frame normals and unloaded superior hyoid heights in mm.
    pub(crate) fn root_plane(second: bool) -> (f64, f64, f64) {
        if second {
            (0.5, 0.8660254037844386, 10.)
        } else {
            (0.6, 0.8, 9.15)
        }
    }
    pub(crate) fn height(&self, hyoid: V) -> f64 {
        let x = 1000. * hyoid.dot(self.advance);
        // Same posture law as larynx-model.ts. Two tangents bound the
        // support function of the lesser and greater horns as they rotate.
        let turn = self.stretch * (0.3 * ((x - 7.) / 7.).clamp(0., 1.) - 0.05);
        let top = if self.second {
            (9.46 + 4.3 * turn).max(12.25 + 23.55 * (turn - 0.25))
        } else {
            (8.79 + 5.82 * turn).max(11.97 + 31.4 * (turn - 0.25))
        };
        0.001 * Self::root_plane(self.second).2.max(top + 0.15)
    }

    pub(crate) fn constrain(&self, bone: &mut Skeleton, prescribed: bool) {
        // A normal displacement is shared by inverse mass. A prescribed
        // larynx holds its height until the hyoid runs out of travel.
        // The second plane generally also clears the first. Repeat if a
        // travel stop and the rotation of the head couple the planes.
        for _ in 0..4 {
            let mut moved = false;
            for &(normal, limit) in &self.planes {
                // The travel limits are relative to this person's resting
                // larynx. The support planes live in the scan coordinates.
                let limit = limit + normal[3] * bone.descent;
                let dot = |v: &[f64; 4]| normal[1] * v[1] + normal[2] * v[2] + normal[3] * v[3];
                if dot(&bone.q) > limit + 1e-9 {
                    continue;
                }
                let mut free = [false, true, true, !prescribed];
                for _ in 0..4 {
                    if !free[2] && normal[1].abs() < 0.15 {
                        free[3] = true;
                    }
                    let mut w = [0.; 4];
                    for i in 1..4 {
                        if free[i] {
                            w[i] = normal[i] / MASS[i];
                        }
                    }
                    let inv = dot(&w);
                    if inv < 1e-10 {
                        if prescribed && !free[3] {
                            free[3] = true;
                            continue;
                        }
                        break;
                    }
                    let correction = (limit - dot(&bone.q)).max(0.) / inv;
                    let impulse = (-dot(&bone.rate)).max(0.) / inv;
                    moved |= correction * inv > 1e-9;
                    let mut clipped = false;
                    for i in 1..4 {
                        if !free[i] {
                            continue;
                        }
                        let (low, high) = LIMITS[i];
                        let target = bone.q[i] + w[i] * correction;
                        if target < low || target > high {
                            bone.q[i] = target.clamp(low, high);
                            bone.rate[i] = 0.;
                            free[i] = false;
                            clipped = true;
                        }
                    }
                    if clipped {
                        continue;
                    }
                    for (i, weight) in w.iter().enumerate().skip(1) {
                        bone.q[i] += weight * correction;
                        bone.rate[i] += weight * impulse;
                    }
                    break;
                }
            }
            if !moved {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        registration::Registration,
        tongue::Tongue,
        tract::{N_SCAN, PER_SPEAKER},
    };
    #[test]
    fn keep_all_hyoid_stops_and_slider_travel_at_opposed_extremes() {
        for i in 0..N_SCAN {
            let hyoid = Tongue::new(i).origins[2];
            let a = Registration::at(i).angle;
            for scale in [0.7, 0.76, 1., 1.2] {
                for length in [12.5, 15., 19.5] {
                    let stop = Clearance::new(
                        hyoid,
                        a,
                        i / PER_SPEAKER,
                        scale,
                        length,
                        (length - 15.) * 0.078,
                    );
                    for prescribed in [false, true] {
                        for x in [-11., -3., 13.] {
                            for y in [-10., 0., 14.] {
                                let mut bone = Skeleton {
                                    q: [0., x, y, 10.],
                                    rate: [0., -7., -22., 8.],
                                    ..Default::default()
                                };
                                stop.constrain(&mut bone, prescribed);
                                for (v, (lo, hi)) in bone.q.into_iter().zip(LIMITS) {
                                    assert!((lo - 1e-8..=hi + 1e-8).contains(&v));
                                }
                                for (normal, limit) in stop.planes {
                                    let d = normal
                                        .into_iter()
                                        .zip(bone.q)
                                        .map(|(v, q)| v * q)
                                        .sum::<f64>()
                                        - limit;
                                    assert!(
                                        d >= -1e-6,
                                        "scan {i}, {scale}, {length}, {prescribed}, {x}, {y}, d {d}, {:?}",
                                        bone.q
                                    );
                                    if d < 1e-8 {
                                        let separating = normal
                                            .into_iter()
                                            .zip(bone.rate)
                                            .map(|(v, q)| v * q)
                                            .sum::<f64>();
                                        assert!(separating >= -1e-6, "{separating}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn contact_conserves_pair_momentum_and_does_not_stop_release() {
        let stop = Clearance::new(V(0.020, 0.014, 0.), 0., 0, 1., 15., 0.);
        let mut b = Skeleton {
            q: [0., 0., -2., 0.],
            rate: [0., 3., -3., 4.],
            ..Default::default()
        };
        let before = b.rate[2] * MASS[2] + b.rate[3] * MASS[3];
        stop.constrain(&mut b, false);
        assert!((b.q[2] - b.q[3]).abs() < 1e-10);
        assert!((b.rate[2] - b.rate[3]).abs() < 1e-10);
        assert!((before - b.rate[2] * MASS[2] - b.rate[3] * MASS[3]).abs() < 1e-10);
        assert_eq!(b.rate[1], 3.);
        let release = [0., -1., 5., -2.];
        b.rate = release;
        stop.constrain(&mut b, false);
        assert_eq!(b.rate, release);
    }
}
