//! Registered tongue root and hyoid constraint. The old reference is used
//! unchanged in recording fits. Only the reference, never the measured air
//! area, changes when fitting the cage to the bone.
use super::{Boundary, COUNT, NX, NY, NZ, Tongue, V, ZERO, anatomy};
use crate::{
    registration::Registration,
    tract::{N_SCAN, Transition},
};
use chimera::math::{cos, sin};
use serde::Deserialize;
use std::sync::OnceLock;

pub(super) struct Cage {
    pub nodes: [V; COUNT],
    stations: [f64; NX],
}

pub(super) fn cage(scan: usize) -> &'static Cage {
    static CAGES: OnceLock<Vec<Cage>> = OnceLock::new();
    #[derive(Deserialize)]
    struct Rest {
        ribs: [[f64; 5]; NX],
        stations: [f64; NX],
    }
    &CAGES.get_or_init(|| {
        let data: Vec<Rest> =
            serde_json::from_str(include_str!("../../data/tongue-base.json")).unwrap();
        assert_eq!(data.len(), N_SCAN);
        data.into_iter()
            .map(|s| Cage {
                nodes: std::array::from_fn(|n| {
                    let [ax, ay, bx, by, w] = s.ribs[n / (NY * NZ)];
                    let z = (n % NZ) as f64 * 0.5 - 1.;
                    let t = 0.5 + (0.5 * ((n / NZ) % NY) as f64 - 0.5) * (1. - 0.28 * z * z);
                    V(bx + (ax - bx) * t, by + (ay - by) * t, w * z) * 0.001
                }),
                stations: s.stations,
            })
            .collect()
    })[scan]
}

#[derive(Clone, Copy, Default)]
pub(super) struct Stop {
    pub normal: V,
    pub gap: f64,
    speed: f64,
    load: f64,
    hits: usize,
}

// Project onto the intersection of two half spaces. a and b are
// signed violations along unit inward normals with dot product c.
// A negative multiplier would let a surface pull the tongue.
fn corrections(a: f64, b: f64, c: f64) -> (f64, f64) {
    if a <= 0. && b <= 0. {
        return (0., 0.);
    }
    if a >= 0. && b <= c * a {
        return (a, 0.);
    }
    if b >= 0. && a <= c * b {
        return (0., b);
    }
    let det = 1. - c * c;
    if det < 1e-8 {
        // Coincident or inconsistent parallel targets. Protect the bone.
        return (a.max(0.), 0.);
    }
    ((a - c * b) / det, (b - c * a) / det)
}

impl Tongue {
    pub(crate) fn registered(&self) -> bool {
        self.stop.gap > 0.
    }

    /// Retain offsets and velocities that fit the new reference shape.
    /// All weights matter when resuming an interrupted vowel transition.
    pub(crate) fn register(&mut self, t: &Transition, second: bool, on: bool) -> [f64; NX] {
        let changing = self.registered() != on;
        let mut stations = [0.; NX];
        let mut nodes = [ZERO; COUNT];
        for (i, &w) in t.weights.iter().enumerate() {
            if w == 0. {
                continue;
            }
            let at = if on {
                cage(i).stations
            } else {
                anatomy(i).stations
            };
            for j in 0..NX {
                stations[j] += at[j] * w;
            }
            if changing {
                for (j, p) in nodes.iter_mut().enumerate() {
                    let v = if on {
                        cage(i).nodes[j]
                    } else {
                        anatomy(i).at(j)
                    };
                    *p += v * w;
                }
            }
        }
        if changing {
            for (n, p) in nodes.into_iter().enumerate() {
                self.x[n] += p - self.rest[n];
                self.rest[n] = p;
            }
            self.rebuild();
            // Old displacements can fold a thinner reference element.
            // Back off displacement and velocity together if so.
            self.measure_volume();
            if self.min_j < 0.40 {
                for n in 0..COUNT {
                    self.x[n] = (self.rest[n] * 0.8) + self.x[n] * 0.2;
                    self.v[n] = self.v[n] * 0.2;
                }
            }
        }
        self.stop = if on {
            let a = Registration::blend(t).angle;
            let (s, c) = (sin(a), cos(a));
            // Tangent envelope of the superior hyoid surface in the
            // skull frame. Remaining clearance lets the root slide.
            let (x, y, gap) = crate::skeleton::Clearance::root_plane(second);
            Stop {
                normal: V(c * x + s * y, c * y - s * x, 0.),
                gap: if changing { gap * 0.001 } else { self.stop.gap },
                ..self.stop
            }
        } else {
            Stop::default()
        };
        stations
    }

    pub(crate) fn set_height(&mut self, gap: f64, dt: f64) {
        self.stop.speed = ((gap - self.stop.gap) / dt).clamp(-0.6, 0.6);
        self.stop.gap = gap;
    }

    pub(crate) fn project_switch(&mut self, b: &Boundary) {
        // The legacy reference can already extend far beyond a rising
        // hyoid. Resolve that displacement by continuation, not one
        // impact. This switch changes the reference anatomy, not time.
        let mut v = self.v;
        if self.registered() {
            let n = self.stop.normal;
            let origin = self.origins[2] + b.supports[1];
            let end = self.stop.gap;
            let mut start = end;
            for x in self.x {
                start = start.min((x - origin).dot(n));
            }
            // Initial overlap deeper than the smallest element altitude
            // has no reliable deformation history. Refit from rest.
            if end - start > 0.002 {
                self.x = self.rest;
                v.fill(ZERO);
                start = self
                    .x
                    .iter()
                    .map(|x| (*x - origin).dot(n))
                    .fold(end, f64::min);
            }
            let steps = ((end - start) / 0.0002).ceil().min(180.) as usize;
            for i in 1..=steps {
                self.stop.gap = start + (end - start) * i as f64 / steps as f64;
                self.contact_pressure(b, 0.00025);
            }
            self.stop.gap = end;
            self.stop.load = 0.;
            self.reaction[1] = ZERO;
        } else {
            self.stop_palate(b);
            self.measure_volume();
            if self.min_j < 0.6 {
                for n in 0..COUNT {
                    self.x[n] = (self.x[n] + self.rest[n]) * 0.5;
                }
            }
        }
        self.v = v;
    }

    fn constrain(&mut self, b: &Boundary, dt: f64) {
        let origin = self.origins[2] + b.supports[1];
        let normal = self.stop.normal;
        self.stop.hits = 0;
        self.contacts = 0;
        for n in 0..COUNT {
            let i = n / (NY * NZ);
            let k = n % NZ;
            let bone = self.stop.gap - (self.x[n] - origin).dot(normal);
            let palate = ZERO - b.normal[i];
            let roof = if n == super::dorsal(i, k) {
                (self.rest[n] - self.x[n]).dot(palate) - b.gap_mm[i][k] * 0.001
            } else {
                -1.
            };
            if bone < -1e-12 && roof < -1e-12 {
                continue;
            }
            let c = normal.dot(palate);
            let (h, p) = corrections(bone, roof, c);
            self.x[n] += normal * h + palate * p;
            let on_bone = bone - h - c * p >= -1e-12;
            let on_roof = roof - p - c * h >= -1e-12;
            self.stop.hits += usize::from(on_bone);
            self.contacts += usize::from(on_roof);
            self.contact_mm = self.contact_mm.max(roof * 1000.);
            // Only a closed contact can transfer an impulse. Correcting
            // one surface at a time can push a node through the other.
            let vh = (b.rates[1] - self.v[n]).dot(normal) + self.stop.speed;
            let vp = -self.v[n].dot(palate);
            let (dh, dp) = match (on_bone, on_roof) {
                (true, true) => corrections(vh, vp, c),
                (true, false) => (vh.max(0.), 0.),
                (false, true) => (0., vp.max(0.)),
                _ => continue,
            };
            self.v[n] += normal * dh + palate * dp;
            self.stop.load += dh * self.mass[n] / dt;
        }
    }

    pub(super) fn contact_pressure(&mut self, b: &Boundary, dt: f64) {
        // Resolve closing velocities before solving for pressure. Otherwise
        // tissue already inside the stop appears to have usable volume.
        self.stop.load = 0.;
        self.contact_mm = 0.;
        self.constrain(b, dt);
        self.stop.load += self.preserve_volume(b, dt);
        // Pressure can create new contacts. Count only the final ones
        // but return the entire impulse across both projections.
        self.constrain(b, dt);
        self.reaction[1] += self.bone_load();
    }

    pub(crate) fn bone_load(&self) -> V {
        self.stop.normal * (-self.stop.load)
    }

    /// Flag, minimum nodal clearance (mm), number of active nodes,
    /// and total normal reaction (N) in the last tissue substep.
    pub fn root_contact(&self, hyoid_shift: V) -> [f32; 4] {
        if !self.registered() {
            return [0.; 4];
        }
        let origin = self.origins[2] + hyoid_shift;
        let clearance = self
            .x
            .iter()
            .map(|p| (*p - origin).dot(self.stop.normal) - self.stop.gap)
            .fold(f64::INFINITY, f64::min);
        [
            1.,
            (clearance * 1000.) as f32,
            self.stop.hits as f32,
            self.stop.load as f32,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tract::PER_SPEAKER;

    #[test]
    fn simultaneous_contacts_never_pull_or_close() {
        for c in [-0.93, -0.3, 0., 0.59, 0.98] {
            for a in [-0.3, 0., 0.5, 1.2] {
                for b in [-0.2, 0., 0.2, 1.4] {
                    let (x, y) = corrections(a, b, c);
                    let (u, v) = (x + c * y - a, y + c * x - b);
                    assert!(x >= 0. && y >= 0.);
                    assert!(u >= -1e-12 && v >= -1e-12);
                    assert!((x * u).abs() + (y * v).abs() < 1e-11);
                }
            }
        }
    }

    #[test]
    fn changing_reference_during_an_interrupted_scan_keeps_all_weights() {
        for i in 0..N_SCAN {
            let mut t = Tongue::new(i);
            let mut path = Transition::new(i);
            for k in [3, 5, 11] {
                let next = i / PER_SPEAKER * PER_SPEAKER + (i + k) % PER_SPEAKER;
                t.approach(next, path.step(next, 0.06, 0.145));
            }
            let original = t.rest;
            let second = i >= PER_SPEAKER;
            t.register(&path, second, true);
            for (j, &p) in t.x.iter().enumerate() {
                let exact = path
                    .weights
                    .iter()
                    .enumerate()
                    .fold(ZERO, |a, (s, &w)| a + cage(s).nodes[j] * w);
                assert!((exact - p).len() < 1e-12);
            }
            t.register(&path, second, false);
            for (p, q) in original.into_iter().zip(t.x) {
                assert!((p - q).len() < 1e-12);
            }
        }
    }
}
