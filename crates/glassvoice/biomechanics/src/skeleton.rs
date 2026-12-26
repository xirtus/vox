//! Sagittal mandible, hyoid and larynx. Coordinates in mm, loads in N.
//! The mandible rotates and slides along a prescribed condylar path.
//! The hyoid moves in two directions and is tethered to the larynx.
//! Landmarks are estimated from the chosen MRI guides. Facial asymmetry,
//! individual joint disks and out-of-plane motion are outside this model.
use crate::{
    controls::{
        Controls,
        Key::{self, *},
    },
    muscle::{active, loaded_force},
    tongue::V,
};
use chimera::math::sqrt;

pub const MUSCLES: [Key; 9] = [
    Masseter,
    Temporalis,
    Digastric,
    Geniohyoid,
    Suprahyoid,
    Stylohyoid,
    Infrahyoid,
    Thyrohyoid,
    Sternothyroid,
];
const COUNT: usize = MUSCLES.len();
mod clearance;
pub(crate) use clearance::Clearance;

const MASS: [f64; 4] = [0.000058, 0.000025, 0.000025, 0.00004]; // N s² / mm
const LIMITS: [(f64, f64); 4] = [(-7., 20.), (-11., 13.), (-10., 14.), (-10., 10.)];
const ZERO: V = V(0., 0., 0.);
const X: V = V(1., 0., 0.);
const Y: V = V(0., 1., 0.);

#[derive(Clone, Copy, Default, Debug)]
pub struct Skeleton {
    pub q: [f64; 4],         // gape, anterior hyoid, superior hyoid, active larynx lift
    pub(crate) descent: f64, // positive down from this scan's resting position
    pub rate: [f64; 4],
    pub tension: [f64; COUNT],
    pub load: [f64; 4],
}

/// A material point with its derivative w.r.t. all generalized coordinates.
#[derive(Clone, Copy)]
struct Point {
    x: V,
    rest: V,
    d: [V; 4],
}
impl Point {
    fn fixed(x: V) -> Self {
        Self {
            x,
            rest: x,
            d: [ZERO; 4],
        }
    }
}
#[derive(Clone, Copy)]
pub struct Tendon {
    pub start: V,
    pub end: V,
    pub length: f64,
    pub optimal: f64,
    pub jac: [f64; 4],
}
fn path(a: Point, b: Point) -> Tendon {
    let v = b.x - a.x;
    let l = sqrt(v.dot(v));
    let opt = b.rest - a.rest;
    let dir = v * (1. / l.max(1e-8));
    Tendon {
        start: a.x,
        end: b.x,
        length: l,
        optimal: sqrt(opt.dot(opt)).max(8.),
        jac: std::array::from_fn(|j| dir.dot(b.d[j] - a.d[j])),
    }
}

impl Skeleton {
    // Mandibular reference point relative to the condyle in mm. Translation
    // along the eminence accounts for part of the horizontal chin excursion.
    const ARM: V = V(82., -34., 0.);
    const SLIDE: f64 = 0.28;
    fn mandible(&self, chin: V, offset: V) -> Point {
        let r = Self::ARM;
        let q = self.q[0];
        let rr = r.dot(r);
        let y = r.1 - q;
        let x = sqrt(rr - y * y);
        let local = r + offset;
        let rotate = |a: f64, b: f64| {
            let c = (r.0 * a + r.1 * b) / rr;
            let s = (r.0 * b - r.1 * a) / rr;
            V(c * local.0 - s * local.1, s * local.0 + c * local.1, 0.)
        };
        let slide = X * Self::SLIDE;
        Point {
            x: chin - r + rotate(x, y) + slide * q,
            rest: chin + offset,
            d: [rotate(y / x, -1.) + slide, ZERO, ZERO, ZERO],
        }
    }
    pub fn anchors(&self) -> [V; 2] {
        [self.mandible(ZERO, ZERO).x, V(self.q[1], self.q[2], 0.)]
    }
    pub fn anchor_rates(&self) -> [V; 2] {
        [
            self.mandible(ZERO, ZERO).d[0] * self.rate[0],
            V(self.rate[1], self.rate[2], 0.),
        ]
    }
    pub fn paths(&self, origins: [V; 4]) -> [Tendon; COUNT] {
        let [chin, styloid, hyoid, _] = origins.map(|a| a * 1000.);
        let fixed = Point::fixed;
        let jaw = |x, y| self.mandible(chin, V(x, y, 0.));
        let hy = |x, y| {
            let rest = hyoid + V(x, y, 0.);
            Point {
                rest,
                x: rest + V(self.q[1], self.q[2], 0.),
                d: [ZERO, X, Y, ZERO],
            }
        };
        // The local origin is the inlet between the folds. Anchor the strap
        // muscles on the outer thyroid lamina, leaving their resting lengths
        // dependent on each scan's hyoid height.
        let rest = V(7., 1. - self.descent, 0.);
        let thyroid = Point {
            rest,
            x: rest + Y * self.q[3],
            d: [ZERO, ZERO, ZERO, Y],
        };
        let sternum = fixed(V(-4., -78., 0.));
        [
            path(jaw(-52., 0.), fixed(chin + V(-43., 45., 0.))),
            path(jaw(-42., 26.), fixed(chin + V(-56., 86., 0.))),
            path(jaw(0., -4.), hy(-5., -3.)),
            path(jaw(0., 1.), hy(1., 1.)),
            path(jaw(-23., 6.), hy(-3., 1.)),
            path(hy(-5., 0.), fixed(styloid)),
            path(hy(1., -1.), sternum),
            path(hy(-2., 0.), thyroid),
            path(thyroid, sternum),
        ]
    }
    pub fn step(&mut self, dt: f64, c: &Controls, origins: [V; 4], reaction: [V; 2]) {
        self.step_registered(dt, c, origins, reaction, None, ZERO);
    }
    pub(crate) fn step_registered(
        &mut self,
        dt: f64,
        c: &Controls,
        origins: [V; 4],
        reaction: [V; 2],
        clearance: Option<&Clearance>,
        root_force: V,
    ) {
        self.descent = c[RestDescent];
        let [jaw, hyoid] = reaction;
        self.load = [
            jaw.dot(self.mandible(ZERO, ZERO).d[0]),
            hyoid.0,
            hyoid.1,
            0.,
        ];
        let direct = c[JawDrive] == 0.;
        let target = [c[Jaw], c[HyoidX], c[HyoidY], c[Larynx]];
        let mass = MASS;
        let k = [0.36, 0.35, 0.34, 0.31];
        let limits = LIMITS;
        // In position mode the imposed motion is a critically damped drive.
        // The external supports supply the reaction and hold the requested pose.
        // With free supports the same tissue loads enter the equations below.
        if direct {
            self.tension.fill(0.);
            for i in 0..4 {
                // The position servo yields to tongue contact with the
                // hyoid. Tangential and separated targets remain unchanged.
                let change = [0., root_force.0, root_force.1, 0.][i] / 1.1;
                let w = [61., 70., 70., 64.][i];
                let a = w * w * (target[i] + change - self.q[i]) - 2. * w * self.rate[i];
                self.rate[i] += dt * a;
            }
        } else {
            // Implicit linear solve. Couple hyoid and thyroid using the
            // equal and opposite load of the intervening membrane.
            let mut diag = [0.; 4];
            let mut rhs = [0.; 4];
            for i in 0..4 {
                let inert = mass[i] / dt;
                diag[i] = inert + dt * k[i] + 1.8 * sqrt(mass[i] * k[i]);
                rhs[i] = self.load[i] + inert * self.rate[i] - k[i] * self.q[i];
            }
            let tether = 0.58;
            let delta = tether * (self.q[2] - self.q[3]);
            rhs[2] -= delta;
            rhs[3] += delta;
            let a = tether * dt + 0.0032;
            let det = diag[2] * diag[3] + a * (diag[2] + diag[3]);
            let solve = |b: [f64; 4]| {
                [
                    b[0] / diag[0],
                    b[1] / diag[1],
                    ((diag[3] + a) * b[2] + a * b[3]) / det,
                    ((diag[2] + a) * b[3] + a * b[2]) / det,
                ]
            };
            self.rate = solve(rhs);
            // Effective force capacity for the two sides together, calibrated
            // for speech excursions. Each contraction acts on both endpoints.
            let strength = [11.2, 6.9, 14.6, 5.3, 7.8, 6., 6.1, 4.2, 6.8];
            let paths = self.paths(origins);
            let mut mobilities = [[0.; 4]; COUNT];
            let mut compliance = [0.; COUNT];
            let mut iso = [0.; COUNT];
            for (i, p) in paths.iter().enumerate() {
                iso[i] = c.fraction(MUSCLES[i]) * strength[i] * active(p.length / p.optimal, 0.);
                mobilities[i] = solve(p.jac);
                for (j, &mobility) in mobilities[i].iter().enumerate() {
                    compliance[i] += p.jac[j] * mobility / p.optimal;
                    self.rate[j] -= mobility * self.tension[i];
                }
            }
            for _ in 0..10 {
                let mut err: f64 = 0.;
                for (i, p) in paths.iter().enumerate() {
                    let speed =
                        p.jac.iter().zip(self.rate).map(|(a, b)| a * b).sum::<f64>() / p.optimal;
                    let free = speed + compliance[i] * self.tension[i];
                    let next = loaded_force(iso[i], free, compliance[i]);
                    let d = next - self.tension[i];
                    err = err.max(d.abs());
                    self.tension[i] = next;
                    for (v, m) in self.rate.iter_mut().zip(mobilities[i]) {
                        *v -= m * d;
                    }
                }
                if err < 1e-8 {
                    break;
                }
            }
        }
        for (i, (min, max)) in limits.into_iter().enumerate() {
            let next = self.q[i] + dt * self.rate[i];
            self.q[i] = next.clamp(min, max);
            if self.q[i] != next {
                self.rate[i] = 0.;
            }
        }
        if let Some(contact) = clearance {
            contact.constrain(self, direct);
            return;
        }
        // A unilateral stop represents the finite thickness of the hyoid
        // body and the anterior thyroid rim. In muscle mode share the
        // correction by inverse mass. In position mode the larynx is a
        // prescribed boundary. Lift the hyoid clear of it on contact.
        // Cancel only closing velocity so separation is unconstrained.
        let separation = 1000. * origins[2].1 + self.q[2] - self.q[3] + self.descent;
        if separation < 7. {
            let a = if direct {
                1.
            } else {
                mass[3] / (mass[2] + mass[3])
            };
            let closing = (self.rate[3] - self.rate[2]).max(0.);
            self.q[2] += a * (7. - separation);
            self.q[3] -= (1. - a) * (7. - separation);
            self.rate[2] += a * closing;
            self.rate[3] -= (1. - a) * closing;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tongue::{Boundary, Tongue};

    #[test]
    fn opposed_targets_do_not_invert_the_hyoid_and_thyroid() {
        for scan in 0..crate::tract::N_SCAN {
            let o = Tongue::new(scan).origins;
            let rest = o[2].1 * 1000.;
            assert!((8.0..40.0).contains(&rest), "scan {scan}: {rest}");
            let mut s = Skeleton::default();
            let mut c = Controls::default();
            c.set(HyoidY, -10.);
            c.set(Larynx, 10.);
            for _ in 0..1500 {
                s.step(0.00025, &c, o, [ZERO; 2]);
                assert!(rest + s.q[2] - s.q[3] >= 7. - 1e-8);
            }
            assert!((s.q[3] - 10.).abs() < 0.01);
            assert!((rest + s.q[2] - s.q[3] - (rest - 20.).max(7.)).abs() < 0.02);
            for _ in 0..1500 {
                s.step(0.00025, &Controls::default(), o, [ZERO; 2]);
            }
            assert!(s.q[2].abs() + s.q[3].abs() < 0.02);
        }
    }
    #[test]
    fn lever_arms_follow_the_actual_attachments() {
        for scan in 0..crate::tract::N_SCAN {
            let origins = Tongue::new(scan).origins;
            let bone = Skeleton {
                q: [6., 2., -1., 3.],
                ..Skeleton::default()
            };
            for (i, element) in bone.paths(origins).iter().enumerate() {
                for j in 0..4 {
                    let mut a = bone;
                    let mut b = bone;
                    a.q[j] -= 1e-5;
                    b.q[j] += 1e-5;
                    let num = (b.paths(origins)[i].length - a.paths(origins)[i].length) / 2e-5;
                    assert!((num - element.jac[j]).abs() < 1e-7);
                }
            }
        }
    }
    #[test]
    fn muscle_actions_and_reciprocal_loads() {
        let o = Tongue::new(1).origins;
        for k in MUSCLES {
            let mut b = Skeleton::default();
            let mut c = Controls::default();
            c.set(JawDrive, 1.);
            c.set(k, 55.);
            for _ in 0..3200 {
                b.step(0.00025, &c, o, [ZERO; 2]);
            }
            let [jaw, x, y, z] = b.q;
            println!("{k:?}: {:.2?} speed {:.2?}", b.q, b.rate);
            assert!(b.rate.iter().all(|v| v.abs() < 0.5));
            assert!(match k {
                Masseter | Temporalis => jaw < -1.,
                Digastric => jaw > 1. && y > 0.,
                Geniohyoid => x > 1. && y > 0.,
                Suprahyoid => y > 1. && z > 0.,
                Stylohyoid => x < 0. && y > 1.,
                Infrahyoid => y < -1. && z < 0.,
                Thyrohyoid => y < 0. && z > 0.,
                Sternothyroid => z < -1. && y < 0.,
                _ => false,
            });
        }
    }
    #[test]
    fn tongue_can_pull_a_free_hyoid_and_a_held_jaw_can_resist() {
        for held in [false, true] {
            let mut tongue = Tongue::default();
            let mut bone = Skeleton::default();
            let mut c = Controls::default();
            c.set(JawDrive, if held { 0. } else { 1. });
            c.set(TongueDrive, 1.);
            c.set(Hyo, 80.);
            for _ in 0..1100 {
                bone.step(0.00025, &c, tongue.origins, tongue.reaction);
                let boundary = Boundary {
                    supports: bone.anchors().map(|v| v * 0.001),
                    rates: bone.anchor_rates().map(|v| v * 0.001),
                    ..Boundary::default()
                };
                tongue.step(0.00025, &c, &boundary);
            }
            println!("held {held} q {:.4?}, reaction {:.4?}", bone.q, bone.load);
            assert!(bone.load[2] > 0.1);
            if held {
                assert_eq!(bone.q, [0.; 4]);
            } else {
                assert!(bone.q[2] > 0.2);
            }
        }
    }
}
