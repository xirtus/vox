//! Reduced flexible velum with a laterally resolved velopharyngeal port.
//! A strip's coordinate is its anterior excursion from the closed posture.
//! Motion also lowers the knee of the palate. The attachment at the hard
//! palate stays fixed. All length coordinates are mm, loads N, pressure Pa.
//! Position mode applies impedance to a desired shape. In muscle mode the
//! aperture emerges from active tensions, passive elasticity and contact.
use crate::{
    controls::{
        Controls,
        Key::{self, *},
    },
    muscle::active,
    registration::Registration,
    tongue::{NZ, Tongue, V, dorsal},
    tract::PER_SPEAKER,
};
use chimera::math::{cos, exp, sin, sqrt};

pub const ACROSS: usize = 7;
pub const ALONG: usize = 9;
pub const MUSCLES: [Key; 6] = [
    Levator,
    Palatoglossus,
    TensorVeli,
    Palatopharyngeus,
    Uvula,
    Constrictor,
];
const PROFILE: [f64; ACROSS] = [0., 0.61, 0.91, 1., 0.91, 0.61, 0.];
pub const VIEW: usize = ALONG * ACROSS * 2 * 3 + ACROSS * 2 + 6 + 5;

#[derive(Debug, Clone, Default)]
pub struct Palate {
    pub excursion: [f64; ACROSS],
    velocity: [f64; ACROSS],
    pub clearance: [f64; ACROSS],
    pub aperture: f64,
    pub tongue_forces: [V; NZ],
    pub tension: [f64; 6],
    pub contact: f64,
    pub activation: [f64; 6],
    pub bow: f64,
    pub wall: f64,
    pub pad: f64,
    secondary_speed: [f64; 3],
    pub pressure: f64,
    short: bool,
}

fn lateral(k: usize) -> f64 {
    (k as f64 - 3.) / 3.
}
impl Palate {
    pub fn width(&self) -> f64 {
        if self.short { 23. } else { 26. }
    }
    fn posterior(&self) -> f64 {
        if self.short { -39.5 } else { -50.5 }
    }
    fn height(&self) -> f64 {
        if self.short { -7.8 } else { -10.5 }
    }
    fn pinch(&self, k: usize) -> f64 {
        let z = lateral(k);
        self.wall * (0.22 + 0.78 * z * z)
    }
    fn obstruction(&self, k: usize) -> f64 {
        self.pinch(k) + self.pad * (1. - lateral(k).abs()).powi(2)
    }
    /// Sagittal beams span the fixed palatine aponeurosis, muscle sling,
    /// posterior contact pad and uvular tip. Surface 0 is nasal, 1 oral.
    /// The posterior edge used in the flux integral is point (5,k,0).
    pub fn node(&self, i: usize, k: usize, surface: usize) -> V {
        let z = lateral(k);
        let q = self.excursion[k];
        let x = self.posterior() + z * z * 4.;
        let y = self.height() - z * z * 1.8;
        let width = self.width() * 0.5;
        let span = -10. - x;
        let h = [0., 0.08, 0.22, 0.5, 0.78, 1., 1.04, 1., 0.98][i];
        let b = [0., 0.27, 0.83, 1., 0.6, 0., 0., 0., 0.][i] * self.bow;
        let thick = [5.2, 6.3, 7.1, 8.1, 9., 9., 7., 4., 2.][i];
        let mut u = [0., 0.23, 0.50, 0.71, 0.91, 1., 0.97, 0.87, 0.79][i];
        if i >= 6 {
            u -= 0.04 * z * z;
        }
        let mut a = V(
            -10. - span * u,
            [4., 3.6, 3., 1.7, y * 0.25, y, y - 5., y - 11., y - 15.][i],
            z * (width + [2., 4., 4., 3., 1., 0., 0., -3., -8.][i]),
        );
        let bulge = self.pad * (1. - z.abs()).powi(2);
        a.0 += h * q - bulge * [0., 0., 0., 0.16, 0.45, 1., 0.47, 0.1, 0.][i];
        a.1 += b - h * q * 1.05;
        if i >= 6 {
            // The medial uvula hangs below the two palatal arches.
            a.1 += (i - 5) as f64 * (3.4 * z * z + 0.42 * bulge);
        }
        if surface == 1 {
            a.0 += thick * [0.02, 0.08, 0.17, 0.35, 0.74, 1., 0.95, 0.76, 0.47][i];
            a.1 -= thick * [1., 1., 0.98, 0.85, 0.54, 0.14, -0.12, -0.44, -0.52][i];
        }
        a
    }
    // These same attachment points are published in the monitor for
    // the dissection view. Levator and the posterior pillar are fixed in
    // the head frame, the common sling follows the elastic surface.
    pub fn attachment(&self, side: f64) -> [V; 2] {
        [
            V(self.posterior() + 8., self.height() + 36., side * 23.),
            V(self.posterior() - 2., self.height() - 39., side * 16.),
        ]
    }
    pub fn sling(&self, k: usize) -> V {
        self.node(4, k, 0) + V(4., -3., 0.)
    }
    pub fn step(&mut self, c: &Controls, dt: f64, delta_pa: f64, tongue: &Tongue) {
        self.step_registered(c, dt, delta_pa, tongue, Registration::at(c[Scan] as usize));
    }
    pub fn step_registered(
        &mut self,
        c: &Controls,
        dt: f64,
        delta_pa: f64,
        tongue: &Tongue,
        registration: Registration,
    ) {
        let index = c[Scan] as usize;
        self.short = index >= PER_SPEAKER;
        let muscles = c[PalateDrive] > 0.;
        let angle = registration.angle;
        let (co, si) = (cos(angle), sin(angle));
        let mut targets = [0.; ACROSS];
        let dx = self.width() / 6.;
        let area = PROFILE.iter().sum::<f64>() * dx;
        for (k, q) in targets.iter_mut().enumerate() {
            *q = c[Velum] / area * PROFILE[k] * (1. + c.fraction(PalateBalance) * lateral(k));
        }
        self.pressure += (1. - exp(-dt / 0.008)) * (delta_pa.clamp(-2500., 2500.) - self.pressure);
        for (a, key) in self.activation.iter_mut().zip(MUSCLES) {
            let e = if muscles { c.fraction(key) } else { 0. };
            *a += (1. - exp(-dt / if e > *a { 0.016 } else { 0.032 })) * (e - *a);
        }
        let [lift, lower, tensor, pp, mu, constrict] = self.activation;
        let goals = [
            if muscles {
                1.4 * lift + tensor * 2.3 - 1.5 * lower
            } else {
                c[PalateBow]
            },
            4.8 * constrict + 2.1 * pp,
            3.2 * mu,
        ];
        let steps = 4;
        let h = dt / (steps as f64);
        let rest = if muscles { 5.4 } else { 0. };
        let kappa = if muscles { 10.5 } else { 58. };
        for _ in 0..steps {
            for (i, x) in [&mut self.bow, &mut self.wall, &mut self.pad]
                .into_iter()
                .enumerate()
            {
                let w = [80., 82., 96.][i];
                let rate = &mut self.secondary_speed[i];
                *rate += h * (w * w * (goals[i] - *x) - 1.85 * w * *rate);
                *x += h * *rate;
            }
            let old = self.excursion;
            self.contact = 0.;
            self.tongue_forces.fill(V::default());
            self.tension = [0., 0., tensor * 1.2, 0., mu * 0.48, constrict * 1.8];
            for k in 1..ACROSS - 1 {
                let z = lateral(k);
                let q = old[k];
                let v = self.velocity[k];
                let profile = PROFILE[k];
                // Generalized forces via F · dr/dq at an insertion in the
                // muscle sling. Paired lateral fibers meet at the midline.
                let side = if z < 0. { -1. } else { 1. };
                let p = self.sling(k);
                let jac = V(0.78, -0.819, 0.);
                let pull = |origin: V, tension: f64| {
                    let line = origin - p;
                    let neutral = line + jac * (q - 4. * profile);
                    let l0 = sqrt(neutral.dot(neutral)).max(8.);
                    let dir = line.unit();
                    let strength =
                        tension * active(sqrt(line.dot(line)) / l0, -dir.dot(jac) * v / l0);
                    (dir * strength, strength)
                };
                let [upper, lower_anchor] = self.attachment(side);
                let (levator, lt) = pull(upper, 0.222 * lift);
                let (pillar, pt) = pull(lower_anchor, 0.088 * pp);
                let tip = tongue.x[dorsal(2, k - 1)] * 1000.;
                let u = V(
                    registration.glottis[0] + tip.0 * co - tip.1 * si,
                    registration.glottis[1] + tip.0 * si + tip.1 * co,
                    tip.2,
                );
                let (pg, gt) = pull(u, 0.115 * lower);
                self.tension[0] += lt;
                self.tension[1] += gt;
                self.tension[3] += pt;
                // Equal and opposite traction on the actual tongue surface.
                self.tongue_forces[k - 1] = V(-pg.0 * co - pg.1 * si, pg.0 * si - pg.1 * co, -pg.2);
                let desired = |j: usize| {
                    if muscles {
                        rest * PROFILE[j]
                    } else {
                        targets[j]
                    }
                };
                let diff = |j: usize| old[j] - desired(j);
                let curved = diff(k - 1) + diff(k + 1) - 2. * diff(k);
                let coupling = 8. + tensor * 28.;
                let mass = 0.00088;
                let drag = 1.85 * sqrt(mass * kappa);
                let passive = (-kappa * diff(k) + coupling * curved - drag * v) * 0.001;
                let pressure = -self.pressure * dx * 10. * 1e-6 * profile;
                let drive = (levator + pg + pillar).dot(jac);
                let load = passive + pressure + drive;
                let next_v = v + h * load * 1000. / mass;
                let next = q + h * next_v;
                let contact = self.obstruction(k);
                self.excursion[k] = next.clamp(contact, 15.);
                self.velocity[k] = if next < contact {
                    self.contact -= next_v.min(0.) * mass * 0.001 / h;
                    0.
                } else if next > 15. {
                    0.
                } else {
                    next_v
                };
                self.clearance[k] = (self.excursion[k] - contact).max(0.);
            }
            // End strips attach to the pharyngeal arches, with zero gap.
            self.excursion[0] = self.obstruction(0);
            self.excursion[6] = self.obstruction(6);
        }
        self.aperture = dx * self.clearance.iter().sum::<f64>();
    }
    /// Coupling to the oral surface. The back of a lowered palate encroaches
    /// on the pharynx. Translating it also changes tongue contact clearance.
    pub fn intrusion(&self, station: f64, z: f64) -> f64 {
        let nearest = ((z * 3.).round() + 3.).clamp(0., 6.) as usize;
        let d = station - if self.short { 16. } else { 18. };
        let extent = (1. - d * d / 20.).max(0.);
        let lift = self.bow * (1. - z * z);
        extent * (0.79 * self.excursion[nearest] - lift)
    }
    pub fn monitor(&self, out: &mut [f32]) {
        let mut j = 0;
        for i in 0..ALONG {
            for k in 0..ACROSS {
                for surface in 0..2 {
                    for x in self.node(i, k, surface).array() {
                        out[j] = x as f32;
                        j += 1;
                    }
                }
            }
        }
        for x in self
            .clearance
            .into_iter()
            .chain(self.excursion)
            .chain(self.tension)
            .chain([
                self.aperture,
                self.contact,
                self.pressure,
                self.bow,
                self.wall,
            ])
        {
            out[j] = x as f32;
            j += 1;
        }
        debug_assert_eq!(j, VIEW);
    }
}
