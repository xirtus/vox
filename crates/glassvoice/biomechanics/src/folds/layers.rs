//! Three moving cover points over a deeper body, after Tokuda & Herzel's
//! four-mass polygon model. Each side and each station carries its own
//! momentum. The split jet applies pressure to *both* ends of each plate
//! before separation. There is no register switch, pitch target or oscillator.
//! SI parameters converted from the nominal model. See docs/biomechanics.md
//! for the extensions and the assumed mapping from elongation to tension.
use super::{Folds, STRIPS, Side, passage::passage};
use chimera::math::{exp, sqrt};

const MASS: [f64; 4] = [9e-6, 9e-6, 3e-6, 50e-6];
const K: [f64; 4] = [6., 6., 2., 30.];
const AXIAL: [f64; 4] = [1.8, 1.8, 0.6, 9.];
// For a Kelvin-Voigt link c = k tan(delta) / omega. With axial
// spring q * elastic * AXIAL and omega = q * sqrt(elastic * K / MASS),
// q cancels. Units are N s/m in the unscaled reference frame.
// AXIAL * sqrt(MASS / K) before applying the material loss factor.
const LINK: [f64; 4] = [
    0.00220454076850486,
    0.00220454076850486,
    0.0007348469228349535,
    0.01161895003862225,
];
const COVER: [usize; 3] = [0, 3, 1];
const INDEX: [usize; 4] = [0, 3, 1, 2];
const HEIGHT: [f64; 4] = [0.5, 1.5, 0.75, 0.25]; // mm for the 3 mm reference

/// Transverse component of tension in each segment of one TA path.
/// With fixed end points and fixed tension T this is the negative
/// gradient of T times the total path length. The centers are at 0.1,
/// 0.3, ... , 0.9 of the length, so end segments span only half a cell.
/// Use one force per link to apply equal, opposite reactions. The static
/// stretch factor already affects all layers. This extra active stress
/// acts on the deep tissue alone.
fn body_forces(strips: &[[Side; 2]; STRIPS], length: f64, tension: f64) -> [[f64; 2]; STRIPS] {
    let spacing = length / STRIPS as f64;
    let mut forces = [[0.; 2]; STRIPS];
    for side in 0..2 {
        let mut previous = 0.;
        for i in 0..=STRIPS {
            let end = i == 0 || i == STRIPS;
            let dz = if end { 0.5 * spacing } else { spacing };
            let current = if i < STRIPS { strips[i][side].x[2] } else { 0. };
            let dx = current - previous;
            let f = tension * dx / sqrt(dz * dz + dx * dx);
            if i > 0 {
                forces[i - 1][side] += f;
            }
            if i < STRIPS {
                forces[i][side] -= f;
            }
            previous = current;
        }
    }
    forces
}
// 2 ζ sqrt(k m) for damping ratios 0.1, 0.4, 0.4 and 0.4.
const RESISTANCE: [f64; 4] = [
    0.001469693845669907,
    0.005878775382679628,
    0.0019595917942265423,
    0.030983866769659335,
];

/// Integrate dimensionless pressure against the two linear shape functions
/// of one plate. The jet is detached past the throat. With contact, truncate
/// integration at the point where the local opening reaches zero.
#[inline]
fn plate(a: f64, b: f64, throat: f64) -> (f64, f64) {
    if a <= 0. {
        return (0., 0.);
    }
    if b <= 0. {
        let u = a / (a - b);
        return (u - 0.5 * u * u, 0.5 * u * u);
    }
    if throat == 0. {
        return (0.5, 0.5);
    }
    // 4-lane Gauss-Legendre quadrature in f32 executes all 4 divisions in one SSE2 divps.
    const X: [f32; 4] = [
        0.06943184420297371,
        0.33000947820757187,
        0.6699905217924281,
        0.9305681557970262,
    ];
    const W: [f32; 4] = [
        0.1739274225687269,
        0.3260725774312731,
        0.3260725774312731,
        0.1739274225687269,
    ];
    let af = a as f32;
    let tf = throat as f32;
    let diff = (b - a) as f32;
    let p = [
        {
            let r = tf / (af + X[0] * diff);
            W[0] * (1. - r * r)
        },
        {
            let r = tf / (af + X[1] * diff);
            W[1] * (1. - r * r)
        },
        {
            let r = tf / (af + X[2] * diff);
            W[2] * (1. - r * r)
        },
        {
            let r = tf / (af + X[3] * diff);
            W[3] * (1. - r * r)
        },
    ];
    let total = (p[0] + p[1]) + (p[2] + p[3]);
    let end = (X[0] * p[0] + X[1] * p[1]) + (X[2] * p[2] + X[3] * p[3]);
    ((total - end) as f64, end as f64)
}
#[inline]
fn aerodynamic(
    gaps: [f64; 3],
    dp: f64,
    length: f64,
    depth: f64,
    fluctuation: f64,
) -> ([f64; 3], f64) {
    let open = gaps[0].min(gaps[1]).min(gaps[2]).max(0.);
    let mut force = [0.; 3];
    let mut a = open.max(0.006);
    let load = dp.abs() * length * depth * 1e-3;
    for j in 0..3 {
        let i = if dp >= 0. { j } else { 2 - j };
        let b = gaps[i];
        let (left, right) = plate(a, b, open);
        let s = load * HEIGHT[if dp >= 0. { j } else { 3 - j }];
        if j > 0 {
            force[if dp >= 0. { i - 1 } else { i + 1 }] += s * left;
        }
        force[i] += s * right;
        if fluctuation != 0. && open > 0. {
            // plate integrates (1 - r²) times each shape function.
            // The varying kinetic pressure acts with the complementary
            // r² weights, including the node at the throat itself.
            let noise =
                fluctuation * length * depth * 1e-3 * HEIGHT[if dp >= 0. { j } else { 3 - j }];
            if j > 0 {
                force[if dp >= 0. { i - 1 } else { i + 1 }] += noise * (0.5 - left);
            }
            force[i] += noise * (0.5 - right);
        }
        if b <= open {
            break;
        }
        a = b;
    }
    (force, open)
}

/// Project the pressure on the open cover onto the two acoustic ports.
/// Each row is the area (m²) at each cover mass excited by one Pa on
/// that side. For an open passage the first weight is 1 - (h_min/h)²
/// before separation and zero beyond. The remaining exposed surface
/// sees the downstream pressure. If sealed, integrate in from each
/// side only up to the first contact. No pressure crosses a closure.
#[inline]
fn wet_areas(gaps: [f64; 3], length: f64, depth: f64, forward: bool) -> [[f64; 3]; 2] {
    let d = if forward { 1. } else { -1. };
    let (up, throat) = aerodynamic(gaps, d, length, depth, 0.);
    let down = if throat > 0. {
        std::array::from_fn(|k| {
            let area = 0.5 * length * depth * 1e-3 * (HEIGHT[k] + HEIGHT[k + 1]);
            (area - up[k]).max(0.)
        })
    } else {
        aerodynamic(gaps, -d, length, depth, 0.).0
    };
    if forward { [up, down] } else { [down, up] }
}

impl Folds {
    pub fn select_layers(&mut self, on: bool) {
        if on && !self.layered {
            for side in self.strips.iter_mut().flatten() {
                side.x[3] = (side.x[0] + side.x[1]) * 0.5;
                side.v[3] = (side.v[0] + side.v[1]) * 0.5;
            }
        }
        self.layered = on;
        if !on {
            self.surface_fraction = 0.;
            self.surface_target = 0.;
        }
    }

    pub(crate) fn cover_model(&mut self, mode: f64, initial: bool) {
        let snap = initial || !self.layered;
        self.select_layers(mode > 0.);
        self.surface_target = if mode >= 2. { 1. } else { 0. };
        if snap {
            self.surface_fraction = self.surface_target;
        }
    }

    #[inline]
    pub fn tension_factor(&self) -> f64 {
        if self.posture.length_mm == self.tension_len_cache {
            return self.tension_cache;
        }
        // Effective recruitment of longitudinal fibres with stretch.
        // Hypothesis, not a fit to either speaker. Forcing is still the
        // measured transglottal pressure, even when the folds are silent.
        1.35 * exp(0.325 * (self.posture.length_mm - 15.))
    }

    #[inline]
    pub(super) fn step_layers(&mut self, dt: f64, dp: f64, downstream: f64) -> f64 {
        if self.surface_fraction != self.surface_target {
            let step = if dt == 0. { 1. } else { dt / 0.010 };
            self.surface_fraction +=
                (self.surface_target - self.surface_fraction).clamp(-step, step);
        }
        let q = self.tension_factor();
        self.tension_len_cache = self.posture.length_mm;
        self.tension_cache = q;
        self.polygon::<false>(dt, dp, q, downstream)
    }
    /// Numerically isolate the symmetric 14 mm preparation used to test
    /// multistability. Uniform resting slit, prescribed pressure and tension.
    /// There is no respiratory plant or sound radiation in this experiment.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn isolated(&mut self, dt: f64, pressure: f64, q: f64) -> f64 {
        self.select_layers(true);
        self.posture.length_mm = 14.;
        self.posture.rear_mm = 0.;
        self.posture.thickness_mm = 3.;
        self.polygon::<true>(dt, pressure, q, 0.)
    }
    #[inline]
    fn polygon<const BENCH: bool>(&mut self, dt: f64, dp: f64, q: f64, downstream: f64) -> f64 {
        let dt = dt / self.scale;
        let surface = self.scale * self.scale;
        let p = self.posture;
        let length = p.length_mm * 1e-3;
        let depth = p.thickness_mm / 3.;
        // Relative amount of tissue recruited in the finite-width fold.
        // Scale m, k, contact and damping together to preserve unloaded modes.
        // Dividing through by this factor leaves only aerodynamic force scaled.
        let recruitment = if BENCH { 1. } else { 1.6 };
        let inv_recruitment = 1. / recruitment;
        // The isolated four-mass benchmark keeps its original constants.
        // The live model scales elastic and viscous forces, leaving the
        // pressure load, geometry and tension-dependent inertia untouched.
        let elastic = if BENCH { 1. } else { self.elastic };
        let viscous = if BENCH { 1. } else { self.viscous };
        let soft = if !BENCH && self.fold_damping > 0. {
            1.5 / (1. + 0.35 * self.fold_damping)
        } else {
            1.5
        };
        let fd_scale = if !BENCH && self.fold_damping > 0. {
            [
                1. + self.fold_damping * 1.35,
                1. + self.fold_damping * 0.30,
                1. + self.fold_damping * 0.45,
                1. + self.fold_damping * 0.25,
            ]
        } else {
            [1.; 4]
        };
        let inv_mass = if BENCH {
            [1. / MASS[0], 1. / MASS[1], 1. / MASS[2], 1. / MASS[3]]
        } else {
            let inv_bulk = 1. / self.bulk;
            [
                inv_bulk / MASS[0],
                inv_bulk / MASS[1],
                inv_bulk / MASS[2],
                inv_bulk / MASS[3],
            ]
        };
        let mut aperture = 0.;
        let surface_mix = if BENCH { 0. } else { self.surface_fraction };
        let mut previous = [0.; 3];
        let mut area = 0.;
        let mut third = 0.;
        let mut cubic = 0.;
        let mut load = 0.;
        let mut contact_total = 0.;
        let mut work = 0.;
        let mut draw = [0.; 2];
        let exchange = if BENCH { 0. } else { self.exchange };
        let mut means = [0.; 3];
        // Cache the old velocity of the one neighbour already stepped.
        // Relative dashpots must exert equal and opposite forces even
        // though this pass mutates the velocities in place.
        let mut previous_v = [[0.; 4]; 2];
        let loss = viscous * self.axial_loss;
        // The equations use whole-fold masses at each strip and divide
        // integrated loads by STRIPS. Convert the actual, local tension
        // forces to that convention and divide by the same recruitment
        // as for the pressure loads. A 0% share retains the original run.
        let active = (!BENCH && self.active_tension > 0.).then(|| {
            body_forces(
                &self.strips,
                length,
                self.active_tension * STRIPS as f64 / recruitment,
            )
        });
        for i in 0..STRIPS {
            let rest = if BENCH {
                [p.gap_mm * 0.001; 4]
            } else {
                self.rest_levels(i)
            };
            let strip = self.strips[i];
            let gaps = COVER.map(|k| rest[k] + strip[0].x[k] + strip[1].x[k]);
            let (mut pressure, a) = aerodynamic(
                gaps,
                dp,
                length,
                depth,
                if BENCH { 0. } else { self.jet_pa },
            );
            // The base model uses gauge relative to the downstream
            // space. Restore downstream pressure on the wetted surface
            // and use the transpose of the same map for volume velocity.
            let weights = (exchange > 0.).then(|| wet_areas(gaps, length, depth, dp >= 0.));
            if let Some(w) = &weights {
                for k in 0..3 {
                    pressure[k] += exchange * downstream * (w[0][k] + w[1][k]);
                }
            }
            aperture += a;
            cubic += a * a * a;
            if surface_mix > 0. {
                // Centers are 0.1, 0.3, ... of the length. Include both
                // half panels, starting at the anterior commissure.
                let w = if i == 0 { 0.5 } else { 1. };
                let panel = passage(previous, gaps);
                area += w * panel[0];
                third += w * panel[1];
                previous = gaps;
            }
            let mut contact = [0.; 3];
            // 2 * sqrt(K[k] * MASS[k]) for the three cover nodes, giving
            // critically damped viscoelastic collision at contact_damping = 1.
            const CONTACT_CRIT: [f64; 3] = [
                0.01469693845669907,
                0.01469693845669907,
                0.004898979485566356,
            ];
            for k in 0..3 {
                means[k] += gaps[k].max(0.);
                let pen = (-gaps[k]).max(0.);
                if pen > 0. {
                    let mut force = soft * elastic * K[k] * pen;
                    if !BENCH && self.contact_damping > 0. {
                        let id = COVER[k];
                        let closing = -(strip[0].v[id] + strip[1].v[id]);
                        force = (force
                            + self.contact_damping * viscous * 0.5 * CONTACT_CRIT[k] * closing)
                            .max(0.);
                    }
                    contact[k] = force;
                }
                contact_total += recruitment * contact[k];
                load += pressure[k] + recruitment * contact[k];
            }
            for (side, edge) in strip.into_iter().enumerate() {
                let factor = q * (1. + if side == 0 { p.asymmetry } else { -p.asymmetry });
                let x = INDEX.map(|k| edge.x[k]);
                let v = INDEX.map(|k| edge.v[k]);
                let mut force = [0.; 4];
                if let Some(links) = &active {
                    force[3] = links[i][side];
                }
                for k in 0..4 {
                    let y = x[k] - if k < 3 { x[3] } else { 0. };
                    let u = v[k] - if k < 3 { v[3] } else { 0. };
                    let restoring = elastic * K[k] * factor * y;
                    let spring = restoring * (if BENCH { 1. } else { 1. + 1.2e5 * y * y })
                        + viscous * RESISTANCE[k] * fd_scale[k] * u;
                    force[k] -= spring;
                    if k < 3 {
                        force[3] += spring;
                        force[k] += pressure[k] * inv_recruitment + contact[k];
                        work += pressure[k] * v[k];
                    }
                    if k < 2 {
                        let shear = elastic * [1., 0.5][k] * (x[k + 1] - x[k]);
                        force[k] += shear;
                        force[k + 1] -= shear;
                    }
                    let id = INDEX[k];
                    if !BENCH {
                        // The two end supports have zero displacement.
                        let at = |s: Side| s.x[id] - x[k];
                        let prev = if i > 0 {
                            at(self.strips[i - 1][side])
                        } else {
                            -x[k]
                        };
                        let next = if i + 1 < STRIPS {
                            at(self.strips[i + 1][side])
                        } else {
                            -x[k]
                        };
                        force[k] += elastic * AXIAL[k] * factor * (prev + next);
                        if loss > 0. {
                            let right = if i + 1 < STRIPS {
                                self.strips[i + 1][side].v[id]
                            } else {
                                0.
                            };
                            let relative = previous_v[side][id] + right - 2. * v[k];
                            force[k] += loss * LINK[k] * relative;
                        }
                    }
                    self.strips[i][side].v[id] += dt * force[k] * factor * inv_mass[k];
                }
                if loss > 0. {
                    previous_v[side] = edge.v;
                }
            }
            if let Some(w) = weights {
                // Staggered velocity used in the coming displacement step.
                // Both faces move outward in their own positive direction.
                // Sum the parallel strips after the whole-length quadrature.
                let [l, r] = self.strips[i];
                for (k, &j) in COVER.iter().enumerate() {
                    let speed = l.v[j] + r.v[j];
                    for m in 0..2 {
                        draw[m] += w[m][k] * speed;
                    }
                }
            }
        }
        self.cover_draw = draw.map(|u| u * exchange * surface * 1e6 / STRIPS as f64);
        for s in self.strips.iter_mut().flatten() {
            for k in 0..4 {
                s.x[k] += dt * s.v[k];
            }
        }
        self.surface_sum += load / STRIPS as f64;
        self.fluid_work_j += self.scale * surface * dt * work / STRIPS as f64;
        self.contact_n = surface * contact_total / STRIPS as f64;
        // Same quadrature as the load sent to the joints. Exclude
        // contact, which can be large even without external pressure.
        self.air_n = surface * (load - contact_total) / STRIPS as f64;
        self.lower_mm = self.scale * means[0] * 1000. / STRIPS as f64;
        self.upper_mm = self.scale * means[2] * 1000. / STRIPS as f64;
        if surface_mix > 0. {
            // End at the vocal processes. The short cartilaginous path
            // behind them is still accounted for separately in port().
            let panel = passage(previous, [p.rear_mm * 0.001; 3]);
            area += 0.5 * panel[0];
            third += 0.5 * panel[1];
            aperture = (1. - surface_mix) * aperture + surface_mix * area;
            cubic = (1. - surface_mix) * cubic + surface_mix * third;
        }
        self.port(length, aperture, cubic)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_deep_fiber_forces_are_the_negative_path_energy_gradient() {
        let mut f = Folds::default();
        let length = 0.016;
        let tension = 0.51;
        for (i, s) in f.strips.iter_mut().flatten().enumerate() {
            s.x[2] = (((i * 7) % 9) as f64 - 4.) * 0.0002;
        }
        let force = body_forces(&f.strips, length, tension);
        // Independent polyline length with both ends pinned.
        let energy = |g: Folds| {
            let mut energy = 0.;
            for side in 0..2 {
                let mut at = (0., 0.);
                for (z, x) in g
                    .strips
                    .iter()
                    .enumerate()
                    .map(|(i, s)| ((i as f64 + 0.5) * length / STRIPS as f64, s[side].x[2]))
                    .chain([(length, 0.)])
                {
                    energy += tension * (z - at.0).hypot(x - at.1);
                    at = (z, x);
                }
            }
            energy
        };
        for (i, pair) in force.iter().enumerate() {
            for (j, value) in pair.iter().enumerate() {
                let mut plus = f;
                let mut minus = f;
                let step = 1e-8;
                plus.strips[i][j].x[2] += step;
                minus.strips[i][j].x[2] -= step;
                let slope = (energy(plus) - energy(minus)) / (2. * step);
                assert!((slope + value).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn active_force_enters_the_body_and_is_transferred_to_the_cover_by_the_springs() {
        let mut dry = Folds::default();
        dry.select_layers(true);
        dry.strips[2][0].x[2] = 0.0004;
        let mut loaded = dry;
        loaded.active_tension = 0.7;
        for f in [&mut dry, &mut loaded] {
            f.step(1. / 96000., 0., 0.);
        }
        for i in 0..STRIPS {
            for j in [0, 1, 3] {
                assert_eq!(dry.strips[i][0].v[j], loaded.strips[i][0].v[j]);
            }
            assert_eq!(dry.strips[i][1].v, loaded.strips[i][1].v);
        }
        assert!(loaded.strips[2][0].v[2] < dry.strips[2][0].v[2]);
        assert!(loaded.strips[1][0].v[2] > dry.strips[1][0].v[2]);
        dry.step(1. / 96000., 0., 0.);
        loaded.step(1. / 96000., 0., 0.);
        assert_ne!(dry.strips[2][0].v[0], loaded.strips[2][0].v[0]);
    }

    #[test]
    fn longitudinal_loss_removes_the_sum_of_relative_velocity_squares() {
        // Impose arbitrary velocities on both folds. A left-to-right
        // update with a neighbour's *new* velocity breaks this identity.
        let dt = 1. / 96000.;
        for material in [0.6, 1.0, 1.2] {
            let prepare = |loss| {
                let mut f = Folds::default();
                f.set_material(material);
                f.axial_loss = loss;
                f.select_layers(true);
                f.posture.asymmetry = 0.17;
                for (i, s) in f.strips.iter_mut().flatten().enumerate() {
                    s.v = std::array::from_fn(|j| (3 * i + 7 * j) as f64 * 0.11 - 2.);
                }
                f
            };
            let mut dry = prepare(0.);
            let mut wet = prepare(0.38);
            let old = dry.strips;
            let q = dry.tension_factor();
            dry.step_layers(dt, 0., 0.);
            wet.step_layers(dt, 0., 0.);
            for side in 0..2 {
                let factor = q * if side == 0 { 1.17 } else { 0.83 };
                for (k, id) in INDEX.into_iter().enumerate() {
                    let mut power = 0.;
                    let mut squares = 0.;
                    let mut prev = 0.;
                    for (i, row) in old.iter().enumerate() {
                        let v = row[side].v[id];
                        let dv = wet.strips[i][side].v[id] - dry.strips[i][side].v[id];
                        power += v * MASS[k] * dv / (factor * dt);
                        squares += (v - prev) * (v - prev);
                        prev = v;
                    }
                    squares += prev * prev;
                    let expected = -0.38 * AXIAL[k] * (material * MASS[k] / K[k]).sqrt() * squares;
                    assert!(power < 0. && (power - expected).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn the_two_air_spaces_share_only_exposed_area() {
        let length = 0.014;
        let depth = 0.9;
        for gaps in [[0.0018, 0.0011, 0.0014], [0.0001, 0.0003, 0.0006]] {
            for up in [true, false] {
                let areas = wet_areas(gaps, length, depth, up);
                for k in 0..3 {
                    let full = length * depth * 0.001 * 0.5 * (HEIGHT[k] + HEIGHT[k + 1]);
                    assert!(areas[0][k] >= 0. && areas[1][k] >= 0.);
                    assert!((areas[0][k] + areas[1][k] - full).abs() < 1e-17);
                }
            }
        }
        // A pocket sealed at both ends cannot exchange air with either side.
        let gaps = [-0.0003, 0.0004, -0.0002];
        let a = wet_areas(gaps, length, depth, true);
        assert_eq!(a, wet_areas(gaps, length, depth, false));
        assert!(a[0][0] > 0. && a[1][2] > 0.);
        assert_eq!(a[0][1], 0.);
        assert_eq!(a[0][2], 0.);
        assert_eq!(a[1][0], 0.);
        assert_eq!(a[1][1], 0.);
    }

    #[test]
    fn cover_displacement_and_gauge_pressure_are_work_conjugates() {
        // Measure pressure force from impulse on the actual moving masses.
        // Compare to independently accumulated volume flow in the two ports.
        // Here the stochastic jet load is off. This is a one-step interface
        // identity, not an energy conservation claim for the entire system.
        let dt = 1. / 96000.;
        for gap in [-0.21, 0.12, 0.65] {
            for (lower, upper) in [(880., 127.), (-390., 17.), (331., 331.), (-10., -65.)] {
                let mut f = Folds::default();
                f.select_layers(true);
                f.exchange = 1.;
                f.posture.asymmetry = 0.14;
                f.posture.gap_mm = gap;
                f.posture.rear_mm = 0.55;
                f.scale = 0.84;
                f.bulk = 1.1;
                f.slope = 0.045;
                for (i, s) in f.strips.iter_mut().flatten().enumerate() {
                    s.v = [0.2, 0.1, -0.012, 0.02 * (i as f64 - 3.)];
                }
                let old = f;
                let mut dry = f;
                dry.step(dt, 0., 0.);
                f.step(dt, lower, upper);
                let mut tissue = 0.;
                let mut force = [0.; 2];
                let mut old_power = 0.;
                for i in 0..STRIPS {
                    for j in 0..2 {
                        let factor = f.tension_factor() * (1. + if j == 0 { 0.14 } else { -0.14 });
                        for (k, &idx) in COVER.iter().enumerate() {
                            let v = f.strips[i][j].v[idx];
                            let acc = (v - dry.strips[i][j].v[idx]) / dt;
                            let mass =
                                MASS[k] * f.bulk * 1.6 * f.scale.powi(3) / (factor * STRIPS as f64);
                            tissue += mass * acc * v;
                            force[j] += mass * acc;
                            old_power += mass * acc * old.strips[i][j].v[idx];
                        }
                    }
                }
                assert!(dry.air_n.abs() < 1e-13);
                for measured in force {
                    assert!((measured - f.air_n).abs() < 1e-13);
                }
                assert!(((f.fluid_work_j - old.fluid_work_j) / dt - old_power).abs() < 1e-13);
                let air = (lower * f.cover_draw[0] + upper * f.cover_draw[1]) * 1e-6;
                assert!(air.abs() > 1e-8);
                assert!(
                    (tissue - air).abs() < 1e-13,
                    "{lower}, {upper} Pa at gap {gap}: {tissue} != {air}"
                );
            }
        }
    }

    #[test]
    fn pressure_is_distributed_over_open_walls_only() {
        // Independent midpoint quadrature. Rectangle, wedge, closed end
        // and a partial contact. Compare both the load and its moment.
        for (a, b, throat) in [(1., 0.6, 0.5), (1., 1., 0.4), (1., 0., 0.), (2., -1., 0.)] {
            let (u, v) = plate(a, b, throat);
            let mut integral = [0.; 2];
            let n = 12000;
            for i in 0..n {
                let x = (i as f64 + 0.5) / n as f64;
                let gap = a * (1. - x) + b * x;
                if gap > 0. {
                    let p = (1. - (throat / gap).powi(2)) / n as f64;
                    integral[0] += p * (1. - x);
                    integral[1] += p * x;
                }
            }
            assert!((u - integral[0]).abs() < 1e-6 && (v - integral[1]).abs() < 1e-6);
        }
        let gaps = [0.002, 0., 0.002];
        let (forward, a) = aerodynamic(gaps, 800., 0.014, 1., 0.);
        let (reverse, b) = aerodynamic(gaps, -800., 0.014, 1., 0.);
        assert_eq!((a, b), (0., 0.));
        assert!(forward[0] > 0. && forward[1] > 0. && forward[2] == 0.);
        assert!(reverse[2] > 0. && reverse[1] > 0. && reverse[0] == 0.);
    }

    #[test]
    fn vibration_needs_energy_and_stops_when_pressure_is_removed() {
        let mut f = Folds::default();
        f.select_layers(true);
        let dt = 1. / 96000.;
        for _ in 0..9600 {
            f.step(dt, 600., 600.);
        }
        assert_eq!(f.fluid_work_j, 0.);
        assert_eq!(f.strips[2][0].x, [0.; 4]);
        let mut max = 0f64;
        for j in 0..48000 {
            let value = f.step(dt, 800., 0.);
            if j > 24000 {
                max = max.max(value);
            }
        }
        assert!(max > 0.04 && f.fluid_work_j > 0.);
        for _ in 0..48000 {
            f.step(dt, 0., 0.);
        }
        for side in f.strips.iter().flatten() {
            assert!(side.x.iter().all(|x| x.abs() < 1e-7));
            assert!(side.v.iter().all(|v| v.abs() < 1e-4));
        }
    }

    #[test]
    fn contact_damping_dissipates_collision_rebound_without_adhesion() {
        let dt = 1. / 96000.;
        let setup = |damping: f64| {
            let mut f = Folds::default();
            f.select_layers(true);
            f.posture.gap_mm = 0.0;
            f.posture.rear_mm = 0.0;
            f.contact_damping = damping;
            // Drive both lower cover edges inward at 0.4 m/s to collide at the midline.
            for s in &mut f.strips {
                s[0].v[0] = -0.4;
                s[1].v[0] = -0.4;
            }
            let mut max_rebound_v = 0.0f64;
            for _ in 0..400 {
                f.step(dt, 0., 0.);
                max_rebound_v = max_rebound_v.max(f.strips[2][0].v[0]);
            }
            max_rebound_v
        };
        let elastic_rebound = setup(0.);
        let damped_rebound = setup(1.);
        assert!(
            damped_rebound < elastic_rebound * 0.65 && damped_rebound >= 0.,
            "expected damped rebound ({damped_rebound}) < 65% of elastic ({elastic_rebound})"
        );
    }
}
