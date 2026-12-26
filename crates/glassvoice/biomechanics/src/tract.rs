//! MRI-derived geometry, driven by tongue surface displacement and lumped
//! articulators. Linear sections are equal steps along the harmonic coordinate
//! after reparametrization by effective propagation distance (dresden.py).
use crate::controls::{Controls, Key::*};
use crate::muscle::active;
use crate::tongue::{Boundary, NX, NZ, Tongue, V, anatomy};
use chimera::math::{PI, smoothstep, sqrt};
use serde::Deserialize;
use std::sync::OnceLock;

mod contour;

pub const SECTIONS: usize = 32;
pub const PER_SPEAKER: usize = 22;
pub const N_SCAN: usize = PER_SPEAKER * 2;
#[derive(Deserialize, Debug)]
pub struct ScanData {
    pub subject: u8,
    pub index: u8,
    pub ipa: String,
    pub length: f64,
    pub area: [f64; SECTIONS],
    pub width: [f64; SECTIONS],
    pub lateral: [[f64; NZ]; SECTIONS],
    pub volume: f64,
    pub lips: f64,
    pub glottal: f64,
    pub center: [[f64; 3]; SECTIONS],
    pub measured: Vec<f64>,
    pub fem: Vec<f64>,
}

pub fn scans() -> &'static [ScanData] {
    static DATA: OnceLock<Vec<ScanData>> = OnceLock::new();
    DATA.get_or_init(|| serde_json::from_str(include_str!("../data/sections.json")).unwrap())
}

#[derive(Default, Debug, Clone)]
pub struct Mouth {
    pub lips: crate::lips::Margins,
    pub palate: crate::velum::Palate,
    pub skeleton: crate::skeleton::Skeleton,
    pub x: [f64; 7],
    v: [f64; 7],
    /// Contractile force relative to the fully recruited isometric reference.
    pub active_force: [f64; 4],
}
impl Mouth {
    pub fn step(&mut self, c: &Controls, dt: f64, pressure_pa: f64) {
        let a = |k| c.fraction(k);
        let muscle = c[MouthDrive] > 0.;
        // Generalized forces expressed as equilibrium displacement (F/k).
        // Antagonists increase joint stiffness even if net torque vanishes.
        // Effective moment arms divided by resting fiber length. The signs
        // encode shortening in the direction of each positive generalized force.
        let pull =
            |key, axis: usize, r: f64| a(key) * active(1. - r * self.x[axis], -r * self.v[axis]);
        self.active_force.fill(0.);
        let target = if muscle {
            let close = pull(Orbicularis, 1, -0.007);
            let round = pull(Pucker, 3, 0.016);
            let spread = pull(Risorius, 2, -0.31);
            let narrow = pull(Aryepiglottic, 6, 0.24);
            self.active_force = [round, close, spread, narrow];
            [
                self.x[0],
                -30. * close + 4. * spread,
                0.35 * close + 0.61 * round - 0.49 * spread,
                13. * round - 3. * spread,
                self.x[4],
                self.x[5],
                0.81 * narrow,
            ]
        } else {
            [
                c[Jaw],
                c[LipGap],
                a(LipRound),
                c[Protrude],
                self.x[4],
                c[Larynx],
                a(Epilarynx),
            ]
        };
        let omega = [0., 91., 76., 66., 58., 0., 70.];
        let limit = [
            (-7., 20.),
            (-28., 18.),
            (-0.6, 0.8),
            (-4., 13.),
            (0., 100.),
            (-10., 10.),
            (0., 0.75),
        ];
        let speed = c.fraction(ArticSpeed).max(1.);
        for i in [1, 2, 3, 6] {
            let w = omega[i] * speed;
            let extra = if i == 1 {
                pressure_pa.clamp(-2000., 2000.) * 0.00055
            } else {
                0.
            };
            let error = (target[i] + extra).clamp(limit[i].0, limit[i].1) - self.x[i];
            self.v[i] += dt * (w * w * error - 2. * w * self.v[i]);
            self.x[i] += dt * self.v[i];
        }
    }
}

/// A shared trajectory through measured rest configurations. Use a
/// minimum-jerk displacement, with zero velocity and acceleration at both
/// ends. Sudden changes in area or dV/dt become spurious acoustic sources.
/// The resulting weights also register the face with the moving tract.
pub struct Transition {
    pub weights: [f64; N_SCAN],
    to: usize,
    elapsed: f64,
    duration: f64,
}
impl Transition {
    pub fn new(index: usize) -> Self {
        let mut weights = [0.; N_SCAN];
        weights[index] = 1.;
        Self {
            weights,
            to: index,
            elapsed: 1.,
            duration: 1.,
        }
    }
    pub(crate) fn schedule(&mut self, index: usize, duration: f64) {
        self.to = index;
        self.elapsed = 0.;
        self.duration = duration;
    }
    pub fn step(&mut self, index: usize, dt: f64, duration: f64) -> f64 {
        if index != self.to {
            self.schedule(index, duration);
        }
        if self.elapsed >= self.duration {
            return 0.;
        }
        let remaining = |time: f64| {
            let x = (1. - time / self.duration).clamp(0., 1.);
            x * x * x * (10. + x * (6. * x - 15.))
        };
        let old = remaining(self.elapsed);
        self.elapsed += dt;
        let k = if old <= 1e-12 {
            1.
        } else {
            (1. - remaining(self.elapsed) / old).clamp(0., 1.)
        };
        for w in &mut self.weights {
            *w *= 1. - k;
        }
        self.weights[self.to] += k;
        k
    }
}

#[derive(Clone)]
pub struct Shape {
    contour: Option<contour::Contour>,
    pub lip_slot: crate::lips::Channel,
    pub(crate) before_margin: f64,
    pub(crate) throats: crate::throats::Throats,
    pub(crate) fossae: crate::fossae::Fossae,
    pub subject: usize,
    pub area: [f64; SECTIONS], // mm², target for the acoustic step
    pub base: [f64; SECTIONS],
    pub width: [f64; SECTIONS],
    // Reference values are interpolated before applying a person's proportions.
    // Blending the scaled areas repeatedly would accumulate or erase a morph.
    measured_area: [f64; SECTIONS],
    measured_width: [f64; SECTIONS],
    pub(crate) nasal_width: f64,
    pub lateral: [[f64; NZ]; SECTIONS],
    /// Effective fractions after tongue, velum and lip contact. At
    /// rest these equal the five measured shares stored in lateral.
    pub opening: [[f64; NZ]; SECTIONS],
    pub span: [f64; SECTIONS], // transverse relative stretch
    pub detail: f64,
    /// Blend from the common wall pressure to local MRI surface averages.
    pub wall_locality: f64,
    /// Blend (0..1) into full pharyngeal/length muscle-reach coupling.
    pub muscle_reach: f64,
    /// Continuous MRI vocal-tract posture eigenmodes (-1..1, default 0 = off).
    pub tract_modes: [f64; 6],
    /// Uniform vocal-tract length scale (default 1.0 = raw MRI subject length).
    pub tract_scale: f64,
    /// Articulator release speed multiplier (default 1.0 = legacy slow rate).
    pub artic_speed: f64,
    /// Consonant turbulence spectral clarity (0..2, default 0 = legacy 160-2900 Hz jet).
    pub jet_clarity: f64,
    /// Fractional compression of the terminal nasal airways, right and left.
    /// Saved on the shape so a frozen resonance probe sees the same outlet.
    pub pinch: [f64; 2],
    pub center: [V; SECTIONS],
    pub normal: [V; SECTIONS],
    pub length: f64,
    rest_length: f64,
    pub(crate) stations: [f64; NX],
    orientation: [f64; 2],
}

impl Shape {
    pub fn new(index: usize) -> Self {
        let data = &scans()[index];
        let mut s = Self {
            contour: None,
            subject: index / PER_SPEAKER,
            fossae: crate::fossae::Fossae::at(index),
            lip_slot: crate::lips::Channel::default(),
            before_margin: 0.,
            throats: crate::throats::Throats::at(index),
            area: data.area,
            base: data.area,
            width: data.width,
            measured_area: data.area,
            measured_width: data.width,
            nasal_width: 1.,
            lateral: data.lateral,
            opening: data.lateral,
            span: [1.; SECTIONS],
            detail: 0.,
            wall_locality: 0.,
            muscle_reach: 0.,
            tract_modes: [0.; 6],
            tract_scale: 1.,
            artic_speed: 1.,
            jet_clarity: 0.,
            pinch: [0.; 2],
            center: data.center.map(|[x, y, z]| V(x, y, z)),
            normal: [V(0., 1., 0.); SECTIONS],
            length: data.length,
            rest_length: data.length,
            stations: anatomy(index).stations,
            orientation: anatomy(index).orientation,
        };
        s.align();
        s
    }
    pub(crate) fn fitted(index: usize, c: &Controls) -> Self {
        let mut s = Self::new(index);
        s.set_widths(c);
        s.area = s.base;
        s.span = std::array::from_fn(|j| s.width[j] / s.measured_width[j]);
        s.length += c[RestDescent];
        s.nasal_width = c.fraction(NasalWidth);
        s
    }
    pub(crate) fn set_widths(&mut self, c: &Controls) {
        let back = c.fraction(PharynxWidth) - 1.;
        let front = c.fraction(OralWidth) - 1.;
        for j in 0..SECTIONS {
            // Harmonic distance, with the nasal port near station 15.
            // The laryngeal entrance and lips have their own mechanics.
            let x = j as f64;
            let a = smoothstep(12., 18., x);
            let delta = (1. - a) * back * smoothstep(4., 8., x)
                + a * front * (1. - smoothstep(25., 30., x));
            // Changing transverse width preserves the unloaded gap. It
            // also changes how much surface sees the local pressure.
            self.base[j] = self.measured_area[j] * (1. + delta);
            self.width[j] = self.measured_width[j] * (1. + delta);
        }
    }
    fn align(&mut self) {
        for i in 0..SECTIONS {
            let t = self.center[(i + 1).min(SECTIONS - 1)] - self.center[i.saturating_sub(1)];
            let [c, s] = self.orientation;
            self.normal[i] = V(-s * t.0 - c * t.1, c * t.0 - s * t.1, 0.).unit();
        }
    }
    /// Log area ratio for a pressure-driven recording fit. Never enabled
    /// during a normal live session or by a speech or song score.
    pub fn set_contour(&mut self, section: usize, log_ratio: f64) -> bool {
        self.contour
            .get_or_insert_with(Default::default)
            .set(section, log_ratio)
    }
    pub fn has_contour(&self) -> bool {
        self.contour.is_some()
    }
    pub fn approach(&mut self, index: usize, k: f64) {
        if k == 0. {
            return;
        }
        self.subject = index / PER_SPEAKER;
        self.throats.approach(crate::throats::Throats::at(index), k);
        self.fossae.approach(crate::fossae::Fossae::at(index), k);
        let r = &scans()[index];
        let old_length = self.rest_length;
        self.rest_length += k * (r.length - self.rest_length);
        let a = anatomy(index);
        for (x, y) in self.stations.iter_mut().zip(a.stations) {
            *x += k * (y - *x);
        }
        for (x, y) in self.orientation.iter_mut().zip(a.orientation) {
            *x += k * (y - *x);
        }
        for i in 0..SECTIONS {
            // Interpolate physical cell volumes. Interpolating length
            // and area separately creates air at intermediate postures.
            self.measured_area[i] = ((1. - k) * self.measured_area[i] * old_length
                + k * r.area[i] * r.length)
                / self.rest_length;
            self.measured_width[i] += k * (r.width[i] - self.measured_width[i]);
            self.base[i] = self.measured_area[i];
            self.width[i] = self.measured_width[i];
            for (a, b) in self.lateral[i].iter_mut().zip(r.lateral[i]) {
                *a += k * (b - *a);
            }
            let [x, y, z] = r.center[i];
            self.center[i] += (V(x, y, z) - self.center[i]) * k;
        }
        self.align();
    }
    pub fn boundary(&self, mouth: &Mouth, _c: &Controls, pressure: &[f64; SECTIONS]) -> Boundary {
        let mut b = Boundary {
            supports: mouth.skeleton.anchors().map(|v| v * 0.001),
            rates: mouth.skeleton.anchor_rates().map(|v| v * 0.001),
            palatal_force: mouth.palate.tongue_forces,
            ..Boundary::default()
        };
        for i in 0..NX {
            let j = self.stations[i].round() as usize;
            b.normal[i] = self.normal[j];
            b.gap_mm[i] =
                self.lateral[j].map(|fraction| fraction * self.base[j] * NZ as f64 / self.width[j]);
            for (k, gap) in b.gap_mm[i].iter_mut().enumerate() {
                *gap = (*gap
                    - mouth
                        .palate
                        .intrusion(self.stations[i], (k as f64 - 2.) / 2.))
                .max(0.);
            }
            // Project pressure through the same lateral strip widths. Adjacent
            // acoustic distances define the tributary length at each node.
            let segments =
                0.5 * (self.stations[(i + 1).min(NX - 1)] - self.stations[i.saturating_sub(1)]);
            b.exposed_m2[i] =
                segments * self.length / SECTIONS as f64 * self.width[j] / NZ as f64 * 1e-6;
            b.pressure_pa[i] = pressure[j];
        }
        b
    }
    /// Integrate gap over five transverse points, preserving the measured
    /// section exactly for zero displacement. Contact can leave a lateral path.
    pub fn deform(&mut self, mouth: &Mouth, tongue: &Tongue, dt: f64) {
        self.deform_guided(mouth, tongue, dt, None)
    }
    pub(crate) fn deform_guided(
        &mut self,
        mouth: &Mouth,
        tongue: &Tongue,
        dt: f64,
        guide: Option<&crate::score::Guide>,
    ) {
        let [jaw, lip, round, protrude, _, lift, narrow] = mouth.x;
        let reach = self.muscle_reach;
        let modes_active = self.tract_modes.iter().any(|&m| m != 0.);
        let len = (self.rest_length + (1. + 0.8 * reach) * protrude - (1. + 0.4 * reach) * lift)
            * self.tract_scale;
        self.length = if reach > 0. {
            len.clamp(
                0.75 * self.rest_length * self.tract_scale,
                1.35 * self.rest_length * self.tract_scale,
            )
        } else {
            len
        };
        if let Some(c) = &mut self.contour {
            c.advance();
        }
        let mut offset = [[V(0., 0., 0.); NZ]; NX];
        for (i, row) in offset.iter_mut().enumerate() {
            for (k, x) in row.iter_mut().enumerate() {
                *x = tongue.offset(i, k);
            }
        }
        for j in 0..SECTIONS {
            let s = j as f64;
            let mut next = self.base[j];
            self.opening[j] = self.lateral[j];
            self.span[j] = 1.;
            if j < 6 {
                next *= 1. - narrow * (1. - smoothstep(3., 6., s));
            }
            if (5..31).contains(&j) {
                let n = self.normal[j];
                let at = self.stations;
                let i = at.partition_point(|&x| x < s).saturating_sub(1).min(NX - 2);
                let dx = ((s - at[i]) / (at[i + 1] - at[i])).clamp(0., 1.);
                let mut section = 0.;
                let shape =
                    smoothstep(at[0] - 2., at[0], s) * (1. - smoothstep(at[8], at[8] + 2., s));
                let width = self.width[j];
                let strip_width = width / NZ as f64;
                let mut side = 0.;
                let mut gaps = [0.; NZ];
                for (k, (&near, &far)) in offset[i].iter().zip(&offset[i + 1]).enumerate() {
                    let v = near * (1. - dx) + far * dx;
                    let gap = next * self.lateral[j][k] / strip_width
                        - mouth.palate.intrusion(s, (k as f64 - 2.) / 2.);
                    gaps[k] = (gap - shape * v.dot(n)).max(0.);
                    section += gaps[k];
                    if k == 0 {
                        side += v.2;
                    } else if k == NZ - 1 {
                        side -= v.2;
                    }
                }
                let width_now = (width + shape * side * 0.35).clamp(2., 60.);
                // The 3D metric is relative to the MRI, not the resized rest width.
                self.span[j] = width_now / self.measured_width[j];
                if section > 1e-6 {
                    self.opening[j] = gaps.map(|v| v / section);
                }
                next = section * width_now / NZ as f64;
            }
            if reach > 0. {
                let phar_bell = smoothstep(3., 7., s) * (1. - smoothstep(13., 18., s));
                if phar_bell > 0. {
                    let constr =
                        (0.78 * mouth.palate.activation[5] + 0.35 * mouth.palate.activation[3])
                            .min(0.84);
                    let hy_exp = (mouth.skeleton.q[1] / 10.).clamp(-0.45, 1.15);
                    let target = (1. - phar_bell * constr) * (1. + phar_bell * 0.85 * hy_exp);
                    let phar_scale = 1. + reach * (target.clamp(0.14, 2.4) - 1.);
                    next = (next * phar_scale).max(0.);
                }
            }
            if j >= 27 {
                let w = smoothstep(27., 31., s);
                let [upper, lower, tuck] = mouth.lips.q;
                let lift = match j {
                    28 => -0.05 * (lower + tuck),
                    29 => -0.28 * (lower + tuck),
                    31 => upper - lower,
                    _ => 0.,
                };
                let opening = lip * w + jaw * (0.55 * smoothstep(26., 29., s)) + lift;
                self.span[j] *= 1. - round * w;
                next = (next + 0.25 * PI * self.width[j] * opening).max(0.) * (1. - round * w);
            }
            if modes_active {
                next = contour::mode_area(self.subject, j, next, &self.tract_modes);
            }
            if let Some(c) = &self.contour {
                next = c.area(self.subject, j, next);
            }
            if j == crate::lips::CHANNEL {
                let r = self.throats.ratio(j).max(0.01);
                let width = (self.width[j] * (1. - round * smoothstep(27., 31., s))).max(1.);
                self.before_margin = next * r;
                self.lip_slot =
                    crate::lips::Channel::intersect(mouth.lips.q, next * r, width, self.lateral[j]);
                if self.lip_slot.deflection != 0. {
                    next = self.lip_slot.area / r;
                    let sum: f64 = self.lip_slot.gap.iter().sum();
                    if sum > 1e-6 {
                        self.opening[j] = self.lip_slot.gap.map(|v| v / sum);
                    }
                }
            }
            // Bound the moving wall velocity, especially near a seal.
            let a = &mut self.area[j];
            let max = if let Some(target) = guide {
                next = target.opening(j, next, self.base[j]);
                // During contact the rim contracts as well as the height.
                // Limit motion in equivalent-radius space, so approach and
                // parting velocities of the area go to zero at a full seal.
                let r = sqrt(*a);
                let dr = dt * 620.;
                let low = (r - dr).max(0.);
                next = next.clamp(low * low, (r + dr) * (r + dr));
                dt * (self.width[j].clamp(14., 42.) * 280. + 15. * a.max(next))
            } else {
                let sp = self.artic_speed.max(1.);
                dt * (1400. * sp * sp + 19. * sp * a.max(next))
            };
            *a += (next - *a).clamp(-max, max);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measured_volumes() {
        assert_eq!(scans().len(), N_SCAN);
        for (i, d) in scans().iter().enumerate() {
            let mut shape = Shape::new(i);
            shape.deform(&Mouth::default(), &Tongue::new(i), 0.1);
            for j in 0..SECTIONS {
                assert!((shape.area[j] - d.area[j]).abs() < 1e-6);
            }
            let ml = shape.area.iter().sum::<f64>() * shape.length / (SECTIONS as f64 * 1000.);
            assert!(
                (ml - d.volume).abs() < 0.002,
                "{}: {ml} vs {}",
                d.ipa,
                d.volume
            );
        }
    }

    #[test]
    fn muscle_reach_expands_pharyngeal_and_oral_range_stably() {
        use crate::{Solver, Voice};
        let mut c0 = Controls::default();
        c0.set(Scan, 0.);
        c0.set(TongueDrive, 1.);
        c0.set(JawDrive, 1.);
        c0.set(MouthDrive, 1.);
        c0.set(PalateDrive, 1.);
        c0.set(FoldDrive, 1.);
        c0.set(FoldLayers, 2.);
        c0.set(MuscleReach, 100.);
        c0.set(Constrictor, 100.);
        c0.set(Palatopharyngeus, 80.);
        c0.set(Stylohyoid, 80.);
        c0.set(Hyo, 80.);
        let mut v_narrow = Voice::new(48000., Solver::Spatial, c0.clone());
        let mut buf = [0.0f32; 960];
        for _ in 0..10 {
            v_narrow.render(&mut buf);
        }
        assert!(buf.iter().all(|s| s.is_finite()));
        assert!(v_narrow.tongue.min_j > 0.35);
        assert!(
            v_narrow.shape.area[10] < scans()[0].area[10] * 0.45,
            "narrow area[10] = {} vs rest {}",
            v_narrow.shape.area[10],
            scans()[0].area[10]
        );

        let mut c1 = c0;
        c1.set(Constrictor, 0.);
        c1.set(Palatopharyngeus, 0.);
        c1.set(Stylohyoid, 0.);
        c1.set(Hyo, 0.);
        c1.set(GGP, 100.);
        c1.set(Geniohyoid, 100.);
        c1.set(Pucker, 100.);
        let mut v_wide = Voice::new(48000., Solver::Spatial, c1);
        for _ in 0..10 {
            v_wide.render(&mut buf);
        }
        assert!(buf.iter().all(|s| s.is_finite()));
        assert!(v_wide.shape.area[10] > v_narrow.shape.area[10] * 2.5);
        assert!(v_wide.shape.length > scans()[0].length + 14.);
    }

    #[test]
    fn artic_speed_accelerates_stop_release_stably() {
        use crate::{Solver, Voice};
        let run = |speed: f64| {
            let mut c = Controls::default();
            c.set(Scan, 0.);
            c.set(Trajectory, 1.);
            c.set(ArticSpeed, speed);
            c.set(LipGap, -22.);
            c.set(Jaw, -4.);
            c.set(Support, 8.);
            c.set(ConstrictionLoss, 100.);
            c.set(JetMouth, 100.);
            let mut v = Voice::new(48000., Solver::Spatial, c.clone());
            v.preview();
            let mut buf = [0.0f32; 240]; // 5ms
            for _ in 0..20 {
                v.render(&mut buf);
            }
            assert!(v.shape.area[30] < 1.0, "expected closed lip seal");
            c.set(LipGap, 12.);
            c.set(Jaw, 8.);
            v.controls = c;
            let mut open_ms = 200usize;
            for step in 1..=30 {
                v.render(&mut buf);
                assert!(buf.iter().all(|x| x.is_finite()));
                if open_ms == 200 && v.shape.area[30] > 40.0 {
                    open_ms = step * 5;
                }
            }
            open_ms
        };
        let slow = run(100.);
        let fast = run(180.);
        assert!(fast < slow, "expected ArticSpeed=180 ({fast}ms) < 100 ({slow}ms)");
    }
}
