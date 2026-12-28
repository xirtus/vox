//! Bilateral body-cover folds with five coupled three-mass strips per side. All tissue states are SI, positive displacement
//! away from the midline. The network boundary uses Pa in, cm² out.
//! Inspired by Story & Titze (1995), Steinecke & Herzel (1995), and the triangular body-cover literature.
//! See docs/biomechanics.md for the differences from published models.

mod contact;
mod layers;
mod passage;

/// Rest posture is independent of the instantaneous vibration. Setting a position
/// moves the supports of the springs. It never prescribes a waveform.
#[derive(Clone, Copy, Debug)]
pub struct Posture {
    pub length_mm: f64,
    pub gap_mm: f64,  // combined width at mid-fold
    pub rear_mm: f64, // cartilaginous opening
    pub thickness_mm: f64,
    pub asymmetry: f64,
}
impl Default for Posture {
    fn default() -> Self {
        Self {
            length_mm: 15.,
            gap_mm: 0.24,
            rear_mm: 0.24,
            thickness_mm: 3.,
            asymmetry: 0.,
        }
    }
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Side {
    /// Inferior and superior cover, body, optional intermediate cover (m).
    pub x: [f64; 4],
    pub v: [f64; 4],
}

pub const STRIPS: usize = 5;
// At each coronal station the inferior and superior cover slide against
// the body. Normalize intensive coefficients to the whole fold and integrate
// extensive loads and work across the five equal strips.
pub const STATES: usize = STRIPS * 2 * 4;
#[derive(Clone, Copy, Debug)]
pub struct Folds {
    /// In geometric similitude, all linear dimensions scale together.
    /// Tissue coordinates and the neutral control frame use a 15 mm reference.
    pub scale: f64,
    /// Relative medial height at a fixed reference length. Independent of
    /// the reversible thinning from stretching or shortening the folds.
    pub(crate) bulk: f64,
    // Effective material contrast at fixed geometry. Scale the elastic
    // terms together and preserve the unloaded modal damping ratios.
    elastic: f64,
    viscous: f64,
    pub strips: [[Side; 2]; STRIPS],
    pub posture: Posture,
    pub layered: bool,
    /// Cross over between strip and surface areas when changing the
    /// three-level model on a live voice. No mixing of output waveforms.
    pub(crate) surface_fraction: f64,
    surface_target: f64,
    pub joints: crate::larynx::Joints,
    surface_sum: f64,
    support_speed: [f64; 4],
    ramp: Option<(usize, Posture, f64, f64, f64)>,
    // Tangent of half the included angle between the resting medial faces.
    // Cached exp(0.325 * (length_mm - 15)) ramped multiplicatively so step_layers avoids libm::exp per substep.
    tension_cache: f64,
    tension_len_cache: f64,
    tension_mul: f64,
    slope: f64,
    target_slope: f64,
    /// Fraction of the active TA tension borne by the vibrating body.
    /// The load and force are in the reference larynx, like joints.tension.
    pub(crate) body_load: f64,
    active_tension: f64,
    /// Share of the dynamic fold surface coupled to both air volumes.
    pub(crate) exchange: f64,
    /// Positive draws air toward the moving cover. Lower, upper in mL/s.
    pub cover_draw: [f64; 2],
    pub lower_mm: f64,
    pub upper_mm: f64,
    pub area_cm2: f64,
    /// Effective width of the parallel glottal slits for the viscous term.
    pub hydraulic_width_cm: f64,
    pub(crate) jet_pa: f64,
    pub(crate) axial_loss: f64,
    pub(crate) contact_damping: f64,
    pub(crate) fold_damping: f64,
    pub contact_n: f64,
    /// Signed, lateral air force on one fold at the most recent substep.
    /// Positive opens the slit. Excludes tissue and collision forces.
    pub air_n: f64,
    /// Pressure work on both moving folds, integrated using pre-step speeds.
    pub fluid_work_j: f64,
}

impl Default for Folds {
    fn default() -> Self {
        Self {
            scale: 1.,
            bulk: 1.,
            elastic: 1.,
            viscous: 1.,
            strips: [[Side::default(); 2]; STRIPS],
            posture: Posture::default(),
            layered: false,
            surface_fraction: 0.,
            surface_target: 0.,
            joints: crate::larynx::Joints::default(),
            surface_sum: 0.,
            support_speed: [0.; 4],
            ramp: None,
            tension_cache: 1.35,
            tension_len_cache: 15.,
            tension_mul: 1.,
            slope: 0.,
            target_slope: 0.,
            body_load: 0.,
            active_tension: 0.,
            exchange: 0.,
            cover_draw: [0.; 2],
            lower_mm: 0.,
            upper_mm: 0.,
            area_cm2: 0.,
            hydraulic_width_cm: 1.5,
            jet_pa: 0.,
            axial_loss: 0.,
            contact_damping: 0.,
            fold_damping: 0.,
            contact_n: 0.,
            air_n: 0.,
            fluid_work_j: 0.,
        }
    }
}

#[inline]
fn spring(k: f64, d: f64) -> f64 {
    k * d * (1. + 1.2e5 * d * d)
}

impl Folds {
    pub(crate) fn set_convergence(&mut self, degrees: f64) {
        use chimera::math::{PI, tan};
        self.target_slope = if self.layered && degrees != 0. {
            tan(degrees * PI / 360.)
        } else {
            0.
        };
    }

    pub(crate) fn set_material(&mut self, relative: f64) {
        self.elastic = relative;
        self.viscous = chimera::math::sqrt(relative);
    }

    // The pressure-driven vibration sits on slower, damped postural dynamics.
    // Antagonist paths have opposite signs for their effective moment arms.
    pub fn steer(
        &mut self,
        dt: f64,
        goal: Posture,
        drive: Option<[f64; 5]>,
        inhalation: f64,
        scale: f64,
        count: usize,
    ) {
        self.finish_ramp();
        let old = self.posture;
        let p = &mut self.posture;
        let load = self.surface_sum / count as f64;
        self.surface_sum = 0.;
        let next = if let Some(excitation) = drive {
            self.joints.step(dt, excitation, inhalation, load);
            self.joints.posture(goal.asymmetry)
        } else {
            let mut target = goal;
            target.gap_mm += (5. - target.gap_mm) * inhalation;
            target.rear_mm += (5. - target.rear_mm) * inhalation;
            target
        };
        let targets = [
            next.length_mm,
            next.gap_mm,
            next.rear_mm,
            next.thickness_mm * self.bulk,
        ];
        let pos = [
            &mut p.length_mm,
            &mut p.gap_mm,
            &mut p.rear_mm,
            &mut p.thickness_mm,
        ];
        for (i, x) in pos.into_iter().enumerate() {
            let w = [86., 107., 92., 80.][i];
            let v = &mut self.support_speed[i];
            *v += dt * (w * w * (targets[i] - *x) - 2. * w * *v);
            *x += dt * *v;
        }
        p.asymmetry += dt * 65. * (goal.asymmetry - p.asymmetry);
        if drive.is_none() {
            // The inverse joint map expects a canonical thickness. Otherwise
            // a thicker resting fold would be interpreted as extra TA drive.
            self.joints.set_posture(Posture {
                thickness_mm: p.thickness_mm / self.bulk,
                ..*p
            });
        }
        // The TA path in the joint model provides force, including the
        // force-length and force-velocity terms. A directly posed fold
        // has no inferred activation. Ramp the load at acoustic rate too.
        let active = self.body_load * self.joints.tension[1];
        let slope = self.slope + (self.target_slope - self.slope) * dt / (0.009 + dt);
        let target_posture = *p;
        let dl = target_posture.length_mm - old.length_mm;
        self.posture = old;
        let q0 = self.tension_factor();
        self.tension_cache = q0;
        self.tension_len_cache = old.length_mm;
        self.tension_mul = if count > 0 && dl != 0. {
            chimera::math::exp(0.325 * dl / count as f64)
        } else {
            1.
        };
        self.ramp = Some((count, target_posture, scale, active, slope));
    }

    pub fn finish_ramp(&mut self) {
        if let Some((_, target, size, active, slope)) = self.ramp.take() {
            self.posture = target;
            self.scale = size;
            self.active_tension = active;
            self.slope = slope;
            self.tension_len_cache = -1.;
            self.tension_mul = 1.;
        }
    }

    // An instantaneous change of the glottal aperture at each control tick
    // radiates a comb at multiples of the 500 Hz posture rate. Interpolate the
    // supports at the acoustic rate, leaving vibration and collision untouched.
    #[inline]
    fn advance_support(&mut self) {
        if let Some((left, target, size, active, slope)) = &mut self.ramp {
            let q = 1. / *left as f64;
            let live = &mut self.posture;
            live.length_mm += (target.length_mm - live.length_mm) * q;
            live.gap_mm += (target.gap_mm - live.gap_mm) * q;
            live.rear_mm += (target.rear_mm - live.rear_mm) * q;
            live.thickness_mm += (target.thickness_mm - live.thickness_mm) * q;
            live.asymmetry += (target.asymmetry - live.asymmetry) * q;
            self.scale += (*size - self.scale) * q;
            self.active_tension += (*active - self.active_tension) * q;
            self.slope += (*slope - self.slope) * q;
            if self.tension_len_cache >= 0. {
                self.tension_cache *= self.tension_mul;
                self.tension_len_cache = live.length_mm;
            }
            *left -= 1;
            if *left == 0 {
                self.ramp = None;
                self.tension_mul = 1.;
            }
        }
    }

    #[inline]
    fn resting_width(&self, i: usize) -> f64 {
        // Anchored anterior commissure. The vocal process at the posterior
        // end retains a fraction of the cartilaginous gap.
        let s = (i as f64 + 0.5) / STRIPS as f64;
        let rear = (2. * s - 1.).max(0.);
        let bow = 4. * s * (1. - s);
        (self.posture.gap_mm * bow + self.posture.rear_mm * 0.5 * rear * rear) * 0.001
    }

    /// Signed rest gaps in meters. Keep the mid-height gap fixed and
    /// rotate both faces about it. Use the same 0, 2/3, 1 heights as
    /// the contact mesh, bow the change to zero at both end anchors,
    /// and let stretching or TA bulging change the vertical thickness.
    #[inline]
    fn rest_levels(&self, i: usize) -> [f64; 4] {
        let rest = self.resting_width(i);
        if self.slope == 0. || !self.layered {
            return [rest; 4];
        }
        const BOW: [f64; STRIPS] = [0.36, 0.84, 1.0, 0.84, 0.36];
        let half_change = BOW[i] * self.slope * self.posture.thickness_mm * 0.001;
        // Lower, upper, body and intermediate, in the displacement layout.
        [
            rest + half_change,
            rest - half_change,
            rest,
            rest - half_change / 3.,
        ]
    }

    pub fn physical_posture(&self) -> Posture {
        let p = self.posture;
        Posture {
            length_mm: p.length_mm * self.scale,
            gap_mm: p.gap_mm * self.scale,
            rear_mm: p.rear_mm * self.scale,
            thickness_mm: p.thickness_mm * self.scale,
            asymmetry: p.asymmetry,
        }
    }

    // Signed distance from the midline per layer in mm, for slow motion.
    pub fn positions(&self) -> [f32; STATES] {
        std::array::from_fn(|index| {
            let i = index / 8;
            let side = index % 8 / 4;
            let layer = index % 4;
            let x = self.strips[i][side].x;
            let pos = if !self.layered && layer == 3 {
                0.5 * (x[0] + x[1])
            } else {
                x[layer]
            };
            (self.scale * 1000. * (0.5 * self.rest_levels(i)[layer] + pos)) as f32
        })
    }

    /// Signed gaps at the middle station. Negative is compression.
    /// The two-cover model has no intermediate point of contact.
    pub fn central_gaps(&self) -> [f64; 3] {
        let i = STRIPS / 2;
        let rest = self.rest_levels(i);
        let [a, b] = self.strips[i];
        let gap = |k: usize| self.scale * 1000. * (rest[k] + a.x[k] + b.x[k]);
        [
            gap(0),
            if self.layered {
                gap(3)
            } else {
                (gap(0) + gap(1)) * 0.5
            },
            gap(1),
        ]
    }
    /// Bernoulli pressure up to each local throat, separated jet above.
    /// Parallel paths share upstream and downstream pressures. The optional
    /// surface calculation resolves the slit between the five load points.
    pub fn step(&mut self, dt: f64, below_pa: f64, above_pa: f64) -> f64 {
        self.advance_support();
        if self.layered {
            return self.step_layers(dt, below_pa - above_pa, below_pa.min(above_pa));
        }
        self.cover_draw = [0.; 2];
        let p = self.posture;
        // Similar shapes and equal tissue modulus imply mass ~ scale³,
        // stiffness ~ scale, and pressure force ~ scale². Advance the
        // dimensionless system with the corresponding material time scale.
        let dt = dt / self.scale;
        let surface = self.scale * self.scale;
        let length = p.length_mm * 0.001;
        let thick = p.thickness_mm * 0.001;
        let depth = p.thickness_mm / 3.;
        let stretch = p.length_mm / 15.;
        let scale = stretch * stretch * stretch * stretch * self.elastic;
        let dp = below_pa - above_pa;
        let up = usize::from(dp < 0.);
        let mut aperture = 0.;
        let mut cubic = 0.;
        let mut closing_load = 0.;
        let mut air = 0.;
        let mut mean = [0.; 2];
        let mut forces = [[[0.; 3]; 2]; STRIPS];
        for (i, (strip, balance)) in self.strips.iter().zip(&mut forces).enumerate() {
            let rest = self.resting_width(i);
            let gaps = [
                rest + strip[0].x[0] + strip[1].x[0],
                rest + strip[0].x[1] + strip[1].x[1],
            ];
            let open = gaps[0].min(gaps[1]).max(0.);
            aperture += open;
            cubic += open * open * open;
            let mut load = [0.; 2];
            let release = if gaps[up] > 0. { open / gaps[up] } else { 0. };
            load[up] = dp.abs() * length * thick * 0.5 * (1.1 - release * release);
            if self.jet_pa != 0. {
                load[up] += self.jet_pa * length * thick * 0.5 * release * release;
            }
            let mut contact = [0.; 2];
            for (j, gap) in gaps.into_iter().enumerate() {
                mean[j] += gap.max(0.);
                let pen = (-gap * 0.5).max(0.);
                if pen > 0. {
                    let closing = -0.5 * (strip[0].v[j] + strip[1].v[j]);
                    contact[j] = (spring([270., 55.][j] * self.elastic, pen)
                        + self.viscous * [0.024, 0.008][j] * closing)
                        .max(0.);
                    closing_load += contact[j];
                }
            }
            air += load[0] + load[1];
            self.surface_sum += (load[0] + load[1] + contact[0] + contact[1]) / STRIPS as f64;
            for (index, side) in strip.iter().enumerate() {
                let q = scale
                    * (1.
                        + if index == 0 {
                            p.asymmetry
                        } else {
                            -p.asymmetry
                        });
                let [l, h, b, _] = side.x;
                let [vl, vh, vb, _] = side.v;
                let lower = spring(76. * q, l - b) + self.viscous * 0.016 * (vl - vb);
                let upper = spring(8.5 * q, h - b) + self.viscous * 0.005 * (vh - vb);
                let shear = spring(24. * q, l - h) + self.viscous * 0.0009 * (vl - vh);
                let body = spring(184. * q * depth, b) + self.viscous * 0.045 * vb;
                let local = [
                    load[0] + contact[0] - lower - shear,
                    load[1] + contact[1] - upper + shear,
                    lower + upper - body,
                ];
                self.fluid_work_j +=
                    self.scale * surface * dt * (load[0] * vl + load[1] * vh) / (STRIPS as f64);
                // Longitudinal tension and viscosity. Fixed displacements at
                // the thyroid and arytenoid attachments, not a prescribed pulse.
                let prev = if i > 0 {
                    self.strips[i - 1][index]
                } else {
                    Side::default()
                };
                let next = if i + 1 < STRIPS {
                    self.strips[i + 1][index]
                } else {
                    Side::default()
                };
                for k in 0..3 {
                    let dx = prev.x[k] + next.x[k] - 2. * side.x[k];
                    let dv = prev.v[k] + next.v[k] - 2. * side.v[k];
                    balance[index][k] = local[k]
                        + [46.8, 10.8, 63.][k] * q * dx
                        + self.viscous * [0.002, 0.0006, 0.003][k] * dv;
                }
            }
        }
        for (strip, balance) in self.strips.iter_mut().zip(forces) {
            for (side, force) in strip.iter_mut().zip(balance) {
                for (j, mass) in [0.000125, 0.000025, 0.00018].iter().enumerate() {
                    side.v[j] += dt * force[j] / (mass * depth);
                    side.x[j] += dt * side.v[j];
                }
            }
        }
        self.contact_n = surface * closing_load / STRIPS as f64;
        self.air_n = surface * air / STRIPS as f64;
        self.lower_mm = self.scale * mean[0] * 1000. / STRIPS as f64;
        self.upper_mm = self.scale * mean[1] * 1000. / STRIPS as f64;
        self.port(length, aperture, cubic)
    }

    #[inline]
    fn port(&mut self, length: f64, aperture: f64, cubic: f64) -> f64 {
        let p = self.posture;
        let surface = self.scale * self.scale;
        // At the local throat of each strip a laminar slit of width w and
        // gap h has conductance w h³ / (12 μ thickness). Add conductances
        // in parallel, including the short posterior channel. Preserve the
        // total area for the inertance and jet losses. The one equivalent
        // width W obeys W² / A³ = 1 / Σ(w h³).
        let rear = p.rear_mm.max(0.) * 0.001;
        let opening = aperture / STRIPS as f64 + 0.085 * rear;
        let third = cubic / STRIPS as f64 + 0.085 * rear * rear * rear;
        self.area_cm2 = surface * 1.0e4 * length * opening;
        self.hydraulic_width_cm = 100.
            * self.scale
            * length
            * if third > 1.0e-30 {
                chimera::math::sqrt(opening * opening * opening / third)
            } else {
                1.
            };
        self.area_cm2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn taper_reaches_both_edges_contact_and_the_display_with_the_same_sign() {
        let mut f = Folds::default();
        f.select_layers(true);
        f.scale = 0.8;
        f.posture.rear_mm = 0.;
        f.posture.thickness_mm = 3.;
        f.posture.gap_mm = 0.18;
        let pose = f.posture;
        let mut flat = f;
        let initial = flat.step(0., 0., 0.);
        assert_eq!(f.contact_area_mm2(), 0.);
        for sign in [-1., 1.] {
            f.set_convergence(sign * 12.);
            for _ in 0..160 {
                f.steer(0.002, pose, None, 0., 0.8, 192);
                f.finish_ramp();
            }
            let angle = f64::to_radians(6.).tan() * sign;
            let [a, b, c] = f.central_gaps();
            let shifts = [a, b, c].map(|w| w / f.scale - pose.gap_mm);
            for (x, delta) in shifts.into_iter().zip([3., -1., -3.]) {
                assert!((x - delta * angle).abs() < 1e-10);
            }
            // Negative gap describes tissue penetration before meshing.
            let end = if sign > 0. { c } else { a };
            assert!(end < 0.);
            let mut probe = f;
            assert!(probe.step(0., 0., 0.) < initial);
            assert!(probe.contact_n > 0.);
            assert!(f.contact_area_mm2() > 0.);
            let display = f.positions();
            for (k, g) in [(0, a), (3, b), (1, c)] {
                assert!((g - (display[16 + k] + display[20 + k]) as f64).abs() < 1e-6);
            }
            assert_eq!(display[18], (f.scale * pose.gap_mm / 2.) as f32);
        }
    }

    #[test]
    fn convergence_is_interpolated_inside_the_control_tick() {
        let mut f = Folds::default();
        f.select_layers(true);
        f.set_convergence(12.);
        f.steer(0.002, f.posture, None, 0., 1., 192);
        assert_eq!(f.slope, 0.);
        let mut fast = f;
        fast.finish_ramp();
        assert!(fast.slope > 0. && fast.slope < fast.target_slope);
        for i in 1..=192 {
            f.advance_support();
            assert!((f.slope - fast.slope * i as f64 / 192.).abs() < 1e-14);
        }
        assert_eq!(f.central_gaps(), fast.central_gaps());
    }

    #[test]
    fn unloading_at_rescaled_time_preserves_motion_and_damping() {
        for layered in [false, true] {
            let mut a = Folds::default();
            a.select_layers(layered);
            a.strips[2][0].x[0] = 0.00005;
            a.posture.gap_mm = 1.;
            a.posture.rear_mm = 1.;
            let mut b = a;
            b.set_material(0.64);
            for _ in 0..4000 {
                a.step(1. / 96000., 0., 0.);
                b.step(1. / (96000. * 0.8), 0., 0.);
                for (left, right) in a.strips.iter().flatten().zip(b.strips.iter().flatten()) {
                    for j in 0..4 {
                        assert!((left.x[j] - right.x[j]).abs() < 1e-14);
                        assert!((left.v[j] * 0.8 - right.v[j]).abs() < 1e-10);
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_viscous_slits_at_equal_total_area() {
        let mut f = Folds::default();
        f.posture.gap_mm = 0.;
        f.posture.rear_mm = 0.;
        // Compare a uniform slit to one open strip with five times the gap.
        // Equal kinetic area, but 25 times the viscous conductance.
        for strip in &mut f.strips {
            strip[0].x = [0.0003; 4];
        }
        let area = f.step(0., 0., 0.);
        let width = f.hydraulic_width_cm;
        assert!((area - 0.045).abs() < 1e-12 && (width - 1.5).abs() < 1e-12);
        for strip in &mut f.strips {
            strip[0].x = [0.; 4];
        }
        f.strips[2][0].x = [0.0015; 4];
        let other = f.step(0., 0., 0.);
        let ratio = width / f.hydraulic_width_cm;
        assert!((area - other).abs() < 1e-12 && (ratio * ratio - 25.).abs() < 1e-10);
        f.scale = 0.8;
        assert!((f.step(0., 0., 0.) - area * 0.64).abs() < 1e-12);
        assert!((f.hydraulic_width_cm - 0.24).abs() < 1e-12);
    }

    #[test]
    fn pressure_sweep() {
        for &dp in &[0., 100., 250., 500., 700., 1000., 1500.] {
            let mut f = Folds::default();
            let mut hi: f64 = 0.;
            let mut lo: f64 = 1.;
            let mut peaks = 0;
            let mut prev = 0.;
            let mut rising = false;
            for i in 0..96000 {
                let a = f.step(1. / 96000., dp, 0.);
                if i >= 48000 {
                    hi = hi.max(a);
                    lo = lo.min(a);
                    if rising && prev > a && a > 0.08 {
                        peaks += 1;
                    }
                }
                rising = a > prev;
                prev = a;
            }
            println!(
                "{dp} Pa, {lo:.5}..{hi:.5} cm^2, {} Hz, {:.4} mJ",
                peaks * 2,
                1000. * f.fluid_work_j
            );
            if dp == 0. {
                assert_eq!(hi, lo);
            }
            if dp == 700. {
                assert!(hi - lo > 0.045);
            }
        }
    }

    #[test]
    fn tension_ramp_initializes_from_old_posture() {
        let mut f = Folds::default();
        let old_len = f.posture.length_mm;
        let target = Posture {
            length_mm: old_len + 2.5,
            ..f.posture
        };
        let count = 192usize;
        f.steer(0.002, target, None, 0.0, 1.0, count);
        let expected_start = 1.35 * chimera::math::exp(0.325 * (old_len - 15.));
        assert!(
            (f.tension_factor() - expected_start).abs() < 1e-12,
            "got {} expected {}",
            f.tension_factor(),
            expected_start
        );
        let target_len = f.ramp.unwrap().1.length_mm;
        for _ in 0..count {
            f.advance_support();
        }
        let expected_end = 1.35 * chimera::math::exp(0.325 * (target_len - 15.));
        assert!(
            (f.tension_factor() - expected_end).abs() < 1e-9,
            "got {} expected {}",
            f.tension_factor(),
            expected_end
        );
    }
}
