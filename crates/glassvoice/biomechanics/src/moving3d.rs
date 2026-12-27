//! Project the first-order acoustic equations onto the MRI tetrahedral basis.
//! A local affine deformation stretches the reference domain along its harmonic
//! streamlines. Uniform transverse dilation is the baseline. The optional
//! strip calculation separates width, depth and local variation across a section.
//! Pressure uses scalar pullback, velocity uses a flux-preserving Piola map.
//! See tools/anatomy/modes.py for the per-element quadrature.
mod coupling;
mod flow;
mod glide;
mod lining;
mod strips;
pub mod trill;
use crate::modal::models;
use crate::tract::{N_SCAN, SECTIONS, Shape, scans};
use chimera::math::{PI, sqrt, tan};
use chimera::physics::WALL_SOFT;

const N: usize = 24;
type Vector = [f64; N];
type Matrix = [Vector; N];
const ZERO: Vector = [0.; N];
const EMPTY: Matrix = [ZERO; N];
const RHO: f64 = 1.14;
const C: f64 = 350.;
const BULK: f64 = RHO * C * C;
pub(super) const MIN_RATIO: f64 = 0.05;
pub(super) const MAX_RATIO: f64 = 5.;
const BYTES: usize = N * (N + 1) * SECTIONS * 4;
const DATA: &[u8; BYTES * N_SCAN] = include_bytes!("../data/project.bin");

#[inline]
fn dot(v: &Vector, w: &Vector) -> f64 {
    // 4-lane tree reduction allows SIMD auto-vectorization without unsafe.
    let mut s = [0.0f64; 4];
    for j in (0..N).step_by(4) {
        s[0] += v[j] * w[j];
        s[1] += v[j + 1] * w[j + 1];
        s[2] += v[j + 2] * w[j + 2];
        s[3] += v[j + 3] * w[j + 3];
    }
    (s[0] + s[1]) + (s[2] + s[3])
}
fn mul(a: &Matrix, b: &Vector) -> Vector {
    std::array::from_fn(|i| dot(&a[i], b))
}

/// Invert a symmetric positive definite matrix at control rate. Only the lower
/// triangle is needed on entry. Cholesky followed by triangular solves.
fn inverse<const D: usize>(mut a: [[f64; D]; D]) -> [[f64; D]; D] {
    let mut inv = [[0.; D]; D];
    for i in 0..D {
        for j in 0..=i {
            let mut n = a[i][j];
            for (x, y) in a[i][..j].iter().zip(&a[j][..j]) {
                n -= x * y;
            }
            if i == j {
                debug_assert!(n > 0.);
                a[i][i] = sqrt(n);
            } else {
                a[i][j] = n / a[j][j];
            }
        }
    }
    for (j, row) in inv.iter_mut().enumerate() {
        for i in j..D {
            let mut value = if i == j { 1. } else { 0. };
            for k in j..i {
                value -= a[i][k] * row[k];
            }
            row[i] = value / a[i][i];
        }
        for i in (0..D).rev() {
            let mut value = row[i];
            for k in i + 1..D {
                value -= a[k][i] * row[k];
            }
            row[i] = value / a[i][i];
        }
    }
    inv
}

struct Slice {
    mass: Matrix,
    axial: Matrix,
    mean: Vector,
}
fn slices(index: usize) -> impl Iterator<Item = Slice> {
    let mut raw = DATA[index * BYTES..(index + 1) * BYTES].chunks_exact(4);
    let mut next = move || {
        let mut a = EMPTY;
        for (i, row) in a.iter_mut().enumerate() {
            for x in &mut row[..=i] {
                *x = f32::from_le_bytes(raw.next().unwrap().try_into().unwrap()) as f64;
            }
        }
        a
    };
    (0..SECTIONS).map(move |_| {
        let mass = next();
        let axial = next();
        let mean = std::array::from_fn(|i| mass[i][0] / mass[0][0]);
        Slice { mass, axial, mean }
    })
}

/// Aggregate distensible wall. Mechanical impedance in Pa per (mL/s).
/// The mobile surface fraction is an estimate shared across the airway,
/// not a segmentation of the tongue or palate. In the regional solve this
/// stores the summed motion. A rigid cast can disable the entire branch.
pub(crate) struct Lining {
    inertia: f64,
    stiffness: f64,
    impedance: f64,
    volume: f64,
    flow: f64,
}
impl Lining {
    pub(crate) fn load(&self, free: f64, compliance: f64) -> (f64, f64) {
        let drive = free + self.inertia * self.flow - self.stiffness * self.volume;
        let adm = 1. / (self.impedance + compliance);
        (drive * adm, compliance * adm)
    }
    pub(crate) fn advance(&mut self, dt: f64, motion: f64) {
        self.flow = motion;
        self.volume += dt * motion;
    }
    pub(crate) fn new(index: usize, dt: f64) -> Self {
        let cm2 = 0.55 * models()[index].wall[0] * scans()[index].volume * 10.;
        Self::with_area(cm2, dt)
    }
    fn with_area(cm2: f64, dt: f64) -> Self {
        let coeff = 0.1 / cm2; // dyn/cm² to Pa
        let inertia = WALL_SOFT.mass * coeff / dt;
        let stiffness = WALL_SOFT.stiffness * coeff;
        let impedance = inertia + WALL_SOFT.resistance * coeff + dt * stiffness;
        Self {
            inertia,
            stiffness,
            impedance,
            volume: 0.,
            flow: 0.,
        }
    }
}

pub struct MovingField {
    pub index: usize,
    reference: glide::Reference,
    glide: Option<Box<glide::Glide>>,
    elements: Vec<Slice>,
    strips: strips::Strips,
    passage: flow::Passage,
    step: f64,
    pressure: Vector,
    velocity: Vector,
    accum: Vector,
    s: Vector,
    op: coupling::Coupling,
    ramp: Option<Box<coupling::Ramp>>,
    pub(crate) continuous: bool,
    tract_damping: f64,
    rad_alpha: f64,
    rad_state: f64,
    decay: Vector,
    wall: Vector,
    wall_delta: Vector,
    area: [f64; SECTIONS],
    last_j: [f64; SECTIONS],
    // Pressures are Pa, flows are mL/s. Flow is positive outwards at the lips.
    pub below: f64,
    pub velum: f64,
    pub lips: f64,
    pub flow: f64,
    // Retain the imposed force for paired, airflow-driven measurements.
    pub(crate) last_wake: f64,
    react: f64,
    pub limited: usize,
    lining: Option<Lining>,
    surface: lining::Surface,
    pub(crate) margin: crate::lips::OutletEdge,
}
impl MovingField {
    pub(super) fn parameters_damped(index: usize, step: f64, damping: f64) -> (Vector, Vector) {
        let m = &models()[index];
        let s = std::array::from_fn(|i| 2. * tan(0.5 * C * 1000. * sqrt(m.k2[i]) * step));
        let decay = if damping <= 0. {
            std::array::from_fn(|i| {
                let loss = step * 0.5 * (m.wall[i] * C * 1000. / 500. + 50.);
                (1. - loss) / (1. + loss)
            })
        } else {
            std::array::from_fn(|i| {
                let base_rate = m.wall[i] * C * 1000. / 500. + 50.;
                if i == 0 {
                    let loss = step * 0.5 * base_rate;
                    return (1. - loss) / (1. + loss);
                }
                let f_hz = C * 1000. * sqrt(m.k2[i]) / (2. * PI);
                let low = f_hz / 1000.;
                let cross_raw = (f_hz - 4600.).max(0.) / 2600.;
                // Smoothly saturate transverse cross-mode damping above ~7.5 kHz so 4.6-7 kHz
                // cross-mode buzz stays damped without starving genuine 8-14 kHz 48 kHz acoustics.
                let cross = cross_raw / (1. + 0.38 * cross_raw);
                // Realistic Kirchhoff viscous-thermal boundary layer (∝ √f) in the planar band
                // plus soft mucosal low-band broadening and transverse cross-mode absorption
                // above the first cross-mode cutoff (~4.6 kHz).
                let extra = damping
                    * (24. / (1. + low * low) + 0.55 * sqrt(f_hz) + 1650. * cross * cross);
                chimera::math::exp(-step * (base_rate + extra))
            })
        };
        (s, decay)
    }
    fn parameters(index: usize, step: f64) -> (Vector, Vector) {
        Self::parameters_damped(index, step, 0.)
    }
    pub fn set_damping(&mut self, damping: f64) {
        let d = damping.clamp(0., 2.);
        if (d - self.tract_damping).abs() > 1e-9 {
            self.tract_damping = d;
            let fc = 8200. / (1. + 0.22 * d);
            self.rad_alpha = if d > 0. {
                1. - chimera::math::exp(-2. * PI * fc * self.step)
            } else {
                0.
            };
            self.decay = Self::parameters_damped(self.index, self.step, d).1;
            if let Some(g) = self.glide.as_mut().filter(|g| !g.moving) {
                for i in 0..N {
                    g.decay[i] = ZERO;
                    g.decay[i][i] = self.decay[i];
                }
            }
        }
    }
    pub fn new(index: usize, fs: f64) -> Self {
        let step = 1. / fs;
        let m = &models()[index];
        let elements = slices(index).collect::<Vec<_>>();
        let (s, decay) = Self::parameters(index, step);
        let mut field = Self {
            index,
            reference: glide::Reference::at(index),
            glide: None,
            strips: strips::Strips::new(index),
            op: coupling::Coupling {
                nose: elements[15].mean,
                inlet: std::array::from_fn(|i| m.inlet[i]),
                outlet: std::array::from_fn(|i| m.outlet[i]),
                ..Default::default()
            },
            ramp: None,
            continuous: false,
            tract_damping: 0.,
            rad_alpha: 0.,
            rad_state: 0.,
            passage: flow::Passage::new(
                step,
                scans()[index].volume,
                &elements,
                &s,
                m.inlet[..N].try_into().unwrap(),
                m.outlet[..N].try_into().unwrap(),
            ),
            elements,
            step,
            pressure: ZERO,
            velocity: ZERO,
            accum: ZERO,
            s,
            decay,
            wall: ZERO,
            wall_delta: ZERO,
            area: scans()[index].area,
            last_j: [1.; SECTIONS],
            below: 0.,
            velum: 0.,
            lips: 0.,
            flow: 0.,
            last_wake: 0.,
            react: 0.,
            limited: 0,
            lining: Some(Lining::new(index, step)),
            surface: lining::Surface::new(index),
            margin: crate::lips::OutletEdge::default(),
        };
        field.deform(&Shape::new(index), 1);
        field
    }
    /// Insert a frozen geometry at equilibrium. The normal deform call
    /// interprets a change from the reference as a moving boundary source.
    pub(crate) fn frozen(index: usize, fs: f64, shape: &Shape, weights: Option<&[f64]>) -> Self {
        let mut poses = weights
            .unwrap_or_default()
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, w)| w > 0.);
        let (first, mut total) = poses.next().unwrap_or((index, 1.));
        let mut field = Self::new(first, fs);
        for (i, w) in poses {
            if field.glide.is_none() {
                field.allow_motion();
            }
            total += w;
            field.approach(i, w / total, 1);
        }
        field.deform(shape, 1);
        field.wall_delta = ZERO;
        field
    }
    /// Freeze a measured mixture with no wall-admittance branch. Used
    /// to compare the exact live pose with a rigid cut-cell experiment.
    pub fn rigid_pose(index: usize, fs: f64, shape: &Shape, weights: Option<&[f64]>) -> Self {
        let mut field = Self::frozen(index, fs, shape, weights);
        field.lining = None;
        field
    }
    pub fn rigid(index: usize, fs: f64) -> Self {
        let mut result = Self::new(index, fs);
        result.lining = None;
        result
    }
    pub fn read_pressure(&mut self, count: usize) -> [f64; SECTIONS] {
        let mean = std::array::from_fn(|i| dot(&self.accum, &self.elements[i].mean) / count as f64);
        self.strips.load(&self.accum, count, &mean);
        self.accum = ZERO;
        mean
    }
    pub fn local_pressure(&self, j: usize) -> [f64; crate::tongue::NZ] {
        self.strips.pressure(j)
    }
    pub fn limited_strips(&self) -> usize {
        self.strips.bounded
    }
    /// Sample the pressure modes and the staggered velocity modes of the
    /// moving solver. Mean axial speed Q[mL/s] / A[mm²] is in m/s. Use
    /// the area after applying the model's deformation limits.
    pub(crate) fn sample_transport(
        &self,
        channels: &mut [[f64; 3]],
        k: f64,
        inlet: f64,
        nose: f64,
    ) {
        let mut prev = inlet;
        for j in 0..SECTIONS {
            let next = if j + 1 < SECTIONS {
                self.through(j, inlet, nose)
            } else {
                self.flow
            };
            let flow = (prev + next) * 0.5;
            let pressure = dot(&self.elements[j].mean, &self.pressure);
            let value = [pressure * pressure, flow / self.area[j].max(1e-6), flow];
            for (out, current) in channels[j].iter_mut().zip(value) {
                *out += k * (current - *out);
            }
            prev = next;
        }
    }
    pub fn set_jets(&mut self, loss: f64, jets: f64) {
        self.passage.resistance = loss.clamp(0., 1.);
        self.passage.jets = jets.clamp(0., 2.);
    }
    /// Pressure-driven expansion of the compliant lining, positive outwards.
    /// Volume in mL, volume velocity in mL/s. The same state is already
    /// subtracted from the air field. This is not an extra airflow exit.
    pub fn lining_motion(&self) -> (f64, f64) {
        self.lining
            .as_ref()
            .map_or((0., 0.), |l| (l.volume, l.flow))
    }
    /// Wall volume velocity in mL/s RMS with a 10 ms averaging time.
    /// Glottis to lips. In the shared model every band moves equally.
    pub fn wall_activity(&self) -> [f64; 8] {
        self.surface.rms(self.op.bands.active)
    }
    pub fn through(&self, j: usize, inlet: f64, nose: f64) -> f64 {
        self.passage
            .measure(j, &self.velocity, inlet, self.flow, nose)
    }
    pub fn deform(&mut self, shape: &Shape, count: usize) {
        let mut sweep = std::mem::take(&mut self.reference.sweep);
        let scan = &self.reference;
        let stretch = shape.length / scan.length;
        let mut mass = EMPTY;
        let mut flux = EMPTY;
        let transverse = 1. / stretch;
        for (i, row) in flux.iter_mut().enumerate() {
            row[i] = transverse;
        }
        self.limited = 0;
        self.strips.begin(shape.detail);
        for (j, slice) in self.elements.iter().enumerate() {
            let ratio = shape.area[j] / scan.area[j];
            // The original domain stays connected. It cannot acquire new
            // internal seals with a finite set of smooth pressure modes, but
            // tight fricative/stop constrictions need ~3% area resolution.
            let r = ratio.clamp(MIN_RATIO, MAX_RATIO);
            if r != ratio {
                self.limited += 1;
            }
            self.area[j] = scan.area[j] * r;
            let volume = stretch * r;
            let axial = stretch / r - transverse;
            let change = -BULK * (volume - self.last_j[j]) / count as f64;
            self.last_j[j] = volume;
            for i in 0..N {
                sweep[i] += slice.mass[i][0] * change;
                for k in 0..=i {
                    mass[i][k] += slice.mass[i][k] * volume;
                    flux[i][k] += slice.axial[i][k] * axial;
                }
            }
            self.strips.update(
                shape, j, r, stretch, count, &mut mass, &mut flux, &mut sweep,
            );
        }
        let inv = inverse(flux);
        self.passage.adjust(
            shape,
            &inv,
            &self.velocity,
            if self.continuous { count } else { 0 },
        );
        self.op.wake = self.passage.wake_impulse(&inv);
        // Velocity is staggered. Add the midpoint compliance term S B^-1 S/4
        // so even a strongly shifted high mode has a stable discrete frequency.
        let dense = self.glide.as_deref().filter(|g| g.moving);
        if let Some(g) = dense {
            g.prepare(&inv, &mut mass, &mut self.op.momentum);
        } else {
            for i in 0..N {
                for k in 0..N {
                    self.op.momentum[i][k] = inv[i][k] * self.s[k] * (0.5 + 0.5 * self.decay[i]);
                    mass[i][k] += 0.25 * self.s[i] * inv[i][k] * self.s[k];
                }
            }
        }
        let inv = inverse(mass);
        let g = self.step * BULK / scan.volume;
        // Applying inverse mass to the integral of a uniform pressure leaves
        // only the constant mode. A spatially uniform dilation excites it.
        self.op.mean_mode = std::array::from_fn(|i| mass[i][0] / mass[0][0]);
        self.op.compliance = g / mass[0][0];
        self.op.excite = mul(&inv, &self.op.inlet).map(|x| x * g);
        self.op.nasal = mul(&inv, &self.op.nose).map(|x| x * g);
        self.op.radiate = mul(&inv, &self.op.outlet).map(|x| x * g);
        self.op.gain = dot(&self.op.radiate, &self.op.outlet);
        self.op.bands.assemble(
            &mut self.surface,
            self.lining.as_ref(),
            shape.wall_locality,
            &inv,
            g,
            [&self.op.mean_mode, &self.op.outlet],
        );
        if self.passage.trill.site == trill::Site::Tongue {
            self.passage.sweep = mul(&inv, &self.elements[27].mean).map(|x| x * g);
        }
        let movement = mul(&inv, &sweep);
        // When parametric tract modes or contour edits step at 100 Hz control frames,
        // instantaneous wall-displacement spikes (d^2V/dt^2) create an artificial
        // 100-300 Hz piston buzz louder than a human whisper. In full-band mode
        // (jet_clarity > 0), smoothly damp the wall-piston impulse with ~14 ms tissue
        // inertia while keeping legacy jet_clarity == 0 bit-exact.
        let wall_smooth = if shape.jet_clarity > 0. {
            let ctrl_dt = self.step * count as f64;
            1. - chimera::math::exp(-ctrl_dt / 0.014)
        } else {
            1.
        };
        let wall_gain = if shape.jet_clarity > 0. {
            0.0
        } else {
            1.
        };
        for i in 0..N {
            let target_w = self.wall[i] + wall_smooth * (movement[i] * wall_gain - self.wall[i]);
            self.wall_delta[i] = (target_w - self.wall[i]) / count as f64;
            if let Some(g) = dense {
                self.op.compression[i] = mul(&g.divergence, &inv[i]);
            } else {
                for (k, value) in inv[i].iter().enumerate() {
                    self.op.compression[i][k] = value * self.s[k];
                }
            }
        }
        // The external radiation port CAN close. Preserve inertial momentum
        // on closing and release it dissipatively on a complete seal.
        // Rayleigh elliptic-aperture & circular lip-horn inertance: a wide horizontal
        // slit radiates with less end-correction than a circular opening of the same area,
        // while a puckered circular lip tube (span[31] < 1) adds lip-horn inertia (lowering F1/F2).
        let area = scan.lips * 1.0e-6 * shape.area[31] / scan.area[31];
        let lip_horn = if shape.jet_clarity > 0. {
            let w_mm = (shape.width[31] * shape.span[31]).max(6.);
            let h_mm = (4. * shape.area[31] / (PI * w_mm)).max(0.5);
            let ar = (w_mm / h_mm).max(h_mm / w_mm).clamp(1., 10.);
            let slit_relief = 1. / (1. + 0.14 * ar.ln());
            let pucker_inert = 1. + 0.32 * (1. - shape.span[31]).clamp(0., 0.85);
            (slit_relief * pucker_inert).clamp(0.72, 1.35)
        } else {
            1.0
        };
        let next = self.step * (3. * PI * sqrt(PI * area)) / (8. * RHO * lip_horn) * 1e6;
        let admittance = 9. * PI * PI * area / (128. * RHO * C) * 1e6 + 0.5 * next;
        if !self.continuous
            && next < self.op.mobility
            && self.passage.trill.site != trill::Site::Lip
        {
            self.react *= next / self.op.mobility;
        }
        self.op.mobility = next;
        self.op.admittance = admittance;
        if self.continuous {
            self.ramp.as_mut().unwrap().finish(&self.op, count);
        }
    }
    pub(crate) fn interpolate(&mut self) {
        self.continuous = true;
        self.ramp.as_mut().unwrap().prepare(&self.op);
    }
    #[inline]
    pub fn step(&mut self, glottal: f64, nasal: f64) -> f64 {
        self.step_with_wake(glottal, nasal, 0.)
    }
    #[inline]
    pub(crate) fn step_with_wake(&mut self, glottal: f64, nasal: f64, wake: f64) -> f64 {
        // For a moving lip edge, scale the stored inertial current only
        // once, at the effective outlet below.
        let at_lip = self.passage.trill.site == trill::Site::Lip;
        let mut ordinary = self.react;
        let op = if self.continuous {
            self.ramp.as_mut().unwrap().step(
                &self.op,
                if at_lip {
                    &mut ordinary
                } else {
                    &mut self.react
                },
            )
        } else {
            &self.op
        };
        if let Some(g) = self.glide.as_deref().filter(|g| g.moving) {
            let damped = mul(&g.decay, &self.velocity);
            for (i, v) in damped.into_iter().enumerate() {
                self.velocity[i] = v + dot(&op.momentum[i], &self.pressure);
            }
        } else {
            for i in 0..N {
                self.velocity[i] =
                    self.decay[i] * self.velocity[i] + dot(&op.momentum[i], &self.pressure);
            }
        }
        // Axial pressure force, applied before the pressure and outlet
        // solves. No added mass flow or independent audio channel.
        self.last_wake = wake;
        if wake != 0. {
            for (v, impulse) in self.velocity.iter_mut().zip(&op.wake) {
                *v += wake * impulse;
            }
        }
        self.passage.step(&mut self.velocity);
        for i in 0..N {
            self.wall[i] += self.wall_delta[i];
            self.pressure[i] += op.excite[i] * glottal - op.nasal[i] * nasal + self.wall[i]
                - dot(&op.compression[i], &self.velocity);
        }
        // A small change in the volume of the unresolved slit also
        // displaces air. Load the nearby broad chamber exactly once.
        let valve = &mut self.passage.trill;
        if valve.site != trill::Site::Disabled {
            let wave = if at_lip {
                &op.radiate
            } else {
                &self.passage.sweep
            };
            for i in 0..N {
                self.pressure[i] -= wave[i] * valve.sweep;
            }
        }
        let (admittance, mobility) = if at_lip {
            // The small floor conditions the pressure solve at contact.
            // The flow constraint still gives exactly zero current there.
            let f = valve.coverage();
            let area = (valve.width * valve.gap()).max(0.01) * 1e-6;
            let slit = self.step * (3. * PI * sqrt(PI * area)) / (8. * RHO) * 1e6;
            let next = f * slit + (1. - f) * op.mobility;
            if next < valve.mobility {
                self.react *= next / valve.mobility;
            }
            valve.mobility = next;
            (
                f * (9. * PI * PI * area / (128. * RHO * C) * 1e6 + 0.5 * slit)
                    + (1. - f) * op.admittance,
                next,
            )
        } else {
            (op.admittance, op.mobility)
        };
        if at_lip && admittance == 0. {
            // The bulk cavity itself is sealed, with the local edge fully
            // withdrawn. Let the spring respond to a new resting pose even
            // when the acoustic boundary carries no current.
            valve.solve(0., 1., self.step);
        }
        let free = dot(&self.pressure, &op.outlet);
        // Eliminate the lining velocity from the two simultaneous equations
        // for lip radiation and lining motion. The closed-mouth case retains
        // finite compliance without bleeding air into a hidden pressure sink.
        let regional = op.bands.active && self.lining.is_some();
        let (q, dq) = if regional {
            self.surface.load(&op.bands, &self.pressure)
        } else if let Some(lining) = &self.lining {
            lining.load(dot(&self.pressure, &op.mean_mode), op.compliance)
        } else {
            (0., 0.)
        };
        // The regional solve already projects the motion onto lip pressure.
        let factor = if regional { 1. } else { op.compliance };
        let load = op.gain - dq * factor;
        let mid = 0.5 * (self.lips + free - q * factor - load * self.react)
            / (1. + 0.5 * load * admittance);
        let unconstrained = self.react + admittance * mid;
        let out = if admittance > 0.
            && let Some(limited) = self
                .passage
                .outlet(unconstrained, admittance / (1. + 0.5 * load * admittance))
        {
            self.react += mobility * ((limited - self.react) / admittance);
            if at_lip && self.passage.trill.area() <= 0. {
                self.react = 0.;
            }
            limited
        } else {
            self.react += mobility * mid;
            unconstrained
        };
        let response = q - dq * out;
        if let Some(lining) = &mut self.lining {
            let motion = if regional {
                self.surface
                    .advance(&op.bands, &mut self.pressure, out, self.step)
            } else {
                self.surface.shared_motion(response, self.step);
                self.pressure[0] -= op.compliance * response;
                response
            };
            lining.advance(self.step, motion);
        }
        self.lips = free - op.gain * out - factor * response;
        for i in 0..N {
            self.pressure[i] -= op.radiate[i] * out;
            self.accum[i] += self.pressure[i];
        }
        self.below = dot(&self.pressure, &op.inlet);
        self.velum = dot(&self.pressure, &op.nose);
        let raw_y = out - self.flow;
        self.flow = out;
        raw_y
    }
    /// Physical baffled-piston / spherical-head lip aperture diffraction shelf
    /// applied to radiated oral cavity pressure (leaves external incisor edge crisp).
    /// Bit-exact passthrough when `tract_damping == 0`.
    #[inline]
    pub(crate) fn diffract_outlet(&mut self, pressure: f64) -> f64 {
        if self.tract_damping > 0. {
            self.rad_state += self.rad_alpha * (pressure - self.rad_state);
            // Baffled-piston radiation levels off above ka ~ 1 rather than brickwalling
            // 8-16 kHz consonants/air on native 48 kHz recordings.
            0.65 * self.rad_state + 0.35 * pressure
        } else {
            pressure
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dc_continuity_with_moving_geometry() {
        for i in 0..N_SCAN {
            let mut a = MovingField::new(i, 96000.);
            let mut shape = Shape::new(i);
            // A nonuniform expansion and the open nasal connection both change
            // the transient. Net flow through a static tract must still balance.
            shape.length += 4.;
            for j in 13..24 {
                shape.area[j] *= 1.23;
            }
            let mut flow = 0.;
            for tick in 0..48000 {
                if tick % 192 == 0 {
                    a.deform(&shape, 192);
                }
                a.step(133., 33.);
                if tick >= 24000 {
                    flow += a.flow;
                }
            }
            assert!(
                (flow / 24000. - 100.).abs() < 0.12,
                "{i}: {}",
                flow / 24000.
            );
        }
    }

    #[test]
    fn extreme_constriction_stays_finite_across_all_scans() {
        for i in 0..N_SCAN {
            let mut a = MovingField::new(i, 96000.);
            let mut shape = Shape::new(i);
            // Extreme stop/fricative pinch (0.001x) + pharyngeal expansion (20x)
            // with full transverse strip detail exercises both ratio bounds.
            shape.detail = 1.;
            for j in 20..25 {
                shape.area[j] *= 0.001;
            }
            for j in 6..12 {
                shape.area[j] *= 20.;
            }
            a.deform(&shape, 192);
            let mut peak = 0.0f64;
            for tick in 0..480 {
                let y = a.step(if tick < 24 { 150. } else { 0. }, 0.);
                assert!(y.is_finite(), "scan {i} tick {tick}: non-finite output");
                peak = peak.max(y.abs());
            }
            assert!(peak > 1e-6 && peak < 1e7, "scan {i}: peak={peak}");
        }
    }
}
