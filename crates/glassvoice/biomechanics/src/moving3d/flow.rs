//! Internal currents of the projected 3D field, in mL/s. Each internal
//! section boundary has a signed flow measurement and a reciprocal pressure
//! source. No parallel 1D tract. See tools/anatomy/README.md for derivation.
use super::trill::{Site, Trill};
use super::{BULK, Matrix, N, SECTIONS, Slice, Vector, ZERO, dot, mul};
use crate::tract::Shape;
use chimera::airway::network::NoiseSpec;
use chimera::math::{PI, Rng, exp, ln, smoothstep, sqrt};
use chimera::physics::{MU, NU, RE_CRIT, RHO};

const FACES: usize = SECTIONS - 1;
const MIN_AREA_CM2: f64 = 1e-4;

struct Plane {
    // Q = fluxᵀ v. Piola transport preserves each flux under deformation.
    flux: Vector,
    // For visualization only. Account for projection of the three boundary
    // sources onto finitely many modes. This removes finite-basis ripples
    // in a steady stream, including at the very first and last stations.
    residual: [f64; 3],
}

pub(super) struct Passage {
    planes: Vec<Plane>,
    pub(super) trill: Trill,
    pub(super) sweep: Vector,
    tip: Restriction,
    gain: f64,
    loss: Restriction,
    prior: Restriction,
    boundary: Restriction,
    old_boundary: Restriction,
    // Cache interpolated Restriction for 8 substeps (12 kHz) to avoid rebuilding 24-vec each substep.
    boundary_interp: Restriction,
    loss_interp: Restriction,
    boundary_area_step: f64,
    boundary_area_cur: f64,
    loss_area_step: f64,
    loss_area_cur: f64,
    elapsed: usize,
    travel: usize,
    release: [Jet; 2],
    // An internal constriction can drive a jet independently of the
    // mobile lip nozzle. Only crossfade sources on the same flux plane.
    terminal: bool,
    lip: Jet,
    lip_rng: Rng,
    rng: Rng,
    step: f64,
    pub(super) resistance: f64,
    pub(super) jets: f64,
}
impl Passage {
    pub(super) fn new(
        step: f64,
        vol: f64,
        elements: &[Slice],
        s: &Vector,
        inlet: &Vector,
        outlet: &Vector,
    ) -> Self {
        let gain = step * BULK / vol;
        let mut upstream = ZERO;
        let planes = (0..FACES)
            .map(|j| {
                // Integrate div(-grad(phi_i)/k_i) = k_i phi_i from
                // glottis to this cut. The zeroth pressure mode is one.
                for k in 0..N {
                    upstream[k] += elements[j].mass[k][0];
                }
                Plane {
                    flux: std::array::from_fn(|k| upstream[k] * s[k] / gain),
                    residual: [
                        1. - dot(&upstream, inlet),
                        dot(&upstream, outlet),
                        dot(&upstream, &elements[15].mean) - if j >= 15 { 1. } else { 0. },
                    ],
                }
            })
            .collect();
        Self {
            planes,
            trill: Trill::default(),
            sweep: ZERO,
            tip: Restriction::default(),
            gain,
            loss: Restriction::default(),
            prior: Restriction::default(),
            boundary: Restriction::default(),
            old_boundary: Restriction::default(),
            elapsed: 0,
            boundary_interp: Restriction::default(),
            loss_interp: Restriction::default(),
            boundary_area_step: 1.,
            boundary_area_cur: 1.1,
            loss_area_step: 1.,
            loss_area_cur: 1.1,
            travel: 0,
            release: Default::default(),
            terminal: false,
            lip: Jet::default(),
            lip_rng: Rng::new(0x506a_6d35),
            rng: Rng::new(0x8721_9dca),
            step,
            resistance: 0.,
            jets: 0.,
        }
    }
    /// Reintegrate the divergence of the registered velocity basis.
    pub(super) fn project(
        &mut self,
        vol: f64,
        elements: &[Slice],
        s: &Matrix,
        inlet: &Vector,
        outlet: &Vector,
    ) {
        self.gain = self.step * BULK / vol;
        let mut upstream = ZERO;
        for (j, plane) in self.planes.iter_mut().enumerate() {
            for (a, row) in upstream.iter_mut().zip(&elements[j].mass) {
                *a += row[0];
            }
            plane.flux = mul(s, &upstream).map(|v| v / self.gain);
            plane.residual = [
                1. - dot(&upstream, inlet),
                dot(&upstream, outlet),
                dot(&upstream, &elements[15].mean) - if j >= 15 { 1. } else { 0. },
            ];
        }
    }
    /// Velocity change per Pa at the first plane above the inlet. As for
    /// the oral jets, use the vector dual to measured flow at that plane.
    pub(super) fn wake_impulse(&self, inverse: &Matrix) -> Vector {
        mul(inverse, &self.planes[0].flux).map(|x| x * self.gain)
    }
    pub(super) fn measure(&self, j: usize, v: &Vector, inlet: f64, outlet: f64, nose: f64) -> f64 {
        let plane = &self.planes[j];
        let [a, b, c] = plane.residual;
        dot(&plane.flux, v) + a * inlet + b * outlet + c * nose
    }
    pub(super) fn rotate(&mut self, r: &Matrix) {
        if self.loss.active {
            self.loss.sense = mul(r, &self.loss.sense);
            self.loss.impulse = mul(r, &self.loss.impulse);
        }
    }
    pub(super) fn adjust(&mut self, shape: &Shape, inverse: &Matrix, v: &Vector, travel: usize) {
        self.prior = self.loss;
        self.old_boundary = self.boundary;
        self.boundary.active = false;
        self.travel = travel;
        self.elapsed = 0;
        self.loss.active = false;
        if self.trill.site == Site::Tongue {
            let sense = self.planes[27].flux;
            let impulse = mul(inverse, &sense).map(|x| x * self.gain);
            self.tip = Restriction {
                sense,
                impulse,
                admittance: dot(&sense, &impulse),
                ..Restriction::default()
            };
        }
        if self.trill.jet_share > 0. && self.jets >= 1e-7 {
            let port = |j: usize| mul(inverse, &self.planes[j].flux).map(|x| x * self.gain);
            self.lip.active = true;
            self.lip.front = port(FACES - 1);
            self.lip.back = port(FACES - 2);
            self.lip.hi = 1. - exp(-2. * PI * 160. * self.step);
        } else {
            self.lip = Jet::default();
        }
        if self.jets < 1e-7 && self.resistance < 1e-7 {
            self.release = Default::default();
            return;
        }
        let mean = shape.area.map(|a| a * 0.01);
        let a = shape.minima(&mean);
        let mut src = [NoiseSpec::new(0, 0, 0, 0.); 3];
        let n = shape.jet_map(0, &a, 0., |j| dot(&self.planes[j].flux, v), &mut src);
        // Treat one dominant contraction. Smoothly turn the additional
        // pressure loss off in wide passages. The baseline wall loss and
        // the lip radiation impedance remain in the moving solver.
        if self.resistance >= 1e-7 {
            let j = (7..SECTIONS)
                .min_by(|&i, &j| a[i].total_cmp(&a[j]))
                .unwrap();
            let open = a[j];
            let weight = self.resistance * (1. - smoothstep(0.48, 1.1, open));
            let dynamic = self.trill.coverage() > 0.
                && match self.trill.site {
                    Site::Lip => j >= 30,
                    Site::Tongue => j == 27,
                    Site::Disabled => false,
                };
            if weight > 0. && !dynamic {
                let branch = j.min(FACES - 1);
                let f = self.planes[branch].flux;
                // Pressure force is dual to volume flow. Apply the inverse
                // fluid inertia in the CURRENT deformed domain.
                let impulse = mul(inverse, &f).map(|x| x * self.gain);
                let up = mean[j - 1];
                let down = if j + 1 == SECTIONS {
                    f64::INFINITY
                } else {
                    mean[j + 1]
                };
                self.loss = Restriction::new(
                    f,
                    impulse,
                    open,
                    up,
                    down,
                    weight,
                    0.05 * shape.length / SECTIONS as f64,
                );
                // The last two lip stations share one radiating port. A
                // deep seal can extend farther inward, where min_by picks
                // the first tied minimum. An internal loss there traps a
                // pocket and whistles as the lips move. Compare the
                // neighboring areas at the pressure solver's resolution,
                // since a sealed lip can retain roundoff area. A resolved
                // gap keeps a dental constriction independent.
                let connected = j < SECTIONS - 2
                    && (j + 1..=SECTIONS - 2).all(|k| a[k] <= MIN_AREA_CM2);
                if j >= SECTIONS - 2 || connected {
                    self.boundary = self.loss;
                    self.loss.active = false;
                }
            }
        }
        // When a closed seal (< 0.5 mm²) hands off between an internal
        // constriction and the terminal lip port without the tract opening
        // in between, keep the seal continuous instead of ramping both
        // through a 1.1 cm² phantom opening and slamming shut on the final
        // substeps.
        if self.travel > 0 {
            const SEAL_CM2: f64 = 5e-3;
            if self.prior.active
                && !self.loss.active
                && !self.old_boundary.active
                && self.boundary.active
                && self.prior.area <= SEAL_CM2
                && self.boundary.area <= SEAL_CM2
            {
                self.old_boundary = self.boundary.scaled(self.prior.area);
                self.prior.active = false;
            } else if self.old_boundary.active
                && !self.boundary.active
                && !self.prior.active
                && self.loss.active
                && self.old_boundary.area <= SEAL_CM2
                && self.loss.area <= SEAL_CM2
            {
                self.prior = self.loss.scaled(self.old_boundary.area);
            }
        }
        if self.travel > 0 {
            let a0 = if self.old_boundary.active { self.old_boundary.area } else { 1.1 }.max(MIN_AREA_CM2);
            let a1 = if self.boundary.active { self.boundary.area } else { 1.1 }.max(MIN_AREA_CM2);
            self.boundary_area_cur = a0;
            self.boundary_area_step = exp((ln(a1) - ln(a0)) / self.travel as f64);
            let la0 = if self.prior.active { self.prior.area } else { 1.1 }.max(MIN_AREA_CM2);
            let la1 = if self.loss.active { self.loss.area } else { 1.1 }.max(MIN_AREA_CM2);
            self.loss_area_cur = la0;
            self.loss_area_step = exp((ln(la1) - ln(la0)) / self.travel as f64);
        }
        self.terminal = n >= 2 && src[1].src == FACES - 1;
        for (k, jet) in self.release.iter_mut().enumerate() {
            if k + 1 >= n || self.jets < 1e-7 {
                *jet = Jet::default();
                continue;
            }
            let spec = src[k + 1];
            let open = a[spec.src];
            let send = |j: usize| mul(inverse, &self.planes[j].flux).map(|x| x * self.gain);
            jet.configure(
                spec,
                open,
                self.jets,
                self.step,
                shape.jet_clarity > 0. && k == 1,
                self.planes[spec.src].flux,
                send(spec.fwd),
                send(spec.bwd),
            );
        }
    }

    pub(super) fn outlet(&mut self, free: f64, admittance: f64) -> Option<f64> {
        if self.trill.site == Site::Lip {
            let loaded = self.trill.coverage() > 0.;
            let q = self.trill.solve(free, admittance, self.step);
            if loaded {
                return Some(q);
            }
        }
        if self.elapsed < self.travel && (self.old_boundary.active || self.boundary.active) {
            let area = self.boundary_area_cur;
            self.boundary_area_cur *= self.boundary_area_step;
            if self.elapsed <= 1 || (self.elapsed - 1) % 8 == 0 {
                let w = self.elapsed as f64 / self.travel as f64;
                self.boundary_interp = self.old_boundary.between_with_area(&self.boundary, w, area);
            }
            Some(self.boundary_interp.root(free, admittance))
        } else if self.boundary.active {
            Some(self.boundary.root(free, admittance))
        } else {
            None
        }
    }
    #[inline]
    pub(super) fn step(&mut self, v: &mut Vector) {
        self.background(v);
        if self.trill.site == Site::Tongue && self.tip.admittance > 1e-12 {
            let t = &self.tip;
            let free = dot(&t.sense, v);
            self.trill.solve(free, t.admittance, self.step);
            for (speed, b) in v.iter_mut().zip(t.impulse) {
                *speed -= b * self.trill.drop;
            }
        }
    }
    #[inline]
    fn background(&mut self, v: &mut Vector) {
        let share = self.trill.jet_coverage * self.trill.jet_share;
        if self.lip.active {
            self.lip.slit(&self.trill, self.jets, self.step);
            self.lip.step(v, self.trill.flow, share, &mut self.lip_rng);
        }
        if self.release[0].active {
            // Both eddy and obstacle see the same initial speed.
            let q = dot(&self.release[0].sense, v);
            for jet in &mut self.release {
                if jet.active {
                    let weight = if self.terminal { 1. - share } else { 1. };
                    jet.step(v, q, weight, &mut self.rng);
                }
            }
        }
        if self.elapsed < self.travel {
            self.elapsed += 1;
            if self.elapsed < self.travel && (self.prior.active || self.loss.active) {
                self.loss_area_cur *= self.loss_area_step;
                if (self.elapsed - 1) % 8 == 0 {
                    let at = self.elapsed as f64 / self.travel as f64;
                    self.loss_interp = self.prior.between_with_area(&self.loss, at, self.loss_area_cur);
                }
                self.loss_interp.step(v);
                return;
            }
        }
        if self.loss.active {
            self.loss.step(v);
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Restriction {
    active: bool,
    area: f64,
    sense: Vector,
    impulse: Vector,
    admittance: f64,
    linear: f64,
    quad: [f64; 2],
}
impl Restriction {
    fn new(
        sense: Vector,
        impulse: Vector,
        open: f64,
        upstream: f64,
        downstream: f64,
        weight: f64,
        length: f64,
    ) -> Self {
        // Borda-Carnot expansion and a 10% contraction term, as for a
        // network junction. Poiseuille resistance over half a station.
        // CGS pressure * 0.1 = Pa. Area floor in cm² guards near contact.
        let inverse = 1. / open.max(MIN_AREA_CM2);
        let loss = |area: f64| {
            (inverse - 1. / area.max(MIN_AREA_CM2)).max(0.).powi(2) * RHO * 0.05 * weight
        };
        let u = loss(upstream);
        let d = loss(downstream);
        let admittance = dot(&sense, &impulse);
        Self {
            active: admittance > 1e-12,
            area: open.max(MIN_AREA_CM2),
            sense,
            impulse,
            admittance,
            linear: 0.1 * weight * 8. * PI * MU * length * inverse * inverse,
            quad: [d + 0.1 * u, u + 0.1 * d],
        }
    }
    fn scaled(&self, area: f64) -> Self {
        let area = area.max(MIN_AREA_CM2);
        let s = (self.area / area).powi(2);
        Self {
            area,
            linear: self.linear * s,
            quad: [self.quad[0] * s, self.quad[1] * s],
            ..*self
        }
    }
    fn root(&self, raw: f64, admittance: f64) -> f64 {
        let b = 1. + admittance * self.linear;
        let k = self.quad[usize::from(raw < 0.)];
        2. * raw / (b + sqrt(b * b + 4. * admittance * k * raw.abs()))
    }
    // Both viscous and separation losses diverge as 1/A². Caller supplies the
    // geometrically interpolated aperture so per-substep transitions avoid ln/exp.
    #[inline]
    fn between_with_area(&self, b: &Self, k: f64, area: f64) -> Self {
        let from = if self.active { self } else { b };
        let to = if b.active { b } else { self };
        let blend = |x: f64, y: f64| x + k * (y - x);
        let area = area.max(MIN_AREA_CM2);
        let left = if self.active {
            let r = self.area / area;
            (1. - k) * r * r
        } else {
            0.
        };
        let right = if b.active {
            let r = b.area / area;
            k * r * r
        } else {
            0.
        };
        let sense = std::array::from_fn(|i| blend(from.sense[i], to.sense[i]));
        let impulse = std::array::from_fn(|i| blend(from.impulse[i], to.impulse[i]));
        Self {
            active: true,
            sense,
            impulse,
            area,
            admittance: dot(&sense, &impulse),
            linear: left * self.linear + right * b.linear,
            quad: std::array::from_fn(|i| left * self.quad[i] + right * b.quad[i]),
        }
    }
    #[inline]
    fn step(&self, v: &mut Vector) {
        if self.admittance <= 1e-12 {
            return;
        }
        // Implicit solve Q = Qfree - Y(R Q + K |Q| Q). The smaller
        // magnitude root retains the sign and cannot supply kinetic energy.
        let raw = dot(&self.sense, v);
        let q = self.root(raw, self.admittance);
        let dp = (q - raw) / self.admittance;
        for i in 0..N {
            v[i] += self.impulse[i] * dp;
        }
    }
}

#[derive(Default)]
struct Jet {
    active: bool,
    sharp: bool,
    sense: Vector,
    front: Vector,
    back: Vector,
    amplitude: f64,
    re_factor: f64,
    hi: f64,
    lo: f64,
    lo_corner_cache: f64,
    lo_dt_cache: f64,
    smooth: f64,
    smooth2: f64,
    lp: f64,
    output: f64,
}
impl Jet {
    fn configure(
        &mut self,
        spec: NoiseSpec,
        open: f64,
        gain: f64,
        dt: f64,
        sharp: bool,
        sense: Vector,
        front: Vector,
        back: Vector,
    ) {
        self.active = open > MIN_AREA_CM2;
        self.sharp = sharp;
        self.sense = sense;
        self.front = front;
        self.back = back;
        self.amplitude = 0.1 * gain * spec.gain * sqrt(96000. * dt);
        self.re_factor = 2. / (NU * sqrt(PI * open.max(MIN_AREA_CM2)));
        self.hi = 1. - exp(-2. * PI * spec.highpass_hz * dt);
        self.lo = 1. - exp(-2. * PI * spec.lowpass_hz * dt);
    }
    #[inline]
    fn slit(&mut self, slit: &Trill, jets: f64, dt: f64) {
        // The jet and flow solver share a rectangular slit. Units here
        // are cm, cm², mL/s. D_h = 4A/P = 2wh/(w+h), Re = |Q|D_h/(ν A).
        // The canceled form stays finite at contact. Use the same eddy
        // bandwidth rule as Shape::jet_map, updated at the acoustic rate.
        let w = 0.1 * slit.width;
        let h = 0.1 * slit.jet_gap;
        let area = w * h;
        let diameter = 2. * area / (w + h);
        self.re_factor = 2. / (NU * (w + h));
        let corner = if area > MIN_AREA_CM2 {
            (0.32 * slit.flow.abs() / (area * diameter)).clamp(850., 2900.)
        } else {
            850.
        };
        if (corner - self.lo_corner_cache).abs() > 1.0 || dt != self.lo_dt_cache {
            self.lo_corner_cache = corner;
            self.lo_dt_cache = dt;
            self.lo = 1. - exp(-2. * PI * corner * dt);
        }
        self.amplitude =
            0.1 * jets * 7.0e-6 * (1. - smoothstep(0.48, 1.1, area)) * sqrt(96000. * dt);
    }
    #[inline]
    fn step(&mut self, v: &mut Vector, q: f64, weight: f64, rng: &mut Rng) {
        let w = rng.bipolar() * 1.732;
        self.smooth += self.hi * (w - self.smooth);
        let hp1 = w - self.smooth;
        if self.sharp {
            // 2-pole dipole highpass (rejects sub-3 kHz cavity antiresonance) + 1-pole LP
            self.smooth2 += self.hi * (hp1 - self.smooth2);
            self.lp += self.lo * ((hp1 - self.smooth2) - self.lp);
            self.output = self.lp;
        } else {
            self.lp += self.lo * (hp1 - self.lp);
            self.output += self.lo * (self.lp - self.output);
        }
        let re = q.abs() * self.re_factor;
        if re <= RE_CRIT {
            return;
        }
        let excess = re * re - RE_CRIT * RE_CRIT;
        let sat = 12000. * 12000. - RE_CRIT * RE_CRIT;
        let level = weight * self.amplitude * excess / (1. + excess / sat);
        let (face, dp) = if q >= 0. {
            (&self.front, level * self.output)
        } else {
            (&self.back, -level * self.output)
        };
        for i in 0..N {
            v[i] += face[i] * dp;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moving3d::MovingField;
    use crate::tract::N_SCAN;

    #[test]
    fn a_lip_jet_uses_the_solved_flow_and_hydraulic_diameter() {
        let mut rng = Rng::new(217);
        let mut v = ZERO;
        let mut slit = Trill {
            width: 16.,
            jet_gap: 1.,
            flow: 400.,
            ..Default::default()
        };
        let mut jet = Jet::default();
        jet.front[0] = 1.;
        jet.back[1] = 1.;
        jet.hi = 0.01;
        jet.slit(&slit, 1., 1. / 96000.);
        let diameter_cm = 4. * 0.16 / (2. * (1.6 + 0.1));
        let re = 400. / 0.16 * diameter_cm / NU;
        assert!((re - slit.flow * jet.re_factor).abs() < 1e-9 && re > RE_CRIT);
        jet.step(&mut v, slit.flow, 1., &mut rng);
        assert!(v[0] != 0. && v[1] == 0.);
        jet.step(&mut v, -slit.flow, 1., &mut rng);
        assert!(v[1] != 0.);
        // Nonzero filter memory alone cannot continue driving a sealed port.
        let prior = v;
        slit.jet_gap = 0.;
        slit.flow = 0.;
        jet.slit(&slit, 1., 1. / 96000.);
        assert!(jet.re_factor.is_finite());
        for _ in 0..108 {
            jet.step(&mut v, slit.flow, 1., &mut rng);
        }
        assert_eq!(v, prior);
    }

    #[test]
    fn a_moving_lip_seal_cannot_excite_the_bulk_outlet_jet() {
        let mut field = MovingField::new(1, 96000.);
        let mut shape = Shape::new(1);
        let mut controls = crate::controls::Controls::default();
        use crate::controls::Key::{LipJet, TrillGap, TrillSite};
        controls.set(TrillSite, 1.);
        controls.set(TrillGap, -0.5);
        controls.set(LipJet, 100.);
        // The MRI outlet is open. Only its moving slit is closed.
        shape.area[30] = 12.;
        shape.area[31] = 11.;
        field.configure_trill(&controls, &shape);
        field.passage.jets = 1.;
        field.deform(&shape, 192);
        let p = &mut field.passage;
        assert!(p.terminal && p.lip.active && p.release[0].active);
        assert_eq!(p.outlet(700., 1.), Some(0.));
        assert_eq!(p.trill.jet_gap, 0.);
        assert_eq!(p.trill.jet_coverage, 1.);
        let mut v = p.release[0].sense;
        let scale = 900. / dot(&v, &v);
        for x in &mut v {
            *x *= scale;
        }
        let before = v;
        // Deliberately leave a large modal current behind the seal.
        for _ in 0..24 {
            p.background(&mut v);
        }
        assert_eq!(v, before);
        p.trill.jet_share = 0.;
        for _ in 0..24 {
            p.background(&mut v);
        }
        assert_ne!(v, before);
    }

    #[test]
    fn inner_lip_seal_survives_outer_lip_motion() {
        let mut field = MovingField::new(1, 96000.);
        let mut shape = Shape::new(1);
        field.passage.resistance = 1.;
        for (inner, outer) in [
            (32., 0.),
            (0., 0.),
            (0., 2.8),
            (0., 15.),
            (0.2, 25.),
            (0., 0.),
        ] {
            shape.area[30] = inner;
            shape.area[31] = outer;
            field.deform(&shape, 192);
            // A single narrow aperture. A zero net source through an
            // initially unpressurized passage must not reopen this seal.
            assert!(!field.passage.loss.active);
            assert!(field.passage.boundary.active);
            for _ in 0..192 {
                field.step(100., 100.);
            }
            let q = field.passage.outlet(100., 1.).unwrap();
            assert!((0. ..100.).contains(&q), "outlet flow {q}");
            if inner == 0. || outer == 0. {
                assert!(q < 1., "closed outlet flow {q}");
            }
        }
        shape.area[30] = 115.;
        shape.area[31] = 185.;
        shape.area[26] = 0.;
        field.deform(&shape, 192);
        assert!(field.passage.loss.active && !field.passage.boundary.active);
    }
    #[test]
    fn a_contiguous_three_station_lip_seal_has_only_one_pressure_drop() {
        let mut field = MovingField::new(1, 96000.);
        let mut shape = Shape::new(1);
        field.passage.resistance = 1.;
        for inner in [7., 0., 1.4, 4., 15.] {
            shape.area[29..].copy_from_slice(&[inner, 0., 0.]);
            field.deform(&shape, 192);
            assert!(field.passage.boundary.active && !field.passage.loss.active);
        }
        // A dental or tongue constriction by itself is an internal boundary.
        shape.area[29..].copy_from_slice(&[0., 150., 120.]);
        field.deform(&shape, 192);
        assert!(!field.passage.boundary.active && field.passage.loss.active);
    }
    #[test]
    fn sub_resolution_lip_gap_does_not_split_a_connected_seal() {
        // The lip margin can leave a few ulps of area when the outer
        // outlet and the adjacent lip section close at the start of /m/.
        let mut field = MovingField::new(1, 96000.);
        let mut shape = Shape::new(1);
        field.passage.resistance = 1.;
        for gap in [0., 3.374564689379478e-14, 1e-6, 0.] {
            shape.area[29..].copy_from_slice(&[0., gap, 0.]);
            field.deform(&shape, 192);
            let passage = &field.passage;
            assert!(
                passage.boundary.active && !passage.loss.active,
                "an unresolved gap of {gap} mm² cannot form another pocket"
            );
        }
        // Keeping a real gap makes the inner dental constriction independent.
        shape.area[29..].copy_from_slice(&[0., 2., 0.]);
        field.deform(&shape, 192);
        assert!(field.passage.loss.active && !field.passage.boundary.active);
    }
    #[test]
    fn seal_handoff_between_dental_and_lip_does_not_leak_or_click() {
        let mut field = MovingField::new(1, 96000.);
        field.continuous = true;
        field.ramp = Some(Box::default());
        let mut shape = Shape::new(1);
        field.passage.resistance = 1.;
        // Pressurize behind a closed dental seal (station 29 = 0, station 30 = 2 mm²)
        // to typical human stop pressure (~700 Pa).
        shape.area[29..].copy_from_slice(&[0., 2., 70.]);
        field.deform(&shape, 192);
        field.wall_delta = ZERO;
        field.wall = ZERO;
        field.continuous = true;
        field.ramp = Some(Box::default());
        for _ in 0..384 {
            field.step(60., 0.);
        }
        // Close station 30 too: hands off from internal loss to boundary.
        shape.area[29..].copy_from_slice(&[0., 0., 65.]);
        field.interpolate();
        field.deform(&shape, 192);
        let mut max_y = 0.0f64;
        for _ in 0..192 {
            max_y = max_y.max(field.step(60., 0.).abs());
        }
        assert!(
            max_y < 1.0,
            "loss->boundary seal handoff leaked: max |dQ| = {max_y}"
        );
    }
    #[test]
    fn flow_across_each_internal_plane_balances_the_three_ports() {
        let mut largest: f64 = 0.;
        for i in 0..N_SCAN {
            let mut model = MovingField::new(i, 96000.);
            // Freeze the walls and let pressure, motion and radiation settle.
            let mut average = ZERO;
            let mut lip = 0.;
            for t in 0..43200 {
                model.step(133., 33.);
                if t >= 24000 {
                    for j in 0..N {
                        average[j] += model.velocity[j] / 19200.;
                    }
                    lip += model.flow / 19200.;
                }
            }
            for j in 0..FACES {
                let expected = if j < 15 { 133. } else { 100. };
                let q = model.passage.measure(j, &average, 133., lip, 33.);
                largest = largest.max((q - expected).abs());
                assert!(
                    (q - expected).abs() < 0.20,
                    "scan {i}, face {j}: {q}, lip {lip}"
                );
            }
        }
        println!("largest internal mean flow error {largest} mL/s");
    }

    #[test]
    fn implicit_drop_never_creates_energy_or_reverses_the_stream() {
        for sign in [-1., 1.] {
            for area in [0., 1e-5, 0.09, 0.35, 2.] {
                let sense = std::array::from_fn(|i| 1. / (1. + i as f64));
                let impulse = std::array::from_fn(|i| sense[i] / (1. + i as f64));
                let loss = Restriction::new(sense, impulse, area, 5., 8., 1., 0.4);
                let mut v = std::array::from_fn(|i| sign * 50. / (i + 1) as f64);
                let energy =
                    |v: &Vector| (0..N).map(|i| v[i] * v[i] * (1. + i as f64)).sum::<f64>();
                let before = energy(&v);
                loss.step(&mut v);
                assert!(energy(&v) < before && sign * dot(&v, &sense) > 0.);
            }
        }
    }
}
