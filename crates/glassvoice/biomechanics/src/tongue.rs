//! A low-resolution 3D total-Lagrangian tongue. Linear tetrahedra, compressible
//! neo-Hookean passive response, intrinsic fiber stress, extrinsic tendons,
//! moving mandibular / hyoid attachments and unilateral contact. SI units.
mod base;
mod volume;
use crate::controls::{Controls, Key::*};
use crate::muscle::active;
use chimera::math::{exp, smoothstep, sqrt};
use serde::Deserialize;
use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default)]
pub struct V(pub f64, pub f64, pub f64);
impl Add for V {
    type Output = Self;
    #[inline]
    fn add(self, r: V) -> Self {
        V(self.0 + r.0, self.1 + r.1, self.2 + r.2)
    }
}
impl Sub for V {
    type Output = Self;
    #[inline]
    fn sub(self, r: V) -> Self {
        V(self.0 - r.0, self.1 - r.1, self.2 - r.2)
    }
}
impl Mul<f64> for V {
    type Output = Self;
    #[inline]
    fn mul(self, k: f64) -> Self {
        V(self.0 * k, self.1 * k, self.2 * k)
    }
}
impl AddAssign for V {
    #[inline]
    fn add_assign(&mut self, r: V) {
        *self = *self + r;
    }
}
impl SubAssign for V {
    #[inline]
    fn sub_assign(&mut self, r: V) {
        *self = *self - r;
    }
}
impl V {
    #[inline]
    pub fn dot(self, r: V) -> f64 {
        self.0 * r.0 + self.1 * r.1 + self.2 * r.2
    }
    #[inline]
    fn cross(self, r: V) -> V {
        V(
            self.1 * r.2 - self.2 * r.1,
            self.2 * r.0 - self.0 * r.2,
            self.0 * r.1 - self.1 * r.0,
        )
    }
    #[inline]
    fn len(self) -> f64 {
        sqrt(self.dot(self))
    }
    #[inline]
    pub fn unit(self) -> V {
        self * (1. / self.len().max(1e-10))
    }
    #[inline]
    fn limited(self, len: f64) -> V {
        if self.dot(self) > len * len {
            self.unit() * len
        } else {
            self
        }
    }
    pub fn array(self) -> [f64; 3] {
        [self.0, self.1, self.2]
    }
}

pub const NX: usize = 9;
pub const NY: usize = 3;
pub const NZ: usize = 5;
pub const COUNT: usize = NX * NY * NZ;
pub const fn id(i: usize, j: usize, k: usize) -> usize {
    (i * NY + j) * NZ + k
}
pub const fn dorsal(i: usize, k: usize) -> usize {
    id(i, NY - 1, k)
}
const ZERO: V = V(0., 0., 0.);

#[derive(Deserialize)]
pub struct Anatomy {
    grid: Vec<[f64; 3]>,
    pub origins: [[f64; 2]; 4],
    pub orientation: [f64; 2],
    pub stations: [f64; NX],
}
pub fn anatomy(scan: usize) -> &'static Anatomy {
    static A: OnceLock<Vec<Anatomy>> = OnceLock::new();
    &A.get_or_init(|| serde_json::from_str(include_str!("../data/tongues.json")).unwrap())[scan]
}
impl Anatomy {
    fn at(&self, n: usize) -> V {
        let [x, y, z] = self.grid[n];
        V(x, y, z) * 0.001
    }
    fn origin(&self, n: usize) -> V {
        let [x, y] = self.origins[n];
        V(x, y, 0.) * 0.001
    }
}

/// Compact 48-byte `f32` tetrahedron view (384 * 48 B = 18.4 KiB, fits in L1 cache).
#[derive(Clone, Copy)]
struct TetF32 {
    n: [u16; 4],
    gf: [[f32; 3]; 3],
    vol: f32,
}

impl TetF32 {
    #[inline(always)]
    fn accumulate_passive(
        &self,
        x: &[[f32; 3]; COUNT],
        v: &[[f32; 3]; COUNT],
        f: &mut [[f32; 3]; COUNT],
    ) -> f32 {
        let [a, b, c, d] = [self.n[0] as usize, self.n[1] as usize, self.n[2] as usize, self.n[3] as usize];
        let [gb, gc, gd] = self.gf;
        let xa = x[a];
        let u = [x[b][0] - xa[0], x[b][1] - xa[1], x[b][2] - xa[2]];
        let w = [x[c][0] - xa[0], x[c][1] - xa[1], x[c][2] - xa[2]];
        let z = [x[d][0] - xa[0], x[d][1] - xa[1], x[d][2] - xa[2]];
        let va = v[a];
        let du = [v[b][0] - va[0], v[b][1] - va[1], v[b][2] - va[2]];
        let dw = [v[c][0] - va[0], v[c][1] - va[1], v[c][2] - va[2]];
        let dz = [v[d][0] - va[0], v[d][1] - va[1], v[d][2] - va[2]];
        #[inline(always)]
        fn col3(u: [f32; 3], w: [f32; 3], z: [f32; 3], i: f32, j: f32, k: f32) -> [f32; 3] {
            [
                u[0] * i + w[0] * j + z[0] * k,
                u[1] * i + w[1] * j + z[1] * k,
                u[2] * i + w[2] * j + z[2] * k,
            ]
        }
        #[inline(always)]
        fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }
        let e = col3(u, w, z, gb[0], gc[0], gd[0]);
        let h = col3(u, w, z, gb[1], gc[1], gd[1]);
        let t = col3(u, w, z, gb[2], gc[2], gd[2]);
        let cof = cross3(h, t);
        let j = e[0] * cof[0] + e[1] * cof[1] + e[2] * cof[2];
        const MU: f32 = 1050.;
        const BULK: f32 = 19_000.;
        const VISC: f32 = 1.1;
        let s = BULK * (j - 1.) - MU;
        let te = cross3(t, e);
        let eh = cross3(e, h);
        let ve = col3(du, dw, dz, gb[0], gc[0], gd[0]);
        let vh = col3(du, dw, dz, gb[1], gc[1], gd[1]);
        let vt = col3(du, dw, dz, gb[2], gc[2], gd[2]);
        let p = [e[0] * MU + cof[0] * s + ve[0] * VISC, e[1] * MU + cof[1] * s + ve[1] * VISC, e[2] * MU + cof[2] * s + ve[2] * VISC];
        let q = [h[0] * MU + te[0] * s + vh[0] * VISC, h[1] * MU + te[1] * s + vh[1] * VISC, h[2] * MU + te[2] * s + vh[2] * VISC];
        let r = [t[0] * MU + eh[0] * s + vt[0] * VISC, t[1] * MU + eh[1] * s + vt[1] * VISC, t[2] * MU + eh[2] * s + vt[2] * VISC];
        let vol = self.vol;
        let force3 = |g: [f32; 3]| {
            [
                (p[0] * g[0] + q[0] * g[1] + r[0] * g[2]) * vol,
                (p[1] * g[0] + q[1] * g[1] + r[1] * g[2]) * vol,
                (p[2] * g[0] + q[2] * g[1] + r[2] * g[2]) * vol,
            ]
        };
        let fb = force3(gb);
        let fc = force3(gc);
        let fd = force3(gd);
        f[a][0] += fb[0] + fc[0] + fd[0];
        f[a][1] += fb[1] + fc[1] + fd[1];
        f[a][2] += fb[2] + fc[2] + fd[2];
        f[b][0] -= fb[0];
        f[b][1] -= fb[1];
        f[b][2] -= fb[2];
        f[c][0] -= fc[0];
        f[c][1] -= fc[1];
        f[c][2] -= fc[2];
        f[d][0] -= fd[0];
        f[d][1] -= fd[1];
        f[d][2] -= fd[2];
        j
    }
}

#[derive(Clone)]
struct Tet {
    n: [usize; 4],
    g: [V; 3], // shape gradients at n1..3. g0 is minus their sum.
    volume: f64,
    layer: usize,
    axis: V,
}
impl Tet {
    fn new(n: [usize; 4], r: &[V], layer: usize) -> Self {
        let [a, b, c, d] = n.map(|i| r[i]);
        let (x, y, z) = (b - a, c - a, d - a);
        let det = x.dot(y.cross(z));
        assert!(det > 1.0e-11);
        let g = [y.cross(z), z.cross(x), x.cross(y)].map(|v| v * (1. / det));
        let volume = det.abs() / 6.;
        // Follow the curved superior and inferior muscle paths.
        let i = n[0] / (NY * NZ);
        let j = layer * (NY - 1);
        let axis = (r[id(i + 1, j, 2)] - r[id(i, j, 2)]).unit();
        Self {
            n,
            g,
            volume,
            layer,
            axis,
        }
    }
    fn compact(&self) -> TetF32 {
        TetF32 {
            n: self.n.map(|i| i as u16),
            gf: self.g.map(|v| [v.0 as f32, v.1 as f32, v.2 as f32]),
            vol: self.volume as f32,
        }
    }
    /// P = μ(F − cof F) + κ (J − 1) cof F + active stress.
    /// The cofactor form remains finite at compression. Damping uses the rate
    /// of the displacement gradient. Each tetrahedron contributes zero net force.
    #[inline]
    fn accumulate(
        &self,
        x: &[V],
        v: &[V],
        f: &mut [V],
        fiber: &[[f64; 3]; 2],
        mean: &mut [[f64; 2]; 4],
    ) -> f64 {
        let [a, b, c, d] = self.n;
        let [gb, gc, gd] = self.g;
        let (u, w, z) = (x[b] - x[a], x[c] - x[a], x[d] - x[a]);
        let (du, dw, dz) = (v[b] - v[a], v[c] - v[a], v[d] - v[a]);
        let col = |i: f64, j: f64, k: f64| u * i + w * j + z * k;
        let visc = |i: f64, j: f64, k: f64| (du * i + dw * j + dz * k) * 1.1;
        let e = col(gb.0, gc.0, gd.0);
        let h = col(gb.1, gc.1, gd.1);
        let t = col(gb.2, gc.2, gd.2);
        let cof = h.cross(t);
        let j = e.dot(cof);
        const MU: f64 = 1050.;
        const BULK: f64 = 19_000.;
        let s = BULK * (j - 1.) - MU;
        let [long, vert, trans] = fiber[self.layer];
        let l = self.axis;
        let path = e * l.0 + h * l.1 + t * l.2;
        let mut adjust = |i: usize, axis: V, x: V, f: f64| {
            if f == 0. {
                return 0.;
            }
            let dx = du * gb.dot(axis) + dw * gc.dot(axis) + dz * gd.dot(axis);
            let stretch = x.len().max(1e-6);
            let stress = f * active(stretch, dx.dot(x) / stretch);
            mean[i][0] += self.volume * stress;
            mean[i][1] += self.volume;
            stress / stretch
        };
        let axial = path * adjust(self.layer, l, path, long);
        let vert = adjust(2, V(0., 1., 0.), h, vert);
        let trans = adjust(3, V(0., 0., 1.), t, trans);
        let p = e * MU + axial * l.0 + cof * s + visc(gb.0, gc.0, gd.0);
        let q = h * (MU + vert) + axial * l.1 + t.cross(e) * s + visc(gb.1, gc.1, gd.1);
        let r = t * (MU + trans) + axial * l.2 + e.cross(h) * s + visc(gb.2, gc.2, gd.2);
        let force = |g: V| (p * g.0 + q * g.1 + r * g.2) * self.volume;
        let (fb, fc, fd) = (force(gb), force(gc), force(gd));
        f[a] += fb + fc + fd;
        f[b] -= fb;
        f[c] -= fc;
        f[d] -= fd;
        j
    }
}

#[derive(Clone)]
pub struct Tongue {
    stop: base::Stop,
    pub rest: [V; COUNT],
    pub origins: [V; 4],
    pub x: [V; COUNT],
    v: [V; COUNT],
    mass: [f64; COUNT],
    tets: Vec<Tet>,
    tets_f32: Vec<TetF32>,
    drag_dt_cache: f64,
    drag_cache: f64,
    pub volume_ratio: f64,
    pub min_j: f64,
    pub contact_mm: f64,
    pub rest_ml: f64,
    pub contacts: usize,
    /// Equal and opposite forces at the chin and hyoid in newtons.
    pub reaction: [V; 2],
    /// Extrinsic traction summed over insertion sites (N). This is the sum
    /// of magnitudes, not the vector reaction on a bony origin.
    pub extrinsic: [f64; 5],
    /// Mean active nominal stress along each material fiber family (Pa).
    pub stress: [f64; 4],
}

/// Geometry supplied by the MRI sections that border the tongue.
/// Normal points out of the dorsal surface, toward the hard or soft palate.
#[derive(Clone, Copy)]
pub struct Boundary {
    pub normal: [V; NX],
    pub gap_mm: [[f64; NZ]; NX],
    pub exposed_m2: [f64; NX],
    pub pressure_pa: [f64; NX],
    /// Local pressure relative to the average across each section.
    pub local_pa: [[f64; NZ]; NX],
    pub supports: [V; 2], // chin, hyoid, m
    pub rates: [V; 2],    // m/s
    pub palatal_force: [V; NZ],
}
impl Default for Boundary {
    fn default() -> Self {
        Self {
            normal: [V(0., 1., 0.); NX],
            gap_mm: [[23.; NZ]; NX],
            exposed_m2: [0.; NX],
            pressure_pa: [0.; NX],
            local_pa: [[0.; NZ]; NX],
            supports: [ZERO; 2],
            rates: [ZERO; 2],
            palatal_force: [ZERO; NZ],
        }
    }
}
impl Default for Tongue {
    fn default() -> Self {
        Self::new(1)
    }
}
impl Tongue {
    pub fn new(scan: usize) -> Self {
        // Prime both tables before the audio thread can change the contact switch.
        let _ = base::cage(scan);
        let reference = anatomy(scan);
        let r = std::array::from_fn(|i| reference.at(i));
        let origins = std::array::from_fn(|i| reference.origin(i));
        let mut tets = Vec::new();
        let mut mass = [0.; COUNT];
        // Six tetrahedra share the body diagonal of each cell.
        for i in 0..NX - 1 {
            for j in 0..NY - 1 {
                for k in 0..NZ - 1 {
                    let a = id(i, j, k);
                    let b = id(i + 1, j + 1, k + 1);
                    let ring = [
                        id(i + 1, j, k),
                        id(i + 1, j + 1, k),
                        id(i, j + 1, k),
                        id(i, j + 1, k + 1),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                    ];
                    for h in 0..6 {
                        let tet = Tet::new([a, ring[h], ring[(h + 1) % 6], b], &r, j);
                        for n in tet.n {
                            mass[n] += 1040. * tet.volume * 0.25;
                        }
                        tets.push(tet);
                    }
                }
            }
        }
        let tets_f32: Vec<TetF32> = tets.iter().map(Tet::compact).collect();
        let rest_ml = tets.iter().map(|t| t.volume).sum::<f64>() * 1e6;
        Self {
            stop: base::Stop::default(),
            rest: r,
            x: r,
            origins,
            v: [ZERO; COUNT],
            mass,
            tets,
            tets_f32,
            drag_dt_cache: -1.,
            drag_cache: 1.,
            volume_ratio: 1.,
            min_j: 1.,
            rest_ml,
            contact_mm: 0.,
            contacts: 0,
            reaction: [ZERO; 2],
            extrinsic: [0.; 5],
            stress: [0.; 4],
        }
    }
}
impl Tongue {
    /// A scan selection is a new reference configuration. Carry displacements
    /// along with the changing rest shape so selecting a vowel does not load
    /// the old posture as a large tissue strain.
    pub fn approach(&mut self, scan: usize, k: f64) {
        if k == 0. {
            return;
        }
        let ref_grid = anatomy(scan);
        let fit = self.registered().then(|| base::cage(scan));
        for (i, pt) in self.rest.iter_mut().enumerate() {
            let target = fit.map_or_else(|| ref_grid.at(i), |c| c.nodes[i]);
            let offset = (target - *pt) * k;
            *pt += offset;
            self.x[i] += offset;
        }
        for (j, p) in self.origins.iter_mut().enumerate() {
            *p += (ref_grid.origin(j) - *p) * k;
        }
        self.rebuild();
    }
    fn rebuild(&mut self) {
        self.mass.fill(0.);
        self.rest_ml = 0.;
        for (t, tf) in self.tets.iter_mut().zip(&mut self.tets_f32) {
            *t = Tet::new(t.n, &self.rest, t.layer);
            *tf = t.compact();
            self.rest_ml += t.volume * 1e6;
            for n in t.n {
                self.mass[n] += t.volume * 260.;
            }
        }
    }
    pub fn offset(&self, i: usize, k: usize) -> V {
        let n = dorsal(i, k);
        (self.x[n] - self.rest[n]) * 1000.
    }
    pub fn step(&mut self, dt: f64, c: &Controls, b: &Boundary) {
        let muscles = c[TongueDrive] > 0.5;
        let reach = if muscles { c.fraction(MuscleReach) } else { 0. };
        let a = |key| if muscles { c.fraction(key) } else { 0. };
        let fiber = [IL, SL].map(|key| {
            [
                (1450. + 1950. * reach) * a(key),
                (1350. + 1750. * reach) * a(Vert),
                (1550. + 2050. * reach) * a(Trans),
            ]
        });
        let mut f = [ZERO; COUNT];
        let mut vol = 0.;
        self.min_j = 1.;
        let mut mean = [[0.; 2]; 4];
        if !muscles {
            let mut xf = [[0f32; 3]; COUNT];
            let mut vf = [[0f32; 3]; COUNT];
            let mut ff = [[0f32; 3]; COUNT];
            for idx in 0..COUNT {
                let p = self.x[idx];
                let vel = self.v[idx];
                xf[idx] = [p.0 as f32, p.1 as f32, p.2 as f32];
                vf[idx] = [vel.0 as f32, vel.1 as f32, vel.2 as f32];
            }
            let mut min_jf = 1.0f32;
            let mut vol_f = 0.0f32;
            for tet in &self.tets_f32 {
                let j = tet.accumulate_passive(&xf, &vf, &mut ff);
                vol_f += j * tet.vol;
                if j < min_jf {
                    min_jf = j;
                }
            }
            vol = vol_f as f64;
            self.min_j = min_jf as f64;
            for idx in 0..COUNT {
                f[idx] = V(ff[idx][0] as f64, ff[idx][1] as f64, ff[idx][2] as f64);
            }
        } else {
            for tet in &self.tets {
                let j = tet.accumulate(&self.x, &self.v, &mut f, &fiber, &mut mean);
                vol += j * tet.volume;
                self.min_j = self.min_j.min(j);
            }
        }
        self.volume_ratio = vol * 1e6 / self.rest_ml;
        self.reaction.fill(ZERO);
        self.stress = mean.map(|[sum, volume]| if volume > 0. { sum / volume } else { 0. });
        self.extrinsic.fill(0.);
        let [chin_shift, hyoid] = b.supports;
        for i in 0..NX {
            let u = i as f64 / 8.;
            let tip = smoothstep(0.55, 1., u);
            let root = 1. - smoothstep(0., 0.48, u);
            let body = 1. - tip - root;
            let alpha = 0.25 + 0.75 * u;
            let jaw = chin_shift * alpha;
            let [chin, styloid, hy, _] = self.origins;
            for k in 0..NZ {
                let lateral = (k as f64 - 2.) * 0.5;
                let n = dorsal(i, k);
                let direct = if muscles {
                    ZERO
                } else {
                    V(
                        c[TongueX] * body + c[RootX] * root + c[TipX] * tip,
                        c[TongueY] * (body + 0.32 * root) + c[TipY] * tip
                            - c[Groove] * (1. - lateral * lateral) * (body + tip),
                        0.,
                    ) * 0.001
                };
                // The external position command adds an impedance in parallel
                // with the passive tissue. Only passive loads and attached
                // muscles act on the mandible and hyoid.
                let anchor =
                    (self.rest[n] + direct + jaw * 0.52 + hyoid * (root * 0.6)) - self.x[n];
                let tether = 2.8 - 1.9 * reach;
                let kpos = if muscles { tether } else { 24. };
                let passive = (anchor - direct) * tether;
                let total = anchor * kpos;
                // The position target is a servo. It cannot exert an
                // arbitrarily large force into a closed bone. Bound its
                // extra traction at the scale of a hyoglossus insertion.
                let drive = total - passive;
                f[n] += if !muscles && self.registered() && drive.dot(drive) > 0.21 * 0.21 {
                    passive + drive.unit() * 0.21
                } else {
                    total
                };
                self.reaction[0] -= passive * (0.52 * alpha);
                self.reaction[1] -= passive * (root * 0.6);
                f[n] -= b.normal[i]
                    * ((b.pressure_pa[i] + b.local_pa[i][k]).clamp(-2000., 2000.)
                        * b.exposed_m2[i]);
                // Extrinsic active tension directed to moving bony origins.
                let pull = |origin: V, shift: V, speed: V, strength: f64| {
                    if strength == 0. {
                        return ZERO;
                    }
                    let optimal = (origin - self.rest[n]).len().max(0.009);
                    let length = origin + shift - self.x[n];
                    let dir = length.unit();
                    let rate = (speed - self.v[n]).dot(dir) / optimal;
                    dir * (strength * active(length.len() / optimal, rate))
                };
                let gg = root * a(GGP) + body * a(GGM) + tip * a(GGA);
                let gg_force = pull(
                    chin,
                    chin_shift,
                    b.rates[0],
                    (0.135 + 0.205 * reach) * gg * (1. - 0.60 * lateral * lateral),
                );
                if gg > 0. {
                    let scale = gg_force.len() / gg;
                    self.extrinsic[0] += scale * root * a(GGP);
                    self.extrinsic[1] += scale * body * a(GGM);
                    self.extrinsic[2] += scale * tip * a(GGA);
                }
                f[n] += gg_force;
                self.reaction[0] -= gg_force;
                if k == 0 || k == NZ - 1 {
                    let stylo = pull(
                        styloid + V(0., 0., lateral * 0.026),
                        ZERO,
                        ZERO,
                        (0.165 + 0.255 * reach) * a(Stylo) * (0.35 + body + tip * 0.55),
                    );
                    f[n] += stylo;
                    self.extrinsic[3] += stylo.len();
                    let hy_force = pull(
                        hy + V(0., 0., lateral * 0.014),
                        hyoid,
                        b.rates[1],
                        (0.21 + 0.27 * reach) * a(Hyo) * (root + body),
                    );
                    self.extrinsic[4] += hy_force.len();
                    f[n] += hy_force;
                    self.reaction[1] -= hy_force;
                }
                if i == 2 {
                    f[n] += b.palatal_force[k];
                }
                let floor = id(i, 0, k);
                let floor_support = (self.rest[floor] + jaw * (1. - root) + hyoid * root
                    - self.x[floor])
                    * ((14. - 4. * reach) + (20. - 6. * reach) * root - (11. - 3. * reach) * tip);
                f[floor] += floor_support;
                self.reaction[0] -= floor_support * ((1. - root) * alpha);
                self.reaction[1] -= floor_support * root;
            }
        }
        if dt != self.drag_dt_cache {
            self.drag_dt_cache = dt;
            self.drag_cache = exp(-dt * 69.);
        }
        let drag = self.drag_cache;
        for (n, &force) in f.iter().enumerate() {
            self.v[n] = ((self.v[n] + force * (dt / self.mass[n])) * drag).limited(1.15);
            self.x[n] += self.v[n] * dt;
        }
        if self.registered() {
            self.contact_pressure(b, dt);
        } else {
            // A deeply collapsed element can invert during a switch to
            // the original reference shape. Keep the old pressure and
            // contact laws except for this near-singular fallback.
            if self.min_j < 0.28 {
                self.resist_collapse(b, dt, 6. * 0.30);
            }
            self.stop_palate(b);
        }
    }
    fn stop_palate(&mut self, b: &Boundary) {
        // Resolve the unilateral palate constraint in the local surface normal.
        self.contacts = 0;
        self.contact_mm = 0.;
        for i in 0..NX {
            let normal = b.normal[i];
            for k in 0..NZ {
                let n = dorsal(i, k);
                let d = (self.x[n] - self.rest[n]).dot(normal) - b.gap_mm[i][k] * 0.001;
                if d > 0. {
                    self.x[n] -= normal * d;
                    let v = self.v[n].dot(normal).max(0.);
                    self.v[n] -= normal * v;
                    self.contacts += 1;
                    self.contact_mm = self.contact_mm.max(d * 1000.);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn activation_rig() {
        for k in [TongueDrive, GGP, GGM, GGA, Stylo, Hyo, SL, IL, Trans, Vert] {
            let mut c = Controls::default();
            c.set(TongueDrive, 1.);
            c.set(k, 85.);
            let mut t = Tongue::default();
            for _ in 0..1000 {
                t.step(0.00025, &c, &Boundary::default());
            }
            let r = t.offset(0, 2);
            let b = t.offset(4, 2);
            let tip = t.offset(8, 2);
            println!(
                "{k:?} rest {:.2} mL volume {:.4} min J {:.3} root {r:.2?}, body {b:.2?} tip {tip:.2?}",
                t.rest_ml, t.volume_ratio, t.min_j
            );
            assert!((t.volume_ratio - 1.).abs() < 0.05 && t.min_j > 0.55);
            match k {
                TongueDrive => assert!(b.len() < 1.0e-6),
                GGP => assert!(r.0 > 1.),
                GGM => assert!(b.1 < -1.),
                GGA => assert!(tip.1 < -1.),
                Hyo => assert!(b.1 < -1.),
                Stylo => assert!(b.0 < -1.),
                Trans => assert!(t.offset(4, 4).2 < -1.),
                Vert => assert!(b.1 < -1.),
                SL | IL => assert!(tip.0 < -1.),
                _ => unreachable!(),
            }
        }
    }
}
