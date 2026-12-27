//! Pressure-driven flow through a soft, tapered slit. The two masses
//! represent the upstream and downstream edges of the same constriction.
//! Adapted from Elie & Laprie, JASA (2017), doi:10.1121/1.5012688.
//! A passive constriction fed by the moving field replaces an imposed jet.
//! Geometry and displacements in mm, volume flow in mL/s and pressure in Pa.
//! Spring constants in N/m = mN/mm, force in mN, mass in kg.
//! The tongue mass and unloaded 25 Hz mode give k ≈ 6.42 N/m per edge.
//! The lip dimensions and mass are a separate working hypothesis. Neither
//! parameter set is a measurement of the person whose airway was scanned.
use super::{MovingField, RHO};
use crate::{
    HEADER,
    controls::{Controls, Key::*},
    tongue::{self, NX, NZ},
    tract::{SECTIONS, Shape},
};
use chimera::math::{PI, smoothstep, sqrt};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Site {
    #[default]
    Disabled,
    Lip,
    Tongue,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Trill {
    pub site: Site,
    pub rest: f64,
    pub stiffness: f64,
    pub mass: f64,
    pub drag: f64,
    pub width: f64,
    pub length: f64,
    pub h: [f64; 2],
    pub v: [f64; 2],
    pub flow: f64,
    // The acoustic solve advances the edges after measuring flow. The
    // next velocity update needs the slit that actually carried that flow.
    pub(super) jet_gap: f64,
    pub(super) jet_coverage: f64,
    pub(super) jet_share: f64,
    pub drop: f64,
    pub force: [f64; 2],
    pub limit: f64,
    pub sweep: f64,
    pub(super) mobility: f64,
}
impl Trill {
    fn new(site: Site, rest: f64, k: f64, m: f64, d: f64) -> Self {
        let (width, length, mass, spring) = if site == Site::Tongue {
            (10.5, 4.4, 0.00026, 6.42)
        } else {
            (16., 7.2, 0.00058, 9.6)
        };
        let stiffness = spring * k;
        let mass = mass * m;
        Self {
            site,
            rest,
            stiffness,
            mass,
            drag: 2. * d * sqrt(stiffness * mass),
            width,
            length,
            h: [rest; 2],
            limit: 12.,
            ..Self::default()
        }
    }
    pub fn gap(&self) -> f64 {
        self.h[0].min(self.h[1]).max(0.).min(self.limit)
    }
    // When the two faces separate by the length of the slit the broad
    // airway already resolves the opening. Taper the added pressure jump
    // over the last half length, not by switching solvers at a given time.
    pub fn coverage(&self) -> f64 {
        if self.site == Site::Disabled {
            return 0.;
        }
        1. - smoothstep(self.length * 0.5, self.length, self.h[0].min(self.h[1]))
    }
    pub fn area(&self) -> f64 {
        let bulk = self.limit * self.width;
        let narrow = self.gap() * self.width;
        narrow + (bulk - narrow) * (1. - self.coverage())
    }
    pub fn station(&self) -> Option<usize> {
        match self.site {
            Site::Lip => Some(31),
            Site::Tongue => Some(27),
            Site::Disabled => None,
        }
    }
    /// Project the extra soft surface into the ordinary pose stream, so the
    /// lip ellipse, sagittal view and 3D tongue use the same aperture as
    /// the acoustic solve. This adds the unresolved local contact to the
    /// coarse tongue cage for display. It does not change its elastic rest state.
    pub(crate) fn overlay(&self, shape: &Shape, round: f64, out: &mut [f32]) {
        let Some(j) = self.station() else { return };
        let cover = self.coverage();
        if cover == 0. {
            return;
        }
        let at = HEADER + 7 * j;
        out[at] = self.area() as f32;
        if self.site == Site::Lip {
            // The lip viewer uses an ellipse, the slit uses a rectangle.
            let span = 4. * self.width / (PI * (1. - round).max(0.2));
            out[at + 2] = (cover * span + (1. - cover) * shape.width[j]) as f32;
            return;
        }
        // Station 27 lies near the two most anterior dorsal rows. Lift those
        // rows along the same local normal used for contact with the palate.
        // The side margins brace the tip, leaving a central air passage.
        let tissue = HEADER + SECTIONS * 7;
        let n = shape.normal[j];
        let w = (shape.width[j] / NZ as f64).max(0.1);
        for i in (NX - 3)..NX {
            let weight = 1. - smoothstep(1., 3., (shape.stations[i] - j as f64).abs());
            if weight <= 0. {
                continue;
            }
            for k in 0..NZ {
                let high = shape.area[j] * shape.opening[j][k] / w;
                let x = (k as f64 - 2.).abs() * w;
                let slit = ((self.width + w) * 0.5 - x).clamp(0., w) / w;
                let rise = (high - self.gap() * slit).clamp(0., 7.) * cover * weight;
                let idx = tissue + tongue::dorsal(i, k) * 3;
                for (d, v) in n.array().into_iter().enumerate() {
                    out[idx + d] += (v * rise) as f32;
                }
            }
        }
    }
    pub(super) fn configure(&mut self, c: &Controls, shape: &Shape) {
        let site = match c[TrillSite] as u32 {
            1 => Site::Lip,
            2 => Site::Tongue,
            _ => Site::Disabled,
        };
        if site == Site::Disabled {
            if self.site != site {
                *self = Self::default();
            }
            return;
        }
        let mut next = Self::new(
            site,
            c[TrillGap],
            c.fraction(TrillStiffness),
            c.fraction(TrillMass),
            c.fraction(TrillDamping),
        );
        // This short, unresolved channel lies inside the coarser MRI chamber.
        // It can occlude a residual passage. It cannot open a sealed tract.
        let j = next.station().unwrap();
        next.limit = shape.area[j] / next.width;
        next.jet_share = if site == Site::Lip {
            c.fraction(LipJet)
        } else {
            0.
        };
        if site == self.site {
            self.jet_share = next.jet_share;
            self.stiffness = next.stiffness;
            self.rest = next.rest;
            self.mass = next.mass;
            self.drag = next.drag;
            self.limit = next.limit;
        } else {
            *self = next;
        }
    }
    // Solve q + Y Δp(q) = q_free. Compute the normal load along the
    // attached part of the jet using the same q and pressure difference.
    pub(super) fn solve(&mut self, free: f64, y: f64, dt: f64) -> f64 {
        let f = self.coverage();
        self.jet_gap = self.gap();
        self.jet_coverage = f;
        if f == 0. {
            self.force = [0.; 2];
            self.drop = 0.;
            self.flow = free;
        } else {
            let reverse = free < 0.;
            let j = usize::from(reverse);
            let w = self.width;
            let dx = self.length / 3.;
            let a = self.h[j].max(0.).min(self.limit);
            let b = self.h[1 - j].max(0.).min(self.limit);
            let u = a.max(0.001);
            let v = b.max(0.001);
            // Separate when height grows to 1.2 times the minimum.
            let s = (1.2 * u).min(v);
            let fraction = if v > 1.2 * u { 0.2 * u / (v - u) } else { 1. };
            let mu = 1.86e-5;
            let visc = 12. * mu * 1000. * dx / w;
            let start = 4. + u;
            // Exact integral of dh / h^3 on each linear taper.
            let loss = |x: f64, z: f64| visc * (x + z) / (2. * x * x * z * z);
            let r0 = loss(start, u);
            let r1 = fraction * loss(u, s);
            let r = r0 + r1;
            let k = 0.5 * RHO / ((w * s) * (w * s));
            let bb = 1. + f * y * r;
            let q = if a.min(b) > 0. {
                2. * free.abs() / (bb + sqrt(bb * bb + 4. * f * y * k * free.abs()))
            } else {
                0.
            };
            // For a partial release, only the part of the section occupied by
            // the edges exerts a load. For contact use the Lagrange multiplier
            // that makes current vanish, rather than dividing by a tiny gap.
            let dp = if a.min(b) > 0. {
                f * q * (r + k * q)
            } else {
                free.abs() / y
            };
            let jet = 0.5 * RHO * q * q / (w * w);
            let mut load = [0.; 2];
            // Two-point Gauss-Legendre integration over each attached part.
            for x in [0.21132486540518713, 0.7886751345948129] {
                let h = start + (u - start) * x;
                let p = dp - f * (jet / (h * h) + q * x * loss(start, h));
                load[0] += x * p * 0.5;
                if a > 0. {
                    let h = u + (s - u) * x;
                    let p = dp - f * (jet / (h * h) + q * (r0 + x * fraction * loss(u, h)));
                    load[0] += (1. - x * fraction) * p * (0.5 * fraction);
                    load[1] += x * fraction * p * (0.5 * fraction);
                }
            }
            for m in 0..2 {
                let index = if reverse { 1 - m } else { m };
                let p = load[m] - if reverse { dp } else { 0. };
                self.force[index] = p * w * dx * 0.001;
            }
            self.drop = if reverse { -dp } else { dp };
            self.flow = if reverse { -q } else { q };
        }
        let dx = self.length / 3.;
        let mut next = self.v;
        for i in 0..2 {
            let h = self.h[i];
            let x = h - self.rest;
            let contact = h < 0.;
            let f = self.force[i]
                - self.stiffness
                    * (x + 0.5 * (h - self.h[1 - i]) + 2.5 * h.min(0.) + 0.02 * x * x * x);
            let damping = self.drag * (if contact { 2.0 } else { 1. });
            next[i] += dt * (f - damping * self.v[i]) / self.mass;
        }
        // Net change of the three tapered fluid volumes. Each of the two
        // moving nodes carries dx of surface. Negative h compresses tissue.
        self.sweep = 0.;
        for i in 0..2 {
            let h = self.h[i];
            self.h[i] += dt * next[i];
            self.sweep += f
                * self.width
                * dx
                * 0.001
                * (self.h[i].max(0.).min(self.limit) - h.max(0.).min(self.limit))
                / dt;
        }
        self.v = next;
        self.flow
    }
}
impl MovingField {
    pub fn trill(&self) -> &Trill {
        &self.passage.trill
    }
    pub(crate) fn configure_trill(&mut self, c: &Controls, shape: &Shape) {
        let old = self.passage.trill.site;
        self.passage.trill.configure(c, shape);
        if old != self.passage.trill.site && self.passage.trill.site == Site::Lip {
            self.passage.trill.mobility = self.op.mobility;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_flow_root_is_passive_in_both_directions_even_at_contact() {
        for site in [Site::Lip, Site::Tongue] {
            for free in [-420., -15., 0., 239., 756.] {
                for y in [0.0001, 0.12, 2.0] {
                    for a in [-0.2, 0., 0.0003, 0.6, 2.8, 5., 9.] {
                        for b in [0., 0.1, 0.6, 4., 12.] {
                            let mut edge = Trill::new(site, 0.2, 1., 1., 0.06);
                            edge.h = [a, b];
                            let q = edge.solve(free, y, 1. / 96000.);
                            assert!((q + y * edge.drop - free).abs() < 1e-8);
                            assert!(q * edge.drop >= 0. && q.abs() <= free.abs() + 1e-10);
                            if a.min(b) <= 0. {
                                assert_eq!(q, 0.);
                            }
                            if a.min(b) > edge.length {
                                assert_eq!(q, free);
                            }
                        }
                    }
                }
            }
        }
    }
}
