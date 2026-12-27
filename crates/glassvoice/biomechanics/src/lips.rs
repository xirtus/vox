//! Extra mobility of the lip margins relative to the measured rest pose.
//! A compliant lower margin can make incisor contact while lateral slits
//! and the space between the visible lips are both still open. Parameters
//! are reduced-model priors, not subject-specific material measurements.
use crate::controls::{
    Controls,
    Key::{self, *},
};
use crate::muscle::active;
use crate::tongue::NZ;
use crate::tract::Shape;
use chimera::math::{PI, smoothstep};

pub const MUSCLES: [Key; 4] = [Mentalis, MarginalLower, LabiiSuperioris, AlarLift];
pub const CHANNEL: usize = 30;
pub const VIEW: usize = 8 + NZ;

// Unitless projections of the paths on upper lift, lower lift and
// inward rotation expressed as travel of the margin, all in mm.
// Length in mm, maximum stress 100 kPa times effective area in mm².
// See Gick et al., Quantal biomechanical effects in speech postures of
// the lips, Table 1, for the lower marginal/mentalis + upper lift synergy.
const PATHS: [([f64; 3], f64, f64); 4] = [
    ([0., 0.94, -0.24], 23., 16.),
    ([0., 0.41, 0.89], 34., 14.),
    ([0.93, 0., 0.], 31., 13.),
    ([0.76, 0., 0.], 38., 9.),
];

#[derive(Clone, Copy, Debug, Default)]
pub struct Channel {
    pub gap: [f64; NZ],
    pub area: f64,       // mm² at narrowest point
    pub deflection: f64, // incisor approach in mm
    pub reaction: f64,   // normal contact force in N
    pub width: f64,
}
impl Channel {
    pub(crate) fn intersect(q: [f64; 3], area: f64, width: f64, shares: [f64; NZ]) -> Self {
        let [upper, lower, tuck] = q;
        // The incisor, unlike the vermilion, cannot be lifted by raising
        // the upper lip. The upper margin only frees a little of the slot.
        let deflection = 0.69 * lower + 0.85 * tuck - 0.07 * upper;
        let mut slot = Self {
            deflection,
            width,
            ..Self::default()
        };
        let strip = width / NZ as f64;
        for (j, (fraction, shape)) in shares
            .into_iter()
            .zip([0.18, 0.73, 1., 0.73, 0.18])
            .enumerate()
        {
            let gap = area * fraction / strip - deflection * shape;
            slot.reaction += 0.95 * shape * (-gap).max(0.) / NZ as f64;
            slot.gap[j] = gap.max(0.);
            slot.area += slot.gap[j] * strip;
        }
        slot
    }
}

#[derive(Clone, Debug, Default)]
pub struct Margins {
    pub q: [f64; 3],
    v: [f64; 3],
    pub forces: [f64; 4],
    pub lengths: [f64; 4],
}
impl Margins {
    pub fn step(&mut self, c: &Controls, h: f64, shape: &Shape, pressure: f64) {
        // Reuse the most recent channel before margin motion. This includes
        // loading by the jaw, orbicularis and moving tongue. Recompute contact
        // after each small step so the margin does not feel a delayed spring.
        let span = shape.lip_slot.width.max(1.);
        let channel = |q| Channel::intersect(q, shape.before_margin, span, shape.lateral[CHANNEL]);
        let muscle = c[MouthDrive] > 0.;
        let position = [c[UpperLift], c[LowerLift], c[LowerTuck]];
        let load = channel(self.q);
        let mut drive = [0.; 3];
        for (k, (direction, len, csa)) in PATHS.into_iter().enumerate() {
            let dot = |x: [f64; 3]| direction[0] * x[0] + direction[1] * x[1] + direction[2] * x[2];
            self.lengths[k] = len - dot(self.q);
            self.forces[k] = if muscle {
                0.1 * csa
                    * c.fraction(MUSCLES[k])
                    * active(self.lengths[k] / len, -dot(self.v) / len)
            } else {
                0.
            };
            for (d, v) in drive.iter_mut().zip(direction) {
                *d += v * self.forces[k]
            }
        }
        // Deformation about the common lip mode already loaded by oral
        // pressure. Only the newly exposed margin receives additional load.
        let pressure_n =
            pressure.clamp(-2000., 2000.) * 0.000044 * smoothstep(0., 2., load.deflection);
        let reaction = load.reaction + pressure_n;
        let coupling = [0.07, -0.69, -0.85];
        for i in 0..3 {
            let mass = [0.007, 0.008, 0.004][i]; // kg
            let k = [0.098, 0.086, 0.076][i]; // N/mm
            let b = 1.88 * chimera::math::sqrt(mass * k / 1000.);
            let force = if muscle { drive[i] } else { k * position[i] };
            let net = force - k * self.q[i] + coupling[i] * reaction - b * self.v[i];
            self.v[i] += h * 1000. * net / mass;
            self.q[i] += h * self.v[i];
            let bound = self.q[i].clamp(-2., [12., 12., 7.][i]);
            if bound != self.q[i] {
                self.q[i] = bound;
                self.v[i] = 0.;
            }
        }
    }

    pub fn monitor(&self, slot: Channel, out: &mut [f32]) {
        out[..3].copy_from_slice(&self.q.map(|x| x as f32));
        out[3..8].copy_from_slice(
            &[
                slot.area,
                slot.reaction,
                slot.deflection,
                slot.width,
                slot.gap[2],
            ]
            .map(|x| x as f32),
        );
        out[8..VIEW].copy_from_slice(&slot.gap.map(|x| x as f32));
    }
}

// Far-field contribution of fluctuating load on an exposed edge.
// For an on-axis compact dipole p = dF/dt /(4π c r). In the monopole
// acceleration units returned by Airway this is d(F/(ρc))/dt. Use a
// fraction of the jet momentum flux ρ U²/A. The broadband fluctuations
// and their convective time scale are a stochastic closure, not CFD.
#[derive(Default)]
pub(crate) struct Edge {
    random: chimera::math::Rng,
    state: [f64; 2],
    target: f64,
    scale: f64,
    g: f64,
    gain: f64,
    old: f64,
}
impl Edge {
    pub fn update(&mut self, s: Channel, exit: f64, flow: f64, fs: f64) {
        use chimera::math::{sqrt, tan};
        use chimera::physics::{C_SOUND, NU, RE_CRIT};
        self.target = 0.;
        let a = s.area * 0.01; // mm² to cm²
        if a < 0.002 || exit <= 0. || s.deflection <= 0. || flow <= 0. {
            return;
        }
        // An exposed lip edge has an open route out of the mouth.
        let closer = smoothstep(0., 1., exit / s.area)
            * smoothstep(0., 2.6, s.deflection)
            * (1. - smoothstep(0.18, 0.55, a));
        let speed = (flow / a).min(C_SOUND * 0.19);
        let re = speed * 2. * sqrt(a / PI) / NU;
        let turbulent = smoothstep(RE_CRIT, 2.3 * RE_CRIT, re);
        // Hydraulic mean slit height, weighted by open area. Avoid
        // counting solid contact as width available for the emerging jet.
        let height =
            0.1 * s.gap.iter().map(|x| x * x).sum::<f64>() / s.gap.iter().sum::<f64>().max(0.01);
        // A damped force fluctuation around the convective frequency.
        // The dipole pressure is a time derivative, with a broad maximum
        // here. Neither an F0 nor a consonant label enters the model.
        const Q: f64 = 1.55;
        let corner = (0.17 * speed / height.max(0.023)).clamp(1500., 16000.);
        let g = tan(PI * corner / fs);
        self.g = g;
        self.gain = 1. / (1. + g * (g + 1. / Q));
        // Trapezoidal integration gives each force-filter state variance
        // g*Q at fixed frequency for white input of variance one.
        let norm = 1. / sqrt(g * Q * (1. - g * g * self.gain));
        self.target = 0.022 * closer * turbulent * speed * speed * a / C_SOUND * norm;
    }
    #[inline]
    pub fn sample(&mut self, fs: f64) -> f64 {
        if self.target == 0. && self.scale < 1e-11 {
            self.state = [0.; 2];
            self.old = 0.;
            self.scale = 0.;
            return 0.;
        }
        self.scale += (self.target - self.scale) * (960. / fs);
        let rate = self.gain
            * (self.state[0] + self.g * (1.7320508 * self.random.bipolar() - self.state[1]));
        let load = self.state[1] + self.g * rate;
        self.state = [2. * rate - self.state[0], 2. * load - self.state[1]];
        let now = load * self.scale;
        let out = (now - self.old) * fs;
        self.old = now;
        out
    }
}

/// Radiation from the lip / incisor margin in Moving 3D. The last two
/// stations share a radiating port. Use its signed flow after the outlet
/// solve, never the unconstrained current in an interior velocity mode.
#[derive(Default)]
pub(crate) struct OutletEdge {
    source: Edge,
    gain: f64,
    flow: f64,
    ticks: usize,
}

impl OutletEdge {
    pub fn update(&mut self, shape: &Shape, fs: f64, gain: f64) {
        // Average over the preceding mechanical step. Sampling one
        // instant at 500 Hz would alias the glottal pulses into the jet.
        let mean = self.flow / self.ticks.max(1) as f64;
        self.flow = 0.;
        self.ticks = 0;
        self.gain = gain;
        self.source.update(
            shape.lip_slot,
            shape.area[crate::tract::SECTIONS - 1],
            if gain > 0. { mean } else { 0. },
            fs,
        );
    }

    #[inline]
    pub fn pressure(&mut self, flow: f64, fs: f64) -> f64 {
        self.flow += flow;
        self.ticks += 1;
        // A compact far-field dipole, separate from the fluctuating
        // pressure inside the tract. No new flow or pressure boundary.
        self.gain * self.source.sample(fs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edge_requires_outward_flow_a_gap_and_an_exit() {
        let open = Channel {
            gap: [0.5, 0., 0., 0., 0.5],
            width: 30.,
            area: 6.,
            deflection: 4.,
            ..Channel::default()
        };
        let mut jet = Edge::default();
        for (d, exit, flow) in [
            (open, 70., 0.),
            (open, 70., -188.),
            (open, 0., 188.),
            (Channel { area: 0., ..open }, 70., 188.),
            (
                Channel {
                    deflection: 0.,
                    ..open
                },
                70.,
                188.,
            ),
        ] {
            jet.update(d, exit, flow, 96000.);
            assert_eq!(jet.sample(96000.), 0.);
        }
        jet.update(open, 70., 188., 96000.);
        assert!((0..128).any(|_| jet.sample(96000.).abs() > 0.));
        jet.update(open, 70., 0., 96000.);
        for _ in 0..4800 {
            jet.sample(96000.);
        }
        assert_eq!(jet.sample(96000.), 0.);
    }
}
