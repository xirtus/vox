//! Between consecutive tissue solves the ports and interior acoustic
//! operators move too. A discontinuous coefficient applied to existing
//! flow causes a pressure impulse at every 500 Hz control update.
use super::{Matrix, N, Vector, mul};

#[derive(Clone, Default)]
pub(super) struct Coupling {
    pub(super) momentum: Matrix,
    pub(super) compression: Matrix,
    pub(super) inlet: Vector,
    pub(super) outlet: Vector,
    pub(super) nose: Vector,
    pub(super) excite: Vector,
    pub(super) wake: Vector,
    pub(super) nasal: Vector,
    pub(super) radiate: Vector,
    pub(super) mean_mode: Vector,
    pub(super) compliance: f64,
    pub(super) mobility: f64,
    pub(super) admittance: f64,
    pub(super) gain: f64,
    pub(super) bands: super::lining::Operator,
}

impl Coupling {
    pub(super) fn rotate(&mut self, r: &Matrix) {
        self.bands.rotate(r);
        for x in [
            &mut self.inlet,
            &mut self.outlet,
            &mut self.nose,
            &mut self.excite,
            &mut self.wake,
            &mut self.nasal,
            &mut self.radiate,
            &mut self.mean_mode,
        ] {
            *x = mul(r, x);
        }
        for a in [&mut self.momentum, &mut self.compression] {
            // R A R^T. Unlike the original quadrature these are not symmetric.
            let right: Matrix = std::array::from_fn(|k| mul(a, &r[k]));
            for (i, row) in a.iter_mut().enumerate() {
                *row = mul(&right, &r[i]);
            }
        }
    }

    #[inline]
    fn apply(&mut self, other: &Self, f: impl Fn(f64, f64) -> f64) {
        for (x, y) in [
            (&mut self.momentum, &other.momentum),
            (&mut self.compression, &other.compression),
        ] {
            for i in 0..N {
                for j in 0..N {
                    x[i][j] = f(x[i][j], y[i][j]);
                }
            }
        }
        for (x, y) in [
            (&mut self.inlet, &other.inlet),
            (&mut self.outlet, &other.outlet),
            (&mut self.nose, &other.nose),
            (&mut self.excite, &other.excite),
            (&mut self.wake, &other.wake),
            (&mut self.nasal, &other.nasal),
            (&mut self.radiate, &other.radiate),
            (&mut self.mean_mode, &other.mean_mode),
        ] {
            for i in 0..N {
                x[i] = f(x[i], y[i]);
            }
        }
        self.compliance = f(self.compliance, other.compliance);
        self.mobility = f(self.mobility, other.mobility);
        self.admittance = f(self.admittance, other.admittance);
        self.gain = f(self.gain, other.gain);
        self.bands.apply(&other.bands, &f);
    }
}

#[derive(Default)]
pub(super) struct Ramp {
    from: Coupling,
    change: Coupling,
    left: usize,
    stride: usize,
    advance: usize,
}

impl Ramp {
    pub(super) fn prepare(&mut self, from: &Coupling) {
        self.from.clone_from(from);
    }
    pub(super) fn rotate(&mut self, r: &Matrix) {
        self.from.rotate(r);
    }
    pub(super) fn finish(&mut self, goal: &Coupling, count: usize) {
        // At least 24 kHz, even with nonstandard device clocks. A full
        // matrix update every acoustic substep substantially increases
        // memory traffic without improving the retained bandwidth.
        self.stride = (count / 48).max(1);
        self.advance = self.stride - 1;
        if self.from.bands.active != goal.bands.active {
            self.from.bands.clone_from(&goal.bands);
        }
        self.change.clone_from(goal);
        self.change.apply(&self.from, |end, start| {
            (end - start) * self.stride as f64 / count as f64
        });
        self.left = count;
    }
    #[inline]
    pub(super) fn step<'a>(&'a mut self, goal: &'a Coupling, react: &mut f64) -> &'a Coupling {
        if self.left == 0 {
            return goal;
        }
        self.left -= 1;
        if self.advance > 0 && self.left != 0 {
            self.advance -= 1;
            return &self.from;
        }
        self.advance = self.stride - 1;
        let prior = self.from.mobility;
        let now = if self.left == 0 {
            goal
        } else {
            self.from.apply(&self.change, |x, dx| x + dx);
            &self.from
        };
        if now.mobility < prior {
            *react *= now.mobility / prior;
        }
        now
    }
}
