//! Observe the three contributions to the Moving 3D microphone before
//! the common soft limit. Nothing in the observer changes the airway.
use super::{Decimator, Voice, WallSound};

/// Pressure in the same monitor units and at the same instant as the
/// standard sample. A separate decimator keeps the phase of the mouth
/// measurement equal to that of the combined signal.
pub struct OutletProbe {
    mouth: Decimator,
    dc: f64,
    previous: f64,
    seconds: f64,
}

impl OutletProbe {
    /// Attach before the first sample. Keep using this probe continuously.
    pub fn new(v: &Voice) -> Self {
        assert!(v.spatial.is_some() && v.seconds == 0.);
        Self {
            mouth: Decimator::new(v.dec.factor),
            dc: 0.,
            previous: 0.,
            seconds: 0.,
        }
    }

    /// Advance one output sample. Return the ordinary audio followed by
    /// signed mouth, combined nasal, and weighted wall pressures. Add the
    /// three contributions *before* applying the monitor's tanh limiter.
    pub fn sample(&mut self, v: &mut Voice) -> [f32; 4] {
        assert!(v.spatial.is_some() && self.seconds == v.seconds);
        let mut y = [0.];
        v.render_observed(&mut y, |oral| {
            self.mouth.push(oral);
        });
        self.seconds = v.seconds;
        let raw = Voice::monitor_level(self.mouth.value, v.folds.layered);
        self.dc = raw - self.previous + v.dc_k * self.dc;
        self.previous = raw;
        [
            y[0],
            self.dc as f32,
            (v.dc - self.dc) as f32,
            (v.filtered.fraction(WallSound) * v.wall_dc) as f32,
        ]
    }
}
