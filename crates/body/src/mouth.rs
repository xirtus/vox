//! What the mouth is doing while it sings, for a face to follow.
use chimera_biomechanics::Voice;

/// The shape that makes the sound at one moment, measured in the simulated throat.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mouth {
    /// Seconds from the start of the recording.
    pub at: f64,
    /// Between the lips at their middle, mm. 0 when they are shut.
    pub open_mm: f64,
    /// From one corner of the opening to the other, mm. Small when the lips are round.
    pub wide_mm: f64,
    /// Narrowest place under the ridge behind the upper teeth, mm². 0 when the
    /// tip of the tongue shuts it, as for *t* and *n*.
    pub tip_mm2: f64,
    /// Narrowest place under the back of the palate, mm². 0 for *k* and *g*.
    pub back_mm2: f64,
    /// 1 from the breath before the first sound until the last has ended, 0
    /// while the singer is at rest and a face may close its mouth.
    pub busy: f64,
}

impl Mouth {
    pub const COLUMNS: &str = "at,open_mm,wide_mm,tip_mm2,back_mm2,busy";

    pub fn of(voice: &Voice, at: f64, busy: f64) -> Self {
        let s = &voice.shape;
        // Sections run from the vocal folds (0) to the lips (31).
        let narrowest = |r: std::ops::Range<usize>| s.area[r].iter().fold(f64::MAX, |m, a| m.min(a.max(0.)));
        Self {
            at,
            open_mm: s.lip_slot.gap[s.lip_slot.gap.len() / 2],
            wide_mm: s.lip_slot.width,
            tip_mm2: narrowest(25..29),
            back_mm2: narrowest(15..23),
            busy,
        }
    }

    pub fn row(&self) -> String {
        format!("{:.4},{:.2},{:.2},{:.1},{:.1},{:.3}", self.at, self.open_mm, self.wide_mm, self.tip_mm2, self.back_mm2, self.busy)
    }
}
