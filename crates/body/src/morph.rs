//! Continuous morphable vocal-tract manifolds (`N -> infinity` physical voices).
//!
//! Interpolates smoothly across the 5 calibrated SATB+ bodies (`bass -> baritone ->
//! tenor -> alto -> soprano`) using only `FoldSize`, `TractScale`, `FoldStiffness`,
//! `FoldBulk`, `Epilarynx`, `ReturnPhase`, `GlottalChink`, and related physical
//! parameters — zero new MRI scans, zero neural weights, zero recordings.

use crate::sing::{body, Body, BODIES};
use chimera_biomechanics::controls::{Controls, Key::*, SPECS};

/// Canonical voice ordering from lowest (`0.0`) to highest (`1.0`).
pub const MORPH_ORDER: [&str; 5] = ["bass", "baritone", "tenor", "alto", "soprano"];

/// Continuous physical parameters specifying any voice on the manifold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorphSpec {
    /// Register position: `0.0 = bass`, `0.25 = baritone`, `0.50 = tenor`, `0.75 = alto`, `1.0 = soprano`.
    pub register: f64,
    /// Tract-length multiplier (`0.75` shorter/younger .. `1.25` taller/deeper).
    pub tract_scale: f64,
    /// Spectral brightness / singer's ring (`-1.0` dark/warm .. `+1.0` bright/ringing).
    pub brightness: f64,
    /// Breathiness / glottal chink adjustment (`-1.0` pressed .. `+1.0` airy).
    pub breathiness: f64,
    /// Vibrato depth in cents (`0.0..=60.0`).
    pub vibrato: f64,
}

impl Default for MorphSpec {
    fn default() -> Self {
        Self {
            register: 0.75, // alto
            tract_scale: 1.0,
            brightness: 0.0,
            breathiness: 0.0,
            vibrato: 12.0,
        }
    }
}

impl MorphSpec {
    /// Deterministic anatomical singer sampled from a single `u64` seed (e.g., an Eris NPC ID).
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        // SplitMix64 for uniform independent draws without external RNG deps.
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f64 / (1u64 << 24) as f64
        };
        Self {
            register: next(),
            tract_scale: 0.90 + 0.22 * next(),
            brightness: -0.6 + 1.2 * next(),
            breathiness: -0.4 + 0.8 * next(),
            vibrato: 6.0 + 16.0 * next(),
        }
    }

    /// Suggested comfortable MIDI anchor pitch for this voice's register.
    #[must_use]
    pub fn comfort_midi(&self) -> f64 {
        43.0 + 26.0 * self.register.clamp(0.0, 1.0)
    }
}

/// Generates interpolated physical [`Controls`] and anchor [`Body`] for `spec`.
///
/// The returned `Body` carries the nearest scanned MRI head (`woman` flag) and
/// vibrato depth; the returned `Controls` smoothly interpolate every setting across
/// the two bracketing voices and apply clamped anatomical warping.
#[must_use]
pub fn morph_controls(spec: MorphSpec) -> (Body, Controls) {
    let reg = spec.register.clamp(0.0, 1.0);
    let max_idx = MORPH_ORDER.len() - 1;
    let scaled = reg * max_idx as f64;
    let lo_idx = (scaled.floor() as usize).min(max_idx);
    let hi_idx = (lo_idx + 1).min(max_idx);
    let t = scaled - lo_idx as f64;

    let b_lo = body(MORPH_ORDER[lo_idx]).unwrap_or(&BODIES[0]);
    let b_hi = body(MORPH_ORDER[hi_idx]).unwrap_or(&BODIES[0]);
    let c_lo = b_lo.controls();
    let c_hi = b_hi.controls();

    let anchor = if t >= 0.5 { b_hi } else { b_lo };
    let mut out = anchor.controls();

    // Smoothly blend every physical setting defined on either bracketing voice.
    for (idx, sp) in SPECS.iter().enumerate() {
        let a = c_lo.values()[idx];
        let b = c_hi.values()[idx];
        let v = a + t * (b - a);
        // Keep discrete head-scan selector snapped to the chosen anchor MRI head.
        if sp.key.eq_ignore_ascii_case("Scan")
            || sp.key.eq_ignore_ascii_case("FoldLayers")
            || sp.key.eq_ignore_ascii_case("NeckContact")
            || sp.key.eq_ignore_ascii_case("Cycle")
        {
            continue;
        }
        out.set_index(idx, v);
    }

    // Apply bounded anatomical modifiers.
    let ts = spec.tract_scale.clamp(0.75, 1.25);
    out.set(TractScale, (out[TractScale] * ts).clamp(65.0, 140.0));

    let bright = spec.brightness.clamp(-1.0, 1.0);
    out.set(Epilarynx, (out[Epilarynx] + 14.0 * bright).clamp(5.0, 75.0));
    out.set(ReturnPhase, (out[ReturnPhase] - 18.0 * bright).clamp(5.0, 95.0));
    out.set(TractDamping, (out[TractDamping] - 3.5 * bright).clamp(4.0, 35.0));

    let breathy = spec.breathiness.clamp(-1.0, 1.0);
    out.set(GlottalChink, (out[GlottalChink] + 6.0 * breathy).clamp(2.0, 30.0));
    out.set(FoldDamping, (out[FoldDamping] + 3.0 * breathy).clamp(0.0, 20.0));

    let vib = if spec.vibrato.is_finite() { spec.vibrato.clamp(0.0, 80.0) } else { anchor.vibrato };
    (Body { vibrato: vib, ..*anchor }, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morph_endpoints_match_bass_and_soprano_physics() {
        let (b0, c0) = morph_controls(MorphSpec { register: 0.0, ..Default::default() });
        let (b1, c1) = morph_controls(MorphSpec { register: 1.0, ..Default::default() });
        assert_eq!(b0.name, "bass");
        assert_eq!(b1.name, "soprano");
        assert!((c0[FoldSize] - body("bass").unwrap().controls()[FoldSize]).abs() < 1e-9);
        assert!((c1[FoldSize] - body("soprano").unwrap().controls()[FoldSize]).abs() < 1e-9);

        let (_, cmid) = morph_controls(MorphSpec { register: 0.5, ..Default::default() });
        assert!((cmid[FoldSize] - body("tenor").unwrap().controls()[FoldSize]).abs() < 1e-9);
    }

    #[test]
    fn morph_from_seed_is_deterministic_and_bounded() {
        let s1 = MorphSpec::from_seed(12345);
        let s2 = MorphSpec::from_seed(12345);
        let s3 = MorphSpec::from_seed(99999);
        assert_eq!(s1, s2);
        assert_ne!(s1.register, s3.register);
        for seed in 0..100 {
            let sp = MorphSpec::from_seed(seed);
            let (_, c) = morph_controls(sp);
            assert!(c[FoldSize] >= 9.0 && c[FoldSize] <= 23.0);
            assert!(c[TractScale] >= 65.0 && c[TractScale] <= 140.0);
            assert!(c[GlottalChink] >= 2.0 && c[GlottalChink] <= 30.0);
        }
    }

    #[test]
    fn morph_propagates_requested_vibrato() {
        let (b_flat, _) = morph_controls(MorphSpec { vibrato: 0.0, ..Default::default() });
        let (b_wide, _) = morph_controls(MorphSpec { vibrato: 60.0, ..Default::default() });
        assert_eq!(b_flat.vibrato, 0.0);
        assert_eq!(b_wide.vibrato, 60.0);

        let seeded = MorphSpec::from_seed(42);
        let (b_seeded, _) = morph_controls(seeded);
        assert!((b_seeded.vibrato - seeded.vibrato).abs() < 1e-12);
    }
}
