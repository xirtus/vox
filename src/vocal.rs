//! Pure-Rust Physical Modeling Human Voice Synthesizer.
//!
//! Zero external dependencies, zero audio-thread heap allocations, 2× oversampled
//! physiological glottal excitation + coupled Kelly-Lochbaum vocal & nasal tract
//! waveguide + ZDF formant reinforcer + full IPA/ARPAbet coarticulation +
//! Synthesizer V Studio 2 expressive parameter parity + vocal channel FX strip.

use crate::dsp::{midi_to_hz, Decimator2x, PinkNoise, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::wear::{Wear, WearDomain};
use std::f64::consts::PI;

// ───────────────────────── Physical Constants
const C_AIR_CM: f64 = 34_300.0; // speed of sound in cm/s
const NS: usize = 48; // canonical vocal tract sections
const MAX_WG: usize = 128; // max oversampled waveguide sections (supports 96 kHz -> 192 kHz & 20.5 cm)
const MAX_NASAL: usize = 64; // max oversampled nasal branch sections
const MAX_VOICES: usize = 8; // polyphonic voice slots
const MAX_CHOIR_EXTRA: usize = 7; // up to 8 total choir voices (1 primary + 7 choir strands)
const PHONEME_QUEUE_CAP: usize = 32;

// ───────────────────────── Voice Archetypes (12)
/// 12 calibrated human voice archetypes spanning pop, soul, rock, crooner,
/// bass choir, anime, opera, ASMR whisper, choir ensemble, rap/chant,
/// ethereal falsetto, and hybrid chimera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VocalVoiceKind {
    SopranoPop,
    AltoSoul,
    TenorRock,
    BaritoneCrooner,
    BassChoir,
    AnimeSoprano,
    OperaDiva,
    WhisperASMR,
    ChoirEnsemble,
    RapChant,
    FalsettoEthereal,
    ChimeraHybrid,
}

impl VocalVoiceKind {
    pub const ALL: [VocalVoiceKind; 12] = [
        Self::SopranoPop,
        Self::AltoSoul,
        Self::TenorRock,
        Self::BaritoneCrooner,
        Self::BassChoir,
        Self::AnimeSoprano,
        Self::OperaDiva,
        Self::WhisperASMR,
        Self::ChoirEnsemble,
        Self::RapChant,
        Self::FalsettoEthereal,
        Self::ChimeraHybrid,
    ];

    pub const NAMES: [&'static str; 12] = [
        "Soprano Pop",
        "Alto Soul",
        "Tenor Rock",
        "Baritone Crooner",
        "Bass Choir",
        "Anime Soprano",
        "Opera Diva",
        "Whisper ASMR",
        "Choir Ensemble",
        "Rap Chant",
        "Falsetto Ethereal",
        "Chimera Hybrid",
    ];

    /// Comfortable tessitura center MIDI note for this voice archetype.
    pub const fn default_midi_note(self) -> u8 {
        match self {
            Self::SopranoPop => 72,       // C5
            Self::AltoSoul => 64,         // E4
            Self::TenorRock => 62,        // D4
            Self::BaritoneCrooner => 55,  // G3
            Self::BassChoir => 48,        // C3
            Self::AnimeSoprano => 76,     // E5
            Self::OperaDiva => 74,        // D5
            Self::WhisperASMR => 64,      // E4
            Self::ChoirEnsemble => 60,    // C4
            Self::RapChant => 57,         // A3
            Self::FalsettoEthereal => 74, // D5
            Self::ChimeraHybrid => 60,    // C4
        }
    }

    const fn spec(self) -> VoiceArchetypeSpec {
        match self {
            Self::SopranoPop => VoiceArchetypeSpec {
                tract_cm: 14.4,
                base_rd: 0.92,
                base_breath: 0.14,
                base_voicing: 0.96,
                singer_formant: 0.15,
                nasality: 0.08,
                vib_rate_hz: 5.6,
                vib_depth_cents: 28.0,
                default_mode: VocalMode::Bright,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 1.05,
            },
            Self::AltoSoul => VoiceArchetypeSpec {
                tract_cm: 15.8,
                base_rd: 0.85,
                base_breath: 0.18,
                base_voicing: 0.95,
                singer_formant: 0.20,
                nasality: 0.10,
                vib_rate_hz: 5.2,
                vib_depth_cents: 36.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 1.02,
            },
            Self::TenorRock => VoiceArchetypeSpec {
                tract_cm: 16.9,
                base_rd: 0.62,
                base_breath: 0.10,
                base_voicing: 0.98,
                singer_formant: 0.42,
                nasality: 0.08,
                vib_rate_hz: 5.9,
                vib_depth_cents: 30.0,
                default_mode: VocalMode::Power,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 0.96,
            },
            Self::BaritoneCrooner => VoiceArchetypeSpec {
                tract_cm: 18.2,
                base_rd: 1.05,
                base_breath: 0.20,
                base_voicing: 0.94,
                singer_formant: 0.18,
                nasality: 0.10,
                vib_rate_hz: 5.0,
                vib_depth_cents: 32.0,
                default_mode: VocalMode::Soft,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 4.50,
            },
            Self::BassChoir => VoiceArchetypeSpec {
                tract_cm: 19.8,
                base_rd: 0.96,
                base_breath: 0.12,
                base_voicing: 0.97,
                singer_formant: 0.30,
                nasality: 0.12,
                vib_rate_hz: 4.8,
                vib_depth_cents: 24.0,
                default_mode: VocalMode::Dark,
                default_choir: 3,
                rap_default: 0.0,
                gain_trim: 2.35,
            },
            Self::AnimeSoprano => VoiceArchetypeSpec {
                tract_cm: 13.8,
                base_rd: 0.88,
                base_breath: 0.16,
                base_voicing: 0.96,
                singer_formant: 0.12,
                nasality: 0.16,
                vib_rate_hz: 6.2,
                vib_depth_cents: 22.0,
                default_mode: VocalMode::Bright,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 1.32,
            },
            Self::OperaDiva => VoiceArchetypeSpec {
                tract_cm: 15.0,
                base_rd: 0.68,
                base_breath: 0.06,
                base_voicing: 0.99,
                singer_formant: 0.92,
                nasality: 0.05,
                vib_rate_hz: 6.0,
                vib_depth_cents: 58.0,
                default_mode: VocalMode::Opera,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 0.50,
            },
            Self::WhisperASMR => VoiceArchetypeSpec {
                tract_cm: 15.6,
                base_rd: 2.30,
                base_breath: 0.88,
                base_voicing: 0.16,
                singer_formant: 0.0,
                nasality: 0.06,
                vib_rate_hz: 4.5,
                vib_depth_cents: 8.0,
                default_mode: VocalMode::Airy,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 1.35,
            },
            Self::ChoirEnsemble => VoiceArchetypeSpec {
                tract_cm: 16.8,
                base_rd: 1.12,
                base_breath: 0.18,
                base_voicing: 0.95,
                singer_formant: 0.25,
                nasality: 0.10,
                vib_rate_hz: 5.3,
                vib_depth_cents: 26.0,
                default_mode: VocalMode::Natural,
                default_choir: 6,
                rap_default: 0.0,
                gain_trim: 1.45,
            },
            Self::RapChant => VoiceArchetypeSpec {
                tract_cm: 17.4,
                base_rd: 0.76,
                base_breath: 0.14,
                base_voicing: 0.94,
                singer_formant: 0.15,
                nasality: 0.12,
                vib_rate_hz: 4.5,
                vib_depth_cents: 6.0,
                default_mode: VocalMode::Power,
                default_choir: 1,
                rap_default: 0.85,
                gain_trim: 1.35,
            },
            Self::FalsettoEthereal => VoiceArchetypeSpec {
                tract_cm: 15.2,
                base_rd: 2.05,
                base_breath: 0.42,
                base_voicing: 0.82,
                singer_formant: 0.05,
                nasality: 0.08,
                vib_rate_hz: 5.5,
                vib_depth_cents: 32.0,
                default_mode: VocalMode::Airy,
                default_choir: 2,
                rap_default: 0.0,
                gain_trim: 0.80,
            },
            Self::ChimeraHybrid => VoiceArchetypeSpec {
                tract_cm: 16.5,
                base_rd: 0.82,
                base_breath: 0.22,
                base_voicing: 0.93,
                singer_formant: 0.50,
                nasality: 0.14,
                vib_rate_hz: 5.7,
                vib_depth_cents: 34.0,
                default_mode: VocalMode::Natural,
                default_choir: 2,
                rap_default: 0.0,
                gain_trim: 1.55,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct VoiceArchetypeSpec {
    tract_cm: f64,
    base_rd: f64,
    base_breath: f64,
    base_voicing: f64,
    singer_formant: f64,
    nasality: f64,
    vib_rate_hz: f64,
    vib_depth_cents: f64,
    default_mode: VocalMode,
    default_choir: usize,
    rap_default: f64,
    gain_trim: f64,
}

// ───────────────────────── Vocal Modes (8 SynthV 2 Modes)
/// 8 Synthesizer V Studio 2 Vocal Modes with independent pitch, timbre, and
/// pronunciation blend weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VocalMode {
    Natural,
    Power,
    Soft,
    Bright,
    Airy,
    Dark,
    Opera,
    Growl,
}

impl VocalMode {
    pub const ALL: [VocalMode; 8] = [
        Self::Natural,
        Self::Power,
        Self::Soft,
        Self::Bright,
        Self::Airy,
        Self::Dark,
        Self::Opera,
        Self::Growl,
    ];

    pub const fn to_norm(self) -> f64 {
        match self {
            Self::Natural => 0.0 / 7.0,
            Self::Power => 1.0 / 7.0,
            Self::Soft => 2.0 / 7.0,
            Self::Bright => 3.0 / 7.0,
            Self::Airy => 4.0 / 7.0,
            Self::Dark => 5.0 / 7.0,
            Self::Opera => 6.0 / 7.0,
            Self::Growl => 7.0 / 7.0,
        }
    }

    pub fn from_norm(v: f64) -> Self {
        let idx = ((v.clamp(0.0, 1.0) * 7.0).round() as usize).min(7);
        Self::ALL[idx]
    }

    const fn profile(self) -> ModeProfile {
        match self {
            Self::Natural => ModeProfile {
                rd_delta: 0.0,
                breath_delta: 0.0,
                tilt_delta: 0.0,
                singer_formant_delta: 0.0,
                growl: 0.0,
                vib_scale: 1.0,
                overshoot: 0.25,
                consonant_scale: 1.0,
                mouth_delta: 0.0,
            },
            Self::Power => ModeProfile {
                rd_delta: -0.45,
                breath_delta: -0.08,
                tilt_delta: 0.28,
                singer_formant_delta: 0.45,
                growl: 0.12,
                vib_scale: 1.15,
                overshoot: 0.40,
                consonant_scale: 1.30,
                mouth_delta: 0.22,
            },
            Self::Soft => ModeProfile {
                rd_delta: 0.55,
                breath_delta: 0.18,
                tilt_delta: -0.25,
                singer_formant_delta: -0.20,
                growl: 0.0,
                vib_scale: 0.80,
                overshoot: 0.15,
                consonant_scale: 0.72,
                mouth_delta: -0.15,
            },
            Self::Bright => ModeProfile {
                rd_delta: -0.18,
                breath_delta: 0.04,
                tilt_delta: 0.45,
                singer_formant_delta: 0.22,
                growl: 0.0,
                vib_scale: 1.05,
                overshoot: 0.28,
                consonant_scale: 1.25,
                mouth_delta: 0.18,
            },
            Self::Airy => ModeProfile {
                rd_delta: 0.90,
                breath_delta: 0.42,
                tilt_delta: 0.10,
                singer_formant_delta: -0.25,
                growl: 0.0,
                vib_scale: 0.75,
                overshoot: 0.12,
                consonant_scale: 0.85,
                mouth_delta: -0.05,
            },
            Self::Dark => ModeProfile {
                rd_delta: 0.15,
                breath_delta: -0.05,
                tilt_delta: -0.48,
                singer_formant_delta: -0.10,
                growl: 0.0,
                vib_scale: 0.95,
                overshoot: 0.20,
                consonant_scale: 0.82,
                mouth_delta: -0.22,
            },
            Self::Opera => ModeProfile {
                rd_delta: -0.32,
                breath_delta: -0.10,
                tilt_delta: 0.18,
                singer_formant_delta: 0.85,
                growl: 0.0,
                vib_scale: 1.65,
                overshoot: 0.35,
                consonant_scale: 1.15,
                mouth_delta: 0.28,
            },
            Self::Growl => ModeProfile {
                rd_delta: -0.52,
                breath_delta: 0.16,
                tilt_delta: 0.32,
                singer_formant_delta: 0.35,
                growl: 0.85,
                vib_scale: 0.90,
                overshoot: 0.45,
                consonant_scale: 1.35,
                mouth_delta: 0.15,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct ModeProfile {
    rd_delta: f64,
    breath_delta: f64,
    tilt_delta: f64,
    singer_formant_delta: f64,
    growl: f64,
    vib_scale: f64,
    overshoot: f64,
    consonant_scale: f64,
    mouth_delta: f64,
}

// ───────────────────────── IPA / ARPAbet Phonemes (33)
/// Full IPA/ARPAbet phoneme set: 12 vowels, 3 nasals, 4 liquids/glides,
/// 7 fricatives, 6 plosives, and breath intake (`BR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phoneme {
    // 12 Core Vowels
    AA, // /ɑ/ "ah"
    AE, // /æ/ "cat"
    AH, // /ʌ/ "but"
    AO, // /ɔ/ "caught"
    EH, // /ɛ/ "bet"
    ER, // /ɝ/ "bird"
    EY, // /eɪ/ "bay"
    IH, // /ɪ/ "bit"
    IY, // /i/ "ee"
    OW, // /oʊ/ "boat"
    UH, // /ʊ/ "book"
    UW, // /u/ "oo"
    // 3 Nasals
    M,
    N,
    NG,
    // 4 Liquids / Glides
    L,
    R,
    W,
    Y,
    // 7 Fricatives
    S,
    SH,
    F,
    TH,
    H,
    Z,
    V,
    // 6 Plosives
    P,
    T,
    K,
    B,
    D,
    G,
    // Breath intake
    BR,
}

/// Place of articulation for Lindblom (1963) / Sussman (1991) locus equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceOfArticulation {
    Bilabial,
    Alveolar,
    Velar,
}

impl Phoneme {
    pub const ALL: [Phoneme; 33] = [
        Self::AA, Self::AE, Self::AH, Self::AO, Self::EH, Self::ER, Self::EY, Self::IH,
        Self::IY, Self::OW, Self::UH, Self::UW,
        Self::M, Self::N, Self::NG,
        Self::L, Self::R, Self::W, Self::Y,
        Self::S, Self::SH, Self::F, Self::TH, Self::H, Self::Z, Self::V,
        Self::P, Self::T, Self::K, Self::B, Self::D, Self::G,
        Self::BR,
    ];

    pub fn from_norm(v: f64) -> Self {
        let idx = ((v.clamp(0.0, 1.0) * (Self::ALL.len() - 1) as f64).round() as usize)
            .min(Self::ALL.len() - 1);
        Self::ALL[idx]
    }

    pub const fn to_norm(self) -> f64 {
        let idx = self as usize;
        idx as f64 / (Self::ALL.len() - 1) as f64
    }

    /// True if this phoneme is one of the 12 core vowels.
    pub const fn is_vowel(self) -> bool {
        matches!(
            self,
            Self::AA | Self::AE | Self::AH | Self::AO | Self::EH | Self::ER
                | Self::EY | Self::IH | Self::IY | Self::OW | Self::UH | Self::UW
        )
    }

    /// True if this phoneme is a rounded vowel (`/u, o, ao/`) that induces
    /// anticipatory lip-rounding on a preceding fricative (Öhman 1966).
    pub const fn is_rounded_vowel(self) -> bool {
        matches!(self, Self::UW | Self::OW | Self::AO)
    }

    /// Anticipatory lip-rounding frequency multiplier for a fricative preceding this phoneme.
    /// Lowers fricative constriction resonance by `-12%` to `-18%` before `/u, o, ao/`.
    pub const fn anticipatory_rounding_scale(self) -> f64 {
        match self {
            Self::UW => 0.82, // -18%
            Self::OW => 0.85, // -15%
            Self::AO => 0.88, // -12%
            _ => 1.0,
        }
    }

    /// True if this phoneme is a fricative susceptible to anticipatory lip-rounding.
    pub const fn is_fricative(self) -> bool {
        matches!(self, Self::S | Self::SH | Self::F | Self::TH | Self::Z | Self::V)
    }

    /// True if this phoneme is a voiceless stop or fricative (`P, T, K, S, SH, F, TH, H`)
    /// that induces consonant-triggered glottal abduction breathiness (Löfqvist & McGowan 1992).
    pub const fn is_voiceless_obstruent(self) -> bool {
        matches!(
            self,
            Self::P | Self::T | Self::K | Self::S | Self::SH | Self::F | Self::TH | Self::H
        )
    }

    /// True if this phoneme is a voiceless plosive (`P, T, K`).
    pub const fn is_voiceless_stop(self) -> bool {
        matches!(self, Self::P | Self::T | Self::K)
    }

    /// True if this phoneme is a voiced plosive (`B, D, G`).
    pub const fn is_voiced_stop(self) -> bool {
        matches!(self, Self::B | Self::D | Self::G)
    }

    /// Place of articulation for locus-equation F2 onset modeling.
    pub const fn place_of_articulation(self) -> Option<PlaceOfArticulation> {
        match self {
            Self::P | Self::B | Self::M => Some(PlaceOfArticulation::Bilabial),
            Self::T | Self::D | Self::N | Self::L | Self::S | Self::Z => {
                Some(PlaceOfArticulation::Alveolar)
            }
            Self::K | Self::G | Self::NG => Some(PlaceOfArticulation::Velar),
            _ => None,
        }
    }

    /// Sussman (1991) / Lindblom (1963) locus equation `F2_onset = k * F2_vowel + c`
    /// for transitioning from this consonant into `vowel`.
    /// - Bilabial (`P, B, M`): `k = 0.72, c = 450 Hz`
    /// - Alveolar (`T, D, N, L, S, Z`): `k = 0.42, c = 1150 Hz`
    /// - Velar (`K, G, NG`): `k = 0.85, c = 300 Hz`
    pub fn locus_f2_onset(self, vowel: Phoneme) -> Option<f64> {
        if !vowel.is_vowel() {
            return None;
        }
        let place = self.place_of_articulation()?;
        let f2_vowel = vowel.target().formants[1];
        let (k, c) = match place {
            PlaceOfArticulation::Bilabial => (0.72, 450.0),
            PlaceOfArticulation::Alveolar => (0.42, 1150.0),
            PlaceOfArticulation::Velar => (0.85, 300.0),
        };
        Some((k * f2_vowel + c).clamp(500.0, 3200.0))
    }

    /// Intrinsic vowel F0 micro-prosody shift in cents (House & Fairbanks 1953):
    /// `+18 cents` for high vowels (`/i, u/`), `-8 cents` for low vowels (`/a, ae/`).
    pub const fn intrinsic_f0_cents(self) -> f64 {
        match self {
            Self::IY | Self::UW => 18.0,
            Self::IH | Self::UH => 10.0,
            Self::AA | Self::AE => -8.0,
            _ => 0.0,
        }
    }

    /// Acoustic & articulatory target at neutral 17.0 cm vocal tract length.
    const fn target(self) -> PhonemeTarget {
        let mut t = match self {
            // Vowels (Peterson & Barney / Hillenbrand neutral 17 cm calibration)
            Self::AA => PhonemeTarget::vowel([730.0, 1090.0, 2440.0, 3400.0, 4300.0], [85.0, 105.0, 145.0, 210.0, 280.0], 0.24, 0.38, 0.85),
            Self::AE => PhonemeTarget::vowel([660.0, 1720.0, 2410.0, 3450.0, 4350.0], [80.0, 110.0, 150.0, 210.0, 280.0], 0.56, 0.34, 0.72),
            Self::AH => PhonemeTarget::vowel([620.0, 1220.0, 2550.0, 3400.0, 4300.0], [80.0, 100.0, 145.0, 210.0, 280.0], 0.34, 0.42, 0.62),
            Self::AO => PhonemeTarget::vowel([570.0, 840.0, 2410.0, 3300.0, 4250.0], [75.0, 95.0, 140.0, 200.0, 270.0], 0.30, 0.30, 0.44),
            Self::EH => PhonemeTarget::vowel([530.0, 1840.0, 2480.0, 3500.0, 4400.0], [70.0, 105.0, 145.0, 210.0, 280.0], 0.66, 0.32, 0.58),
            Self::ER => PhonemeTarget::vowel([490.0, 1350.0, 1690.0, 3350.0, 4250.0], [75.0, 100.0, 130.0, 200.0, 270.0], 0.52, 0.32, 0.48),
            Self::EY => PhonemeTarget::vowel([440.0, 2050.0, 2650.0, 3500.0, 4450.0], [65.0, 105.0, 150.0, 210.0, 280.0], 0.72, 0.26, 0.50),
            Self::IH => PhonemeTarget::vowel([390.0, 1990.0, 2550.0, 3500.0, 4450.0], [60.0, 100.0, 150.0, 210.0, 280.0], 0.70, 0.25, 0.44),
            Self::IY => PhonemeTarget::vowel([270.0, 2290.0, 3010.0, 3550.0, 4500.0], [55.0, 105.0, 165.0, 220.0, 290.0], 0.76, 0.16, 0.38),
            Self::OW => PhonemeTarget::vowel([450.0, 900.0, 2400.0, 3300.0, 4250.0], [70.0, 90.0, 140.0, 200.0, 270.0], 0.40, 0.26, 0.28),
            Self::UH => PhonemeTarget::vowel([440.0, 1020.0, 2240.0, 3300.0, 4200.0], [70.0, 95.0, 140.0, 200.0, 270.0], 0.44, 0.28, 0.34),
            Self::UW => PhonemeTarget::vowel([300.0, 870.0, 2240.0, 3200.0, 4200.0], [58.0, 85.0, 140.0, 200.0, 270.0], 0.50, 0.18, 0.16),

            // Nasals (oral closure + open velum)
            Self::M  => PhonemeTarget::nasal([260.0, 1100.0, 2150.0, 3200.0, 4100.0], 0.94, 0.04, 0.92),
            Self::N  => PhonemeTarget::nasal([270.0, 1550.0, 2300.0, 3300.0, 4200.0], 0.80, 0.05, 0.92),
            Self::NG => PhonemeTarget::nasal([280.0, 1250.0, 2200.0, 3200.0, 4150.0], 0.56, 0.05, 0.94),

            // Liquids & Glides
            Self::L => PhonemeTarget::vowel([360.0, 1050.0, 2650.0, 3450.0, 4350.0], [75.0, 110.0, 160.0, 220.0, 280.0], 0.82, 0.22, 0.42),
            Self::R => PhonemeTarget::vowel([420.0, 1280.0, 1620.0, 3300.0, 4200.0], [75.0, 110.0, 140.0, 210.0, 280.0], 0.60, 0.22, 0.40),
            Self::W => PhonemeTarget::vowel([310.0, 760.0, 2200.0, 3200.0, 4150.0], [65.0, 90.0, 145.0, 210.0, 270.0], 0.50, 0.16, 0.14),
            Self::Y => PhonemeTarget::vowel([290.0, 2220.0, 2950.0, 3550.0, 4450.0], [60.0, 105.0, 165.0, 220.0, 290.0], 0.74, 0.15, 0.36),

            // Fricatives (turbulent constriction noise)
            Self::S  => PhonemeTarget::fricative([350.0, 1700.0, 2650.0, 3600.0, 4600.0], 0.84, 0.08, 0.0, 0.90, 6200.0, 2.2),
            Self::SH => PhonemeTarget::fricative([360.0, 1850.0, 2550.0, 3450.0, 4400.0], 0.74, 0.10, 0.0, 0.88, 3200.0, 1.8),
            Self::F  => PhonemeTarget::fricative([400.0, 1300.0, 2400.0, 3400.0, 4300.0], 0.94, 0.09, 0.0, 0.62, 4800.0, 0.9),
            Self::TH => PhonemeTarget::fricative([380.0, 1500.0, 2500.0, 3450.0, 4350.0], 0.89, 0.09, 0.0, 0.55, 5200.0, 1.0),
            Self::H  => PhonemeTarget::fricative([550.0, 1400.0, 2500.0, 3450.0, 4350.0], 0.45, 0.40, 0.08, 0.68, 2200.0, 0.8),
            Self::Z  => PhonemeTarget::fricative([330.0, 1680.0, 2600.0, 3550.0, 4550.0], 0.84, 0.08, 0.68, 0.72, 5800.0, 2.0),
            Self::V  => PhonemeTarget::fricative([360.0, 1280.0, 2380.0, 3380.0, 4280.0], 0.94, 0.09, 0.72, 0.48, 4200.0, 0.9),

            // Plosives (closure + burst release)
            Self::P => PhonemeTarget::plosive([400.0, 1100.0, 2200.0, 3300.0, 4200.0], 0.95, 0.0, 0.88, 950.0, 1.2),
            Self::T => PhonemeTarget::plosive([380.0, 1750.0, 2600.0, 3500.0, 4450.0], 0.83, 0.0, 0.92, 3800.0, 1.8),
            Self::K => PhonemeTarget::plosive([420.0, 1450.0, 2350.0, 3400.0, 4300.0], 0.56, 0.0, 0.90, 2000.0, 1.6),
            Self::B => PhonemeTarget::plosive([380.0, 1080.0, 2180.0, 3280.0, 4180.0], 0.95, 0.62, 0.72, 850.0, 1.1),
            Self::D => PhonemeTarget::plosive([360.0, 1720.0, 2580.0, 3480.0, 4400.0], 0.83, 0.62, 0.76, 3400.0, 1.6),
            Self::G => PhonemeTarget::plosive([400.0, 1420.0, 2320.0, 3380.0, 4280.0], 0.56, 0.62, 0.74, 1850.0, 1.5),

            // Breath intake
            Self::BR => PhonemeTarget {
                formants: [580.0, 1450.0, 2500.0, 3450.0, 4350.0],
                bandwidths: [140.0, 180.0, 220.0, 260.0, 320.0],
                constriction_pos: 0.45,
                constriction_area: 0.55,
                lip_open: 0.55,
                velum: 0.25,
                voicing: 0.0,
                frication: 0.42,
                fric_freq: 1900.0,
                fric_q: 0.7,
                plosive: false,
                burst_strength: 0.0,
                intrinsic_f0_cents: 0.0,
            },
        };
        t.intrinsic_f0_cents = self.intrinsic_f0_cents();
        t
    }
}

#[derive(Clone, Copy)]
struct PhonemeTarget {
    formants: [f64; 5],
    bandwidths: [f64; 5],
    constriction_pos: f64,  // 0 (glottis) .. 1 (lips)
    constriction_area: f64, // 0 (closed) .. 1 (open)
    lip_open: f64,          // 0 (rounded/closed) .. 1 (wide open)
    velum: f64,             // 0 (oral) .. 1 (nasal)
    voicing: f64,           // 0 (unvoiced) .. 1 (voiced)
    frication: f64,         // turbulent noise level
    fric_freq: f64,         // constriction noise center Hz
    fric_q: f64,            // constriction noise Q
    plosive: bool,
    burst_strength: f64,
    intrinsic_f0_cents: f64, // House & Fairbanks (1953) intrinsic vowel F0 shift
}

impl PhonemeTarget {
    const fn vowel(
        formants: [f64; 5],
        bandwidths: [f64; 5],
        constriction_pos: f64,
        constriction_area: f64,
        lip_open: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths,
            constriction_pos,
            constriction_area,
            lip_open,
            velum: 0.0,
            voicing: 1.0,
            frication: 0.0,
            fric_freq: 3000.0,
            fric_q: 1.0,
            plosive: false,
            burst_strength: 0.0,
            intrinsic_f0_cents: 0.0,
        }
    }

    const fn nasal(
        formants: [f64; 5],
        constriction_pos: f64,
        constriction_area: f64,
        velum: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths: [85.0, 140.0, 190.0, 240.0, 300.0],
            constriction_pos,
            constriction_area,
            lip_open: 0.12,
            velum,
            voicing: 0.96,
            frication: 0.0,
            fric_freq: 2500.0,
            fric_q: 1.0,
            plosive: false,
            burst_strength: 0.0,
            intrinsic_f0_cents: 0.0,
        }
    }

    const fn fricative(
        formants: [f64; 5],
        constriction_pos: f64,
        constriction_area: f64,
        voicing: f64,
        frication: f64,
        fric_freq: f64,
        fric_q: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths: [90.0, 130.0, 180.0, 230.0, 290.0],
            constriction_pos,
            constriction_area,
            lip_open: 0.32,
            velum: 0.0,
            voicing,
            frication,
            fric_freq,
            fric_q,
            plosive: false,
            burst_strength: 0.0,
            intrinsic_f0_cents: 0.0,
        }
    }

    const fn plosive(
        formants: [f64; 5],
        constriction_pos: f64,
        voicing: f64,
        burst_strength: f64,
        fric_freq: f64,
        fric_q: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths: [90.0, 130.0, 180.0, 230.0, 290.0],
            constriction_pos,
            constriction_area: 0.02,
            lip_open: 0.15,
            velum: 0.0,
            voicing,
            frication: 0.35,
            fric_freq,
            fric_q,
            plosive: true,
            burst_strength,
            intrinsic_f0_cents: 0.0,
        }
    }

    /// Bilinear interpolation across the continuous vowel quadrilateral:
    /// `vowel_x`: 0 = back (/u/, /ɑ/), 1 = front (/i/, /æ/)
    /// `vowel_y`: 0 = close (/u/, /i/), 1 = open (/ɑ/, /æ/)
    fn from_vowel_morph(vowel_x: f64, vowel_y: f64) -> Self {
        let x = vowel_x.clamp(0.0, 1.0);
        let y = vowel_y.clamp(0.0, 1.0);
        let uw = Phoneme::UW.target(); // (0, 0) back-close
        let iy = Phoneme::IY.target(); // (1, 0) front-close
        let aa = Phoneme::AA.target(); // (0, 1) back-open
        let ae = Phoneme::AE.target(); // (1, 1) front-open
        let top = Self::lerp(&uw, &iy, x);
        let bot = Self::lerp(&aa, &ae, x);
        Self::lerp(&top, &bot, y)
    }

    #[inline]
    fn lerp(a: &Self, b: &Self, t: f64) -> Self {
        let u = t.clamp(0.0, 1.0);
        let m = 1.0 - u;
        let mut formants = [0.0; 5];
        let mut bandwidths = [0.0; 5];
        for i in 0..5 {
            formants[i] = a.formants[i] * m + b.formants[i] * u;
            bandwidths[i] = a.bandwidths[i] * m + b.bandwidths[i] * u;
        }
        Self {
            formants,
            bandwidths,
            constriction_pos: a.constriction_pos * m + b.constriction_pos * u,
            constriction_area: a.constriction_area * m + b.constriction_area * u,
            lip_open: a.lip_open * m + b.lip_open * u,
            velum: a.velum * m + b.velum * u,
            voicing: a.voicing * m + b.voicing * u,
            frication: a.frication * m + b.frication * u,
            fric_freq: a.fric_freq * m + b.fric_freq * u,
            fric_q: a.fric_q * m + b.fric_q * u,
            plosive: if u >= 0.5 { b.plosive } else { a.plosive },
            burst_strength: a.burst_strength * m + b.burst_strength * u,
            intrinsic_f0_cents: a.intrinsic_f0_cents * m + b.intrinsic_f0_cents * u,
        }
    }
}

/// One queued phoneme event for coarticulated lyrical singing or rap-chant.
#[derive(Clone, Copy, Debug)]
pub struct PhonemeEvent {
    pub phoneme: Phoneme,
    pub duration_s: f64,
    pub strength: f64,
}

// ───────────────────────── Controls Table (39 controls)
macro_rules! controls {
    ($( $i:ident $id:literal $name:literal $g:ident $cc:expr, $bip:literal $def:literal; )*) => {
        #[allow(non_camel_case_types, dead_code)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        enum K { $($i,)* N }
        static CONTROLS: &[ControlSpec] = &[
            $( ControlSpec { id: $id, name: $name, group: ControlGroup::$g, cc: $cc, bipolar: $bip }, )*
        ];
        const DEFAULTS: [f64; K::N as usize] = [ $($def,)* ];
    };
}

controls! {
    // 9 Synthesizer V Studio 2 Base Vocal Parameters
    PITCH_DELTA "pitch_delta" "Pitch delta (-2..+2 semitones)" Tuning None, true 0.5;
    VIB_ENV "vibrato_env" "Vibrato envelope (CC 1)" Performance Some(1), false 0.35;
    LOUDNESS "loudness" "Loudness / vocal effort (CC 11)" Performance Some(11), false 0.70;
    TENSION "tension" "Glottal tension (-1..+1)" Excitation Some(14), true 0.5;
    BREATHINESS "breathiness" "Breathiness / glottal aspiration" Excitation Some(15), false 0.15;
    VOICING "voicing" "Voicing (whisper to modal)" Excitation Some(16), false 0.95;
    GENDER "gender" "Gender / vocal tract length (-1..+1)" Resonator Some(17), true 0.5;
    TONE_SHIFT "tone_shift" "Tone shift / chest-head balance (-1..+1)" Resonator Some(18), true 0.5;
    MOUTH_OPEN "mouth_opening" "Mouth opening / lip aperture (CC 74)" Resonator Some(74), false 0.55;

    // 8 Vocal Modes + independent Pitch / Timbre / Pronunciation blends
    VOCAL_MODE "vocal_mode" "Vocal mode (8 modes)" Performance Some(20), false 0.0;
    MODE_PITCH "mode_pitch" "Vocal mode pitch weight" Performance Some(21), false 0.65;
    MODE_TIMBRE "mode_timbre" "Vocal mode timbre weight" Excitation Some(22), false 0.75;
    MODE_PRON "mode_pronunciation" "Vocal mode pronunciation weight" Mechanics Some(23), false 0.70;

    // Articulation, Vowel Morph & Rap-Chant
    VOWEL_X "vowel_x" "Vowel morph X (back to front)" Resonator Some(24), false 0.25;
    VOWEL_Y "vowel_y" "Vowel morph Y (close to open)" Resonator Some(25), false 0.85;
    PHONEME_SEL "phoneme" "Active phoneme selector" Mechanics Some(26), false 0.0;
    CONS_STR "consonant_strength" "Consonant strength" Mechanics Some(27), false 0.65;
    PHON_TIME "phoneme_timing" "Phoneme coarticulation speed" Mechanics Some(28), false 0.50;
    RAP_MODE "rap_mode" "Sing to Rap-Chant mode" Performance Some(29), false 0.0;

    // Vibrato Rate & Portamento
    VIB_RATE "vibrato_rate" "Vibrato rate (3.5..8.5 Hz)" Performance Some(76), false 0.42;
    PORTAMENTO "portamento" "Legato portamento time" Performance Some(5), false 0.25;

    // Choir Mode & Expressive Retakes
    CHOIR_VOICES "choir_voices" "Choir voices (1..8)" Space Some(30), false 0.0;
    CHOIR_SEP "choir_seating_separation" "Choir seating stereo separation" Space Some(31), false 0.60;
    SEED_DUR "seed_duration" "Expressive retake seed (duration)" Performance None, false 0.1;
    SEED_PITCH "seed_pitch" "Expressive retake seed (pitch)" Performance None, false 0.2;
    SEED_TIMBRE "seed_timbre" "Expressive retake seed (timbre)" Performance None, false 0.3;

    // SynthV 2 .svp Vocal Channel FX Strip
    ROOM_X "room_position_x" "Room position X (-1..+1)" Space None, true 0.5;
    ROOM_Y "room_position_y" "Room position Y (near to far)" Space None, false 0.25;
    ROOM_SIZE "room_size" "Room size" Space Some(90), false 0.45;
    ROOM_GAIN "room_reflection_gain" "Room reflection gain" Space None, false 0.22;
    EQ_LSHELF "eq_low_shelf" "Post-room EQ low shelf" Space None, true 0.5;
    EQ_LOW "eq_low" "Post-room EQ low band" Space None, true 0.5;
    EQ_MID "eq_mid" "Post-room EQ mid band" Space None, true 0.5;
    EQ_HIGH "eq_high" "Post-room EQ high band" Space None, true 0.5;
    COMP_AMT "comp_amount" "Vocal compressor amount" Mechanics None, false 0.35;
    REV_PRE "reverb_pre_delay" "Studio reverb pre-delay" Space None, false 0.20;
    REV_DECAY "reverb_decay" "Studio reverb decay" Space None, false 0.40;
    REV_WET "reverb_dry_wet" "Studio reverb dry/wet" Space Some(91), false 0.18;
    VOLUME "volume" "Master output volume (CC 7)" Performance Some(7), false 0.80;
}

const NC: usize = K::N as usize;

/// All normalized 0..1 vocal parameters in `controls()` order.
#[derive(Clone, Copy, Debug)]
pub struct VocalParams {
    pub values: [f64; NC],
}

impl VocalParams {
    pub fn for_kind(kind: VocalVoiceKind) -> Self {
        let mut v = DEFAULTS;
        let sp = kind.spec();
        v[K::BREATHINESS as usize] = sp.base_breath;
        v[K::VOICING as usize] = sp.base_voicing;
        v[K::VOCAL_MODE as usize] = sp.default_mode.to_norm();
        v[K::VIB_RATE as usize] = ((sp.vib_rate_hz - 3.5) / 5.0).clamp(0.0, 1.0);
        v[K::VIB_ENV as usize] = (sp.vib_depth_cents / 80.0).clamp(0.0, 1.0);
        v[K::CHOIR_VOICES as usize] = ((sp.default_choir.saturating_sub(1)) as f64 / 7.0).clamp(0.0, 1.0);
        v[K::RAP_MODE as usize] = sp.rap_default;
        // Neutral gender = 0.5 (each archetype already has its own calibrated tract_cm)
        v[K::GENDER as usize] = 0.5;
        if kind == VocalVoiceKind::WhisperASMR {
            v[K::ROOM_Y as usize] = 0.08;
            v[K::REV_WET as usize] = 0.10;
            v[K::COMP_AMT as usize] = 0.45;
        } else if kind == VocalVoiceKind::OperaDiva {
            v[K::REV_WET as usize] = 0.28;
            v[K::REV_DECAY as usize] = 0.58;
            v[K::MOUTH_OPEN as usize] = 0.72;
        } else if kind == VocalVoiceKind::ChoirEnsemble {
            v[K::CHOIR_SEP as usize] = 0.85;
            v[K::REV_WET as usize] = 0.30;
            v[K::REV_DECAY as usize] = 0.62;
        }
        Self { values: v }
    }

    pub fn get(&self, id: &str) -> Option<f64> {
        CONTROLS.iter().position(|c| c.id == id).map(|i| self.values[i])
    }

    pub fn set(&mut self, id: &str, val: f64) -> bool {
        if let Some(i) = CONTROLS.iter().position(|c| c.id == id) {
            self.values[i] = val.clamp(0.0, 1.0);
            true
        } else {
            false
        }
    }

    #[inline]
    fn v(&self, k: K) -> f64 {
        self.values[k as usize]
    }

    #[inline]
    fn bipolar(&self, k: K) -> f64 {
        self.values[k as usize] * 2.0 - 1.0
    }
}

impl Default for VocalParams {
    fn default() -> Self {
        Self::for_kind(VocalVoiceKind::SopranoPop)
    }
}

// ───────────────────────── Lightweight ZDF & Biquad DSP Primitives
/// Zero-Delay-Feedback State-Variable Filter (Andrew Simper / Vadim Zavalishin).
#[derive(Clone, Copy, Default)]
struct ZdfSvf {
    ic1eq: f64,
    ic2eq: f64,
    g: f64,
    k: f64,
    a1: f64,
    a2: f64,
    a3: f64,
}

impl ZdfSvf {
    #[inline]
    fn set(&mut self, fs: f64, fc: f64, q: f64) {
        let fc = fc.clamp(30.0, fs * 0.44);
        let q = q.clamp(0.4, 32.0);
        self.g = (PI * fc / fs).tan();
        self.k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + self.g * (self.g + self.k));
        self.a2 = self.g * self.a1;
        self.a3 = self.g * self.a2;
    }

    #[inline]
    fn process_bp(&mut self, x: f64) -> f64 {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        v1
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }
}

/// Direct Form II Transposed Biquad for EQ & tilt shaping.
#[derive(Clone, Copy)]
struct BiquadEq {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Default for BiquadEq {
    fn default() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, z1: 0.0, z2: 0.0 }
    }
}

impl BiquadEq {
    fn set_peaking(&mut self, fs: f64, fc: f64, q: f64, gain_db: f64) {
        let fc = fc.clamp(25.0, fs * 0.45);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    fn set_low_shelf(&mut self, fs: f64, fc: f64, gain_db: f64) {
        let fc = fc.clamp(25.0, fs * 0.45);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / 2.0 * 1.41421356;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    fn set_high_shelf(&mut self, fs: f64, fc: f64, gain_db: f64) {
        let fc = fc.clamp(25.0, fs * 0.45);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / 2.0 * 1.41421356;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

#[derive(Clone, Copy, Default)]
struct DcBlocker {
    x1: f64,
    y1: f64,
    r: f64,
}

impl DcBlocker {
    fn new(fs: f64, fc: f64) -> Self {
        let r = 1.0 - (TWO_PI * fc / fs).min(0.25);
        Self { x1: 0.0, y1: 0.0, r }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

#[inline]
fn hash_f64(seed: u64, salt: u64) -> f64 {
    let mut z = seed
        .wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

#[inline]
fn smoothstep_c2(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
}

// ───────────────────────── Physiological Glottal Source (2× Oversampled)
/// Liljencrants-Fant (LF) glottal flow derivative model parameterized by Fant's
/// `Rd` (`0.30` pressed belt ↔ `1.0` modal ↔ `2.50` breathy/falsetto), with
/// 1/f pink-filtered micro-jitter/shimmer, vocal fry / diplophonia, and
/// glottal-cycle-modulated turbulent aspiration noise.
#[derive(Clone)]
struct GlottalSource {
    phase: f64,
    cycle_parity: bool,
    cycle_jitter: f64,
    cycle_shimmer: f64,
    pink_jit: PinkNoise,
    pink_shim: PinkNoise,
    asp_rng: Rng,
    asp_bp: ZdfSvf,
    asp_hp_x1: f64,
    dc: DcBlocker,
    // Smoothed LF spectral tilt for high-Rd softness
    tilt_lp: f64,
}

impl GlottalSource {
    fn new(fs2: f64, seed: u64) -> Self {
        let mut asp_bp = ZdfSvf::default();
        asp_bp.set(fs2, 3400.0, 0.85);
        Self {
            phase: 0.0,
            cycle_parity: false,
            cycle_jitter: 0.0,
            cycle_shimmer: 1.0,
            pink_jit: PinkNoise::new(seed ^ 0x1111_2222_3333_4444),
            pink_shim: PinkNoise::new(seed ^ 0x5555_6666_7777_8888),
            asp_rng: Rng::new(seed ^ 0x9999_AAAA_BBBB_CCCC),
            asp_bp,
            asp_hp_x1: 0.0,
            dc: DcBlocker::new(fs2, 24.0),
            tilt_lp: 0.0,
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.cycle_parity = false;
        self.cycle_jitter = 0.0;
        self.cycle_shimmer = 1.0;
        self.asp_bp.reset();
        self.asp_hp_x1 = 0.0;
        self.dc.reset();
        self.tilt_lp = 0.0;
    }

    /// Evaluates one 2×-oversampled glottal flow derivative sample.
    /// Returns `(glottal_excitation, open_phase_envelope)`.
    #[inline]
    fn step(
        &mut self,
        fs2: f64,
        f0_hz: f64,
        rd: f64,
        voicing: f64,
        breathiness: f64,
        growl: f64,
        jitter_amt: f64,
        shimmer_amt: f64,
    ) -> (f64, f64) {
        let rd = rd.clamp(0.30, 2.50);

        // Vocal fry / diplophonia at low F0 (< 95 Hz) or high growl
        let fry = ((95.0 - f0_hz) / 45.0).clamp(0.0, 1.0) * 0.45 + growl * 0.65;
        let diplo_pitch = if self.cycle_parity { 1.0 + 0.09 * fry } else { 1.0 - 0.09 * fry };
        let diplo_amp = if self.cycle_parity { 1.0 + 0.24 * fry } else { (1.0 - 0.28 * fry).max(0.25) };

        let eff_f0 = (f0_hz * (1.0 + self.cycle_jitter) * diplo_pitch).clamp(35.0, fs2 * 0.18);
        let inc = eff_f0 / fs2;
        self.phase += inc;

        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.cycle_parity = !self.cycle_parity;
            // 1/f pink-filtered micro-jitter & shimmer sampled once per glottal cycle
            let pj = self.pink_jit.next();
            let ps = self.pink_shim.next();
            self.cycle_jitter = (pj * 0.012 * jitter_amt).clamp(-0.04, 0.04);
            self.cycle_shimmer = (1.0 + ps * 0.08 * shimmer_amt).clamp(0.75, 1.25);
        }

        let t = self.phase;

        // Fant (1995) Rd -> LF shape parameters
        let ra = ((-1.0 + 4.8 * rd) * 0.01).clamp(0.005, 0.145);
        let rk = ((22.4 + 11.8 * rd) * 0.01).clamp(0.22, 0.56);
        let te = (0.44 + 0.13 * rd).clamp(0.34, 0.78);
        let tp = te / (1.0 + rk);
        let ta = ra;

        // Open-phase glottal flow envelope u_g(t) in [0, 1] for cycle-modulated aspiration
        let open_env = if t < te {
            let s = (PI * t / te).sin();
            s * s
        } else {
            let dt = (t - te) / ta.max(0.004);
            (-dt * 1.4).exp() * 0.25
        };

        // LF glottal flow derivative E(t)
        let lf_raw = if t < te {
            let wg = PI / tp;
            // Growth factor alpha decreases with Rd (sharper negative peak at low Rd)
            let alpha = (2.8 / (rd + 0.35) - 0.55).clamp(0.2, 4.2);
            let e_te = (alpha * te).exp() * (wg * te).sin();
            let norm = if e_te.abs() > 1e-4 { -1.0 / e_te } else { 1.0 };
            let val = (alpha * t).exp() * (wg * t).sin() * norm;
            val.clamp(-1.8, 1.8)
        } else {
            // Exponential return phase from -1.0 to 0.0 over [te, 1.0]
            let eps = 1.0 / ta.max(0.004);
            let span = (1.0 - te).max(0.05);
            let e_end = (-eps * span).exp();
            let denom = (1.0 - e_end).max(1e-6);
            -((-eps * (t - te)).exp() - e_end) / denom
        };

        // Normalize spectral energy across Rd so pressed vs breathy stays balanced in level
        // Low Rd has more HF energy; apply gentle 1-pole spectral tilt proportional to Rd
        let fc_tilt = (9500.0 / rd.powf(1.35)).clamp(900.0, fs2 * 0.40);
        let a_tilt = (-TWO_PI * fc_tilt / fs2).exp();
        self.tilt_lp = (1.0 - a_tilt) * lf_raw + a_tilt * self.tilt_lp;
        let voiced_sig = self.dc.process(self.tilt_lp) * self.cycle_shimmer * diplo_amp;

        // Cycle-modulated glottal aspiration turbulence (peaks during open glottis)
        let white = self.asp_rng.next_bipolar();
        let hp = white - 0.65 * self.asp_hp_x1;
        self.asp_hp_x1 = white;
        let shaped_asp = self.asp_bp.process_bp(hp) + 0.35 * hp;

        // Unvoiced whisper gets steady turbulent flow; voiced breathiness pulses with open_env
        let pulse_mod = 0.22 + 0.78 * open_env;
        let whisper_gain = (1.0 - voicing).clamp(0.0, 1.0);
        let asp_gain = breathiness * pulse_mod * 0.55 + whisper_gain * 0.68;

        let out = voiced_sig * voicing + shaped_asp * asp_gain;
        (out, open_env)
    }
}

// ───────────────────────── Coupled 48-Section Kelly-Lochbaum Vocal Tract + Nasal Branch
/// 2×-oversampled 1D acoustic tube waveguide with:
/// - Fractional-length continuous Kelly-Lochbaum scattering (`13.5..20.5 cm`)
/// - Visco-thermal wall losses
/// - Coupled parallel nasal tract branch via 3-way velopharyngeal scattering junction
/// - Levine-Schwinger lip radiation filter
/// - Epilaryngeal Singer's Formant (`2.8–3.2 kHz`) + 5-band ZDF formant precision reinforcer
#[derive(Clone)]
struct VocalTract {
    fs2: f64,
    // Oral/pharyngeal waveguide traveling waves
    wg_f: [f64; MAX_WG],
    wg_b: [f64; MAX_WG],
    wg_k: [f64; MAX_WG],
    wg_loss: [f64; MAX_WG],
    n_sec: usize,
    frac_end: f64,
    lip_prev_f: f64,
    // Coupled nasal tract branch
    ns_f: [f64; MAX_NASAL],
    ns_b: [f64; MAX_NASAL],
    ns_k: [f64; MAX_NASAL],
    n_nasal: usize,
    vp_idx: usize,
    // Velopharyngeal 3-way junction admittance ratios
    vp_alpha_p: f64,
    vp_alpha_o: f64,
    vp_alpha_n: f64,
    // Levine-Schwinger lip & nasal radiation states
    lip_lp: f64,
    lip_rad_a: f64,
    lip_prev_rad: f64,
    nasal_lp: f64,
    // Canonical 48-section area profile (cm^2) for visualizer
    areas_48: [f64; NS],
    // Hybrid ZDF parallel formant precision reinforcer (F1..F5 + Singer's Formant)
    formants: [ZdfSvf; 5],
    formant_gains: [f64; 5],
    fmt_rad_prev: f64,
    singer_svf: ZdfSvf,
    singer_gain: f64,
    // Tone shift tilt & output DC blocker
    tilt_eq: BiquadEq,
    dc_out: DcBlocker,
    // Cached geometry to avoid redundant trig updates
    ctrl_countdown: u32,
}

impl VocalTract {
    fn new(fs2: f64) -> Self {
        let mut t = Self {
            fs2,
            wg_f: [0.0; MAX_WG],
            wg_b: [0.0; MAX_WG],
            wg_k: [0.0; MAX_WG],
            wg_loss: [0.996; MAX_WG],
            n_sec: 48,
            frac_end: 0.0,
            lip_prev_f: 0.0,
            ns_f: [0.0; MAX_NASAL],
            ns_b: [0.0; MAX_NASAL],
            ns_k: [0.0; MAX_NASAL],
            n_nasal: 24,
            vp_idx: 24,
            vp_alpha_p: 0.5,
            vp_alpha_o: 0.5,
            vp_alpha_n: 0.0,
            lip_lp: 0.0,
            lip_rad_a: 0.72,
            lip_prev_rad: 0.0,
            nasal_lp: 0.0,
            areas_48: [2.5; NS],
            formants: [ZdfSvf::default(); 5],
            formant_gains: [0.65, 1.15, 0.85, 0.45, 0.25],
            fmt_rad_prev: 0.0,
            singer_svf: ZdfSvf::default(),
            singer_gain: 0.0,
            tilt_eq: BiquadEq::default(),
            dc_out: DcBlocker::new(fs2, 28.0),
            ctrl_countdown: 0,
        };
        t.singer_svf.set(fs2, 3000.0, 6.5);
        t.update_geometry(
            &Phoneme::AA.target(),
            17.0,
            0.55,
            0.0,
            0.2,
            0.0,
            220.0,
            0.0,
            0.0,
            1,
        );
        t
    }

    fn reset(&mut self) {
        self.wg_f.fill(0.0);
        self.wg_b.fill(0.0);
        self.ns_f.fill(0.0);
        self.ns_b.fill(0.0);
        self.lip_prev_f = 0.0;
        self.lip_lp = 0.0;
        self.lip_prev_rad = 0.0;
        self.nasal_lp = 0.0;
        for f in &mut self.formants {
            f.reset();
        }
        self.fmt_rad_prev = 0.0;
        self.singer_svf.reset();
        self.tilt_eq.reset();
        self.dc_out.reset();
        self.ctrl_countdown = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn update_geometry(
        &mut self,
        target: &PhonemeTarget,
        tract_cm: f64,
        mouth_opening: f64,
        tone_shift: f64,
        singer_formant_amt: f64,
        extra_nasality: f64,
        f0_hz: f64,
        wear_loss: f64,
        wear_struct: f64,
        wear_seed: u64,
    ) {
        let tract_cm = tract_cm.clamp(12.5, 22.0);
        let eff_len = (tract_cm * self.fs2 / C_AIR_CM).clamp(24.0, (MAX_WG - 3) as f64);
        self.n_sec = eff_len.floor() as usize;
        self.frac_end = eff_len - self.n_sec as f64;
        self.vp_idx = (self.n_sec / 2).clamp(8, self.n_sec - 4);

        // Build canonical 48-section vocal tract area function (cm^2)
        // x = 0: glottis/epilarynx, x = 0.3: pharynx, x = 0.5: velum, x = 0.7: palate, x = 1.0: lips
        let epi_narrow = 0.45 + 0.35 * singer_formant_amt;
        let jaw_factor = 0.55 + 1.15 * mouth_opening;
        let phar_bal = 1.0 - 0.28 * tone_shift; // negative tone_shift -> wider pharynx (chest)
        let oral_bal = 1.0 + 0.28 * tone_shift; // positive tone_shift -> brighter oral cavity (head)

        for i in 0..NS {
            let x = (i as f64 + 0.5) / NS as f64;
            // Base anatomical vocal tract profile
            let mut a = 2.6;
            // Epilarynx tube (x in 0..0.12)
            let g_epi = (-((x - 0.05) / 0.055).powi(2)).exp();
            a *= 1.0 - epi_narrow * g_epi;
            // Pharyngeal cavity (x in 0.15..0.48)
            let g_phar = (-((x - 0.30) / 0.16).powi(2)).exp();
            a *= 1.0 + (phar_bal - 1.0) * g_phar;
            // Oral cavity & front jaw (x in 0.55..1.0)
            let g_oral = (-((x - 0.80) / 0.20).powi(2)).exp();
            a *= (1.0 + (oral_bal - 1.0) * g_oral) * (1.0 + (jaw_factor - 1.0) * 0.65 * g_oral);
            // Primary articulatory constriction (tongue body / tip / lips)
            let g_cons = (-((x - target.constriction_pos) / 0.11).powi(2)).exp();
            let cons_depth = (1.0 - target.constriction_area).clamp(0.0, 0.96);
            a *= 1.0 - cons_depth * g_cons;
            // Lip rounding / aperture at x = 0.95..1.0
            let g_lip = (-((x - 0.98) / 0.065).powi(2)).exp();
            let lip_scale = (0.28 + 1.45 * target.lip_open * (0.45 + 0.95 * mouth_opening)).clamp(0.18, 2.8);
            a *= 1.0 + (lip_scale - 1.0) * g_lip;
            // Structural wear irregularity (bit-identical when wear_struct == 0)
            if wear_struct > 0.0 {
                let irr = hash_f64(wear_seed, 100 + i as u64);
                a *= 1.0 + 0.14 * wear_struct * irr;
            }
            self.areas_48[i] = a.clamp(0.08, 12.0);
        }

        // Resample canonical 48-section profile onto active waveguide length `n_sec`
        let base_loss = 0.0028 * (1.0 + 1.3 * wear_loss);
        let mut sec_area = [2.5; MAX_WG];
        for i in 0..self.n_sec {
            let pos = (i as f64 / (self.n_sec.saturating_sub(1).max(1)) as f64) * (NS - 1) as f64;
            let i0 = (pos.floor() as usize).min(NS - 1);
            let i1 = (i0 + 1).min(NS - 1);
            let fr = pos - i0 as f64;
            let area = self.areas_48[i0] * (1.0 - fr) + self.areas_48[i1] * fr;
            sec_area[i] = area;
            // Visco-thermal wall losses increase in narrow constrictions
            self.wg_loss[i] = (1.0 - base_loss / area.sqrt().max(0.35)).clamp(0.95, 0.9995);
        }
        for i in 0..self.n_sec.saturating_sub(1) {
            let a0 = sec_area[i];
            let a1 = sec_area[i + 1];
            self.wg_k[i] = ((a1 - a0) / (a1 + a0)).clamp(-0.92, 0.92);
        }

        // Parallel nasal tract (~12.5 cm fixed anatomical length)
        let n_nas = ((12.5 * self.fs2 / C_AIR_CM).round() as usize).clamp(12, MAX_NASAL - 2);
        self.n_nasal = n_nas;
        let velum = (target.velum + extra_nasality * (1.0 - target.velum)).clamp(0.0, 0.98);
        let a_velum = 0.02 + 2.8 * velum * velum;
        let mut nas_area = [2.0; MAX_NASAL];
        for i in 0..n_nas {
            let x = i as f64 / (n_nas - 1).max(1) as f64;
            // Velum port -> wide nasal cavity -> narrower nostrils
            let a = if x < 0.15 {
                a_velum + (3.2 - a_velum) * (x / 0.15)
            } else {
                3.2 - 2.1 * ((x - 0.15) / 0.85).powf(1.3)
            };
            nas_area[i] = a.max(0.08);
        }
        for i in 0..n_nas.saturating_sub(1) {
            let a0 = nas_area[i];
            let a1 = nas_area[i + 1];
            self.ns_k[i] = ((a1 - a0) / (a1 + a0)).clamp(-0.90, 0.90);
        }

        // 3-way velopharyngeal scattering junction admittances
        let ap = sec_area[self.vp_idx.saturating_sub(1)].max(0.1);
        let ao = sec_area[self.vp_idx].max(0.1);
        let an = if velum > 0.01 { a_velum } else { 0.0 };
        let sum = ap + ao + an;
        self.vp_alpha_p = ap / sum;
        self.vp_alpha_o = ao / sum;
        self.vp_alpha_n = an / sum;

        // Levine-Schwinger lip radiation reflection cutoff scales with lip radius
        let lip_radius_cm = (sec_area[self.n_sec - 1] / PI).sqrt().clamp(0.25, 2.2);
        let fc_lip = (C_AIR_CM / (2.0 * PI * lip_radius_cm * 1.25)).clamp(1400.0, 9500.0);
        self.lip_rad_a = (-TWO_PI * fc_lip / self.fs2).exp().clamp(0.35, 0.92);

        // Hybrid ZDF Formant Precision Reinforcer:
        // Physically scales formants inversely with vocal tract length (17.0 / tract_cm)
        let length_scale = 17.0 / tract_cm;
        // Mouth opening raises F1 & slightly brightens F2/F3
        let mouth_f1_scale = 0.82 + 0.36 * mouth_opening;
        let mouth_hi_scale = 0.94 + 0.12 * mouth_opening;
        let bw_wear = 1.0 + 0.35 * wear_loss;

        let gains = [0.42, 1.55, 1.20, 0.65, 0.35];
        for i in 0..5 {
            let mut f_hz = target.formants[i] * length_scale;
            if i == 0 {
                f_hz *= mouth_f1_scale;
                // Soprano F0 > F1 formant tuning: real sopranos open jaw to track F1 >= F0 * 1.05
                if f0_hz > f_hz * 0.92 && f0_hz < 1200.0 {
                    f_hz = f_hz.max(f0_hz * 1.04);
                }
            } else {
                f_hz *= mouth_hi_scale;
            }
            if wear_struct > 0.0 {
                let df = hash_f64(wear_seed, 300 + i as u64);
                f_hz *= 1.0 + 0.06 * wear_struct * df;
            }
            let bw = (target.bandwidths[i] * bw_wear).max(40.0);
            let q = (f_hz / bw).clamp(2.2, 18.0);
            self.formants[i].set(self.fs2, f_hz, q);
            // Mouth opening also slightly boosts upper formants for natural brilliance
            let g_boost = if i >= 1 { 0.80 + 0.40 * mouth_opening } else { 1.0 };
            self.formant_gains[i] = gains[i] * g_boost;
        }

        // Epilaryngeal Singer's Formant cluster (2.8–3.2 kHz)
        let sf_hz = (2950.0 * (0.90 + 0.10 * length_scale)).clamp(2750.0, 3250.0);
        self.singer_svf.set(self.fs2, sf_hz, 6.2);
        self.singer_gain = singer_formant_amt.clamp(0.0, 1.2) * 0.65;

        // Tone shift spectral tilt shelf
        let tilt_db = tone_shift * 5.5 + (mouth_opening - 0.5) * 3.5;
        self.tilt_eq.set_high_shelf(self.fs2, 1600.0, tilt_db);
    }

    #[inline]
    fn process_sample(
        &mut self,
        glottal_in: f64,
        fric_in: f64,
        fric_pos: f64,
        breathiness: f64,
    ) -> f64 {
        let n = self.n_sec;
        let vp = self.vp_idx;

        // 1. Glottal boundary injection with lossy glottal reflection
        let r_glot = (0.70 - 0.18 * breathiness).clamp(0.35, 0.80);
        let f_in = glottal_in + r_glot * self.wg_b[0];

        // 2. Kelly-Lochbaum scattering through oral/pharyngeal tube
        let mut next_f = [0.0; MAX_WG];
        let mut next_b = [0.0; MAX_WG];
        next_f[0] = f_in * self.wg_loss[0];

        // Constriction turbulence injection index
        let fric_idx = ((fric_pos * (n as f64 - 1.0)).round() as usize).clamp(1, n - 1);

        for i in 0..n - 1 {
            if i == vp && self.vp_alpha_n > 0.001 {
                // 3-way velopharyngeal junction scattering (volume velocity conservation)
                let p_inc = self.wg_f[i];
                let o_inc = self.wg_b[i + 1];
                let n_inc = self.ns_b[0];
                let p_j = 2.0 * (self.vp_alpha_p * p_inc + self.vp_alpha_o * o_inc + self.vp_alpha_n * n_inc);
                next_b[i] = (p_j - p_inc) * self.wg_loss[i];
                next_f[i + 1] = (p_j - o_inc) * self.wg_loss[i + 1];
                self.ns_f[0] = (p_j - n_inc) * 0.992;
            } else {
                let k = self.wg_k[i];
                let fi = self.wg_f[i];
                let bi1 = self.wg_b[i + 1];
                let w = k * (fi - bi1);
                next_f[i + 1] = (fi + w) * self.wg_loss[i + 1];
                next_b[i] = (bi1 + w) * self.wg_loss[i];
            }
            if i + 1 == fric_idx {
                next_f[i + 1] += fric_in;
            }
        }

        // Fractional lip-end interpolation for continuous tract length (zero zipper noise)
        let f_end = self.wg_f[n - 1] * (1.0 - self.frac_end) + self.lip_prev_f * self.frac_end;
        self.lip_prev_f = self.wg_f[n - 1];

        // Levine-Schwinger lip radiation: low frequencies reflect with phase inversion,
        // high frequencies radiate out as acoustic pressure
        self.lip_lp = (1.0 - self.lip_rad_a) * f_end + self.lip_rad_a * self.lip_lp;
        let lip_refl = -0.82 * self.lip_lp;
        next_b[n - 1] = lip_refl;
        let lip_rad = (f_end + lip_refl) - 0.65 * self.lip_prev_rad;
        self.lip_prev_rad = f_end + lip_refl;

        self.wg_f[..n].copy_from_slice(&next_f[..n]);
        self.wg_b[..n].copy_from_slice(&next_b[..n]);

        // 3. Coupled nasal tract scattering (only active when velum open)
        let mut nasal_rad = 0.0;
        if self.vp_alpha_n > 0.001 {
            let nn = self.n_nasal;
            let mut nf = [0.0; MAX_NASAL];
            let mut nb = [0.0; MAX_NASAL];
            nf[0] = self.ns_f[0];
            for i in 0..nn - 1 {
                let k = self.ns_k[i];
                let fi = self.ns_f[i];
                let bi1 = self.ns_b[i + 1];
                let w = k * (fi - bi1);
                nf[i + 1] = (fi + w) * 0.990;
                nb[i] = (bi1 + w) * 0.990;
            }
            let n_end = self.ns_f[nn - 1];
            self.nasal_lp = 0.28 * n_end + 0.72 * self.nasal_lp;
            nb[nn - 1] = -0.78 * self.nasal_lp;
            nasal_rad = (n_end - 0.78 * self.nasal_lp) * 0.65;
            self.ns_f[..nn].copy_from_slice(&nf[..nn]);
            self.ns_b[..nn].copy_from_slice(&nb[..nn]);
        }

        let wg_out = (lip_rad + nasal_rad).clamp(-6.0, 6.0);

        // 4. Hybrid ZDF parallel formant precision reinforcer with +6 dB/oct lip radiation lift
        let raw_src = glottal_in + fric_in * 0.45;
        let rad_coeff = (-TWO_PI * 120.0 / self.fs2).exp();
        let rad_src = (raw_src - rad_coeff * self.fmt_rad_prev) * (self.fs2 / 96_000.0) * 6.5;
        self.fmt_rad_prev = raw_src;
        let mut fmt_sum = 0.0;
        for i in 0..5 {
            // F1 uses blended raw+radiated excitation; F2..F5 receive full +6 dB/oct lip radiation lift
            let s_in = if i == 0 { 0.40 * raw_src + 0.60 * rad_src } else { rad_src };
            fmt_sum += self.formants[i].process_bp(s_in) * self.formant_gains[i];
        }
        if self.singer_gain > 0.001 {
            fmt_sum += self.singer_svf.process_bp(rad_src) * self.singer_gain;
        }

        // Blend physical waveguide tube resonance with ZDF formant precision
        let blended = 0.32 * wg_out + 0.68 * fmt_sum;
        let tilted = self.tilt_eq.process(blended);
        self.dc_out.process(tilted)
    }

    /// Downsamples the live 48-section canonical area profile into 16 normalized
    /// values in `[0.0, 1.0]` for the VRIL/Chimera midsagittal head visualizer.
    fn profile_16(&self) -> [f32; 16] {
        let mut out = [0.0_f32; 16];
        for (k, slot) in out.iter_mut().enumerate() {
            let i0 = k * 3;
            let avg = (self.areas_48[i0] + self.areas_48[i0 + 1] + self.areas_48[i0 + 2]) / 3.0;
            // Normalize typical area range 0.1..7.5 cm^2 -> 0..1
            *slot = ((avg / 6.5).clamp(0.0, 1.0)) as f32;
        }
        out
    }
}

// ───────────────────────── Lightweight Choir Unison Strand
#[derive(Clone)]
struct ChoirStrand {
    glottis: GlottalSource,
    formants: [ZdfSvf; 3],
    pan_l: f64,
    pan_r: f64,
    detune_ratio: f64,
    tract_scale: f64,
    vib_phase: f64,
}

impl ChoirStrand {
    fn new(fs: f64, idx: usize, seed: u64) -> Self {
        let s = seed ^ ((idx as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let detune_cents = hash_f64(s, 11) * 14.0;
        let tract_scale = 1.0 + hash_f64(s, 22) * 0.065;
        let vib_phase = (hash_f64(s, 33) + 1.0) * 0.5;
        Self {
            glottis: GlottalSource::new(fs, s),
            formants: [ZdfSvf::default(); 3],
            pan_l: 0.707,
            pan_r: 0.707,
            detune_ratio: 2.0_f64.powf(detune_cents / 1200.0),
            tract_scale,
            vib_phase,
        }
    }

    fn reset(&mut self) {
        self.glottis.reset();
        for f in &mut self.formants {
            f.reset();
        }
    }
}

// ───────────────────────── Vocal Voice (Polyphonic / Legato)
#[derive(Clone)]
struct VocalVoice {
    active: bool,
    gate: bool,
    sustain_held: bool,
    note: u8,
    vel: f64,
    age: u64,
    // Pitch glide with natural underdamped human overshoot
    pitch_midi: f64,
    pitch_vel: f64,
    pitch_target_midi: f64,
    // Envelopes
    amp_env: f64,
    vib_delay_env: f64,
    vib_phase: f64,
    note_time: f64,
    // Phoneme & C² coarticulation state
    cur_phoneme: Option<Phoneme>,
    cur_target: PhonemeTarget,
    prev_target: PhonemeTarget,
    next_target: PhonemeTarget,
    coart_t: f64,
    coart_dur: f64,
    phoneme_elapsed: f64,
    phoneme_dur: f64,
    // Coarticulation, glottal-abduction & micro-prosody physics state
    last_locus_f2_onset: f64,
    abduction_env: f64,
    abduction_tau: f64,
    f0_perturb_cents: f64,
    f0_perturb_tau: f64,
    release_time: f64,
    last_f0_hz: f64,
    // Fixed-capacity phoneme queue (zero heap allocation!)
    queue: [PhonemeEvent; PHONEME_QUEUE_CAP],
    q_head: usize,
    q_len: usize,
    using_phoneme_override: bool,
    // Frication & plosive burst noise generator
    cons_rng: Rng,
    cons_svf: ZdfSvf,
    // Core 2×-oversampled synthesis blocks
    glottis: GlottalSource,
    tract: VocalTract,
    decimator: Decimator2x,
    // Choir unison strands (for choir_voices > 1)
    choir: [ChoirStrand; MAX_CHOIR_EXTRA],
    choir_ctrl_cd: u32,
    // Retake deterministic micro-offsets per note
    retake_pitch_cents: f64,
    retake_rd_offset: f64,
    retake_dur_scale: f64,
    // MPE per-note modulation
    note_bend_semis: f64,
    note_timbre_v: f64,
    poly_pressure_v: f64,
}

impl VocalVoice {
    fn new(fs: f64, voice_idx: usize, seed: u64) -> Self {
        let fs2 = fs * 2.0;
        let v_seed = seed ^ ((voice_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let default_target = Phoneme::AA.target();
        let default_ev = PhonemeEvent { phoneme: Phoneme::AA, duration_s: 0.25, strength: 0.7 };
        let choir = std::array::from_fn(|i| ChoirStrand::new(fs, i + voice_idx * 8, v_seed));
        Self {
            active: false,
            gate: false,
            sustain_held: false,
            note: 60,
            vel: 0.8,
            age: 0,
            pitch_midi: 60.0,
            pitch_vel: 0.0,
            pitch_target_midi: 60.0,
            amp_env: 0.0,
            vib_delay_env: 0.0,
            vib_phase: 0.0,
            note_time: 0.0,
            cur_phoneme: None,
            cur_target: default_target,
            prev_target: default_target,
            next_target: default_target,
            coart_t: 1.0,
            coart_dur: 0.06,
            phoneme_elapsed: 0.0,
            phoneme_dur: 0.25,
            last_locus_f2_onset: 0.0,
            abduction_env: 0.0,
            abduction_tau: 0.052,
            f0_perturb_cents: 0.0,
            f0_perturb_tau: 0.040,
            release_time: 0.0,
            last_f0_hz: 261.63,
            queue: [default_ev; PHONEME_QUEUE_CAP],
            q_head: 0,
            q_len: 0,
            using_phoneme_override: false,
            cons_rng: Rng::new(v_seed ^ 0xCAFE_BABE_1234_5678),
            cons_svf: ZdfSvf::default(),
            glottis: GlottalSource::new(fs2, v_seed),
            tract: VocalTract::new(fs2),
            decimator: Decimator2x::new(fs2),
            choir,
            choir_ctrl_cd: 0,
            retake_pitch_cents: 0.0,
            retake_rd_offset: 0.0,
            retake_dur_scale: 1.0,
            note_bend_semis: 0.0,
            note_timbre_v: 0.5,
            poly_pressure_v: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.gate = false;
        self.sustain_held = false;
        self.amp_env = 0.0;
        self.vib_delay_env = 0.0;
        self.note_time = 0.0;
        self.pitch_vel = 0.0;
        self.cur_phoneme = None;
        self.last_locus_f2_onset = 0.0;
        self.abduction_env = 0.0;
        self.f0_perturb_cents = 0.0;
        self.release_time = 0.0;
        self.q_head = 0;
        self.q_len = 0;
        self.glottis.reset();
        self.tract.reset();
        self.decimator.reset();
        self.cons_svf.reset();
        for c in &mut self.choir {
            c.reset();
        }
    }

    fn push_phoneme(&mut self, ev: PhonemeEvent) {
        if self.q_len < PHONEME_QUEUE_CAP {
            let idx = (self.q_head + self.q_len) % PHONEME_QUEUE_CAP;
            self.queue[idx] = ev;
            self.q_len += 1;
            // Anticipatory lip-rounding (Öhman 1966): if the voice is currently on a
            // fricative and the newly queued first upcoming phoneme is a rounded vowel
            // (/u, o, ao/), lower the fricative constriction resonance by -12%..-18%.
            if self.q_len == 1 {
                if let Some(cur_p) = self.cur_phoneme {
                    if cur_p.is_fricative() && ev.phoneme.is_rounded_vowel() {
                        let base_f = cur_p.target().fric_freq;
                        let scaled = base_f * ev.phoneme.anticipatory_rounding_scale();
                        self.next_target.fric_freq = scaled;
                        self.cur_target.fric_freq = scaled;
                    }
                }
            }
        }
    }

    fn peek_phoneme(&self) -> Option<PhonemeEvent> {
        if self.q_len == 0 {
            None
        } else {
            Some(self.queue[self.q_head])
        }
    }

    fn pop_phoneme(&mut self) -> Option<PhonemeEvent> {
        if self.q_len == 0 {
            return None;
        }
        let ev = self.queue[self.q_head];
        self.q_head = (self.q_head + 1) % PHONEME_QUEUE_CAP;
        self.q_len -= 1;
        Some(ev)
    }

    /// Transition articulatory target from `self.cur_phoneme` to `phoneme`, applying:
    /// 1. Locus equations (`Lindblom 1963; Sussman 1991`) on C->V transitions (`35–55 ms` ramp).
    /// 2. Anticipatory lip-rounding (`Öhman 1966`) on fricatives preceding rounded vowels (`/u, o, ao/`).
    /// 3. Consonant-induced glottal abduction breathiness (`Löfqvist & McGowan 1992`) after voiceless obstruents.
    /// 4. Post-stop micro-prosody F0 perturbation (`House & Fairbanks 1953`): `+25c` after `P/T/K`, `-12c` after `B/D/G`.
    fn transition_to_phoneme(
        &mut self,
        phoneme: Phoneme,
        coart_dur: f64,
        upcoming: Option<Phoneme>,
    ) {
        let prev_p = self.cur_phoneme;
        let mut prev_tgt = self.cur_target;
        let mut next_tgt = phoneme.target();
        let mut eff_coart = coart_dur.clamp(0.015, 0.25);

        // 1. Anticipatory lip-rounding: lower fricative constriction resonance by -12%..-18%
        //    when the upcoming phoneme is a rounded vowel (/u, o, ao/).
        if phoneme.is_fricative() {
            if let Some(up) = upcoming {
                if up.is_rounded_vowel() {
                    next_tgt.fric_freq *= up.anticipatory_rounding_scale();
                }
            }
        }

        if let Some(pp) = prev_p {
            // 2. Locus equations for consonant -> vowel F2 onset transition (35–55 ms)
            if let Some(f2_onset) = pp.locus_f2_onset(phoneme) {
                prev_tgt.formants[1] = f2_onset;
                self.last_locus_f2_onset = f2_onset;
                eff_coart = eff_coart.clamp(0.035, 0.055);
            }

            // 3. Glottal abduction breathiness following voiceless obstruents (40–65 ms)
            if pp.is_voiceless_obstruent() && !phoneme.is_voiceless_obstruent() && phoneme != Phoneme::BR {
                self.abduction_env = 1.0;
                self.abduction_tau = if pp.is_voiceless_stop() { 0.055 } else { 0.045 };
            }

            // 4. Post-stop F0 micro-prosody perturbation (40 ms decay)
            if phoneme.is_vowel() {
                if pp.is_voiceless_stop() {
                    self.f0_perturb_cents = 25.0;
                    self.f0_perturb_tau = 0.040;
                } else if pp.is_voiced_stop() {
                    self.f0_perturb_cents = -12.0;
                    self.f0_perturb_tau = 0.040;
                }
            }
        }

        self.prev_target = prev_tgt;
        self.next_target = next_tgt;
        self.cur_phoneme = Some(phoneme);
        self.coart_t = 0.0;
        self.coart_dur = eff_coart;
        self.phoneme_elapsed = 0.0;
        self.using_phoneme_override = true;
    }

    fn set_immediate_phoneme(&mut self, phoneme: Phoneme, coart_dur: f64) {
        let upcoming = self.peek_phoneme().map(|e| e.phoneme);
        self.transition_to_phoneme(phoneme, coart_dur, upcoming);
    }

    #[allow(clippy::too_many_arguments)]
    fn trigger(
        &mut self,
        note: u8,
        vel: f64,
        age: u64,
        legato: bool,
        params: &VocalParams,
        wear: &Wear,
        active_phoneme: Option<Phoneme>,
    ) {
        self.active = true;
        self.gate = true;
        self.sustain_held = false;
        self.note = note;
        self.vel = vel.clamp(0.05, 1.0);
        self.age = age;
        let prev_midi = self.pitch_midi;
        self.pitch_target_midi = note as f64;
        self.note_bend_semis = 0.0;
        self.poly_pressure_v = 0.0;
        self.release_time = 0.0;

        // Deterministic expressive retake variations from seed_duration, seed_pitch, seed_timbre
        let sd = (params.v(K::SEED_DUR) * 1000.0).round() as u64;
        let sp = (params.v(K::SEED_PITCH) * 1000.0).round() as u64;
        let st = (params.v(K::SEED_TIMBRE) * 1000.0).round() as u64;
        let note_salt = note as u64 * 31 + 7;
        self.retake_pitch_cents = hash_f64(sp.wrapping_mul(0x517C_C1B7_2722_0A95), note_salt) * 18.0;
        self.retake_rd_offset = hash_f64(st.wrapping_mul(0x9E37_79B9_7F4A_7C15), note_salt) * 0.16;
        self.retake_dur_scale = 1.0 + hash_f64(sd.wrapping_mul(0xBF58_476D_1CE4_E5B9), note_salt) * 0.18;

        // Wear tuning offset (bit-identical when wear.is_mint())
        if !wear.is_mint() {
            let wt = wear.level(WearDomain::Tuning);
            self.retake_pitch_cents += wear.part_gauss(note as u32, 17) * 18.0 * wt;
        }

        if !legato {
            // Natural singing preparation scoop from slightly below pitch (Sundberg 1987)
            let mode = VocalMode::from_norm(params.v(K::VOCAL_MODE)).profile();
            let rap = params.v(K::RAP_MODE);
            let scoop = -0.35 * mode.overshoot * params.v(K::MODE_PITCH) * (1.0 - 0.85 * rap);
            self.pitch_midi = note as f64 + scoop;
            self.pitch_vel = 0.0;
            self.vib_delay_env = 0.0;
            self.vib_phase = (hash_f64(sd ^ 0x4444, note_salt) + 1.0) * 0.5;
            self.note_time = 0.0;
            self.abduction_env = 0.0;
            self.f0_perturb_cents = 0.0;
            self.glottis.reset();
            self.tract.reset();
            self.decimator.reset();
        } else {
            // Sundberg (1987) melodic leap overshoot impulse on wide legato intervals (>= 3 semis)
            let leap = note as f64 - prev_midi;
            if leap.abs() >= 3.0 {
                let mode = VocalMode::from_norm(params.v(K::VOCAL_MODE)).profile();
                let impulse = leap.signum() * (leap.abs().min(12.0) / 12.0) * 1.8 * mode.overshoot * params.v(K::MODE_PITCH);
                self.pitch_vel += impulse;
            }
            self.vib_delay_env *= 0.4;
        }

        if let Some(p) = active_phoneme {
            let coart = 0.035 + 0.07 * (1.0 - params.v(K::PHON_TIME));
            self.set_immediate_phoneme(p, coart * self.retake_dur_scale);
        } else {
            let tgt = PhonemeTarget::from_vowel_morph(params.v(K::VOWEL_X), params.v(K::VOWEL_Y));
            self.cur_phoneme = None;
            self.cur_target = tgt;
            self.prev_target = tgt;
            self.next_target = tgt;
            self.coart_t = 1.0;
            self.using_phoneme_override = false;
        }
    }
}

// ───────────────────────── Vocal Channel FX Strip (.svp Mixer Parity)
/// Built-in SynthV 2 `.svp` Vocal Channel FX Strip:
/// 1. Room Early Reflections (`position_x`, `position_y`, `size`, `reflection_gain`)
/// 2. Post-Room 3-Band EQ + Low Shelf
/// 3. Soft-Knee Vocal Compressor
/// 4. Studio FDN Reverb (`pre_delay`, `decay`, `dry_wet`)
struct VocalFxStrip {
    fs: f64,
    // Room early reflections delay buffers
    room_buf_l: Vec<f64>,
    room_buf_r: Vec<f64>,
    room_pos: usize,
    // Post-room 3-band EQ + low shelf (L/R)
    eq_ls_l: BiquadEq,
    eq_ls_r: BiquadEq,
    eq_lo_l: BiquadEq,
    eq_lo_r: BiquadEq,
    eq_mi_l: BiquadEq,
    eq_mi_r: BiquadEq,
    eq_hi_l: BiquadEq,
    eq_hi_r: BiquadEq,
    // Vocal compressor state
    comp_env: f64,
    // Studio reverb pre-delay + 4-channel Hadamard FDN
    pre_l: Vec<f64>,
    pre_r: Vec<f64>,
    pre_pos: usize,
    fdn_buf: [Vec<f64>; 4],
    fdn_pos: [usize; 4],
    fdn_lp: [f64; 4],
    ctrl_cd: u32,
}

impl VocalFxStrip {
    fn new(fs: f64) -> Self {
        let room_len = ((fs * 0.08) as usize).max(64).next_power_of_two();
        let pre_len = ((fs * 0.09) as usize).max(64).next_power_of_two();
        // Mutually prime FDN delay lengths (~29, 37, 43, 53 ms)
        let fdn_ms = [0.0293, 0.0371, 0.0437, 0.0531];
        let fdn_buf = std::array::from_fn(|i| vec![0.0; ((fs * fdn_ms[i]) as usize).max(32)]);
        Self {
            fs,
            room_buf_l: vec![0.0; room_len],
            room_buf_r: vec![0.0; room_len],
            room_pos: 0,
            eq_ls_l: BiquadEq::default(),
            eq_ls_r: BiquadEq::default(),
            eq_lo_l: BiquadEq::default(),
            eq_lo_r: BiquadEq::default(),
            eq_mi_l: BiquadEq::default(),
            eq_mi_r: BiquadEq::default(),
            eq_hi_l: BiquadEq::default(),
            eq_hi_r: BiquadEq::default(),
            comp_env: 0.0,
            pre_l: vec![0.0; pre_len],
            pre_r: vec![0.0; pre_len],
            pre_pos: 0,
            fdn_buf,
            fdn_pos: [0; 4],
            fdn_lp: [0.0; 4],
            ctrl_cd: 0,
        }
    }

    fn reset(&mut self) {
        self.room_buf_l.fill(0.0);
        self.room_buf_r.fill(0.0);
        self.room_pos = 0;
        self.eq_ls_l.reset();
        self.eq_ls_r.reset();
        self.eq_lo_l.reset();
        self.eq_lo_r.reset();
        self.eq_mi_l.reset();
        self.eq_mi_r.reset();
        self.eq_hi_l.reset();
        self.eq_hi_r.reset();
        self.comp_env = 0.0;
        self.pre_l.fill(0.0);
        self.pre_r.fill(0.0);
        self.pre_pos = 0;
        for b in &mut self.fdn_buf {
            b.fill(0.0);
        }
        self.fdn_pos = [0; 4];
        self.fdn_lp = [0.0; 4];
        self.ctrl_cd = 0;
    }

    fn update_eq(&mut self, p: &VocalParams) {
        let ls = p.bipolar(K::EQ_LSHELF) * 9.0;
        let lo = p.bipolar(K::EQ_LOW) * 9.0;
        let mi = p.bipolar(K::EQ_MID) * 9.0;
        let hi = p.bipolar(K::EQ_HIGH) * 9.0;
        self.eq_ls_l.set_low_shelf(self.fs, 160.0, ls);
        self.eq_ls_r.set_low_shelf(self.fs, 160.0, ls);
        self.eq_lo_l.set_peaking(self.fs, 320.0, 1.1, lo);
        self.eq_lo_r.set_peaking(self.fs, 320.0, 1.1, lo);
        self.eq_mi_l.set_peaking(self.fs, 1800.0, 1.2, mi);
        self.eq_mi_r.set_peaking(self.fs, 1800.0, 1.2, mi);
        self.eq_hi_l.set_high_shelf(self.fs, 6500.0, hi);
        self.eq_hi_r.set_high_shelf(self.fs, 6500.0, hi);
    }

    #[inline]
    fn process(&mut self, in_l: f64, in_r: f64, p: &VocalParams) -> (f64, f64) {
        if self.ctrl_cd == 0 {
            self.update_eq(p);
            self.ctrl_cd = 64;
        }
        self.ctrl_cd -= 1;

        // 1. Room Early Reflections & Position X/Y
        let pos_x = p.bipolar(K::ROOM_X); // -1..+1
        let pos_y = p.v(K::ROOM_Y); // 0 = close, 1 = far
        let room_size = 0.35 + 0.65 * p.v(K::ROOM_SIZE);
        let refl_gain = p.v(K::ROOM_GAIN) * (0.45 + 0.85 * pos_y);

        let pan_ang = (pos_x * 0.5 + 0.5) * (PI * 0.5);
        let direct_g = 1.0 - 0.30 * pos_y;
        let dl = in_l * (pan_ang.cos() * 1.4142).clamp(0.25, 1.25) * direct_g;
        let dr = in_r * (pan_ang.sin() * 1.4142).clamp(0.25, 1.25) * direct_g;

        let rmask = self.room_buf_l.len() - 1;
        self.room_buf_l[self.room_pos] = dl;
        self.room_buf_r[self.room_pos] = dr;

        let tap = |buf: &[f64], pos: usize, ms: f64, fs: f64, mask: usize| -> f64 {
            let d = ((ms * 0.001 * fs) as usize).clamp(1, mask - 1);
            buf[pos.wrapping_sub(d) & mask]
        };
        let er_l = 0.42 * tap(&self.room_buf_l, self.room_pos, 7.3 * room_size, self.fs, rmask)
            + 0.33 * tap(&self.room_buf_r, self.room_pos, 13.7 * room_size, self.fs, rmask)
            + 0.25 * tap(&self.room_buf_l, self.room_pos, 21.1 * room_size, self.fs, rmask);
        let er_r = 0.42 * tap(&self.room_buf_r, self.room_pos, 8.1 * room_size, self.fs, rmask)
            + 0.33 * tap(&self.room_buf_l, self.room_pos, 14.9 * room_size, self.fs, rmask)
            + 0.25 * tap(&self.room_buf_r, self.room_pos, 22.9 * room_size, self.fs, rmask);
        self.room_pos = (self.room_pos + 1) & rmask;

        let mut xl = dl + er_l * refl_gain;
        let mut xr = dr + er_r * refl_gain;

        // 2. Post-Room 3-Band EQ + Low Shelf
        xl = self.eq_hi_l.process(self.eq_mi_l.process(self.eq_lo_l.process(self.eq_ls_l.process(xl))));
        xr = self.eq_hi_r.process(self.eq_mi_r.process(self.eq_lo_r.process(self.eq_ls_r.process(xr))));

        // 3. Soft-Knee Vocal Compressor
        let comp = p.v(K::COMP_AMT);
        if comp > 0.001 {
            let det = xl.abs().max(xr.abs());
            let atk = 1.0 - (-1.0 / (0.008 * self.fs)).exp();
            let rel = 1.0 - (-1.0 / (0.095 * self.fs)).exp();
            let coeff = if det > self.comp_env { atk } else { rel };
            self.comp_env += (det - self.comp_env) * coeff;

            let thresh = 0.42 - 0.26 * comp; // 0.42 down to 0.16
            let ratio = 1.0 + 4.0 * comp;
            let gr = if self.comp_env > thresh {
                let over = self.comp_env / thresh.max(1e-4);
                over.powf(1.0 / ratio - 1.0)
            } else {
                1.0
            };
            let makeup = 1.0 + 0.35 * comp;
            let g = gr * makeup;
            xl *= g;
            xr *= g;
        }

        // 4. Studio FDN Reverb (pre-delay + 4-channel Hadamard FDN)
        let wet = p.v(K::REV_WET);
        if wet > 0.001 {
            let pmask = self.pre_l.len() - 1;
            self.pre_l[self.pre_pos] = xl;
            self.pre_r[self.pre_pos] = xr;
            let pre_samps = ((p.v(K::REV_PRE) * 0.08 * self.fs) as usize).clamp(1, pmask - 1);
            let pl = self.pre_l[self.pre_pos.wrapping_sub(pre_samps) & pmask];
            let pr = self.pre_r[self.pre_pos.wrapping_sub(pre_samps) & pmask];
            self.pre_pos = (self.pre_pos + 1) & pmask;

            let rt60 = 0.35 + 4.0 * p.v(K::REV_DECAY);
            let mut r = [0.0; 4];
            for i in 0..4 {
                let len = self.fdn_buf[i].len();
                let raw = self.fdn_buf[i][self.fdn_pos[i]];
                // Air absorption damping
                self.fdn_lp[i] = 0.68 * raw + 0.32 * self.fdn_lp[i];
                let fb = 10.0_f64.powf(-3.0 * (len as f64 / self.fs) / rt60).min(0.96);
                r[i] = self.fdn_lp[i] * fb;
            }
            // Orthogonal 4x4 Hadamard mixing matrix (scale 0.5)
            let m0 = 0.5 * (r[0] + r[1] + r[2] + r[3]);
            let m1 = 0.5 * (r[0] - r[1] + r[2] - r[3]);
            let m2 = 0.5 * (r[0] + r[1] - r[2] - r[3]);
            let m3 = 0.5 * (r[0] - r[1] - r[2] + r[3]);
            let ins = [pl * 0.5, pr * 0.5, pl * 0.5, pr * 0.5];
            let mixed = [m0 + ins[0], m1 + ins[1], m2 + ins[2], m3 + ins[3]];
            for i in 0..4 {
                self.fdn_buf[i][self.fdn_pos[i]] = mixed[i];
                self.fdn_pos[i] += 1;
                if self.fdn_pos[i] >= self.fdn_buf[i].len() {
                    self.fdn_pos[i] = 0;
                }
            }
            let rev_l = 0.45 * (r[0] + r[2]);
            let rev_r = 0.45 * (r[1] + r[3]);
            xl = xl * (1.0 - 0.35 * wet) + rev_l * wet;
            xr = xr * (1.0 - 0.35 * wet) + rev_r * wet;
        }

        (xl, xr)
    }
}

// ───────────────────────── VocalSynth
/// Pure-Rust Physical Modeling Human Voice Synthesizer implementing `PmsInstrument`.
pub struct VocalSynth {
    fs: f64,
    kind: VocalVoiceKind,
    pub params: VocalParams,
    wear: Wear,
    a4_hz: f64,
    micro_cents: [f64; 12],
    pitch_bend_semis: f64,
    bend_range: f64,
    sustain_pedal: bool,
    channel_pressure_v: f64,
    active_phoneme: Option<Phoneme>,
    voices: Vec<VocalVoice>,
    voice_age_counter: u64,
    fx: VocalFxStrip,
    last_tract_profile: [f32; 16],
}

impl VocalSynth {
    pub fn new(kind: VocalVoiceKind, sample_rate: f64, seed: u64) -> Self {
        let fs = sample_rate.clamp(22_050.0, 192_000.0);
        let params = VocalParams::for_kind(kind);
        let voices = (0..MAX_VOICES)
            .map(|i| VocalVoice::new(fs, i, seed))
            .collect();
        let mut s = Self {
            fs,
            kind,
            params,
            wear: Wear::default(),
            a4_hz: 440.0,
            micro_cents: [0.0; 12],
            pitch_bend_semis: 0.0,
            bend_range: 2.0,
            sustain_pedal: false,
            channel_pressure_v: 0.0,
            active_phoneme: None,
            voices,
            voice_age_counter: 0,
            fx: VocalFxStrip::new(fs),
            last_tract_profile: [0.35; 16],
        };
        s.last_tract_profile = s.voices[0].tract.profile_16();
        s
    }

    pub fn kind(&self) -> VocalVoiceKind {
        self.kind
    }

    /// Select a vocal mode directly.
    pub fn set_vocal_mode(&mut self, mode: VocalMode) {
        self.params.values[K::VOCAL_MODE as usize] = mode.to_norm();
    }

    pub fn vocal_mode(&self) -> VocalMode {
        VocalMode::from_norm(self.params.v(K::VOCAL_MODE))
    }

    /// Set the active phoneme for immediate articulation & coarticulation.
    pub fn set_phoneme(&mut self, phoneme: Phoneme) {
        self.active_phoneme = Some(phoneme);
        self.params.values[K::PHONEME_SEL as usize] = phoneme.to_norm();
        let coart = 0.035 + 0.07 * (1.0 - self.params.v(K::PHON_TIME));
        for v in &mut self.voices {
            if v.active {
                v.set_immediate_phoneme(phoneme, coart);
            }
        }
    }

    /// Set the active phoneme with an explicit duration (seconds) before advancing to queued phonemes.
    pub fn set_phoneme_for(&mut self, phoneme: Phoneme, duration_s: f64) {
        self.set_phoneme(phoneme);
        let dur = duration_s.clamp(0.03, 4.0);
        for v in &mut self.voices {
            if v.active {
                v.phoneme_dur = dur;
            }
        }
    }

    /// Return to continuous `vowel_x` / `vowel_y` morph mode.
    pub fn clear_phoneme_override(&mut self) {
        self.active_phoneme = None;
        for v in &mut self.voices {
            v.using_phoneme_override = false;
        }
    }

    /// Enqueue a sequence of phonemes onto active voices (zero audio-thread heap allocation).
    pub fn queue_phoneme(&mut self, event: PhonemeEvent) {
        self.active_phoneme = Some(event.phoneme);
        for v in &mut self.voices {
            if v.active {
                v.using_phoneme_override = true;
                v.push_phoneme(event);
            }
        }
    }

    /// Live 16-point normalized vocal tract area profile `[0.0..1.0]` from glottis
    /// (`[0]`) to lips (`[15]`) for the VRIL/Chimera animated midsagittal head visualizer.
    pub fn tract_profile(&self) -> [f32; 16] {
        self.last_tract_profile
    }

    /// Most recent Lindblom/Sussman locus-equation F2 onset frequency (Hz) computed on the lead voice.
    pub fn last_locus_f2_onset(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.last_locus_f2_onset)
            .unwrap_or(0.0)
    }

    /// Current consonant-induced glottal abduction breathiness envelope `[0..1]` on the lead voice.
    pub fn current_abduction_env(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.abduction_env)
            .unwrap_or(0.0)
    }

    /// Current instantaneous F0 (Hz) including micro-prosody on the lead voice.
    pub fn current_f0_hz(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.last_f0_hz)
            .unwrap_or(0.0)
    }

    /// Current fricative constriction resonance frequency (Hz) on the lead voice.
    pub fn current_fric_freq(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.cur_target.fric_freq)
            .unwrap_or(0.0)
    }

    /// Compute effective vocal tract length (cm) from voice archetype + `Gender` (`-1..+1`).
    pub fn effective_tract_cm(&self) -> f64 {
        let base = self.kind.spec().tract_cm;
        let gender = self.params.bipolar(K::GENDER); // -1 -> shorter (-3.5 cm), +1 -> longer (+3.5 cm)
        (base + gender * 3.5).clamp(13.0, 21.5)
    }

    fn apply_phoneme_target(&mut self, phoneme: Phoneme) {
        self.active_phoneme = Some(phoneme);
        let coart = 0.035 + 0.07 * (1.0 - self.params.v(K::PHON_TIME));
        for v in &mut self.voices {
            if v.active {
                v.set_immediate_phoneme(phoneme, coart);
            }
        }
    }

    fn find_voice_slot(&self, note: u8) -> usize {
        // Reuse same note if already active
        if let Some(i) = self.voices.iter().position(|v| v.active && v.note == note) {
            return i;
        }
        // Use first inactive voice
        if let Some(i) = self.voices.iter().position(|v| !v.active) {
            return i;
        }
        // Steal oldest voice
        self.voices
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| v.age)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
}

impl PmsInstrument for VocalSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        self.voice_age_counter += 1;
        let vel = velocity as f64 / 127.0;
        let legato_mode = self.params.v(K::RAP_MODE) > 0.5 || self.params.v(K::PORTAMENTO) > 0.35;
        let existing_gated = self.voices.iter().position(|v| v.active && v.gate);

        let (idx, legato) = if legato_mode {
            if let Some(i) = existing_gated {
                (i, true)
            } else {
                (self.find_voice_slot(note), false)
            }
        } else {
            (self.find_voice_slot(note), false)
        };

        self.voices[idx].trigger(
            note,
            vel,
            self.voice_age_counter,
            legato,
            &self.params,
            &self.wear,
            self.active_phoneme,
        );
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note && v.gate {
                if self.sustain_pedal {
                    v.sustain_held = true;
                } else {
                    v.gate = false;
                }
            }
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            64 => {
                let down = value >= 64;
                if self.sustain_pedal && !down {
                    for v in &mut self.voices {
                        if v.sustain_held {
                            v.sustain_held = false;
                            v.gate = false;
                        }
                    }
                }
                self.sustain_pedal = down;
            }
            120 | 123 => self.panic(),
            _ => {
                if let Some(i) = CONTROLS.iter().position(|c| c.cc == Some(cc)) {
                    self.params.values[i] = norm;
                    if i == K::PHONEME_SEL as usize {
                        let p = Phoneme::from_norm(norm);
                        self.apply_phoneme_target(p);
                    }
                }
            }
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        let norm = (value_14bit.min(16383) as f64 - 8192.0) / 8192.0;
        self.pitch_bend_semis = norm * self.bend_range;
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range = semitones.clamp(0.5, 24.0);
    }

    fn channel_pressure(&mut self, v: f64) {
        self.channel_pressure_v = v.clamp(0.0, 1.0);
    }

    fn poly_pressure(&mut self, note: u8, v: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.poly_pressure_v = v.clamp(0.0, 1.0);
            }
        }
    }

    fn note_bend(&mut self, note: u8, semitones: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_bend_semis = semitones;
            }
        }
    }

    fn note_timbre(&mut self, note: u8, v: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_timbre_v = v.clamp(0.0, 1.0);
            }
        }
    }

    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let ok = self.params.set(id, norm);
        if ok {
            if id == "phoneme" {
                let p = Phoneme::from_norm(norm);
                self.apply_phoneme_target(p);
            } else if id == "vowel_x" || id == "vowel_y" {
                self.clear_phoneme_override();
            }
        }
        ok
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        self.params.get(id)
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4_hz = a4.clamp(380.0, 500.0);
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_cents = cents;
    }

    fn panic(&mut self) {
        self.sustain_pedal = false;
        for v in &mut self.voices {
            v.reset();
        }
        self.fx.reset();
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n_frames = out_l.len().min(out_r.len());
        if n_frames == 0 {
            return;
        }

        let fs = self.fs;
        let fs2 = fs * 2.0;
        let dt = 1.0 / fs;

        let spec = self.kind.spec();
        let mode = VocalMode::from_norm(self.params.v(K::VOCAL_MODE)).profile();
        let w_pitch = self.params.v(K::MODE_PITCH);
        let w_timbre = self.params.v(K::MODE_TIMBRE);
        let w_pron = self.params.v(K::MODE_PRON);

        // SynthV 2 base vocal parameters
        let pitch_delta_semis = self.params.bipolar(K::PITCH_DELTA) * 2.0;
        let vib_env_ctrl = self.params.v(K::VIB_ENV);
        let loudness = self.params.v(K::LOUDNESS);
        let tension = self.params.bipolar(K::TENSION); // -1..+1
        let breath_ctrl = self.params.v(K::BREATHINESS);
        let voicing_ctrl = self.params.v(K::VOICING);
        let tone_shift = (self.params.bipolar(K::TONE_SHIFT) + mode.tilt_delta * w_timbre).clamp(-1.0, 1.0);
        let mouth_open = (self.params.v(K::MOUTH_OPEN) + mode.mouth_delta * w_pron).clamp(0.05, 1.0);
        let rap_mode = self.params.v(K::RAP_MODE);
        let cons_str = (self.params.v(K::CONS_STR) * (1.0 + (mode.consonant_scale - 1.0) * w_pron) * (1.0 + 0.35 * rap_mode))
            .clamp(0.1, 1.6);
        let phon_speed = 0.55 + 1.45 * self.params.v(K::PHON_TIME);

        // Effective vocal tract length (Gender physically scales 13.5..20.5 cm around archetype)
        let tract_cm = self.effective_tract_cm();

        // Wear domains (0.0 when mint -> bit-identical!)
        let wear_exc = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Exciter) };
        let wear_loss = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Loss) };
        let wear_noise = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Noise) };
        let wear_struct = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Structure) };
        let wear_seed = self.wear.seed;

        // Glottal LF Rd coupled to Tension (-1..+1), Loudness, Vocal Mode, and Wear
        // High tension / loudness -> lower Rd (pressed belt, richer upper harmonics)
        // Low tension -> higher Rd (relaxed/breathy)
        let rd_base = (spec.base_rd
            - 0.62 * tension
            - 0.22 * (loudness - 0.5)
            + mode.rd_delta * w_timbre
            + 0.45 * wear_exc)
            .clamp(0.30, 2.50);

        let breath_eff = (breath_ctrl + mode.breath_delta * w_timbre + 0.25 * wear_noise).clamp(0.0, 1.0);
        let growl_eff = (mode.growl * w_timbre + 0.22 * wear_exc).clamp(0.0, 1.0);
        let singer_fmt_eff = (spec.singer_formant + mode.singer_formant_delta * w_timbre + 0.20 * tension.max(0.0))
            .clamp(0.0, 1.15);

        let vib_rate_hz = 3.5 + 5.0 * self.params.v(K::VIB_RATE);
        let port_time = 0.006 + 0.28 * self.params.v(K::PORTAMENTO).powi(2);

        // Choir configuration (1..8 voices)
        let choir_total = (1.0 + self.params.v(K::CHOIR_VOICES) * 7.0).round() as usize;
        let choir_extras = choir_total.saturating_sub(1).min(MAX_CHOIR_EXTRA);
        let choir_sep = self.params.v(K::CHOIR_SEP);

        let vol_gain = self.params.v(K::VOLUME) * (0.28 + 0.92 * loudness) * spec.gain_trim * 0.165;
        let morph_target = PhonemeTarget::from_vowel_morph(self.params.v(K::VOWEL_X), self.params.v(K::VOWEL_Y));

        let mut lead_voice_idx: Option<usize> = None;
        let mut newest_age = 0u64;

        for frame in 0..n_frames {
            let mut mix_l = 0.0_f64;
            let mut mix_r = 0.0_f64;

            for v_idx in 0..self.voices.len() {
                if !self.voices[v_idx].active {
                    continue;
                }

                // Compute base frequency via helper before mutably borrowing voice
                let voice_age = self.voices[v_idx].age;
                if voice_age >= newest_age {
                    newest_age = voice_age;
                    lead_voice_idx = Some(v_idx);
                }

                let a4_ratio = self.a4_hz / 440.0;
                let micro = self.micro_cents;
                let global_bend = self.pitch_bend_semis + pitch_delta_semis;
                let ch_press = self.channel_pressure_v;

                let v = &mut self.voices[v_idx];
                v.note_time += dt;

                // 1. Amplitude envelope (natural vocal onset & release) + phrase-final tail timer
                let atk_tau = if rap_mode > 0.5 { 0.008 } else { 0.022 };
                let rel_tau = if rap_mode > 0.5 { 0.035 } else { 0.085 };
                if v.gate {
                    v.release_time = 0.0;
                    v.amp_env += (1.0 - v.amp_env) * (1.0 - (-dt / atk_tau).exp());
                } else {
                    v.release_time += dt;
                    v.amp_env *= (-dt / rel_tau).exp();
                    if v.amp_env < 1e-4 {
                        v.active = false;
                        continue;
                    }
                }

                // 2. Phoneme Queue, Locus Equations, Anticipatory Lip-Rounding & C² Coarticulation
                if v.using_phoneme_override {
                    v.phoneme_elapsed += dt * phon_speed;
                    if v.q_len > 0 && v.phoneme_elapsed >= v.phoneme_dur {
                        if let Some(next_ev) = v.pop_phoneme() {
                            let upcoming = v.peek_phoneme().map(|e| e.phoneme);
                            let coart = (0.045 / phon_speed * v.retake_dur_scale).clamp(0.015, 0.20);
                            v.transition_to_phoneme(next_ev.phoneme, coart, upcoming);
                            v.phoneme_dur = (next_ev.duration_s * v.retake_dur_scale).clamp(0.04, 4.0);
                        }
                    }
                    if v.coart_t < 1.0 {
                        v.coart_t = (v.coart_t + dt / v.coart_dur).min(1.0);
                        let s = smoothstep_c2(v.coart_t);
                        v.cur_target = PhonemeTarget::lerp(&v.prev_target, &v.next_target, s);
                    } else {
                        v.cur_target = v.next_target;
                    }
                } else {
                    // Smoothly track continuous vowel_x / vowel_y morph
                    let k_m = 1.0 - (-dt / 0.020).exp();
                    v.cur_target = PhonemeTarget::lerp(&v.cur_target, &morph_target, k_m);
                }

                // Decay consonant-induced glottal abduction breathiness (40–65 ms) & post-stop F0 perturbation (40 ms)
                if v.abduction_env > 1e-4 {
                    v.abduction_env *= (-dt / v.abduction_tau).exp();
                } else {
                    v.abduction_env = 0.0;
                }
                if v.f0_perturb_cents.abs() > 1e-3 {
                    v.f0_perturb_cents *= (-dt / v.f0_perturb_tau).exp();
                } else {
                    v.f0_perturb_cents = 0.0;
                }

                // 3. Pitch glide with natural underdamped human overshoot (Sundberg 1987)
                let omega_p = (2.5 / port_time).clamp(6.0, 260.0);
                let zeta = (0.95 - 0.25 * mode.overshoot * w_pitch).clamp(0.62, 0.98);
                let acc = omega_p * omega_p * (v.pitch_target_midi - v.pitch_midi)
                    - 2.0 * zeta * omega_p * v.pitch_vel;
                v.pitch_vel += acc * dt;
                v.pitch_midi += v.pitch_vel * dt;

                // 4. Natural delayed vibrato (180 ms ramp, suppressed in Rap-Chant mode)
                let vib_target = if v.note_time > 0.18 { 1.0 } else { v.note_time / 0.18 };
                v.vib_delay_env += (vib_target - v.vib_delay_env) * (1.0 - (-dt / 0.12).exp());
                v.vib_phase = (v.vib_phase + vib_rate_hz * dt) % 1.0;
                let vib_depth_semis = (vib_env_ctrl + 0.35 * (ch_press + v.poly_pressure_v))
                    * 0.55
                    * (1.0 + (mode.vib_scale - 1.0) * w_pitch)
                    * (1.0 - 0.85 * rap_mode);
                let vib_semis = (TWO_PI * v.vib_phase).sin() * vib_depth_semis * v.vib_delay_env;

                // Rap-chant speech intonation: slight downward prosodic declination over syllable
                let rap_declin = -rap_mode * (v.note_time * 1.4).min(1.6);

                // Micro-prosody (House & Fairbanks 1953): intrinsic vowel F0 + post-stop F0 onset shift
                let micro_prosody_semis = (v.cur_target.intrinsic_f0_cents + v.f0_perturb_cents) / 100.0;

                let midi_now = v.pitch_midi
                    + global_bend
                    + v.note_bend_semis
                    + vib_semis
                    + rap_declin
                    + micro_prosody_semis
                    + v.retake_pitch_cents / 100.0;
                let pc = (midi_now.round() as i32).rem_euclid(12) as usize;
                let f0_hz = midi_to_hz(midi_now + micro[pc] / 100.0) * a4_ratio;
                v.last_f0_hz = f0_hz;

                // Plosive closure & burst release envelope
                let mut plosive_gate = 1.0;
                let mut plosive_burst = 0.0;
                if v.cur_target.plosive {
                    let t_p = v.phoneme_elapsed;
                    if t_p < 0.032 {
                        // Oral closure: damp oral output while pressure builds
                        plosive_gate = 0.12 + 0.18 * v.cur_target.voicing;
                    } else if t_p < 0.068 {
                        // Burst transient release
                        let bt = (t_p - 0.032) / 0.036;
                        plosive_burst = v.cur_target.burst_strength * cons_str * (-bt * 4.5).exp();
                    }
                }

                // 5. Update vocal tract geometry every 32 samples (control rate)
                if v.tract.ctrl_countdown == 0 {
                    let m_open = (mouth_open + (v.note_timbre_v - 0.5) * 0.35).clamp(0.05, 1.0);
                    v.tract.update_geometry(
                        &v.cur_target,
                        tract_cm,
                        m_open,
                        tone_shift,
                        singer_fmt_eff,
                        spec.nasality,
                        f0_hz,
                        wear_loss,
                        wear_struct,
                        wear_seed,
                    );
                    v.cons_svf.set(fs2, v.cur_target.fric_freq, v.cur_target.fric_q);
                    v.tract.ctrl_countdown = 32;
                }
                v.tract.ctrl_countdown -= 1;

                // 6. 2× Oversampled Glottal Source + Vocal Tract Waveguide + Decimation
                //    Includes consonant-induced glottal abduction (+0.35 Rd, +0.28 aspiration)
                //    and subtle phrase-final breathiness/creak onset during release tails.
                let rel_frac = if v.gate {
                    0.0
                } else {
                    (v.release_time / (rel_tau * 1.4)).clamp(0.0, 1.0)
                };
                let rd_v = (rd_base
                    + v.retake_rd_offset
                    - 0.18 * (v.vel - 0.7)
                    + 0.35 * v.abduction_env
                    + 0.22 * rel_frac)
                    .clamp(0.30, 2.50);
                let breath_v = (breath_eff + 0.28 * v.abduction_env + 0.16 * rel_frac).clamp(0.0, 1.0);
                let growl_v = (growl_eff + 0.18 * rel_frac).clamp(0.0, 1.0);
                let voicing_v = (voicing_ctrl * v.cur_target.voicing).clamp(0.0, 1.0);
                let fric_lvl = (v.cur_target.frication * cons_str + plosive_burst).clamp(0.0, 1.8);
                let jit_amt = 0.45 + 0.65 * wear_exc + 0.35 * growl_v;
                let shim_amt = 0.40 + 0.70 * wear_exc + 0.45 * growl_v;

                let (g0, _) = v.glottis.step(fs2, f0_hz, rd_v, voicing_v, breath_v, growl_v, jit_amt, shim_amt);
                let f0_n = if fric_lvl > 0.001 {
                    v.cons_svf.process_bp(v.cons_rng.next_bipolar()) * fric_lvl * 0.55
                } else {
                    0.0
                };
                let s0 = v.tract.process_sample(g0 * plosive_gate, f0_n, v.cur_target.constriction_pos, breath_v);

                let (g1, _) = v.glottis.step(fs2, f0_hz, rd_v, voicing_v, breath_v, growl_v, jit_amt, shim_amt);
                let f1_n = if fric_lvl > 0.001 {
                    v.cons_svf.process_bp(v.cons_rng.next_bipolar()) * fric_lvl * 0.55
                } else {
                    0.0
                };
                let s1 = v.tract.process_sample(g1 * plosive_gate, f1_n, v.cur_target.constriction_pos, breath_v);

                let primary = v.decimator.decimate(s0, s1) * v.amp_env * (0.45 + 0.55 * v.vel);

                // 7. Optional Choir Ensemble Strands (choir_voices 2..8 with stereo seating separation)
                if choir_extras == 0 {
                    mix_l += primary;
                    mix_r += primary;
                } else {
                    let norm_choir = 1.0 / ((1.0 + choir_extras as f64).sqrt());
                    mix_l += primary * norm_choir;
                    mix_r += primary * norm_choir;

                    let update_choir_filters = v.choir_ctrl_cd == 0;
                    if update_choir_filters {
                        v.choir_ctrl_cd = 32;
                    }
                    v.choir_ctrl_cd -= 1;

                    let len_scale = 17.0 / tract_cm;
                    for c_i in 0..choir_extras {
                        let strand = &mut v.choir[c_i];
                        if update_choir_filters {
                            // Seat singers symmetrically left & right according to choir_seating_separation
                            let sign = if c_i % 2 == 0 { -1.0 } else { 1.0 };
                            let rank = ((c_i / 2) + 1) as f64 / ((choir_extras + 1) / 2).max(1) as f64;
                            let pan = (sign * rank * choir_sep).clamp(-1.0, 1.0);
                            let ang = (pan * 0.5 + 0.5) * (PI * 0.5);
                            strand.pan_l = ang.cos() * 1.4142;
                            strand.pan_r = ang.sin() * 1.4142;

                            let sc = len_scale * strand.tract_scale;
                            for f_k in 0..3 {
                                let fh = (v.cur_target.formants[f_k] * sc).clamp(180.0, fs * 0.42);
                                let q = (fh / v.cur_target.bandwidths[f_k].max(50.0)).clamp(2.2, 14.0);
                                strand.formants[f_k].set(fs, fh, q);
                            }
                        }

                        strand.vib_phase = (strand.vib_phase + (vib_rate_hz * (0.92 + 0.03 * c_i as f64)) * dt) % 1.0;
                        let cvib = (TWO_PI * strand.vib_phase).sin() * vib_depth_semis * 0.85 * v.vib_delay_env;
                        let cf0 = f0_hz * strand.detune_ratio * 2.0_f64.powf(cvib / 12.0);
                        let (cg, _) = strand.glottis.step(fs, cf0, rd_v, voicing_v, breath_eff, growl_eff * 0.5, 0.6, 0.5);
                        let cs = (strand.formants[0].process_bp(cg)
                            + 0.70 * strand.formants[1].process_bp(cg)
                            + 0.38 * strand.formants[2].process_bp(cg))
                            * v.amp_env
                            * (0.45 + 0.55 * v.vel)
                            * norm_choir
                            * 0.85;
                        mix_l += cs * strand.pan_l;
                        mix_r += cs * strand.pan_r;
                    }
                }
            }

            // Apply master gain & SynthV 2 Channel FX Strip
            let (fx_l, fx_r) = self.fx.process(mix_l * vol_gain, mix_r * vol_gain, &self.params);

            // Transparent soft safety limiter above 0.82 (0 clips)
            let soft = |x: f64| -> f32 {
                let y = if x.abs() > 0.82 {
                    x.signum() * (0.82 + 0.16 * ((x.abs() - 0.82) / 0.16).tanh())
                } else {
                    x
                };
                y.clamp(-0.99, 0.99) as f32
            };
            out_l[frame] = soft(fx_l);
            out_r[frame] = soft(fx_r);
        }

        // Update live 16-point vocal tract profile for midsagittal visualizer
        if let Some(idx) = lead_voice_idx {
            self.last_tract_profile = self.voices[idx].tract.profile_16();
        }
    }
}

// ───────────────────────── Unit Tests & Acoustic Verification
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::fft_in_place;

    /// Render a sustained note and return `(left, right)` stereo buffers.
    fn render_note(synth: &mut VocalSynth, note: u8, dur_s: f64) -> (Vec<f32>, Vec<f32>) {
        let n = (synth.fs * dur_s) as usize;
        let mut l = vec![0.0_f32; n];
        let mut r = vec![0.0_f32; n];
        synth.note_on(note, 108);
        // Render in 256-sample real-time blocks
        for chunk_start in (0..n).step_by(256) {
            let end = (chunk_start + 256).min(n);
            synth.render(&mut l[chunk_start..end], &mut r[chunk_start..end]);
        }
        (l, r)
    }

    /// Compute magnitude spectrum (Hann-windowed 4096-pt FFT) from the steady tail of a signal.
    fn spectrum_mag(sig: &[f32], fs: f64) -> (Vec<f64>, Vec<f64>) {
        let n = 4096usize;
        let start = sig.len().saturating_sub(n + 512);
        let mut re = vec![0.0_f64; n];
        let mut im = vec![0.0_f64; n];
        for i in 0..n {
            let w = 0.5 * (1.0 - (TWO_PI * i as f64 / (n - 1) as f64).cos());
            re[i] = sig.get(start + i).copied().unwrap_or(0.0) as f64 * w;
        }
        fft_in_place(&mut re, &mut im);
        let half = n / 2;
        let mut freqs = Vec::with_capacity(half);
        let mut mags = Vec::with_capacity(half);
        for k in 0..half {
            freqs.push(k as f64 * fs / n as f64);
            mags.push(re[k].hypot(im[k]));
        }
        (freqs, mags)
    }

    fn spectral_centroid(sig: &[f32], fs: f64, f_lo: f64, f_hi: f64) -> f64 {
        let (freqs, mags) = spectrum_mag(sig, fs);
        let mut num = 0.0;
        let mut den = 0.0;
        for (&f, &m) in freqs.iter().zip(mags.iter()) {
            if f >= f_lo && f <= f_hi {
                let p = m * m;
                num += f * p;
                den += p;
            }
        }
        if den > 1e-18 { num / den } else { 0.0 }
    }

    fn band_energy_ratio(sig: &[f32], fs: f64, f_lo: f64, f_hi: f64) -> f64 {
        let (freqs, mags) = spectrum_mag(sig, fs);
        let mut band = 0.0;
        let mut total = 0.0;
        for (&f, &m) in freqs.iter().zip(mags.iter()) {
            let p = m * m;
            total += p;
            if f >= f_lo && f <= f_hi {
                band += p;
            }
        }
        if total > 1e-18 { band / total } else { 0.0 }
    }

    #[test]
    fn all_12_voices_render_clean_gain_staged_at_48k_and_96k() {
        for &fs in &[48_000.0, 96_000.0] {
            for &kind in &VocalVoiceKind::ALL {
                let mut synth = VocalSynth::new(kind, fs, 42);
                let note = kind.default_midi_note();
                let (l, r) = render_note(&mut synth, note, 0.35);

                let mut peak = 0.0_f32;
                let mut max_step = 0.0_f32;
                for i in 0..l.len() {
                    assert!(l[i].is_finite() && r[i].is_finite(), "{kind:?}@{fs} produced non-finite");
                    peak = peak.max(l[i].abs()).max(r[i].abs());
                    if i > 0 {
                        max_step = max_step.max((l[i] - l[i - 1]).abs());
                    }
                }
                let peak_db = 20.0 * (peak as f64).max(1e-9).log10();
                if fs == 48_000.0 {
                    eprintln!("[vocal] {:18?} note={:2} peak={:.4} ({:5.1} dBFS) max_step={:.4}", kind, note, peak, peak_db, max_step);
                }
                assert!(
                    (-14.5..=-5.5).contains(&peak_db),
                    "{kind:?}@{fs}: peak={peak:.4} ({peak_db:.1} dBFS) out of -14..-6 dBFS target"
                );
                assert!(
                    max_step < 0.45,
                    "{kind:?}@{fs}: click detected, max_step={max_step:.4}"
                );
                let prof = synth.tract_profile();
                assert!(prof.iter().all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)));
            }
        }
    }

    #[test]
    fn vowel_intelligibility_ee_ah_oo_distinct_formants() {
        let fs = 48_000.0;
        let measure = |p: Phoneme| -> (f64, f64, f64) {
            let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 7);
            s.set_control("reverb_dry_wet", 0.0);
            s.set_control("room_reflection_gain", 0.0);
            s.set_control("vibrato_env", 0.0);
            s.set_phoneme(p);
            let (l, _) = render_note(&mut s, 50, 0.40); // D3 (~146.8 Hz) gives dense harmonic grid
            let c_all = spectral_centroid(&l, fs, 150.0, 4000.0);
            let c_low = spectral_centroid(&l, fs, 150.0, 1200.0);
            let e_f2_hi = band_energy_ratio(&l, fs, 1800.0, 3200.0);
            (c_all, c_low, e_f2_hi)
        };

        let (c_ee, f1_ee, hi_ee) = measure(Phoneme::IY);
        let (c_ah, f1_ah, hi_ah) = measure(Phoneme::AA);
        let (c_oo, f1_oo, hi_oo) = measure(Phoneme::UW);
        eprintln!(
            "[vowels] /i/ c={c_ee:.1}Hz f1={f1_ee:.1}Hz hi={hi_ee:.4} | /a/ c={c_ah:.1}Hz f1={f1_ah:.1}Hz hi={hi_ah:.4} | /u/ c={c_oo:.1}Hz f1={f1_oo:.1}Hz hi={hi_oo:.4}"
        );

        // /i/ ("ee") has high F2 (~2290 Hz) -> highest overall centroid & 1.8-3.2 kHz energy
        // /a/ ("ah") has high F1 (~730 Hz) -> higher low-band centroid than close vowels /i/ and /u/
        // /u/ ("oo") has low F1 (~300 Hz) and low F2 (~870 Hz) -> lowest overall centroid
        assert!(
            c_ee > c_ah && c_ah > c_oo,
            "Expected centroid /i/ > /a/ > /u/, got ee={c_ee:.1} Hz, ah={c_ah:.1} Hz, oo={c_oo:.1} Hz"
        );
        assert!(
            f1_ah > f1_oo + 120.0,
            "Expected open /a/ low-band centroid > close /u/, got ah={f1_ah:.1} Hz vs oo={f1_oo:.1} Hz"
        );
        assert!(
            hi_ee > hi_oo * 2.2,
            "Expected /i/ F2/F3 band energy >> /u/, got ee={hi_ee:.4} vs oo={hi_oo:.4}"
        );
        let _ = f1_ee;
    }

    #[test]
    fn parameter_physics_gender_tension_breathiness_mouth_choir() {
        let fs = 48_000.0;

        // 1. Gender: shorter tract (gender = -1 -> norm 0.0) shifts centroid upward vs longer tract (gender = +1 -> norm 1.0)
        let mut s_short = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 11);
        s_short.set_control("reverb_dry_wet", 0.0);
        s_short.set_control("gender", 0.0); // 13.5 cm
        let (l_short, _) = render_note(&mut s_short, 60, 0.35);

        let mut s_long = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 11);
        s_long.set_control("reverb_dry_wet", 0.0);
        s_long.set_control("gender", 1.0); // 20.5 cm
        let (l_long, _) = render_note(&mut s_long, 60, 0.35);

        let c_short = spectral_centroid(&l_short, fs, 150.0, 5000.0);
        let c_long = spectral_centroid(&l_long, fs, 150.0, 5000.0);
        assert!(
            c_short > c_long * 1.12,
            "Shorter tract should shift centroid upward: short={c_short:.1} Hz vs long={c_long:.1} Hz"
        );

        // 2. Tension: increases upper-harmonic energy (2–6 kHz)
        let mut s_lax = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 12);
        s_lax.set_control("reverb_dry_wet", 0.0);
        s_lax.set_control("tension", 0.0);
        let (l_lax, _) = render_note(&mut s_lax, 57, 0.35);

        let mut s_tense = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 12);
        s_tense.set_control("reverb_dry_wet", 0.0);
        s_tense.set_control("tension", 1.0);
        let (l_tense, _) = render_note(&mut s_tense, 57, 0.35);

        let e_lax = band_energy_ratio(&l_lax, fs, 2000.0, 6000.0);
        let e_tense = band_energy_ratio(&l_tense, fs, 2000.0, 6000.0);
        assert!(
            e_tense > e_lax * 1.3,
            "Tension should boost 2-6 kHz harmonic energy: tense={e_tense:.4} vs lax={e_lax:.4}"
        );

        // 3. Breathiness: raises high-band aspiration energy (3–10 kHz)
        let mut s_clean = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 13);
        s_clean.set_control("reverb_dry_wet", 0.0);
        s_clean.set_control("breathiness", 0.0);
        let (l_clean, _) = render_note(&mut s_clean, 64, 0.35);

        let mut s_breathy = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 13);
        s_breathy.set_control("reverb_dry_wet", 0.0);
        s_breathy.set_control("breathiness", 0.95);
        let (l_breathy, _) = render_note(&mut s_breathy, 64, 0.35);

        let b_clean = band_energy_ratio(&l_clean, fs, 3000.0, 10000.0);
        let b_breathy = band_energy_ratio(&l_breathy, fs, 3000.0, 10000.0);
        assert!(
            b_breathy > b_clean * 1.25,
            "Breathiness should raise 3-10 kHz aspiration energy: breathy={b_breathy:.4} vs clean={b_clean:.4}"
        );

        // 4. Mouth Opening: brightens F1 & upper band
        let mut s_closed = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 14);
        s_closed.set_control("reverb_dry_wet", 0.0);
        s_closed.set_control("mouth_opening", 0.05);
        let (l_closed, _) = render_note(&mut s_closed, 60, 0.35);

        let mut s_open = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 14);
        s_open.set_control("reverb_dry_wet", 0.0);
        s_open.set_control("mouth_opening", 0.98);
        let (l_open, _) = render_note(&mut s_open, 60, 0.35);

        let c_closed = spectral_centroid(&l_closed, fs, 200.0, 5000.0);
        let c_open = spectral_centroid(&l_open, fs, 200.0, 5000.0);
        assert!(
            c_open > c_closed * 1.08,
            "Mouth opening should brighten spectrum: open={c_open:.1} Hz vs closed={c_closed:.1} Hz"
        );

        // 5. Choir widens stereo Side/Mid ratio
        let sm_ratio = |l: &[f32], r: &[f32]| -> f64 {
            let mut m2 = 0.0;
            let mut s2 = 0.0;
            for (&a, &b) in l.iter().zip(r.iter()) {
                let m = 0.5 * (a as f64 + b as f64);
                let s = 0.5 * (a as f64 - b as f64);
                m2 += m * m;
                s2 += s * s;
            }
            (s2 / m2.max(1e-12)).sqrt()
        };

        let mut s_solo = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 15);
        s_solo.set_control("reverb_dry_wet", 0.0);
        s_solo.set_control("room_reflection_gain", 0.0);
        s_solo.set_control("choir_voices", 0.0);
        let (ls, rs) = render_note(&mut s_solo, 60, 0.35);

        let mut s_choir = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 15);
        s_choir.set_control("reverb_dry_wet", 0.0);
        s_choir.set_control("room_reflection_gain", 0.0);
        s_choir.set_control("choir_voices", 1.0); // 8 voices
        s_choir.set_control("choir_seating_separation", 0.95);
        let (lc, rc) = render_note(&mut s_choir, 60, 0.35);

        let sm_solo = sm_ratio(&ls, &rs);
        let sm_choir = sm_ratio(&lc, &rc);
        assert!(
            sm_choir > sm_solo + 0.10,
            "Choir mode should widen stereo S/M: choir={sm_choir:.4} vs solo={sm_solo:.4}"
        );
    }

    #[test]
    fn controls_roundtrip_modes_retakes_and_wear_contract() {
        let fs = 48_000.0;
        let mut synth = VocalSynth::new(VocalVoiceKind::OperaDiva, fs, 99);

        // 1. controls() round-trip
        for c in synth.controls() {
            assert!(synth.set_control(c.id, 0.42), "Failed to set {}", c.id);
            let got = synth.get_control(c.id).expect("Missing control");
            assert!((got - 0.42).abs() < 1e-9, "Round-trip mismatch on {}", c.id);
        }
        assert!(!synth.set_control("nonexistent_param", 0.5));
        assert!(synth.get_control("nonexistent_param").is_none());

        // 2. VocalMode switching
        for &m in &VocalMode::ALL {
            synth.set_vocal_mode(m);
            assert_eq!(synth.vocal_mode(), m);
        }

        // 3. Retake determinism: same seeds -> bit-identical; different seeds -> audible difference
        let run_retake = |sp: f64, st: f64| -> Vec<f32> {
            let mut s = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 77);
            s.set_control("seed_pitch", sp);
            s.set_control("seed_timbre", st);
            render_note(&mut s, 69, 0.25).0
        };
        let r_a1 = run_retake(0.25, 0.40);
        let r_a2 = run_retake(0.25, 0.40);
        let r_b = run_retake(0.85, 0.90);
        assert_eq!(r_a1, r_a2, "Identical retake seeds must be bit-identical");
        let retake_diff: f64 = r_a1.iter().zip(r_b.iter()).map(|(&a, &b)| (a as f64 - b as f64).abs()).sum();
        assert!(retake_diff > 1.0, "Different retake seeds must produce variation");

        // 4. Wear(0.0) bit-identity & Wear(0.7) audible difference
        let mut s_mint1 = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 123);
        let mut s_mint2 = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 123);
        s_mint2.set_wear(Wear::new(0.0, 999));
        let (lm1, rm1) = render_note(&mut s_mint1, 62, 0.25);
        let (lm2, rm2) = render_note(&mut s_mint2, 62, 0.25);
        assert_eq!(lm1, lm2, "Wear(0.0) left channel must be bit-identical");
        assert_eq!(rm1, rm2, "Wear(0.0) right channel must be bit-identical");

        let mut s_worn = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 123);
        s_worn.set_wear(Wear::new(0.7, 999));
        let (lw, _) = render_note(&mut s_worn, 62, 0.25);
        let wear_diff: f64 = lm1.iter().zip(lw.iter()).map(|(&a, &b)| (a as f64 - b as f64).abs()).sum();
        assert!(wear_diff > 1.0, "Wear(0.7) must produce clear audible difference, diff={wear_diff}");
    }

    #[test]
    fn phoneme_sequence_coarticulation_and_consonants() {
        let fs = 48_000.0;
        let mut s = VocalSynth::new(VocalVoiceKind::RapChant, fs, 55);
        s.note_on(57, 110);
        for &p in &[Phoneme::S, Phoneme::AA, Phoneme::T, Phoneme::IY, Phoneme::M, Phoneme::UW, Phoneme::BR] {
            s.queue_phoneme(PhonemeEvent { phoneme: p, duration_s: 0.08, strength: 0.85 });
        }
        let mut l = vec![0.0_f32; (fs * 0.65) as usize];
        let mut r = vec![0.0_f32; l.len()];
        for start in (0..l.len()).step_by(256) {
            let end = (start + 256).min(l.len());
            s.render(&mut l[start..end], &mut r[start..end]);
        }
        let peak = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(peak > 0.05 && peak < 0.99 && l.iter().all(|x| x.is_finite()), "Phoneme sequence peak={peak}");
    }

    #[test]
    fn locus_equations_and_anticipatory_lip_rounding() {
        let fs = 48_000.0;

        // 1. Verify exact Lindblom/Sussman locus equation values
        let f2_aa = Phoneme::AA.target().formants[1]; // 1090 Hz
        let f2_iy = Phoneme::IY.target().formants[1]; // 2290 Hz
        let p_aa = Phoneme::P.locus_f2_onset(Phoneme::AA).unwrap();
        let t_aa = Phoneme::T.locus_f2_onset(Phoneme::AA).unwrap();
        let k_iy = Phoneme::K.locus_f2_onset(Phoneme::IY).unwrap();
        assert!((p_aa - (0.72 * f2_aa + 450.0)).abs() < 1e-6);
        assert!((t_aa - (0.42 * f2_aa + 1150.0)).abs() < 1e-6);
        assert!((k_iy - (0.85 * f2_iy + 300.0)).abs() < 1e-6);
        assert!(t_aa > p_aa + 300.0, "Alveolar T->AA locus ({t_aa}) must exceed bilabial P->AA ({p_aa})");

        // 2. Verify live engine applies locus F2 onset during C -> V transition
        let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 21);
        s.set_phoneme(Phoneme::T);
        s.note_on(55, 100);
        let mut l = vec![0.0_f32; 2048];
        let mut r = vec![0.0_f32; 2048];
        s.render(&mut l, &mut r);
        s.set_phoneme(Phoneme::AA);
        s.render(&mut l, &mut r);
        assert!(
            (s.last_locus_f2_onset() - t_aa).abs() < 1e-6,
            "Expected live locus F2 onset {t_aa}, got {}",
            s.last_locus_f2_onset()
        );

        // 3. Verify anticipatory lip-rounding (Öhman 1966): /s/ before /u/ has -18% lower frication freq than /s/ before /i/
        let mut s_unrounded = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 31);
        s_unrounded.set_control("reverb_dry_wet", 0.0);
        s_unrounded.set_phoneme(Phoneme::S);
        s_unrounded.note_on(67, 100);
        s_unrounded.queue_phoneme(PhonemeEvent { phoneme: Phoneme::IY, duration_s: 0.25, strength: 0.9 });
        let mut lu = vec![0.0_f32; 4096];
        let mut ru = vec![0.0_f32; 4096];
        s_unrounded.render(&mut lu, &mut ru);
        let fric_unrounded = s_unrounded.current_fric_freq();

        let mut s_rounded = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 31);
        s_rounded.set_control("reverb_dry_wet", 0.0);
        s_rounded.set_phoneme(Phoneme::S);
        s_rounded.note_on(67, 100);
        s_rounded.queue_phoneme(PhonemeEvent { phoneme: Phoneme::UW, duration_s: 0.25, strength: 0.9 });
        let mut lr = vec![0.0_f32; 4096];
        let mut rr = vec![0.0_f32; 4096];
        s_rounded.render(&mut lr, &mut rr);
        let fric_rounded = s_rounded.current_fric_freq();

        assert!(
            (fric_rounded / fric_unrounded - 0.82).abs() < 0.02,
            "Expected -18% anticipatory rounding on S->UW: rounded={fric_rounded:.1} Hz vs unrounded={fric_unrounded:.1} Hz"
        );
    }

    #[test]
    fn post_voiceless_glottal_abduction_breathiness_spike() {
        let fs = 48_000.0;

        // Compare P -> AA (voiceless stop -> vowel) vs B -> AA (voiced stop -> vowel)
        let mut s_voiceless = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 41);
        s_voiceless.set_control("reverb_dry_wet", 0.0);
        s_voiceless.set_control("breathiness", 0.05);
        s_voiceless.set_phoneme(Phoneme::P);
        s_voiceless.note_on(60, 105);
        let mut l0 = vec![0.0_f32; 1024];
        let mut r0 = vec![0.0_f32; 1024];
        s_voiceless.render(&mut l0, &mut r0);

        s_voiceless.set_phoneme(Phoneme::AA);
        let abd_onset = s_voiceless.current_abduction_env();
        assert!(abd_onset > 0.99, "Expected abduction spike=1.0 after P->AA, got {abd_onset}");

        // Render 45 ms of post-release vowel (capturing the glottal re-adduction breathiness window)
        let n_win = (fs * 0.045) as usize;
        let mut l_vl = vec![0.0_f32; n_win];
        let mut r_vl = vec![0.0_f32; n_win];
        s_voiceless.render(&mut l_vl, &mut r_vl);
        let abd_after_45ms = s_voiceless.current_abduction_env();
        assert!(
            (0.30..=0.55).contains(&abd_after_45ms),
            "Expected exponential abduction decay (~0.44 at 45 ms with tau=55 ms), got {abd_after_45ms:.4}"
        );

        // Compare with voiced B -> AA (no voiceless abduction spike)
        let mut s_voiced = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 41);
        s_voiced.set_control("reverb_dry_wet", 0.0);
        s_voiced.set_control("breathiness", 0.05);
        s_voiced.set_phoneme(Phoneme::B);
        s_voiced.note_on(60, 105);
        s_voiced.render(&mut l0, &mut r0);
        s_voiced.set_phoneme(Phoneme::AA);
        assert!(
            s_voiced.current_abduction_env() < 0.01,
            "Voiced stop B->AA should not trigger voiceless abduction spike"
        );
    }

    #[test]
    fn micro_prosody_intrinsic_vowel_f0_and_post_stop_perturbation() {
        let fs = 48_000.0;

        // 1. Intrinsic vowel F0 (House & Fairbanks 1953): /i/ (+18c) and /u/ (+18c) > /a/ (-8c)
        let measure_f0 = |p: Phoneme| -> f64 {
            let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 61);
            s.set_control("vibrato_env", 0.0);
            s.set_control("mode_pitch", 0.0);
            s.set_phoneme(p);
            s.note_on(60, 100);
            let mut l = vec![0.0_f32; (fs * 0.25) as usize];
            let mut r = vec![0.0_f32; l.len()];
            s.render(&mut l, &mut r);
            s.current_f0_hz()
        };

        let f0_iy = measure_f0(Phoneme::IY);
        let f0_uw = measure_f0(Phoneme::UW);
        let f0_aa = measure_f0(Phoneme::AA);
        let cents_iy_aa = 1200.0 * (f0_iy / f0_aa).log2();
        let cents_uw_aa = 1200.0 * (f0_uw / f0_aa).log2();
        assert!(
            (22.0..=30.0).contains(&cents_iy_aa) && (22.0..=30.0).contains(&cents_uw_aa),
            "Expected ~26c intrinsic vowel F0 lift for /i, u/ over /a/, got iy={cents_iy_aa:.2}c, uw={cents_uw_aa:.2}c"
        );

        // 2. Post-voiceless stop (T->EH: +25c) vs post-voiced stop (D->EH: -12c) F0 onset perturbation
        //    (using neutral mid vowel EH with 0c intrinsic shift to isolate the stop F0 perturbation)
        let measure_post_stop_f0 = |stop: Phoneme| -> (f64, f64) {
            let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 62);
            s.set_control("vibrato_env", 0.0);
            s.set_control("mode_pitch", 0.0);
            s.set_phoneme(stop);
            s.note_on(60, 100);
            let mut l = vec![0.0_f32; (fs * 0.15) as usize];
            let mut r = vec![0.0_f32; l.len()];
            s.render(&mut l, &mut r);
            s.set_phoneme(Phoneme::EH);
            let mut l_onset = vec![0.0_f32; 64];
            let mut r_onset = vec![0.0_f32; 64];
            s.render(&mut l_onset, &mut r_onset);
            let f0_onset = s.current_f0_hz();
            let mut l_tail = vec![0.0_f32; (fs * 0.25) as usize];
            let mut r_tail = vec![0.0_f32; l_tail.len()];
            s.render(&mut l_tail, &mut r_tail);
            let f0_settled = s.current_f0_hz();
            (f0_onset, f0_settled)
        };

        let (f0_t_on, f0_t_set) = measure_post_stop_f0(Phoneme::T);
        let (f0_d_on, f0_d_set) = measure_post_stop_f0(Phoneme::D);
        let t_lift_cents = 1200.0 * (f0_t_on / f0_t_set).log2();
        let d_dip_cents = 1200.0 * (f0_d_on / f0_d_set).log2();
        assert!(
            (20.0..=27.0).contains(&t_lift_cents) && (-14.0..=-8.0).contains(&d_dip_cents),
            "Expected post-T F0 lift (+25c) and post-D dip (-12c), got T={t_lift_cents:.2}c, D={d_dip_cents:.2}c"
        );
    }
}
