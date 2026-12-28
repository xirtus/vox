//! Zero-dependency real-speaker physical voice catalog loader (`models/vox_cast_real_818.csv`).
//!
//! Each entry stores derived physical vocal-tract parameters fitted from real
//! `CC0-1.0` (`GLOBE`, `LibriVox character voices`) or `CC BY 4.0` (`LibriTTS-R`)
//! recordings — zero raw audio, zero personal names, zero neural weights.

use crate::morph::{morph_controls, MorphSpec};
use crate::sing::Body;
use chimera_biomechanics::controls::Controls;
use std::path::Path;

/// One real speaker fitted onto the continuous `vox-body` physical manifold.
#[derive(Clone, Debug, PartialEq)]
pub struct CastVoice {
    pub id: String,
    pub source: String,
    pub license: String,
    pub accent: String,
    pub gender: String,
    pub style: String,
    pub spec: MorphSpec,
    pub comfort_midi: f64,
}

impl CastVoice {
    /// Materializes this fitted real speaker as an anchor [`Body`] + physical [`Controls`].
    #[must_use]
    pub fn materialize(&self) -> (Body, Controls) {
        morph_controls(self.spec)
    }
}

/// Collection of real-speaker physical voices loaded from CSV.
#[derive(Clone, Debug, Default)]
pub struct CastCatalog {
    pub voices: Vec<CastVoice>,
}

const HEADER: &str = "id,source,license,accent,gender,style,register,tract_scale,brightness,breathiness,vibrato,comfort_midi";

impl CastCatalog {
    /// Parses a `vox_cast_real_*.csv` catalog strictly, rejecting corrupt rows.
    pub fn parse_csv(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        let hdr = lines.next().ok_or("empty cast CSV")?.trim();
        if hdr != HEADER {
            return Err(format!("unexpected cast CSV header: {hdr}"));
        }
        let mut voices = Vec::new();
        for (i, line) in lines.enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() != 12 {
                return Err(format!("line {}: expected 12 columns, got {}", i + 2, cols.len()));
            }
            let num = |idx: usize, name: &str| -> Result<f64, String> {
                let v: f64 = cols[idx]
                    .parse()
                    .map_err(|_| format!("line {}: bad {name} '{}'", i + 2, cols[idx]))?;
                if !v.is_finite() {
                    return Err(format!("line {}: non-finite {name}", i + 2));
                }
                Ok(v)
            };
            let register = num(6, "register")?;
            let tract_scale = num(7, "tract_scale")?;
            let brightness = num(8, "brightness")?;
            let breathiness = num(9, "breathiness")?;
            let vibrato = num(10, "vibrato")?;
            let comfort_midi = num(11, "comfort_midi")?;
            if !(0.0..=1.0).contains(&register) {
                return Err(format!("line {}: register {register} out of [0, 1]", i + 2));
            }
            voices.push(CastVoice {
                id: cols[0].to_string(),
                source: cols[1].to_string(),
                license: cols[2].to_string(),
                accent: cols[3].to_string(),
                gender: cols[4].to_string(),
                style: cols[5].to_string(),
                spec: MorphSpec {
                    register,
                    tract_scale,
                    brightness,
                    breathiness,
                    vibrato,
                },
                comfort_midi,
            });
        }
        Ok(Self { voices })
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse_csv(&text)
    }

    #[must_use]
    pub fn by_id(&self, id: &str) -> Option<&CastVoice> {
        self.voices.iter().find(|v| v.id.eq_ignore_ascii_case(id))
    }

    #[must_use]
    pub fn filter(&self, accent: Option<&str>, gender: Option<&str>, cc0_only: bool) -> Vec<&CastVoice> {
        self.voices
            .iter()
            .filter(|v| !cc0_only || v.license == "CC0-1.0")
            .filter(|v| accent.is_none_or(|a| v.accent.contains(&a.to_ascii_lowercase())))
            .filter(|v| gender.is_none_or(|g| v.gender.eq_ignore_ascii_case(g)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cast_csv_parses_filters_and_rejects_bad_rows() {
        let csv = format!(
            "{HEADER}\n\
             globe_001,globe,CC0-1.0,scottish,male,neutral,0.2200,1.0300,0.1200,-0.0500,10.50,48.7\n\
             lt_1272,libritts_r,CC BY 4.0,english,female,read,0.7800,0.9600,0.2500,0.1000,13.20,63.3\n"
        );
        let cat = CastCatalog::parse_csv(&csv).unwrap();
        assert_eq!(cat.voices.len(), 2);
        assert_eq!(cat.filter(Some("scot"), None, true).len(), 1);
        assert_eq!(cat.filter(None, Some("female"), true).len(), 0);
        assert_eq!(cat.by_id("lt_1272").unwrap().accent, "english");
        let (b, c) = cat.by_id("globe_001").unwrap().materialize();
        assert!(b.name == "baritone" || b.name == "bass" || b.name == "tenor");
        assert!(c.values().iter().all(|v| v.is_finite()));
        assert!(CastCatalog::parse_csv("bad,header").is_err());
        assert!(CastCatalog::parse_csv(&format!("{HEADER}\na,b,c")).is_err());
        assert!(CastCatalog::parse_csv(&format!(
            "{HEADER}\nx,globe,CC0-1.0,us,male,neutral,1.5,1.0,0.0,0.0,10.0,55.0"
        ))
        .is_err());
    }
}
