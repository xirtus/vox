//! Zero-dependency acoustic health and timbre oracle for simulated singers.
//!
//! Catches silent renders, NaN/Inf, DC drift, hard clipping, unharmonic buzz,
//! and collapsed register timbre across the entire `BODIES` roster.

use crate::sing::RATE;
use std::f64::consts::TAU;

/// Measured acoustic health metrics for a sung audio buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceHealth {
    pub rms: f64,
    pub peak: f64,
    pub dc_offset: f64,
    pub crest_db: f64,
    pub non_finite: usize,
    pub clipped: usize,
    /// Peak normalized autocorrelation in a voiced window (`0..=1`).
    pub harmonicity_r: f64,
    /// Energy-weighted spectral centroid of the voiced window, Hz.
    pub centroid_hz: f64,
}

impl VoiceHealth {
    /// Measures health across `audio`, inspecting `[voiced_start_s, voiced_end_s]`
    /// for pitch periodicity (`near_hz` optional) and spectral centroid.
    #[must_use]
    pub fn measure(audio: &[f32], voiced_start_s: f64, voiced_end_s: f64, near_hz: f64) -> Self {
        if audio.is_empty() {
            return Self {
                rms: 0.0,
                peak: 0.0,
                dc_offset: 0.0,
                crest_db: 0.0,
                non_finite: 0,
                clipped: 0,
                harmonicity_r: 0.0,
                centroid_hz: 0.0,
            };
        }
        let mut sum = 0.0_f64;
        let mut sq = 0.0_f64;
        let mut peak = 0.0_f64;
        let mut non_finite = 0usize;
        let mut clipped = 0usize;
        for &s in audio {
            if !s.is_finite() {
                non_finite += 1;
                continue;
            }
            let x = f64::from(s);
            let ax = x.abs();
            if ax > peak {
                peak = ax;
            }
            if ax >= 0.999 {
                clipped += 1;
            }
            sum += x;
            sq += x * x;
        }
        let valid = audio.len().saturating_sub(non_finite).max(1) as f64;
        let dc_offset = sum / valid;
        let rms = (sq / valid).sqrt();
        let crest_db = if rms > 1e-12 && peak > 1e-12 {
            20.0 * (peak / rms).log10()
        } else {
            0.0
        };

        let a = ((voiced_start_s * RATE) as usize).min(audio.len());
        let b = ((voiced_end_s * RATE) as usize).min(audio.len());
        let seg: &[f32] = if b > a + 512 { &audio[a..b] } else { audio };

        let harmonicity_r = if near_hz.is_finite() && near_hz > 40.0 {
            let win = seg.len().min(4096);
            let mean = seg[..win].iter().filter(|x| x.is_finite()).map(|&x| f64::from(x)).sum::<f64>() / win.max(1) as f64;
            let x: Vec<f64> = seg[..win].iter().map(|&v| if v.is_finite() { f64::from(v) - mean } else { 0.0 }).collect();
            let lo = ((RATE / near_hz / 1.35) as usize).max(4);
            let hi = ((RATE / near_hz * 1.35) as usize).min(x.len().saturating_sub(16));
            let mut best = 0.0_f64;
            if hi > lo && x.len() > hi + 8 {
                let n = x.len() - hi - 1;
                for lag in lo..=hi {
                    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
                    for i in 0..n {
                        ab += x[i] * x[i + lag];
                        aa += x[i] * x[i];
                        bb += x[i + lag] * x[i + lag];
                    }
                    let denom = (aa * bb).sqrt();
                    if denom > 1e-12 {
                        let r = ab / denom;
                        if r > best {
                            best = r;
                        }
                    }
                }
            }
            best.clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Zero-dependency Hann-windowed DFT (up to 6 kHz, 20 Hz step) for spectral centroid.
        let n_fft = seg.len().min(2048);
        let centroid_hz = if n_fft >= 256 {
            let mut win = vec![0.0_f64; n_fft];
            for (i, v) in win.iter_mut().enumerate() {
                let h = 0.5 - 0.5 * (TAU * i as f64 / n_fft as f64).cos();
                let s = seg[i];
                *v = if s.is_finite() { f64::from(s) * h } else { 0.0 };
            }
            let max_hz = 6000.0;
            let step_hz = 25.0;
            let mut wsum = 0.0_f64;
            let mut psum = 0.0_f64;
            let mut hz = 50.0;
            while hz <= max_hz {
                let w = TAU * hz / RATE;
                let (mut re, mut im) = (0.0, 0.0);
                for (i, &s) in win.iter().enumerate() {
                    let ang = w * i as f64;
                    re += s * ang.cos();
                    im -= s * ang.sin();
                }
                let p = re * re + im * im;
                wsum += hz * p;
                psum += p;
                hz += step_hz;
            }
            if psum > 1e-18 { wsum / psum } else { 0.0 }
        } else {
            0.0
        };

        Self { rms, peak, dc_offset, crest_db, non_finite, clipped, harmonicity_r, centroid_hz }
    }

    /// Strict sanity gate for clean, harmonic, non-clipped singing.
    pub fn check(&self) -> Result<(), String> {
        if self.non_finite > 0 {
            return Err(format!("{} non-finite samples", self.non_finite));
        }
        if self.clipped > 0 {
            return Err(format!("clipped audio ({} samples, peak={:.3})", self.clipped, self.peak));
        }
        if self.rms < 1e-3 {
            return Err(format!("nearly silent (rms={:.5})", self.rms));
        }
        if self.dc_offset.abs() > 0.05 {
            return Err(format!("excessive DC offset ({:.4})", self.dc_offset));
        }
        if self.harmonicity_r < 0.85 {
            return Err(format!("low harmonicity / buzz (r={:.3} < 0.85)", self.harmonicity_r));
        }
        if self.centroid_hz < 120.0 || self.centroid_hz > 4500.0 {
            return Err(format!("implausible spectral centroid ({:.0} Hz)", self.centroid_hz));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_passes_clean_tone_and_catches_noise_dc_and_silence() {
        let clean: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f64 / RATE;
                (0.35 * (TAU * 220.0 * t).sin() + 0.15 * (TAU * 440.0 * t).sin()) as f32
            })
            .collect();
        let h = VoiceHealth::measure(&clean, 0.2, 0.8, 220.0);
        assert!(h.check().is_ok(), "{h:?}");
        assert!(h.harmonicity_r > 0.99);
        assert!((h.centroid_hz - 254.0).abs() < 40.0, "centroid={}", h.centroid_hz);

        let silent = vec![0.0_f32; 4_800];
        assert!(VoiceHealth::measure(&silent, 0.0, 0.1, 220.0).check().is_err());

        let mut dc = clean.clone();
        dc.iter_mut().for_each(|s| *s += 0.2);
        assert!(VoiceHealth::measure(&dc, 0.2, 0.8, 220.0).check().is_err());

        let mut nan = clean.clone();
        nan[100] = f32::NAN;
        assert!(VoiceHealth::measure(&nan, 0.2, 0.8, 220.0).check().is_err());

        let clipped: Vec<f32> = clean.iter().map(|&s| (s * 4.0).clamp(-1.0, 1.0)).collect();
        let hc = VoiceHealth::measure(&clipped, 0.2, 0.8, 220.0);
        assert!(hc.clipped > 0, "{hc:?}");
        assert!(hc.check().is_err(), "{hc:?}");
    }
}
