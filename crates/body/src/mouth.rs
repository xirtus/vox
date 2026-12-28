//! What the mouth is doing while it sings, for a face to follow.
use chimera_biomechanics::Voice;
use chimera::phonetics::PlannedSegment;

/// Foreplay-aligned lip-sync viseme IDs (`0..=14`), matching Ursula's
/// `voice_dna::arpabet_to_foreplay_viseme_id` contract ID-for-ID.
pub mod viseme_id {
    pub const SIL: u8 = 0;
    pub const PP: u8 = 1;
    pub const FF: u8 = 2;
    pub const TH: u8 = 3;
    pub const DD: u8 = 4;
    pub const KK: u8 = 5;
    pub const CH: u8 = 6;
    pub const SS: u8 = 7;
    pub const NN: u8 = 8;
    pub const RR: u8 = 9;
    pub const AA: u8 = 10;
    pub const EE: u8 = 11;
    pub const IH: u8 = 12;
    pub const OH: u8 = 13;
    pub const OU: u8 = 14;
}

/// Single lip-sync viseme frame aligned to Foreplay's `PhonemeToken` (`0..=14`)
/// and Ursula's `voice_dna::VisemeFrame` field-for-field.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VisemeFrame {
    pub time_s: f32,
    /// Foreplay `PhonemeToken` ID (`0..=14`).
    pub phoneme_id: u8,
    pub amplitude: f32,
    pub jaw_open: f32,
    pub mouth_funnel: f32,
    pub mouth_pucker: f32,
    pub mouth_smile: f32,
    pub lip_press: f32,
    pub tongue_up: f32,
}

impl VisemeFrame {
    pub const COLUMNS: &str =
        "time_s,phoneme_id,amplitude,jaw_open,mouth_funnel,mouth_pucker,mouth_smile,lip_press,tongue_up";

    pub fn row(&self) -> String {
        format!(
            "{:.4},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
            self.time_s,
            self.phoneme_id,
            self.amplitude,
            self.jaw_open,
            self.mouth_funnel,
            self.mouth_pucker,
            self.mouth_smile,
            self.lip_press,
            self.tongue_up
        )
    }
}

#[inline]
fn clamp_unit(x: f32) -> f32 {
    if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 }
}

/// Maps an ARPAbet phoneme token (case-insensitive, optional trailing stress digit
/// such as `"AA1"` or `"IY0"`) to Foreplay's exact `0..=14` `PhonemeToken` ID,
/// matching Ursula's `voice_dna::arpabet_to_foreplay_viseme_id`.
#[must_use]
pub fn arpabet_to_foreplay_viseme_id(ph: &str) -> u8 {
    let trimmed = ph.trim();
    if trimmed.is_empty() {
        return viseme_id::SIL;
    }
    let base = trimmed.trim_end_matches(|c: char| c.is_ascii_digit());
    let mut buf = [0u8; 8];
    let bytes = base.as_bytes();
    if bytes.len() > buf.len() {
        return viseme_id::SIL;
    }
    for (i, &b) in bytes.iter().enumerate() {
        buf[i] = b.to_ascii_lowercase();
    }
    match &buf[..bytes.len()] {
        b"sil" | b"sp" | b"spn" | b"pau" | b"br" | b"ap" => viseme_id::SIL,
        b"p" | b"b" | b"m" | b"pp" => viseme_id::PP,
        b"f" | b"v" | b"ff" => viseme_id::FF,
        b"th" | b"dh" => viseme_id::TH,
        b"t" | b"d" | b"l" | b"dd" | b"dx" => viseme_id::DD,
        b"k" | b"g" | b"hh" | b"h" | b"kk" => viseme_id::KK,
        b"ch" | b"jh" | b"sh" | b"zh" => viseme_id::CH,
        b"s" | b"z" | b"ss" => viseme_id::SS,
        b"n" | b"ng" | b"nn" => viseme_id::NN,
        b"r" | b"er" | b"w" | b"rr" => viseme_id::RR,
        b"aa" | b"ae" | b"ah" | b"ao" | b"aw" | b"ay" | b"ax" => viseme_id::AA,
        b"iy" | b"ey" | b"y" | b"ee" => viseme_id::EE,
        b"ih" | b"eh" => viseme_id::IH,
        b"ow" | b"oy" | b"oh" => viseme_id::OH,
        b"uw" | b"uh" | b"ou" => viseme_id::OU,
        _ => viseme_id::SIL,
    }
}

/// Maps an IPA token from `chimera::phonetics::PlannedSegment` to Foreplay's
/// exact `0..=14` `PhonemeToken` ID (matches Ursula's ARPAbet table).
#[must_use]
pub fn ipa_to_foreplay_viseme_id(ipa: &str) -> u8 {
    // Strip tie bars, length marks, stress marks, and non-syllabic diacritics
    // into a stack buffer so hot streaming paths perform zero heap allocations.
    let mut buf = [0u8; 32];
    let mut len = 0usize;
    let mut tmp = [0u8; 4];
    for c in ipa.chars() {
        if matches!(c, 'ˈ' | 'ˌ' | 'ː' | 'ˑ' | '͡' | '͜' | '̯' | '̃' | '̥' | '̬' | 'ʰ' | 'ʲ' | 'ˠ' | 'ʷ' | '̩') {
            continue;
        }
        let encoded = c.encode_utf8(&mut tmp);
        if len + encoded.len() > buf.len() {
            break;
        }
        buf[len..len + encoded.len()].copy_from_slice(encoded.as_bytes());
        len += encoded.len();
    }
    let clean = std::str::from_utf8(&buf[..len]).unwrap_or("");
    let s = clean.trim();
    if s.is_empty() {
        return viseme_id::SIL;
    }
    // Handle multi-char affricates and diphthongs first.
    match s {
        "tʃ" | "dʒ" | "tʂ" | "dʐ" | "tɕ" | "dʑ" => return viseme_id::CH,
        "aɪ" | "aʊ" | "ɑɪ" | "ɑʊ" => return viseme_id::AA,
        "eɪ" | "ei" => return viseme_id::EE,
        "oʊ" | "əʊ" | "ɔɪ" | "ou" => return viseme_id::OH,
        "sil" | "sp" | "pau" | "br" | "_" | "." => return viseme_id::SIL,
        _ => {}
    }
    let ch = match s.chars().next() {
        Some(c) => c,
        None => return viseme_id::SIL,
    };
    match ch {
        'p' | 'b' | 'm' => viseme_id::PP,
        'f' | 'v' | 'ɸ' | 'β' => viseme_id::FF,
        'θ' | 'ð' => viseme_id::TH,
        't' | 'd' | 'l' | 'ɫ' | 'ɾ' | 'ɽ' | 'ɭ' | 'ʈ' | 'ɖ' => viseme_id::DD,
        'k' | 'ɡ' | 'g' | 'h' | 'ɦ' | 'x' | 'ɣ' | 'q' | 'χ' | 'ʁ' | 'ʔ' => viseme_id::KK,
        'ʃ' | 'ʒ' | 'ʂ' | 'ʐ' | 'ɕ' | 'ʑ' => viseme_id::CH,
        's' | 'z' => viseme_id::SS,
        'n' | 'ŋ' | 'ɲ' | 'ɳ' | 'ɴ' => viseme_id::NN,
        'ɹ' | 'r' | 'ɚ' | 'ɝ' | 'w' | 'ʋ' | 'ʍ' | 'ɻ' | 'ʀ' => viseme_id::RR,
        'ɑ' | 'æ' | 'ʌ' | 'ɔ' | 'ə' | 'ɐ' | 'a' | 'ɒ' => viseme_id::AA,
        'i' | 'e' | 'j' | 'y' => viseme_id::EE,
        'ɪ' | 'ɛ' | 'ɨ' | 'œ' | 'ø' | 'ʏ' => viseme_id::IH,
        'o' | 'ɵ' => viseme_id::OH,
        'u' | 'ʊ' | 'ɯ' | 'ʉ' => viseme_id::OU,
        _ => arpabet_to_foreplay_viseme_id(s),
    }
}

/// Returns the active IPA symbol at `at` seconds from a `Plan::segments` timeline.
#[must_use]
pub fn active_ipa_at(segments: &[PlannedSegment], at: f64) -> &str {
    for seg in segments {
        if at >= seg.t0 && at < seg.t1 {
            return &seg.ipa;
        }
    }
    ""
}

#[inline]
fn viseme_targets(id: u8) -> (f32, f32, f32, f32, f32, f32) {
    // (jaw_open, mouth_funnel, mouth_pucker, mouth_smile, lip_press, tongue_up)
    // grounded in Foreplay `PhonemeToken::target_facs` / Ursula `voice_dna.rs`.
    match id {
        viseme_id::PP => (0.00, 0.00, 0.00, 0.00, 0.85, 0.00),
        viseme_id::FF => (0.12, 0.00, 0.00, 0.00, 0.55, 0.00),
        viseme_id::TH => (0.22, 0.00, 0.00, 0.00, 0.00, 0.45),
        viseme_id::DD => (0.28, 0.00, 0.00, 0.00, 0.00, 0.60),
        viseme_id::KK => (0.35, 0.00, 0.00, 0.00, 0.00, 0.35),
        viseme_id::CH => (0.24, 0.60, 0.00, 0.00, 0.00, 0.35),
        viseme_id::SS => (0.14, 0.00, 0.00, 0.35, 0.00, 0.50),
        viseme_id::NN => (0.18, 0.00, 0.00, 0.00, 0.30, 0.70),
        viseme_id::RR => (0.20, 0.35, 0.45, 0.00, 0.00, 0.40),
        viseme_id::AA => (0.78, 0.00, 0.00, 0.00, 0.00, 0.00),
        viseme_id::EE => (0.20, 0.00, 0.00, 0.50, 0.00, 0.00),
        viseme_id::IH => (0.34, 0.00, 0.00, 0.25, 0.00, 0.00),
        viseme_id::OH => (0.52, 0.72, 0.35, 0.00, 0.00, 0.00),
        viseme_id::OU => (0.22, 0.45, 0.85, 0.00, 0.00, 0.00),
        _ => (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    }
}

/// Maps an IPA token from the English gestural planner to the lowercase ARPAbet
/// token accepted by Foreplay's `foreplay-motion::speech::timed` (`sound,start_s,end_s`).
#[must_use]
pub fn ipa_to_arpabet(ipa: &str) -> &'static str {
    let base = ipa.trim().trim_end_matches(|c: char| matches!(c, 'ː' | '̠' | '̝' | '̞' | '̪' | '̃'));
    match base {
        "" | "sil" | "sp" | "pau" => "sil",
        "br" | "breath" | "inhale" => "br",
        "p" => "p",
        "b" => "b",
        "m" => "m",
        "f" => "f",
        "v" => "v",
        "θ" => "th",
        "ð" => "dh",
        "t" => "t",
        "d" | "ɾ" => "d",
        "l" | "ɫ" => "l",
        "k" => "k",
        "g" | "ɡ" => "g",
        "h" => "hh",
        "tʃ" => "ch",
        "dʒ" => "jh",
        "ʃ" => "sh",
        "ʒ" => "zh",
        "s" => "s",
        "z" => "z",
        "n" => "n",
        "ŋ" => "ng",
        "r" | "ɹ" | "ɻ" => "r",
        "w" => "w",
        "j" => "y",
        "ɝ" | "ɚ" => "er",
        "aɪ" => "ay",
        "aʊ" => "aw",
        "eɪ" => "ey",
        "oʊ" | "əʊ" => "ow",
        "ɔɪ" => "oy",
        "i" => "iy",
        "ɪ" | "ɨ" => "ih",
        "e" | "ɛ" => "eh",
        "æ" => "ae",
        "a" | "ɑ" => "aa",
        "ʌ" | "ə" | "ɐ" => "ah",
        "ɔ" | "ɒ" => "ao",
        "o" => "ow",
        "u" | "ɯ" => "uw",
        "ʊ" => "uh",
        _ => "sil",
    }
}

/// Formats timed [`PlannedSegment`] rows as a Foreplay-compatible
/// `sound,start_s,end_s` CSV (matching `ursula sing --sounds` and `FP_VOICES`).
#[must_use]
pub fn format_sounds_csv(segments: &[PlannedSegment], total_seconds: f64) -> String {
    let mut rows = vec!["sound,start_s,end_s".to_string()];
    let mut cursor = 0.0_f64;
    for seg in segments {
        if !(seg.t0.is_finite() && seg.t1.is_finite()) || seg.t1 <= seg.t0 {
            continue;
        }
        let start = seg.t0.max(cursor);
        let end = seg.t1.max(start);
        if start - cursor > 0.005 {
            rows.push(format!("sil,{cursor:.4},{start:.4}"));
        }
        let label = if seg.kind == "breath" {
            "br"
        } else {
            ipa_to_arpabet(&seg.ipa)
        };
        if end > start {
            rows.push(format!("{label},{start:.4},{end:.4}"));
            cursor = end;
        }
    }
    if total_seconds.is_finite() && total_seconds > cursor + 0.005 {
        rows.push(format!("sil,{cursor:.4},{total_seconds:.4}"));
    }
    rows.join("\n") + "\n"
}

/// Builds a Foreplay/Ursula-aligned `VisemeFrame` from an ARPAbet or IPA symbol and amplitude.
#[must_use]
pub fn viseme_frame_from_arpabet(time_s: f32, ph: &str, amplitude: f32) -> VisemeFrame {
    let t = if time_s.is_finite() { time_s.max(0.0) } else { 0.0 };
    let amp = clamp_unit(amplitude);
    let phoneme_id = arpabet_to_foreplay_viseme_id(ph);
    let (jaw, funnel, pucker, smile, press, tongue) = viseme_targets(phoneme_id);
    VisemeFrame {
        time_s: t,
        phoneme_id,
        amplitude: amp,
        jaw_open: clamp_unit(jaw * amp),
        mouth_funnel: clamp_unit(funnel * amp),
        mouth_pucker: clamp_unit(pucker * amp),
        mouth_smile: clamp_unit(smile * amp),
        lip_press: clamp_unit(press * amp),
        tongue_up: clamp_unit(tongue * amp),
    }
}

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

    /// Converts this physically measured 3D throat pose plus the active IPA symbol
    /// and frame amplitude into a Foreplay/Ursula-exact `0..=14` [`VisemeFrame`].
    ///
    /// Physical lip aperture (`open_mm`), lip width (`wide_mm`), and tongue-tip
    /// constriction (`tip_mm2`) refine the phoneme's canonical FACS targets so
    /// coarticulation and closures follow the actual simulated MRI vocal tract.
    #[must_use]
    pub fn to_viseme_frame(&self, active_ipa: &str, amplitude: f32) -> VisemeFrame {
        let busy = clamp_unit(self.busy as f32);
        let phoneme_id = if busy <= 0.01 {
            viseme_id::SIL
        } else {
            ipa_to_foreplay_viseme_id(active_ipa)
        };
        let amp = clamp_unit(amplitude.max(if phoneme_id == viseme_id::SIL { 0.0 } else { 0.15 * busy }));
        let (t_jaw, t_funnel, t_pucker, t_smile, t_press, t_tongue) = viseme_targets(phoneme_id);

        // Normalize physical throat measurements to [0, 1].
        let phys_open = clamp_unit((self.open_mm / 16.0) as f32);
        let phys_shut = clamp_unit(1.0 - (self.open_mm / 2.5) as f32);
        let phys_round = clamp_unit(((36.0 - self.wide_mm) / 20.0) as f32);
        let phys_wide = clamp_unit(((self.wide_mm - 32.0) / 16.0) as f32);
        let phys_tip = clamp_unit(1.0 - (self.tip_mm2 / 60.0) as f32);

        if phoneme_id == viseme_id::SIL && busy <= 0.01 {
            return VisemeFrame {
                time_s: (self.at as f32).max(0.0),
                phoneme_id: viseme_id::SIL,
                amplitude: 0.0,
                ..VisemeFrame::default()
            };
        }

        // Blend canonical Ursula targets with real 3D throat measurements.
        let gate = busy.max(amp);
        let jaw_open = clamp_unit((0.65 * t_jaw + 0.35 * phys_open) * gate);
        let mouth_funnel = clamp_unit((0.75 * t_funnel + 0.25 * phys_round * if t_funnel > 0.0 { 1.0 } else { 0.0 }) * gate);
        let mouth_pucker = clamp_unit((0.70 * t_pucker + 0.30 * phys_round * if t_pucker > 0.0 { 1.0 } else { 0.35 }) * gate);
        let mouth_smile = clamp_unit((0.75 * t_smile + 0.25 * phys_wide * if t_smile > 0.0 { 1.0 } else { 0.0 }) * gate);
        let lip_press = clamp_unit((0.60 * t_press + 0.40 * phys_shut * if t_press > 0.0 { 1.0 } else { 0.0 }) * gate);
        let tongue_up = clamp_unit((0.60 * t_tongue + 0.40 * phys_tip * if t_tongue > 0.0 { 1.0 } else { 0.25 }) * gate);

        VisemeFrame {
            time_s: (self.at as f32).max(0.0),
            phoneme_id,
            amplitude: amp,
            jaw_open,
            mouth_funnel,
            mouth_pucker,
            mouth_smile,
            lip_press,
            tongue_up,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arpabet_matches_ursula_0_to_14_contract() {
        let cases = [
            ("SIL", 0), ("br", 0), ("P", 1), ("B", 1), ("M", 1), ("F", 2), ("V", 2),
            ("TH", 3), ("DH", 3), ("T", 4), ("D", 4), ("L", 4), ("K", 5), ("G", 5), ("HH", 5),
            ("CH", 6), ("JH", 6), ("SH", 6), ("ZH", 6), ("S", 7), ("Z", 7),
            ("N", 8), ("NG", 8), ("R", 9), ("ER0", 9), ("W", 9),
            ("AA1", 10), ("AE1", 10), ("AH0", 10), ("AO1", 10), ("AW1", 10), ("AY1", 10),
            ("IY1", 11), ("EY1", 11), ("Y", 11), ("IH0", 12), ("EH1", 12),
            ("OW1", 13), ("OY1", 13), ("UW1", 14), ("UH1", 14),
        ];
        for (tok, expected) in cases {
            assert_eq!(arpabet_to_foreplay_viseme_id(tok), expected, "arpabet {tok}");
        }
    }

    #[test]
    fn ipa_maps_all_15_viseme_ids() {
        let cases = [
            ("", 0), ("p", 1), ("m", 1), ("f", 2), ("θ", 3), ("ð", 3),
            ("t", 4), ("l", 4), ("k", 5), ("ɡ", 5), ("tʃ", 6), ("ʃ", 6),
            ("s", 7), ("z", 7), ("n", 8), ("ŋ", 8), ("ɹ", 9), ("w", 9),
            ("ɑː", 10), ("æ", 10), ("aɪ", 10), ("iː", 11), ("eɪ", 11),
            ("ɪ", 12), ("ɛ", 12), ("oʊ", 13), ("ɔɪ", 13), ("uː", 14), ("ʊ", 14),
        ];
        for (ipa, expected) in cases {
            assert_eq!(ipa_to_foreplay_viseme_id(ipa), expected, "ipa {ipa}");
        }
    }

    #[test]
    fn physical_mouth_pose_drives_viseme_frame() {
        let closed_m = Mouth { at: 0.5, open_mm: 0.1, wide_mm: 30.0, tip_mm2: 120.0, back_mm2: 150.0, busy: 1.0 };
        let vm = closed_m.to_viseme_frame("m", 0.9);
        assert_eq!(vm.phoneme_id, viseme_id::PP);
        assert!(vm.lip_press > 0.7 && vm.jaw_open < 0.05);

        let open_a = Mouth { at: 0.9, open_mm: 14.0, wide_mm: 36.0, tip_mm2: 180.0, back_mm2: 140.0, busy: 1.0 };
        let va = open_a.to_viseme_frame("ɑː", 1.0);
        assert_eq!(va.phoneme_id, viseme_id::AA);
        assert!(va.jaw_open > 0.7);

        let rest = Mouth { at: 3.5, open_mm: 0.0, wide_mm: 30.0, tip_mm2: 120.0, back_mm2: 150.0, busy: 0.0 };
        let vr = rest.to_viseme_frame("ɑː", 0.0);
        assert_eq!(vr.phoneme_id, viseme_id::SIL);
        assert_eq!(vr.jaw_open, 0.0);
    }

    #[test]
    fn viseme_csv_header_and_row_have_9_fields() {
        let f = viseme_frame_from_arpabet(0.25, "OW1", 0.8);
        assert_eq!(f.phoneme_id, viseme_id::OH);
        assert_eq!(VisemeFrame::COLUMNS.split(',').count(), 9);
        assert_eq!(f.row().split(',').count(), 9);
    }

    #[test]
    fn sounds_csv_matches_foreplay_arpabet_contract() {
        let segs = [
            PlannedSegment { kind: "consonant".into(), ipa: "m".into(), t0: 0.5, t1: 0.6, stress: None },
            PlannedSegment { kind: "vowel".into(), ipa: "ɑː".into(), t0: 0.6, t1: 1.2, stress: Some(1) },
            PlannedSegment { kind: "breath".into(), ipa: "br".into(), t0: 1.25, t1: 1.6, stress: None },
            PlannedSegment { kind: "vowel".into(), ipa: "oʊ".into(), t0: 1.6, t1: 2.1, stress: Some(1) },
        ];
        let csv = format_sounds_csv(&segs, 2.5);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines[0], "sound,start_s,end_s");
        assert_eq!(lines[1], "sil,0.0000,0.5000");
        assert_eq!(lines[2], "m,0.5000,0.6000");
        assert_eq!(lines[3], "aa,0.6000,1.2000");
        assert_eq!(lines[4], "sil,1.2000,1.2500");
        assert_eq!(lines[5], "br,1.2500,1.6000");
        assert_eq!(lines[6], "ow,1.6000,2.1000");
        assert_eq!(lines[7], "sil,2.1000,2.5000");
        assert_eq!(ipa_to_arpabet("tʃ"), "ch");
        assert_eq!(ipa_to_arpabet("θ"), "th");
        assert_eq!(ipa_to_arpabet("ɝ"), "er");
    }
}
