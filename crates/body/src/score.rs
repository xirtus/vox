//! A tiny melody format shared by every Vox engine.
//!
//! Notes are separated by `;`. Each is `PHONES midi beats`, with the syllable in
//! ARPABET: `AH0 62 1; M EY1 67 2; Z IH0 71 .5; - 67 .5`. A `-` holds the vowel of
//! the syllable before it onto a new pitch, and a `,` after the beats takes a breath.

#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    /// ARPABET symbols of the sung syllable. Empty: hold the previous vowel.
    pub phones: Vec<String>,
    pub midi: f64,
    pub beats: f64,
    /// A breath follows this note.
    pub breath: bool,
}

pub fn is_vowel(phone: &str) -> bool {
    matches!(phone.as_bytes().first(), Some(b'A' | b'E' | b'I' | b'O' | b'U'))
}

pub fn parse(text: &str) -> Result<Vec<Note>, String> {
    let mut notes = Vec::new();
    for (i, item) in text.split([';', '\n']).enumerate() {
        let item = item.trim();
        if item.is_empty() || item.starts_with('#') {
            continue;
        }
        let bad = |why: &str| format!("note {} ({item}): {why}", i + 1);
        let breath = item.ends_with(',');
        let words: Vec<&str> = item.trim_end_matches(',').split_whitespace().collect();
        let [phones @ .., midi, beats] = words.as_slice() else {
            return Err(bad("expected PHONES midi beats"));
        };
        let midi: f64 = midi.parse().map_err(|_| bad("the pitch is not a number"))?;
        let beats: f64 = beats.parse().map_err(|_| bad("the length is not a number"))?;
        if !(24.0..=96.0).contains(&midi) || !(0.05..=64.0).contains(&beats) {
            return Err(bad("pitch must be 24 to 96 and length 0.05 to 64 beats"));
        }
        let phones: Vec<String> = if phones == ["-"] {
            Vec::new()
        } else {
            phones.iter().map(|p| p.to_ascii_uppercase()).collect()
        };
        if phones.is_empty() {
            if notes.is_empty() {
                return Err(bad("nothing to hold yet"));
            }
        } else if phones.iter().filter(|p| is_vowel(p)).count() != 1 {
            return Err(bad("a syllable needs exactly one vowel"));
        }
        if let Some(p) = phones
            .iter()
            .find(|p| moan_vox::pronounce::arpabet_token_to_phonemes(p).is_empty())
        {
            return Err(bad(&format!("unknown sound {p}")));
        }
        notes.push(Note { phones, midi, beats, breath });
    }
    if notes.is_empty() {
        return Err("the score has no notes".into());
    }
    Ok(notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_syllables_holds_and_breaths() {
        let n = parse("AH0 62 1; m ey1 67 2\n- 71 .5,").unwrap();
        assert_eq!(n[1].phones, ["M", "EY1"]);
        assert!(n[2].phones.is_empty() && n[2].breath && !n[1].breath);
    }

    #[test]
    fn says_what_is_wrong() {
        for bad in ["", "- 60 1", "M 60 1", "QQ AH 60 1", "AH x 1", "AH 60 -1", "AH 200 1"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
