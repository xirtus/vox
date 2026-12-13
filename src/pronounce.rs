// SPDX-License-Identifier: GPL-3.0-only
//! Standalone `#![no_std]` English grapheme-to-phoneme (ARPABET) and Japanese
//! Romaji/Kana pronunciation engines.



/// Common music and lyric words mapped to standard Hillenbrand/Klatt ARPABET sequences.
/// Kept strictly in ASCII alphabetical order for O(log N) binary search.
pub const COMMON_MUSIC_EXCEPTIONS: &[(&'static str, &'static str)] = &[
    ("a", "AH"),
    ("alive", "AH L AY V"),
    ("all", "AO L"),
    ("alone", "AH L OW N"),
    ("already", "AO L R EH D IY"),
    ("always", "AO L W EY Z"),
    ("am", "AE M"),
    ("an", "AE N"),
    ("and", "AE N D"),
    ("angel", "EY N JH AH L"),
    ("are", "AA R"),
    ("arms", "AA R M Z"),
    ("around", "ER AW N D"),
    ("as", "AE Z"),
    ("at", "AE T"),
    ("away", "AH W EY"),
    ("baby", "B EY B IY"),
    ("back", "B AE K"),
    ("bass", "B EY S"),
    ("beat", "B IY T"),
    ("beautiful", "B Y UW T AH F UH L"),
    ("before", "B IH F AO R"),
    ("believe", "B IH L IY V"),
    ("better", "B EH T ER"),
    ("bitter", "B IH T ER"),
    ("blaze", "B L EY Z"),
    ("blood", "B L AH D"),
    ("blue", "B L UW"),
    ("body", "B AA D IY"),
    ("boy", "B OY"),
    ("break", "B R EY K"),
    ("breathe", "B R IY DH"),
    ("bright", "B R AY T"),
    ("burn", "B ER N"),
    ("but", "B AH T"),
    ("by", "B AY"),
    ("can", "K AE N"),
    ("city", "S IH T IY"),
    ("club", "K L AH B"),
    ("cold", "K OW L D"),
    ("come", "K AH M"),
    ("control", "K AH N T R OW L"),
    ("could", "K UH D"),
    ("crazy", "K R EY Z IY"),
    ("cry", "K R AY"),
    ("cyber", "S AY B ER"),
    ("dance", "D AE N S"),
    ("danger", "D EY N JH ER"),
    ("dark", "D AA R K"),
    ("darkness", "D AA R K N AH S"),
    ("day", "D EY"),
    ("deep", "D IY P"),
    ("desire", "D IH Z AY ER"),
    ("disco", "D IH S K OW"),
    ("do", "D UW"),
    ("down", "D AW N"),
    ("dream", "D R IY M"),
    ("drive", "D R AY V"),
    ("drum", "D R AH M"),
    ("echo", "EH K OW"),
    ("electric", "IH L EH K T R IH K"),
    ("energy", "EH N ER JH IY"),
    ("ever", "EH V ER"),
    ("every", "EH V R IY"),
    ("eyes", "AY Z"),
    ("fade", "F EY D"),
    ("fall", "F AO L"),
    ("faster", "F AE S T ER"),
    ("fear", "F IH R"),
    ("feel", "F IY L"),
    ("feeling", "F IY L IH NG"),
    ("fight", "F AY T"),
    ("fire", "F AY ER"),
    ("fly", "F L AY"),
    ("for", "F AO R"),
    ("forever", "F ER EH V ER"),
    ("forget", "F ER G EH T"),
    ("free", "F R IY"),
    ("freedom", "F R IY D AH M"),
    ("from", "F R AH M"),
    ("future", "F Y UW CH ER"),
    ("game", "G EY M"),
    ("girl", "G ER L"),
    ("give", "G IH V"),
    ("glow", "G L OW"),
    ("go", "G OW"),
    ("gold", "G OW L D"),
    ("good", "G UH D"),
    ("groove", "G R UW V"),
    ("guitar", "G IH T AA R"),
    ("hands", "HH AE N D Z"),
    ("happy", "HH AE P IY"),
    ("harder", "HH AA R D ER"),
    ("have", "HH AE V"),
    ("hear", "HH IH R"),
    ("heart", "HH AA R T"),
    ("heaven", "HH EH V AH N"),
    ("heavy", "HH EH V IY"),
    ("hell", "HH EH L"),
    ("hello", "HH EH L OW"),
    ("high", "HH AY"),
    ("hold", "HH OW L D"),
    ("home", "HH OW M"),
    ("hope", "HH OW P"),
    ("house", "HH AW S"),
    ("human", "HH Y UW M AH N"),
    ("i", "AY"),
    ("in", "IH N"),
    ("into", "IH N T UW"),
    ("is", "IH Z"),
    ("it", "IH T"),
    ("joy", "JH OY"),
    ("jump", "JH AH M P"),
    ("kiss", "K IH S"),
    ("know", "N OW"),
    ("leave", "L IY V"),
    ("life", "L AY F"),
    ("light", "L AY T"),
    ("like", "L AY K"),
    ("lips", "L IH P S"),
    ("live", "L IH V"),
    ("lonely", "L OW N L IY"),
    ("look", "L UH K"),
    ("lose", "L UW Z"),
    ("lost", "L AO S T"),
    ("love", "L AH V"),
    ("low", "L OW"),
    ("machine", "M AH SH IY N"),
    ("magic", "M AE JH IH K"),
    ("make", "M EY K"),
    ("man", "M AE N"),
    ("me", "M IY"),
    ("midnight", "M IH D N AY T"),
    ("mind", "M AY N D"),
    ("moon", "M UW N"),
    ("move", "M UW V"),
    ("music", "M Y UW Z IH K"),
    ("my", "M AY"),
    ("never", "N EH V ER"),
    ("night", "N AY T"),
    ("no", "N OW"),
    ("not", "N AA T"),
    ("now", "N AW"),
    ("ocean", "OW SH AH N"),
    ("of", "AH V"),
    ("on", "AA N"),
    ("one", "W AH N"),
    ("only", "OW N L IY"),
    ("our", "AW ER"),
    ("out", "AW T"),
    ("over", "OW V ER"),
    ("pain", "P EY N"),
    ("paradise", "P AE R AH D AY S"),
    ("party", "P AA R T IY"),
    ("passion", "P AE SH AH N"),
    ("peace", "P IY S"),
    ("people", "P IY P AH L"),
    ("play", "P L EY"),
    ("power", "P AW ER"),
    ("radio", "R EY D IY OW"),
    ("rain", "R EY N"),
    ("ready", "R EH D IY"),
    ("rhythm", "R IH DH AH M"),
    ("ride", "R AY D"),
    ("right", "R AY T"),
    ("rise", "R AY Z"),
    ("river", "R IH V ER"),
    ("road", "R OW D"),
    ("robot", "R OW B AA T"),
    ("rock", "R AA K"),
    ("roll", "R OW L"),
    ("run", "R AH N"),
    ("sad", "S AE D"),
    ("say", "S EY"),
    ("scream", "S K R IY M"),
    ("sea", "S IY"),
    ("secret", "S IY K R AH T"),
    ("see", "S IY"),
    ("shake", "SH EY K"),
    ("shine", "SH AY N"),
    ("shout", "SH AW T"),
    ("silence", "S AY L AH N S"),
    ("silent", "S AY L AH N T"),
    ("sing", "S IH NG"),
    ("singing", "S IH NG IH NG"),
    ("sky", "S K AY"),
    ("smile", "S M AY L"),
    ("so", "S OW"),
    ("some", "S AH M"),
    ("song", "S AO NG"),
    ("soul", "S OW L"),
    ("sound", "S AW N D"),
    ("space", "S P EY S"),
    ("spark", "S P AA R K"),
    ("stand", "S T AE N D"),
    ("star", "S T AA R"),
    ("stars", "S T AA R Z"),
    ("start", "S T AA R T"),
    ("stay", "S T EY"),
    ("stop", "S T AA P"),
    ("storm", "S T AO R M"),
    ("street", "S T R IY T"),
    ("stronger", "S T R AO NG ER"),
    ("sun", "S AH N"),
    ("sweet", "S W IY T"),
    ("synth", "S IH N TH"),
    ("tears", "T IH R Z"),
    ("techno", "T EH K N OW"),
    ("tempo", "T EH M P OW"),
    ("the", "DH AH"),
    ("they", "DH EY"),
    ("through", "TH R UW"),
    ("time", "T AY M"),
    ("to", "T UW"),
    ("together", "T AH G EH DH ER"),
    ("tonight", "T AH N AY T"),
    ("touch", "T AH CH"),
    ("track", "T R AE K"),
    ("truth", "T R UW TH"),
    ("turn", "T ER N"),
    ("voice", "V OY S"),
    ("walk", "W AO K"),
    ("want", "W AA N T"),
    ("war", "W AO R"),
    ("wave", "W EY V"),
    ("we", "W IY"),
    ("whisper", "W IH S P ER"),
    ("wild", "W AY L D"),
    ("win", "W IH N"),
    ("wind", "W IH N D"),
    ("with", "W IH DH"),
    ("without", "W IH DH AW T"),
    ("world", "W ER L D"),
    ("you", "Y UW"),
    ("young", "Y AH NG"),
    ("your", "Y AO R"),
];

/// Helper to test if an ASCII byte is an English vowel.
#[inline]
fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// Convert a single English word token into ARPABET phonemes using NRL-style G2P rules.
fn g2p_word(w: &str) -> String {
    let b = w.as_bytes();
    let n = b.len();
    if n == 0 {
        return String::new();
    }

    let mut out: Vec<&'static str> = Vec::new();
    let mut i = 0;

    while i < n {
        let rem = &b[i..];

        // Vowel before -tion / -sion (e.g. nation -> N EY SH AH N, motion -> M OW SH AH N)
        if matches!(rem[0], b'a' | b'o' | b'u') && rem.len() >= 5 && (&rem[1..5] == b"tion" || &rem[1..5] == b"sion") {
            match rem[0] {
                b'a' => out.push("EY"),
                b'o' => out.push("OW"),
                b'u' => out.push("UW"),
                _ => {}
            }
            i += 1;
            continue;
        }

        // --- Common Multi-letter Suffixes & Digraphs ---
        if rem.starts_with(b"tion") {
            out.push("SH");
            out.push("AH");
            out.push("N");
            i += 4;
            continue;
        }
        if rem.starts_with(b"sion") {
            out.push("ZH");
            out.push("AH");
            out.push("N");
            i += 4;
            continue;
        }
        if rem.starts_with(b"ture") {
            out.push("CH");
            out.push("ER");
            i += 4;
            continue;
        }
        if rem.starts_with(b"ing") && i + 3 == n {
            out.push("IH");
            out.push("NG");
            i += 3;
            continue;
        }
        if rem.starts_with(b"ed") && i + 2 == n {
            let prev = out.last().copied().unwrap_or("");
            if prev == "T" || prev == "D" {
                out.push("IH");
                out.push("D");
            } else if matches!(prev, "P" | "K" | "S" | "SH" | "CH" | "F") {
                out.push("T");
            } else {
                out.push("D");
            }
            i += 2;
            continue;
        }
        if rem.starts_with(b"ight") {
            out.push("AY");
            out.push("T");
            i += 4;
            continue;
        }
        if rem.starts_with(b"igh") {
            out.push("AY");
            i += 3;
            continue;
        }
        if rem.starts_with(b"eigh") {
            out.push("EY");
            i += 4;
            continue;
        }
        if rem.starts_with(b"ough") || rem.starts_with(b"augh") {
            out.push("AO");
            out.push("T");
            i += 4;
            continue;
        }
        if rem.starts_with(b"tch") {
            out.push("CH");
            i += 3;
            continue;
        }
        if rem.starts_with(b"dge") {
            out.push("JH");
            i += 3;
            continue;
        }

        // Silent clusters at start of word
        if i == 0 && (rem.starts_with(b"kn") || rem.starts_with(b"gn") || rem.starts_with(b"pn")) {
            out.push("N");
            i += 2;
            continue;
        }
        if i == 0 && rem.starts_with(b"wr") {
            out.push("R");
            i += 2;
            continue;
        }
        if i == 0 && rem.starts_with(b"ps") {
            out.push("S");
            i += 2;
            continue;
        }

        // 2-letter consonant digraphs
        if rem.starts_with(b"ch") {
            out.push("CH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"sh") {
            out.push("SH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"th") {
            out.push("TH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ph") {
            out.push("F");
            i += 2;
            continue;
        }
        if rem.starts_with(b"wh") {
            out.push("W");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ck") {
            out.push("K");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ng") {
            out.push("NG");
            i += 2;
            continue;
        }
        if rem.starts_with(b"nk") {
            out.push("NG");
            out.push("K");
            i += 2;
            continue;
        }
        if rem.starts_with(b"qu") {
            out.push("K");
            out.push("W");
            i += 2;
            continue;
        }

        // 2-letter vowel digraphs
        if rem.starts_with(b"ee") || rem.starts_with(b"ea") {
            out.push("IY");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oo") {
            if rem.len() > 2 && rem[2] == b'k' {
                out.push("UH");
            } else {
                out.push("UW");
            }
            i += 2;
            continue;
        }
        if rem.starts_with(b"ai") || rem.starts_with(b"ay") || rem.starts_with(b"ey") {
            out.push("EY");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oi") || rem.starts_with(b"oy") {
            out.push("OY");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oa") {
            out.push("OW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ou") {
            out.push("AW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ow") {
            out.push("OW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"au") || rem.starts_with(b"aw") {
            out.push("AO");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ew") {
            out.push("UW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ie") {
            if i + 2 == n {
                out.push("AY");
            } else {
                out.push("IY");
            }
            i += 2;
            continue;
        }

        // Vowel + R combinations
        if rem.starts_with(b"ar") {
            out.push("AA");
            out.push("R");
            i += 2;
            continue;
        }
        if rem.starts_with(b"er") || rem.starts_with(b"ir") || rem.starts_with(b"ur") {
            out.push("ER");
            i += 2;
            continue;
        }
        if rem.starts_with(b"or") {
            out.push("AO");
            out.push("R");
            i += 2;
            continue;
        }

        // Magic "E" (vowel + single consonant + silent final e)
        let ch = b[i];
        if matches!(ch, b'a' | b'e' | b'i' | b'o' | b'u') && i + 2 < n {
            let next_c = b[i + 1];
            let after_c = b[i + 2];
            let is_single_cons = !is_vowel(next_c) && next_c != b'r' && next_c != b'w' && next_c != b'x';
            let is_magic_e = after_c == b'e' && (i + 3 == n || (i + 4 == n && (b[i + 3] == b's' || b[i + 3] == b'd')));
            let is_v_c_ing = i + 5 == n && &b[i + 2..] == b"ing";
            if is_single_cons && (is_magic_e || is_v_c_ing) {
                match ch {
                    b'a' => out.push("EY"),
                    b'e' => out.push("IY"),
                    b'i' => out.push("AY"),
                    b'o' => out.push("OW"),
                    b'u' => {
                        out.push("Y");
                        out.push("UW");
                    }
                    _ => unreachable!(),
                }
                i += 1;
                continue;
            }
        }

        // Single letter rules
        match ch {
            b'a' => out.push("AE"),
            b'b' => out.push("B"),
            b'c' => {
                if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') {
                    out.push("S");
                } else {
                    out.push("K");
                }
            }
            b'd' => out.push("D"),
            b'e' => {
                // Silent final 'e'
                if i == n - 1 && n > 1 {
                    // Do nothing
                } else {
                    out.push("EH");
                }
            }
            b'f' => out.push("F"),
            b'g' => {
                if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') {
                    out.push("JH");
                } else {
                    out.push("G");
                }
            }
            b'h' => out.push("HH"),
            b'i' => out.push("IH"),
            b'j' => out.push("JH"),
            b'k' => out.push("K"),
            b'l' => out.push("L"),
            b'm' => out.push("M"),
            b'n' => out.push("N"),
            b'o' => out.push("AA"),
            b'p' => out.push("P"),
            b'q' => out.push("K"),
            b'r' => out.push("R"),
            b's' => {
                if i > 0 && i + 1 < n && is_vowel(b[i - 1]) && is_vowel(b[i + 1]) {
                    out.push("Z");
                } else {
                    out.push("S");
                }
            }
            b't' => out.push("T"),
            b'u' => out.push("AH"),
            b'v' => out.push("V"),
            b'w' => out.push("W"),
            b'x' => {
                out.push("K");
                out.push("S");
            }
            b'y' => {
                if i == 0 && i + 1 < n && is_vowel(b[i + 1]) {
                    out.push("Y");
                } else if i == n - 1 {
                    out.push("IY");
                } else {
                    out.push("IH");
                }
            }
            b'z' => out.push("Z"),
            _ => {}
        }
        i += 1;
    }

    out.join(" ")
}

/// Convert arbitrary English text into space-separated ARPABET phonemes.
/// Checks the compact 150+ music/lyric exception table first, falling back to
/// Naval Research Lab-style grapheme-to-phoneme rules for any unknown words.
pub fn english_to_arpabet(text: &str) -> String {
    let mut result = String::new();

    for token in text.split(|c: char| !c.is_alphabetic()) {
        let clean = token.trim();
        if clean.is_empty() {
            continue;
        }

        // Lowercase for dictionary lookup and rule evaluation
        let mut lower = String::new();
        for ch in clean.chars() {
            lower.push(ch.to_ascii_lowercase());
        }

        let phone_str: String = match COMMON_MUSIC_EXCEPTIONS
            .binary_search_by_key(&lower.as_str(), |&(k, _)| k)
        {
            Ok(idx) => String::from(COMMON_MUSIC_EXCEPTIONS[idx].1),
            Err(_) => g2p_word(&lower),
        };

        if !phone_str.is_empty() {
            if !result.is_empty() {
                result.push(' ');
            }
            result.push_str(&phone_str);
        }
    }

    result
}


use crate::vocal::{Phoneme, PhonemeEvent};

/// Map a single ARPAbet symbol (stress digits stripped) to one or more `moan-vox` `Phoneme`s.
/// Diphthongs (`AY`, `AW`, `OY`) and affricates (`CH`, `JH`) decompose into smooth two-target transitions.
pub fn arpabet_token_to_phonemes(tok: &str) -> &'static [Phoneme] {
    let clean = tok.trim().trim_end_matches(|c: char| c.is_ascii_digit());
    match clean {
        "AA" => &[Phoneme::AA],
        "AE" => &[Phoneme::AE],
        "AH" => &[Phoneme::AH],
        "AO" => &[Phoneme::AO],
        "AW" => &[Phoneme::AA, Phoneme::UW],
        "AY" => &[Phoneme::AA, Phoneme::IY],
        "EH" => &[Phoneme::EH],
        "ER" => &[Phoneme::ER],
        "EY" => &[Phoneme::EY],
        "IH" => &[Phoneme::IH],
        "IY" => &[Phoneme::IY],
        "OW" => &[Phoneme::OW],
        "OY" => &[Phoneme::AO, Phoneme::IY],
        "UH" => &[Phoneme::UH],
        "UW" => &[Phoneme::UW],
        "M" => &[Phoneme::M],
        "N" => &[Phoneme::N],
        "NG" => &[Phoneme::NG],
        "L" => &[Phoneme::L],
        "R" => &[Phoneme::R],
        "W" => &[Phoneme::W],
        "Y" => &[Phoneme::Y],
        "S" => &[Phoneme::S],
        "SH" | "ZH" => &[Phoneme::SH],
        "F" => &[Phoneme::F],
        "TH" | "DH" => &[Phoneme::TH],
        "HH" | "H" => &[Phoneme::H],
        "Z" => &[Phoneme::Z],
        "V" => &[Phoneme::V],
        "P" => &[Phoneme::P],
        "T" => &[Phoneme::T],
        "K" => &[Phoneme::K],
        "B" => &[Phoneme::B],
        "D" => &[Phoneme::D],
        "G" => &[Phoneme::G],
        "CH" => &[Phoneme::T, Phoneme::SH],
        "JH" => &[Phoneme::D, Phoneme::Z],
        "BR" => &[Phoneme::BR],
        _ => &[],
    }
}

fn base_consonant_dur_s(p: Phoneme) -> f64 {
    match p {
        Phoneme::P | Phoneme::T | Phoneme::K | Phoneme::B | Phoneme::D | Phoneme::G => 0.050,
        Phoneme::S | Phoneme::SH | Phoneme::F | Phoneme::TH | Phoneme::Z | Phoneme::V => 0.075,
        Phoneme::H => 0.055,
        Phoneme::M | Phoneme::N | Phoneme::NG => 0.065,
        Phoneme::L | Phoneme::R | Phoneme::W | Phoneme::Y => 0.060,
        Phoneme::BR => 0.100,
        _ => 0.080,
    }
}

/// Convert English lyrics/word(s) into a timed sequence of `PhonemeEvent`s summing to `total_dur_s`.
/// Consonants take natural onset/coda durations while vowels expand to sustain the note.
pub fn text_to_phoneme_events(text: &str, total_dur_s: f64) -> Vec<PhonemeEvent> {
    let total = total_dur_s.clamp(0.06, 16.0);
    let arp = english_to_arpabet(text);
    let mut raw: Vec<(Phoneme, bool, f64)> = Vec::new();
    for tok in arp.split_whitespace() {
        let phones = arpabet_token_to_phonemes(tok);
        if phones.len() == 2 && phones[0].is_vowel() && phones[1].is_vowel() {
            // Diphthong: 65% primary nucleus, 35% off-glide
            raw.push((phones[0], true, 0.65));
            raw.push((phones[1], true, 0.35));
        } else {
            for &p in phones {
                raw.push((p, p.is_vowel(), 1.0));
            }
        }
    }
    if raw.is_empty() {
        return vec![PhonemeEvent {
            phoneme: Phoneme::AA,
            duration_s: total,
            strength: 0.70,
        }];
    }

    let mut cons_sum = 0.0_f64;
    let mut vowel_weight = 0.0_f64;
    for &(p, is_v, w) in &raw {
        if is_v {
            vowel_weight += w;
        } else {
            cons_sum += base_consonant_dur_s(p);
        }
    }

    // Never let consonants consume more than 45% of a note if there is a vowel nucleus.
    let cons_scale = if vowel_weight > 0.0 && cons_sum > total * 0.45 && cons_sum > 1e-6 {
        (total * 0.45) / cons_sum
    } else if vowel_weight <= 0.0 && cons_sum > 1e-6 {
        total / cons_sum
    } else {
        1.0
    };
    let rem_vowel_dur = (total - cons_sum * cons_scale).max(0.02);

    raw.into_iter()
        .map(|(p, is_v, w)| {
            let dur = if is_v {
                rem_vowel_dur * (w / vowel_weight.max(1e-6))
            } else {
                base_consonant_dur_s(p) * cons_scale
            };
            let strength = if is_v { 0.72 } else { 0.85 };
            PhonemeEvent {
                phoneme: p,
                duration_s: dur.max(0.025),
                strength,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g2p_rigs_common_lyric_words_with_diphthongs_and_clusters() {
        let shine = text_to_phoneme_events("shine", 1.2);
        assert!(shine.len() >= 4, "shine -> SH AA IY N, got {:?}", shine);
        assert_eq!(shine[0].phoneme, Phoneme::SH);
        assert_eq!(shine[1].phoneme, Phoneme::AA);
        assert_eq!(shine[2].phoneme, Phoneme::IY);
        assert_eq!(shine[3].phoneme, Phoneme::N);
        let sum: f64 = shine.iter().map(|e| e.duration_s).sum();
        assert!((sum - 1.2).abs() < 0.05, "duration sum={sum}");

        let bright = text_to_phoneme_events("bright", 0.9);
        assert_eq!(bright[0].phoneme, Phoneme::B);
        assert_eq!(bright[1].phoneme, Phoneme::R);
        assert_eq!(bright.last().unwrap().phoneme, Phoneme::T);
    }
}
