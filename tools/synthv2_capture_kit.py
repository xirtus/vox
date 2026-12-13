#!/usr/bin/env python3
"""
Synthesizer V Studio 2 (.svp v204) Capture Kit Generator for `vox`.

Generates 4 ready-to-open Synthesizer V Studio 2 Pro (.svp v204) project files
with a completely dry mixer (all FX disabled) and a synchronized JSON timing
manifest (`capture_manifest.json`) in `ref/capture_kit/`:

  1. 01_vowels_and_pitch_grid.svp
     Sustained English vowels (ah, eh, ee, oh, oo, ae, er, uh) across
     C3 (48), G3 (55), C4 (60), G4 (67), C5 (72) with 0.5s gaps.

  2. 02_cv_vcv_coarticulation_matrix.svp
     24 CV syllables (pa, pi, pu, ta, ti, tu, ka, ki, ku, ba, da, ga,
     sa, si, su, sha, fa, ha, ma, na, la, ra, wa, ya) + 5 VCV transitions
     (apa, ata, aka, asa, ama) to measure locus equations, VOT, fricative
     lip-rounding, and 0-65 ms post-voiceless breathiness decay.

  3. 03_all_9_parameter_sweeps.svp
     Sustained /a/ and /i/ notes with cubic-spline sweeps across all 9
     SynthV Studio 2 automation lanes: loudness, tension, breathiness,
     voicing, gender, toneShift, mouthOpening, vibratoEnv, pitchDelta.

  4. 04_singing_and_rap_phrases.svp
     Expressive legato leaps, melisma run, breathy phrase endings,
     whisper-to-belt crescendo, and rhythmic rap plosives.
"""

from __future__ import annotations

import argparse
import json
import math
import uuid
from pathlib import Path
from typing import Any

# Synthesizer V Studio 2 timing constants
BLICKS_PER_QUARTER = 705_600_000
DEFAULT_BPM = 120.0
SECONDS_PER_QUARTER = 60.0 / DEFAULT_BPM  # 0.5 s
BLICKS_PER_SECOND = int(BLICKS_PER_QUARTER / SECONDS_PER_QUARTER)  # 1,411,200,000

DEFAULT_VOICE_NAME = "Natalie 2"
DEFAULT_VOICE_LANGUAGE = "english"
DEFAULT_BACKEND_TYPE = "SVR3"
DEFAULT_VOICE_VERSION = "-1"

ALL_9_LANES = [
    "pitchDelta",
    "vibratoEnv",
    "loudness",
    "tension",
    "breathiness",
    "voicing",
    "gender",
    "toneShift",
    "mouthOpening",
]

LANE_DEFAULTS: dict[str, float] = {
    "pitchDelta": 0.0,
    "vibratoEnv": 1.0,
    "loudness": 0.0,
    "tension": 0.0,
    "breathiness": 0.0,
    "voicing": 1.0,
    "gender": 0.0,
    "toneShift": 0.0,
    "mouthOpening": 0.0,
}


def sec_to_blicks(seconds: float) -> int:
    return int(round(seconds * BLICKS_PER_SECOND))


def blicks_to_sec(blicks: int) -> float:
    return round(blicks / BLICKS_PER_SECOND, 6)


def midi_to_hz(midi: int) -> float:
    return round(440.0 * (2.0 ** ((midi - 69) / 12.0)), 3)


def make_note(
    onset_s: float,
    duration_s: float,
    pitch: int,
    lyrics: str,
    phonemes: str = "",
    accent: str = "",
    attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    note_attrs: dict[str, Any] = {
        "muted": False,
        "evenSyllableDuration": True,
    }
    if attributes:
        note_attrs.update(attributes)
    return {
        "uuid": uuid.uuid4().hex[:16],
        "musicalType": "singing",
        "lyrics": lyrics,
        "phonemes": phonemes,
        "accent": accent,
        "onset": sec_to_blicks(onset_s),
        "duration": sec_to_blicks(duration_s),
        "pitch": int(pitch),
        "detune": 0,
        "attributes": note_attrs,
        "takes": {
            "activeTakeId": 0,
            "takes": [
                {
                    "id": 0,
                    "seedDuration": 0,
                    "seedPitch": 0,
                    "seedTimbre": 0,
                    "liked": False,
                }
            ],
        },
    }


def make_svp_project(
    track_name: str,
    render_filename: str,
    notes: list[dict[str, Any]],
    param_points: dict[str, list[float]] | None = None,
    disp_color: str = "ff7db235",
    voice_name: str = DEFAULT_VOICE_NAME,
    voice_language: str = DEFAULT_VOICE_LANGUAGE,
    language_override: str = "",
    backend_type: str = DEFAULT_BACKEND_TYPE,
    voice_version: str = DEFAULT_VOICE_VERSION,
) -> dict[str, Any]:
    """Build a 100% schema-valid Synthesizer V Studio 2 v204 .svp dictionary."""
    project_uuid = str(uuid.uuid4())
    group_uuid = str(uuid.uuid4())
    ref_uuid = str(uuid.uuid4())

    parameters: dict[str, dict[str, Any]] = {}
    for lane in ALL_9_LANES:
        pts = (param_points or {}).get(lane, [])
        parameters[lane] = {"mode": "cubic", "points": pts}

    return {
        "version": 204,
        "uuid": project_uuid,
        "time": {
            "meter": [{"index": 0, "numerator": 4, "denominator": 4}],
            "tempo": [{"position": 0, "bpm": DEFAULT_BPM}],
            "startTimeSeconds": 0.0,
        },
        "library": [],
        "tracks": [
            {
                "name": track_name,
                "dispColor": disp_color,
                "dispOrder": 0,
                "renderEnabled": True,
                "mixer": {
                    "gainDecibel": 0.0,
                    "pan": 0.0,
                    "mute": False,
                    "solo": False,
                    "display": True,
                    "fxPresetName": "",
                    "fxParams": {
                        "room": {
                            "enabled": False,
                            "positionX": 0.0,
                            "positionY": 0.0,
                            "size": 15.0,
                            "reflectionGain": 0.0,
                        },
                        "postRoomEq": {
                            "enabled": False,
                            "filters": [
                                {
                                    "freq": 117.69999694824219,
                                    "gain": 0.0,
                                    "q": 0.709999978542328,
                                },
                                {
                                    "freq": 692.7999877929688,
                                    "gain": 0.0,
                                    "q": 0.709999978542328,
                                },
                                {
                                    "freq": 4077.699951171875,
                                    "gain": 0.0,
                                    "q": 0.709999978542328,
                                },
                            ],
                            "lowShelf": {"freq": 25.0, "gain": 0.0},
                        },
                        "compressor": {
                            "enabled": False,
                            "attack": 0.0,
                            "ratio": 4.0,
                            "threshold": -10.0,
                        },
                        "reverb": {
                            "enabled": False,
                            "type": "clean",
                            "preDelay": 0.050000000745058,
                            "decay": 1.0,
                            "dryWetRatio": 0.5,
                        },
                    },
                },
                "mainGroup": {
                    "name": "main",
                    "uuid": group_uuid,
                    "parameters": parameters,
                    "vocalModes": {},
                    "pitchControls": [],
                    "notes": notes,
                    "musicalScale": {"type": "Major", "root": "C"},
                },
                "mainRef": {
                    "uuid": ref_uuid,
                    "groupID": group_uuid,
                    "blickAbsoluteBegin": 0,
                    "blickAbsoluteEnd": -1,
                    "blickOffset": 0,
                    "pitchOffset": 0,
                    "mute": False,
                    "isInstrumental": False,
                    "database": {
                        "name": voice_name,
                        "language": voice_language,
                        "languageOverride": language_override,
                        "backendType": backend_type,
                        "version": voice_version,
                    },
                    "dictionary": "",
                    "voice": {
                        "vocalModeInherited": True,
                        "vocalModePreset": "",
                        "vocalModeParams": {},
                        "choirSeatingSeparation": 0.699999988079071,
                    },
                    "voicePresetName": "",
                    "takes": {
                        "activeTakeId": 0,
                        "takes": [
                            {
                                "id": 0,
                                "seedDuration": 0,
                                "seedPitch": 0,
                                "seedTimbre": 0,
                                "liked": False,
                            }
                        ],
                    },
                    "timestampLMR": 0,
                    "timestampLRSR": 0,
                },
                "groups": [],
            }
        ],
        "renderConfig": {
            "destination": "",
            "filename": render_filename,
            "numChannels": 1,
            "aspirationFormat": "noAspiration",
            "bitDepth": 24,
            "sampleRate": 48000,
            "exportMixDown": True,
            "exportPitch": False,
            "bypassPan": True,
            "bypassGain": False,
            "bypassEffects": True,
        },
        "projectMixer": {"linkRoomSettings": True},
        "loopBegin": 0,
        "loopEnd": 0,
        "loopEnabled": False,
    }


def add_lane_segment(
    param_points: dict[str, list[float]],
    lane: str,
    keyframes_sec_val: list[tuple[float, float]],
    pad_s: float = 0.05,
) -> None:
    """Append a bounded cubic-spline automation segment returning cleanly to default."""
    default_val = LANE_DEFAULTS[lane]
    pts = param_points.setdefault(lane, [])
    t_first = keyframes_sec_val[0][0]
    t_last = keyframes_sec_val[-1][0]
    # Anchor baseline just before segment
    pts.extend([sec_to_blicks(max(0.0, t_first - pad_s)), float(default_val)])
    for t_s, val in keyframes_sec_val:
        pts.extend([sec_to_blicks(t_s), float(val)])
    # Return to baseline just after segment
    pts.extend([sec_to_blicks(t_last + pad_s), float(default_val)])


def build_01_vowels_and_pitch_grid(
    voice_name: str = DEFAULT_VOICE_NAME,
    voice_language: str = DEFAULT_VOICE_LANGUAGE,
    language_override: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Project 1: 8 English vowels x 5 pitches (C3, G3, C4, G4, C5) with 0.5s gaps."""
    vowels = [
        ("ah", "aa", "ɑ"),
        ("eh", "eh", "ɛ"),
        ("ee", "iy", "i"),
        ("oh", "ow", "o"),
        ("oo", "uw", "u"),
        ("ae", "ae", "æ"),
        ("er", "er", "ɝ"),
        ("uh", "ah", "ʌ"),
    ]
    pitches = [
        ("C3", 48),
        ("G3", 55),
        ("C4", 60),
        ("G4", 67),
        ("C5", 72),
    ]

    notes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    t = 0.5  # 0.5s clean lead-in
    dur = 1.0
    gap = 0.5

    for note_name, midi in pitches:
        for label, arpabet, ipa in vowels:
            notes.append(make_note(t, dur, midi, lyrics=label, phonemes=arpabet))
            events.append(
                {
                    "id": f"vowel_{label}_{note_name}",
                    "category": "sustained_vowel",
                    "vowel": label,
                    "arpabet": arpabet,
                    "ipa": ipa,
                    "note_name": note_name,
                    "midi": midi,
                    "f0_hz": midi_to_hz(midi),
                    "start_s": round(t, 4),
                    "end_s": round(t + dur, 4),
                    "duration_s": dur,
                    "onset_blicks": sec_to_blicks(t),
                    "duration_blicks": sec_to_blicks(dur),
                }
            )
            t += dur + gap

    # Keep vibrato flat during vowel grid for clean F1-F5 & H1-H2 measurement
    param_points = {
        "vibratoEnv": [0, 0.0, sec_to_blicks(t + 0.5), 0.0],
    }

    svp = make_svp_project(
        track_name="01_Vowels_Pitch_Grid",
        render_filename="01_vowels_and_pitch_grid",
        notes=notes,
        param_points=param_points,
        disp_color="ff4a90e2",
        voice_name=voice_name,
        voice_language=voice_language,
        language_override=language_override,
    )
    return svp, events


def build_02_cv_vcv_coarticulation_matrix(
    voice_name: str = DEFAULT_VOICE_NAME,
    voice_language: str = DEFAULT_VOICE_LANGUAGE,
    language_override: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Project 2: 24 CV syllables + 5 VCV transitions for locus equations & breathiness."""
    # (syllable, arpabet, consonant, vowel, place, voicing_class)
    cv_items = [
        ("pa", "p aa", "p", "ah", "bilabial", "voiceless_stop"),
        ("pi", "p iy", "p", "ee", "bilabial", "voiceless_stop"),
        ("pu", "p uw", "p", "oo", "bilabial", "voiceless_stop"),
        ("ta", "t aa", "t", "ah", "alveolar", "voiceless_stop"),
        ("ti", "t iy", "t", "ee", "alveolar", "voiceless_stop"),
        ("tu", "t uw", "t", "oo", "alveolar", "voiceless_stop"),
        ("ka", "k aa", "k", "ah", "velar", "voiceless_stop"),
        ("ki", "k iy", "k", "ee", "velar", "voiceless_stop"),
        ("ku", "k uw", "k", "oo", "velar", "voiceless_stop"),
        ("ba", "b aa", "b", "ah", "bilabial", "voiced_stop"),
        ("da", "d aa", "d", "ah", "alveolar", "voiced_stop"),
        ("ga", "g aa", "g", "ah", "velar", "voiced_stop"),
        ("sa", "s aa", "s", "ah", "alveolar", "voiceless_fricative"),
        ("si", "s iy", "s", "ee", "alveolar", "voiceless_fricative"),
        ("su", "s uw", "s", "oo", "alveolar", "voiceless_fricative"),
        ("sha", "sh aa", "sh", "ah", "postalveolar", "voiceless_fricative"),
        ("fa", "f aa", "f", "ah", "labiodental", "voiceless_fricative"),
        ("ha", "hh aa", "h", "ah", "glottal", "voiceless_fricative"),
        ("ma", "m aa", "m", "ah", "bilabial", "nasal"),
        ("na", "n aa", "n", "ah", "alveolar", "nasal"),
        ("la", "l aa", "l", "ah", "alveolar", "liquid"),
        ("ra", "r aa", "r", "ah", "alveolar", "liquid"),
        ("wa", "w aa", "w", "ah", "bilabial", "glide"),
        ("ya", "y aa", "y", "ah", "palatal", "glide"),
    ]

    vcv_items = [
        ("apa", "ah", "aa", "pa", "p aa", "p", "bilabial", "voiceless_stop"),
        ("ata", "ah", "aa", "ta", "t aa", "t", "alveolar", "voiceless_stop"),
        ("aka", "ah", "aa", "ka", "k aa", "k", "velar", "voiceless_stop"),
        ("asa", "ah", "aa", "sa", "s aa", "s", "alveolar", "voiceless_fricative"),
        ("ama", "ah", "aa", "ma", "m aa", "m", "bilabial", "nasal"),
    ]

    notes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    midi = 60  # C4
    t = 0.5
    cv_dur = 0.75
    gap = 0.5

    for syl, ph, cons, vow, place, vclass in cv_items:
        notes.append(make_note(t, cv_dur, midi, lyrics=syl, phonemes=ph))
        events.append(
            {
                "id": f"cv_{syl}",
                "category": "cv_transition",
                "syllable": syl,
                "arpabet": ph,
                "consonant": cons,
                "vowel": vow,
                "place_of_articulation": place,
                "voicing_class": vclass,
                "midi": midi,
                "f0_hz": midi_to_hz(midi),
                "start_s": round(t, 4),
                "end_s": round(t + cv_dur, 4),
                "duration_s": cv_dur,
                "onset_blicks": sec_to_blicks(t),
                "duration_blicks": sec_to_blicks(cv_dur),
            }
        )
        t += cv_dur + gap

    t += 0.5  # extra separator before VCV block
    v1_dur = 0.5
    v2_dur = 0.75

    for label, l1, p1, l2, p2, cons, place, vclass in vcv_items:
        notes.append(make_note(t, v1_dur, midi, lyrics=l1, phonemes=p1))
        notes.append(make_note(t + v1_dur, v2_dur, midi, lyrics=l2, phonemes=p2))
        events.append(
            {
                "id": f"vcv_{label}",
                "category": "vcv_transition",
                "syllable": label,
                "arpabet": f"{p1} | {p2}",
                "consonant": cons,
                "vowel": "ah",
                "place_of_articulation": place,
                "voicing_class": vclass,
                "midi": midi,
                "f0_hz": midi_to_hz(midi),
                "start_s": round(t, 4),
                "c_boundary_s": round(t + v1_dur, 4),
                "end_s": round(t + v1_dur + v2_dur, 4),
                "duration_s": v1_dur + v2_dur,
                "onset_blicks": sec_to_blicks(t),
                "duration_blicks": sec_to_blicks(v1_dur + v2_dur),
            }
        )
        t += v1_dur + v2_dur + gap

    param_points = {
        "vibratoEnv": [0, 0.0, sec_to_blicks(t + 0.5), 0.0],
    }

    svp = make_svp_project(
        track_name="02_CV_VCV_Coarticulation",
        render_filename="02_cv_vcv_coarticulation_matrix",
        notes=notes,
        param_points=param_points,
        disp_color="ff50c878",
        voice_name=voice_name,
        voice_language=voice_language,
        language_override=language_override,
    )
    return svp, events


def build_03_all_9_parameter_sweeps(
    voice_name: str = DEFAULT_VOICE_NAME,
    voice_language: str = DEFAULT_VOICE_LANGUAGE,
    language_override: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Project 3: All 9 SynthV 2 automation lanes swept on /a/ and /i/."""
    # (lane, start_val, mid_val, end_val, unit)
    sweeps = [
        ("loudness", -18.0, 0.0, 6.0, "dB"),
        ("tension", -1.0, 0.0, 1.0, "normalized"),
        ("breathiness", -1.0, 0.0, 1.0, "normalized"),
        ("voicing", 1.0, 0.5, 0.0, "normalized"),
        ("gender", -1.0, 0.0, 1.0, "normalized"),
        ("toneShift", -400.0, 0.0, 400.0, "cents"),
        ("mouthOpening", -1.0, 0.0, 1.0, "normalized"),
        ("vibratoEnv", 0.0, 1.0, 2.0, "multiplier"),
        ("pitchDelta", -200.0, 0.0, 200.0, "cents"),
    ]
    vowels = [("ah", "aa"), ("ee", "iy")]

    notes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    param_points: dict[str, list[float]] = {lane: [] for lane in ALL_9_LANES}

    midi = 60  # C4
    t = 0.5
    dur = 3.0
    gap = 0.5

    for vow_label, arpabet in vowels:
        for lane, v_start, v_mid, v_end, unit in sweeps:
            notes.append(make_note(t, dur, midi, lyrics=vow_label, phonemes=arpabet))
            # Sweep over [t + 0.25, t + dur - 0.25] with hold edges
            add_lane_segment(
                param_points,
                lane,
                [
                    (t, v_start),
                    (t + 0.25, v_start),
                    (t + dur * 0.5, v_mid),
                    (t + dur - 0.25, v_end),
                    (t + dur, v_end),
                ],
                pad_s=0.08,
            )
            # Suppress vibrato during non-vibrato sweeps for clean spectral readout
            if lane != "vibratoEnv":
                add_lane_segment(
                    param_points,
                    "vibratoEnv",
                    [(t, 0.0), (t + dur, 0.0)],
                    pad_s=0.05,
                )

            events.append(
                {
                    "id": f"sweep_{lane}_{vow_label}",
                    "category": "parameter_sweep",
                    "parameter": lane,
                    "vowel": vow_label,
                    "arpabet": arpabet,
                    "sweep_start": v_start,
                    "sweep_mid": v_mid,
                    "sweep_end": v_end,
                    "unit": unit,
                    "midi": midi,
                    "f0_hz": midi_to_hz(midi),
                    "start_s": round(t, 4),
                    "end_s": round(t + dur, 4),
                    "duration_s": dur,
                    "onset_blicks": sec_to_blicks(t),
                    "duration_blicks": sec_to_blicks(dur),
                }
            )
            t += dur + gap

    svp = make_svp_project(
        track_name="03_All_9_Parameter_Sweeps",
        render_filename="03_all_9_parameter_sweeps",
        notes=notes,
        param_points=param_points,
        disp_color="fff5a623",
        voice_name=voice_name,
        voice_language=voice_language,
        language_override=language_override,
    )
    return svp, events


def build_04_singing_and_rap_phrases(
    voice_name: str = DEFAULT_VOICE_NAME,
    voice_language: str = DEFAULT_VOICE_LANGUAGE,
    language_override: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Project 4: Expressive singing leaps, melisma, breathy ending, whisper-to-belt, rap."""
    notes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    param_points: dict[str, list[float]] = {lane: [] for lane in ALL_9_LANES}

    t = 0.5

    # Phrase 1: Expressive legato leaps (C4 -> G4 -> C5 -> G4 -> E4 -> C4)
    p1_start = t
    leap_notes = [
        (60, 0.75, "ah", "aa"),
        (67, 0.75, "oh", "ow"),
        (72, 1.25, "ee", "iy"),
        (67, 0.5, "ah", "aa"),
        (64, 0.5, "eh", "eh"),
        (60, 1.25, "oo", "uw"),
    ]
    for midi, d, lyr, ph in leap_notes:
        notes.append(make_note(t, d, midi, lyrics=lyr, phonemes=ph))
        t += d
    events.append(
        {
            "id": "phrase_01_legato_leaps",
            "category": "singing_phrase",
            "sub_type": "legato_leaps",
            "start_s": round(p1_start, 4),
            "end_s": round(t, 4),
            "duration_s": round(t - p1_start, 4),
            "midi_sequence": [n[0] for n in leap_notes],
        }
    )
    t += 1.0

    # Phrase 2: Fast melisma run on /a/ using SynthV "-" continuation notes
    p2_start = t
    melisma_pitches = [60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60]
    for i, midi in enumerate(melisma_pitches):
        d = 0.1875 if i < len(melisma_pitches) - 1 else 1.0
        lyr = "ah" if i == 0 else "-"
        ph = "aa" if i == 0 else ""
        notes.append(make_note(t, d, midi, lyrics=lyr, phonemes=ph))
        t += d
    events.append(
        {
            "id": "phrase_02_melisma_run",
            "category": "singing_phrase",
            "sub_type": "melisma_run",
            "start_s": round(p2_start, 4),
            "end_s": round(t, 4),
            "duration_s": round(t - p2_start, 4),
            "midi_sequence": melisma_pitches,
        }
    )
    t += 1.0

    # Phrase 3: Breathy phrase ending (descending with rising breathiness & tapering loudness)
    p3_start = t
    breathy_notes = [
        (67, 0.5, "la", "l aa"),
        (65, 0.5, "oh", "ow"),
        (64, 0.5, "ah", "aa"),
        (62, 0.5, "eh", "eh"),
        (60, 1.75, "ah", "aa"),
    ]
    for midi, d, lyr, ph in breathy_notes:
        notes.append(make_note(t, d, midi, lyrics=lyr, phonemes=ph))
        t += d
    add_lane_segment(
        param_points,
        "breathiness",
        [(p3_start, 0.0), (t - 1.5, 0.15), (t - 0.5, 0.75), (t, 0.9)],
    )
    add_lane_segment(
        param_points,
        "loudness",
        [(p3_start, 0.0), (t - 1.5, 0.0), (t - 0.5, -6.0), (t, -14.0)],
    )
    events.append(
        {
            "id": "phrase_03_breathy_ending",
            "category": "singing_phrase",
            "sub_type": "breathy_ending",
            "start_s": round(p3_start, 4),
            "end_s": round(t, 4),
            "duration_s": round(t - p3_start, 4),
            "midi_sequence": [n[0] for n in breathy_notes],
        }
    )
    t += 1.0

    # Phrase 4: Whisper-to-belt crescendo on sustained G4 (4.0s)
    p4_start = t
    p4_dur = 4.0
    notes.append(make_note(t, p4_dur, 67, lyrics="ah", phonemes="aa"))
    add_lane_segment(
        param_points,
        "voicing",
        [(t, 0.05), (t + 1.0, 0.6), (t + 2.0, 1.0), (t + p4_dur, 1.0)],
    )
    add_lane_segment(
        param_points,
        "breathiness",
        [(t, 0.85), (t + 1.5, 0.2), (t + 3.0, -0.3), (t + p4_dur, -0.35)],
    )
    add_lane_segment(
        param_points,
        "tension",
        [(t, -0.8), (t + 1.5, 0.0), (t + 3.0, 0.75), (t + p4_dur, 0.9)],
    )
    add_lane_segment(
        param_points,
        "loudness",
        [(t, -14.0), (t + 1.5, -4.0), (t + 3.0, 3.0), (t + p4_dur, 4.5)],
    )
    add_lane_segment(
        param_points,
        "mouthOpening",
        [(t, -0.4), (t + 2.0, 0.2), (t + p4_dur, 0.85)],
    )
    add_lane_segment(
        param_points,
        "vibratoEnv",
        [(t, 0.0), (t + 2.2, 0.2), (t + 3.0, 1.2), (t + p4_dur, 1.4)],
    )
    t += p4_dur
    events.append(
        {
            "id": "phrase_04_whisper_to_belt",
            "category": "singing_phrase",
            "sub_type": "whisper_to_belt_crescendo",
            "start_s": round(p4_start, 4),
            "end_s": round(t, 4),
            "duration_s": p4_dur,
            "midi_sequence": [67],
        }
    )
    t += 1.0

    # Phrase 5: Rhythmic rap plosives (tight 16th/8th cadence, >= 187.5ms contiguous for SynthV 2)
    p5_start = t
    rap_seq = [
        (55, 0.1875, "pa", "p aa"),
        (55, 0.1875, "ta", "t aa"),
        (57, 0.1875, "ka", "k aa"),
        (55, 0.1875, "ta", "t aa"),
        (53, 0.25, "ba", "b aa"),
        (55, 0.25, "da", "d aa"),
        (57, 0.1875, "ga", "g aa"),
        (55, 0.25, "sa", "s aa"),
        (55, 0.1875, "sha", "sh aa"),
        (57, 0.1875, "pa", "p aa"),
        (55, 0.1875, "ta", "t aa"),
        (53, 0.25, "ka", "k aa"),
    ]
    for midi, d, lyr, ph in rap_seq:
        notes.append(make_note(t, d, midi, lyrics=lyr, phonemes=ph))
        t += d
    add_lane_segment(
        param_points,
        "vibratoEnv",
        [(p5_start, 0.0), (t, 0.0)],
    )
    events.append(
        {
            "id": "phrase_05_rap_plosives",
            "category": "rap_phrase",
            "sub_type": "rhythmic_rap_plosives",
            "start_s": round(p5_start, 4),
            "end_s": round(t, 4),
            "duration_s": round(t - p5_start, 4),
            "midi_sequence": [n[0] for n in rap_seq],
            "syllables": [n[2] for n in rap_seq],
        }
    )

    svp = make_svp_project(
        track_name="04_Singing_And_Rap_Phrases",
        render_filename="04_singing_and_rap_phrases",
        notes=notes,
        param_points=param_points,
        disp_color="ffe05a7a",
        voice_name=voice_name,
        voice_language=voice_language,
        language_override=language_override,
    )
    return svp, events


def generate_all(
    output_dir: Path,
    voice_name: str = DEFAULT_VOICE_NAME,
    voice_language: str = DEFAULT_VOICE_LANGUAGE,
    language_override: str = "",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("01_vowels_and_pitch_grid.svp", build_01_vowels_and_pitch_grid),
        ("02_cv_vcv_coarticulation_matrix.svp", build_02_cv_vcv_coarticulation_matrix),
        ("03_all_9_parameter_sweeps.svp", build_03_all_9_parameter_sweeps),
        ("04_singing_and_rap_phrases.svp", build_04_singing_and_rap_phrases),
    ]

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "svp_version": 204,
        "voice": {
            "name": voice_name,
            "language": voice_language,
            "languageOverride": language_override,
            "backendType": DEFAULT_BACKEND_TYPE,
            "version": DEFAULT_VOICE_VERSION,
        },
        "bpm": DEFAULT_BPM,
        "blicks_per_quarter": BLICKS_PER_QUARTER,
        "blicks_per_second": BLICKS_PER_SECOND,
        "recommended_render": {
            "sample_rate": 48000,
            "bit_depth": 24,
            "channels": 1,
            "dry_mixer": True,
        },
        "projects": {},
    }

    for filename, fn in builders:
        svp_obj, events = fn(
            voice_name=voice_name,
            voice_language=voice_language,
            language_override=language_override,
        )
        svp_path = output_dir / filename
        svp_path.write_text(json.dumps(svp_obj, indent=2), encoding="utf-8")
        stem = svp_path.stem
        manifest["projects"][stem] = {
            "svp_file": filename,
            "expected_wav": f"{stem}.wav",
            "note_count": len(svp_obj["tracks"][0]["mainGroup"]["notes"]),
            "event_count": len(events),
            "total_duration_s": round(
                max((e["end_s"] for e in events), default=0.0) + 0.5, 4
            ),
            "events": events,
        }
        print(
            f"Generated {svp_path} "
            f"({manifest['projects'][stem]['note_count']} notes, "
            f"{manifest['projects'][stem]['total_duration_s']}s)"
        )

    manifest_path = output_dir / "capture_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {manifest_path}")
    return manifest_path


def main() -> None:
    default_out = Path(__file__).resolve().parent.parent / "ref" / "capture_kit"
    parser = argparse.ArgumentParser(
        description="Generate Synthesizer V Studio 2 (.svp v204) capture kit projects."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help=f"Output directory (default: {default_out})",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=DEFAULT_VOICE_NAME,
        help=f"Voice database name (default: {DEFAULT_VOICE_NAME})",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=DEFAULT_VOICE_LANGUAGE,
        help=f"Voice database language (default: {DEFAULT_VOICE_LANGUAGE})",
    )
    parser.add_argument(
        "--language-override",
        type=str,
        default="",
        help="Cross-lingual synthesis language override (e.g. 'english')",
    )
    args = parser.parse_args()
    generate_all(
        args.out,
        voice_name=args.voice,
        voice_language=args.language,
        language_override=args.language_override,
    )


if __name__ == "__main__":
    main()
