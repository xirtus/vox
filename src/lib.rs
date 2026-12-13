//! `moan-vox` — Pure-Rust, zero-dependency physical modeling human voice synthesizer.
//!
//! Features 2×-oversampled Liljencrants-Fant (LF) glottal excitation, a coupled
//! 48-section Kelly-Lochbaum vocal & nasal tract waveguide, ZDF formant precision
//! reinforcer, Lindblom/Sussman locus-equation coarticulation, Öhman anticipatory
//! lip-rounding, Löfqvist/McGowan consonant-induced glottal-abduction breathiness,
//! House-Fairbanks/Sundberg micro-prosody, 12 calibrated voice archetypes, 8 vocal
//! modes, and a built-in vocal channel FX strip.

pub mod dsp;
pub mod instrument;
pub mod reverb;
pub mod vocal;
pub mod wav;
pub mod wear;

pub use instrument::{ControlGroup, ControlSpec, PmsInstrument};
pub use vocal::{
    Phoneme, PhonemeEvent, PlaceOfArticulation, VocalMode, VocalParams, VocalSynth, VocalVoiceKind,
};
pub use wear::{Wear, WearDomain};

// ───────────────────────── Zero-Dependency WASM C-ABI Bridge
#[cfg(target_arch = "wasm32")]
mod wasm_abi {
    use core::cell::UnsafeCell;

    use crate::instrument::PmsInstrument;
    use crate::vocal::{Phoneme, VocalMode, VocalSynth, VocalVoiceKind};

    const MAX_BLOCK: usize = 128;

    struct WasmCell<T>(UnsafeCell<T>);

    // SAFETY: `wasm32-unknown-unknown` without atomics is strictly single-threaded
    // inside each `AudioWorkletGlobalScope`.
    unsafe impl<T> Sync for WasmCell<T> {}

    impl<T> WasmCell<T> {
        const fn new(val: T) -> Self {
            Self(UnsafeCell::new(val))
        }

        #[inline]
        #[allow(clippy::mut_from_ref)]
        unsafe fn get_mut(&self) -> &mut T {
            &mut *self.0.get()
        }

        #[inline]
        fn as_ptr(&self) -> *const T {
            self.0.get()
        }
    }

    static SYNTH: WasmCell<Option<VocalSynth>> = WasmCell::new(None);
    static SAMPLE_RATE: WasmCell<f64> = WasmCell::new(48_000.0);
    static OUT_L: WasmCell<[f32; MAX_BLOCK]> = WasmCell::new([0.0; MAX_BLOCK]);
    static OUT_R: WasmCell<[f32; MAX_BLOCK]> = WasmCell::new([0.0; MAX_BLOCK]);
    static TRACT: WasmCell<[f32; 16]> = WasmCell::new([0.35; 16]);

    #[inline]
    fn with_synth(f: impl FnOnce(&mut VocalSynth)) {
        // SAFETY: Single-threaded wasm32 audio thread; no re-entrant calls.
        if let Some(synth) = unsafe { SYNTH.get_mut().as_mut() } {
            f(synth);
        }
    }

    /// Initialize Moan-Vox at `sample_rate` Hz with voice archetype `voice_idx` (0..11).
    #[no_mangle]
    pub extern "C" fn vox_init(sample_rate: f64, voice_idx: u32) {
        let fs = if sample_rate.is_finite() && (8_000.0..=384_000.0).contains(&sample_rate) {
            sample_rate
        } else {
            48_000.0
        };
        let kind = VocalVoiceKind::ALL
            .get(voice_idx as usize)
            .copied()
            .unwrap_or(VocalVoiceKind::SopranoPop);
        let synth = VocalSynth::new(kind, fs, 2026);
        let prof = synth.tract_profile();
        // SAFETY: Single-threaded wasm32 audio thread.
        unsafe {
            *SAMPLE_RATE.get_mut() = fs;
            *SYNTH.get_mut() = Some(synth);
            *TRACT.get_mut() = prof;
            OUT_L.get_mut().fill(0.0);
            OUT_R.get_mut().fill(0.0);
        }
    }

    /// Switch to voice archetype `voice_idx` (0..11).
    #[no_mangle]
    pub extern "C" fn vox_load_voice(voice_idx: u32) {
        if let Some(&kind) = VocalVoiceKind::ALL.get(voice_idx as usize) {
            // SAFETY: Single-threaded wasm32 audio thread.
            unsafe {
                let fs = *SAMPLE_RATE.get_mut();
                let synth = VocalSynth::new(kind, fs, 2026);
                *TRACT.get_mut() = synth.tract_profile();
                *SYNTH.get_mut() = Some(synth);
            }
        }
    }

    /// Trigger MIDI Note On (`note` 0..127, `vel` 0..127).
    #[no_mangle]
    pub extern "C" fn vox_note_on(note: u8, vel: u8) {
        with_synth(|s| s.note_on(note & 127, vel & 127));
    }

    /// Trigger MIDI Note Off (`note` 0..127).
    #[no_mangle]
    pub extern "C" fn vox_note_off(note: u8) {
        with_synth(|s| s.note_off(note & 127));
    }

    /// Send MIDI Control Change (`cc` 0..127, `val` 0..127).
    #[no_mangle]
    pub extern "C" fn vox_cc(cc: u8, val: u8) {
        with_synth(|s| s.control_change(cc & 127, val & 127));
    }

    /// Send 14-bit MIDI Pitch Bend (`val14` 0..16383, center = 8192).
    #[no_mangle]
    pub extern "C" fn vox_pitch_bend(val14: u16) {
        with_synth(|s| s.pitch_bend(val14.min(16383)));
    }

    /// Select an active IPA/ARPAbet phoneme by index (`0..32`).
    #[no_mangle]
    pub extern "C" fn vox_set_phoneme(phoneme_idx: u32) {
        if let Some(&p) = Phoneme::ALL.get(phoneme_idx as usize) {
            with_synth(|s| s.set_phoneme(p));
        }
    }

    /// Select a VocalMode by index (`0..7`).
    #[no_mangle]
    pub extern "C" fn vox_set_mode(mode_idx: u32) {
        if let Some(&m) = VocalMode::ALL.get(mode_idx as usize) {
            with_synth(|s| s.set_vocal_mode(m));
        }
    }

    /// Immediately silence all active voices.
    #[no_mangle]
    pub extern "C" fn vox_panic() {
        with_synth(|s| s.panic());
    }

    /// Render `n` stereo frames (clamped to 128) into `OUT_L` / `OUT_R`.
    #[no_mangle]
    pub extern "C" fn vox_render(n: usize) {
        let len = n.min(MAX_BLOCK);
        if len == 0 {
            return;
        }
        // SAFETY: Single-threaded wasm32 audio thread; disjoint static buffers.
        let (out_l, out_r) = unsafe { (&mut OUT_L.get_mut()[..len], &mut OUT_R.get_mut()[..len]) };
        if let Some(synth) = unsafe { SYNTH.get_mut().as_mut() } {
            synth.render(out_l, out_r);
            unsafe {
                *TRACT.get_mut() = synth.tract_profile();
            }
        } else {
            out_l.fill(0.0);
            out_r.fill(0.0);
        }
    }

    /// Pointer to the left-channel output buffer (`[f32; 128]`).
    #[no_mangle]
    pub extern "C" fn vox_out_l_ptr() -> *const f32 {
        OUT_L.as_ptr() as *const f32
    }

    /// Pointer to the right-channel output buffer (`[f32; 128]`).
    #[no_mangle]
    pub extern "C" fn vox_out_r_ptr() -> *const f32 {
        OUT_R.as_ptr() as *const f32
    }

    /// Pointer to the live 16-point vocal tract area profile (`[f32; 16]`).
    #[no_mangle]
    pub extern "C" fn vox_tract_profile_ptr() -> *const f32 {
        TRACT.as_ptr() as *const f32
    }
}
