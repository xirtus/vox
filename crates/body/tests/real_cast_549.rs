use std::path::Path;
use vox_body::{
    cast::CastCatalog,
    health::VoiceHealth,
    score,
    sing::LEAD_IN,
};

#[test]
fn real_cast_549_loads_cleanly_and_passes_stratified_physics_health() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/vox_cast_real_818.csv");
    let cat = CastCatalog::from_file(&path).expect("real cast CSV");
    assert!(cat.voices.len() >= 800, "expected >=800 real voices, got {}", cat.voices.len());

    // Zero duplicate IDs, strictly permissive licenses only.
    let mut ids = std::collections::BTreeSet::new();
    let mut cc0 = 0usize;
    let mut cc_by = 0usize;
    for v in &cat.voices {
        assert!(ids.insert(v.id.as_str()), "duplicate id {}", v.id);
        match v.license.as_str() {
            "CC0-1.0" => cc0 += 1,
            "CC BY 4.0" => cc_by += 1,
            other => panic!("unexpected license {other} for {}", v.id),
        }
        assert!((0.0..=1.0).contains(&v.spec.register));
    }
    assert!(cc0 >= 480 && cc_by >= 300, "cc0={cc0} cc_by={cc_by}");

    // Synthesize 15 stratified real speakers spanning bass..soprano across all 3 sources.
    let n = cat.voices.len();
    let mut passed = 0usize;
    let mut min_c = f64::MAX;
    let mut max_c = 0.0_f64;
    for i in 0..15 {
        let idx = (i * (n - 1)) / 14;
        let v = &cat.voices[idx];
        let (anchor, controls) = v.materialize();
        let midi = v.comfort_midi.round();
        let notes = score::parse(&format!("M AA1 {midi} 0.9")).unwrap();
        let (audio, _, _, _) = anchor.perform_all(&notes, 60., controls, 1, 60., 0);
        let want = 440.0 * 2.0_f64.powf((midi - 69.0) / 12.0);
        let h = VoiceHealth::measure(&audio, LEAD_IN + 0.3, LEAD_IN + 0.7, want);
        eprintln!(
            "[CAST] {:12} {:13} {:14} reg={:.2} m={midi:.0} r={:.3} c={:.0}Hz rms={:.4}",
            v.id, v.source, v.accent, v.spec.register, h.harmonicity_r, h.centroid_hz, h.rms
        );
        assert!(h.check().is_ok(), "{} failed VoiceHealth: {h:?}", v.id);
        min_c = min_c.min(h.centroid_hz);
        max_c = max_c.max(h.centroid_hz);
        passed += 1;
    }
    assert_eq!(passed, 15);
    assert!(max_c > min_c * 1.4, "collapsed register spread: {min_c:.0}..{max_c:.0} Hz");
    eprintln!("[CAST] total={} (CC0={cc0}, CC-BY-4.0={cc_by}) 15/15 PASS centroid_span={min_c:.0}..{max_c:.0}Hz", cat.voices.len());
}
