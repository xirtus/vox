//! Driven and frozen transfer. Match each playback domain including
//! its own radiation, moving-wall compliance and nasal coupling. Analysis only.
//! The pressure and velocity states of the playing voice are never reused.
use crate::{airway::Airway, modal::Field, moving3d::MovingField, tract::Shape};
use chimera::{
    airway::frequency::linspace,
    analysis::fft::Fft,
    math::{PI, cos, sqrt},
};

#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Model {
    #[default]
    Moving,
    Branched,
    Spatial,
    Reference,
    // Analysis controls for the printed replicas. Keep the length,
    // volumes, radiation and branch losses but remove wall motion.
    TubeCast,
    BranchCast,
    SpatialCast,
}

impl Model {
    pub(crate) fn uses_spatial_pose(&self) -> bool {
        matches!(self, Self::Spatial | Self::SpatialCast)
    }
}

fn magnitude(fs: f64, hz: &[f64], mut tick: impl FnMut(f64) -> f64) -> Vec<f64> {
    // ~85 ms, tapered only at the very end. Pad before interpolation to
    // preserve narrow peaks and use the exact same axis as the tree solve.
    let samples = (fs * 8192. / 96000.).round() as usize;
    let n = (2 * samples).next_power_of_two();
    let mut re = vec![0.; n];
    let mut im = vec![0.; n];
    let tail = samples / 6;
    for (i, v) in re.iter_mut().take(samples).enumerate() {
        *v = tick(if i == 0 { 1. } else { 0. });
        if samples - i <= tail {
            *v *= 0.5 - 0.5 * cos(PI * (samples - 1 - i) as f64 / tail as f64);
        }
    }
    Fft::new(n).transform(&mut re, &mut im);
    let mag = |k: usize| sqrt(re[k] * re[k] + im[k] * im[k]);
    hz.iter()
        .map(|freq| {
            let u = freq * n as f64 / fs;
            let j = u as usize;
            let t = u - j as f64;
            mag(j) * (1. - t) + mag(j + 1) * t
        })
        .collect()
}
pub(crate) fn evaluate(
    model: Model,
    index: usize,
    shape: &Shape,
    aperture: f64,
    fs: f64,
    weights: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let hz = linspace(40., 6000., 501);
    match model {
        Model::Moving => crate::airway::analyze(shape, aperture, false, false, fs),
        Model::Branched => crate::airway::analyze(shape, aperture, true, false, fs),
        Model::TubeCast => crate::airway::analyze(shape, aperture, false, true, fs),
        Model::BranchCast => crate::airway::analyze(shape, aperture, true, true, fs),
        Model::Reference => {
            let mut field = Field::new(index, fs);
            let gain = magnitude(fs, &hz, |input| {
                field.step(input);
                field.flow
            });
            (hz, gain.clone(), gain)
        }
        Model::Spatial | Model::SpatialCast => {
            // Drive the very same mesh and radiation load in both tests.
            // Turning off wall *sound* would still feed the wall flow back
            // into the air. The printed fixture has no such branch.
            let instrument = || {
                if matches!(model, Model::SpatialCast) {
                    MovingField::rigid_pose(index, fs, shape, weights)
                } else {
                    MovingField::frozen(index, fs, shape, weights)
                }
            };
            let mut sealed_field = instrument();
            let sealed = magnitude(fs, &hz, |input| {
                sealed_field.step(input, 0.);
                sealed_field.flow
            });
            if aperture <= 0. {
                return (hz, sealed.clone(), sealed);
            }
            let mut field = instrument();
            let mut load = Airway::new(fs, shape, true);
            load.set_shape(shape, aperture, 1);
            load.net.snap_to_targets();
            let port = load.nasal3d.unwrap();
            // The live solver converts Pa to dyn/cm² between each 3D
            // pressure step and the next nasal network step. Preserve that
            // ordering here. Use flow at the two nostrils and at the lips.
            let actual = magnitude(fs, &hz, |input| {
                load.step([0.; 5], 0.);
                field.step(input, load.net.u[load.velum]);
                load.net.set_fixed_pressure(port, field.velum * 10.);
                field.flow + load.nostril_flows().iter().sum::<f64>()
            });
            (hz, actual, sealed)
        }
    }
}

/// A second Moving 3D field driven by the airflow and the moving geometry
/// of a live voice. For offline measurements on one scan. Each field keeps
/// its own acoustic pressure, compliant lining, wall losses and nasal load.
/// Unlike a second voice with the same commands, the pressure in this copy
/// cannot change the articulators or the folds.
pub struct DrivenTract {
    field: Box<MovingField>,
    load: Airway,
    loss: f64,
    fs: f64,
    seconds: f64,
}

impl DrivenTract {
    /// Pass a fresh, previewed twin of the donor with the desired fixed
    /// ConstrictionLoss. Use the integration rate as the output rate.
    pub fn from_preview(twin: crate::Voice) -> Self {
        use crate::controls::Key;
        assert_eq!(twin.seconds, 0.);
        assert_eq!(twin.remaining, twin.control_count);
        assert_eq!(twin.output_rate, twin.fs);
        assert_eq!(twin.filtered[Key::TrillSite], 0.);
        Self {
            field: twin.spatial.expect("expected Moving 3D"),
            load: twin.airway,
            loss: twin.filtered.fraction(Key::ConstrictionLoss),
            fs: twin.fs,
            seconds: 0.,
        }
    }

    /// Call immediately AFTER each integration step. Return the lip flow
    /// and the sum of nostril flows in mL/s, before sound radiation.
    pub fn step(&mut self, donor: &crate::Voice) -> [f64; 2] {
        use crate::controls::Key;
        // Preview already installed the first control interval.
        let initial = self.seconds == 0.;
        self.seconds += 1. / self.fs;
        assert_eq!(self.seconds, donor.seconds, "missed a donor step");
        let field = &mut self.field;
        let load = &mut self.load;
        if !initial && donor.remaining + 1 == donor.control_count {
            let live = donor.spatial.as_ref().expect("expected Moving 3D");
            assert_eq!(donor.fs, self.fs);
            assert_eq!(donor.output_rate, self.fs);
            assert_eq!(
                donor.transition.weights[field.index], 1.,
                "single scan only"
            );
            assert_eq!(donor.filtered[Key::TrillSite], 0., "trills change geometry");
            if live.continuous {
                field.interpolate();
            }
            let count = donor.control_count;
            field.read_pressure(count);
            field.configure_trill(&donor.filtered, &donor.shape);
            field.set_jets(
                self.loss,
                donor.filtered.fraction(Key::JetMouth) * donor.airway.net.noise_scale,
            );
            field.deform(&donor.shape, count);
            load.set_shape(&donor.shape, donor.mouth.x[4], count);
        }
        // The nasal network sees its own preceding velar pressure. Use
        // signed volume flow entering the tract, including cover motion.
        load.step([0.; 5], 0.);
        // Record the imposed glottal flow in the network as well. Otherwise
        // a nearly closed nose and an undriven trachea can trigger the
        // network's global silence reset in the middle of a voiced frame.
        load.net.u[load.glottis] = donor.airway.flow();
        let input = load.flow() - donor.folds.cover_draw[1];
        // A pressure dipole adds no net inlet flow, so replay its force
        // separately from the flow. Never draw a new noise realization.
        let wake = donor.spatial.as_ref().unwrap().last_wake;
        field.step_with_wake(input, load.net.u[load.velum], wake);
        load.net
            .set_fixed_pressure(load.nasal3d.unwrap(), field.velum * 10.);
        [field.flow, load.nostril_flows().iter().sum()]
    }
}

impl crate::Voice {
    /// Freeze the current Moving 3D pose, keeping both wall compliance and
    /// nasal coupling. The first gain is outlet volume flow per glottal flow.
    /// This diagnostic allocates independent fields off the audio thread.
    pub fn spatial_response(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let field = self.spatial.as_ref().expect("expected Moving 3D");
        evaluate(
            Model::Spatial,
            field.index,
            &self.shape,
            self.mouth.x[4],
            self.fs,
            Some(&self.transition.weights),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tract::scans;
    use chimera::airway::frequency::find_peaks;
    #[test]
    fn measuring_a_spatial_pose_cannot_change_the_next_sample() {
        use crate::{
            Solver, Voice,
            controls::{Controls, Key},
        };
        let mut controls = Controls::default();
        controls.set(Key::Scan, 15.);
        controls.set(Key::Velum, 10.);
        controls.set(Key::Jaw, 5.);
        let run = |measure: bool| {
            let mut voice = Voice::new(48000., Solver::Spatial, controls.clone());
            voice.preview();
            let mut sound = [0.; 4800];
            voice.render(&mut sound);
            if measure {
                let (hz, open, closed) = voice.spatial_response();
                assert_eq!(hz.len(), 501);
                assert!(open.iter().all(|g| g.is_finite() && *g >= 0.));
                assert!(open.iter().zip(closed).any(|(x, y)| (x - y).abs() > 0.01));
            }
            voice.render(&mut sound);
            sound
        };
        let sound = run(false);
        assert!(sound.iter().any(|v| v.abs() > 1e-6));
        assert_eq!(run(true), sound);
    }

    #[test]
    fn changing_only_the_probe_pitch_moves_harmonics_but_keeps_the_tract() {
        use crate::airway::probe;
        use chimera::math::hypot;
        for i in 0..crate::tract::N_SCAN {
            let pose = Shape::new(i);
            let (_, a, low) = probe(&pose, 26., 96000., 120.);
            let (_, b, high) = probe(&pose, 26., 96000., 240.);
            assert_eq!(a, b);
            assert!(a.iter().all(|x| x.is_finite()));
            for (k, &[x, y]) in high.iter().enumerate() {
                assert_eq!(low[2 * k + 1], [x, y]);
                assert_eq!(a[24 * (k + 1)], hypot(x, y));
            }
            let (_, sealed, _) = probe(&pose, 0., 96000., 120.);
            assert_ne!(a, sealed);
            let (_, _, oral) = evaluate(Model::Branched, i, &pose, 26., 96000., None);
            // Both grids include exactly 6 kHz.
            assert_eq!(oral.last(), sealed.last());
        }
    }

    #[test]
    fn reference_peaks_follow_the_fixed_cast_even_when_the_editor_moves() {
        for i in [1, 3, 5, 23, 25, 27] {
            let mut shape = Shape::new(i);
            shape.length *= 1.15;
            let (hz, actual, sealed) = evaluate(Model::Reference, i, &shape, 74., 96000., None);
            assert_eq!(actual, sealed);
            let peaks = find_peaks(&hz, &actual, 80.);
            assert!(peaks.len() >= 3);
            for (peak, cast) in peaks.iter().zip(&scans()[i].measured).take(3) {
                assert!(
                    (peak.freq / cast - 1.).abs() < 0.12,
                    "{} {} {}",
                    i,
                    peak.freq,
                    cast
                );
            }
        }
    }
    #[test]
    fn spatial_cast_ignores_wall_drive_but_keeps_pose_and_nasal_port() {
        for i in [1, 25] {
            let mut shape = Shape::new(i);
            let cast = |s: &Shape| evaluate(Model::SpatialCast, i, s, 68., 96000., None);
            let before = cast(&shape);
            shape.wall_locality = 1.;
            assert_eq!(before, cast(&shape));
            let (_, open, closed) = evaluate(Model::Spatial, i, &shape, 68., 96000., None);
            assert_ne!(before.1, before.2);
            assert_ne!(before.1, open);
            assert_ne!(before.2, closed);
            shape.length += 11.;
            assert_ne!(before.2, cast(&shape).2);
        }
    }
    #[test]
    fn a_still_spatial_pose_excludes_wall_kick_but_keeps_velopharyngeal_load() {
        let mut pose = Shape::new(1);
        let (_, rest, _) = evaluate(Model::Spatial, 1, &pose, 0., 88200., None);
        pose.length += 11.;
        for i in 14..21 {
            pose.area[i] *= 0.55;
        }
        let (_, actual, sealed) = evaluate(Model::Spatial, 1, &pose, 55., 88200., None);
        let (_, closed, control) = evaluate(Model::Spatial, 1, &pose, 0., 88200., None);
        assert_eq!(sealed, closed);
        assert_eq!(closed, control);
        for y in [&actual, &sealed] {
            assert!(y.iter().all(|x| x.is_finite() && *x < 100.));
            assert!((y[0] - 1.).abs() < 0.25, "{}", y[0]);
        }
        let distance =
            |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>();
        assert!(distance(&actual, &sealed) > 10.);
        assert!(distance(&rest, &sealed) > 10.);
    }
}
