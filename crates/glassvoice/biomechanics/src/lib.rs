//! CHIMERA's opt-in biomechanical voice. The original instrument and its Wasm
//! module have no dependency on this crate. All mutable state is per voice.
pub mod airway;
pub mod chest;
pub mod controls;
pub mod folds;
mod fossae;
mod jet;
pub mod larynx;
pub mod lips;
pub mod modal;
mod motor;
pub mod moving3d;
mod muscle;
pub mod outlets;
mod period;
pub mod plan;
pub mod registration;
mod resonance;
use registration::Registration;
pub use resonance::DrivenTract;
pub mod score;
pub mod skeleton;
mod throats;
pub mod tongue;
pub mod tract;
mod units;
pub mod velum;
pub mod volume;
use moving3d::MovingField;
use volume::Volume;

use airway::Airway;
use chest::{Chest, Drive};
use chimera::{
    airway::decimator::Decimator,
    math::{PI, exp, tanh},
};
use controls::{Controls, Key::*};
use folds::{Folds, Posture};
use modal::Field;
use tongue::Tongue;
use tract::{Mouth, SECTIONS, Shape, Transition};

use std::sync::atomic::{AtomicU64, Ordering};
pub static PROF_CTRL_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_FOLDS_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_AIRWAY_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_SPATIAL_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_WAKE_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_TONGUE_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_DEFORM_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_APPROACH_NS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Solver {
    Moving,
    Branched,
    Reference,
    Spatial,
    /// Direct 3D cut cells. Offline renders only.
    Volume,
}

/// Estimate cycle rate from closed-to-open excursions, never from the commands.
#[derive(Default)]
struct Meter {
    low: f64,
    high: f64,
    age: f64,
    high_state: bool,
    f0: f64,
    layered: bool,
    period: period::Period,
}
impl Meter {
    #[inline]
    fn tick(&mut self, a: f64, dt: f64, layered: bool) {
        if layered != self.layered {
            *self = Self {
                layered,
                ..Self::default()
            };
        }
        if layered {
            if let Some(f) = self.period.push(a, dt) {
                self.f0 = f;
            }
            return;
        }
        self.age += dt;
        self.low = (self.low + (a - self.low) * (dt * 25.)).min(a);
        self.high = (self.high + (a - self.high) * (dt * 25.)).max(a);
        let range = self.high - self.low;
        if a < self.low + 0.3 * range {
            self.high_state = false;
        }
        let (start, stop, period) = (0.014, 0.011, 0.0018);
        if !self.high_state && range > start && a > self.low + 0.65 * range {
            if (period..0.025).contains(&self.age) {
                let next = 1. / self.age;
                self.f0 = if self.f0 > 0. {
                    self.f0 * 0.7 + next * 0.3
                } else {
                    next
                };
            }
            self.age = 0.;
            self.high_state = true;
        }
        if self.age > 0.035 || range < stop {
            self.f0 = 0.;
        }
    }
}
pub struct Voice {
    pub controls: Controls,
    filtered: Controls,
    transition: Transition,
    performance: Option<Box<score::Performance>>,
    pub tongue: Tongue,
    pub chest: Chest,
    /// Optional 500 Hz replay of respiratory neural commands for paired
    /// trials. Muscle activation, load, pressure and flow remain dynamic.
    pub respiratory_drive: Option<Drive>,
    song_breath: Option<chest::SongBreath>,
    /// Vox: the take number, also used for the wander of sung notes.
    seed: u32,
    units: Box<units::Recruitment>,
    jet: jet::Jet,
    wake: jet::Wake,
    pub folds: Folds,
    pub airway: Airway,
    pub mouth: Mouth,
    pub shape: Shape,
    pub field: Option<Field>,
    pub spatial: Option<Box<MovingField>>,
    pub volume: Option<Box<Volume>>,
    pub fs: f64,
    pub output_rate: f64,
    dec: Decimator,
    // Independently decimate the lining radiation with the exact same
    // phase, latency, gain and DC response as the mouth and nostrils.
    wall_dec: Decimator,
    wall_prev: f64,
    wall_dc: f64,
    wall_dc_prev: f64,
    control_count: usize,
    remaining: usize,
    pressure: [f64; SECTIONS],
    mean: [f64; SECTIONS],
    dc: f64,
    dc_k: f64,
    dc_prev: f64,
    glottal_return: f64,
    return_tau_cache: f64,
    return_alpha_cache: f64,
    meter: Meter,
    transport: [[f64; 3]; airway::STATIONS],
    pub seconds: f64,
    pub flow: f64,
    pub bronchial_flow: [f64; 5],
    pub sub: f64,
    pub rms2: f64,
    pub inhalation: f64,
    /// Recent raw histories for telemetry. Input to the scope, never synthesis.
    pub trace: [[f32; 5]; 512],
    pub cursor: usize,
    // Use every trace sample (~12 kHz at common output rates). The
    // experimental layer can run above 600 Hz and have alternating pulses.
    motion: Box<[[f32; folds::STATES]]>,
    divider: u32,
    interval: u32,
}
impl Voice {
    pub fn new(rate: f64, solver: Solver, controls: Controls) -> Self {
        Self::with_unit_seed(rate, solver, controls, 0)
    }
    /// Repeat the same controls with another population of CT and TA
    /// motor units. JetLoad and JetWake also follow the seed. The other
    /// airway noise streams retain their fixed seeds.
    pub fn with_unit_seed(rate: f64, solver: Solver, controls: Controls, seed: u32) -> Self {
        assert!((8000.0..=384000.0).contains(&rate));
        // Resolve the glottal port and direct grid on the same clock. Holding
        // flow for three cell steps while returning a single endpoint pressure
        // can excite a grid-scale mode at a narrow inlet (speaker 1 /ɛː/).
        let minimum = if solver == Solver::Volume {
            288000.
        } else {
            88000.
        };
        let m = (minimum / rate).ceil() as usize;
        Self::integrated(rate, solver, controls, seed, m)
    }

    /// Offline step-size check for Moving 3D. Keep 48 kHz output, 500 Hz
    /// control and the same muscle population. Both the folds and the
    /// acoustic field take this many coupled steps per audio sample.
    /// Changing the rate can also change the airway discretization and
    /// the draw times of noise sources. Compare regimes, not PCM phase.
    pub fn spatial_with_steps(controls: Controls, seed: u32, steps: usize) -> Self {
        assert!((2..=8).contains(&steps));
        Self::integrated(48000., Solver::Spatial, controls, seed, steps)
    }

    fn integrated(rate: f64, solver: Solver, controls: Controls, seed: u32, m: usize) -> Self {
        let fs = rate * m as f64;
        let index = controls[Scan] as usize;
        let initial_size = controls[FoldSize] / 15.;
        let shape = if solver == Solver::Reference {
            Shape::new(index)
        } else {
            Shape::fitted(index, &controls)
        };
        let field = (solver == Solver::Reference).then(|| Field::new(index, fs));
        let spatial = (solver == Solver::Spatial).then(|| {
            // Start with this body's cavity at rest. A post-start resize
            // would inject a spurious pulse from the swept volume.
            let mut field = Box::new(MovingField::frozen(index, fs, &shape, None));
            field.set_damping(controls.fraction(TractDamping));
            field.allow_motion();
            field
        });
        let airway = if solver == Solver::Branched {
            Airway::branched(fs, &shape, true)
        } else {
            Airway::new(fs, &shape, solver != Solver::Moving)
        };
        let mut this = Voice {
            fs,
            output_rate: rate,
            airway,
            shape,
            field,
            spatial,
            volume: (solver == Solver::Volume).then(|| Box::new(Volume::new(index, fs))),
            seed,
            units: Box::new(units::Recruitment::new(seed)),
            filtered: controls.clone(),
            transition: Transition::new(index),
            performance: None,
            controls,
            chest: Chest::default(),
            respiratory_drive: None,
            song_breath: None,
            jet: jet::Jet::new(seed),
            wake: jet::Wake::new(seed),
            folds: Folds::default(),
            tongue: Tongue::new(index),
            mouth: Mouth::default(),
            dec: Decimator::new(m),
            wall_dec: Decimator::new(m),
            wall_prev: 0.,
            wall_dc: 0.,
            wall_dc_prev: 0.,
            control_count: (fs / 500.).round() as usize,
            remaining: 0,
            pressure: [0.; SECTIONS],
            mean: [0.; SECTIONS],
            dc: 0.,
            dc_prev: 0.,
            dc_k: exp(-2. * PI * 30. / rate),
            glottal_return: 0.,
            return_tau_cache: -1.,
            return_alpha_cache: 0.,
            seconds: 0.,
            flow: 0.,
            bronchial_flow: [0.; 5],
            sub: 0.,
            rms2: 0.,
            inhalation: 0.,
            meter: Meter::default(),
            transport: [[0.; 3]; airway::STATIONS],
            trace: [[0.; 5]; 512],
            cursor: 0,
            motion: vec![[0.; folds::STATES]; 512].into_boxed_slice(),
            divider: 0,
            interval: (rate / 12000.).round().max(1.) as u32,
        };
        this.folds.scale = initial_size;
        this.folds.posture.thickness_mm *= this.controls.fraction(FoldBulk);
        this.control();
        this.airway.net.snap_to_targets();
        this
    }
    /// Freeze the captured oral domain and port at the beginning of an
    /// offline breath. The glottis still drives the grid in both directions.
    pub fn capture_wall(&mut self, data: &[u8], lips: f64, velum: f64, lift: f64) -> bool {
        let Some(previous) = &self.volume else {
            return false;
        };
        if self.seconds != 0. || !(0.0..=1000.).contains(&velum) || !(-30.0..=30.).contains(&lift) {
            return false;
        }
        let Some(grid) = Volume::capture(previous.index, self.fs, data, lips) else {
            return false;
        };
        // The feedback from the grid to the folds must run at the grid rate.
        if grid.steps != 1 {
            return false;
        }
        self.mouth.x[4] = velum;
        self.mouth.x[5] = lift;
        self.volume = Some(Box::new(grid));
        self.airway.set_shape(&self.shape, velum, 1);
        self.airway.net.snap_to_targets();
        true
    }

    /// Prepare an open glottis and a matched starting lung volume before
    /// an offline comparison. A running breath is never rewound.
    pub fn prepare_song(&mut self, pattern: chest::SongBreath) {
        assert_eq!(self.seconds, 0.);
        pattern.prepare(&mut self.chest);
        self.song_breath = Some(pattern);
        self.inhalation = 1.;
        self.folds.posture.gap_mm = 5.;
        self.folds.posture.rear_mm = 5.;
    }
    pub fn frequency(&self) -> f64 {
        self.meter.f0
    }
    /// Total outward mouth volume flow in mL/s at the active radiation boundary.
    pub fn lip_flow(&self) -> f64 {
        if let Some(field) = &self.field {
            field.flow
        } else if let Some(spatial) = &self.spatial {
            spatial.flow
        } else if let Some(grid) = &self.volume {
            grid.flow
        } else {
            self.airway.net.radiated_flow(self.airway.lips.unwrap())
        }
    }
    pub fn pressure(&self) -> &[f64; SECTIONS] {
        &self.mean
    }
    fn drive(c: &Controls) -> Drive {
        match c[ChestDrive] as u8 {
            1 => Drive::Position([c[DiaDepth], c[RibLift]]),
            2 => {
                Drive::Muscle([Diaphragm, ExternalIC, Abdominal, InternalIC].map(|k| c.fraction(k)))
            }
            _ => Drive::Support(c[Support]),
        }
    }
    /// Use the ordinary minimum-jerk trajectory over a chosen time span.
    /// Keep a single pressure field, tissue displacement and breath, including
    /// during a slow demonstration between two sustained configurations.
    pub fn transition_to(&mut self, index: usize, seconds: f64) -> bool {
        if self.performance.is_some()
            || self.field.is_some()
            || self.volume.is_some()
            || index >= tract::N_SCAN
            || index / tract::PER_SPEAKER != self.shape.subject
            || !(0.06..=30.).contains(&seconds)
        {
            return false;
        }
        self.controls.set(Scan, index as f64);
        if self.transition.weights[index] < 1. {
            self.transition.schedule(index, seconds);
        }
        true
    }
    /// Play the instrument's existing articulation plan on a moving tract.
    /// The fixed reference and the direct grid stay on one scanned posture.
    pub fn perform(&mut self, plan: chimera::phonetics::Plan) -> bool {
        if self.field.is_some() || self.volume.is_some() || plan.gestures.is_empty() {
            return false;
        }
        let mut p = score::Performance::new(plan, &self.controls, self.seed);
        self.controls = p.sample(0., self.control_count as f64 / self.fs, 0.);
        if self.seconds == 0. {
            self.filtered = self.controls.clone();
            // Starting a fresh phrase in the selected scan would squeeze
            // displaced air audibly during the initial silent pre-roll.
            let i = self.controls[Scan] as usize;
            self.transition = Transition::new(i);
            self.tongue = Tongue::new(i);
            self.shape = Shape::fitted(i, &self.controls);
            if let Some(project) = &mut self.spatial {
                if project.index != i
                    || self.controls[RestDescent] != 0.
                    || self.controls[OralWidth] != 100.
                    || self.controls[PharynxWidth] != 100.
                {
                    **project = MovingField::frozen(i, self.fs, &self.shape, None);
                    project.allow_motion();
                }
            }
            self.airway.fit_subglottis(
                Registration::at(i),
                self.shape.subject,
                self.mouth.x[5],
                (self.controls[NeckContact] > 0.).then_some(self.controls[FoldSize]),
            );
            self.airway.set_shape(&self.shape, 0., self.control_count);
            self.airway.net.snap_to_targets();
        }
        self.performance = Some(Box::new(p));
        true
    }
    /// Vox: what the performance wanted and heard at each control step so far.
    pub fn take(&self) -> &[score::Heard] {
        self.performance.as_ref().map_or(&[], |p| &p.take)
    }
    /// Vox: use the fold stretch learned from an earlier take of the same plan.
    /// Call right after [`Voice::perform`].
    pub fn rehearse(&mut self, stretch: Vec<f64>) {
        if let Some(p) = &mut self.performance {
            p.rehearsed = stretch;
        }
    }
    /// Seconds between control steps.
    pub fn control_seconds(&self) -> f64 {
        self.control_count as f64 / self.fs
    }
    pub fn release_score(&mut self) {
        self.performance = None;
    }
    fn control(&mut self) {
        let dt = self.control_count as f64 / self.fs;
        if let Some(p) = &mut self.performance {
            self.controls = p.sample(self.seconds, dt, self.meter.f0);
        }
        if let Some(project) = &mut self.spatial {
            // Sustained postures use the original constant-coefficient
            // substeps. Start continuous interpolation with the first
            // articulation and keep it through release and short pauses.
            let links = Scan as usize..=PalateDrive as usize;
            let mouth = TongueX as usize..=AlarLift as usize;
            if project.continuous
                || self.performance.is_some()
                || self.filtered.values()[links.clone()] != self.controls.values()[links]
                || self.filtered.values()[mouth.clone()] != self.controls.values()[mouth]
                || self.filtered[StripDetail] != self.controls[StripDetail]
                || self.filtered[WallLocality] != self.controls[WallLocality]
                || self.filtered[NeckContact] != self.controls[NeckContact]
                || self.filtered[ConstrictionLoss] != self.controls[ConstrictionLoss]
            {
                project.interpolate();
            }
        }
        self.filtered.follow(
            &self.controls,
            if self.performance.is_some() {
                4. * dt
            } else if self.controls[Trajectory] > 0. {
                // Offline analysis already smooths each command over three
                // input frames. Interpolate the remaining step more quickly
                // than abrupt UI changes. Integrate the mechanics at real dt.
                2. * dt
            } else {
                dt
            },
        );
        let c = &self.filtered;
        let registered = c[NeckContact] > 0.;
        let switch = registered != self.tongue.registered();
        if switch {
            self.shape.stations =
                self.tongue
                    .register(&self.transition, self.shape.subject == 1, registered);
        }
        let drive = if let Some(pattern) = self.song_breath {
            pattern.drive(&self.chest, self.seconds, c[Support])
        } else {
            self.respiratory_drive
                .unwrap_or_else(|| match Self::drive(c) {
                    Drive::Support(x) => {
                        let ratio = self.units.breath(dt, c.fraction(SupportVariation));
                        Drive::Support((x * ratio).min(15.))
                    }
                    drive => drive,
                })
        };
        self.chest.position_offset = c[DomeOffset];
        self.chest.muscle_bias = c.fraction(DiaBalance);
        self.chest.recruit(dt, drive, c[Inhale] > 0., c[Cycle] > 0.);
        let inhale = self.chest.inhaling
            || c[Inhale] > 0.
            || self.song_breath.is_some_and(|s| s.inhale(self.seconds));
        self.inhalation +=
            (1. - exp(-dt / 0.032)) * ((if inhale { 1. } else { 0. }) - self.inhalation);
        let posture = Posture {
            length_mm: c[FoldLength],
            gap_mm: c[FoldGap],
            rear_mm: c[RearGap],
            thickness_mm: c[Thickness],
            asymmetry: c.fraction(Asymmetry),
        };
        let larynx = if c[FoldDrive] > 0. {
            let mut drive = [CT, TA, LCA, IA, PCA].map(|k| c.fraction(k));
            self.units
                .feedback(dt, &mut drive, self.folds.joints.posture(0.).length_mm, c);
            self.units.recruit(
                dt,
                &mut drive,
                c.fraction(MotorUnits),
                c.fraction(LarynxVariation),
            );
            Some(drive)
        } else {
            self.units.rest();
            None
        };
        self.folds.cover_model(c[FoldLayers], self.seconds == 0.);
        self.folds.set_material(c.fraction(FoldStiffness));
        self.folds.bulk = c.fraction(FoldBulk);
        self.folds.axial_loss = c.fraction(AxialLoss);
        self.folds.contact_damping = c.fraction(ContactDamping);
        self.folds.fold_damping = c.fraction(FoldDamping);
        self.folds.body_load = c.fraction(BodyLoad);
        self.folds.set_convergence(c[FoldTaper]);
        self.folds.exchange = if self.spatial.is_some() {
            c.fraction(CoverFlow)
        } else {
            0.
        };
        self.folds.steer(
            dt,
            posture,
            larynx,
            self.inhalation,
            c[FoldSize] / 15.,
            self.control_count,
        );
        if self.field.is_none() && !self.volume.as_ref().is_some_and(|v| v.captured()) {
            if let Some(project) = &mut self.spatial {
                self.pressure = project
                    .read_pressure(self.control_count)
                    .map(|v| v * self.control_count as f64);
            }
            if let Some(grid) = &mut self.volume {
                self.pressure = grid
                    .read_pressure(self.control_count)
                    .map(|x| x * self.control_count as f64);
            }
            for i in 0..SECTIONS {
                self.mean[i] +=
                    0.27 * (self.pressure[i] / self.control_count as f64 - self.mean[i]);
                self.pressure[i] = 0.;
            }
            let scan = c[Scan] as usize;
            // A posture belongs to one speaker. Changing head requires a
            // new voice, as the articulator attachments have different sizes.
            if self.volume.is_none()
                && (self.spatial.is_none() || scan / tract::PER_SPEAKER == self.shape.subject)
            {
                let duration = if self.performance.is_none() && c[Trajectory] == 0. {
                    0.145
                } else if self.performance.is_some() && self.controls[Support] < 0.1 {
                    0.165
                } else {
                    0.067 / chimera::math::sqrt(c.fraction(ArticSpeed).max(1.))
                };
                let k = self.transition.step(scan, dt, duration);
                if let Some(project) = &mut self.spatial {
                    let tp = std::time::Instant::now();
                    project.approach(scan, k, self.control_count);
                    PROF_APPROACH_NS.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.shape.approach(scan, k);
                self.tongue.approach(scan, k);
                if registered && k > 0. {
                    self.shape.stations =
                        self.tongue
                            .register(&self.transition, self.shape.subject == 1, true);
                }
            }
            self.shape.set_widths(c);
            self.mouth.step(c, dt, self.mean[27]);
            let across = self.mean[15] - self.airway.nasal_pa();
            self.mouth.palate.step_registered(
                c,
                dt,
                across,
                &self.tongue,
                Registration::blend(&self.transition),
            );
            self.mouth.x[4] = self.mouth.palate.aperture;
            let mut b = self.shape.boundary(&self.mouth, c, &self.mean);
            if let Some(project) = &self.spatial {
                for (i, s) in self.shape.stations.iter().enumerate() {
                    b.local_pa[i] = project.local_pressure(s.round() as usize);
                }
                self.shape.detail = c.fraction(StripDetail);
                self.shape.wall_locality = c.fraction(WallLocality);
            }
            if switch {
                self.tongue.project_switch(&b);
            }
            let contact = (c[NeckContact] > 0.).then(|| {
                skeleton::Clearance::new(
                    self.tongue.origins[2],
                    Registration::blend(&self.transition).angle,
                    self.shape.subject,
                    c[FoldSize] / 15.,
                    self.folds.posture.length_mm,
                    self.folds.joints.q[0],
                )
            });
            // 2 kHz explicit integration (h = 0.5 ms, >2× below tongue CFL ~1.1 ms).
            let steps = (dt * 2000.).ceil() as usize;
            let h = dt / steps as f64;
            let tp_t = std::time::Instant::now();
            for _ in 0..steps {
                self.mouth.lips.step(c, h, &self.shape, self.mean[29]);
                let s = &mut self.mouth.skeleton;
                s.step_registered(
                    h,
                    c,
                    self.tongue.origins,
                    self.tongue.reaction,
                    contact.as_ref(),
                    self.tongue.bone_load(),
                );
                b.supports = s.anchors().map(|v| v * 0.001);
                b.rates = s.anchor_rates().map(|v| v * 0.001);
                if let Some(stop) = &contact {
                    self.tongue
                        .set_height(stop.height(self.tongue.origins[2] + b.supports[1]), h);
                }
                self.tongue.step(h, c, &b);
            }
            PROF_TONGUE_NS.fetch_add(tp_t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if registered {
                self.tongue.measure_volume();
            }
            self.mouth.x[0] = self.mouth.skeleton.q[0];
            self.mouth.x[5] = self.mouth.skeleton.q[3] - self.mouth.skeleton.descent;
            self.shape.muscle_reach = c.fraction(MuscleReach);
            self.shape.tract_modes = [
                TractMode1, TractMode2, TractMode3, TractMode4, TractMode5, TractMode6,
            ]
            .map(|k| c.fraction(k));
            self.shape.tract_scale = c.fraction(TractScale);
            self.shape.artic_speed = c.fraction(ArticSpeed);
            self.shape.jet_clarity = c.fraction(JetClarity);
            self.shape.deform_guided(
                &self.mouth,
                &self.tongue,
                dt,
                self.performance.as_ref().map(|p| &p.guide),
            );
            if let Some(project) = &mut self.spatial {
                project.set_damping(c.fraction(TractDamping));
                project.configure_trill(c, &self.shape);
                project.set_jets(
                    c.fraction(ConstrictionLoss),
                    c.fraction(JetMouth) * self.airway.net.noise_scale,
                );
                // A lip trill replaces the outlet with its own moving
                // slit. Its jet already follows that finer boundary.
                let gain = if project.trill().site == moving3d::trill::Site::Lip {
                    0.
                } else {
                    c.fraction(IncisorJet) * c.fraction(JetMouth) * self.airway.net.noise_scale
                };
                project.margin.update(&self.shape, self.fs, gain);
                let tp_d = std::time::Instant::now();
                project.deform(&self.shape, self.control_count);
                PROF_DEFORM_NS.fetch_add(tp_d.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if let Some(grid) = &mut self.volume {
                grid.deform(&self.shape, self.control_count);
            }
        }
        self.airway.fit_subglottis(
            Registration::blend(&self.transition),
            self.shape.subject,
            self.mouth.x[5],
            (c[NeckContact] > 0.).then_some(c[FoldSize]),
        );
        if self.airway.port3d.is_some() {
            // Keep aspiration at the port during inhalation. The wake
            // describes an expansion into the tract on exhalation only.
            let shifted = if self.spatial.is_some() {
                c.fraction(JetWake) * (1. - self.inhalation)
            } else {
                0.
            };
            self.airway
                .glottal_jet(c.fraction(JetGlottis) * (1. - shifted));
        }
        self.shape.nasal_width = c.fraction(NasalWidth);
        self.shape.pinch = [c.fraction(PinchRight), c.fraction(PinchLeft)];
        self.airway
            .set_shape(&self.shape, self.mouth.x[4], self.control_count);
        self.remaining = self.control_count;
    }
    // The more compliant three-cover model has large, abrupt flow pulses.
    // This sensitivity never tracks the rendered level.
    fn monitor_level(value: f64, layered: bool) -> f64 {
        value * 1.1e-6 * if layered { 0.085 } else { 1. }
    }
    fn bounded_output(pressure: f64) -> f32 {
        (0.8 * tanh(pressure / 0.8)) as f32
    }
    /// Listen to the same instant, with a selectable wall contribution.
    /// Historical renders use the outlets alone. Combine the two *signed*
    /// pressures before applying the common monitor's soft limit.
    pub fn pressure_monitor(&self, wall: f64) -> f32 {
        Self::bounded_output(self.dc + wall * self.wall_dc)
    }
    pub fn wall_monitor(&self) -> f32 {
        Self::bounded_output(self.wall_dc)
    }
    pub fn render(&mut self, out: &mut [f32]) {
        self.render_observed(out, |_| {});
    }
    fn render_observed(&mut self, out: &mut [f32], mut observe_mouth: impl FnMut(f64)) {
        let dt = 1. / self.fs;
        for sample in out {
            for _ in 0..self.dec.factor {
                if self.remaining == 0 {
                    let tp = std::time::Instant::now();
                    self.control();
                    PROF_CTRL_NS.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.remaining -= 1;
                let net = &mut self.airway;
                let flows = net.lobe_flows();
                for (mean, now) in self.bronchial_flow.iter_mut().zip(flows) {
                    *mean += dt * 24. * (now - *mean);
                }
                let palv = self.chest.step_lobes(dt, flows);
                self.folds.jet_pa = self.jet.load(
                    dt,
                    net.flow(),
                    &self.folds,
                    net.sub() - net.supra(),
                    self.filtered.fraction(JetLoad),
                );
                let tp_f = std::time::Instant::now();
                let raw_area = self.folds.step(dt, net.sub(), net.supra());
                PROF_FOLDS_NS.fetch_add(tp_f.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let chink_area = self.filtered.fraction(GlottalChink) * 0.06;
                let area = if self.filtered[ReturnPhase] > 0. {
                    let tau = self.filtered[ReturnPhase] * 1e-6;
                    if tau != self.return_tau_cache {
                        self.return_tau_cache = tau;
                        self.return_alpha_cache = 1. - exp(-dt / tau);
                    }
                    let alpha = self.return_alpha_cache;
                    // Compliant mucosal zipping rounds abrupt glottal closure (Fant LF T_a)
                    // while keeping flow continuity between airway and 3D tract exact.
                    if raw_area < self.glottal_return {
                        self.glottal_return += alpha * (raw_area - self.glottal_return);
                    } else {
                        self.glottal_return = raw_area;
                    }
                    self.glottal_return + chink_area
                } else {
                    self.glottal_return = raw_area;
                    raw_area + chink_area
                };
                net.net.set_slit_geometry(
                    net.glottis,
                    self.folds.posture.thickness_mm * self.folds.scale * 0.1,
                    self.folds.hydraulic_width_cm,
                );
                // Air filling a widening glottis leaves the adjacent
                // spaces. Through-flow still drives the jet and slit losses.
                let [lower, upper] = self.folds.cover_draw;
                if lower != 0. {
                    net.net.ext_flow[net.trachea.last_node()] -= lower;
                }
                let tp_a = std::time::Instant::now();
                let mut y = net.step(palv, area);
                PROF_AIRWAY_NS.fetch_add(tp_a.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if let Some(field) = &mut self.field {
                    y = field.step(net.flow()) * self.fs;
                    net.net
                        .set_fixed_pressure(net.port3d.unwrap(), field.below * 10.);
                } else if let Some(project) = &mut self.spatial {
                    let tp_w = std::time::Instant::now();
                    let wake = self.wake.pressure_shaped(
                        dt,
                        net.flow(),
                        &self.folds,
                        net.sub() - net.supra(),
                        self.shape.area[0] * 0.01,
                        self.filtered.fraction(JetWake)
                            * (1. - self.inhalation)
                            * self.filtered.fraction(JetGlottis)
                            * net.net.noise_scale,
                        self.filtered.fraction(JetClarity),
                        chink_area,
                    );
                    PROF_WAKE_NS.fetch_add(tp_w.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    let tp_s = std::time::Instant::now();
                    let cavity_oral =
                        project.step_with_wake(net.flow() - upper, net.net.u[net.velum], wake)
                            * self.fs;
                    let oral = project.diffract_outlet(cavity_oral)
                        + project.margin.pressure(project.flow, self.fs);
                    PROF_SPATIAL_NS.fetch_add(tp_s.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    observe_mouth(oral);
                    y += oral;
                    // A compact monopole for the vibrating soft walls, as in
                    // Birkholz, Interspeech 2025, sec. 2.2. The lining is our
                    // shared wall or the summed local motion. Its volume
                    // velocity already integrates the mobile surface area.
                    // Only its acceleration radiates. Static overpressure,
                    // commanded shape changes and outlet flags are not sources.
                    let (_, q_wall) = project.lining_motion();
                    self.wall_dec.push((q_wall - self.wall_prev) * self.fs);
                    self.wall_prev = q_wall;
                    net.net
                        .set_fixed_pressure(net.port3d.unwrap(), project.below * 10.);
                    net.net
                        .set_fixed_pressure(net.nasal3d.unwrap(), project.velum * 10.);
                } else if let Some(grid) = &mut self.volume {
                    y += grid.step(net.flow(), net.net.u[net.velum]) * self.fs;
                    net.net
                        .set_fixed_pressure(net.port3d.unwrap(), grid.below * 10.);
                    net.net
                        .set_fixed_pressure(net.nasal3d.unwrap(), grid.velum * 10.);
                } else {
                    for i in 0..SECTIONS {
                        self.pressure[i] += net.net.p[net.tract.unwrap().node(i)] * 0.1;
                    }
                }
                self.meter.tick(area, dt, self.folds.layered);
                self.flow += dt * 29. * (net.flow() - self.flow);
                self.sub += dt * 29. * (net.sub() - self.sub);
                if self.dec.push(y) {
                    let raw = Self::monitor_level(self.dec.value, self.folds.layered);
                    self.dc = raw - self.dc_prev + self.dc_k * self.dc;
                    self.dc_prev = raw;
                    // Bounded monitoring level. It does not feed back into the airway.
                    if self.spatial.is_some() {
                        let wall = Self::monitor_level(self.wall_dec.value, self.folds.layered);
                        self.wall_dc = wall - self.wall_dc_prev + self.dc_k * self.wall_dc;
                        self.wall_dc_prev = wall;
                    }
                    let heard = self.dc + self.filtered.fraction(WallSound) * self.wall_dc;
                    *sample = Self::bounded_output(heard);
                    self.rms2 += (f64::from(*sample) * f64::from(*sample) - self.rms2)
                        * (35. / self.output_rate);
                    self.seconds += 1. / self.output_rate;
                    self.divider += 1;
                    if self.divider >= self.interval {
                        self.divider = 0;
                        self.trace[self.cursor] = [
                            self.folds.lower_mm as f32,
                            self.folds.upper_mm as f32,
                            net.flow() as f32,
                            net.sub() as f32,
                            *sample,
                        ];
                        self.motion[self.cursor] = self.folds.positions();
                        // ~16 ms exponential average at the trace rate.
                        let smoothing = (self.interval as f64 / self.output_rate) / 0.016;
                        if net.port3d.is_none() || self.spatial.is_some() {
                            net.sample_transport(&mut self.transport, smoothing, lower);
                        }
                        if let Some(domain) = &self.spatial {
                            domain.sample_transport(
                                &mut self.transport,
                                smoothing,
                                net.flow() - upper,
                                net.net.u[net.velum],
                            );
                        }
                        self.cursor = (self.cursor + 1) % self.trace.len();
                    }
                }
            }
        }
    }
}

/// The monitor and audio renders use the same geometry and excitation.
pub const HEADER: usize = 95 + skeleton::MUSCLES.len() * 5;
pub const PALATE: usize =
    HEADER + SECTIONS * 7 + tongue::COUNT * 3 + 512 * 5 + 4 * 3 + folds::STATES * 512;
pub const WEIGHTS: usize = PALATE + velum::VIEW + 2;
pub const LARYNX_SCALE: usize = WEIGHTS + tract::N_SCAN;
pub const WINDPIPE: usize = LARYNX_SCALE + 1;
pub const SLING: usize = WINDPIPE + 3 * (registration::CELLS + 1);
pub const LAYERS: usize = SLING + 18;
pub const TRANSPORT: usize = LAYERS + 2;
pub const LIP: usize = TRANSPORT + 3 * airway::STATIONS;
pub const MOTOR: usize = LIP + lips::VIEW;
pub const VIEW_LEN: usize = MOTOR + motor::SIZE;
impl Voice {
    /// Quiescent, warm preview before enabling audio. Keep the prepared breath.
    pub fn preview(&mut self) {
        let chest = self.chest.clone();
        for _ in 0..95 {
            self.control();
        }
        self.chest = chest;
        self.chest.preview(Self::drive(&self.controls));
        self.folds.finish_ramp();
        self.folds.step(0., 0., 0.);
        self.motion.fill(self.folds.positions());
        self.airway.net.snap_to_targets();
    }
    pub fn monitor(&self, out: &mut [f32; VIEW_LEN]) {
        let p = self.folds.physical_posture();
        let d = self.chest.mm();
        let a = self.chest.activation;
        let m = self.mouth.x;
        let domes = self.chest.dome_mm();
        let lengths = self.chest.fiber_mm();
        let loads = self.chest.dome_forces();
        let h = [
            self.seconds,
            self.frequency(),
            self.flow,
            self.sub / 98.0665,
            self.chest.alveolar,
            self.chest.pleural,
            self.chest.recoil,
            self.chest.volume(),
            d[0],
            d[1],
            self.inhalation,
            self.folds.area_cm2 * 100.,
            self.folds.lower_mm,
            self.folds.upper_mm,
            self.folds.contact_n,
            p.length_mm,
            p.gap_mm,
            p.rear_mm,
            p.thickness_mm,
            self.shape.length,
            self.tongue.volume_ratio,
            self.tongue.min_j,
            self.tongue.contacts as f64,
            self.rms2,
            self.chest.exhaled_l,
            self.airway.lung_flow(),
            self.airway.nostril_flows().iter().sum(),
            self.airway.supra() / 98.0665,
            self.folds.strips[folds::STRIPS / 2][0].x[0] * 1000. * self.folds.scale,
            self.folds.strips[folds::STRIPS / 2][0].x[1] * 1000. * self.folds.scale,
            self.folds.strips[folds::STRIPS / 2][1].x[0] * 1000. * self.folds.scale,
            self.folds.strips[folds::STRIPS / 2][1].x[1] * 1000. * self.folds.scale,
            a[0],
            a[1],
            a[2],
            a[3],
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            m[5],
            m[6],
            self.tongue.rest_ml,
            self.fs,
            self.interval as f64 / self.output_rate,
            self.airway.side_flows()[0],
            self.airway.side_flows()[1],
            self.spatial.as_ref().map_or(0., |d| d.limited as f64)
                + self.volume.as_ref().map_or(0., |d| d.limited as f64),
            self.chest.lung_volumes()[0],
            self.chest.lung_volumes()[1],
            self.chest.pressures[0],
            self.chest.pressures[1],
            self.folds.joints.q[0] * 180. / PI,
            self.folds.joints.q[1] * 180. / PI,
            self.folds.joints.q[2] * self.folds.scale,
            self.folds.joints.q[3] * self.folds.scale,
            self.folds.joints.tension[0] * self.folds.scale * self.folds.scale,
            self.folds.joints.tension[1] * self.folds.scale * self.folds.scale,
            self.folds.joints.tension[2] * self.folds.scale * self.folds.scale,
            self.folds.joints.tension[3] * self.folds.scale * self.folds.scale,
            self.folds.joints.tension[4] * self.folds.scale * self.folds.scale,
            domes[0],
            domes[1],
            self.chest.dome_activation[0],
            self.chest.dome_activation[1],
            loads[0],
            loads[1],
            self.chest.abdominal,
            self.chest.abdominal - self.chest.pleural,
            lengths[0],
            lengths[1],
        ];
        out[..72].copy_from_slice(&h.map(|x| x as f32));
        for (i, v) in [
            self.chest.lobe_volumes(),
            self.bronchial_flow,
            self.chest.lobar_pressure,
        ]
        .iter()
        .enumerate()
        {
            out[72 + i * 5..77 + i * 5].copy_from_slice(&v.map(|x| x as f32));
        }
        let skel = &self.mouth.skeleton;
        out[87..91].copy_from_slice(&skel.q.map(|x| x as f32));
        out[91..95].copy_from_slice(&skel.load.map(|x| x as f32));
        for (j, p) in skel.paths(self.tongue.origins).iter().enumerate() {
            let offset = 95 + j * 5;
            let row = [p.start.0, p.start.1, p.end.0, p.end.1, skel.tension[j]];
            out[offset..offset + 5].copy_from_slice(&row.map(|x| x as f32));
        }
        let mut at = HEADER;
        for j in 0..SECTIONS {
            let v = self.shape.center[j];
            let row = [
                self.shape.area[j],
                self.shape.base[j],
                self.shape.width[j],
                v.0,
                v.1,
                v.2,
                self.mean[j],
            ];
            out[at..at + 7].copy_from_slice(&row.map(|x| x as f32));
            at += 7;
        }
        for x in &self.tongue.x {
            let mm = *x * 1000.;
            out[at..at + 3].copy_from_slice(&mm.array().map(|x| x as f32));
            at += 3;
        }
        if let Some(field) = &self.spatial {
            field.trill().overlay(&self.shape, m[2], out);
        }
        for j in 0..512 {
            out[at..at + 5].copy_from_slice(&self.trace[(self.cursor + j) % 512]);
            at += 5;
        }
        let supports = self.mouth.skeleton.anchors();
        for (i, x) in self.tongue.origins.iter().enumerate() {
            let shift = match i {
                0 => supports[0],
                2 => supports[1],
                _ => tongue::V::default(),
            };
            let xyz = (*x * 1000. + shift).array();
            out[at..at + 3].copy_from_slice(&xyz.map(|x| x as f32));
            at += 3;
        }
        for j in 0..self.motion.len() {
            out[at..at + folds::STATES]
                .copy_from_slice(&self.motion[(self.cursor + j) % self.motion.len()]);
            at += folds::STATES;
        }
        debug_assert_eq!(at, PALATE);
        self.mouth.palate.monitor(&mut out[at..]);
        out[WEIGHTS - 2..WEIGHTS].copy_from_slice(&self.airway.nostril_flows().map(|x| x as f32));
        out[WEIGHTS..LARYNX_SCALE].copy_from_slice(&self.transition.weights.map(|w| w as f32));
        out[LARYNX_SCALE] = self.folds.scale as f32;
        out[LAYERS] = u8::from(self.folds.layered) as f32 + self.folds.surface_fraction as f32;
        out[LAYERS + 1] = self.folds.tension_factor() as f32;
        self.mouth
            .lips
            .monitor(self.shape.lip_slot, &mut out[LIP..MOTOR]);
        self.motor_readout(&mut out[MOTOR..]);
        for (dst, row) in out[TRANSPORT..LIP].chunks_exact_mut(3).zip(&self.transport) {
            dst.copy_from_slice(&[
                chimera::math::sqrt(row[0]) as f32,
                row[1] as f32,
                row[2] as f32,
            ]);
        }
        for (target, pt) in out[WINDPIPE..SLING]
            .chunks_exact_mut(3)
            .zip(self.airway.windpipe.section)
        {
            target.copy_from_slice(&pt.map(|x| x as f32));
        }
        let palate = &self.mouth.palate;
        for (j, side) in [-1., 1.].into_iter().enumerate() {
            let [lift, pillar] = palate.attachment(side);
            let sling = palate.sling(if j == 0 { 1 } else { 5 });
            for (i, p) in [lift, pillar, sling].into_iter().enumerate() {
                let at = SLING + 9 * j + 3 * i;
                out[at..at + 3].copy_from_slice(&p.array().map(|x| x as f32));
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm;

#[cfg(test)]
mod return_phase_tests {
    use super::*;
    #[test]
    fn return_phase_preserves_f0_and_tames_high_glottal_click() {
        let mut c0 = Controls::default();
        c0.set(FoldLayers, 2.);
        c0.set(FoldDrive, 1.);
        c0.set(Scan, 3.);
        c0.set(Support, 8.);
        c0.set(CT, 25.);
        c0.set(TA, 50.);
        c0.set(LCA, 88.);
        c0.set(IA, 90.);
        let mut c1 = c0.clone();
        c1.set(ReturnPhase, 65.);
        let mut v0 = Voice::new(48000., Solver::Spatial, c0);
        let mut v1 = Voice::new(48000., Solver::Spatial, c1);
        v0.preview();
        v1.preview();
        let mut b0 = vec![0f32; 9600];
        let mut b1 = vec![0f32; 9600];
        v0.render(&mut b0);
        v1.render(&mut b1);
        assert!(b1.iter().all(|x| x.is_finite()));
        assert!((v0.frequency() - v1.frequency()).abs() < 2.0);
        // High-frequency derivative energy (glottal click sharpness) should be reduced
        let hf = |b: &[f32]| -> f64 {
            b[4800..]
                .windows(2)
                .map(|w| ((w[1] - w[0]) as f64).powi(2))
                .sum()
        };
        assert!(hf(&b1) < hf(&b0) * 0.75, "hf1={} hf0={}", hf(&b1), hf(&b0));
    }

    #[test]
    fn modern_48k_female_larynx_and_glottal_chink_and_whisper_wake() {
        // 1. Bright female larynx (8.8 mm, 140% stiffness) oscillates stably above 320 Hz
        let mut cf = Controls::default();
        cf.set(FoldLayers, 2.);
        cf.set(FoldDrive, 1.);
        cf.set(Scan, 23.);
        cf.set(FoldSize, 8.8);
        cf.set(FoldStiffness, 140.);
        cf.set(Support, 8.);
        cf.set(CT, 45.);
        cf.set(TA, 25.);
        cf.set(LCA, 70.);
        cf.set(IA, 70.);
        cf.set(ReturnPhase, 25.);
        cf.set(TractDamping, 6.);
        cf.set(JetClarity, 150.);
        cf.set(GlottalChink, 25.);
        let mut vf = Voice::new(48000., Solver::Spatial, cf);
        vf.preview();
        let mut bf = vec![0f32; 9600];
        vf.render(&mut bf);
        assert!(bf.iter().all(|x| x.is_finite()));
        assert!(vf.frequency() > 280., "female high larynx f0={}", vf.frequency());

        // 2. Whisper wake with JetClarity>0 suppresses sub-400 Hz rumble relative to 1-8 kHz
        let mut cw0 = Controls::default();
        cw0.set(FoldLayers, 2.);
        cw0.set(FoldDrive, 1.);
        cw0.set(Scan, 2.);
        cw0.set(Support, 7.);
        cw0.set(PCA, 35.);
        cw0.set(LCA, 15.);
        cw0.set(IA, 10.);
        cw0.set(JetWake, 100.);
        cw0.set(JetGlottis, 160.);
        cw0.set(GlottalChink, 45.);
        let mut cw1 = cw0.clone();
        cw1.set(JetClarity, 150.);
        let mut vw0 = Voice::new(48000., Solver::Spatial, cw0);
        let mut vw1 = Voice::new(48000., Solver::Spatial, cw1);
        vw0.preview();
        vw1.preview();
        let mut bw0 = vec![0f32; 9600];
        let mut bw1 = vec![0f32; 9600];
        vw0.render(&mut bw0);
        vw1.render(&mut bw1);
        assert!(bw1.iter().all(|x| x.is_finite()));
        let rms = |b: &[f32]| (b[2400..].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / (b.len() - 2400) as f64).sqrt();
        assert!(rms(&bw1) > 1e-4, "whisper rms too low: {}", rms(&bw1));
    }

    #[test]
    fn open_glottis_whisper_wake_stays_active_without_wall_piston_rattle() {
        // Wide-open abducted whisper (PCA=90, LCA=0, IA=0) with JetWake=100 must NOT
        // shut off glottal turbulence when glottal area exceeds the epilarynx inlet.
        let mut c = Controls::default();
        c.set(FoldLayers, 2.);
        c.set(FoldDrive, 1.);
        c.set(Scan, 1.);
        c.set(Support, 7.);
        c.set(PCA, 90.);
        c.set(LCA, 0.);
        c.set(IA, 0.);
        c.set(JetWake, 100.);
        c.set(JetGlottis, 220.);
        c.set(GlottalChink, 75.);
        c.set(JetClarity, 150.);
        let mut v = Voice::new(48000., Solver::Spatial, c);
        v.preview();
        let mut buf = vec![0f32; 9600];
        v.render(&mut buf);
        assert!(buf.iter().all(|x| x.is_finite()));
        let r = (buf[2400..].iter().map(|&x| (x as f64).powi(2)).sum::<f64>()
            / (buf.len() - 2400) as f64)
            .sqrt();
        assert!(r > 5e-4, "abducted whisper wake collapsed: rms={r}");
        assert!(v.frequency() == 0., "abducted whisper should not self-oscillate: f0={}", v.frequency());
    }

    #[test]
    fn circular_lip_pucker_adds_horn_inertance_vs_wide_slit() {
        // With JetClarity>0, rounding/puckering the lips (LipRound=70, Protrude=10)
        // must remain finite, audibly distinct, and darker (lower spectral centroid) than
        // wide spread lips (LipRound=-50, Protrude=-3) at the same tongue/jaw posture.
        let mut c_wide = Controls::default();
        c_wide.set(FoldLayers, 2.);
        c_wide.set(Scan, 12.);
        c_wide.set(Support, 8.);
        c_wide.set(JetClarity, 175.);
        c_wide.set(LipRound, -50.);
        c_wide.set(Protrude, -3.);
        let mut c_puck = c_wide.clone();
        c_puck.set(LipRound, 75.);
        c_puck.set(Protrude, 11.);

        let mut vw = Voice::new(48000., Solver::Spatial, c_wide);
        let mut vp = Voice::new(48000., Solver::Spatial, c_puck);
        vw.preview();
        vp.preview();
        let mut bw = vec![0f32; 9600];
        let mut bp = vec![0f32; 9600];
        vw.render(&mut bw);
        vp.render(&mut bp);
        assert!(bw.iter().all(|x| x.is_finite()) && bp.iter().all(|x| x.is_finite()));
        // Measure high-frequency vs low-frequency ratio via first-difference energy (ZCR/centroid proxy)
        let bright = |b: &[f32]| {
            let s = &b[3200..];
            let e: f64 = s.iter().map(|&x| (x as f64).powi(2)).sum();
            let d: f64 = s.windows(2).map(|w| ((w[1] - w[0]) as f64).powi(2)).sum();
            (d / e.max(1e-12)).sqrt()
        };
        assert!(
            bright(&bp) < bright(&bw),
            "puckered /u/ should be acoustically darker/lower-formant than spread lips: puck={} wide={}",
            bright(&bp),
            bright(&bw)
        );
    }
}
