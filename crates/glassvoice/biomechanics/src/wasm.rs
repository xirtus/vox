//! One voice per wasm instance. No heap allocation in render or readout.
use super::*;
use std::cell::RefCell;
struct Lab {
    parameters: Controls,
    voice: Option<Box<Voice>>,
    output: [f32; 2048],
    probe: Box<[[f32; 9]]>,
    breath: [f64; 6],
    fold_loads: [f64; 3],
    view: [f32; VIEW_LEN],
    contact: [f32; 4],
    dimensions: [f32; 5],
    lining: [f32; 10],
    section_detail: [f32; 3 + SECTIONS * 11],
    schema: Vec<u8>,
    grid: Vec<f32>,
    planner: plan::Planner,
    input: Vec<u8>,
    reply: Vec<u8>,
}
thread_local! {
    static LAB:RefCell<Lab>=RefCell::new(Lab{
        parameters:Controls::default(),voice:None,output:[0.;2048],probe:vec![[0.;9];2048].into_boxed_slice(),breath:[0.;6],fold_loads:[0.;3],view:[0.;VIEW_LEN],contact:[0.;4],section_detail:[0.;3+SECTIONS*11],
        dimensions:[0.;5],lining:[0.;10],schema:serde_json::to_vec(controls::SPECS).unwrap(),grid:vec![],
        planner:plan::Planner::default(),input:vec![],reply:vec![],
    });
}
#[unsafe(no_mangle)]
pub extern "C" fn schema() -> *const u8 {
    LAB.with_borrow(|l| l.schema.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn schema_len() -> usize {
    LAB.with_borrow(|l| l.schema.len())
}
#[unsafe(no_mangle)]
pub extern "C" fn set(i: usize, x: f64) {
    LAB.with_borrow_mut(|l| {
        l.parameters.set_index(i, x);
        if let Some(v) = &mut l.voice {
            v.controls.set_index(i, x);
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn fit_section(section: usize, log_ratio: f64) -> bool {
    LAB.with_borrow_mut(|l| {
        let Some(v) = &mut l.voice else {
            return false;
        };
        v.controls[Trajectory] > 0.
            && (v.airway.fossae.is_some() || v.spatial.is_some())
            && v.performance.is_none()
            && v.shape.set_contour(section, log_ratio)
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn start(rate: f64, model: u32, preview: bool) {
    start_seeded(rate, model, preview, 0);
}

/// The same controls with another population of motor units and jet loading.
/// Preserve the original unseeded entry point for existing lab consumers.
#[unsafe(no_mangle)]
pub extern "C" fn start_seeded(rate: f64, model: u32, preview: bool, seed: u32) {
    LAB.with_borrow_mut(|l| {
        let mut v = Box::new(Voice::with_unit_seed(
            rate,
            match model {
                1 => Solver::Reference,
                2 => Solver::Spatial,
                3 => Solver::Volume,
                4 => Solver::Branched,
                _ => Solver::Moving,
            },
            l.parameters.clone(),
            seed,
        ));
        if preview {
            v.preview();
        }
        l.grid
            .resize(v.volume.as_ref().map_or(0, |grid| 4 * grid.count()), 0.);
        l.voice = Some(v);
    });
}
#[unsafe(no_mangle)]
pub extern "C" fn transition_to(index: usize, seconds: f64) -> bool {
    LAB.with_borrow_mut(|l| {
        let ok = l
            .voice
            .as_mut()
            .is_some_and(|v| v.transition_to(index, seconds));
        if ok {
            l.parameters.set(Scan, index as f64);
        }
        ok
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn render(count: usize) -> *const f32 {
    LAB.with_borrow_mut(|l| {
        l.voice.as_mut().unwrap().render(&mut l.output[..count]);
        l.output.as_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn respiratory_targets() -> *const f64 {
    LAB.with_borrow_mut(|l| {
        let c = &l.voice.as_ref().unwrap().chest;
        l.breath[..4].copy_from_slice(&c.excitation);
        l.breath[4..].copy_from_slice(&c.compartment_volumes());
        l.breath.as_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn set_respiratory_drive(dia: f64, ribs: f64, abd: f64, ic: f64) {
    LAB.with_borrow_mut(|l| {
        let drive = [dia, ribs, abd, ic];
        let v = l.voice.as_mut().unwrap();
        v.respiratory_drive = drive
            .iter()
            .all(|x| (0.0..=1.0).contains(x))
            .then_some(Drive::Muscle(drive));
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn prepare_song(classical: bool) {
    LAB.with_borrow_mut(|l| {
        let v = l.voice.as_mut().unwrap();
        let profile = if classical {
            chest::SongBreath::Classical
        } else {
            chest::SongBreath::Untrained
        };
        v.prepare_song(profile);
    })
}
/// High-rate study data. No decimated animation or inferred voicing
/// labels are used to estimate oscillation frequency or contact time.
#[unsafe(no_mangle)]
pub extern "C" fn study(count: usize) -> *const f32 {
    LAB.with_borrow_mut(|l| {
        let v = l.voice.as_mut().unwrap();
        for row in &mut l.probe[..count] {
            let mut x = [0.];
            v.render(&mut x);
            let [lo, mid, hi] = v.folds.central_gaps();
            let strip = &v.folds.strips[folds::STRIPS / 2];
            let body = (strip[0].x[2] + strip[1].x[2]) * 500. * v.folds.scale;
            *row = [
                x[0],
                (100. * v.folds.area_cm2) as f32,
                v.airway.flow() as f32,
                lo as f32,
                mid as f32,
                hi as f32,
                body as f32,
                v.airway.sub() as f32,
                v.folds.contact_area_mm2() as f32,
            ];
        }
        l.probe.as_ptr().cast()
    })
}
/// Last lateral pressure and contact loads per fold (N) and cumulative
/// work by the air on both folds (J). This does not step the voice.
#[unsafe(no_mangle)]
pub extern "C" fn fold_loads() -> *const f64 {
    LAB.with_borrow_mut(|l| {
        let f = &l.voice.as_ref().unwrap().folds;
        l.fold_loads = [f.air_n, f.contact_n, f.fluid_work_j];
        l.fold_loads.as_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn view_len() -> usize {
    VIEW_LEN
}
#[unsafe(no_mangle)]
pub extern "C" fn view() -> *const f32 {
    LAB.with_borrow_mut(|l| {
        l.voice.as_ref().unwrap().monitor(&mut l.view);
        l.view.as_ptr()
    })
}

// The live, filtered dimensions travel with a pose even when a score or
// an earlier take is on screen. Keep the native motor array unchanged.
#[unsafe(no_mangle)]
pub extern "C" fn dimensions() -> *const f32 {
    LAB.with_borrow_mut(|l| {
        let v = l.voice.as_ref().unwrap();
        l.dimensions = [
            -158.,
            v.shape.nasal_width as f32,
            v.shape.pinch[0] as f32,
            v.shape.pinch[1] as f32,
            v.folds.bulk as f32,
        ];
        l.dimensions.as_ptr()
    })
}

/// Two tagged records before the dimensions. Read the actual filtered
/// pressure sampling control from the same instant as the geometry.
#[unsafe(no_mangle)]
pub extern "C" fn lining() -> *const f32 {
    LAB.with_borrow_mut(|l| {
        let v = l.voice.as_ref().unwrap();
        let Some(field) = &v.spatial else {
            return std::ptr::null();
        };
        l.lining[0] = -159.;
        l.lining[1] = v.shape.wall_locality as f32;
        l.lining[2..].copy_from_slice(&field.wall_activity().map(|x| x as f32));
        l.lining.as_ptr()
    })
}

/// Optional extension. Existing renderers receive exactly the old frame.
#[unsafe(no_mangle)]
pub extern "C" fn base_contact() -> *const f32 {
    LAB.with_borrow_mut(|l| {
        let v = l.voice.as_ref().unwrap();
        if !v.tongue.registered() {
            return std::ptr::null();
        }
        l.contact = v.tongue.root_contact(v.mouth.skeleton.anchors()[1] * 0.001);
        l.contact.as_ptr()
    })
}

/// Optional end of a spatial monitor. Preserve the previous monitor
/// length for every other solver and all saved comparison trajectories.
#[unsafe(no_mangle)]
pub extern "C" fn cross_sections() -> *const f32 {
    LAB.with_borrow_mut(|l| {
        let v = l.voice.as_ref().unwrap();
        let Some(field) = &v.spatial else {
            return std::ptr::null();
        };
        let data = &mut l.section_detail;
        data[..3].copy_from_slice(&[-157., v.shape.detail as f32, field.limited_strips() as f32]);
        for (j, row) in data[3..].chunks_exact_mut(11).enumerate() {
            row[0] = v.shape.span[j] as f32;
            row[1..6].copy_from_slice(&v.shape.opening[j].map(|x| x as f32));
            row[6..].copy_from_slice(&field.local_pressure(j).map(|x| x as f32));
        }
        data.as_ptr()
    })
}

/// Advance exactly four samples, the air and motion study's 12 kHz clock.
/// All microphone channels are simultaneous observations of this one voice.
#[unsafe(no_mangle)]
pub extern "C" fn closure_step() -> *const f32 {
    LAB.with_borrow_mut(|lab| {
        let v = lab.voice.as_mut().unwrap();
        let data = &mut lab.output;
        for i in 0..4 {
            v.render(&mut data[i..i + 1]);
            data[4 + i] = v.pressure_monitor(0.);
            data[8 + i] = v.wall_monitor();
        }
        let (volume, flow) = v.spatial.as_ref().map_or((0., 0.), |p| p.lining_motion());
        data[12..18].copy_from_slice(&[
            v.airway.sub() as f32,
            v.airway.supra() as f32,
            v.airway.flow() as f32,
            (v.folds.area_cm2 * 100.) as f32,
            volume as f32,
            flow as f32,
        ]);
        data.as_ptr()
    })
}

/// Current soft constriction and aerodynamic load. No advancement of
/// the clock. Uses the same scratch space as render(), never the pose ABI.
#[unsafe(no_mangle)]
pub extern "C" fn trill_probe() -> *const f32 {
    LAB.with_borrow_mut(|l| {
        let field = l.voice.as_ref().and_then(|v| v.spatial.as_ref());
        let row = field.map_or([0.; 12], |m| {
            let t = m.trill();
            [
                t.h[0], t.h[1], t.gap(), t.flow, t.drop, t.sweep, t.area(), t.coverage(),
                t.rest, t.force[0], t.force[1], t.limit,
            ]
        });
        l.output[..12].copy_from_slice(&row.map(|x| x as f32));
        l.output.as_ptr()
    })
}

/// Separate from the fixed-width pose ABI used by existing playback files.
#[unsafe(no_mangle)]
pub extern "C" fn nasal_probe(channel: usize) -> f64 {
    LAB.with_borrow(|l| {
        let a = &l.voice.as_ref().unwrap().airway;
        match channel {
            0 => a.nasal_pa(),
            1..=2 => a.nostril_areas()[channel - 1],
            3..=4 => a.nostril_flows()[channel - 3],
            _ => f64::NAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn capture_wall(lips: f64, velum: f64, lift: f64) -> bool {
    LAB.with_borrow_mut(|l| {
        let lab = &mut *l;
        let Some(v) = lab.voice.as_mut() else {
            return false;
        };
        if !v.capture_wall(&lab.input, lips, velum, lift) {
            return false;
        }
        lab.grid.resize(4 * v.volume.as_ref().unwrap().count(), 0.);
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn cell_count() -> usize {
    LAB.with_borrow(|l| l.grid.len() / 4)
}
/// Reference coordinates and station once. Pressure alone at each snapshot.
#[unsafe(no_mangle)]
pub extern "C" fn cell_probe(geometry: bool) -> *const f32 {
    LAB.with_borrow_mut(|l| {
        let v = l.voice.as_ref().unwrap().volume.as_ref().unwrap();
        for (i, (pos, station, p)) in v.samples().enumerate() {
            if geometry {
                let j = 4 * i;
                l.grid[j..j + 3].copy_from_slice(&pos.map(|x| x as f32));
                l.grid[j + 3] = station as f32;
            } else {
                l.grid[i] = p as f32;
            }
        }
        l.grid.as_ptr()
    })
}

// JSON exchange only at setup, score changes and off-thread analysis. Each
// worker owns independent memory. The existing instrument ABI stays untouched.
#[unsafe(no_mangle)]
pub extern "C" fn input(size: usize) -> *mut u8 {
    LAB.with_borrow_mut(|l| {
        l.input.resize(size, 0);
        l.input.as_mut_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn query() -> *const u8 {
    LAB.with_borrow_mut(|l| {
        l.reply = l.planner.query(&l.input);
        l.reply.as_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn reply_len() -> usize {
    LAB.with_borrow(|l| l.reply.len())
}
#[unsafe(no_mangle)]
pub extern "C" fn perform() -> bool {
    LAB.with_borrow_mut(|l| {
        let Ok(score) = serde_json::from_slice(&l.input) else {
            return false;
        };
        l.voice.as_mut().is_some_and(|v| v.perform(score))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn release_score() {
    LAB.with_borrow_mut(|l| {
        if let Some(v) = l.voice.as_mut() {
            v.release_score()
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn goals() -> *const f64 {
    LAB.with_borrow(|l| l.voice.as_ref().unwrap().controls.values().as_ptr())
}
