//! Branch network from the alveolar boundary through separate main bronchi,
//! trachea, glottis, distributed MRI airway, nasal port and sinus. CGS inside
//! CHIMERA, Pa and mL/s at the interface to tissue mechanics.
use crate::chest::{SHARES, SIDE};
use crate::tract::{SECTIONS, Shape};
use chimera::airway::network::{
    AirwayNetwork, Area, BlockGeometry, NoiseSpec, PortSpec, Tube, TubeSpec,
};
use chimera::math::{PI, exp, smoothstep, sqrt};
use chimera::physics::{C_SOUND, CM_H2O, RHO, WALL_NASAL, WALL_SOFT, WALL_TRACHEA};

#[derive(serde::Deserialize)]
struct NasalPassage {
    area: [f64; 16],
    maxillary: f64,
}
fn nasal_data() -> &'static [[NasalPassage; 2]; 2] {
    static NASAL: std::sync::OnceLock<[[NasalPassage; 2]; 2]> = std::sync::OnceLock::new();
    NASAL.get_or_init(|| serde_json::from_str(include_str!("../data/nasal.json")).unwrap())
}
use crate::registration::{CELLS, Registration, Windpipe};
pub const STATIONS: usize = SECTIONS + CELLS + 1;
pub struct Airway {
    pub net: AirwayNetwork,
    block: BlockGeometry,
    /// The 3D solvers replace the oral tube and its radiation boundary.
    pub tract: Option<Tube>,
    pub trachea: Tube,
    pub windpipe: Windpipe,
    pub glottis: usize,
    pub fossae: Option<[Tube; 2]>,
    carina: [usize; 2],
    pub velum: usize,
    lungs: [usize; 5],
    pub bronchi: [usize; 5],
    low: [f64; 5],
    extra: [f64; 5],
    coef: [f64; 5],
    pub nose: [usize; 2],
    nasopharynx: usize,
    passages: [Tube; 2],
    subject: usize,
    nasal_width: f64,
    pub lips: Option<usize>,
    margin: crate::lips::Edge,
    pub port3d: Option<usize>,
    pub nasal3d: Option<usize>,
}

impl Airway {
    /// Identical upper airway for live sound and the rigid flow fixture.
    pub fn tract_tubes(
        net: &mut AirwayNetwork,
        shape: &Shape,
        yielding: bool,
        split: bool,
    ) -> (Tube, Option<[Tube; 2]>, [f64; SECTIONS]) {
        let fs = net.fs;
        let mut oral = shape.area.map(|v| v * 0.01);
        let branches = split.then(|| shape.fossae.partition(&mut oral, shape.length * 0.1, fs));
        let tract = net.add_tube(
            TubeSpec::new(
                "MRI airway",
                SECTIONS,
                shape.length * 0.1,
                Area::Profile(oral.to_vec()),
            )
            .wall(yielding.then_some(WALL_SOFT))
            .radiating(0.21)
            .perimeter(1.36),
        );
        let fossae = branches.map(|sides| {
            std::array::from_fn(|i| {
                let (length, area) = sides[i];
                let tube = net.add_tube(
                    TubeSpec::new(
                        ["piriform A", "piriform B"][i],
                        2,
                        length,
                        Area::Profile(area.to_vec()),
                    )
                    .wall(yielding.then_some(WALL_SOFT))
                    .perimeter(1.3),
                );
                // A fixed junction near the median branch station avoids
                // discontinuous changes in topology during articulation.
                net.connect(tract.node(5), tube.first_node());
                tube
            })
        });
        (tract, fossae, oral)
    }

    pub fn new(fs: f64, shape: &Shape, three_d: bool) -> Self {
        Self::build(fs, shape, three_d, true, false)
    }
    /// For comparison with 3D-printed casts in the dataset.
    pub fn rigid(fs: f64, shape: &Shape) -> Self {
        Self::build(fs, shape, false, false, false)
    }
    pub fn branched(fs: f64, shape: &Shape, yielding: bool) -> Self {
        Self::build(fs, shape, false, yielding, true)
    }
    fn build(fs: f64, shape: &Shape, three_d: bool, yielding: bool, split: bool) -> Self {
        let mut net = AirwayNetwork::new(fs);
        let lungs = [
            "left upper",
            "left lower",
            "right upper",
            "right middle",
            "right lower",
        ]
        .map(|name| net.add_pressure_node(name));
        let mut tube = |name, n, length, a| {
            net.add_tube(TubeSpec::new(name, n, length, Area::Uniform(a)).wall(Some(WALL_TRACHEA)))
        };
        let windpipe = Windpipe::new(
            Registration::at(shape.subject * crate::tract::PER_SPEAKER + 1),
            shape.subject,
            0.,
        );
        let trachea = tube("trachea", CELLS, windpipe.length * 0.1, windpipe.area[0]);
        let left = tube("left main bronchus", 6, 4.6, 1.13);
        let right = tube("right main bronchus", 4, 2.7, 1.38);
        let intermediate = tube("bronchus intermedius", 4, 2.8, 0.94);
        let carina = [
            net.connect(left.last_node(), trachea.first_node()),
            net.connect(right.last_node(), trachea.first_node()),
        ];
        net.connect(intermediate.last_node(), right.first_node());
        // Effective conducting dimensions in cm and cm². On the right the
        // upper lobe branches above the intermediate bronchus. The other two
        // share the additional length. The peripheral tree is lumped.
        let paths = [
            ("left superior lobar bronchus", 3, 2.05, 0.70, left),
            ("left inferior lobar bronchus", 4, 3.18, 0.76, left),
            ("right superior lobar bronchus", 2, 1.65, 0.65, right),
            ("right middle lobar bronchus", 3, 2.05, 0.39, intermediate),
            ("right inferior lobar bronchus", 3, 2.4, 0.79, intermediate),
        ];
        let mut extra = [0.; 5];
        let mut coef = [0.; 5];
        let bronchi = std::array::from_fn(|i| {
            let (name, n, l, a, parent) = paths[i];
            let branch =
                net.add_tube(TubeSpec::new(name, n, l, Area::Uniform(a)).wall(Some(WALL_TRACHEA)));
            net.connect(branch.last_node(), parent.first_node());
            let ac = 0.5 * RHO * C_SOUND / [1.13, 1.38][SIDE[i]];
            // Preserve the parallel resistance and high-frequency termination
            // seen at each main bronchus when splitting its peripheral load.
            extra[i] = (ac - 1.6 * CM_H2O / 1000.) / SHARES[i];
            coef[i] = 1. - exp(-extra[i] * SHARES[i] / 0.0104 / fs);
            net.add_port(
                lungs[i],
                branch.first_node(),
                PortSpec::new(a, 0.8)
                    .resistance(ac / SHARES[i])
                    .kinetic(0., 0.),
            )
        });
        let (tract, fossae) = if three_d {
            (None, None)
        } else {
            let (oral, branches, _) = Self::tract_tubes(&mut net, shape, yielding, split);
            (Some(oral), branches)
        };
        let port3d = three_d.then(|| net.add_pressure_node("3D tract input"));
        let glottis = net.add_port(
            trachea.last_node(),
            port3d.unwrap_or_else(|| tract.unwrap().first_node()),
            PortSpec::new(0., 0.3).slit(1.5).kinetic(0.37, 1.),
        );
        // Common nasopharynx followed by two separate paths and nostril
        // radiators. The side-branch volumes come from the same MRI masks.
        let nasal = net.add_tube(
            TubeSpec::new("nasopharynx", 4, 2.4, Area::Uniform(2.6))
                .wall(Some(WALL_NASAL))
                .perimeter(1.35),
        );
        let nasal3d = three_d.then(|| net.add_pressure_node("3D velar pressure"));
        let velum = net.add_port(
            nasal3d.unwrap_or_else(|| tract.unwrap().node(15)),
            nasal.first_node(),
            PortSpec::new(0., 0.92).kinetic(0.3, 0.8),
        );
        let mut nose = [0; 2];
        let passages = std::array::from_fn(|i| {
            let d = &nasal_data()[shape.subject][i];
            let path = net.add_tube(
                TubeSpec::new(
                    ["right nose", "left nose"][i],
                    16,
                    8.9,
                    Area::Profile(d.area.map(|a| a * shape.nasal_width).to_vec()),
                )
                .wall(Some(WALL_NASAL))
                .perimeter(2.4)
                .viscous(2.2),
            );
            net.connect(nasal.last_node(), path.first_node());
            let sinus = net.add_cavity("maxillary sinus", d.maxillary, None);
            net.add_port(
                path.node(7),
                sinus,
                PortSpec::new(0.064, 0.55)
                    .kinetic(0., 0.)
                    .no_half_sections(),
            );
            nose[i] = net.add_radiation(path.last_node());
            path
        });
        let lips = tract.map(|t| net.add_radiation(t.last_node()));
        net.finalize();
        Self {
            block: BlockGeometry::new(&net),
            net,
            margin: crate::lips::Edge::default(),
            tract,
            trachea,
            carina,
            windpipe,
            glottis,
            fossae,
            velum,
            lungs,
            bronchi,
            low: [0.; 5],
            extra,
            coef,
            nose,
            nasopharynx: nasal.first_node(),
            passages,
            subject: shape.subject,
            nasal_width: shape.nasal_width,
            lips,
            port3d,
            nasal3d,
        }
    }
    /// Pressure at each section center, axial flow averaged across its
    /// two faces. Branch flow is in mL/s and area in cm². Report signed
    /// velocity in m/s. The displayed fields never feed the integrator.
    pub fn sample_transport(&self, channels: &mut [[f64; 3]; STATIONS], k: f64, to_cover: f64) {
        let net = &self.net;
        let sample = |s: &mut [f64; 3], p: f64, q: f64, area: f64| {
            let speed = if area > 1e-6 { q / (100. * area) } else { 0. };
            for (old, new) in s.iter_mut().zip([p * p, speed, q]) {
                *old += k * (new - *old);
            }
        };
        let mut probe = |tube: &Tube, offset: usize, first: f64, last: f64| {
            let mut prev = first;
            for j in 0..tube.n {
                let next = if j + 1 < tube.n {
                    net.u[tube.branch(j)]
                } else {
                    last
                };
                let node = tube.node(j);
                sample(
                    &mut channels[offset + j],
                    net.p[node] * 0.1,
                    (prev + next) * 0.5,
                    net.area[node],
                );
                prev = next;
            }
        };
        if let (Some(oral), Some(exit)) = (&self.tract, self.lips) {
            probe(oral, 0, net.u[self.glottis], net.rad_u[exit]);
        }
        let inlet = self.carina.map(|b| net.u[b]).iter().sum::<f64>();
        probe(
            &self.trachea,
            SECTIONS,
            inlet,
            net.u[self.glottis] + to_cover,
        );
        sample(
            &mut channels[STATIONS - 1],
            self.nasal_pa(),
            net.u[self.velum],
            net.port_area[self.velum],
        );
    }
    pub fn nasal_pa(&self) -> f64 {
        self.net.p[self.nasopharynx] * 0.1
    }
    pub fn nostril_flows(&self) -> [f64; 2] {
        self.nose.map(|n| self.net.rad_u[n])
    }
    /// mm² at each external aperture, including the network's seal threshold.
    pub fn nostril_areas(&self) -> [f64; 2] {
        self.passages.map(|tube| {
            let a = self.net.area[tube.last_node()];
            if a < self.net.closed_area {
                0.
            } else {
                a * 100.
            }
        })
    }
    pub fn set_subglottis(&mut self, m: Registration, subject: usize, lift: f64) {
        self.fit_subglottis(m, subject, lift, None);
    }
    pub fn fit_subglottis(
        &mut self,
        m: Registration,
        subject: usize,
        lift: f64,
        rest_length: Option<f64>,
    ) {
        let w = Windpipe::fitted(m, subject, lift, rest_length);
        self.net
            .set_tube_targets(self.trachea, &w.area, Some(w.length * 0.1), None);
        self.windpipe = w;
    }
    pub fn set_shape(&mut self, shape: &Shape, port_mm2: f64, count: usize) {
        if self.subject != shape.subject || self.nasal_width != shape.nasal_width {
            self.subject = shape.subject;
            self.nasal_width = shape.nasal_width;
            for (i, pass) in self.passages.iter().enumerate() {
                let area = nasal_data()[self.subject][i]
                    .area
                    .map(|a| a * self.nasal_width);
                self.net.set_tube_targets(*pass, &area, None, None);
            }
        }
        // Pinching reduces both diameters of the terminal ~5.6 mm. Leave
        // the velar aperture, nasopharynx, sinus and rest of each passage
        // in circuit. Pressure reflects back through the same branch when
        // its last segment seals. No post-render gain or flow override.
        for (side, path) in self.passages.iter().enumerate() {
            let d = &nasal_data()[shape.subject][side];
            let open = 1. - shape.pinch[side].clamp(0., 1.);
            self.net.set_node_area_target(
                path.last_node(),
                d.area[15] * self.nasal_width * open * open,
            );
        }
        self.net.set_port_target(self.velum, port_mm2 * 0.01);
        let Some(t) = self.tract else {
            self.block.begin(&mut self.net, count);
            return;
        };
        let mut a = shape.area.map(|v| v * 0.01);
        let len = (shape.length * 0.1).max(SECTIONS as f64 * C_SOUND / (self.net.fs * 0.92));
        if let Some(tubes) = self.fossae {
            let branches = shape.fossae.partition(&mut a, len, self.net.fs);
            for (t, (l, area)) in tubes.into_iter().zip(branches) {
                self.net.set_tube_targets(t, &area, Some(l), None);
            }
        }
        let minima = self.fossae.map(|_| shape.minima(&a));
        self.net
            .set_tube_targets(t, &a, Some(len), minima.as_ref().map(|x| x.as_slice()));
        if self.fossae.is_some() {
            let k = crate::lips::CHANNEL;
            self.margin.update(
                shape.lip_slot,
                shape.area[SECTIONS - 1],
                self.net.u[t.branch(k)],
                self.net.fs,
            );
        }
        Self::noise(
            &mut self.net,
            shape,
            t,
            self.glottis,
            self.trachea.branch(11),
            &a,
            minima.as_ref(),
        );
        self.block.begin(&mut self.net, count);
    }
    /// Fluctuating series pressure at the glottal expansion. A projected
    /// airway has no downstream tube segment. The connecting slit, however,
    /// belongs to the common network and returns its *solved* flow to 3D.
    /// Sondhi & Schroeter (1987), sec. II.B.2. Retain the same Reynolds
    /// onset, saturation and moving filters as the network model.
    pub(crate) fn glottal_jet(&mut self, fraction: f64) {
        debug_assert!(self.port3d.is_some());
        if fraction < 1e-7 {
            if !self.net.noise_sources().is_empty() {
                self.net.set_noise_sources(&[]);
            }
            return;
        }
        let wide = smoothstep(0.2, 0.55, self.net.port_area[self.glottis]);
        let source = NoiseSpec::new(
            self.glottis,
            self.glottis,
            self.trachea.branch(11),
            2.0e-6 * fraction * (1. + 5. * wide),
        )
        .band(3700. - 2840. * wide, 270. - 120. * wide);
        self.net.set_noise_sources(&[source]);
    }

    pub fn noise(
        net: &mut AirwayNetwork,
        shape: &Shape,
        t: Tube,
        glottis: usize,
        upstream: usize,
        a: &[f64; SECTIONS],
        minima: Option<&[f64; SECTIONS]>,
    ) {
        let mut src = [NoiseSpec::new(glottis, t.branch(1), upstream, 2.0e-6).band(3700., 270.); 3];
        let mut n = 1;
        if let Some(areas) = minima {
            n = shape.jets(net, t, areas, &mut src);
        } else {
            let j = (7..SECTIONS - 1)
                .min_by(|&i, &j| a[i].total_cmp(&a[j]))
                .unwrap();
            let w = 1. - smoothstep(0.24, 0.8, a[j]);
            if w > 0. && a[j] > 0. {
                let jet = t.branch(j);
                let up = t.branch(j - 2);
                let down = t.branch((j + 2).min(SECTIONS - 2));
                src[n] = NoiseSpec::new(jet, down, up, 1.1e-6 * w).band(3500., 400.);
                n += 1;
                if (20..29).contains(&j) {
                    let speed = net.u[jet].abs() / a[j].max(0.03);
                    let width = 2. * sqrt(a[j] / PI);
                    let freq = (speed / width.max(0.15)).clamp(2200., 12500.);
                    src[n] = NoiseSpec::new(jet, t.branch(29), up, 2.7e-6 * w).band(freq, 1600.);
                    n += 1;
                }
            }
        }
        net.set_noise_sources(&src[..n]);
    }
    #[inline]
    pub fn lung_flow(&self) -> f64 {
        self.lobe_flows().iter().sum()
    }
    pub fn lobe_flows(&self) -> [f64; 5] {
        self.bronchi.map(|k| self.net.u[k])
    }
    pub fn side_flows(&self) -> [f64; 2] {
        let [a, b, c, d, e] = self.lobe_flows();
        [a + b, c + d + e]
    }
    #[inline]
    pub fn sub(&self) -> f64 {
        self.net.p[self.trachea.last_node()] * 0.1
    }
    #[inline]
    pub fn supra(&self) -> f64 {
        self.net.p[self
            .port3d
            .unwrap_or_else(|| self.tract.unwrap().first_node())]
            * 0.1
    }
    #[inline]
    pub fn flow(&self) -> f64 {
        self.net.u[self.glottis]
    }
    #[inline]
    pub fn step(&mut self, alveolar: [f64; 5], area: f64) -> f64 {
        for (i, lung) in self.lungs.iter().enumerate() {
            self.low[i] += self.coef[i] * (self.net.u[self.bronchi[i]] - self.low[i]);
            self.net
                .set_fixed_pressure(*lung, alveolar[i] * CM_H2O + self.extra[i] * self.low[i]);
        }
        self.net.set_port_area(self.glottis, area);
        self.block.step(&mut self.net) + self.margin.sample(self.net.fs)
    }
}

/// Same glottal excitation in two different frozen tracts. Solve for
/// the exact complex coefficients at the source harmonics, not samples
/// interpolated from a plot. These are volume flow ratios before applying
/// the derivative for radiation. The source cuts the subglottal load.
pub(crate) fn probe(
    shape: &Shape,
    aperture: f64,
    fs: f64,
    pitch: f64,
) -> (Vec<f64>, Vec<f64>, Vec<[f64; 2]>) {
    use chimera::airway::frequency::{complex_transfer, linspace};
    use chimera::math::hypot;
    let mut a = Airway::branched(fs, shape, true);
    a.set_shape(shape, aperture, 1);
    a.net.snap_to_targets();
    let mut hz = linspace(0., 6000., 601);
    let count = hz.len();
    hz.extend((1..=(6000. / pitch).floor() as usize).map(|n| pitch * n as f64));
    let mut response = complex_transfer(
        &a.net.linear_elements(),
        a.tract.unwrap().first_node(),
        &hz,
        &[a.glottis],
    );
    hz.truncate(count);
    let harmonics = response.split_off(count);
    let magnitude = response.iter().map(|&[r, i]| hypot(r, i)).collect();
    (hz, magnitude, harmonics)
}

/// Linearized response of a frozen pose. For analysis away from rendering.
/// Keep the exact same oral geometry when plotting the closed comparison.
pub fn response(shape: &Shape, aperture: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    analyze(shape, aperture, false, false, 96_000.)
}

pub(crate) fn analyze(
    shape: &Shape,
    aperture: f64,
    split: bool,
    cast: bool,
    fs: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    use chimera::airway::frequency::{linspace, transfer_function};
    let mut a = if split {
        Airway::branched(fs, shape, !cast)
    } else if cast {
        Airway::rigid(fs, shape)
    } else {
        Airway::new(fs, shape, false)
    };
    a.set_shape(shape, aperture, 1);
    a.net.snap_to_targets();
    let el = a.net.linear_elements();
    let bins = linspace(40., 6000., 501);
    let actual = transfer_function(&el, a.tract.unwrap().first_node(), &bins, &[a.glottis]);
    let sealed = transfer_function(
        &el,
        a.tract.unwrap().first_node(),
        &bins,
        &[a.glottis, a.velum],
    );
    (bins, actual.mag, sealed.mag)
}
