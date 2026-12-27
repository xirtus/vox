//! One parameter table shared by native renders, Wasm and the browser.
//! All user inputs are bounded at the API boundary.
use serde::Serialize;

#[derive(Serialize)]
pub struct Spec {
    pub key: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    pub description: &'static str,
}

macro_rules! controls {
    ($($key:ident: $label:literal,$unit:literal,$min:expr,$max:expr,$init:expr,$hint:literal;)+) => {
        #[repr(usize)]
        #[derive(Debug,Copy,Clone,PartialEq,Eq)]
        pub enum Key { $($key,)+ }
        pub const SPECS:&[Spec]=&[$(Spec{key:stringify!($key),label:$label,unit:$unit,min:$min,max:$max,default:$init,description:$hint},)+];
    }
}

controls! {
    Scan:"MRI posture","",0.,(crate::tract::N_SCAN-1) as f64,1.,"Dresden speaker and sustained sound";
    TongueDrive:"Tongue control","",0.,1.,0.,"Position or fiber activation";
    JawDrive:"Jaw and hyoid control","",0.,1.,0.,"Position or muscle activation";
    MouthDrive:"Mouth control","",0.,1.,0.,"Position or muscle activation";
    PalateDrive:"Soft palate control","",0.,1.,0.,"Opening target or velopharyngeal muscles";
    FoldLayers:"Fold surface","",0.,2.,0.,"Two or three cover points per station. Surface flow integrates the three-level gap between stations";
    FoldDrive:"Fold control","",0.,1.,0.,"Posture or intrinsic laryngeal muscles";
    ChestDrive:"Breath control","",0.,2.,0.,"Pressure support, position, or muscle activation";
    Inhale:"Breathe in","",0.,1.,0.,"Inspiratory effort and abduction";
    Cycle:"Automatic refill","",0.,1.,1.,"Use an inspiratory reflex at the end of a breath";
    Support:"Expiratory pressure","cmH₂O",0.,15.,8.,"Target for the respiratory muscle controller";
    DiaDepth:"Diaphragm descent","mm",-20.,56.,8.,"Positive down from relaxed expiration";
    DomeOffset:"Left − right descent","mm",-20.,20.,0.,"Difference between the two diaphragm targets";
    RibLift:"Rib expansion","mm",-9.,26.,3.,"Positive out from relaxed expiration";
    Diaphragm:"Diaphragm","%",0.,100.,18.,"Contracts downwards to draw in air";
    DiaBalance:"Left − right effort","%",-100.,100.,0.,"Difference in diaphragm excitation. Positive favors the left dome";
    ExternalIC:"External intercostals","%",0.,100.,20.,"Lift and expand the ribs";
    Abdominal:"Abdominal wall","%",0.,100.,8.,"Push the diaphragm upwards";
    InternalIC:"Internal intercostals","%",0.,100.,8.,"Expiratory rib depression";

    FoldSize:"Rest length","mm",8.5,22.5,17.5,"Scale the resting larynx. Larger folds carry more tissue at the same strain (8.5-11.5 mm female, 14-20 mm male)";
    FoldLength:"Fold length","mm",12.5,19.5,15.,"Stretch raises longitudinal stiffness";
    FoldGap:"Medial gap","mm",-0.6,5.,0.24,"Negative values press the folds together";
    RearGap:"Posterior gap","mm",0.,6.,0.24,"Air leak behind the membranous folds";
    Thickness:"Medial thickness","mm",1.85,4.4,3.,"Depth of tissue exposed to pressure";
    Asymmetry:"Left–right stiffness offset","%",-30.,30.,0.,"Opposite stiffness changes on the two sides";
    CT:"Cricothyroid","%",0.,100.,22.,"Tilts the thyroid cartilage and lengthens the folds";
    TA:"Thyroarytenoid","%",0.,100.,34.,"Shortens and thickens the folds";
    LCA:"Lateral cricoarytenoid","%",0.,100.,64.,"Rotates the vocal processes inward";
    IA:"Interarytenoids","%",0.,100.,84.,"Draw the arytenoids together at the back";
    PCA:"Posterior cricoarytenoid","%",0.,100.,0.,"Opens the folds for breathing";

    TongueX:"Body advance","mm",-14.,14.,0.,"Translate the tongue body toward the teeth";
    TongueY:"Dorsum lift","mm",-16.,16.,0.,"Raise the middle of the tongue";
    TipX:"Tip advance","mm",-15.,12.,0.,"Move the tip towards the incisors";
    TipY:"Tip lift","mm",-12.,17.,0.,"Lift the blade towards the alveolar ridge";
    RootX:"Root advance","mm",-12.,13.,0.,"Draw the base away from the pharyngeal wall";
    Groove:"Central groove","mm",0.,8.,0.,"Depress the midline between the tongue edges";
    GGP:"Genioglossus · posterior","%",0.,100.,0.,"Draw the root toward the mandible";
    GGM:"Genioglossus · middle","%",0.,100.,0.,"Draw the middle of the tongue down and forward";
    GGA:"Genioglossus · anterior","%",0.,100.,0.,"Bend the blade down toward the mandibular spine";
    Stylo:"Styloglossus","%",0.,100.,0.,"Lift and retract the lateral tongue";
    Hyo:"Hyoglossus","%",0.,100.,0.,"Draw the lateral tongue down and back";
    SL:"Superior longitudinal","%",0.,100.,0.,"Shorten the dorsal fibers and curl the tip up";
    IL:"Inferior longitudinal","%",0.,100.,0.,"Shorten the underside and curl the tip down";
    Trans:"Transversus","%",0.,100.,0.,"Narrow and lengthen the tongue";
    Vert:"Verticalis","%",0.,100.,0.,"Flatten and broaden the tongue";

    Jaw:"Jaw opening","mm",-7.,20.,0.,"Extra interincisal opening relative to the scan";
    HyoidX:"Hyoid advance","mm",-11.,13.,0.,"Advance the tongue base attachment";
    HyoidY:"Hyoid lift","mm",-10.,14.,0.,"Lift the tongue base. The hyoid rides up if the rising thyroid cartilage contacts it";
    LipGap:"Lip opening","mm",-22.,18.,0.,"Change vertical lip separation relative to the scan";
    LipRound:"Lip rounding","%",-60.,80.,0.,"Narrow the mouth horizontally";
    Protrude:"Lip protrusion","mm",-4.,13.,0.,"Extend the mouth end of the tract";
    Velum:"Nasal port","mm²",0.,100.,0.,"Area connecting the pharynx to the nose";
    PalateBalance:"Opening bias","%",-90.,90.,0.,"Move the aperture toward one side while preserving the total target area";
    PalateBow:"Palatal arch","mm",-3.,4.,0.,"Bend the middle of the velum without prescribing the edge gap";
    Larynx:"Larynx lift","mm",-10.,10.,0.,"A raised larynx shortens the pharynx";
    Epilarynx:"Epilarynx narrowing","%",0.,75.,0.,"Constrict the tube just above the folds";
    Masseter:"Masseter","%",0.,100.,0.,"Elevate the jaw";
    Temporalis:"Temporalis","%",0.,100.,0.,"Raise the jaw at the coronoid process";
    Digastric:"Anterior digastric","%",0.,100.,0.,"Lower the jaw and pull the hyoid toward the chin";
    Orbicularis:"Orbicularis oris","%",0.,100.,0.,"Close and round the lips";
    Pucker:"Orbicularis · peripheral","%",0.,100.,0.,"Protrude and narrow the lips";
    Risorius:"Risorius","%",0.,100.,0.,"Draw the corners of the mouth apart";
    Levator:"Levator veli palatini","%",0.,100.,60.,"Lift the soft palate to close the nasal port";
    Palatoglossus:"Palatoglossus","%",0.,100.,0.,"Lower the velum and raise the posterior tongue";
    TensorVeli:"Tensor veli palatini","%",0.,100.,0.,"Tense the palatine aponeurosis across its width";
    Palatopharyngeus:"Palatopharyngeus","%",0.,100.,0.,"Pull down on the velum and draw the pharyngeal wall inward";
    Uvula:"Musculus uvulae","%",0.,100.,0.,"Shorten the midline fibers and thicken the contact pad";
    Constrictor:"Superior constrictor","%",0.,100.,0.,"Move the posterior and lateral throat walls toward the palate";
    Geniohyoid:"Geniohyoid","%",0.,100.,0.,"Draw the hyoid forward and up toward the jaw";
    Suprahyoid:"Mylohyoid","%",0.,100.,0.,"Lift the hyoid and the floor of the mouth";
    Stylohyoid:"Stylohyoid","%",0.,100.,0.,"Pull the hyoid up and back toward the styloid process";
    Infrahyoid:"Sternohyoid","%",0.,100.,0.,"Draw the hyoid downward";
    Thyrohyoid:"Thyrohyoid","%",0.,100.,0.,"Draw the thyroid cartilage and hyoid together";
    Sternothyroid:"Sternothyroid","%",0.,100.,0.,"Lower the thyroid cartilage";
    Aryepiglottic:"Aryepiglottic","%",0.,100.,0.,"Narrow the entrance to the larynx";
    UpperLift:"Upper lip lift","mm",0.,12.,0.,"Lift the upper rim without moving the lower one";
    LowerLift:"Lower lip lift","mm",0.,12.,0.,"Raise the lower lip toward the upper incisor edge";
    LowerTuck:"Lower lip tuck","mm",0.,7.,0.,"Turn the lower lip inward against the teeth";
    Mentalis:"Mentalis","%",0.,100.,0.,"Raise and evert the lower lip from the chin";
    MarginalLower:"Orbicularis · lower margin","%",0.,100.,0.,"Lift and turn the lower rim inward";
    LabiiSuperioris:"Levator labii superioris","%",0.,100.,0.,"Raise the upper lip";
    AlarLift:"Levator labii superioris alaeque nasi","%",0.,100.,0.,"Raise the medial upper lip beside the nose";
    Trajectory:"Sampled commands","",0.,1.,0.,"Fitted 20 ms gestures already include input smoothing";
    FoldStiffness:"Tissue stiffness","%",45.,150.,100.,"Scale fold elasticity at the same length, posture and muscle drive. 100% is the reference tissue";
    NeckContact:"Larynx contact","",0.,1.,0.,"Couple the tongue root to the moving hyoid. Limit contact with the thyroid and epiglottis and fit the windpipe to the larynx";
    MotorUnits:"Motor unit recruitment","%",0.,100.,0.,"Fraction of CT and TA drive from independently firing motor units. Only active in fold muscle mode";
    LarynxVariation:"Laryngeal drive variation","%",0.,6.,0.,"Relative standard deviation of slow changes in CT and TA effort. Each muscle gets its own input";
    SupportVariation:"Breath target variation","%",0.,8.,0.,"Relative standard deviation of the pressure target. Only active in support mode";
    StripDetail:"Cross-sectional detail","%",0.,100.,0.,"In Moving 3D, retain local tongue and lip openings across the width. Zero returns to uniform expansion";
    ReflexGain:"Stretch feedback gain","×",0.,22.,0.,"Delayed CT and TA response to relative fold stretch. Higher feedback can generate vibrato";
    ReflexDelay:"Reflex delay","ms",40.,100.,55.,"Time from sensed fold length change to a correction in muscle recruitment";
    ReflexLimit:"Reflex effort limit","%",0.,22.,6.,"Maximum change in CT drive imposed by feedback. TA acts in the opposite direction";
    JetGlottis:"3D glottal jet","%",0.,300.,0.,"Aspiration driven by air speed and slit area. Alters the pressure between the trachea and the 3D tract";
    JetMouth:"3D oral jet","%",0.,200.,0.,"Use volume flow through the constriction to excite the channel and nearby obstacle in Moving 3D";
    ConstrictionLoss:"3D contraction loss","%",0.,100.,0.,"Approximate viscous and separation loss through the tightest oral passage in Moving 3D";
    JetLoad:"Jet velocity variation","%",0.,25.,0.,"Perturb the pressure pulling on the fold surfaces during fast flow. Exploratory relative intensity";
    AxialLoss:"Longitudinal loss","%",0.,65.,0.,"Damp relative motion along the three-level fold. Loss factor at the local tissue frequency";
    PinchRight:"Right nostril pinch","%",0.,100.,0.,"Compress the outlet of the right nasal branch. 100% closes this exit";
    PinchLeft:"Left nostril pinch","%",0.,100.,0.,"Compress the outlet of the left nasal branch. Leave the soft palate independent";

    // Keep existing parameter IDs stable for recorded controls and motor traces.
    FoldBulk:"Fold thickness scale","%",75.,150.,100.,"Change medial thickness and tissue mass at the same length. Applies to both position and muscle control";
    RestDescent:"Resting larynx descent","mm",-4.,4.,0.,"Positive lowers the resting larynx, lengthening the tract and shortening the windpipe. Lift is relative to this position";
    PharynxWidth:"Throat width","%",80.,120.,100.,"Transverse width of the lower airway above the larynx, relative to the MRI posture";
    OralWidth:"Mouth cavity width","%",80.,120.,100.,"Transverse width inside the mouth, tapering to the original lip opening";
    NasalWidth:"Nasal passage width","%",80.,120.,100.,"Transverse scaling of the two nasal branches. The sinuses, velum and nose pinch are independent";

    // A microphone control. It has no effect on the simulated breath or anatomy.
    WallSound:"Wall radiation","%",0.,100.,0.,"Moving 3D. Include pressure radiated by the vibrating cheek and throat lining in the microphone";

    // Appended to preserve the indices of every older control and gesture.
    TrillSite:"Trill site","",0.,2.,0.,"Moving 3D only. 0 off, 1 lip margins, 2 tongue tip at the alveolar ridge";
    TrillGap:"Resting gap","mm",-1.,12.,0.2,"Separation of the two surfaces without air pressure. A negative target preloads contact";
    TrillStiffness:"Local stiffness","%",40.,250.,80.,"Restoring stiffness at the soft constriction. A stiffer edge usually vibrates faster";
    TrillMass:"Moving mass","%",60.,200.,100.,"Effective mass of each edge relative to this site’s reference";
    TrillDamping:"Damping","%",2.,80.,6.,"Mechanical loss as a percentage of critical damping for one edge. A higher value can stop the flutter";
    BodyLoad:"TA load share","%",0.,100.,0.,"Experimental. Share of active thyroarytenoid tension carried along the vibrating body with three cover points. The same muscle still pulls on the cartilage";
    FoldTaper:"Fold convergence","°",-18.,18.,0.,"Angle between resting fold faces at the center. Positive narrows the upper edge. Negative narrows the lower edge. With three cover points, thickness changes how far the edges move";
    CoverFlow:"Fold air exchange","%",0.,100.,0.,"Experimental in Moving 3D with three cover points. Gauge pressures load the open fold surfaces and their motion displaces air into the spaces above and below";
    LipJet:"Moving lip jet","%",0.,100.,0.,"Use flow through the vibrating slit and its hydraulic diameter for the lip jet. Zero retains the broad outlet estimate. Only active for a lip trill with oral turbulence enabled.";
    IncisorJet:"Lip and incisor sound","%",0.,100.,0.,"Moving 3D. Let the exiting jet radiate from an exposed lower lip below the upper incisors. Requires oral turbulence.";
    WallLocality:"Local wall motion","%",0.,100.,0.,"Moving 3D. At 0% the airway lining responds to a single average pressure. At 100% eight regions respond to pressure on their own MRI surfaces. The total mobile area stays the same.";
    JetWake:"Downstream jet","%",0.,100.,0.,"Experimental in Moving 3D. Move some aspiration from the fold opening to a fluctuating force just above it. The flow, slit and first airway section determine its strength and time scale.";
    MuscleReach:"Muscle articulation range","%",0.,100.,0.,"Enable full physiological tongue force/tether compliance, pharyngeal constrictor and hyoid airway coupling, and tract-length excursion from a single resting posture.";
    TractMode1:"MRI posture mode 1","%",-100.,100.,0.,"First continuous vocal-tract eigenmode of the 22 MRI postures (front-back pharyngeal/oral tilt). Zero retains the unmorphed Scan geometry.";
    TractMode2:"MRI posture mode 2","%",-100.,100.,0.,"Second continuous vocal-tract eigenmode of the 22 MRI postures (palatal/pharyngeal arch).";
    TractMode3:"MRI posture mode 3","%",-100.,100.,0.,"Third continuous vocal-tract eigenmode of the 22 MRI postures (mid-tract / alveolar-velar shaping).";
    TractMode4:"MRI posture mode 4","%",-100.,100.,0.,"Fourth continuous vocal-tract eigenmode of the 22 MRI postures (anterior/rhotic cavity shaping).";
    TractMode5:"MRI posture mode 5","%",-100.,100.,0.,"Fifth continuous vocal-tract eigenmode of the 22 MRI postures (fine palatal/oral formant focus).";
    TractMode6:"MRI posture mode 6","%",-100.,100.,0.,"Sixth continuous vocal-tract eigenmode of the 22 MRI postures (fine pharyngeal/oral brilliance).";
    TractScale:"Vocal tract length scale","%",75.,115.,100.,"Uniformly scales the 3D vocal-tract length (100% = raw MRI subject length, ~85% = standard 17.2 cm adult male tract).";
    ContactDamping:"Fold contact damping","%",0.,200.,0.,"Viscoelastic mucosal damping during three-cover vocal-fold collision (0% = purely elastic, 100% = critically damped tissue contact).";
    ArticSpeed:"Articulator speed","%",100.,250.,100.,"Scale articulator release speed and vocal-tract area-change rate (100% = legacy slow rate, 180% = crisp human stop release).";
    TractDamping:"Tract acoustic damping","%",0.,200.,0.,"Kirchhoff viscous-thermal boundary-layer and soft mucosal damping plus baffled-piston lip diffraction in Moving 3D (0% = legacy low damping).";
    FoldDamping:"Fold cover damping","%",0.,200.,0.,"Viscoelastic mucosal damping and softer cover collision in the three-cover vocal folds (0% = legacy under-damped inferior cover).";
    JetClarity:"Consonant jet clarity","%",0.,200.,0.,"Physically grounded high-pass and 2.5-6 kHz eddy bandwidth for oral stop-burst and fricative turbulence (0% = legacy 160-2900 Hz channel jet).";
    ReturnPhase:"Glottal return phase","us",0.,200.,0.,"Fant LF mucosal-cover closure return-phase time constant T_a in microseconds (0 = instantaneous legacy shutoff; 45-85 us = natural human modal voice without softening oral fricatives).";
    GlottalChink:"Posterior glottal chink","%",0.,100.,0.,"Cartilaginous posterior glottal chink bypass opening (0% = legacy sealed closure, 15-45% = natural breathy female/conversational aspiration, 60-100% = whisper bypass).";
}
pub const N: usize = SPECS.len();

#[derive(Clone, Debug)]
pub struct Controls([f64; N]);
impl Default for Controls {
    fn default() -> Self {
        Self(std::array::from_fn(|i| SPECS[i].default))
    }
}
impl std::ops::Index<Key> for Controls {
    type Output = f64;
    fn index(&self, k: Key) -> &f64 {
        &self.0[k as usize]
    }
}
impl Controls {
    pub fn set(&mut self, key: Key, x: f64) {
        self.set_index(key as usize, x);
    }
    pub fn set_index(&mut self, i: usize, x: f64) {
        if let Some(s) = SPECS.get(i)
            && x.is_finite()
        {
            let v = x.clamp(s.min, s.max);
            self.0[i] = if s.unit.is_empty() { v.round() } else { v };
        }
    }
    pub fn fraction(&self, k: Key) -> f64 {
        self[k] * 0.01
    }
    pub fn values(&self) -> &[f64; N] {
        &self.0
    }
    pub fn follow(&mut self, target: &Self, dt: f64) {
        use chimera::math::exp;
        let speed = target.fraction(Key::ArticSpeed).max(1.);
        let fast0 = 1. - exp(-dt / 0.018);
        let slow0 = 1. - exp(-dt / 0.036);
        let fast_a = 1. - exp(-(dt * speed) / 0.018);
        let slow_a = 1. - exp(-(dt * speed * speed) / 0.036);
        let lo_a = Key::TongueX as usize;
        let hi_a = Key::AlarLift as usize;
        let lo_m = Key::TractMode1 as usize;
        let hi_m = Key::TractMode6 as usize;
        for (i, x) in self.0.iter_mut().enumerate() {
            let r = target.0[i];
            let artic = (lo_a..=hi_a).contains(&i) || (lo_m..=hi_m).contains(&i);
            let (fast, slow) = if artic {
                (fast_a, slow_a)
            } else {
                (fast0, slow0)
            };
            *x += if SPECS[i].unit.is_empty() {
                1.
            } else if r > *x {
                fast
            } else {
                slow
            } * (r - *x);
        }
    }
}
