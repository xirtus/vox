//! Read-only snapshots at the control clock. A command can precede a
//! contraction. The force also depends on strain, speed and co-contraction.
//! Each record carries the index in the public control schema so the UI
//! need not assume the browser and native groupings are in the same order.
use crate::{
    Voice,
    controls::Key::{self, *},
    skeleton, velum,
};

pub(crate) const SIZE: usize = (37 + crate::lips::MUSCLES.len()) * 5;

impl Voice {
    pub(crate) fn motor_readout(&self, out: &mut [f32]) {
        let c = &self.filtered;
        let mut at = 0;
        let mut row = |key: Key, command: f64, activation: f64, force: f64, length: f64| {
            let values = [
                key as usize as f32,
                command as f32,
                (100. * activation) as f32,
                force as f32,
                length as f32,
            ];
            out[at..at + 5].copy_from_slice(&values);
            at += 5;
        };
        let active = |key: Key, drive: Key| if c[drive] > 0. { c.fraction(key) } else { 0. };
        let sent = |key: Key, drive: Key| {
            if self.controls[drive] > 0. {
                self.controls[key]
            } else {
                0.
            }
        };
        // Extrinsics pull at moving insertion sites. Intrinsics act as
        // distributed stresses in the solid and are reported in kPa.
        for (i, key) in [GGP, GGM, GGA, Stylo, Hyo].into_iter().enumerate() {
            row(
                key,
                sent(key, TongueDrive),
                active(key, TongueDrive),
                self.tongue.extrinsic[i],
                0.,
            );
        }
        for (i, key) in [IL, SL, Vert, Trans].into_iter().enumerate() {
            row(
                key,
                sent(key, TongueDrive),
                active(key, TongueDrive),
                self.tongue.stress[i] * 0.001,
                0.,
            );
        }
        for (i, key) in [Pucker, Orbicularis, Risorius, Aryepiglottic]
            .into_iter()
            .enumerate()
        {
            // This reduced joint uses relative force, not absolute newtons.
            row(
                key,
                sent(key, MouthDrive),
                active(key, MouthDrive),
                100. * self.mouth.active_force[i],
                0.,
            );
        }
        let lips = &self.mouth.lips;
        for (i, key) in crate::lips::MUSCLES.into_iter().enumerate() {
            row(
                key,
                sent(key, MouthDrive),
                active(key, MouthDrive),
                lips.forces[i],
                lips.lengths[i],
            );
        }
        let jaw = &self.mouth.skeleton;
        let paths = jaw.paths(self.tongue.origins);
        for (i, key) in skeleton::MUSCLES.into_iter().enumerate() {
            row(
                key,
                sent(key, JawDrive),
                active(key, JawDrive),
                jaw.tension[i],
                paths[i].length,
            );
        }
        let palate = &self.mouth.palate;
        for (i, key) in velum::MUSCLES.into_iter().enumerate() {
            row(
                key,
                sent(key, PalateDrive),
                palate.activation[i],
                palate.tension[i],
                0.,
            );
        }
        let joint = &self.folds.joints;
        let size = self.folds.scale;
        let lengths = joint.paths();
        for (i, key) in [CT, TA, LCA, IA, PCA].into_iter().enumerate() {
            row(
                key,
                sent(key, FoldDrive),
                joint.activation[i],
                joint.tension[i] * size * size,
                lengths[i].0 * size,
            );
        }
        // Generalized pressure before antagonist subtraction, in cm H2O.
        // A common path for both domes would hide independent motion.
        for (i, key) in [Diaphragm, ExternalIC, Abdominal, InternalIC]
            .into_iter()
            .enumerate()
        {
            row(
                key,
                100. * self.chest.excitation[i],
                self.chest.activation[i],
                self.chest.group_pressures[i],
                0.,
            );
        }
        debug_assert_eq!(at, SIZE);
    }
}
