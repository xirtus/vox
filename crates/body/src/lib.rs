//! Vox singing with a simulated body.
//!
//! [`moan_vox`] shapes a drawn glottal pulse with a one-dimensional tube. This crate
//! blows air from simulated lungs through vibrating vocal folds into a moving 3D throat
//! measured from MRI scans. The physics is Glassvoice (Nicholas LoCascio), which builds
//! on Chimera (Jameson Hodge); both are in `crates/glassvoice` under the MIT license.

pub mod cast;
pub mod health;
pub mod live;
pub mod morph;
pub mod mouth;
pub mod score;
pub mod sing;
pub mod stream;
