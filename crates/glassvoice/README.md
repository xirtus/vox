# Glassvoice and Chimera

The simulated body behind `vox-body` is other people's fine work, and we are glad to build on it:

- **[Glassvoice](https://github.com/nicholaslocascio/glassvoice)** by Nicholas LoCascio: lungs, layered vocal folds, and a moving 3D throat, tongue, jaw and lips (`biomechanics`). MIT.
- **Chimera** by Jameson Hodge: turns syllables and notes into movements of the mouth and throat (`chimera`). MIT.
- **[Dresden Vocal Tract Dataset](https://doi.org/10.6084/m9.figshare.11897187.v1)** by Birkholz and colleagues (2020): MRI scans of a woman and a man holding 22 sounds each, the shapes in `biomechanics/data`. CC0.

Taken from Glassvoice at commit `a65257e`. The license is in [`LICENSE`](LICENSE).

## What we changed

Marked `Vox:` in the source.

- Sung notes follow their pitch: a correction learns how far the folds are off and closes the gap, where high notes were up to 135 cents flat.
- A take can be rehearsed: it records the pitch asked for and heard, and the next take can start from the stretch of the folds that was learned.
- A breath between two lines draws in up to 15 cmH2O, not 6, so half a second fills the lungs with half a litre or more.
- The pitch drifts by a few cents, as people's does, and one seed always gives the same take.
- More of the body's settings (throat length, breath through the folds, speed of the tongue and others) reach a sung performance.
- The woman's lips close on *m*, *b* and *p* after open vowels.

## What we left out

The browser app, the tests and examples, and the trained network that drives the muscles from speech. The network learned from the Expresso and EARS recordings, which are licensed for non-commercial use.
