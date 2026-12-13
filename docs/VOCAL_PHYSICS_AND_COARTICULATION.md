# Vocal Physics, Coarticulation & Auto-Calibration Research Atlas

> **Target Architecture:** `vox` physical-modeling singing & speech synthesizer (48-section Kelly–Lochbaum waveguide + Liljencrants–Fant glottal source + velopharyngeal nasal branch + articulatory coarticulation engine).  
> **Purpose:** Consolidate the quantitative acoustic-phonetic equations required to cross the uncanny valley from "formant synth" to human-indistinguishable singing and rap, paired with a reproducible **Synthesizer V Studio 2 (`.svp` v204)** capture & auto-calibration pipeline.

---

## 1. Locus Equations & V-to-V Coarticulation

Static phoneme concatenation fails because human articulators have mass, inertia, and overlapping motor plans. Two quantitative frameworks govern natural consonant–vowel (CV) and vowel–consonant–vowel (VCV) trajectories: **Locus Equations** and **V-to-V Coarticulation**.

### 1.1 Locus Equations (Lindblom 1963; Sussman, McCaffrey & Matthews 1991)

For a stop or nasal consonant $C$ followed by any vowel $V$, the second formant frequency at voicing onset ($F_{2,\text{onset}}$) is tightly predicted by a linear function of the vowel's mid-point second formant ($F_{2,\text{vowel}}$):

$$F_{2,\text{onset}} = k \cdot F_{2,\text{vowel}} + c$$

- **Slope $k \in [0, 1]$** measures the *degree of coarticulation*:
  - $k \to 1$: maximal tongue coarticulation (the tongue is free to anticipate the upcoming vowel during the consonant closure, as in bilabials where the lips—not the tongue—form the occlusion).
  - $k \to 0$: maximal articulatory resistance (the tongue body/blade is locked to a rigid place of articulation, as in alveolars).
- **Intercept $c$ (Hz)** anchors the place-of-articulation locus. The invariant *virtual locus* $F_{2,\text{locus}}$ is the fixed point where $F_{2,\text{onset}} = F_{2,\text{vowel}}$, i.e. $F_{2,\text{locus}} = \frac{c}{1 - k}$.

| Place of Articulation | Consonants | Slope $k$ (mean $\pm$ SD) | Intercept $c$ (Hz) | Virtual Locus $c/(1-k)$ | Typical $R^2$ | Articulatory Mechanism |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Bilabial** | `/b, p, m/` | `0.83 ± 0.06` | `260 – 340` | `~1750 Hz` (lip-lowered) | `0.93 – 0.98` | Tongue body anticipates vowel freely; lip closure depresses all formants briefly at release. |
| **Alveolar** | `/d, t, n/` | `0.41 ± 0.07` | `1060 – 1220` | `~1850 – 1950 Hz` | `0.86 – 0.94` | Tongue tip/blade tightly constrained at alveolar ridge; strong resistance to vowel pull. |
| **Velar (front vowel context)** | `/g, k/` before `/i, ɪ, e, ε, æ/` | `0.78 ± 0.10` | `350 – 620` | `~2200 – 2500 Hz` | `0.88 – 0.95` | Palatalized dorsal contact shifts forward with front tongue body. |
| **Velar (back vowel context)** | `/g, k/` before `/u, ʊ, o, ɔ, ɑ/` | `0.48 ± 0.09` | `680 – 860` | `~1350 – 1550 Hz` | `0.82 – 0.92` | Retracted velar/uvular contact; classic velar "pinch" where $F_2$ and $F_3$ converge at release. |

*Transition dynamics:* From release ($t = 0$) into the vowel nucleus, formants follow a critically damped or exponential relaxation with place-dependent time constants:

$$F_n(t) = F_{n,\text{vowel}} + \bigl(F_{n,\text{onset}} - F_{n,\text{vowel}}\bigr)\, e^{-t / \tau_n}$$

- Stop transitions: $\tau_1 \approx 18\text{–}30\text{ ms}$, $\tau_2 \approx 22\text{–}40\text{ ms}$ (faster for bilabials, slower for velars).
- Glide/liquid transitions (`/w, j, l, r/`): $\tau_2 \approx 45\text{–}85\text{ ms}$ with smoother sigmoid envelopes.

### 1.2 Öhman (1966) V-to-V Coarticulation Model

In a $V_1 C V_2$ sequence (e.g., `/apa/`, `/ata/`, `/aka/`), the vocal tract does **not** return to a neutral schwa between syllables. Instead, Öhman (1966) showed that the consonant constriction is superimposed onto an underlying, continuous diphthongal vowel-to-vowel trajectory $A_V(x, t)$:

$$A(x, t) = A_V(x, t) + w_C(t) \cdot k_C(x) \cdot \bigl[A_C(x) - A_V(x, t)\bigr]$$

where:
- $A_V(x, t) = (1 - \alpha(t)) A_{V_1}(x) + \alpha(t) A_{V_2}(x)$ is the smooth trans-consonantal vowel transition ($\alpha(t)$ spans $100\text{–}180\text{ ms}$ across the consonant).
- $A_C(x)$ is the target consonant constriction profile along tract coordinate $x \in [0, L]$.
- $w_C(t) \in [0, 1]$ is the consonant activation bell curve (closure + release).
- $k_C(x) \in [0, 1]$ is the **coarticulation resistance weighting** along the tract: $k_C(x) \approx 1$ at the primary constrictor (lips for `/p/`, alveolar ridge for `/t/`, velum for `/k/`) and $k_C(x) \to 0$ elsewhere, allowing the unconstrained regions of the tract to continuously morph from $V_1$ to $V_2$ during closure.

### 1.3 Anticipatory Lip-Rounding on Fricatives

Lip protrusion for rounded vowels (`/u, ʊ, o, ɔ/`) begins **$80\text{–}150\text{ ms}$ prior to vowel onset**, directly altering the front cavity resonant frequency of preceding fricatives (`/s, z, ʃ, ʒ, f/`):

- **Alveolar `/s/`:** Unrounded (`/si, sa/`) spectral centroid lies at **$5.5\text{–}7.5\text{ kHz}$** (primary pole $\sim 6.5\text{ kHz}$). Before `/u/` (`/su/`), lip rounding lengthens the sub-lingual/labial front cavity by $\sim 0.8\text{–}1.2\text{ cm}$, shifting the spectral centroid downward by **$450\text{–}900\text{ Hz}$** and boosting a secondary resonance near $3.5\text{–}4.5\text{ kHz}$.
- **Postalveolar `/ʃ/`:** Centroid shifts from $\sim 3.4\text{ kHz}$ (`/ʃi/`) down to $\sim 2.6\text{–}2.9\text{ kHz}$ (`/ʃu/`).
- **Synthesis rule:** Apply a lookahead lip-rounding state $r_{\text{lip}}(t)$ with $110\text{ ms}$ anticipation window that scales the fricative bandpass pole frequency by $(1 - 0.14 \, r_{\text{lip}}(t))$ and adds $+0.6\text{ cm}$ effective lip-tube extension.

### 1.4 Duration-Dependent Vowel Undershoot (Lindblom 1963)

In fast melismas or rapid rap delivery ($d < 120\text{ ms}$), articulators cannot reach extreme vowel targets before reversing toward the next consonant:

$$F_{n,\text{peak}}(d) = F_{n,\text{target}} + \bigl(F_{n,\text{context}} - F_{n,\text{target}}\bigr)\, e^{-d / \tau_{\text{undershoot}}}$$

with $\tau_{\text{undershoot}} \approx 45\text{–}70\text{ ms}$. Modeling this prevents rapid singing/rap passages from sounding robotic or "over-articulated."

---

## 2. Consonant-Induced Breathiness & Glottal Abduction

One of the strongest perceptual cues distinguishing a real human voice from a synthetic one is **laryngeal–supralaryngeal coupling** around voiceless consonants and phrase boundaries.

### 2.1 Glottal Abduction & Post-Release Breathiness Transient (Löfqvist & McGowan 1992; Hanson & Stevens 2002)

To sustain high transglottal airflow during voiceless stops (`/p, t, k/`) and voiceless fricatives (`/s, ʃ, f, h/`), the posterior cricoarytenoid (PCA) muscles abduct the vocal folds wide open. Because laryngeal adduction has mechanical inertia, **the vocal folds are still closing for $35\text{–}65\text{ ms}$ after acoustic voicing resumes** in the following vowel:

| Acoustic Correlate | Immediately Post-Release ($t = 0\text{–}15\text{ ms}$) | Steady-State Modal Vowel ($t > 100\text{ ms}$) | Decay Time Constant $\tau_{\text{abduct}}$ |
| :--- | :---: | :---: | :---: |
| **$H_1^* - H_2^*$ (spectral tilt)** | `+4.0 to +9.0 dB` above baseline | `0.0 dB` (relative baseline) | `25 – 45 ms` |
| **LF $R_d$ parameter** | $R_{d,\text{base}} + (0.6 \text{ to } 1.4)$ | $R_{d,\text{base}} \approx 0.9\text{–}1.2$ | `25 – 45 ms` |
| **First formant bandwidth $B_1$** | $+40 \text{ to } +120\text{ Hz}$ (tracheal coupling) | `50 – 80 Hz` | `30 – 50 ms` |
| **Aspiration noise (2–6 kHz)** | $+8 \text{ to } +16\text{ dB}$ | Baseline chink noise | `20 – 40 ms` |

$$R_d(t) = R_{d,\text{base}} + \Delta R_{d,\text{abduct}} \cdot e^{-t / \tau_{\text{abduct}}}, \qquad B_1(t) = B_{1,\text{base}} + \Delta B_1 \cdot e^{-t / \tau_{\text{abduct}}}$$

### 2.2 Voice Onset Time (VOT) by Place of Articulation

| Stop Class | Bilabial | Alveolar | Velar | Acoustic Structure |
| :--- | :---: | :---: | :---: | :--- |
| **Voiceless Aspirated** (stressed onset) | `/p/`: `45 – 65 ms` | `/t/`: `60 – 85 ms` | `/k/`: `70 – 95 ms` | Transient burst (`5–12 ms`) + vocal-tract-filtered aspiration (`F2–F5`) before voicing onset. |
| **Voiced** (English initial) | `/b/`: `0 – 15 ms` | `/d/`: `5 – 20 ms` | `/g/`: `15 – 30 ms` | Short burst + rapid modal voicing onset (or `-80 to -30 ms` low-frequency murmur prevoicing). |

### 2.3 Glottal-Synchronous Aspiration Modulation (Klatt & Klatt 1990; Hanson & Stevens 2002)

Turbulent aspiration noise generated at the glottal chink is **not** stationary white/pink noise. Because glottal volume velocity peaks during the open phase of each glottal cycle, the aspiration noise amplitude is modulated at $F_0$:

$$n_{\text{asp}}(t) = \bigl[0.35 + 0.65 \cdot u_{\text{norm}}(t)\bigr] \cdot \mathcal{H}_{\text{bp}}\bigl(w(t)\bigr)$$

where $u_{\text{norm}}(t) \in [0, 1]$ is the normalized glottal open-phase envelope and $\mathcal{H}_{\text{bp}}$ is a bandpass filter ($1.2\text{–}6.5\text{ kHz}$) injected into the vocal tract waveguide at the glottis (so it inherits the vowel's $F_2\text{–}F_5$ resonances).

### 2.4 Phrase-Final Creak, Breathy Release & Voice Quality Space (Gobl & Ní Chasaide 2003)

In the final $150\text{–}300\text{ ms}$ of a sung or spoken phrase, subglottal pressure $P_s$ decays, triggering one of two human termination gestures:
1. **Breathy / Aspirated Fade (ballad, intimate pop):** Vocal folds abduct early while $P_s$ drops; $R_d$ ramps from `1.0 → 2.4`, `voicing` drops `1.0 → 0.25`, and high-frequency aspiration lingers for $80\text{–}180\text{ ms}$ after periodicity stops.
2. **Phrase-Final Creak / Vocal Fry (speech, R&B, rap):** Vocal folds remain adducted with slack longitudinal tension under low $P_s$; $F_0$ drops abruptly, jitter rises from `0.3% → 4–8%`, period-doubling (diplophonia) appears, and $R_d$ drops toward `0.3–0.5` with long closed-phase silence between sparse pulses.

---

## 3. Micro-Prosody, Intrinsic Vowel $F_0$/Duration & Singing Gestures

### 3.1 Intrinsic Vowel $F_0$ ($IF_0$) & Intrinsic Duration (House & Fairbanks 1953; Lehiste 1970; Whalen & Levitt 1995)

Even when a singer intends a constant pitch, biomechanical tongue-hyoid-larynx pull systematically raises $F_0$ on high vowels and lowers it on low vowels, while jaw excursion distance lengthens open vowels:

| Vowel | IPA | Intrinsic $F_0$ Offset ($\Delta$ cents) | Intrinsic Duration Scale | Biomechanical Cause |
| :--- | :---: | :---: | :---: | :--- |
| High front | `/i/` (`ee`) | `+15 to +22 cents` | `0.85×` | Genioglossus pulls hyoid/thyroid cartilage upward, increasing vocal fold longitudinal tension. |
| High back | `/u/` (`oo`) | `+14 to +20 cents` | `0.88×` | Similar high tongue dorsum elevation. |
| Mid | `/e, o, ε/` | `0 to +6 cents` | `1.00×` | Neutral hyoid position. |
| Low | `/ɑ, æ/` (`ah, ae`) | `-10 to -15 cents` | `1.18×` | Hyoglossus/jaw depression relaxes cricothyroid tilt; larger mandible travel adds `20–45 ms`. |

### 3.2 Consonant-Induced $F_0$ Perturbation (CF0)

Immediately following stop release, $F_0$ exhibits a short-lived micro-prosodic perturbation decaying over $40\text{–}100\text{ ms}$:
- **After voiceless stops (`/p, t, k/`):** $+15\text{ to }+35\text{ cents}$ onset pitch lift (cricothyroid stiffening used to inhibit voicing during closure).
- **After voiced stops (`/b, d, g/`):** $-10\text{ to }-25\text{ cents}$ onset pitch dip (larynx lowering to enlarge supraglottal volume and sustain transglottal airflow during closure).

### 3.3 Singing $F_0$ Gesture Primitives (Sundberg 1987; Prame 1994; Saitou et al. 2005)

Saitou et al. (2005) decomposed natural singing $F_0$ contours (in cents) into four additive control components:

$$\Delta F_0(t) = \Delta F_{0,\text{step}}(t) + \Delta F_{0,\text{prep}}(t) + \Delta F_{0,\text{over}}(t) + \Delta F_{0,\text{vib}}(t) + \Delta F_{0,\text{fine}}(t)$$

1. **Preparation Scoop ($\Delta F_{0,\text{prep}}$):** Immediately before an ascending leap ($\ge 3$ semitones), pitch dips $-15\text{ to }-45\text{ cents}$ over $40\text{–}80\text{ ms}$ prior to the transition.
2. **Leap Overshoot ($\Delta F_{0,\text{over}}$):** Following an ascending interval $\Delta p$, pitch overshoots the target by $+15\text{ to }+50\text{ cents}$, peaking $40\text{–}80\text{ ms}$ post-onset and settling via an underdamped 2nd-order filter ($\zeta \approx 0.45\text{–}0.65$, $\tau \approx 70\text{–}120\text{ ms}$).
3. **Delayed Vibrato ($\Delta F_{0,\text{vib}}$, Prame 1994):**
   - **Onset delay:** $180\text{–}350\text{ ms}$ of straight tone on sustained notes (longer in pop/R&B, shorter in classical opera).
   - **Envelope ramp:** Smooth raised-cosine ramp over $250\text{–}450\text{ ms}$.
   - **Rate:** $5.2\text{–}6.4\text{ Hz}$ (typically accelerating by $+5\text{–}12\%$ during the final $300\text{ ms}$ of a long note).
   - **Extent:** $\pm 30\text{–}55\text{ cents}$ (pop/ballad) to $\pm 60\text{–}95\text{ cents}$ (classical/belt), coupled with $1.0\text{–}3.0\text{ dB}$ AM and subtle $F_1/F_2$ formant-breathing modulation as harmonics sweep across formant slopes.
4. **Fine Fluctuation ($\Delta F_{0,\text{fine}}$):** Band-limited $1/f$ pink noise ($\pm 5\text{–}12\text{ cents}$, cutoff $\sim 8\text{ Hz}$) preventing static "MIDI lock."

---

## 4. Vocal Tract Area Functions & Glottal Source Physics

### 4.1 48-Section Kelly–Lochbaum Waveguide (Kelly & Lochbaum 1962; Story 2008)

Discretizing the vocal tract of length $L$ into $N = 48$ equal-length cylindrical sections of length $\Delta x = L / N$:
- Adult male ($L \approx 17.5\text{ cm}$): $\Delta x \approx 3.65\text{ mm}$, round-trip propagation speed $c \approx 35{,}000\text{ cm/s}$ (warm humid air at $37^\circ\text{C}$), natural waveguide sample rate $f_{\text{wg}} = c / (2 \Delta x) \approx 48.0\text{ kHz}$!
- Adult female ($L \approx 14.5\text{ cm}$): $\Delta x \approx 3.02\text{ mm}$ (scaled cleanly via fractional delay or variable waveguide resampling).

At each junction $k \in \{1, \dots, N-1\}$ between cross-sectional areas $A_k$ and $A_{k+1}$, the pressure/flow reflection coefficient is:

$$r_k = \frac{A_k - A_{k+1}}{A_k + A_{k+1}} \in (-1, 1)$$

**Story (2008) MRI Vocal Tract Modes:** Rather than hand-tuning 48 independent radii, any vowel tract shape is spanned compactly by a speaker's neutral diameter function $d_0(x)$ plus two empirical orthogonal modes $\phi_1(x)$ (front–back / tongue advancement) and $\phi_2(x)$ (jaw–lip / constriction height):

$$A(x) = \frac{\pi}{4}\Bigl[\max\bigl(d_{\min},\; d_0(x) + q_1 \phi_1(x) + q_2 \phi_2(x)\bigr)\Bigr]^2$$

**Estimating Vocal Tract Length from Measured Formants:** For higher formants ($n \in \{3, 4, 5\}$) that are least perturbed by vowel articulation, the uniform quarter-wavelength relation yields a robust VTL estimate:

$$L \approx \operatorname{median}_{n \in \{3,4,5\}} \left(\frac{(2n - 1)\, c}{4 F_n}\right), \qquad c = 35{,}000\text{ cm/s}$$

### 4.2 Velopharyngeal Nasal Side-Branch Port

Opening the velopharyngeal port at section $k_{\text{vp}} \approx 25$ ($\sim 52\%$ from glottis toward lips) couples a 3-way Kelly–Lochbaum scattering junction to a fixed nasal tract ($L_{\text{nasal}} \approx 12.5\text{ cm}$, 32–34 sections):

- **Nasal murmur pole ($F_{N1}$):** Low-frequency resonance at $250\text{–}300\text{ Hz}$ with wide bandwidth ($100\text{–}150\text{ Hz}$) due to soft nasal mucosa damping.
- **Oral-cavity antiformants (zeros):** During nasal consonants (`/m, n, ŋ/`), the closed oral branch acts as a shunting quarter-wave resonator that traps acoustic energy at:
  - Bilabial `/m/` (longest oral cavity behind lips): zero at **$900\text{–}1200\text{ Hz}$**.
  - Alveolar `/n/` (medium cavity behind alveolar ridge): zero at **$1500\text{–}2000\text{ Hz}$**.
  - Velar `/ŋ/` (shortest cavity): zero at **$2800\text{–}3500\text{ Hz}$**.

### 4.3 Liljencrants–Fant (LF) Glottal Source & Fant (1995) $R_d$ Parameterization

The LF model defines the glottal flow derivative $E(t) = \frac{dU_g}{dt}$ over one period $T_0 = 1/F_0$ in two phases:
1. **Open phase** ($0 \le t \le t_e$): $E(t) = E_0 e^{\alpha t} \sin(\omega_g t)$, peaking negatively at $-E_e$ at excitation instant $t_e$.
2. **Return phase** ($t_e < t \le T_0$): $E(t) = -\frac{E_e}{\varepsilon t_a}\left[e^{-\varepsilon(t - t_e)} - e^{-\varepsilon(T_0 - t_e)}\right]$, where $t_a$ controls the abruptness of vocal fold closure and hence high-frequency spectral tilt ($F_a = \frac{1}{2\pi t_a}$).

Fant (1995) collapsed the 3 shape parameters $(R_a, R_k, R_g)$ onto a single physiologically meaningful waveshape parameter $R_d \in [0.3, 2.7]$ (controlled inversely by SynthV's `tension` lane):

$$R_a = \frac{-1 + 4.8\, R_d}{100}, \qquad R_k = \frac{22.4 + 11.8\, R_d}{100}, \qquad R_g = \frac{R_k \cdot (0.5 + 1.2\, R_k)}{4 \cdot (0.11\, R_d - R_a \cdot (0.5 + 1.2\, R_k))}$$

And the direct measurable acoustic mapping from formant-corrected $H_1^* - H_2^*$ (dB) to $R_d$:

$$H_1^* - H_2^* \approx -7.6 + 11.1\, R_d \quad (\text{dB}) \quad \Longleftrightarrow \quad R_d \approx \operatorname{clip}\!\left(\frac{(H_1^* - H_2^*) + 7.6}{11.1},\; 0.3,\; 2.7\right)$$

| Voice Quality / SynthV `tension` | $R_d$ | $H_1^* - H_2^*$ (dB) | $F_a / F_0$ | Timbral Character |
| :--- | :---: | :---: | :---: | :--- |
| Pressed / Belted (`tension = +1.0`) | `0.35 – 0.55` | `-3.7 to -1.5 dB` | `10 – 25` | Bright, brassy, rich upper harmonics |
| Modal Singing (`tension = 0.0`) | `0.90 – 1.15` | `+2.4 to +5.2 dB` | `3.5 – 5.0` | Balanced, warm, natural |
| Relaxed / Falsetto / Breathy (`tension = -1.0`) | `1.80 – 2.50` | `+12.4 to +20.1 dB` | `1.2 – 2.0` | Soft, fluty, steep spectral roll-off |

### 4.4 Singer's Formant Cluster (Sundberg 1974)

Lowering the larynx while narrowing the epilaryngeal tube (length $\sim 2.5\text{–}3.0\text{ cm}$, cross-sectional area $A_{\text{epi}} \approx 0.4\text{–}0.6\text{ cm}^2$) relative to the widened lower pharynx ($A_{\text{pharynx}} / A_{\text{epi}} \ge 6$) acoustically decouples the epilarynx as a quarter-wave resonator near **$2.8\text{–}3.2\text{ kHz}$**. This pulls $F_3, F_4,$ and $F_5$ into a tight cluster, generating a **$+10\text{ to }+15\text{ dB}$ spectral peak** where orchestral masking energy is lowest—allowing unamplified projection without excess vocal fold collision.

### 4.5 Soprano High-Pitch Formant Tuning ($F_0 > F_1$)

When $F_0$ rises above a vowel's nominal first formant $F_1$ (e.g., `/i/` with $F_1 \approx 310\text{ Hz}$ or `/u/` with $F_1 \approx 370\text{ Hz}$ sung above $E_4\text{–}C_5$), the fundamental loses formant support and drops by $10\text{–}15\text{ dB}$. Real sopranos automatically widen jaw opening (`mouthOpening`) to track $F_1$ just above $F_0$:

$$F_{1,\text{tuned}} = \max\!\bigl(F_{1,\text{nominal}},\; \min(1150\text{ Hz},\; 1.05\, F_0 + 40\text{ Hz})\bigr)$$

This explains why high-register `/i/` and `/u/` naturally migrate acoustically toward `/a/` above `G5`.

---

## 5. Synthesizer V Studio 2 Capture & Auto-Calibration Guide

We provide a turnkey **4-project `.svp` v204 capture kit** and automated Python DSP calibrator so you can extract a calibrated `voice_profile.json` and Rust `VoiceSpec` from **any** Synthesizer V Studio 2 voicebank (or real recorded singer) in minutes.

### Step 1: Generate (or Inspect) the `.svp` Capture Kit

The generator script [synthv2_capture_kit.py](file:///Users/xmacbookm5/Projects/vox/tools/synthv2_capture_kit.py) builds 4 valid SynthV Studio 2 (`version: 204`, 120 BPM, dry mixer with all FX disabled) projects plus a synchronized [capture_manifest.json](file:///Users/xmacbookm5/Projects/vox/ref/capture_kit/capture_manifest.json) in `ref/capture_kit/`:

```bash
python3 tools/synthv2_capture_kit.py
```

| Project File | Contents | What It Calibrates |
| :--- | :--- | :--- |
| `01_vowels_and_pitch_grid.svp` | 8 English vowels (`ah, eh, ee, oh, oo, ae, er, uh`) × 5 pitches (`C3, G3, C4, G4, C5`), 1.0s sustain + 0.5s gap | Vowel `F1–F5` table, VTL (cm), Singer's Formant, soprano `F0 > F1` tuning, baseline `Rd` / `H1−H2` |
| `02_cv_vcv_coarticulation_matrix.svp` | 24 CVs (`pa..ya`) + 5 VCVs (`apa, ata, aka, asa, ama`) at `C4` | Bilabial/alveolar/velar **locus equations** ($k, c$), VOT, fricative lip-rounding (`sa/si/su`), `0–65 ms` post-voiceless breathiness decay |
| `03_all_9_parameter_sweeps.svp` | 3.0s sweeps on `/a/` and `/i/` across all **9 SynthV 2 lanes** (`loudness`, `tension`, `breathiness`, `voicing`, `gender`, `toneShift`, `mouthOpening`, `vibratoEnv`, `pitchDelta`) | Exact physical sensitivity curves for every SynthV 2 automation lane |
| `04_singing_and_rap_phrases.svp` | Legato leaps, melisma run, breathy endings, whisper-to-belt crescendo, rhythmic rap plosives | Preparation scoop, leap overshoot, vibrato rate/depth/onset, vowel undershoot, phrase-final release |

### Step 2: Export Dry WAVs in Synthesizer V Studio 2

1. Open each `.svp` file in **Synthesizer V Studio 2**.
2. Assign your target voicebank (e.g., *SOLARIA II*, *Natalie 2*, *Liam*, *Mai 2*, *Mo Xu*) in the Voice panel.
3. Confirm the track mixer is dry (**Room, EQ, Compressor, Reverb** are pre-disabled in the `.svp`, and `bypassEffects: true` is set in `renderConfig`).
4. Open **Render** (`⌘R` / *File → Render*) and export **48 kHz, 24-bit, Mono** WAVs into a folder (e.g., `ref/captures/my_voice/`), keeping the project base filenames:
   - `01_vowels_and_pitch_grid.wav`
   - `02_cv_vcv_coarticulation_matrix.wav`
   - `03_all_9_parameter_sweeps.wav`
   - `04_singing_and_rap_phrases.wav`

### Step 3: Run the Automated Voice Calibrator

Run [calibrate_vox.py](file:///Users/xmacbookm5/Projects/vox/tools/calibrate_vox.py) using `uv` (automatically provisions `numpy` + `scipy`):

```bash
# Mode A: Calibrate from a folder of exported capture WAVs + capture_manifest.json
uv run --with numpy --with scipy python3 tools/calibrate_vox.py \
  --input ref/captures/my_voice/ \
  --manifest ref/capture_kit/capture_manifest.json \
  --voice-name "solaria_ii" \
  --out ref/captures/my_voice/voice_profile.json \
  --rust-out ref/captures/my_voice/voice_spec.rs

# Mode B: Calibrate from a single exported WAV + capture_manifest.json
uv run --with numpy --with scipy python3 tools/calibrate_vox.py \
  --input ref/captures/my_voice/01_vowels_and_pitch_grid.wav \
  --manifest ref/capture_kit/capture_manifest.json \
  --voice-name "solaria_ii" \
  --out ref/captures/my_voice/voice_profile.json

# Mode C: Run against the bundled analytical benchmark WAVs
uv run --with numpy --with scipy python3 tools/calibrate_vox.py \
  --input ref/benchmarks/wavs/ \
  --voice-name "benchmark_female_c4" \
  --out ref/benchmarks/voice_profile.json \
  --rust-out ref/benchmarks/voice_spec.rs
```

The calibrator emits:
1. **`voice_profile.json`**: Measured `F1–F5` per vowel, estimated VTL (`cm`), baseline `H1−H2` and LF `Rd`, `0–65 ms` post-voiceless breathiness decay ($\Delta R_d, \tau_{\text{ms}}$), bilabial/alveolar/velar locus equation slopes & intercepts, vibrato rate/depth/onset, and parameter sweep slopes.
2. **`voice_spec.rs`**: A copy-pasteable Rust `VoiceSpec` snippet ready for `vox`.

---

## 6. Key References

1. Fant, G. (1960). *Acoustic Theory of Speech Production*. Mouton, The Hague.
2. Fant, G., Liljencrants, J., & Lin, Q. (1985). A four-parameter model of glottal flow. *STL-QPSR*, 26(4), 1–13.
3. Fant, G. (1995). The LF-model revisited. Transformations and frequency domain analysis. *STL-QPSR*, 36(2–3), 119–156.
4. Gobl, C., & Ní Chasaide, A. (2003). The role of voice quality in communicating emotion, mood and attitude. *Speech Communication*, 40(1–2), 189–212.
5. Hanson, H. M., & Stevens, K. N. (2002). A quasiarticulatory approach to controlling acoustic source parameters in a Klatt-type formant synthesizer using HLsyn. *JASA*, 112(3), 1158–1182.
6. House, A. S., & Fairbanks, G. (1953). The influence of consonant environment upon the secondary acoustical characteristics of vowels. *JASA*, 25(1), 105–113.
7. Kelly, J. L., & Lochbaum, C. C. (1962). Speech synthesis. *Proc. 4th ICA*, Paper G42, 1–4.
8. Klatt, D. H., & Klatt, L. C. (1990). Analysis, synthesis, and perception of voice quality variations among female and male talkers. *JASA*, 87(2), 820–857.
9. Lehiste, I. (1970). *Suprasegmentals*. MIT Press.
10. Lindblom, B. (1963). Spectrographic study of vowel reduction. *JASA*, 35(11), 1773–1781.
11. Löfqvist, A., & McGowan, R. S. (1992). Influence of consonantal environment on voice source aerodynamics. *Journal of Phonetics*, 20(1), 93–110.
12. Öhman, S. E. G. (1966). Coarticulation in VCV utterances: Spectrographic measurements. *JASA*, 39(1), 151–168.
13. Prame, E. (1994). Measurements of the vibrato rate of ten singers. *JASA*, 96(4), 1979–1984.
14. Saitou, T., Unoki, M., & Akagi, M. (2005). Development of an F0 control model based on F0 dynamic characteristics for singing-voice synthesis. *Speech Communication*, 46(3–4), 405–417.
15. Story, B. H. (2008). Comparison of magnetic resonance imaging-based vocal tract area functions obtained from the same speaker in 1994 and 2002. *JASA*, 123(1), 327–335.
16. Sundberg, J. (1974). Articulatory interpretation of the "singing formant." *JASA*, 55(4), 838–844.
17. Sundberg, J. (1987). *The Science of the Singing Voice*. Northern Illinois University Press.
18. Sussman, H. M., McCaffrey, H. A., & Matthews, S. A. (1991). An investigation of locus equations as a source of relational invariance for stop place categorization. *JASA*, 90(3), 1309–1325.
19. Whalen, D. H., & Levitt, A. G. (1995). The universality of intrinsic F0 of vowels. *Journal of Phonetics*, 23(3), 349–366.
