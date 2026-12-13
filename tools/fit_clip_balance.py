"""Fit bounded corrections per preset, using individual clips instead of a pooled spectrum."""
import argparse
import numpy as np

from fit_vox_precision import (VOCAL_RS, VOICE_META, parse_body_eq, render_voice_clips,
                               update_body_eq_in_src, body_eq_mag2, build_release, sv)
from recapture import RECAPTURE


def fit(data, eq):
    f = data["freqs"]
    bands = [(lo, hi) for _, lo, hi in sv.STUDIO_7_BANDS]
    width = 2 ** (1/6)
    bands.extend((c/width, c*width) for c in sv.THIRD_OCT_CENTERS)
    mask = np.array([(f >= lo) & (f < hi) for lo, hi in bands], float).T
    weights = np.ones(len(bands))
    weights[:7] = 2
    def spectrum(p):
        norm = p / p.sum(axis=1, keepdims=True)
        return 10*np.log10(np.maximum(norm @ mask, 1e-7))

    ref = spectrum(np.stack([c["psd_r"] for c in data["clips"]]))
    synth = np.stack([c["psd_o"] for c in data["clips"]])
    # Keep the rumble source separate from the oral transfer function.
    sub_error = np.median((spectrum(synth) - ref)[:, 0])
    old = body_eq_mag2(f, eq)
    keys = ["warm_db", "mud_db", "body_db", "pres_db", "bril_db", "air_shelf_db"]

    def candidate(delta):
        d = dict(eq)
        for i, key in enumerate(keys):
            d[key] += delta[i]
        d["fine_db"] = list(np.array(eq["fine_db"]) + delta[len(keys):])
        return d

    def residual(delta):
        ratio = body_eq_mag2(f, candidate(delta)) / np.maximum(old, 1e-18)
        ratio[f < 85] = 1
        diff = spectrum(synth * ratio) - ref
        # Smooth absolute error with a 1 dB transition, plus a gain-change penalty.
        robust = diff / (1 + diff**2)**0.25
        return np.r_[(weights * robust).ravel(), 1.3 * delta]

    delta = np.zeros(len(keys) + len(eq["fine_db"]))
    basis = np.eye(len(delta))
    for _ in range(6):
        r = residual(delta)
        j = np.stack([(residual(delta + .05*e) - r)/.05 for e in basis], axis=1)
        step = np.linalg.solve(j.T @ j + 2*basis, j.T @ r)
        delta = np.clip(delta - .65*step, -6, 6)
    out = candidate(delta)
    if eq["sub_hz"] < 85:
        out["sub_rumble"] *= 10 ** (-np.clip(sub_error, -12, 12) / 20)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", nargs="+", choices=VOICE_META, default=RECAPTURE)
    args = parser.parse_args()
    build_release()
    source = VOCAL_RS.read_text()
    for voice in args.voices:
        name = VOICE_META[voice]["const"]
        params = fit(render_voice_clips(voice), parse_body_eq(source, name))
        source = update_body_eq_in_src(source, name, params)
    VOCAL_RS.write_text(source)
    build_release()
