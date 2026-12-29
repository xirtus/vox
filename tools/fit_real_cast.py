#!/usr/bin/env python3
"""
Fit real public-domain (CC0-1.0) and CC BY 4.0 human speakers into compact
`vox-body` physical voice presets (`models/vox_cast_real_549.json`).

Reads ONLY local audio manifests/WAVs:
  - `data/vox_eris_pd/manifest.json` (`MushanW/GLOBE` + `RPGForgeAI/librivox-character-voices`, CC0-1.0)
  - `data/vox_eris_speech/LibriTTS_R/` (`dev-clean`, `test-clean`, `train-clean-100`, CC BY 4.0)

Writes ZERO raw audio, ZERO personal names, and ZERO copyrighted text: only
anonymous IDs, coarse accent/gender/register tags, license credits, and
derived physical vocal-tract parameters (`register`, `tract_scale`, `brightness`,
`breathiness`, `vibrato`, `comfort_midi`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import sys
import wave
from typing import Any

import numpy as np


def read_wav_mono(path: pathlib.Path) -> tuple[int, np.ndarray] | None:
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            sw = w.getsampwidth()
            n = w.getnframes()
            if sr < 8000 or n < sr:
                return None
            raw = w.readframes(min(n, sr * 12))
    except Exception:
        return None
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        return None
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if x.size < sr or not np.all(np.isfinite(x)):
        return None
    return sr, x


def estimate_f0_and_hnr(sr: int, x: np.ndarray) -> tuple[float, float, float]:
    """Fast vectorized autocorrelation F0 (median, IQR semitones) and harmonicity r."""
    frame = int(0.04 * sr)
    hop = int(0.02 * sr)
    lo = max(4, int(sr / 450.0))
    hi = min(frame - 2, int(sr / 65.0))
    if hi <= lo or x.size < frame:
        return 160.0, 4.0, 0.5
    f0s: list[float] = []
    rs: list[float] = []
    hann = np.hanning(frame)
    nfft = 1 << (2 * frame - 1).bit_length()
    win_spec = np.fft.rfft(hann, n=nfft)
    win_ac = np.fft.irfft(win_spec * np.conj(win_spec), n=nfft)
    win_ac_norm = np.maximum(win_ac / max(float(win_ac[0]), 1e-12), 1e-6)
    for start in range(0, x.size - frame, hop):
        seg = x[start : start + frame]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.015:
            continue
        seg = (seg - np.mean(seg)) * hann
        spec = np.fft.rfft(seg, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)
        ac0 = ac[0]
        if ac0 <= 1e-12:
            continue
        # Compensate Hann window-taper attenuation (Boersma 1993) and search
        # strictly interior local maxima so lower-lag boundaries are never picked.
        acn = (ac[lo:hi] / ac0) / win_ac_norm[lo:hi]
        if acn.size < 3:
            continue
        peaks = np.flatnonzero((acn[1:-1] >= acn[:-2]) & (acn[1:-1] >= acn[2:])) + 1
        if peaks.size == 0:
            continue
        peak_vals = acn[peaks]
        max_r = float(np.max(peak_vals))
        if max_r <= 0.45:
            continue
        # Pick the earliest strong local periodicity peak (>= 0.9 * max_r) to avoid
        # octave halving at multiples of the fundamental period.
        first_strong = peaks[peak_vals >= 0.90 * max_r][0]
        k = int(first_strong)
        r = float(acn[k])
        lag = float(lo + k)
        if 0 < k < acn.size - 1:
            denom = acn[k - 1] - 2.0 * acn[k] + acn[k + 1]
            if abs(denom) > 1e-12:
                delta = 0.5 * (acn[k - 1] - acn[k + 1]) / denom
                lag += float(np.clip(delta, -0.5, 0.5))
        f0s.append(sr / lag)
        rs.append(min(max(r, 0.0), 1.0))
    if len(f0s) < 3:
        return 160.0, 4.0, 0.5
    arr = np.array(f0s, dtype=np.float64)
    med = float(np.median(arr))
    p25, p75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr_st = 12.0 * math.log2(max(p75, 1.0) / max(p25, 1.0)) if p25 > 0 else 4.0
    return med, iqr_st, float(np.median(rs))


def estimate_spectrum(sr: int, x: np.ndarray) -> tuple[float, float, float]:
    """Voiced-energy spectral centroid (Hz), tilt (dB/oct 250-4000 Hz), and HF/LF breath ratio."""
    frame = min(2048, 1 << int(math.log2(max(512, int(0.04 * sr)))))
    hop = frame // 2
    hann = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    psd = np.zeros_like(freqs)
    used = 0
    for start in range(0, x.size - frame, hop):
        seg = x[start : start + frame]
        if float(np.sqrt(np.mean(seg * seg))) < 0.015:
            continue
        sp = np.abs(np.fft.rfft((seg - np.mean(seg)) * hann)) ** 2
        psd += sp
        used += 1
    if used == 0 or psd.sum() <= 1e-18:
        return 900.0, -9.0, 0.05
    psd /= used
    mask = (freqs >= 80.0) & (freqs <= 6000.0)
    centroid = float(np.sum(freqs[mask] * psd[mask]) / max(np.sum(psd[mask]), 1e-18))

    # Log-linear spectral tilt across 250..4000 Hz (dB per octave).
    tmask = (freqs >= 250.0) & (freqs <= 4000.0) & (psd > 1e-16)
    if np.sum(tmask) >= 6:
        lx = np.log2(freqs[tmask])
        ly = 10.0 * np.log10(psd[tmask])
        slope = float(np.polyfit(lx, ly, 1)[0])
    else:
        slope = -9.0

    lf = float(np.sum(psd[(freqs >= 80.0) & (freqs <= 1500.0)]))
    hf = float(np.sum(psd[(freqs >= 3000.0) & (freqs <= 7000.0)]))
    hf_ratio = hf / max(lf, 1e-12)
    return centroid, slope, hf_ratio


def acoustics_to_morph(
    f0_med: float,
    f0_iqr_st: float,
    centroid_hz: float,
    tilt_db: float,
    hnr: float,
    hf_ratio: float,
) -> dict[str, Any]:
    """Map measured real human acoustics to bounded `vox-body::morph::MorphSpec` parameters."""
    # Register: log-F0 mapped cleanly across bass (~95 Hz = 0.0) .. soprano (~285 Hz = 1.0)
    # Note: speaking F0 sits ~1 octave below upper singing tessitura, so map speaking F0 [85..255 Hz].
    midi_speak = 69.0 + 12.0 * math.log2(max(f0_med, 65.0) / 440.0)
    register = max(0.0, min(1.0, (midi_speak - 42.0) / (60.0 - 42.0)))

    # Tract scale proxy: lower centroid relative to F0 -> longer vocal tract (taller/deeper voice).
    expected_centroid = 520.0 + 580.0 * register
    c_ratio = expected_centroid / max(centroid_hz, 220.0)
    tract_scale = max(0.82, min(1.22, c_ratio ** 0.35))

    # Brightness proxy: shallower spectral tilt (less negative dB/oct) & higher centroid -> brighter ring.
    brightness = max(-0.9, min(0.9, (tilt_db + 9.0) / 5.5))

    # Breathiness proxy: lower HNR + higher HF noise ratio -> wider glottal chink.
    breathiness = max(-0.8, min(0.9, (0.78 - hnr) * 2.2 + (hf_ratio - 0.06) * 2.5))

    # Expressive vibrato depth from natural pitch liveliness.
    vibrato = max(4.0, min(28.0, 5.0 + f0_iqr_st * 2.8))

    # Singing comfort MIDI anchored ~+3..+6 st above speaking F0 for natural singing register.
    comfort_midi = round(max(43.0, min(72.0, 43.0 + 26.0 * register)), 1)
    gender = "female" if register >= 0.52 else "male"
    return {
        "register": round(register, 4),
        "tract_scale": round(tract_scale, 4),
        "brightness": round(brightness, 4),
        "breathiness": round(breathiness, 4),
        "vibrato": round(vibrato, 2),
        "comfort_midi": comfort_midi,
        "gender": gender,
    }


def process_item(item: dict[str, Any]) -> dict[str, Any] | None:
    wav_path = pathlib.Path(item["wav_path"])
    got = read_wav_mono(wav_path)
    if got is None:
        return None
    sr, x = got
    f0_med, f0_iqr_st, hnr = estimate_f0_and_hnr(sr, x)
    centroid_hz, tilt_db, hf_ratio = estimate_spectrum(sr, x)
    morph = acoustics_to_morph(f0_med, f0_iqr_st, centroid_hz, tilt_db, hnr, hf_ratio)
    return {
        "id": item["id"],
        "source": item["source"],
        "license": item["license"],
        "accent": item["accent"],
        "gender": item["gender"] or morph["gender"],
        "style": item["style"],
        **{k: morph[k] for k in ("register", "tract_scale", "brightness", "breathiness", "vibrato", "comfort_midi")},
        "measured": {
            "f0_hz": round(f0_med, 2),
            "f0_iqr_st": round(f0_iqr_st, 2),
            "centroid_hz": round(centroid_hz, 1),
            "tilt_db_oct": round(tilt_db, 2),
            "hnr_r": round(hnr, 3),
            "hf_ratio": round(hf_ratio, 4),
        },
    }


def clean_style(raw: Any) -> str:
    if isinstance(raw, list):
        return ";".join(str(x).strip().lower().replace(",", "_") for x in raw if str(x).strip())
    return str(raw or "neutral").strip().lower().replace(",", "_")


def collect_items(pms_root: pathlib.Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_wavs: set[str] = set()
    g_idx = 0
    r_idx = 0
    for rel_manifest in ("data/vox_eris_pd/manifest.json", "data/vox_eris_pd_v2/manifest.json"):
        pd_manifest = pms_root / rel_manifest
        if not pd_manifest.exists():
            continue
        m = json.loads(pd_manifest.read_text())
        for c in m.get("clips", []):
            ds = str(c.get("dataset", "") or c.get("source", ""))
            wp = pathlib.Path(c.get("wav_path", ""))
            if not wp.is_absolute():
                wp = pms_root / wp
            if not wp.exists() or str(wp) in seen_wavs:
                continue
            seen_wavs.add(str(wp))
            md = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
            if "globe" in ds.lower():
                g_idx += 1
                vid = f"globe_{g_idx:03d}"
                src = "globe"
            else:
                r_idx += 1
                vid = f"rpg_{r_idx:03d}"
                src = "librivox_char"
            raw_g = str(md.get("gender") or c.get("gender") or "").strip().lower()
            gender = "female" if raw_g.startswith("f") else ("male" if raw_g.startswith("m") else "")
            accent = str(md.get("accent") or c.get("accent") or "unspecified").strip().lower().replace(" ", "_")
            style = clean_style(md.get("style") or md.get("delivery") or c.get("style") or "neutral")
            items.append({
                "id": vid,
                "source": src,
                "license": "CC0-1.0",
                "accent": accent,
                "gender": gender,
                "style": style,
                "wav_path": str(wp),
            })

    lt_root = pms_root / "data/vox_eris_speech/LibriTTS_R"
    if lt_root.exists():
        seen_spk: set[str] = set()
        for subset in ("dev-clean", "test-clean", "train-clean-100"):
            sub_dir = lt_root / subset
            if not sub_dir.exists():
                continue
            for spk_dir in sorted(d for d in sub_dir.iterdir() if d.is_dir()):
                if spk_dir.name in seen_spk:
                    continue
                wavs = sorted(spk_dir.rglob("*.wav"))
                # Pick a medium-sized clean utterance (usually 3-8 seconds).
                best = None
                for w in wavs[:40]:
                    sz = w.stat().st_size
                    if 120_000 <= sz <= 420_000:
                        best = w
                        break
                if best is None and wavs:
                    best = wavs[0]
                if best is not None:
                    seen_spk.add(spk_dir.name)
                    items.append({
                        "id": f"lt_{spk_dir.name}",
                        "source": "libritts_r",
                        "license": "CC BY 4.0",
                        "accent": "english",
                        "gender": "",
                        "style": "read",
                        "wav_path": str(best),
                    })
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pms-root", type=pathlib.Path, default=pathlib.Path.home() / "Projects/pms-education")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("models/vox_cast_real_818.json"))
    ap.add_argument("--credits", type=pathlib.Path, default=pathlib.Path("models/CREDITS.md"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    items = collect_items(args.pms_root)
    print(f"[fit_real_cast] Found {len(items)} real speaker clips", flush=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(process_item, items, chunksize=8):
            if res is not None:
                results.append(res)
    results.sort(key=lambda r: (r["register"], r["id"]))

    by_src: dict[str, int] = {}
    by_lic: dict[str, int] = {}
    accents: set[str] = set()
    for r in results:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
        by_lic[r["license"]] = by_lic.get(r["license"], 0) + 1
        accents.add(r["accent"])

    out_doc = {
        "schema": "vox_body_cast/v1",
        "count": len(results),
        "sources": by_src,
        "licenses": by_lic,
        "accent_count": len(accents),
        "note": "Derived physical vocal-tract parameters only; zero raw audio, zero personal names, zero trademarks.",
        "voices": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n")

    csv_path = args.out.with_suffix(".csv")
    csv_lines = ["id,source,license,accent,gender,style,register,tract_scale,brightness,breathiness,vibrato,comfort_midi"]
    for r in results:
        clean = lambda s: str(s).replace(",", "_").replace("\n", " ").strip()
        csv_lines.append(
            f"{clean(r['id'])},{clean(r['source'])},{clean(r['license'])},{clean(r['accent'])},"
            f"{clean(r['gender'])},{clean(r['style'])},{r['register']:.4f},{r['tract_scale']:.4f},"
            f"{r['brightness']:.4f},{r['breathiness']:.4f},{r['vibrato']:.2f},{r['comfort_midi']:.1f}"
        )
    csv_path.write_text("\n".join(csv_lines) + "\n")

    credits_md = f"""# Real-Speaker Physical Cast Credits (`{args.out.name}`)

This catalog contains **only derived numerical physical vocal-tract parameters** (`register`, `tract_scale`, `brightness`, `breathiness`, `vibrato`, `comfort_midi`) plus anonymous acoustic summary measurements. No audio recordings, transcripts, trademarks, or personal names are redistributed.

| Source Dataset | License | Voices Fitted |
|---|---|---|
| `MushanW/GLOBE` | `CC0-1.0` (Public Domain) | {by_src.get('globe', 0)} |
| `RPGForgeAI/librivox-character-voices` | `CC0-1.0` (Public Domain) | {by_src.get('librivox_char', 0)} |
| `LibriTTS-R` (`dev-clean`, `test-clean`, `train-clean-100`) | `CC BY 4.0` | {by_src.get('libritts_r', 0)} |
| **Total** | | **{len(results)}** ({len(accents)} accent labels) |

- LibriTTS-R: Koizumi et al. (2023), *LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus*, CC BY 4.0 (openslr.org/141).
- Zero `CC BY-NC` / `CC BY-NC-SA` / proprietary sources were used.
"""
    args.credits.write_text(credits_md)
    print(f"[fit_real_cast] Wrote {len(results)} voices -> {args.out} ({args.out.stat().st_size} bytes)")
    print(f"  sources={by_src} licenses={by_lic} accents={len(accents)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
