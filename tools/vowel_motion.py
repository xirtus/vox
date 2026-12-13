"""Within-vowel variation on the actual listening-room clips. No model fitting."""
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from score_vox import VOICE_MAP, BIN_PATH, read_wav_mono

ROOT = Path(__file__).resolve().parents[1]
RATE = 48000
WINDOW = 2880


def analyze(x, nominal):
    # 60 ms frames every 5 ms. Search within four semitones of the score
    # to avoid octave jumps. Refine the local autocorrelation peak.
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::240].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames *= np.hanning(WINDOW)
    power = abs(np.fft.rfft(frames, 8192))**2
    ac = np.fft.irfft(power)
    ac /= np.maximum(ac[:, :1], 1e-16)
    lo, hi = [int(RATE / nominal * 2**(i/12)) for i in (-4, 4)]
    peaks = np.argmax(ac[:, lo:hi], axis=1) + lo
    rows = np.arange(len(frames))
    a, b, c = (ac[rows, peaks+i] for i in (-1, 0, 1))
    valid = (b > .5) & (peaks > lo) & (peaks < hi-1)
    lag = peaks + .5*(a-c)/np.minimum(a-2*b+c, -1e-12)
    cents = 1200*np.log2(RATE / lag[valid] / nominal)
    freq = np.fft.rfftfreq(8192, 1/RATE)
    def band(low, high):
        return power[:, (freq >= low) & (freq < high)].sum(axis=1)
    tilt = 10*np.log10((band(2000, 8000)+1e-14)/(band(80, 2000)+1e-14))
    def span(y):
        return float(np.percentile(y,90)-np.percentile(y,10))
    return dict(frames=len(frames), pitched=len(cents),
                pitch_span_cents=span(cents) if len(cents) >= len(frames)*.75 else None,
                balance_span_db=span(tilt), periodicity=float(np.median(b)))


def run():
    # Sanity checks on constant and modulated pitch before analyzing audio.
    t = np.arange(24000)/RATE
    for f in [196, 261.63]:
        for depth in (0, 30):
            phase = np.cumsum(f*2**(depth*np.sin(2*np.pi*6*t)/1200))*2*np.pi/RATE
            span = analyze(np.sin(phase), f)['pitch_span_cents']
            assert span < 1 if depth == 0 else 48 < span < 62
    rows = []
    for name in VOICE_MAP:
        midi = 60 if name in ('natalie_2','sheena_2','mo_xu','solaria') else 55
        for side in ['ref','pms']:
            sr,x = read_wav_mono(ROOT/'docs/ab_clips'/f'vox_{name}_{side}.wav')
            assert sr == RATE and len(x) == 3*46560
            for i,vowel in enumerate(['a','i','u']):
                start = i*46560 + round(.2*RATE)
                result = analyze(x[start:start+24000], 440*2**((midi-69)/12))
                rows.append(dict(voice=name, source=side, vowel=vowel, midi=midi, **result))
    summary = {}
    for metric in ['pitch_span_cents','balance_span_db','periodicity']:
        pairs = [(a[metric],b[metric]) for a,b in zip(rows,rows[3:]) if a['source']=='ref'
                 and a[metric] is not None and b[metric] is not None]
        summary[metric] = dict(pairs=len(pairs), reference_median=float(np.median([a for a,b in pairs])),
                               model_median=float(np.median([b for a,b in pairs])),
                               reference_higher=sum(a>b for a,b in pairs))
    controls = {}
    refs = [row for row in rows if row['source']=='ref']
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        spec = path/'spec.txt'
        for depth in (0, .2, .35):
            lines = []
            for i,row in enumerate(refs):
                slug = VOICE_MAP[row['voice']]['vox_slug']
                ph = {'a':'aa','i':'iy','u':'uw'}[row['vowel']]
                lines.append(f"{i}|{slug}|{row['midi']}|0.85|{ph}|1|vibrato_env={depth};choir_voices=0")
            spec.write_text('\n'.join(lines))
            subprocess.run([BIN_PATH, 'bench', spec, path], check=True, stdout=subprocess.DEVNULL)
            rendered = []
            for i,row in enumerate(refs):
                sr,x = read_wav_mono(path/f'{i}.wav')
                assert sr == RATE
                rendered.append(analyze(x[9600:33600],440*2**((row['midi']-69)/12)))
            controls[str(depth)] = dict(observations=rendered)
            for key in ('pitch_span_cents','balance_span_db'):
                values = np.array([m[key] for m in rendered])
                assert np.isfinite(values).all()
                controls[str(depth)][key] = dict(median=float(np.median(values)),
                    paired_mae=float(np.mean(abs(values - [m[key] for m in refs]))))
                print(depth, key, controls[str(depth)][key])
    print(json.dumps(summary, indent=2))
    (ROOT/'ref/captures/vowel_motion.json').write_text(json.dumps(dict(
        protocol='A/B vowels 200–700 ms, 60 ms Hann frames every 5 ms, 90th minus 10th percentile spans. Model vibrato_env=0.',
        summary=summary, observations=rows, vibrato_controls=controls),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
