"""Independent pitch and D4C check. Requires numpy, pyworld 0.3.5 and setuptools<81."""
import json
import numpy as np
import pyworld as pw
from vowel_motion import ROOT, RATE, read_wav_mono

def measure(x, midi):
    nominal = 440 * 2**((midi-69)/12)
    f, t = pw.dio(x, RATE, f0_floor=80, f0_ceil=500, frame_period=5)
    f = pw.stonemask(x, f, t, RATE)
    ap = pw.d4c(x, f, t, RATE)
    use = (t >= .2) & (t < .7) & (f > nominal*.8) & (f < nominal*1.25)
    assert use.sum() >= 75, (midi, use.sum())
    q = np.percentile(f[use], [10, 90])
    out = dict(world_span_cents=float(1200*np.log2(q[1]/q[0])), pitched_frames=int(use.sum()))
    valid = use & (ap[:,0] < .99)
    out['d4c_frames'] = int(valid.sum())
    freq = np.linspace(0, RATE/2, ap.shape[1])
    for lo,hi in [(0,3000),(3000,6000),(6000,9000),(9000,12000)]:
        band = ap[valid][:,(freq >= lo) & (freq < hi)]
        out[f'ap_{lo}_{hi}'] = float(np.median(band)) if valid.sum() >= 75 else None
    return out

if __name__ == '__main__':
    captures = ROOT/'ref/captures'
    rows = json.loads((captures/'vowel_motion.json').read_text())['observations']
    pairs = []
    for row in rows:
        if row['source'] != 'ref':
            continue
        key = row['voice']
        start = ['a','i','u'].index(row['vowel'])*46560
        pair = {k:row[k] for k in ('voice','vowel','midi')}
        for source in ['ref','pms']:
            sr,x = read_wav_mono(ROOT/'docs/ab_clips'/f'vox_{key}_{source}.wav')
            assert sr == RATE
            pair[source] = measure(x[start:start+40800].copy(), row['midi'])
        pairs.append(pair)
    summary = {}
    for k in pairs[0]['ref']:
        valid = [(p['ref'][k], p['pms'][k]) for p in pairs if None not in (p['ref'][k],p['pms'][k])]
        if valid:
            summary[k] = dict(pairs=len(valid), ref_median=float(np.median([a for a,b in valid])),
                              synth_median=float(np.median([b for a,b in valid])),
                              ref_higher=sum(a>b for a,b in valid))
    print(json.dumps(summary, indent=2))
    (captures/'world_vowels.json').write_text(json.dumps(dict(
        protocol='WORLD DIO + StoneMask + D4C, 5 ms, 200–700 ms, 75 frame minimum. AP values are median raw D4C ratios, not dB.',
        summary=summary, pairs=pairs),indent=2,allow_nan=False)+'\n')
