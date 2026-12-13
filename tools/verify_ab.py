"""Check the running PMS mirror, its audio pairs and the local research report."""
import io
import json
import re
import wave
from urllib.request import urlopen
import numpy as np
from score_phrases import DEFAULT_OUT_JSON, VOICE_MAP, VOX_ROOT, summarize

ROOT = "http://127.0.0.1:8765/"


def fetch(path):
    with urlopen(ROOT + path, timeout=10) as response:
        return response.read()


report = json.loads(DEFAULT_OUT_JSON.read_text())
assert report["voices_audited"] == list(VOICE_MAP)
for name in ("before", "after"):
    rows = (report["before"] if name == "before" else report)["per_voice"]
    assert len(rows) == 8 and summarize(rows) == report["comparison"][name]
    for row in rows:
        assert len(row["sweeps"]) == 12 and len(row["cv_coarticulation"]) == 7
        assert len(row["capture_sha256"]) == 4 and len(row["phrases"]) == 2

html = fetch("vox_ab.html").decode()
for path in ["index.html", "vox-worklet.js", "moan_vox.wasm"]:
    assert fetch("moan-vox/" + path) == (VOX_ROOT / "docs" / path).read_bytes()
urls = re.findall(r'<audio [^>]*src="([^"]+)"', html)
assert len(set(urls)) == len(urls) == 40
clips = {}
for url in urls:
    audio = fetch(url)
    name = url.split("?")[0]
    assert audio == (VOX_ROOT / "docs" / name).read_bytes()
    with wave.open(io.BytesIO(audio)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 2, 2)
        x = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float) / 32768
        assert .001 < np.max(np.abs(x)) < .709
        clips[name] = (len(x), np.sqrt(np.mean(x*x)))
for name, (n, rms) in clips.items():
    if name.endswith("_ref.wav"):
        m, other = clips[name.replace("_ref.wav", "_pms.wav")]
        assert n == m and abs(20*np.log10(rms/other)) < .01
print("8 voice reports, 40 HTTP clips, 16 RMS-matched pairs and 3 studio files verified")
