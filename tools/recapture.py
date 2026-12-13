"""Re-render the five transport-damaged sets locally with the installed SynthV AU."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RECAPTURE = ('kevin', 'sheena_2', 'solaria', 'nyl_ii', 'mo_xu')
DURATIONS = {'01':61.5, '02':40.75, '03':64.5, '04':24.5}


def audio_dir(voice):
    return ROOT / 'ref' / ('realtime' if voice in RECAPTURE else 'captures') / voice


def render(binary, voice, project):
    source = next((ROOT / 'ref/captures' / voice).glob(project + '*.svp'))
    dest = audio_dir(voice) / (source.stem + '.wav')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        wav = Path(tmp) / dest.name
        subprocess.run([binary, '--svp', source, '--out', wav, '--duration',
                        str(DURATIONS[project]), '--warmup', '7', '--realtime'], check=True)
        if wav.stat().st_size != 44 + int(192000 * DURATIONS[project]):
            raise ValueError(f'Incomplete audio: {source}')
        wav.replace(dest)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'render'
        subprocess.run(['clang', '-fobjc-arc', '-framework', 'Foundation', '-framework',
                        'AudioToolbox', '-framework', 'CoreAudio',
                        ROOT / 'tools/synthv2_au_render.m', '-o', binary], check=True)
        for voice in RECAPTURE:
            for project in DURATIONS:
                render(binary, voice, project)
