"""Decode an entire output film. Check codec, holds, and selected frames against the solver states."""

import json
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image

from movingmesh.visualization.animate_rotating_flow import CASES, canvas, db, frame_times, plt
from movingmesh.visualization.animate_flow_box import canvas as comparison
from movingmesh.analysis.flow_waves import ROOT

run = sys.argv[1]
view = sys.argv[2]
compare = view == "wave_and_disk"
temporary = TemporaryDirectory()
target = Path(temporary.name)
if compare:
    source = ROOT / "diagnostics" / "wave_and_disk.mp4"
    idx = [0, 192, 1024]
    count = 1025
else:
    root = next((ROOT / run).glob("n*_cap*"))
    source = root / "movies" / f"{view}.mp4"
    count, cadence = frame_times(root)
    assert count == 2049 and cadence == 128
    idx = [0, 384, 2048]
meta = json.loads(
    subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,duration,color_space",
            str(source),
        ]
    )
)["streams"][0]
print(source, meta, flush=True)
assert (meta["width"], meta["height"], meta["nb_frames"], meta["avg_frame_rate"]) == (
    2560,
    1440,
    str(count + 45),
    "30/1",
)
assert (meta["codec_name"], meta["pix_fmt"], meta["color_space"]) == ("h264", "yuv420p", "bt709")
assert abs(float(meta["duration"]) - (count + 45) / 30) < 1.0e-5
frames = [0, *[i + 15 for i in idx], count + 44]
select = "+".join(f"eq(n\\,{i})" for i in frames)
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-y",
        "-threads",
        "2",
        "-i",
        str(source),
        "-vf",
        "select=" + select,
        "-fps_mode",
        "passthrough",
        "-threads",
        "2",
        str(target / "frame-%d.png"),
    ],
    check=True,
)


def load(k):
    return np.asarray(Image.open(target / f"frame-{k}.png").convert("RGB"), dtype=np.int16)


errors = []
holds = []
for a, b in ((1, 2), (4, 5)):
    holds.append(float(abs(load(a) - load(b)).mean()))
    assert holds[-1] < 1.5
with db.style_context(theme="talk", font="fira"):
    fig, draw = comparison(ROOT) if compare else canvas(root, view == "full", cadence)
    for k, frame in enumerate(idx):
        if compare:
            rgba = draw(2 * frame)
        else:
            states = []
            for s in CASES:
                with np.load(root / "movies" / "frames" / f"rs{s:g}" / f"{frame:04d}.npz") as z:
                    states.append(dict(z))
            rgba = draw(frame, states)
        mae = float(abs(load(k + 2) - np.asarray(rgba)[:, :, :3].astype(np.int16)).mean())
        errors.append(mae)
        assert mae < 3.5, (view, frame, mae)
    plt.close(fig)
result = dict(
    source=str(source), stream=meta, hold_errors=holds, frames=idx, mae=errors, complete_decode=True
)
source.with_suffix(".verification.json").write_text(json.dumps(result, indent=2) + "\n")
print("Full decode passed. Frame errors in 8-bit RGB", errors, "holds", holds, flush=True)
temporary.cleanup()
