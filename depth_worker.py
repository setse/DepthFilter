"""Run Depth Pro 2 on one image or video and dump raw RGB + depth for the Rust app.

Usage: python -u depth_worker.py INPUT MODEL OUTDIR

Writes into OUTDIR:
  rgb.bin    u8  (H, W, 3) per frame, the exact pixels the model saw
  depth.bin  f32 (H, W) per frame, meters, inf where infinitely far (sky)
  meta.txt   "W H FRAMES FPS", written last
Prints "status ..." and "progress DONE TOTAL" lines on stdout.
"""

import sys
from itertools import islice
from pathlib import Path

import av
import numpy as np
from PIL import Image

from depth_pro_2 import create_model_and_transforms, load_rgb, upright
from depth_pro_2.cli import VIDEO_EXTENSIONS

# ponytail: fixed caps sized for a 16 GB GPU and ~1 GB of RAM per video; make them flags if needed.
IMAGE_MAX_SIDE = 1920
VIDEO_MAX_SIDE = 640
VIDEO_MAX_FRAMES = 600  # 640x360 x 7 bytes x 600 frames is about 1 GB


def say(*parts):
    print(*parts, flush=True)


def fit(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the long side is at most max_side; returns the image and the scale used."""
    h, w = image.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return image, 1.0
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return np.asarray(Image.fromarray(image).resize(size, Image.LANCZOS)), s


def depth_of(prediction) -> np.ndarray:
    return prediction["depth"].float().cpu().numpy().astype(np.float32)


def main(input_path: Path, model_name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    say("status loading", model_name)
    net, transform = create_model_and_transforms(model_name)

    with open(out / "rgb.bin", "wb") as rgb_f, open(out / "depth.bin", "wb") as depth_f:
        if input_path.suffix.lower() in VIDEO_EXTENSIONS:
            with av.open(str(input_path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                fps = float(stream.average_rate or 30.0)
                total = min(stream.frames or VIDEO_MAX_FRAMES, VIDEO_MAX_FRAMES)
                rgb_frames = []  # the predictions come back in order; keep the RGB to pair them

                def frames():
                    for frame in islice(container.decode(stream), VIDEO_MAX_FRAMES):
                        image, _ = fit(upright(frame), VIDEO_MAX_SIDE)
                        rgb_frames.append(image)
                        yield transform(image)

                say("status inferring")
                count = 0
                for prediction in net.infer_video(frames()):
                    image = rgb_frames.pop(0)
                    rgb_f.write(image.tobytes())
                    depth_f.write(depth_of(prediction).tobytes())
                    count += 1
                    say("progress", count, total)
            if count == 0:
                sys.exit("no frames decoded")
            h, w = image.shape[:2]
        else:
            image, f_px = load_rgb(input_path)
            image, s = fit(image, IMAGE_MAX_SIDE)
            if f_px is not None:
                f_px *= s
            say("status inferring")
            depth = depth_of(net.infer(transform(image), f_px=f_px))
            rgb_f.write(image.tobytes())
            depth_f.write(depth.tobytes())
            h, w = image.shape[:2]
            count, fps = 1, 0.0
            say("progress 1 1")

    (out / "meta.txt").write_text(f"{w} {h} {count} {fps}")
    say("status done")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
