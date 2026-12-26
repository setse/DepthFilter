<h1 align="center">DepthFilter</h1>

<p align="center">
  <b>Paint a photo or video by how far away things are, and make it move to your music.</b>
</p>

<p align="center">
  <img alt="Rust" src="https://img.shields.io/badge/Rust-2024-b7410e?logo=rust&logoColor=white">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078d4">
  <img alt="UI: egui" src="https://img.shields.io/badge/UI-egui-5b8def">
  <img alt="Depth: Depth Pro 2" src="https://img.shields.io/badge/Depth-Depth%20Pro%202-333333">
</p>

![DepthFilter showing a photo of a city square next to its depth view, with the sky replaced by a feedback tunnel](docs/screenshot.png)

DepthFilter is a desktop app. Drop in an image or a video and it measures the depth of every pixel, in meters, with Apple's [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2). You then pick a slice of that depth, color it, choose what fills the rest of the frame, and optionally let whatever your PC is playing drive the look. What you see can be saved as a still or recorded live to MP4 with the audio.

## What it does

- **Depth range.** A two-handle slider picks the near and far distance to color. The track is logarithmic and runs between the 1st and 99th percentile of the scene's depth. Sky is never in range.
- **Nine color maps.** Turbo, Viridis, Magma, Inferno, Plasma, Cividis, Rainbow, Cool and Grayscale, each reversible. **Sweep** flows the colors through depth continuously.
- **Fills for everything outside the range.**

  | Fill | What you get |
  | --- | --- |
  | Tunnel (feedback) | The previous frame, shrunk toward a point: an endless tunnel |
  | Droste (nested copies) | Half-size copies of the picture, nested six levels deep |
  | Droste echo (smooth) | The same idea built one level per frame, so deeper copies trail behind |
  | Repeat bands | The gradient mirrors on through all depth, like contour rings |
  | Black / Dim photo / Photo | Nothing, a darkened original, or the original |

- **Audio reactive.** The app listens to the PC's own output (no microphone, no routing), splits it into low, mid and high bands, and drives any mix of six effects:

  | Effect | On a kick |
  | --- | --- |
  | Range pulse | The far edge of the range springs outward |
  | Color flow | The color sweep speeds up |
  | Zoom kick | The tunnel bursts outward and Droste copies grow |
  | Spin | The tunnel and Droste copies twist |
  | Wobble | The tunnel / Droste center swings around |
  | Flash | The echoes light up |

- **Record and capture.** **Record** writes the depth view at full resolution and 60 fps, with the system audio, to an MP4. Everything you change while recording is captured. **Capture** saves the current frame as a lossless PNG or a JPEG.
- **Saved looks.** Save and load every setting as a small `.depthfilter` text file.
- **Four model sizes.** S, B, L and H+. Switching the model re-runs depth on the current file.

## Requirements

- Windows 10 or 11. Audio capture uses WASAPI loopback.
- A recent stable [Rust](https://rustup.rs) toolchain.
- Python 3.11 or newer.
- An NVIDIA GPU is strongly recommended. The size limits are set for a 16 GB card.
- [FFmpeg](https://ffmpeg.org) on `PATH`, for Capture and Record. Recording uses NVENC when it is available and x264 otherwise.

  ```powershell
  winget install Gyan.FFmpeg
  ```

## Setup

The app runs the depth model through a Python virtual environment that it expects at `.venv` in the repository root.

```powershell
git clone https://github.com/setse/DepthFilter
cd DepthFilter

python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install git+https://github.com/apple-aiml-research/ml-depth-pro-2

cargo run --release
```

Model weights download on first use and are cached by PyTorch. The default H+ model is about 3.5 GB; S is about 100 MB.

> [!NOTE]
> The path to the repository is compiled into the executable, which is how it finds `.venv` and `depth_worker.py`. If you move the folder, rebuild.

## Using it

1. Drop an image or video on the window, click **Open…**, or pass a path on the command line:

   ```powershell
   cargo run --release -- path\to\photo.jpg
   ```

2. Wait for the depth estimate. The status bar shows progress. The original appears on the left and the depth view on the right.
3. Drag the handles on the depth slider to choose a range, or drag the band between them to move it.
4. Pick a color map and an **Outside range** fill. Click the depth view to place the tunnel or Droste center.
5. Turn **Audio** on and play some music.

| Control | What it does |
| --- | --- |
| Depth slider | Near and far limits of the colored range |
| Sweep, Speed, Color shift | Flow the colors through depth, or offset them by hand |
| Softness | Blurs the depth field so colors blend across object edges |
| Fill: Starts beyond | Outside-range pixels nearer than this stay black |
| Fill: Center X / Y | Vanishing point of the tunnel and center of the Droste copies |
| Audio: React | How strongly the audio drives the effects |
| Audio: Bands | Which of Low (below ~150 Hz), Mid (~250 Hz to 2 kHz) and High (above ~3 kHz) the effects follow |
| Preview | Renders the view at 1/2 to 1/4 resolution for smoother playback. Recording and Capture always use full resolution |

Supported inputs: JPEG, PNG, WebP, HEIC, AVIF, BMP, TIFF, MP4, MOV, M4V, AVI, MKV and WebM.

## Limits

- Images are scaled down to 1920 px on the long side.
- Videos are scaled down to 640 px on the long side and capped at the first 600 frames, which keeps a clip to about 1 GB of RAM.

These are constants at the top of [`depth_worker.py`](depth_worker.py).

## How it works

```mermaid
flowchart LR
    A[Image or video] --> B["depth_worker.py<br/>Depth Pro 2 on the GPU"]
    B -->|"raw RGB + depth in meters"| C["DepthFilter<br/>Rust + egui"]
    D[System audio<br/>WASAPI loopback] -->|low / mid / high| C
    C --> E[Live view]
    C -->|FFmpeg| F[PNG / JPEG / MP4]
```

The Rust app starts `depth_worker.py` as a child process. The worker runs the model once and writes the frames and their depth to a temporary folder as raw binary. The app loads them and maps each depth onto the slider's log-scale track. From then on, every frame is colored on the CPU, in parallel across rows, so changing the look is instant and never touches the model again.

Audio goes through three biquad filters, one per band. Each band is normalized against its own recent peak, so quiet and loud tracks both drive the full range.

All of the app is in [`src/main.rs`](src/main.rs).

## Tests

```powershell
cargo test
```

Three more tests exercise the real FFmpeg and audio device. They need FFmpeg on `PATH` and something playing:

```powershell
cargo test -- --ignored
```

## Credits

- [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) by Apple does the depth estimation. Its model weights are released for non-commercial research use only; read its license before using them for anything else.
- [egui / eframe](https://github.com/emilk/egui) for the UI, [cpal](https://github.com/RustAudio/cpal) for audio capture, [colorous](https://github.com/dtolnay/colorous) for the color maps, [rfd](https://github.com/PolyMeilex/rfd) for file dialogs, and [FFmpeg](https://ffmpeg.org) for encoding.

## License

DepthFilter's own code is under the [MIT License](LICENSE). That does not cover the Depth Pro 2 code or model weights, which keep their own licenses.
