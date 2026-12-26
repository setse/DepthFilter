#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

const MODELS: [(&str, &str); 4] = [
    ("S  (fastest)", "depthpro2-s"),
    ("B", "depthpro2-b"),
    ("L", "depthpro2-l"),
    ("H+ (best)", "depthpro2-h"),
];

const COLORS: [(&str, colorous::Gradient); 9] = [
    ("Turbo", colorous::TURBO),
    ("Viridis", colorous::VIRIDIS),
    ("Magma", colorous::MAGMA),
    ("Inferno", colorous::INFERNO),
    ("Plasma", colorous::PLASMA),
    ("Cividis", colorous::CIVIDIS),
    ("Rainbow", colorous::SINEBOW),
    ("Cool", colorous::COOL),
    ("Grayscale", colorous::GREYS),
];

type Lut = [[u8; 3]; 256];

/// `shift` (0..1) runs the map forward then back (ping-pong), so the sweep flows colors through
/// depth with no seam where the two ends of the map would meet.
fn make_lut(gradient: colorous::Gradient, reverse: bool, shift: f32) -> Lut {
    let mut lut = [[0u8; 3]; 256];
    for (i, c) in lut.iter_mut().enumerate() {
        let u = (i as f64 / 255.0 + 2.0 * shift as f64) % 2.0;
        let t = if u > 1.0 { 2.0 - u } else { u };
        let g = gradient.eval_continuous(if reverse { 1.0 - t } else { t });
        *c = [g.r, g.g, g.b];
    }
    lut
}

#[derive(Clone, Copy, PartialEq)]
enum Outside {
    Black,
    Dim,
    Original,
    /// The gradient mirrors on through all depth, like contour rings.
    Repeat,
    /// The previous output, shrunk toward the center: each frame holds the last, an endless tunnel.
    Tunnel,
    /// A half-size tiled copy of the output, whose own gaps hold smaller copies again.
    Droste,
    /// Droste built one level per frame from the last frame: far cheaper, deeper copies trail behind.
    DrosteEcho,
}

impl Outside {
    /// Modes that read their own previous frame, so they redraw every frame.
    fn feeds_back(self) -> bool {
        matches!(self, Outside::Tunnel | Outside::DrosteEcho)
    }
}

const OUTSIDE: [(&str, Outside); 7] = [
    ("Tunnel (feedback)", Outside::Tunnel),
    ("Droste (nested copies)", Outside::Droste),
    ("Droste echo (smooth)", Outside::DrosteEcho),
    ("Repeat bands", Outside::Repeat),
    ("Black", Outside::Black),
    ("Dim photo", Outside::Dim),
    ("Photo", Outside::Original),
];

/// Where and how the outside fills move. The default is a still tunnel centered on the image.
#[derive(Clone, Copy, PartialEq)]
struct Fill {
    /// Tunnel vanishing point and Droste center, as fractions of width and height.
    center: [f32; 2],
    /// Outside pixels nearer than this track position stay black; sky always counts as beyond.
    from: f32,
    /// 0..1 from the bass: Tunnel bursts outward, Droste copies grow.
    kick: f32,
    /// Radians the Tunnel turns per echo; Droste copies turn four times as far per level.
    spin: f32,
    /// With Flash on, 0..1 from the bass: kicks light up the echoes. Calm Droste echoes then fade a
    /// little with each level, which gives the kicks something to light up.
    flash: Option<f32>,
    /// How many 60 fps frames this echo stands for, so the tunnel moves at the same speed at any frame rate.
    step: f32,
}

impl Default for Fill {
    fn default() -> Fill {
        Fill { center: [0.5, 0.5], from: 0.0, kick: 0.0, spin: 0.0, flash: None, step: 1.0 }
    }
}

/// Colors pixels whose track position lies in [lo, hi]; near (lo) gets the top of the map.
/// `pos` is each pixel's depth on the slider's 0..1 track, infinite for sky; rows are `w` wide.
/// `out` must hold the previous output for Tunnel. Rows render in parallel.
#[allow(clippy::too_many_arguments)]
fn colorize(pos: &[f32], rgb: &[u8], w: usize, lo: f32, hi: f32, lut: &Lut, outside: Outside, fill: Fill, out: &mut Vec<u8>) {
    let prev = if outside.feeds_back() { std::mem::take(out) } else { Vec::new() };
    let (w, h) = (w.max(1), pos.len() / w.max(1));
    let span = (hi - lo).max(1e-6);
    let inside = |p: f32| p >= lo && p <= hi;
    let shade = |p: f32| lut[((1.0 - (p - lo) / span) * 255.0) as usize];
    let (cx, cy) = (fill.center[0] * w as f32, fill.center[1] * h as f32);
    let center = |j: usize| ((j % w) as f32 + 0.5 - cx, (j / w) as f32 + 0.5 - cy);
    let (sin, cos) = (fill.spin * fill.step).sin_cos();
    let z = (1.04 - 0.12 * fill.kick).powf(fill.step);
    let fade = (15.0f32 / 16.0).powf(fill.step);
    let fade = fade + (1.0 - fade) * fill.flash.unwrap_or(0.0); // a kick stops the tunnel fading
    let echo_fade = fill.flash.map_or(1.0, |f| 0.9 + 0.1 * f.min(1.0));
    let fd = 2.0 + fill.kick;
    let (dsin, dcos) = (4.0 * fill.spin).sin_cos();
    // One Droste level: where pixel j's content comes from in the copy shrunk by fd and turned by
    // Spin. Integer wrap: float rem_euclid is a slow fmod call and made Droste lag.
    let droste = |j: usize| {
        let (dx, dy) = center(j);
        let (dx, dy) = (dx * dcos - dy * dsin, dx * dsin + dy * dcos);
        let x = ((cx + dx * fd).floor() as i64).rem_euclid(w as i64) as usize;
        let y = ((cy + dy * fd).floor() as i64).rem_euclid(h as i64) as usize;
        y * w + x
    };
    let color = |i: usize| -> [u8; 3] {
        let p = pos[i];
        if inside(p) {
            return shade(p);
        }
        if p < fill.from {
            return [0; 3];
        }
        let px = [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]];
        match outside {
            Outside::Black => [0; 3],
            Outside::Dim => px.map(|v| v / 5),
            Outside::Original => px,
            Outside::Repeat if p.is_finite() => {
                let u = (p - lo) / span;
                let f = u - u.floor();
                let f = if (u.floor() as i64) % 2 != 0 { 1.0 - f } else { f };
                lut[((1.0 - f) * 255.0) as usize]
            }
            Outside::Repeat => [0; 3],
            Outside::Tunnel => {
                // Sampling farther out (z > 1) shrinks the last frame; a kick flips it into a burst outward.
                let (dx, dy) = center(i);
                let (x, y) = (cx + (dx * cos - dy * sin) * z, cy + (dx * sin + dy * cos) * z);
                if prev.len() == pos.len() * 3 && x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h {
                    let j = (y as usize * w + x as usize) * 3;
                    [prev[j], prev[j + 1], prev[j + 2]].map(|v| (v as f32 * fade) as u8) // fades with each echo
                } else {
                    [0; 3]
                }
            }
            Outside::Droste => {
                let mut j = i;
                // ponytail: 6 levels deep, then black; raise it if gaps show at high zoom.
                for _ in 0..6 {
                    j = droste(j);
                    if inside(pos[j]) {
                        return shade(pos[j]);
                    }
                }
                [0; 3]
            }
            Outside::DrosteEcho if prev.len() == pos.len() * 3 => {
                let j = droste(i) * 3;
                [prev[j], prev[j + 1], prev[j + 2]].map(|v| (v as f32 * echo_fade) as u8)
            }
            Outside::DrosteEcho => [0; 3],
        }
    };
    out.clear();
    out.resize(pos.len() * 3, 0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let rows = h.div_ceil(threads).max(1);
    let color = &color;
    std::thread::scope(|s| {
        for (k, chunk) in out.chunks_mut(rows * w * 3).enumerate() {
            s.spawn(move || {
                for (j, c) in chunk.chunks_exact_mut(3).enumerate() {
                    c.copy_from_slice(&color(k * rows * w + j));
                }
            });
        }
    });
}

/// Blurs the depth field (three box passes per axis ≈ Gaussian) so colors blend across object
/// edges. Sky (non-finite) doesn't bleed in and stays non-finite.
fn soften(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut val: Vec<f32> = src.iter().map(|&p| if p.is_finite() { p } else { 0.0 }).collect();
    let mut wt: Vec<f32> = src.iter().map(|&p| if p.is_finite() { 1.0 } else { 0.0 }).collect();
    let mut line = Vec::new();
    for buf in [&mut val, &mut wt] {
        for _ in 0..3 {
            for y in 0..h {
                box_line(buf, y * w, 1, w, radius, &mut line);
            }
            for x in 0..w {
                box_line(buf, x, w, h, radius, &mut line);
            }
        }
    }
    src.iter().zip(val.iter().zip(&wt)).map(|(&p, (&v, &m))| if p.is_finite() && m > 1e-6 { v / m } else { p }).collect()
}

/// Running-mean blur of one row or column, window [i-r, i+r] shrunk at the edges.
fn box_line(buf: &mut [f32], start: usize, stride: usize, len: usize, r: usize, line: &mut Vec<f32>) {
    line.clear();
    line.extend((0..len).map(|i| buf[start + i * stride]));
    let first = (r + 1).min(len);
    let mut sum: f64 = line[..first].iter().map(|&v| v as f64).sum();
    let mut count = first;
    for i in 0..len {
        buf[start + i * stride] = (sum / count as f64) as f32;
        if i + r + 1 < len {
            sum += line[i + r + 1] as f64;
            count += 1;
        }
        if i >= r {
            sum -= line[i - r] as f64;
            count -= 1;
        }
    }
}

enum Pass {
    Low,
    Band,
    High,
}

/// One RBJ-cookbook biquad filter.
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [f32; 2],
}

impl Biquad {
    fn new(pass: Pass, hz: f32, q: f32, rate: f32) -> Biquad {
        let (sin, cos) = (std::f32::consts::TAU * hz / rate).sin_cos();
        let alpha = sin / (2.0 * q);
        let b = match pass {
            Pass::Low => [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0],
            Pass::Band => [alpha, 0.0, -alpha], // 0 dB at the center
            Pass::High => [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
        };
        let a0 = 1.0 + alpha;
        Biquad { b: b.map(|v| v / a0), a: [-2.0 * cos / a0, (1.0 - alpha) / a0], z: [0.0; 2] }
    }

    fn run(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Splits samples into low (<150 Hz), mid (~250 Hz–2 kHz) and high (>3 kHz) loudness, each 0..1
/// relative to its own recent peak, so quiet and loud tracks both drive the full range.
struct Meter {
    bands: [Biquad; 3],
    peak: [f32; 3],
    fall: f32,
}

impl Meter {
    fn new(rate: f32) -> Meter {
        let bands = [
            Biquad::new(Pass::Low, 150.0, 0.707, rate),
            Biquad::new(Pass::Band, 700.0, 0.7, rate),
            Biquad::new(Pass::High, 3000.0, 0.707, rate),
        ];
        let fall = (-1.0 / (4.0 * rate)).exp(); // the auto-gain peak halves in about 3 s
        Meter { bands, peak: [0.0; 3], fall }
    }

    /// Returns [low, mid, high] for one sample.
    fn push(&mut self, x: f32) -> [f32; 3] {
        // ponytail: floor at -40 dBFS so silence isn't boosted into noise; lower it if quiet sources go dead.
        std::array::from_fn(|i| {
            let v = self.bands[i].run(x).abs();
            self.peak[i] = v.max(self.peak[i] * self.fall).max(0.01);
            v / self.peak[i]
        })
    }
}

/// System audio captured while recording, padded with silence where loopback sent nothing
/// (it sends no packets while the PC is silent), so it stays in step with the clock and the video.
struct Tape {
    start: Instant,
    rate: u32,
    channels: usize,
    samples: Vec<f32>,
}

impl Tape {
    /// Pads silence so that, after `incoming` more samples, the tape reaches `now` seconds.
    fn catch_up(&mut self, now: f64, incoming: usize) {
        let target = ((now * self.rate as f64) as usize * self.channels).saturating_sub(incoming);
        // ponytail: 100 ms of slack so ordinary callback jitter doesn't insert gaps.
        if target > self.samples.len() + self.rate as usize / 10 * self.channels {
            self.samples.resize(target, 0.0);
        }
    }
}

/// Captures what the PC is playing (WASAPI loopback on the default output) and publishes the
/// loudest [low, mid, high] since the UI last looked. With `record_from`, it also keeps every sample.
struct Audio {
    _stream: cpal::Stream,
    peaks: Arc<[AtomicU32; 3]>,
    tape: Option<Arc<Mutex<Tape>>>,
}

impl Audio {
    fn start(record_from: Option<Instant>) -> Result<Audio, String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        let device = cpal::default_host().default_output_device().ok_or("no audio output device")?;
        let config = device.default_output_config().map_err(|e| e.to_string())?;
        if config.sample_format() != cpal::SampleFormat::F32 {
            return Err(format!("unsupported audio format {:?}", config.sample_format()));
        }
        let channels = config.channels().max(1) as usize;
        let mut meter = Meter::new(config.sample_rate() as f32);
        let peaks = Arc::new([AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)]);
        let out = peaks.clone();
        let tape = record_from.map(|start| {
            Arc::new(Mutex::new(Tape { start, rate: config.sample_rate(), channels, samples: Vec::new() }))
        });
        let tape_in = tape.clone();
        // An input stream on an output device is cpal's loopback capture on Windows.
        let stream = device
            .build_input_stream(
                config.config(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let mut top = [0f32; 3];
                    for frame in data.chunks(channels) {
                        let v = meter.push(frame.iter().sum::<f32>() / channels as f32);
                        top = std::array::from_fn(|i| top[i].max(v[i]));
                    }
                    for (slot, v) in out.iter().zip(top) {
                        slot.fetch_max(v.to_bits(), Ordering::Relaxed); // non-negative f32 bits sort like the floats
                    }
                    if let Some(t) = &tape_in {
                        let mut t = t.lock().unwrap();
                        let now = t.start.elapsed().as_secs_f64();
                        t.catch_up(now, data.len());
                        t.samples.extend_from_slice(data);
                    }
                },
                |_| {},
                None,
            )
            .map_err(|e| e.to_string())?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(Audio { _stream: stream, peaks, tape })
    }

    /// Takes the peaks since the last call; zeros if nothing played (loopback sends no silence).
    fn take(&self) -> [f32; 3] {
        std::array::from_fn(|i| f32::from_bits(self.peaks[i].swap(0, Ordering::Relaxed)))
    }
}

struct Media {
    path: PathBuf,
    w: usize,
    h: usize,
    frames: usize,
    fps: f32,
    rgb: Vec<u8>,
    /// Per pixel, depth mapped onto the slider track: log scale from dmin (0) to dmax (1).
    pos: Vec<f32>,
    dmin: f32,
    dmax: f32,
}

impl Media {
    fn depth_at(&self, p: f32) -> f32 {
        self.dmin * (self.dmax / self.dmin).powf(p)
    }

    fn load(path: PathBuf, dir: &Path) -> Result<Media, String> {
        let meta = std::fs::read_to_string(dir.join("meta.txt")).map_err(|e| e.to_string())?;
        let v: Vec<f32> = meta.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        let [w, h, frames, fps] = v[..] else { return Err(format!("bad meta.txt: {meta}")) };
        let (w, h, frames) = (w as usize, h as usize, frames as usize);
        let rgb = std::fs::read(dir.join("rgb.bin")).map_err(|e| e.to_string())?;
        let raw = std::fs::read(dir.join("depth.bin")).map_err(|e| e.to_string())?;
        let n = w * h * frames;
        if rgb.len() != n * 3 || raw.len() != n * 4 {
            return Err("worker output has the wrong size".into());
        }
        let depth: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();

        // Track bounds from the 1st..99th percentile of finite depth; sky and outliers would squash it.
        let mut sample: Vec<f32> = depth.iter().step_by(7).copied().filter(|d| d.is_finite() && *d > 0.0).collect();
        sample.sort_by(f32::total_cmp);
        let (mut dmin, mut dmax) = match sample.len() {
            0 => (1.0, 10.0),
            k => (sample[k / 100], sample[k * 99 / 100]),
        };
        dmin = dmin.max(0.01);
        dmax = dmax.max(dmin * 1.5);
        let scale = (dmax / dmin).ln();
        let pos = depth
            .iter()
            .map(|&d| if d.is_finite() && d > 0.0 { ((d / dmin).ln() / scale).clamp(0.0, 1.0) } else { f32::INFINITY })
            .collect();
        Ok(Media { path, w, h, frames, fps, rgb, pos, dmin, dmax })
    }
}

enum Msg {
    Status(String),
    Done(Media),
    Exported(PathBuf),
    /// A finished recording, still in its temp folder.
    Recorded(PathBuf),
    Failed(String),
}

/// Softness 1.0 blurs over 4% of the image's long side.
fn soft_radius(softness: f32, m: &Media) -> usize {
    (softness * 0.04 * m.w.max(m.h) as f32).round() as usize
}

/// Every `s`-th pixel of every `s`-th row (each pixel `per` values wide), plus the new size.
fn decimate<T: Copy>(src: &[T], w: usize, h: usize, s: usize, per: usize) -> (Vec<T>, usize, usize) {
    let mut out = Vec::with_capacity(w.div_ceil(s) * h.div_ceil(s) * per);
    for y in (0..h).step_by(s) {
        for x in (0..w).step_by(s) {
            let i = (y * w + x) * per;
            out.extend_from_slice(&src[i..i + per]);
        }
    }
    (out, w.div_ceil(s), h.div_ceil(s))
}

fn ffmpeg() -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-loglevel", "error"]).stdout(Stdio::null()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

const RECORD_FPS: f64 = 60.0;

/// The best H.264 encoder here for w×h: NVENC at its highest-quality preset (keeps up live at full
/// resolution and 60 fps), else x264 at a near-transparent quality. NVENC rejects tiny frames.
fn encoder_args(w: usize, h: usize) -> &'static [&'static str] {
    static NVENC: OnceLock<bool> = OnceLock::new();
    let nvenc = *NVENC.get_or_init(|| {
        let probe = ffmpeg().args(["-f", "lavfi", "-i", "color=s=256x256", "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"]).output();
        probe.is_ok_and(|o| o.status.success())
    });
    if nvenc && w.min(h) >= 256 {
        &["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "14", "-b:v", "0"]
    } else {
        &["-c:v", "libx264", "-preset", "veryfast", "-crf", "14"]
    }
}

/// Nearest-neighbour enlargement of a `vw`-wide image decimated by `p` back to w×h RGB.
fn upscale(src: &[u8], vw: usize, p: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let j = ((y / p) * vw + x / p) * 3;
            out.extend_from_slice(&src[j..j + 3]);
        }
    }
    out
}

/// Writes w×h RGB as a PNG (lossless) or JPEG (top quality), picked by `out`'s extension.
fn save_image(rgb: &[u8], w: usize, h: usize, out: &Path) -> Msg {
    let jpeg = out.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"));
    let mut cmd = ffmpeg();
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-i", "-", "-frames:v", "1", "-update", "1"]);
    if jpeg {
        cmd.args(["-q:v", "1", "-pix_fmt", "yuvj444p"]);
    }
    let child = cmd.arg(out).stdin(Stdio::piped()).spawn();
    let Ok(mut child) = child else {
        return Msg::Failed("ffmpeg not found on PATH. Install it with: winget install Gyan.FFmpeg".into());
    };
    let _ = child.stdin.take().unwrap().write_all(rgb);
    match child.wait_with_output() {
        Ok(o) if o.status.success() => Msg::Exported(out.to_path_buf()),
        Ok(o) => Msg::Failed(format!("Could not save image: {}", String::from_utf8_lossy(&o.stderr).trim())),
        Err(e) => Msg::Failed(format!("Could not save image: {e}")),
    }
}

/// Moves a finished recording where the user chose, or leaves it in the temp folder if they cancelled.
fn keep_recording(tmp: &Path, out: Option<PathBuf>) -> Msg {
    let Some(out) = out else {
        return Msg::Failed(format!("Not saved. The recording is still at {}", tmp.display()));
    };
    match std::fs::rename(tmp, &out).or_else(|_| std::fs::copy(tmp, &out).map(|_| ())) {
        Ok(()) => {
            if let Some(dir) = tmp.parent() {
                let _ = std::fs::remove_dir_all(dir);
            }
            Msg::Exported(out)
        }
        Err(e) => Msg::Failed(format!("Could not save to {} ({e}). The recording is still at {}", out.display(), tmp.display())),
    }
}

/// Records the depth view live at full resolution together with the system audio. The UI drops
/// each new frame into `latest`; a worker writes whatever is there at a steady 60 fps (repeating it
/// if nothing new came), so the video's length always matches the clock and the audio.
struct Recorder {
    start: Instant,
    latest: Arc<Mutex<Vec<u8>>>,
    stop: Arc<AtomicBool>,
    audio: Option<Audio>,
    done: mpsc::Receiver<Msg>,
}

impl Recorder {
    /// Starts recording w×h RGB frames. The second value is why audio is missing, if it is.
    fn start(w: usize, h: usize, ctx: egui::Context) -> Result<(Recorder, Option<String>), String> {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("depthfilter-rec-{stamp}"));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let child = ffmpeg()
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &RECORD_FPS.to_string(), "-i", "-"])
            .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
            .args(encoder_args(w, h))
            .args(["-pix_fmt", "yuv420p"])
            .arg(dir.join("video.mp4"))
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|_| "ffmpeg not found on PATH. Install it with: winget install Gyan.FFmpeg".to_string())?;
        let start = Instant::now();
        let (audio, missing) = match Audio::start(Some(start)) {
            Ok(a) => (Some(a), None),
            Err(e) => (None, Some(e)),
        };
        let tape = audio.as_ref().and_then(|a| a.tape.clone());
        let latest = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, done) = mpsc::channel();
        let (l, st) = (latest.clone(), stop.clone());
        std::thread::spawn(move || {
            let out = dir.join("recording.mp4");
            let result = record(child, w * h * 3, &l, &st, start, tape, &dir, &out);
            if result.is_err() {
                let _ = std::fs::remove_dir_all(&dir);
            }
            let _ = tx.send(match result {
                Ok(()) => Msg::Recorded(out),
                Err(e) => Msg::Failed(format!("Recording failed: {e}")),
            });
            ctx.request_repaint();
        });
        Ok((Recorder { start, latest, stop, audio, done }, missing))
    }

    /// Stops capturing; the returned channel reports once the MP4 is saved.
    fn stop(self) -> mpsc::Receiver<Msg> {
        self.stop.store(true, Ordering::Relaxed);
        drop(self.audio);
        self.done
    }
}

/// The recording worker: feeds frames to ffmpeg until stopped, then muxes video and audio into `out`.
/// Until a frame of `len` bytes arrives (or if one has the wrong size), it writes black.
#[allow(clippy::too_many_arguments)]
fn record(
    mut child: std::process::Child,
    len: usize,
    latest: &Mutex<Vec<u8>>,
    stop: &AtomicBool,
    start: Instant,
    tape: Option<Arc<Mutex<Tape>>>,
    dir: &Path,
    out: &Path,
) -> Result<(), String> {
    let mut stdin = child.stdin.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });
    let (mut frame, mut written) = (vec![0u8; len], 0u64);
    let secs = 'feed: loop {
        let done = stop.load(Ordering::Relaxed);
        let now = start.elapsed().as_secs_f64();
        let due = (now * RECORD_FPS) as u64;
        if written < due {
            let l = latest.lock().unwrap();
            if l.len() == len {
                frame.clone_from(&l);
            }
        }
        while written < due {
            if stdin.write_all(&frame).is_err() {
                break 'feed now; // ffmpeg quit; its error is reported below
            }
            written += 1;
        }
        if done {
            break now;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    drop(stdin);
    let ok = child.wait().map(|s| s.success()).unwrap_or(false);
    let err = err_thread.join().unwrap_or_default();
    if !ok {
        return Err(err.trim().to_string());
    }

    let mut mux = ffmpeg();
    mux.arg("-i").arg(dir.join("video.mp4"));
    if let Some(tape) = tape {
        let mut t = tape.lock().unwrap();
        t.catch_up(secs, 0);
        let raw = dir.join("audio.f32");
        let bytes: Vec<u8> = t.samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&raw, bytes).map_err(|e| e.to_string())?;
        mux.args(["-f", "f32le", "-ar", &t.rate.to_string(), "-ac", &t.channels.to_string(), "-i"]).arg(raw);
        mux.args(["-c:a", "aac", "-b:a", "192k"]);
    }
    let result = mux.args(["-c:v", "copy", "-movflags", "+faststart"]).arg(out).output().map_err(|e| e.to_string())?;
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).trim().to_string());
    }
    let _ = std::fs::remove_file(dir.join("video.mp4"));
    let _ = std::fs::remove_file(dir.join("audio.f32"));
    Ok(())
}

fn run_job(path: PathBuf, model: &'static str, tx: mpsc::Sender<Msg>, ctx: egui::Context) {
    let send = |m: Msg| {
        let _ = tx.send(m);
        ctx.request_repaint();
    };
    let python = Path::new(ROOT).join(".venv/Scripts/python.exe");
    let script = Path::new(ROOT).join("depth_worker.py");
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("depthfilter-{stamp}"));

    let mut cmd = Command::new(&python);
    cmd.arg("-u").arg(&script).arg(&path).arg(model).arg(&dir);
    cmd.env("PYTHONUTF8", "1").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return send(Msg::Failed(format!("Could not start {}: {e}", python.display()))),
    };

    // Drain stderr on its own thread (tqdm download bars live there), keeping the tail for errors.
    let tail = Arc::new(Mutex::new(VecDeque::<String>::new()));
    let mut stderr = child.stderr.take().unwrap();
    let err_thread = {
        let (tail, tx, ctx) = (tail.clone(), tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut byte = [0u8; 1];
            while stderr.read(&mut byte).map(|n| n > 0).unwrap_or(false) {
                if byte[0] != b'\r' && byte[0] != b'\n' {
                    buf.push(byte[0]);
                    continue;
                }
                let line = String::from_utf8_lossy(&buf).trim().to_string();
                buf.clear();
                if line.is_empty() {
                    continue;
                }
                if line.contains("%|") {
                    let pct = line.split('%').next().unwrap_or("").trim();
                    let _ = tx.send(Msg::Status(format!("Downloading model weights… {pct}%")));
                    ctx.request_repaint();
                }
                let mut t = tail.lock().unwrap();
                t.push_back(line);
                if t.len() > 30 {
                    t.pop_front();
                }
            }
        })
    };

    for line in BufReader::new(child.stdout.take().unwrap()).lines().map_while(Result::ok) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["status", "loading", m] => send(Msg::Status(format!("Loading {m}…"))),
            ["status", "inferring"] => send(Msg::Status("Estimating depth…".into())),
            ["progress", a, b] if *b != "1" => send(Msg::Status(format!("Estimating depth… frame {a}/{b}"))),
            _ => {}
        }
    }
    let ok = child.wait().map(|s| s.success()).unwrap_or(false);
    let _ = err_thread.join();
    if !ok {
        let t = tail.lock().unwrap();
        let msg: Vec<&str> = t.iter().rev().filter(|l| !l.contains("%|")).take(3).map(|s| s.as_str()).collect();
        let msg: Vec<&str> = msg.into_iter().rev().collect();
        let _ = std::fs::remove_dir_all(&dir);
        return send(Msg::Failed(format!("Depth model failed: {}", msg.join(" | "))));
    }
    send(Msg::Status("Loading result…".into()));
    let result = Media::load(path, &dir);
    let _ = std::fs::remove_dir_all(&dir);
    send(match result {
        Ok(m) => Msg::Done(m),
        Err(e) => Msg::Failed(e),
    });
}

#[derive(Clone, Copy, PartialEq)]
enum Grab {
    None,
    Lo,
    Hi,
    Band,
}

/// One track, two handles; drag a handle to resize the range, drag the band between them to move it.
fn range_slider(ui: &mut egui::Ui, lo: &mut f32, hi: &mut f32, grab: &mut Grab, lut: &Lut) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 30.0), egui::Sense::click_and_drag());
    let track = rect.shrink2(egui::vec2(10.0, 0.0));
    let x_of = |p: f32| track.left() + p * track.width();
    let p_of = |x: f32| ((x - track.left()) / track.width()).clamp(0.0, 1.0);
    let (before_lo, before_hi) = (*lo, *hi);

    if let Some(ptr) = resp.interact_pointer_pos() {
        let (dl, dh) = ((ptr.x - x_of(*lo)).abs(), (ptr.x - x_of(*hi)).abs());
        let nearest = if dl < dh || (dl == dh && ptr.x < x_of(*lo)) { Grab::Lo } else { Grab::Hi };
        if resp.drag_started() {
            let inside = ptr.x > x_of(*lo) && ptr.x < x_of(*hi);
            *grab = if dl.min(dh) > 12.0 && inside { Grab::Band } else { nearest };
        }
        if resp.clicked() {
            *grab = nearest;
        }
        match *grab {
            Grab::Lo => *lo = p_of(ptr.x).min(*hi),
            Grab::Hi => *hi = p_of(ptr.x).max(*lo),
            Grab::Band => {
                let d = (resp.drag_delta().x / track.width()).clamp(-*lo, 1.0 - *hi);
                *lo += d;
                *hi += d;
            }
            Grab::None => {}
        }
    }
    if resp.drag_stopped() || resp.clicked() {
        *grab = Grab::None;
    }

    let painter = ui.painter();
    let mid = rect.center().y;
    let bar = |a: f32, b: f32| egui::Rect::from_min_max(egui::pos2(a, mid - 6.0), egui::pos2(b, mid + 6.0));
    painter.rect_filled(bar(track.left(), track.right()), 6.0, ui.visuals().extreme_bg_color);
    let segments = 64;
    let (xl, xh) = (x_of(*lo), x_of(*hi));
    for s in 0..segments {
        let (a, b) = (s as f32 / segments as f32, (s + 1) as f32 / segments as f32);
        let c = lut[((1.0 - a) * 255.0) as usize];
        painter.rect_filled(bar(xl + a * (xh - xl), xl + b * (xh - xl) + 0.5), 0.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
    }
    let stroke = egui::Stroke::new(2.0, ui.visuals().strong_text_color());
    for x in [xl, xh] {
        painter.circle(egui::pos2(x, mid), 9.0, egui::Color32::WHITE, stroke);
    }
    if resp.hovered() || *grab != Grab::None {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    *lo != before_lo || *hi != before_hi
}

struct App {
    media: Option<Arc<Media>>,
    job: Option<mpsc::Receiver<Msg>>,
    status: String,
    model: usize,
    color: usize,
    reverse: bool,
    outside: Outside,
    lo: f32,
    hi: f32,
    grab: Grab,
    sweeping: bool,
    sweep_speed: f32,
    color_shift: f32,
    softness: f32,
    soft_pos: Vec<f32>,
    soft_key: Option<(usize, u32, usize)>,
    /// Preview pixels are every `preview`-th source pixel; 1 is full resolution.
    preview: usize,
    view_rgb: Vec<u8>,
    view_size: [usize; 2],
    recorder: Option<Recorder>,
    frame: usize,
    playing: bool,
    play_clock: f64,
    orig_tex: Option<egui::TextureHandle>,
    depth_tex: Option<egui::TextureHandle>,
    shown_frame: Option<usize>,
    render_key: Option<((usize, u32, u32, usize, bool, u8, u32, u32, usize), Fill)>,
    scratch: Vec<u8>,
    audio: Option<Audio>,
    react: f32,
    /// [low, mid, high] with a short release, 0..1.
    env: [f32; 3],
    fx: AudioFx,
    center: [f32; 2],
    fill_from: f32,
    clock: f32,
    /// Which of [low, mid, high] drive the audio effects.
    bands: [bool; 3],
}

/// Which parts of the look the audio drives; any mix.
struct AudioFx {
    range: bool,
    flow: bool,
    zoom: bool,
    spin: bool,
    wobble: bool,
    flash: bool,
}

impl App {
    fn new(start: Option<PathBuf>, ctx: &egui::Context) -> Self {
        let mut app = App {
            media: None,
            job: None,
            status: "Open an image or video, or drop one on the window.".into(),
            model: 3,
            color: 0,
            reverse: false,
            outside: Outside::Tunnel,
            lo: 0.0,
            hi: 1.0,
            grab: Grab::None,
            sweeping: false,
            sweep_speed: 0.25,
            color_shift: 0.0,
            softness: 0.3,
            soft_pos: Vec::new(),
            soft_key: None,
            preview: 1,
            view_rgb: Vec::new(),
            view_size: [0, 0],
            recorder: None,
            frame: 0,
            playing: false,
            play_clock: 0.0,
            orig_tex: None,
            depth_tex: None,
            shown_frame: None,
            render_key: None,
            scratch: Vec::new(),
            audio: None,
            react: 0.7,
            env: [0.0; 3],
            fx: AudioFx { range: true, flow: true, zoom: true, spin: false, wobble: false, flash: true },
            center: [0.5, 0.5],
            fill_from: 0.0,
            clock: 0.0,
            bands: [true, false, false],
        };
        std::thread::spawn(|| encoder_args(1920, 1080)); // probe NVENC now, not when Record is clicked
        if let Some(p) = start {
            app.start(p, ctx);
        }
        app
    }

    /// The range actually drawn. With audio on, the far edge falls back toward near when the bass
    /// is quiet and springs out on each kick, so beats push color out through the scene.
    fn live_range(&self) -> (f32, f32) {
        if self.audio.is_none() || !self.fx.range {
            return (self.lo, self.hi);
        }
        let reach = 1.0 - self.react * 0.85 * (1.0 - self.signal());
        (self.lo, self.lo + (self.hi - self.lo) * reach)
    }

    /// The loudest of the chosen bands, 0..1; what every audio effect follows.
    fn signal(&self) -> f32 {
        (0..3).filter(|&i| self.bands[i]).map(|i| self.env[i]).fold(0.0, f32::max)
    }

    /// The look as `key value` lines, for Save settings.
    fn settings(&self) -> String {
        let b = |v: bool| v as u8;
        let outside = OUTSIDE.iter().find(|o| o.1 == self.outside).map_or("", |o| o.0);
        let (fx, bands) = (&self.fx, self.bands);
        [
            format!("colors {}", COLORS[self.color].0),
            format!("reverse {}", b(self.reverse)),
            format!("outside {outside}"),
            format!("range {} {}", self.lo, self.hi),
            format!("sweep {} {} {}", b(self.sweeping), self.sweep_speed, self.color_shift),
            format!("softness {}", self.softness),
            format!("fill {} {} {}", self.fill_from, self.center[0], self.center[1]),
            format!("preview {}", self.preview),
            format!("react {}", self.react),
            format!("bands {} {} {}", b(bands[0]), b(bands[1]), b(bands[2])),
            format!("effects {} {} {} {} {} {}", b(fx.range), b(fx.flow), b(fx.zoom), b(fx.spin), b(fx.wobble), b(fx.flash)),
        ]
        .join("\n")
            + "\n"
    }

    /// Applies what `settings` wrote; unknown or malformed lines are skipped.
    fn load_settings(&mut self, text: &str) {
        for line in text.lines() {
            let Some((key, rest)) = line.trim().split_once(' ') else { continue };
            let f: Vec<f32> = rest.split_whitespace().filter_map(|v| v.parse().ok()).collect();
            let on = |i: usize| f[i] != 0.0;
            match (key, f.len()) {
                ("colors", _) => self.color = COLORS.iter().position(|c| c.0 == rest).unwrap_or(self.color),
                ("outside", _) => self.outside = OUTSIDE.iter().find(|o| o.0 == rest).map_or(self.outside, |o| o.1),
                ("reverse", 1) => self.reverse = on(0),
                ("range", 2) => (self.lo, self.hi) = (f[0].clamp(0.0, 1.0), f[1].clamp(f[0].clamp(0.0, 1.0), 1.0)),
                ("sweep", 3) => (self.sweeping, self.sweep_speed, self.color_shift) = (on(0), f[1].clamp(0.02, 2.0), f[2].rem_euclid(1.0)),
                ("softness", 1) => self.softness = f[0].clamp(0.0, 1.0),
                ("fill", 3) => (self.fill_from, self.center) = (f[0].clamp(0.0, 1.0), [f[1].clamp(0.0, 1.0), f[2].clamp(0.0, 1.0)]),
                ("preview", 1) => self.preview = (f[0] as usize).clamp(1, 4),
                ("react", 1) => self.react = f[0].clamp(0.0, 1.0),
                ("bands", 3) if f.iter().any(|v| *v != 0.0) => self.bands = [on(0), on(1), on(2)],
                // Files from before Flash existed have five values.
                ("effects", n @ (5 | 6)) => {
                    let flash = if n == 6 { on(5) } else { self.fx.flash };
                    self.fx = AudioFx { range: on(0), flow: on(1), zoom: on(2), spin: on(3), wobble: on(4), flash };
                }
                _ => {}
            }
        }
    }

    fn save_settings_file(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("DepthFilter settings", &["depthfilter"]).set_file_name("look.depthfilter").save_file() else {
            return;
        };
        self.status = match std::fs::write(&path, self.settings()) {
            Ok(()) => format!("Saved settings to {}", path.display()),
            Err(e) => format!("Could not save settings: {e}"),
        };
    }

    fn load_settings_file(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("DepthFilter settings", &["depthfilter"]).pick_file() else {
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                self.load_settings(&text);
                self.status = format!("Loaded settings from {}", path.display());
            }
            Err(e) => self.status = format!("Could not load settings: {e}"),
        }
    }

    fn busy(&self) -> bool {
        self.job.is_some() || self.recorder.is_some()
    }

    fn start(&mut self, path: PathBuf, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let model = MODELS[self.model].1;
        let ctx = ctx.clone();
        self.status = format!("Starting {model}…");
        std::thread::spawn(move || run_job(path, model, tx, ctx));
        self.job = Some(rx);
    }

    /// The depth view as it is now, rendered again at full resolution. Tunnel and Droste echo use the
    /// shown frame, scaled up, as their previous frame: the first echo is sharp, deeper ones come
    /// from the preview.
    fn capture_frame(&self) -> Option<(Vec<u8>, usize, usize)> {
        let (m, (key, fill)) = (self.media.as_ref()?, self.render_key?);
        let p = key.8; // the preview divisor the shown frame was rendered at
        let mut out = self.scratch.clone();
        if p > 1 {
            let n = m.w * m.h;
            let range = self.frame * n..(self.frame + 1) * n;
            let soft = soften(&m.pos[range.clone()], m.w, m.h, soft_radius(self.softness, m));
            out = upscale(&self.scratch, self.view_size[0], p, m.w, m.h);
            let (lo, hi) = (f32::from_bits(key.1), f32::from_bits(key.2));
            let lut = make_lut(COLORS[self.color].1, self.reverse, self.color_shift);
            let fill = Fill { step: 1.0, ..fill };
            colorize(&soft, &m.rgb[range.start * 3..range.end * 3], m.w, lo, hi, &lut, self.outside, fill, &mut out);
        }
        Some((out, m.w, m.h))
    }

    fn capture(&mut self, ctx: &egui::Context) {
        let Some((rgb, w, h)) = self.capture_frame() else { return };
        let stem = self.media.as_ref().and_then(|m| m.path.file_stem()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let Some(out) = rfd::FileDialog::new()
            .set_title("Save image")
            .add_filter("PNG image", &["png"])
            .add_filter("JPEG image", &["jpg", "jpeg"])
            .set_file_name(format!("{stem}-depthfilter.png"))
            .save_file()
        else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(save_image(&rgb, w, h, &out));
            ctx.request_repaint();
        });
        self.status = "Saving image…".into();
        self.job = Some(rx);
    }

    fn toggle_record(&mut self, ctx: &egui::Context) {
        let Some(m) = &self.media else { return };
        if let Some(r) = self.recorder.take() {
            let done = r.stop();
            // Ask for name and place now; the worker finishes the file meanwhile.
            let stem = m.path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let out = rfd::FileDialog::new()
                .set_title("Save recording")
                .add_filter("MP4 video", &["mp4"])
                .set_file_name(format!("{stem}-depthfilter.mp4"))
                .save_file();
            let (tx, rx) = mpsc::channel();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let msg = match done.recv() {
                    Ok(Msg::Recorded(tmp)) => keep_recording(&tmp, out),
                    Ok(other) => other,
                    Err(_) => Msg::Failed("Recording failed: the recorder stopped unexpectedly".into()),
                };
                let _ = tx.send(msg);
                ctx.request_repaint();
            });
            self.status = "Saving recording…".into();
            self.job = Some(rx);
            return;
        }
        if self.busy() {
            return;
        }
        // Always full resolution, whatever the preview size.
        match Recorder::start(m.w, m.h, ctx.clone()) {
            Ok((r, missing)) => {
                if let Some(e) = missing {
                    self.status = format!("Recording without audio: {e}");
                }
                self.recorder = Some(r);
            }
            Err(e) => self.status = e,
        }
    }

    fn poll_job(&mut self) {
        let Some(rx) = &self.job else { return };
        while let Ok(msg) = rx.try_recv() {
            match msg {
                Msg::Status(s) => self.status = s,
                Msg::Exported(p) | Msg::Recorded(p) => {
                    self.status = format!("Saved {}", p.display());
                    self.job = None;
                    return;
                }
                Msg::Failed(e) => {
                    self.status = e;
                    self.job = None;
                    return;
                }
                Msg::Done(m) => {
                    let name = m.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    self.status = format!(
                        "{name}: {}×{}, {} frame(s), depth {:.2} m – {:.2} m (1st–99th pct), model {}",
                        m.w, m.h, m.frames, m.dmin, m.dmax, MODELS[self.model].1
                    );
                    self.media = Some(Arc::new(m));
                    self.frame = 0;
                    self.playing = false;
                    self.shown_frame = None;
                    self.render_key = None;
                    self.soft_key = None;
                    self.job = None;
                    return;
                }
            }
        }
    }

    fn update_textures(&mut self, ctx: &egui::Context) {
        let (lo, hi) = self.live_range();
        let kick = if self.audio.is_some() { self.react * self.signal() } else { 0.0 };
        let preview = if self.recorder.is_some() { 1 } else { self.preview };
        let wob = if self.fx.wobble { 0.08 * kick } else { 0.0 };
        let fill = Fill {
            center: [self.center[0] + wob * (self.clock * 1.7).cos(), self.center[1] + wob * (self.clock * 2.3).sin()],
            from: self.fill_from,
            kick: if self.fx.zoom { kick } else { 0.0 },
            spin: if self.fx.spin { 0.06 * kick } else { 0.0 },
            flash: self.fx.flash.then_some(kick),
            // Only Tunnel uses it; elsewhere a changing value would force needless redraws.
            step: if self.outside == Outside::Tunnel { ctx.input(|i| i.stable_dt).min(0.1) * 60.0 } else { 1.0 },
        };
        let Some(m) = &self.media else { return };
        let n = m.w * m.h;
        let range = self.frame * n..(self.frame + 1) * n;
        if self.shown_frame != Some(self.frame) {
            let img = egui::ColorImage::from_rgb([m.w, m.h], &m.rgb[range.start * 3..range.end * 3]);
            match &mut self.orig_tex {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => self.orig_tex = Some(ctx.load_texture("orig", img, egui::TextureOptions::LINEAR)),
            }
            self.shown_frame = Some(self.frame);
        }
        let soft_key = (self.frame, self.softness.to_bits(), preview);
        if self.soft_key != Some(soft_key) {
            // Blur at full resolution so softness looks the same at every preview size.
            let soft = soften(&m.pos[range.clone()], m.w, m.h, soft_radius(self.softness, m));
            let (pos, w, h) = decimate(&soft, m.w, m.h, preview, 1);
            (self.soft_pos, self.view_size) = (pos, [w, h]);
            self.view_rgb = decimate(&m.rgb[range.start * 3..range.end * 3], m.w, m.h, preview, 3).0;
            self.soft_key = Some(soft_key);
        }
        let key = (self.frame, lo.to_bits(), hi.to_bits(), self.color, self.reverse, self.outside as u8, self.color_shift.to_bits(), self.softness.to_bits(), preview);
        if self.render_key != Some((key, fill)) || self.outside.feeds_back() {
            let lut = make_lut(COLORS[self.color].1, self.reverse, self.color_shift);
            colorize(
                &self.soft_pos,
                &self.view_rgb,
                self.view_size[0],
                lo,
                hi,
                &lut,
                self.outside,
                fill,
                &mut self.scratch,
            );
            if let Some(r) = &self.recorder {
                r.latest.lock().unwrap().clone_from(&self.scratch);
            }
            let img = egui::ColorImage::from_rgb(self.view_size, &self.scratch);
            match &mut self.depth_tex {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => self.depth_tex = Some(ctx.load_texture("depth", img, egui::TextureOptions::LINEAR)),
            }
            self.render_key = Some((key, fill));
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_job();
        if self.busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        if let Some(p) = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).find(|p| !p.as_os_str().is_empty())) {
            self.start(p, &ctx);
        }

        let dt = ctx.input(|i| i.stable_dt).min(0.1);
        self.clock = (self.clock + dt) % 1000.0;
        if let Some(a) = &self.audio {
            let (now, fall) = (a.take(), (-dt / 0.15).exp());
            // Cubed for contrast: a sustained bassline sits near 0.45 between kicks, which barely moved anything.
            self.env = std::array::from_fn(|i| now[i].powi(3).max(self.env[i] * fall));
            ctx.request_repaint();
        }
        // Audio speeds the sweep with loudness; stopping the sweep stops the colors, audio or not.
        let drive = if self.audio.is_some() && self.fx.flow { 4.0 * self.react * self.signal() } else { 0.0 };
        if self.sweeping {
            self.color_shift = (self.color_shift + dt * self.sweep_speed * (1.0 + drive)) % 1.0;
            ctx.request_repaint();
        }
        if let (true, Some(m)) = (self.playing, &self.media) {
            self.play_clock += dt as f64 * m.fps as f64;
            let steps = self.play_clock.floor() as usize;
            self.play_clock -= steps as f64;
            self.frame = (self.frame + steps) % m.frames;
            ctx.request_repaint();
        }

        if self.outside.feeds_back() && self.media.is_some() {
            ctx.request_repaint();
        }
        if let Some(r) = &self.recorder {
            let t = r.start.elapsed().as_secs();
            self.status = format!("● Recording {}:{:02}  (click Stop to save)", t / 60, t % 60);
        }
        let lut = make_lut(COLORS[self.color].1, self.reverse, self.color_shift);

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let recording = self.recorder.is_some();
                let record = ui
                    .add_enabled(self.media.is_some() && (recording || !self.busy()), egui::Button::new(if recording { "⏹ Stop" } else { "⏺ Record" }))
                    .on_hover_text("Records the depth view live at full resolution and 60 fps, with whatever the PC is playing. Everything you change while recording is captured; on Stop you choose the name and folder.");
                if record.clicked() {
                    self.toggle_record(&ctx);
                }
                let capture = ui
                    .add_enabled(self.media.is_some() && self.job.is_none(), egui::Button::new("📷 Capture"))
                    .on_hover_text("Saves the depth view as it is this moment, at full resolution, as PNG (lossless) or JPG. Works while recording too.");
                if capture.clicked() {
                    self.capture(&ctx);
                }
                if ui.button("⚙ Save settings…").on_hover_text("Saves the current look (colors, range, fills, audio) to a .depthfilter file.").clicked() {
                    self.save_settings_file();
                }
                if ui.button("⚙ Load settings…").clicked() {
                    self.load_settings_file();
                }
                ui.add_enabled_ui(!self.busy(), |ui| {
                    if ui.button("📂 Open…").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Images & videos", &["jpg", "jpeg", "png", "webp", "heic", "avif", "bmp", "tif", "tiff", "mp4", "mov", "m4v", "avi", "mkv", "webm"])
                            .pick_file()
                        {
                            self.start(p, &ctx);
                        }
                    }
                    ui.separator();
                    ui.label("Model");
                    let before = self.model;
                    egui::ComboBox::from_id_salt("model").selected_text(MODELS[self.model].0).show_ui(ui, |ui| {
                        for (i, (name, _)) in MODELS.iter().enumerate() {
                            ui.selectable_value(&mut self.model, i, *name);
                        }
                    });
                    if self.model != before {
                        if let Some(p) = self.media.as_ref().map(|m| m.path.clone()) {
                            self.start(p, &ctx);
                        }
                    }
                });
                ui.separator();
                ui.label("Colors");
                egui::ComboBox::from_id_salt("colors").selected_text(COLORS[self.color].0).show_ui(ui, |ui| {
                    for (i, (name, _)) in COLORS.iter().enumerate() {
                        ui.selectable_value(&mut self.color, i, *name);
                    }
                });
                ui.checkbox(&mut self.reverse, "Reverse");
                ui.separator();
                ui.label("Outside range");
                let name = OUTSIDE.iter().find(|o| o.1 == self.outside).map_or("", |o| o.0);
                egui::ComboBox::from_id_salt("outside").selected_text(name).show_ui(ui, |ui| {
                    for (name, o) in OUTSIDE {
                        ui.selectable_value(&mut self.outside, o, name);
                    }
                });
                ui.separator();
                ui.label("Preview");
                ui.add_enabled_ui(self.recorder.is_none(), |ui| {
                    egui::ComboBox::from_id_salt("preview").selected_text(format!("1/{}", self.preview)).show_ui(ui, |ui| {
                        for s in 1..=4 {
                            ui.selectable_value(&mut self.preview, s, if s == 1 { "Full".to_string() } else { format!("1/{s}") });
                        }
                    });
                })
                .response
                .on_hover_text("Renders the depth view at a fraction of full resolution: smoother, softer. Recording always captures full resolution.");
            });
            ui.add_space(4.0);
        });

        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.busy() {
                    ui.spinner();
                }
                ui.label(&self.status);
            });
        });

        egui::Panel::bottom("controls").show(ui, |ui| {
            ui.add_space(6.0);
            let Some(m) = &self.media else {
                ui.label("Depth controls appear once something is loaded.");
                ui.add_space(6.0);
                return;
            };
            ui.horizontal(|ui| {
                ui.strong("Depth");
                ui.label(format!("near {:.2} m", m.depth_at(self.lo)));
                ui.label("—");
                ui.label(format!("far {:.2} m", m.depth_at(self.hi)));
                ui.separator();
                if ui.button("Full range").clicked() {
                    (self.lo, self.hi) = (0.0, 1.0);
                }
                ui.separator();
                let label = if self.sweeping { "⏸ Stop sweep" } else { "▶ Sweep" };
                if ui.button(label).clicked() {
                    self.sweeping = !self.sweeping;
                }
                ui.label("Speed");
                ui.add(egui::Slider::new(&mut self.sweep_speed, 0.02..=2.0).logarithmic(true).suffix(" /s"));
                ui.label("Color shift");
                ui.add(egui::Slider::new(&mut self.color_shift, 0.0..=0.999).show_value(false));
                if ui.button("Reset").clicked() {
                    self.color_shift = 0.0;
                }
                ui.separator();
                ui.label("Softness");
                // Logarithmic: most of the track is spent below 0.2, where small changes matter.
                ui.add(egui::Slider::new(&mut self.softness, 0.0..=1.0).logarithmic(true).smallest_positive(0.002).fixed_decimals(3))
                    .on_hover_text("Drag for coarse changes; hold Shift while dragging, or double-click the number to type a value, for fine ones.");
            });
            range_slider(ui, &mut self.lo, &mut self.hi, &mut self.grab, &lut);
            ui.horizontal(|ui| {
                ui.weak(format!("{:.2} m", m.dmin));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(format!("{:.2} m  (sky is never in range)", m.dmax));
                });
            });
            ui.horizontal(|ui| {
                ui.strong("Fill");
                ui.label("Starts beyond");
                ui.add(egui::Slider::new(&mut self.fill_from, 0.0..=1.0).show_value(false))
                    .on_hover_text("Outside-range pixels nearer than this stay black; the fill only shows past it. Sky always counts as beyond.");
                ui.label(format!("{:.2} m", m.depth_at(self.fill_from)));
                ui.separator();
                ui.label("Center X");
                ui.add(egui::Slider::new(&mut self.center[0], 0.0..=1.0).show_value(false));
                ui.label("Y");
                ui.add(egui::Slider::new(&mut self.center[1], 0.0..=1.0).show_value(false));
                if ui.button("Re-center").clicked() {
                    self.center = [0.5, 0.5];
                }
                ui.weak("or click the depth view to place the tunnel / Droste center");
            });
            ui.horizontal(|ui| {
                ui.strong("Audio");
                let mut on = self.audio.is_some();
                let toggle = ui
                    .toggle_value(&mut on, "🔊 On")
                    .on_hover_text("Reacts to whatever the PC is playing, through the effects switched on to the right.");
                if toggle.changed() {
                    self.env = [0.0; 3];
                    self.audio = None;
                    if on {
                        match Audio::start(None) {
                            Ok(a) => self.audio = Some(a),
                            Err(e) => self.status = format!("Audio capture failed: {e}"),
                        }
                    }
                }
                ui.label("React");
                ui.add(egui::Slider::new(&mut self.react, 0.0..=1.0).show_value(false));
                ui.separator();
                ui.label("Bands");
                let tips = ["Below ~150 Hz: kicks and bass.", "About 250 Hz – 2 kHz: vocals, snares, synths.", "Above ~3 kHz: hats, cymbals, air."];
                for (i, name) in ["Low", "Mid", "High"].into_iter().enumerate() {
                    let t = ui.toggle_value(&mut self.bands[i], name).on_hover_text(tips[i]);
                    if t.changed() && !self.bands.contains(&true) {
                        self.bands[i] = true; // keep at least one band
                    }
                    ui.add(egui::ProgressBar::new(self.env[i]).desired_width(28.0));
                }
                ui.separator();
                let fx = &mut self.fx;
                ui.toggle_value(&mut fx.range, "Range pulse").on_hover_text("Kicks push the far edge out; between kicks it pulls back toward near. Off keeps the far edge where you set it.");
                ui.toggle_value(&mut fx.flow, "Color flow").on_hover_text("Loudness speeds up the color sweep (while Sweep is running).");
                ui.toggle_value(&mut fx.zoom, "Zoom kick").on_hover_text("Kicks burst the tunnel outward and grow the Droste copies.");
                ui.toggle_value(&mut fx.spin, "Spin").on_hover_text("Kicks twist the tunnel and the Droste copies (a spiral in Droste echo).");
                ui.toggle_value(&mut fx.wobble, "Wobble").on_hover_text("Kicks swing the tunnel / Droste center around.");
                ui.toggle_value(&mut fx.flash, "Flash").on_hover_text("Kicks light up the echoes in Tunnel and Droste echo. In Droste echo, deeper copies fade a little between kicks; turn Flash off for the plain look.");
            });
            if m.frames > 1 {
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button(if self.playing { "⏸" } else { "▶" }).clicked() {
                        self.playing = !self.playing;
                    }
                    let last = m.frames - 1;
                    ui.spacing_mut().slider_width = (ui.available_width() - 160.0).max(100.0);
                    ui.add(egui::Slider::new(&mut self.frame, 0..=last).text(format!("/ {last} @ {:.0} fps", m.fps)));
                });
                ui.weak("Videos are capped at 600 frames, 640 px on the long side.");
            }
            ui.add_space(6.0);
        });

        self.update_textures(&ctx);

        egui::CentralPanel::default().show(ui, |ui| {
            let (Some(orig), Some(depth)) = (&self.orig_tex, &self.depth_tex) else {
                ui.centered_and_justified(|ui| ui.heading("Drop an image or video here"));
                return;
            };
            let mut picked = None;
            ui.columns(2, |cols| {
                for (ui, tex) in cols.iter_mut().zip([orig, depth]) {
                    let avail = ui.available_size();
                    let ts = tex.size_vec2();
                    let s = (avail.x / ts.x).min(avail.y / ts.y);
                    let image = egui::Image::new((tex.id(), ts * s)).sense(egui::Sense::click());
                    let r = ui.centered_and_justified(|ui| ui.add(image)).inner;
                    if let (true, Some(p)) = (tex.id() == depth.id(), r.interact_pointer_pos().filter(|_| r.clicked())) {
                        let f = (p - r.rect.min) / r.rect.size();
                        picked = Some([f.x.clamp(0.0, 1.0), f.y.clamp(0.0, 1.0)]);
                    }
                }
            });
            if let Some(c) = picked {
                self.center = c;
            }
        });
    }
}

fn main() -> eframe::Result {
    let start = std::env::args_os().nth(1).map(PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("DepthFilter")
            .with_inner_size([1400.0, 860.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("DepthFilter", options, Box::new(|cc| Ok(Box::new(App::new(start, &cc.egui_ctx)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colorize_range_outside_and_sky() {
        let lut = make_lut(colorous::GREYS, false, 0.0); // t=1 (near) is black-ish, t=0 white
        let pos = [0.2, 0.5, 0.9, f32::INFINITY, f32::NAN];
        let rgb = [100u8; 15];
        let mut out = Vec::new();
        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Black, Fill::default(), &mut out);
        assert_ne!(&out[0..3], &[0, 0, 0], "in range is colored");
        assert_ne!(&out[0..3], &out[3..6], "nearer and farther differ");
        assert_eq!(&out[6..9], &[0, 0, 0], "beyond far is black");
        assert_eq!(&out[9..15], &[0; 6], "sky and NaN are black");
        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Original, Fill::default(), &mut out);
        assert_eq!(&out[6..9], &[100, 100, 100], "outside shows the photo");
        // Tunnel echoes the last output (the photo, just drawn) faded; pixel 2 sits at the center.
        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Tunnel, Fill::default(), &mut out);
        assert_eq!(&out[6..9], &[93, 93, 93], "tunnel echoes the previous frame, faded");
        let mut fresh = Vec::new();
        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Tunnel, Fill::default(), &mut fresh);
        assert_eq!(&fresh[6..9], &[0, 0, 0], "no previous frame yet: black");

        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Repeat, Fill::default(), &mut out);
        let mirrored = 0.6 - (0.9 - 0.6); // 0.9 is 0.3 past the far edge, so it mirrors back to 0.3
        let mut want = Vec::new();
        colorize(&[mirrored], &[0; 3], 1, 0.1, 0.6, &lut, Outside::Black, Fill::default(), &mut want);
        assert_eq!(&out[6..9], &want[..], "repeat mirrors the gradient past the edge");
        assert_eq!(&out[9..15], &[0; 6], "repeat leaves sky black");

        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Droste, Fill::default(), &mut out);
        assert_ne!(&out[9..12], &[0, 0, 0], "droste fills sky with a nested copy");
        assert_eq!(&out[6..9], &[0, 0, 0], "the exact center maps onto itself and stays black");

        // Droste echo: one level from the last frame. Render the photo first, then pixel 3 (sky)
        // reads pixel 4 of it (x 3.5 -> 2.5 + 1 * 2 = 4.5).
        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Original, Fill::default(), &mut out);
        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::DrosteEcho, Fill::default(), &mut out);
        assert_eq!(&out[9..12], &[100, 100, 100], "droste echo reads the previous frame");
        let echo = |flash| {
            let mut o = Vec::new();
            colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Original, Fill::default(), &mut o);
            colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::DrosteEcho, Fill { flash, ..Fill::default() }, &mut o);
            o[9]
        };
        assert_eq!((echo(Some(0.0)), echo(Some(1.0))), (90, 100), "calm echoes fade, a kick lights them up");
        let spun = |spin| {
            let (w, h) = (40, 30);
            let p: Vec<f32> = (0..w * h).map(|i| if i % 7 == 0 { 0.3 } else { 2.0 }).collect();
            let mut o = Vec::new();
            colorize(&p, &vec![0; w * h * 3], w, 0.1, 0.6, &lut, Outside::Droste, Fill { spin, ..Fill::default() }, &mut o);
            o
        };
        assert_ne!(spun(0.0), spun(0.05), "spin turns the droste copies");

        let far = Fill { from: 0.95, ..Fill::default() };
        colorize(&pos, &rgb, 5, 0.1, 0.6, &lut, Outside::Original, far, &mut out);
        assert_eq!(&out[6..9], &[0, 0, 0], "outside but nearer than the fill start stays black");
        assert_eq!(&out[9..12], &[100, 100, 100], "sky counts as beyond the fill start");

        // Parallel row chunks must land each pixel at its own index: every pixel is outside, so Photo copies rgb.
        let (w, h) = (37, 23);
        let photo: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        colorize(&vec![2.0; w * h], &photo, w, 0.2, 0.5, &lut, Outside::Original, Fill::default(), &mut out);
        assert_eq!(out, photo, "parallel rows keep pixel order");
    }

    #[test]
    fn color_shift_ping_pongs_without_a_seam() {
        let plain = make_lut(colorous::TURBO, false, 0.0);
        let close = |a: [u8; 3], b: [u8; 3]| a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 3);
        let quarter = make_lut(colorous::TURBO, false, 0.25);
        assert!(close(quarter[0], plain[128]), "a quarter shift moves the middle color to the bottom");
        let half = make_lut(colorous::TURBO, false, 0.5);
        assert!(close(half[0], plain[255]) && close(half[255], plain[0]), "half shift runs the map backwards");
        // No seam: neighbouring entries stay close at every shift.
        for s in [0.1, 0.3, 0.6, 0.9] {
            let lut = make_lut(colorous::TURBO, false, s);
            assert!(lut.windows(2).all(|p| p[0].iter().zip(p[1]).all(|(a, b)| a.abs_diff(b) <= 16)), "seam at shift {s}");
        }
    }

    #[test]
    fn tape_pads_silence_but_not_jitter() {
        let mut t = Tape { start: Instant::now(), rate: 1000, channels: 2, samples: vec![0.5; 200] }; // 0.1 s so far
        t.catch_up(0.15, 20); // 50 ms behind: jitter, leave it
        assert_eq!(t.samples.len(), 200);
        t.catch_up(1.0, 20); // 0.9 s of silence from loopback: pad it
        assert_eq!(t.samples.len(), 2000 - 20);
        assert_eq!(t.samples[1000], 0.0);
        assert_eq!(t.samples.len() % 2, 0, "whole frames only");
    }

    #[test]
    fn upscale_undoes_decimate_at_kept_pixels() {
        let (w, h) = (7, 5);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
        let (small, vw, _) = decimate(&rgb, w, h, 3, 3);
        let big = upscale(&small, vw, 3, w, h);
        assert_eq!(big.len(), rgb.len());
        for (x, y) in [(0, 0), (3, 0), (6, 3), (5, 4)] {
            let (kx, ky) = (x / 3 * 3, y / 3 * 3); // the kept pixel each one copies
            assert_eq!(big[(y * w + x) * 3..][..3], rgb[(ky * w + kx) * 3..][..3], "pixel {x},{y}");
        }
    }

    /// Saves through the real ffmpeg and reads the PNG back: it must be pixel-exact.
    #[test]
    #[ignore = "needs ffmpeg on PATH; run with --ignored"]
    fn save_image_png_is_lossless() {
        let (w, h) = (33, 17);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 53 % 256) as u8).collect();
        let out = std::env::temp_dir().join("depthfilter-test capture%d.png"); // a space and a % in the name
        assert!(matches!(save_image(&rgb, w, h, &out), Msg::Exported(_)));
        let back = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(&out).args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).output().unwrap();
        assert_eq!(back.stdout, rgb);
        let jpg = out.with_extension("jpg");
        assert!(matches!(save_image(&rgb, w, h, &jpg), Msg::Exported(_)));
        assert!(std::fs::metadata(&jpg).unwrap().len() > 0);
        let _ = (std::fs::remove_file(out), std::fs::remove_file(jpg));
    }

    #[test]
    fn decimate_keeps_every_nth_pixel() {
        let rgb: Vec<u8> = (0..5 * 3 * 3).map(|i| i as u8).collect(); // 5x3 image
        let (small, w, h) = decimate(&rgb, 5, 3, 2, 3);
        assert_eq!((w, h), (3, 2));
        let px = |x: usize, y: usize| -> Vec<u8> { rgb[(y * 5 + x) * 3..(y * 5 + x) * 3 + 3].to_vec() };
        assert_eq!(small, [px(0, 0), px(2, 0), px(4, 0), px(0, 2), px(2, 2), px(4, 2)].concat());
        assert_eq!(decimate(&rgb, 5, 3, 1, 3).0, rgb, "full size is unchanged");
    }

    /// Records ~1 s through the real ffmpeg and loopback, and checks the MP4 has video and audio.
    #[test]
    #[ignore = "needs ffmpeg and an audio output device; run with --ignored"]
    fn record_writes_video_with_audio() {
        // Odd sides exercise the even-size padding; the small one takes the x264 path, the large one NVENC.
        for (w, h) in [(65, 49), (641, 361)] {
            let out = std::env::temp_dir().join(format!("depthfilter-test-record-{w}.mp4"));
            let (rec, missing) = Recorder::start(w, h, egui::Context::default()).unwrap();
            assert!(missing.is_none(), "no audio: {missing:?}");
            *rec.latest.lock().unwrap() = vec![120; w * h * 3];
            std::thread::sleep(Duration::from_millis(1200));
            let done = rec.stop();
            let msg = done.recv_timeout(Duration::from_secs(30)).unwrap();
            let Msg::Recorded(tmp) = msg else { panic!("{}", if let Msg::Failed(e) = msg { e } else { "?".into() }) };
            assert!(matches!(keep_recording(&tmp, Some(out.clone())), Msg::Exported(_)));
            assert!(!tmp.exists(), "temp folder cleaned up");
            let probe = Command::new("ffprobe")
                .args(["-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate:format=duration", "-of", "default=nw=1"])
                .arg(&out)
                .output()
                .unwrap();
            let s = String::from_utf8_lossy(&probe.stdout).to_string();
            assert!(s.contains("codec_type=video") && s.contains("codec_type=audio"), "{s}");
            assert!(s.contains(&format!("width={}", w + 1)) && s.contains(&format!("height={}", h + 1)), "{s}");
            assert!(s.contains("r_frame_rate=60/1"), "{s}");
            let secs: f64 = s.lines().find_map(|l| l.strip_prefix("duration=")).unwrap().parse().unwrap();
            assert!((1.0..1.6).contains(&secs), "duration {secs}");
            let _ = std::fs::copy(&out, std::env::temp_dir().join(format!("depthfilter-keep-{w}.mp4")));
            let _ = std::fs::remove_file(out);
        }
    }

    #[test]
    fn soften_blends_edges_and_keeps_sky() {
        // A 20x1 strip: near (0) on the left, far (1) on the right, sky at the end.
        let mut pos: Vec<f32> = (0..20).map(|i| if i < 10 { 0.0 } else { 1.0 }).collect();
        pos[19] = f32::INFINITY;
        let soft = soften(&pos, 20, 1, 3);
        assert!(soft[9] > 0.0 && soft[9] < 1.0 && soft[10] > 0.0 && soft[10] < 1.0, "edge is blended");
        assert!(soft.windows(2).take(18).all(|p| p[0] <= p[1] + 1e-6), "still ordered near to far");
        assert!(soft[19].is_infinite(), "sky stays sky");
        assert_eq!(soften(&pos, 20, 1, 0), pos, "zero softness changes nothing");
    }

    /// Play something on the PC first, e.g. a 60 Hz tone.
    #[test]
    #[ignore = "needs audio playing; run with --ignored"]
    fn loopback_hears_the_pc() {
        let audio = Audio::start(None).expect("audio capture");
        std::thread::sleep(std::time::Duration::from_millis(500));
        let v = audio.take();
        assert!(v[0] > 0.3, "heard nothing: {v:?}");
    }

    #[test]
    fn meter_splits_bands_and_normalizes() {
        let rate = 48_000.0;
        let tone = |hz: f32, i: usize| (std::f32::consts::TAU * hz * i as f32 / rate).sin();
        // Half a second of all three bands sets each band's level; then one band plays alone.
        let run = |solo: f32, amp: f32| {
            let mut m = Meter::new(rate);
            let half = rate as usize / 2;
            for i in 0..half {
                m.push(amp * (tone(60.0, i) + tone(700.0, i) + tone(8000.0, i)) / 3.0);
            }
            let mut top = [0f32; 3];
            for i in half..2 * half {
                let v = m.push(amp * tone(solo, i) / 3.0);
                if i > half + half / 4 {
                    top = std::array::from_fn(|k| top[k].max(v[k]));
                }
            }
            top
        };
        for (hz, band) in [(60.0, 0), (700.0, 1), (8000.0, 2)] {
            let v = run(hz, 0.9);
            assert!(v[band] > 0.8, "{hz} Hz reaches its band: {v:?}");
            assert!((0..3).filter(|&k| k != band).all(|k| v[k] < 0.35), "{hz} Hz stays out of the others: {v:?}");
        }
        assert!(run(60.0, 0.06)[0] > 0.8, "quiet tracks still reach full scale");
        assert!(run(60.0, 0.003)[0] < 0.2, "near-silence is not boosted");
    }

    #[test]
    fn settings_round_trip() {
        let ctx = egui::Context::default();
        let mut a = App::new(None, &ctx);
        (a.color, a.reverse, a.outside, a.lo, a.hi) = (3, true, Outside::DrosteEcho, 0.123_456_78, 0.7);
        (a.sweeping, a.sweep_speed, a.color_shift, a.softness) = (true, 0.5, 0.25, 0.031);
        (a.fill_from, a.center, a.preview, a.react, a.bands) = (0.4, [0.2, 0.9], 2, 0.33, [false, true, true]);
        a.fx = AudioFx { range: false, flow: true, zoom: false, spin: true, wobble: true, flash: false };
        let text = a.settings();
        let mut b = App::new(None, &ctx);
        b.load_settings(&text);
        assert_eq!(b.settings(), text, "everything survives the round trip");
        assert!(b.outside == Outside::DrosteEcho && b.lo == a.lo && b.fx.spin && !b.fx.range && !b.fx.flash);
        b.load_settings("effects 1 1 1 1 1"); // a file saved before Flash existed
        assert!(b.fx.range && b.fx.wobble && !b.fx.flash, "five-value effects still load, Flash untouched");
        b.load_settings("range 0.9 0.1\nbands 0 0 0\npreview 99\nnonsense\noutside Nope");
        assert!(b.hi >= b.lo && b.bands == [false, true, true] && b.preview == 4 && b.outside == Outside::DrosteEcho, "bad values are clamped or ignored");
    }

}
