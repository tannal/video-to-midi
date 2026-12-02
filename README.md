# video-to-midi (2026 SOTA Engine)

Pure-Rust, zero-OpenCV, zero-Python, zero-PyTorch Video/YouTube-to-MIDI engine with **Sparse Spatio-Temporal Roll Stitching (1.5s–3.0s keyframe sampling)**, **Hybrid Audio-Visual Velocity Fusion**, and an embedded **Interactive Web Piano Roll Studio**.

## Why This Beats Legacy Tools (Piano Reader / Sheetesia / Frame-by-Frame CV)

| Dimension | Legacy Frame-by-Frame CV | `video-to-midi` (2026 SOTA) |
| :--- | :--- | :--- |
| **Sampling Strategy** | Scans every frame (30–60 fps → ~10,800 frames / 3 min) | **Sparse Spatio-Temporal Roll Stitching**: calibrates scroll speed `v`, samples only every **1.5s–2.5s** (~80 frames / 3 min → **45–100× fewer frames**) |
| **Glow / Spark / Text Noise** | Polluted by keyboard hit-line sparks & note labels (`C`, `F`, `Bb`) | Stitches clean middle roll band + same-hue text-gap healing + white/black key overlap suppression |
| **Dependencies** | Heavy OpenCV + Python / PyTorch | Single native Rust binary (~3 MB) + `ffmpeg` (+ optional `yt-dlp` for YouTube URLs) |
| **Hand Separation** | Manual color picker | Automatic 2-means circular Hue clustering (Left Hand Track + Right Hand Track) |
| **Dynamics (Velocity)** | Flat velocity (robotic) | **Hybrid Audio-Visual Velocity Fusion** (short-time RMS at each visual onset → expressive velocity 45–122) |
| **Non-Synthesia Fallback** | Fails | Hardware-agnostic ONNX backend abstraction (`CPU` / `CUDA TensorRT` / `Tenstorrent TT-Forge-ONNX`) |

## Quick Start

```bash
# Build release binary
cargo build --release

# 1. Analyze a single falling-notes screenshot (PNG/JPG)
./target/release/video-to-midi analyze-image /path/to/screenshot.png --midi out.mid --json out.json

# 2. Transcribe a local video OR YouTube URL (sparse 1.5s-2.5s roll stitching + audio velocity fusion)
./target/release/video-to-midi transcribe /path/to/piano.mp4 --midi out.mid
./target/release/video-to-midi transcribe "https://www.youtube.com/watch?v=..." --midi out.mid

# 3. Launch the interactive Web Piano Roll + WebAudio Preview Studio
./target/release/video-to-midi serve --addr 0.0.0.0:8080
```

## Project Layout

```text
video-to-midi/
├── Cargo.toml
├── docs/architecture.md    # System architecture & hardware backend design
├── src/
│   ├── main.rs             # CLI (analyze-image | transcribe | serve)
│   ├── keyboard.rs         # Zero-OpenCV 88-key auto-detector ([2,3] black-key matching)
│   ├── roll.rs             # Sparse spatio-temporal roll stitcher + 2-hand Hue clustering
│   ├── audio.rs            # Audio RMS velocity fusion + CPU/CUDA/Tenstorrent backend trait
│   ├── midi.rs             # Pure-Rust SMF Type 1 (.mid) encoder
│   ├── ingest.rs           # ffmpeg fast-seek frame extractor + yt-dlp YouTube ingest
│   ├── pipeline.rs         # End-to-end orchestration
│   ├── server.rs           # Embedded HTTP server
│   └── types.rs            # Core data structures & HSV/MIDI utilities
└── web/index.html          # Dark-studio Canvas Piano Roll + WebAudio polyphonic synth
```
