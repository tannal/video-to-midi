# video-to-midi

Upload a local video or paste a YouTube URL to extract MIDI and preview it in an interactive Piano Roll.

## Architecture Overview

See [`docs/architecture.md`](docs/architecture.md) for the full technical design, including:

1. **Dual-Engine Strategy** (Audio-first vs. Vision-first for Synthesia / falling-notes videos)
2. **Zero-Python / Zero-OpenCV Pipeline** (Rust / C++ + `yt-dlp` / `ffmpeg` + ONNX Runtime / CUDA / Tenstorrent TT-Forge)
3. **Time Discretization & Windowing** (why frame rate vs. 1.5s–3s sliding windows are distinct concepts)
4. **Interactive Piano Roll Preview** (Web Canvas/WebGL + WebAudio / SoundFont playback)

## Planned Repository Layout

```text
video-to-midi/
├── docs/
│   └── architecture.md     # Technical design & trade-offs
├── core/                   # Native engine (Rust or C++20): ffmpeg ingest, CV/ONNX inference, MIDI writer
├── server/                 # Lightweight HTTP/WebSocket API for upload, YouTube fetch, and job streaming
└── web/                    # Frontend: upload/URL input, Piano Roll (Canvas), MIDI playback & export
```

## Status

Repository initialized with architecture design. Next step: confirm target video type (general music video vs. Synthesia falling-notes vs. both) and inference backend (CPU/ONNX, CUDA/TensorRT, or Tenstorrent TT-Forge) before scaffolding the MVP.
