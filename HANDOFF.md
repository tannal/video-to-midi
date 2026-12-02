# Handoff Guide for Local / Remote-Control Agent

## Current State of `tannal/video-to-midi`

- **Pure-Rust, zero-OpenCV, zero-Python codebase** compiling cleanly on `main`.
- **Two pipelines currently implemented**:
  1. **Synthesia Falling-Notes Vision Engine (`src/keyboard.rs` + `src/roll.rs`)**:
     - Zero-OpenCV 88-key auto-detector (`[2, 3]` black-key pattern matching + linear regression).
     - Sparse Spatio-Temporal Roll Stitcher (`Δt ≈ 1.5s–2.5s`, ~45–100× fewer frames than 60fps).
     - Verified **10/10 exact notes (0 FP, 0 FN)** on Louis Liao Synthesia screenshot (`image.png`) and **4-frame stitch** on 180-frame scrolling video.
  2. **Non-Synthesia Audio Fallback (`src/audio.rs` → `transcribe_audio_polyphonic`)**:
     - Currently a **pure-DSP Constant-Q (CQT) + fixed harmonic subtraction** prototype.
     - **Known bottleneck on real piano covers** (tested by user on `~/Videos/「鋼琴教學」擱淺 (超易彈初階版)－周杰倫 Jay Chou _ Piano Cover 琴譜.mp4`): ~20% reproduction — missing chords, weak melody, broken timeline.

## Root Cause of the ~20% Audio Fallback Bottleneck

1. **Fixed harmonic subtraction destroys real chords/octaves**: Real piano voicings intentionally double octaves (`+12`) and fifths (`+19`); subtracting `0.42 * E[f]` from `f+12` erases real right-hand melody notes sitting above left-hand bass notes.
2. **Global max normalization (`1.0 / global_max`)**: One loud section suppresses softer passages below the fixed `onset_thresh`, breaking the timeline.
3. **Sustain pedal & room reverb**: Hand-crafted threshold/flux state machines cannot cleanly separate sustained pedal resonance from fresh attacks on real acoustic/VST pianos.

## Recommended Next Steps on Local Machine (with Real `.mp4` Access)

1. **Inspect the user's real video first** (`~/Videos/「鋼琴教學」擱淺...mp4`):
   - Extract 2–3 frames with `ffmpeg` to see its exact visual layout (overhead real piano, sheet music + mini keyboard, or custom Synthesia theme).
   - If it has a custom/smaller Synthesia keyboard that `detect_keyboard` missed, generalize `src/keyboard.rs`.
2. **Replace the DSP CQT fallback in `src/audio.rs` with real Neural AMT via Rust ONNX Runtime (`ort` crate) — still zero Python / zero PyTorch**:
   - **Option A (Fastest, ~20 MB, general polyphonic)**: Spotify **`basic-pitch`** official ONNX model (`nmp.onnx`, 22,050 Hz, 2.0s overlapping windows `[1, 43844, 1]`, reference C++ port: `sevagh/basicpitch.cpp`).
   - **Option B (Best for solo piano, 95%+ F1 + sustain pedal + exact velocity)**: ByteDance **`piano_transcription`** (CRNN) exported once to ONNX and executed via `ort` (CPU / CUDA / TensorRT) or Tenstorrent `TT-Forge-ONNX`.
3. **Verify directly on the local machine** by rendering the generated `.mid` to audio (FluidSynth / WebAudio in `video-to-midi serve`) and comparing against the original `擱淺` audio track.
