use crate::audio::{
    extract_mono_pcm, fuse_audio_velocity, transcribe_audio_polyphonic, InferenceBackend,
};
use crate::ingest::{download_youtube, extract_frame_at, probe_video};
use crate::keyboard::detect_keyboard;
use crate::roll::{analyze_single_frame, estimate_vertical_shift, stitch_sparse_keyframes};
use crate::types::{AnalysisResult, RgbFrame};
use anyhow::{bail, Context, Result};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscribeMode {
    /// Auto-detect Synthesia keyboard across multiple timestamps; seamlessly fall back to polyphonic Audio-to-MIDI
    Auto,
    /// Force Synthesia vision sparse-stitching
    Vision,
    /// Force pure-Rust Constant-Q polyphonic Audio-to-MIDI (works on any piano cover, MV, or audio file)
    Audio,
}

pub fn analyze_image_file(path: &Path, span_sec: f64, bpm: f64) -> Result<AnalysisResult> {
    let img = image::open(path)
        .with_context(|| format!("failed to open image: {}", path.display()))?
        .to_rgb8();
    let frame = RgbFrame::from_image(&img);
    let kb = detect_keyboard(&frame)
        .context("could not detect a Synthesia-style piano keyboard at the bottom of the image")?;
    Ok(analyze_single_frame(&frame, &kb, span_sec, bpm))
}

/// End-to-end 2026 SOTA transcription:
/// - Mode::Audio -> Pure-Rust Constant-Q polyphonic Audio-to-MIDI directly.
/// - Mode::Auto  -> Probes 3 timestamps (15%, 40%, 65%) for a Synthesia keyboard:
///     * If detected: Sparse Spatio-Temporal Roll Stitching (1.5s–2.5s) + Audio Velocity Fusion
///     * If not detected (real piano cover, overhead camera, sheet music, MV, audio-only):
///       Automatically falls back to Pure-Rust Constant-Q Polyphonic Audio-to-MIDI!
pub fn transcribe_video_file(
    path: &Path,
    bpm: f64,
    backend: InferenceBackend,
    mode: TranscribeMode,
) -> Result<AnalysisResult> {
    if mode == TranscribeMode::Audio {
        return transcribe_audio_polyphonic(path, bpm, backend);
    }

    // Probe video stream; if input is audio-only (e.g. .mp3/.wav/.m4a), route directly to audio engine
    let meta = match probe_video(path) {
        Ok(m) if m.duration_sec > 0.1 => m,
        Ok(_) if mode == TranscribeMode::Auto => {
            return transcribe_audio_polyphonic(path, bpm, backend);
        }
        Err(_) if mode == TranscribeMode::Auto => {
            return transcribe_audio_polyphonic(path, bpm, backend);
        }
        Ok(m) => bail!("video duration too short ({:.2}s)", m.duration_sec),
        Err(e) => return Err(e),
    };

    // Probe 3 timestamps (15%, 40%, 65%) to survive intros, fades, or title cards
    let mut detected_kb = None;
    for frac in [0.15, 0.40, 0.65] {
        let cal_t = (meta.duration_sec * frac).min((meta.duration_sec - 0.5).max(0.0));
        if let Ok(cal_frame) = extract_frame_at(path, &meta, cal_t) {
            if let Some(kb) = detect_keyboard(&cal_frame) {
                detected_kb = Some(kb);
                break;
            }
        }
    }

    let kb = match detected_kb {
        Some(kb) => kb,
        None => {
            if mode == TranscribeMode::Vision {
                bail!("No Synthesia piano keyboard detected in video (try --mode auto or --mode audio).");
            }
            eprintln!(
                "[auto] No Synthesia keyboard detected -> switching to Polyphonic Audio-to-MIDI..."
            );
            return transcribe_audio_polyphonic(path, bpm, backend);
        }
    };

    // Calibrate scroll speed v (px/sec) across 3 candidate time offsets
    let dt_cal = 0.25f64;
    let roll_h = kb.keyboard_top_y.saturating_sub(kb.roll_top_y);
    let mut speeds = Vec::new();
    for frac in [0.15, 0.35, 0.55] {
        let t1 = (meta.duration_sec * frac).min((meta.duration_sec - dt_cal - 0.1).max(0.0));
        let t2 = t1 + dt_cal;
        if let (Ok(f1), Ok(f2)) = (
            extract_frame_at(path, &meta, t1),
            extract_frame_at(path, &meta, t2),
        ) {
            if let Some((dy, score)) = estimate_vertical_shift(&f1, &f2, &kb, 6, roll_h / 2) {
                if score > 0.25 {
                    speeds.push(dy as f64 / dt_cal);
                }
            }
        }
    }

    // Fallback default: full roll height spans ~2.5s
    let px_per_sec = if !speeds.is_empty() {
        speeds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        speeds[speeds.len() / 2]
    } else {
        roll_h as f64 / 2.5
    };

    // Clean band is 80% of roll height; sample every 65% of clean band span (~1.5s-2.5s!)
    let clean_band_h = roll_h as f64 * 0.80;
    let sparse_dt = ((clean_band_h * 0.65) / px_per_sec).clamp(0.5, 3.0);

    let mut sparse_frames = Vec::new();
    let mut t = 0.0f64;
    while t < meta.duration_sec {
        if let Ok(frame) = extract_frame_at(path, &meta, t) {
            sparse_frames.push((t, frame));
        }
        t += sparse_dt;
    }

    let mut result = stitch_sparse_keyframes(&sparse_frames, &kb, px_per_sec, bpm);

    // Hybrid Audio-Visual Velocity Fusion (if audio stream exists)
    if let Ok(pcm) = extract_mono_pcm(path, 22_050) {
        if !pcm.is_empty() {
            fuse_audio_velocity(&mut result.notes, &pcm, 22_050);
            result.mode = "hybrid_vision_sparse_stitch_audio_velocity".to_string();
        }
    }

    Ok(result)
}

pub fn transcribe_youtube_url(
    url: &str,
    work_dir: &Path,
    bpm: f64,
    backend: InferenceBackend,
    mode: TranscribeMode,
    cookies: Option<&Path>,
    cookies_from_browser: Option<&str>,
) -> Result<AnalysisResult> {
    let video_path = download_youtube(url, work_dir, cookies, cookies_from_browser)?;
    transcribe_video_file(&video_path, bpm, backend, mode)
}
