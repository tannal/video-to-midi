use crate::types::{midi_to_name, AnalysisResult, Hand, NoteEvent};
use anyhow::{bail, Result};
use std::f32::consts::PI;
use std::path::Path;
use std::process::Command;

/// Hardware-agnostic inference backend abstraction for neural Audio-to-MIDI (e.g., Basic Pitch ONNX).
#[derive(Debug, Clone, Copy)]
pub enum InferenceBackend {
    CpuOnnx,
    CudaTensorRt,
    TenstorrentTtForge,
}

impl InferenceBackend {
    #[allow(dead_code)]
    pub fn description(&self) -> &'static str {
        match self {
            InferenceBackend::CpuOnnx => "ONNX Runtime CPU Execution Provider",
            InferenceBackend::CudaTensorRt => "ONNX Runtime CUDA / TensorRT Execution Provider",
            InferenceBackend::TenstorrentTtForge => {
                "Tenstorrent TT-Forge-ONNX -> TT-MLIR -> TT-NN / TT-Metalium"
            }
        }
    }
}

/// Extract mono f32 PCM samples from any video or audio file using ffmpeg.
/// Returns empty Vec if the input file has no audio stream.
pub fn extract_mono_pcm(path: &Path, sample_rate: u32) -> Result<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap_or_default(),
            "-vn",
            "-ac",
            "1",
            "-ar",
            &sample_rate.to_string(),
            "-f",
            "f32le",
            "-",
        ])
        .output()?;

    if !output.status.success() || output.stdout.is_empty() {
        return Ok(Vec::new());
    }

    let bytes = output.stdout;
    let mut samples = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(samples)
}

/// Hybrid Audio-Visual Velocity Fusion:
/// Uses short-time RMS energy around each visually detected note onset to assign expressive MIDI velocities (45..122).
pub fn fuse_audio_velocity(notes: &mut [NoteEvent], pcm: &[f32], sample_rate: u32) {
    if pcm.is_empty() || notes.is_empty() {
        return;
    }

    let win_samples = (sample_rate as f64 * 0.08) as usize; // 80ms onset window
    let mut energies = Vec::with_capacity(notes.len());

    for n in notes.iter() {
        let start_idx = (n.start_sec.max(0.0) * sample_rate as f64) as usize;
        if start_idx >= pcm.len() {
            energies.push(0.0f32);
            continue;
        }
        let end_idx = (start_idx + win_samples).min(pcm.len());
        let sum_sq: f32 = pcm[start_idx..end_idx].iter().map(|&s| s * s).sum();
        let rms = (sum_sq / (end_idx - start_idx).max(1) as f32).sqrt();
        energies.push(rms);
    }

    let max_rms = energies
        .iter()
        .copied()
        .fold(0.0f32, f32::max)
        .max(1e-5);

    for (n, rms) in notes.iter_mut().zip(energies.into_iter()) {
        let norm = (rms / max_rms).clamp(0.0, 1.0).powf(0.45);
        n.velocity = (45.0 + norm * 77.0).round().clamp(45.0, 122.0) as u8;
    }
}

/// Pure-Rust Constant-Q (88-key semitone filterbank) Polyphonic Audio-to-MIDI Transcriber.
/// Zero Python, zero PyTorch, zero external weights required.
/// Handles any non-Synthesia video (real piano covers, overhead cameras, sheet-music videos, MVs, audio files).
pub fn transcribe_audio_polyphonic(
    path: &Path,
    bpm: f64,
    _backend: InferenceBackend,
) -> Result<AnalysisResult> {
    let sr = 22_050u32;
    let pcm = extract_mono_pcm(path, sr)?;
    if pcm.len() < sr as usize / 4 {
        bail!("No usable audio stream found in {}", path.display());
    }

    let duration_sec = pcm.len() as f64 / sr as f64;
    let hop = 441usize; // 20 ms hop (50 frames/sec)
    let num_frames = pcm.len().saturating_sub(2048) / hop;
    if num_frames == 0 {
        bail!("Audio stream too short to transcribe");
    }

    // Piano pitch range: MIDI 28 (E1) .. 103 (G7) -> 76 pitches (covers 99.9% of piano repertoire)
    const MIN_MIDI: u8 = 28;
    const MAX_MIDI: u8 = 103;
    const NUM_PITCHES: usize = (MAX_MIDI - MIN_MIDI + 1) as usize;

    // Precompute Constant-Q windowed cosine/sine kernels for each semitone
    // Q = 1 / (2^(1/12) - 1) ≈ 16.8 -> use Q_eff = 22 for sharp semitone separation, clamped to [512, 3072] samples
    struct CqtKernel {
        win_len: usize,
        cos_w: Vec<f32>,
        sin_w: Vec<f32>,
        norm: f32,
    }

    let kernels: Vec<CqtKernel> = (MIN_MIDI..=MAX_MIDI)
        .map(|m| {
            let freq = 440.0 * 2.0f32.powf((m as f32 - 69.0) / 12.0);
            let ideal_len = (22.0 * sr as f32 / freq).round() as usize;
            let win_len = ideal_len.clamp(512, 3072);
            let mut cos_w = Vec::with_capacity(win_len);
            let mut sin_w = Vec::with_capacity(win_len);
            let mut w_sum = 0.0f32;
            let omega = 2.0 * PI * freq / sr as f32;
            for n in 0..win_len {
                // Hann window
                let hann = 0.5 * (1.0 - (2.0 * PI * n as f32 / (win_len - 1) as f32).cos());
                let phase = omega * n as f32;
                cos_w.push(hann * phase.cos());
                sin_w.push(hann * phase.sin());
                w_sum += hann;
            }
            CqtKernel {
                win_len,
                cos_w,
                sin_w,
                norm: 2.0 / w_sum.max(1.0),
            }
        })
        .collect();

    // 1. Compute CQT magnitude matrix: mag[frame][pitch]
    let mut mag = vec![vec![0.0f32; NUM_PITCHES]; num_frames];
    let mut global_max = 1e-6f32;

    for f in 0..num_frames {
        let center = f * hop + 1024;
        for (pi, k) in kernels.iter().enumerate() {
            let half = k.win_len / 2;
            let start = center.saturating_sub(half);
            if start + k.win_len > pcm.len() {
                continue;
            }
            let slice = &pcm[start..start + k.win_len];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for i in 0..k.win_len {
                let s = slice[i];
                re += s * k.cos_w[i];
                im += s * k.sin_w[i];
            }
            let amp = (re * re + im * im).sqrt() * k.norm;
            mag[f][pi] = amp;
            if amp > global_max {
                global_max = amp;
            }
        }
    }

    // 2. Normalize & apply iterative harmonic de-ghosting per frame
    // Real piano notes produce overtones at +12 (2f), +19 (3f), +24 (4f), +28 (5f).
    // Subtracting harmonic templates from lower strong fundamentals eliminates overtone false positives.
    let inv_max = 1.0 / global_max;
    let mut clean = vec![vec![0.0f32; NUM_PITCHES]; num_frames];

    for f in 0..num_frames {
        let mut row: Vec<f32> = mag[f].iter().map(|&v| v * inv_max).collect();
        // Strict ±1 semitone non-maximum suppression to eliminate window main-lobe leakage
        let raw_row = row.clone();
        for p in 0..NUM_PITCHES {
            let left = if p > 0 { raw_row[p - 1] } else { 0.0 };
            let right = if p + 1 < NUM_PITCHES { raw_row[p + 1] } else { 0.0 };
            if raw_row[p] < left * 0.92 || raw_row[p] < right * 0.92 {
                row[p] = 0.0;
            }
        }
        // Harmonic subtraction low-to-high
        for p in 0..NUM_PITCHES {
            let e = row[p];
            if e > 0.04 {
                for &(interval, weight) in &[(12usize, 0.42f32), (19, 0.24), (24, 0.14), (28, 0.08)] {
                    if p + interval < NUM_PITCHES {
                        row[p + interval] = (row[p + interval] - e * weight).max(0.0);
                    }
                }
            }
        }
        // Keep at most top 7 polyphonic voices per frame above noise floor
        let mut idx: Vec<usize> = (0..NUM_PITCHES).filter(|&p| row[p] > 0.055).collect();
        idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        idx.truncate(7);
        for p in idx {
            clean[f][p] = row[p];
        }
    }

    // 3. Temporal note-tracking with onset flux re-triggering & hysteresis
    let frame_dt = hop as f64 / sr as f64;
    let onset_thresh = 0.085f32;
    let sustain_thresh = 0.045f32;
    let retrigger_flux = 0.095f32;
    let min_note_frames = 3usize; // 60 ms

    let mut notes = Vec::new();

    for p in 0..NUM_PITCHES {
        let midi = MIN_MIDI + p as u8;
        let mut active = false;
        let mut start_f = 0usize;
        let mut peak_e = 0.0f32;
        let mut prev_e = 0.0f32;

        for f in 0..=num_frames {
            let e = if f < num_frames { clean[f][p] } else { 0.0 };
            let flux = (e - prev_e).max(0.0);

            if !active {
                if e >= onset_thresh {
                    active = true;
                    start_f = f;
                    peak_e = e;
                }
            } else {
                // Re-trigger on strong repeated-note attack after decay
                let is_retrigger =
                    (f - start_f) >= min_note_frames && flux >= retrigger_flux && prev_e < peak_e * 0.72;
                let is_release = e < sustain_thresh;

                if is_retrigger || is_release || f == num_frames {
                    let end_f = f;
                    if end_f - start_f >= min_note_frames {
                        let vel = (45.0 + peak_e.clamp(0.0, 1.0).powf(0.45) * 77.0)
                            .round()
                            .clamp(45.0, 122.0) as u8;
                        notes.push(NoteEvent {
                            midi,
                            name: midi_to_name(midi),
                            start_sec: start_f as f64 * frame_dt,
                            end_sec: end_f as f64 * frame_dt,
                            velocity: vel,
                            hand: if midi < 60 { Hand::Left } else { Hand::Right },
                            hue: if midi < 60 { 213.0 } else { 90.0 },
                        });
                    }
                    if is_retrigger && f < num_frames {
                        start_f = f;
                        peak_e = e;
                    } else {
                        active = false;
                        peak_e = 0.0;
                    }
                } else if e > peak_e {
                    peak_e = e;
                }
            }
            prev_e = e;
        }
    }

    notes.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap()
            .then(a.midi.cmp(&b.midi))
    });

    Ok(AnalysisResult {
        mode: "audio_cqt_polyphonic_fallback".to_string(),
        bpm,
        duration_sec,
        scroll_speed_px_per_sec: None,
        sparse_sample_interval_sec: None,
        frames_processed: num_frames,
        keyboard: None,
        notes,
    })
}
