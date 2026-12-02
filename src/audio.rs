use crate::types::NoteEvent;
use anyhow::Result;
use std::path::Path;
use std::process::Command;

/// Hardware-agnostic inference backend abstraction for non-Synthesia Audio-to-MIDI fallback (Basic Pitch ONNX).
#[derive(Debug, Clone, Copy)]
pub enum InferenceBackend {
    CpuOnnx,
    CudaTensorRt,
    TenstorrentTtForge,
}

impl InferenceBackend {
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

/// Extract mono 22.05 kHz f32 PCM samples from a video/audio file using ffmpeg.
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
        // Perceptual log-like compression into expressive piano velocity range [45, 122]
        let norm = (rms / max_rms).clamp(0.0, 1.0).powf(0.45);
        n.velocity = (45.0 + norm * 77.0).round().clamp(45.0, 122.0) as u8;
    }
}
