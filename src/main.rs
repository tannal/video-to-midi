mod audio;
mod ingest;
mod keyboard;
mod midi;
mod pipeline;
mod roll;
mod server;
mod types;

use crate::audio::InferenceBackend;
use crate::midi::write_midi_file;
use crate::pipeline::{
    analyze_image_file, transcribe_video_file, transcribe_youtube_url, TranscribeMode,
};
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "video-to-midi", version, about = "2026 SOTA Video/YouTube-to-MIDI engine (Zero-OpenCV, Zero-Python)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Analyze a single falling-notes screenshot (PNG/JPG) and export MIDI + JSON
    AnalyzeImage {
        /// Input image path
        input: PathBuf,
        /// Output MIDI path
        #[arg(short, long, default_value = "output.mid")]
        midi: PathBuf,
        /// Optional JSON output path
        #[arg(short, long)]
        json: Option<PathBuf>,
        /// Assumed vertical time span of the roll in seconds (typically 1.5 - 3.0s)
        #[arg(long, default_value_t = 2.5)]
        span_sec: f64,
        /// Tempo BPM for MIDI export
        #[arg(long, default_value_t = 120.0)]
        bpm: f64,
    },
    /// Transcribe a local video, audio file, or YouTube URL (auto Synthesia vision + polyphonic audio fallback)
    Transcribe {
        /// Local video/audio path OR YouTube URL (https://...)
        input: String,
        /// Output MIDI path
        #[arg(short, long, default_value = "output.mid")]
        midi: PathBuf,
        /// Optional JSON output path
        #[arg(short, long)]
        json: Option<PathBuf>,
        /// Tempo BPM for MIDI export
        #[arg(long, default_value_t = 120.0)]
        bpm: f64,
        /// Engine mode: auto (Synthesia vision + audio fallback) | vision | audio
        #[arg(long, default_value = "auto")]
        mode: String,
        /// Hardware inference backend for Audio-to-MIDI (cpu | cuda | tenstorrent)
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Optional Netscape cookies.txt file for authenticated YouTube downloads
        #[arg(long)]
        cookies: Option<PathBuf>,
        /// Optional browser name to load cookies from (e.g. chrome, firefox, safari)
        #[arg(long)]
        cookies_from_browser: Option<String>,
    },
    /// Launch the interactive Web Piano Roll preview server
    Serve {
        /// Bind address
        #[arg(long, default_value = "0.0.0.0:8080")]
        addr: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::AnalyzeImage {
            input,
            midi,
            json,
            span_sec,
            bpm,
        } => {
            let res = analyze_image_file(&input, span_sec, bpm)?;
            write_midi_file(&midi, &res.notes, res.bpm)?;
            if let Some(jp) = json {
                std::fs::write(&jp, serde_json::to_string_pretty(&res)?)?;
            }
            print_summary(&res, &midi);
        }
        Commands::Transcribe {
            input,
            midi,
            json,
            bpm,
            mode,
            backend,
            cookies,
            cookies_from_browser,
        } => {
            let hw = match backend.as_str() {
                "cuda" => InferenceBackend::CudaTensorRt,
                "tenstorrent" | "tt" => InferenceBackend::TenstorrentTtForge,
                _ => InferenceBackend::CpuOnnx,
            };
            let tmode = match mode.as_str() {
                "vision" => TranscribeMode::Vision,
                "audio" => TranscribeMode::Audio,
                _ => TranscribeMode::Auto,
            };
            let res = if input.starts_with("http://") || input.starts_with("https://") {
                let tmp = std::env::temp_dir().join("video-to-midi-yt");
                std::fs::create_dir_all(&tmp)?;
                transcribe_youtube_url(
                    &input,
                    &tmp,
                    bpm,
                    hw,
                    tmode,
                    cookies.as_deref(),
                    cookies_from_browser.as_deref(),
                )?
            } else {
                transcribe_video_file(std::path::Path::new(&input), bpm, hw, tmode)?
            };
            write_midi_file(&midi, &res.notes, res.bpm)?;
            if let Some(jp) = json {
                std::fs::write(&jp, serde_json::to_string_pretty(&res)?)?;
            }
            print_summary(&res, &midi);
        }
        Commands::Serve { addr } => {
            server::run_server(&addr)?;
        }
    }
    Ok(())
}

fn print_summary(res: &types::AnalysisResult, midi_path: &std::path::Path) {
    println!("Mode:      {}", res.mode);
    if let Some(kb) = &res.keyboard {
        println!(
            "Keyboard:  {} keys detected (MIDI {}..{}, y={}..{})",
            kb.keys.len(),
            kb.keys.first().map(|k| k.name.as_str()).unwrap_or("-"),
            kb.keys.last().map(|k| k.name.as_str()).unwrap_or("-"),
            kb.keyboard_top_y,
            kb.keyboard_bottom_y
        );
    }
    if let Some(v) = res.scroll_speed_px_per_sec {
        println!("Speed:     {:.1} px/s", v);
    }
    if let Some(dt) = res.sparse_sample_interval_sec {
        println!("Sparse dt: {:.2}s ({} frames processed)", dt, res.frames_processed);
    }
    println!("Notes:     {} extracted -> {}", res.notes.len(), midi_path.display());
    for n in &res.notes {
        println!(
            "  [{:5}] {:>3} (MIDI {:>3})  {:.3}s -> {:.3}s  vel={:>3}  hue={:.0}°",
            format!("{:?}", n.hand),
            n.name,
            n.midi,
            n.start_sec,
            n.end_sec,
            n.velocity,
            n.hue
        );
    }
}
