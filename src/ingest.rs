use crate::types::RgbFrame;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct VideoMeta {
    pub width: usize,
    pub height: usize,
    pub duration_sec: f64,
    #[allow(dead_code)]
    pub fps: f64,
}

/// Probe video dimensions, fps, and duration using ffprobe.
pub fn probe_video(path: &Path) -> Result<VideoMeta> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            path.to_str().context("invalid path")?,
        ])
        .output()
        .context("failed to run ffprobe (is ffmpeg installed?)")?;

    if !out.status.success() {
        bail!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let stream = v["streams"]
        .as_array()
        .and_then(|a| a.first())
        .context("no video stream found")?;
    let width = stream["width"].as_u64().context("missing width")? as usize;
    let height = stream["height"].as_u64().context("missing height")? as usize;
    let duration_sec = v["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);

    let fps = stream["r_frame_rate"]
        .as_str()
        .and_then(|s| {
            let mut parts = s.split('/');
            let num: f64 = parts.next()?.parse().ok()?;
            let den: f64 = parts.next().unwrap_or("1").parse().ok()?;
            if den > 0.0 {
                Some(num / den)
            } else {
                None
            }
        })
        .unwrap_or(30.0);

    Ok(VideoMeta {
        width,
        height,
        duration_sec,
        fps,
    })
}

/// Extract a single RGB24 frame at timestamp `time_sec` using fast input seeking (`-ss` before `-i`).
pub fn extract_frame_at(path: &Path, meta: &VideoMeta, time_sec: f64) -> Result<RgbFrame> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-ss",
            &format!("{:.3}", time_sec.max(0.0)),
            "-i",
            path.to_str().context("invalid path")?,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .context("failed to run ffmpeg")?;

    let expected = meta.width * meta.height * 3;
    if !out.status.success() || out.stdout.len() < expected {
        bail!(
            "failed to extract frame at {:.2}s (got {} bytes, expected {})",
            time_sec,
            out.stdout.len(),
            expected
        );
    }

    Ok(RgbFrame {
        width: meta.width,
        height: meta.height,
        data: out.stdout[..expected].to_vec(),
    })
}

fn ytdlp_supports_js_runtimes() -> bool {
    Command::new("yt-dlp")
        .arg("--help")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("--js-runtimes"))
        .unwrap_or(false)
}

/// Download a YouTube video (720p max mp4) to a temp path using yt-dlp.
pub fn download_youtube(
    url: &str,
    out_dir: &Path,
    cookies: Option<&Path>,
    cookies_from_browser: Option<&str>,
) -> Result<PathBuf> {
    let out_tmpl = out_dir.join("yt_%(id)s.%(ext)s");
    let mut cmd = Command::new("yt-dlp");
    if ytdlp_supports_js_runtimes() {
        cmd.args(["--js-runtimes", "node"]);
    }
    cmd.args([
        "--fragment-retries",
        "2",
        "-f",
        "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        out_tmpl.to_str().context("invalid path")?,
    ]);
    if let Some(c) = cookies {
        cmd.args(["--cookies", c.to_str().context("invalid cookies path")?]);
    }
    if let Some(browser) = cookies_from_browser {
        cmd.args(["--cookies-from-browser", browser]);
    }
    cmd.arg(url);

    let status = cmd
        .status()
        .context("failed to run yt-dlp (install yt-dlp for YouTube URL support)")?;

    if !status.success() {
        bail!(
            "yt-dlp exited with status {} (hint: YouTube may block datacenter IPs without --cookies or --cookies-from-browser)",
            status
        );
    }

    // Return the most recently modified .mp4 in out_dir
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(out_dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("mp4") {
            let mtime = entry.metadata()?.modified()?;
            if best.as_ref().map_or(true, |(t, _)| mtime > *t) {
                best = Some((mtime, p));
            }
        }
    }
    best.map(|(_, p)| p)
        .context("yt-dlp succeeded but no mp4 found")
}
