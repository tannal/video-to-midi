use crate::audio::InferenceBackend;
use crate::midi::encode_midi;
use crate::pipeline::{
    analyze_image_file, transcribe_video_file, transcribe_youtube_url, TranscribeMode,
};
use crate::types::AnalysisResult;
use anyhow::Result;
use serde::Deserialize;
use std::fs;
use std::sync::{Arc, Mutex};
use tiny_http::{Header, Method, Response, Server, StatusCode};

const INDEX_HTML: &str = include_str!("../web/index.html");

#[derive(Deserialize)]
struct UrlRequest {
    url: String,
    bpm: Option<f64>,
}

pub fn run_server(addr: &str) -> Result<()> {
    let server = Server::http(addr).map_err(|e| anyhow::anyhow!("bind {}: {}", addr, e))?;
    let last_midi: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let tmp_dir = std::env::temp_dir().join("video-to-midi-server");
    fs::create_dir_all(&tmp_dir)?;

    println!("video-to-midi server listening on http://{}", addr);

    for mut req in server.incoming_requests() {
        let url_path = req.url().to_string();
        let method = req.method().clone();

        match (method, url_path.as_str()) {
            (Method::Get, "/") | (Method::Get, "/index.html") => {
                let resp = Response::from_string(INDEX_HTML).with_header(
                    Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap(),
                );
                let _ = req.respond(resp);
            }
            (Method::Get, "/api/midi") => {
                let bytes = last_midi.lock().unwrap().clone();
                if bytes.is_empty() {
                    let _ = req.respond(Response::from_string("No MIDI generated yet").with_status_code(StatusCode(404)));
                } else {
                    let resp = Response::from_data(bytes)
                        .with_header(Header::from_bytes("Content-Type", "audio/midi").unwrap())
                        .with_header(
                            Header::from_bytes(
                                "Content-Disposition",
                                "attachment; filename=\"transcribed.mid\"",
                            )
                            .unwrap(),
                        );
                    let _ = req.respond(resp);
                }
            }
            (Method::Post, "/api/analyze-url") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                let parsed: Result<UrlRequest, _> = serde_json::from_str(&body);
                match parsed {
                    Ok(payload) => {
                        let bpm = payload.bpm.unwrap_or(120.0);
                        match transcribe_youtube_url(
                            &payload.url,
                            &tmp_dir,
                            bpm,
                            InferenceBackend::CpuOnnx,
                            TranscribeMode::Auto,
                            None,
                            None,
                        ) {
                            Ok(res) => respond_result(req, &res, &last_midi),
                            Err(e) => respond_err(req, &e.to_string()),
                        }
                    }
                    Err(e) => respond_err(req, &format!("Invalid JSON: {}", e)),
                }
            }
            (Method::Post, p) if p.starts_with("/api/upload") => {
                // Raw file body upload with ?ext=png|mp4|mp3|wav
                let is_image = p.contains("ext=png")
                    || p.contains("ext=jpg")
                    || p.contains("ext=jpeg")
                    || p.contains("ext=webp");
                let ext = if p.contains("ext=png") {
                    "png"
                } else if p.contains("ext=jpg") || p.contains("ext=jpeg") {
                    "jpg"
                } else if p.contains("ext=webp") {
                    "webp"
                } else if p.contains("ext=mp3") {
                    "mp3"
                } else if p.contains("ext=wav") {
                    "wav"
                } else {
                    "mp4"
                };

                let mut buf = Vec::new();
                let _ = req.as_reader().read_to_end(&mut buf);
                let file_path = tmp_dir.join(format!("upload.{}", ext));
                if let Err(e) = fs::write(&file_path, &buf) {
                    respond_err(req, &e.to_string());
                    continue;
                }

                let res = if is_image {
                    analyze_image_file(&file_path, 2.5, 120.0)
                } else {
                    transcribe_video_file(
                        &file_path,
                        120.0,
                        InferenceBackend::CpuOnnx,
                        TranscribeMode::Auto,
                    )
                };

                match res {
                    Ok(r) => respond_result(req, &r, &last_midi),
                    Err(e) => respond_err(req, &e.to_string()),
                }
            }
            _ => {
                let _ = req.respond(Response::from_string("Not Found").with_status_code(StatusCode(404)));
            }
        }
    }
    Ok(())
}

fn respond_result(
    req: tiny_http::Request,
    res: &AnalysisResult,
    last_midi: &Arc<Mutex<Vec<u8>>>,
) {
    let midi_bytes = encode_midi(&res.notes, res.bpm);
    *last_midi.lock().unwrap() = midi_bytes;
    let json = serde_json::to_string(res).unwrap_or_else(|_| "{}".to_string());
    let resp = Response::from_string(json)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap());
    let _ = req.respond(resp);
}

fn respond_err(req: tiny_http::Request, msg: &str) {
    let body = serde_json::json!({ "error": msg }).to_string();
    let resp = Response::from_string(body)
        .with_status_code(StatusCode(400))
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap());
    let _ = req.respond(resp);
}
