use crate::types::{Hand, NoteEvent};
use anyhow::Result;
use std::fs;
use std::path::Path;

const TICKS_PER_QUARTER: u16 = 480;

fn write_vlq(out: &mut Vec<u8>, mut value: u32) {
    let mut buf = [0u8; 5];
    let mut idx = 0;
    buf[idx] = (value & 0x7F) as u8;
    value >>= 7;
    while value > 0 {
        idx += 1;
        buf[idx] = ((value & 0x7F) as u8) | 0x80;
        value >>= 7;
    }
    for i in (0..=idx).rev() {
        out.push(buf[i]);
    }
}

fn build_track_chunk(events: &[u8]) -> Vec<u8> {
    let mut chunk = Vec::with_capacity(events.len() + 12);
    chunk.extend_from_slice(b"MTrk");
    // Append End of Track meta-event
    let total_len = (events.len() + 4) as u32;
    chunk.extend_from_slice(&total_len.to_be_bytes());
    chunk.extend_from_slice(events);
    chunk.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
    chunk
}

fn build_note_track(notes: &[&NoteEvent], bpm: f64, channel: u8, track_name: &str) -> Vec<u8> {
    let mut raw: Vec<(u32, u8, u8, u8)> = Vec::with_capacity(notes.len() * 2);
    let ticks_per_sec = (bpm / 60.0) * TICKS_PER_QUARTER as f64;

    for n in notes {
        let start_tick = (n.start_sec.max(0.0) * ticks_per_sec).round() as u32;
        let end_tick = ((n.end_sec.max(n.start_sec + 0.03)) * ticks_per_sec).round() as u32;
        let vel = n.velocity.clamp(1, 127);
        raw.push((start_tick, 0x90 | (channel & 0x0F), n.midi & 0x7F, vel));
        raw.push((end_tick, 0x80 | (channel & 0x0F), n.midi & 0x7F, 0));
    }

    // Sort by tick, Note-Off before Note-On at the same tick to prevent stuck notes
    raw.sort_by_key(|&(tick, status, pitch, _)| (tick, (status & 0xF0) == 0x90, pitch));

    let mut data = Vec::new();
    // Track Name Meta Event
    data.push(0x00);
    data.push(0xFF);
    data.push(0x03);
    write_vlq(&mut data, track_name.len() as u32);
    data.extend_from_slice(track_name.as_bytes());

    // Program Change: Acoustic Grand Piano (0)
    data.push(0x00);
    data.push(0xC0 | (channel & 0x0F));
    data.push(0x00);

    let mut last_tick = 0u32;
    for (tick, status, d1, d2) in raw {
        let delta = tick.saturating_sub(last_tick);
        last_tick = tick;
        write_vlq(&mut data, delta);
        data.push(status);
        data.push(d1);
        data.push(d2);
    }

    build_track_chunk(&data)
}

/// Encode notes into Standard MIDI File (SMF Type 1) bytes:
/// Track 0: Tempo & time signature
/// Track 1: Right Hand (Channel 0)
/// Track 2: Left Hand (Channel 1)
pub fn encode_midi(notes: &[NoteEvent], bpm: f64) -> Vec<u8> {
    let bpm = bpm.clamp(30.0, 300.0);
    let us_per_quarter = (60_000_000.0 / bpm).round() as u32;

    let mut rh: Vec<&NoteEvent> = Vec::new();
    let mut lh: Vec<&NoteEvent> = Vec::new();
    for n in notes {
        match n.hand {
            Hand::Left => lh.push(n),
            Hand::Right | Hand::Unknown => rh.push(n),
        }
    }

    // Tempo Track
    let mut tempo_data = Vec::new();
    // Set Tempo (FF 51 03 tt tt tt)
    tempo_data.extend_from_slice(&[
        0x00,
        0xFF,
        0x51,
        0x03,
        ((us_per_quarter >> 16) & 0xFF) as u8,
        ((us_per_quarter >> 8) & 0xFF) as u8,
        (us_per_quarter & 0xFF) as u8,
    ]);
    // Time signature 4/4
    tempo_data.extend_from_slice(&[0x00, 0xFF, 0x58, 0x04, 0x04, 0x02, 0x18, 0x08]);

    let mut tracks = vec![build_track_chunk(&tempo_data)];
    if !rh.is_empty() {
        tracks.push(build_note_track(&rh, bpm, 0, "Right Hand"));
    }
    if !lh.is_empty() {
        tracks.push(build_note_track(&lh, bpm, 1, "Left Hand"));
    }

    let mut out = Vec::new();
    // MThd header: format 1, num_tracks, division
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&6u32.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&(tracks.len() as u16).to_be_bytes());
    out.extend_from_slice(&TICKS_PER_QUARTER.to_be_bytes());

    for t in tracks {
        out.extend_from_slice(&t);
    }
    out
}

pub fn write_midi_file(path: &Path, notes: &[NoteEvent], bpm: f64) -> Result<()> {
    let bytes = encode_midi(notes, bpm);
    fs::write(path, bytes)?;
    Ok(())
}
