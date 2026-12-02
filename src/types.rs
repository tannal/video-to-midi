use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    /// Tightly packed RGB24 bytes: len == width * height * 3
    pub data: Vec<u8>,
}

impl RgbFrame {
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let idx = (y * self.width + x) * 3;
        [self.data[idx], self.data[idx + 1], self.data[idx + 2]]
    }

    #[inline]
    pub fn luma(&self, x: usize, y: usize) -> f32 {
        let [r, g, b] = self.pixel(x, y);
        0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32
    }

    pub fn from_image(img: &image::RgbImage) -> Self {
        Self {
            width: img.width() as usize,
            height: img.height() as usize,
            data: img.as_raw().clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hand {
    Left,
    Right,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyGeometry {
    pub midi: u8,
    pub name: String,
    pub is_black: bool,
    pub x_center: f32,
    pub x_left: f32,
    pub x_right: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyboardLayout {
    pub frame_width: usize,
    pub frame_height: usize,
    pub roll_top_y: usize,
    pub keyboard_top_y: usize,
    pub keyboard_bottom_y: usize,
    pub keys: Vec<KeyGeometry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteEvent {
    pub midi: u8,
    pub name: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub velocity: u8,
    pub hand: Hand,
    /// Average HSV hue (0..360) for visualization / debugging
    pub hue: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisResult {
    pub mode: String,
    pub bpm: f64,
    pub duration_sec: f64,
    pub scroll_speed_px_per_sec: Option<f64>,
    pub sparse_sample_interval_sec: Option<f64>,
    pub frames_processed: usize,
    pub keyboard: Option<KeyboardLayout>,
    pub notes: Vec<NoteEvent>,
}

pub fn midi_to_name(midi: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B",
    ];
    let octave = (midi as i32 / 12) - 1;
    format!("{}{}", NAMES[(midi % 12) as usize], octave)
}

pub fn is_black_key(midi: u8) -> bool {
    matches!(midi % 12, 1 | 3 | 6 | 8 | 10)
}

/// Convert RGB (0..255) to (Hue 0..360, Saturation 0..1, Value 0..1)
#[inline]
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;
    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let h = if delta < 1e-5 {
        0.0
    } else if (max - rf).abs() < 1e-5 {
        60.0 * (((gf - bf) / delta) % 6.0)
    } else if (max - gf).abs() < 1e-5 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };
    let h = if h < 0.0 { h + 360.0 } else { h };
    let s = if max < 1e-5 { 0.0 } else { delta / max };
    (h, s, max)
}
