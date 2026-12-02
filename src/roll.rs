use crate::types::{
    midi_to_name, rgb_to_hsv, AnalysisResult, Hand, KeyGeometry, KeyboardLayout, NoteEvent,
    RgbFrame,
};

#[derive(Debug, Clone, Copy)]
struct CellSample {
    active: bool,
    hue: f32,
    val: f32,
}

/// Extract a 2D (rows x keys) activation + hue + value matrix from a single frame's falling-notes band.
fn sample_roll_band(
    frame: &RgbFrame,
    kb: &KeyboardLayout,
    y_start: usize,
    y_end: usize,
) -> Vec<Vec<CellSample>> {
    let num_rows = y_end.saturating_sub(y_start);
    let num_keys = kb.keys.len();
    let mut grid = vec![
        vec![
            CellSample {
                active: false,
                hue: 0.0,
                val: 0.0
            };
            num_keys
        ];
        num_rows
    ];

    // Precompute safe x sampling intervals per key:
    // - Black keys: tight core around x_center
    // - White keys: strictly exclude adjacent black-key columns so black-key bars never bleed into white keys!
    let x_ranges: Vec<(usize, usize)> = kb
        .keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let (l, r) = if k.is_black {
                let width = (k.x_right - k.x_left).max(2.0);
                let half = (width * 0.25).max(1.0);
                (k.x_center - half, k.x_center + half)
            } else {
                let mut left = k.x_left + 1.5;
                let mut right = k.x_right - 1.5;
                if i > 0 && kb.keys[i - 1].is_black {
                    left = left.max(kb.keys[i - 1].x_right + 1.5);
                }
                if i + 1 < kb.keys.len() && kb.keys[i + 1].is_black {
                    right = right.min(kb.keys[i + 1].x_left - 1.5);
                }
                if right <= left {
                    // Narrow middle white keys (D, G, A) sit tightly between two black keys: use exact center
                    (k.x_center - 1.0, k.x_center + 1.0)
                } else {
                    (left, right)
                }
            };
            let xi0 = (l.floor() as isize).clamp(0, frame.width as isize - 1) as usize;
            let xi1 = (r.ceil() as isize).clamp(xi0 as isize, frame.width as isize - 1) as usize;
            (xi0, xi1)
        })
        .collect();

    for (ry, y) in (y_start..y_end).enumerate() {
        for (ki, &(x0, x1)) in x_ranges.iter().enumerate() {
            let mut total = 0u32;
            let mut colored = 0u32;
            let mut sin_sum = 0.0f32;
            let mut cos_sum = 0.0f32;
            let mut val_sum = 0.0f32;

            for x in x0..=x1 {
                let [r, g, b] = frame.pixel(x, y);
                let (h, s, v) = rgb_to_hsv(r, g, b);
                total += 1;
                // Colored falling bars have strong saturation & brightness; dark watermarks/bg fail V >= 0.42
                if s >= 0.32 && v >= 0.42 {
                    colored += 1;
                    let rad = h.to_radians();
                    sin_sum += rad.sin();
                    cos_sum += rad.cos();
                    val_sum += v;
                }
            }

            let min_cov = if kb.keys[ki].is_black { 0.60 } else { 0.30 };
            if total > 0 && (colored as f32 / total as f32) >= min_cov {
                let mut mean_h = sin_sum.atan2(cos_sum).to_degrees();
                if mean_h < 0.0 {
                    mean_h += 360.0;
                }
                grid[ry][ki] = CellSample {
                    active: true,
                    hue: mean_h,
                    val: val_sum / colored as f32,
                };
            }
        }
    }

    grid
}

/// Convert a 2D global roll grid (where row 0 = earliest time, row N-1 = latest time)
/// into NoteEvents with automatic 2-hand Hue clustering, text-gap healing, and white-to-black overlap suppression.
fn decode_roll_grid(
    grid: &[Vec<CellSample>],
    keys: &[KeyGeometry],
    px_per_sec: f64,
    time_offset_sec: f64,
) -> Vec<NoteEvent> {
    let num_rows = grid.len();
    if num_rows == 0 || px_per_sec <= 0.0 {
        return Vec::new();
    }

    let min_note_rows = ((0.045 * px_per_sec).round() as usize).max(6);
    // Heal small vertical gaps (up to ~12px) caused by white/black note-name labels ("C", "Bb") inside a single bar
    let max_gap_heal = 12usize;

    let mut raw_notes: Vec<(NoteEvent, f32)> = Vec::new();

    for (ki, key) in keys.iter().enumerate() {
        let mut active: Vec<bool> = (0..num_rows).map(|r| grid[r][ki].active).collect();

        // Morphological closing for tiny text-induced gaps ONLY when both sides share the same hue
        let mut r = 0;
        while r < num_rows {
            if active[r] {
                let mut gap_end = r + 1;
                while gap_end < num_rows && !active[gap_end] && (gap_end - r - 1) <= max_gap_heal {
                    gap_end += 1;
                }
                if gap_end < num_rows
                    && active[gap_end]
                    && (gap_end - r - 1) <= max_gap_heal
                    && circular_hue_dist(grid[r][ki].hue, grid[gap_end][ki].hue) < 20.0
                {
                    for k in (r + 1)..gap_end {
                        active[k] = true;
                    }
                }
                r = gap_end;
            } else {
                r += 1;
            }
        }

        // Extract contiguous note runs
        let mut in_note = false;
        let mut start_r = 0usize;
        for row in 0..=num_rows {
            let is_on = row < num_rows && active[row];
            if is_on && !in_note {
                in_note = true;
                start_r = row;
            } else if !is_on && in_note {
                in_note = false;
                let end_r = row;
                if end_r - start_r >= min_note_rows {
                    let mut sin_s = 0.0f32;
                    let mut cos_s = 0.0f32;
                    let mut val_s = 0.0f32;
                    let mut val_cnt = 0u32;
                    for rr in start_r..end_r {
                        if grid[rr][ki].active {
                            let rad = grid[rr][ki].hue.to_radians();
                            sin_s += rad.sin();
                            cos_s += rad.cos();
                            val_s += grid[rr][ki].val;
                            val_cnt += 1;
                        }
                    }
                    let mut hue = sin_s.atan2(cos_s).to_degrees();
                    if hue < 0.0 {
                        hue += 360.0;
                    }
                    let mean_val = val_s / val_cnt.max(1) as f32;

                    raw_notes.push((
                        NoteEvent {
                            midi: key.midi,
                            name: midi_to_name(key.midi),
                            start_sec: time_offset_sec + (start_r as f64 / px_per_sec),
                            end_sec: time_offset_sec + (end_r as f64 / px_per_sec),
                            velocity: 96,
                            hand: Hand::Unknown,
                            hue,
                        },
                        mean_val,
                    ));
                }
            }
        }
    }

    // Note-level ghost suppression:
    // If a black-key note overlaps >= 65% in time with an adjacent white-key note (midi ± 1)
    // that has the SAME hue and similar brightness (not darker like a real black-key bar),
    // it is pure edge-bleed from the wide white-key bar -> drop it!
    let mut notes: Vec<NoteEvent> = Vec::new();
    for (i, (n, val)) in raw_notes.iter().enumerate() {
        if crate::types::is_black_key(n.midi) {
            let dur = (n.end_sec - n.start_sec).max(1e-6);
            let is_ghost = raw_notes.iter().enumerate().any(|(j, (other, other_val))| {
                if i == j || crate::types::is_black_key(other.midi) {
                    return false;
                }
                let pitch_adj = (n.midi as i16 - other.midi as i16).abs() == 1;
                if !pitch_adj {
                    return false;
                }
                let ov = (n.end_sec.min(other.end_sec) - n.start_sec.max(other.start_sec)).max(0.0);
                let ov_ratio = ov / dur;
                ov_ratio >= 0.65
                    && circular_hue_dist(n.hue, other.hue) < 15.0
                    && (val - other_val).abs() < 0.12
            });
            if is_ghost {
                continue;
            }
        }
        notes.push(n.clone());
    }

    // Assign Left / Right hand via 2-means circular Hue clustering
    assign_hands_by_hue(&mut notes);

    notes.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap()
            .then(a.midi.cmp(&b.midi))
    });
    notes
}

fn circular_hue_dist(a: f32, b: f32) -> f32 {
    let d = (a - b).abs();
    d.min(360.0 - d)
}

fn assign_hands_by_hue(notes: &mut [NoteEvent]) {
    if notes.is_empty() {
        return;
    }
    if notes.len() == 1 {
        notes[0].hand = if notes[0].midi < 60 {
            Hand::Left
        } else {
            Hand::Right
        };
        return;
    }

    // Initialize 2 centroids from the two most distant hues
    let mut c0 = notes[0].hue;
    let mut c1 = notes[0].hue;
    let mut max_d = -1.0f32;
    for i in 0..notes.len() {
        for j in (i + 1)..notes.len() {
            let d = circular_hue_dist(notes[i].hue, notes[j].hue);
            if d > max_d {
                max_d = d;
                c0 = notes[i].hue;
                c1 = notes[j].hue;
            }
        }
    }

    // If all notes have nearly the same hue, fall back to middle-C pitch split
    if max_d < 25.0 {
        for n in notes.iter_mut() {
            n.hand = if n.midi < 60 { Hand::Left } else { Hand::Right };
        }
        return;
    }

    // 10 iterations of circular 2-means
    let mut labels = vec![0usize; notes.len()];
    for _ in 0..10 {
        for (i, n) in notes.iter().enumerate() {
            labels[i] = if circular_hue_dist(n.hue, c0) <= circular_hue_dist(n.hue, c1) {
                0
            } else {
                1
            };
        }
        for cluster in 0..2 {
            let mut s = 0.0f32;
            let mut c = 0.0f32;
            let mut cnt = 0usize;
            for (i, n) in notes.iter().enumerate() {
                if labels[i] == cluster {
                    let rad = n.hue.to_radians();
                    s += rad.sin();
                    c += rad.cos();
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let mut h = s.atan2(c).to_degrees();
                if h < 0.0 {
                    h += 360.0;
                }
                if cluster == 0 {
                    c0 = h;
                } else {
                    c1 = h;
                }
            }
        }
    }

    // Cluster with lower average MIDI pitch -> Left Hand, higher -> Right Hand
    let mut sum_midi = [0.0f64; 2];
    let mut cnt = [0usize; 2];
    for (i, n) in notes.iter().enumerate() {
        sum_midi[labels[i]] += n.midi as f64;
        cnt[labels[i]] += 1;
    }
    let avg0 = sum_midi[0] / cnt[0].max(1) as f64;
    let avg1 = sum_midi[1] / cnt[1].max(1) as f64;
    let left_cluster = if avg0 <= avg1 { 0 } else { 1 };

    for (i, n) in notes.iter_mut().enumerate() {
        n.hand = if labels[i] == left_cluster {
            Hand::Left
        } else {
            Hand::Right
        };
    }
}

/// Analyze a single falling-notes screenshot (like image.png).
/// Since a single static frame has no motion, `assumed_roll_span_sec` (default ~2.5s) maps vertical pixels to time.
pub fn analyze_single_frame(
    frame: &RgbFrame,
    kb: &KeyboardLayout,
    assumed_roll_span_sec: f64,
    bpm: f64,
) -> AnalysisResult {
    let y_start = kb.roll_top_y + 4;
    // Stay 6px above red felt line to avoid glow/spark bleed
    let y_end = kb.keyboard_top_y.saturating_sub(6);
    let band_h = y_end.saturating_sub(y_start).max(1);
    let px_per_sec = band_h as f64 / assumed_roll_span_sec.max(0.5);

    let mut grid = sample_roll_band(frame, kb, y_start, y_end);
    // Reverse vertically so row 0 = bottom (earliest note hitting keyboard) and row N-1 = top (future note)
    grid.reverse();

    let notes = decode_roll_grid(&grid, &kb.keys, px_per_sec, 0.0);

    AnalysisResult {
        mode: "vision_single_frame_roll".to_string(),
        bpm,
        duration_sec: assumed_roll_span_sec,
        scroll_speed_px_per_sec: Some(px_per_sec),
        sparse_sample_interval_sec: None,
        frames_processed: 1,
        keyboard: Some(kb.clone()),
        notes,
    }
}

/// Compute 1D per-row note-activity energy signature for fast scroll-speed cross-correlation.
fn row_activity_signature(grid: &[Vec<CellSample>]) -> Vec<f32> {
    grid.iter()
        .map(|row| row.iter().filter(|c| c.active).count() as f32)
        .collect()
}

/// Estimate downward vertical shift `dy > 0` between two roll bands (frame_a at t, frame_b at t + dt).
/// In Synthesia videos, notes fall downward, so content at row `y` in frame_a moves to `y + dy` in frame_b.
pub fn estimate_vertical_shift(
    frame_a: &RgbFrame,
    frame_b: &RgbFrame,
    kb: &KeyboardLayout,
    min_dy: usize,
    max_dy: usize,
) -> Option<(usize, f32)> {
    let y_start = kb.roll_top_y + ((kb.keyboard_top_y - kb.roll_top_y) as f32 * 0.12) as usize;
    let y_end = kb.keyboard_top_y - ((kb.keyboard_top_y - kb.roll_top_y) as f32 * 0.12) as usize;
    let ga = sample_roll_band(frame_a, kb, y_start, y_end);
    let gb = sample_roll_band(frame_b, kb, y_start, y_end);
    let h = ga.len();
    let k = kb.keys.len();
    if h < max_dy + 16 || k == 0 {
        return None;
    }

    let sig_a = row_activity_signature(&ga);
    let sig_b = row_activity_signature(&gb);
    let total_energy: f32 = sig_a.iter().sum::<f32>() + sig_b.iter().sum::<f32>();
    if total_energy < 10.0 {
        return None;
    }

    let mut best_dy = min_dy;
    let mut best_score = -1.0f32;

    for dy in min_dy..=max_dy.min(h - 16) {
        // 2D binary match score across overlapping rows (extremely sharp peak!)
        let overlap = h - dy;
        let mut match_on = 0u32;
        let mut union_on = 0u32;
        for y in 0..overlap {
            for ki in 0..k {
                let a = ga[y][ki].active;
                let b = gb[y + dy][ki].active;
                if a && b {
                    match_on += 1;
                    union_on += 1;
                } else if a || b {
                    union_on += 1;
                }
            }
        }
        let iou = if union_on > 0 {
            match_on as f32 / union_on as f32
        } else {
            0.0
        };
        if iou > best_score {
            best_score = iou;
            best_dy = dy;
        }
    }

    if best_score > 0.15 {
        Some((best_dy, best_score))
    } else {
        None
    }
}

/// 2026 SOTA Sparse-Keyframe Spatio-Temporal Roll Stitcher:
/// Takes sparsely sampled frames (every ~1.5s-2.5s) and stitches their clean middle bands
/// into a single continuous global Piano Roll, then extracts all notes with sub-frame precision.
pub fn stitch_sparse_keyframes(
    frames: &[(f64, RgbFrame)],
    kb: &KeyboardLayout,
    px_per_sec: f64,
    bpm: f64,
) -> AnalysisResult {
    if frames.is_empty() {
        return AnalysisResult {
            mode: "vision_sparse_stitch".to_string(),
            bpm,
            duration_sec: 0.0,
            scroll_speed_px_per_sec: Some(px_per_sec),
            sparse_sample_interval_sec: None,
            frames_processed: 0,
            keyboard: Some(kb.clone()),
            notes: Vec::new(),
        };
    }

    let roll_h = kb.keyboard_top_y.saturating_sub(kb.roll_top_y);
    // Clean band: avoid top 10% (watermarks) and bottom 10% (keyboard glow/sparks)
    let y_start = kb.roll_top_y + (roll_h as f64 * 0.10) as usize;
    let y_end = kb.keyboard_top_y - (roll_h as f64 * 0.10) as usize;
    let band_h = y_end.saturating_sub(y_start).max(1);
    let num_keys = kb.keys.len();

    // Time offset of the bottom of the clean band relative to keyboard hit line
    let bottom_lead_sec = (kb.keyboard_top_y - y_end) as f64 / px_per_sec;
    let t0 = frames[0].0;
    let t_last = frames.last().unwrap().0;
    let total_span_sec = (t_last - t0) + (band_h as f64 / px_per_sec) + bottom_lead_sec;
    let total_rows = ((total_span_sec * px_per_sec).ceil() as usize).max(band_h + 1);

    let mut global_grid = vec![
        vec![
            CellSample {
                active: false,
                hue: 0.0,
                val: 0.0
            };
            num_keys
        ];
        total_rows
    ];

    for &(t, ref frame) in frames {
        let band = sample_roll_band(frame, kb, y_start, y_end);
        // Row `r` in `band` (0 = top, band_h-1 = bottom) hits the keyboard at:
        // hit_time = t + (kb.keyboard_top_y - (y_start + r)) / px_per_sec
        for r in 0..band.len() {
            let y_screen = y_start + r;
            let hit_time = t + (kb.keyboard_top_y - y_screen) as f64 / px_per_sec;
            let global_row = ((hit_time - t0) * px_per_sec).round() as isize;
            if global_row >= 0 && (global_row as usize) < total_rows {
                let gr = global_row as usize;
                for ki in 0..num_keys {
                    // Union / prefer active cell (clean overlap stitching)
                    if band[r][ki].active {
                        global_grid[gr][ki] = band[r][ki];
                    }
                }
            }
        }
    }

    let avg_dt = if frames.len() > 1 {
        Some((t_last - t0) / (frames.len() - 1) as f64)
    } else {
        None
    };

    let notes = decode_roll_grid(&global_grid, &kb.keys, px_per_sec, t0);

    AnalysisResult {
        mode: "vision_sparse_stitch".to_string(),
        bpm,
        duration_sec: total_span_sec,
        scroll_speed_px_per_sec: Some(px_per_sec),
        sparse_sample_interval_sec: avg_dt,
        frames_processed: frames.len(),
        keyboard: Some(kb.clone()),
        notes,
    }
}
