use crate::types::{is_black_key, midi_to_name, KeyGeometry, KeyboardLayout, RgbFrame};

/// Automatically detects a Synthesia / falling-notes piano keyboard at the bottom of the frame.
/// Zero OpenCV dependencies: purely uses horizontal luminance profiles and [2, 3] black-key pattern matching.
pub fn detect_keyboard(frame: &RgbFrame) -> Option<KeyboardLayout> {
    let w = frame.width;
    let h = frame.height;
    if w < 160 || h < 120 {
        return None;
    }

    // 1. Compute mean luma per row
    let mut row_luma = vec![0.0f32; h];
    for y in 0..h {
        let mut sum = 0.0f32;
        for x in (0..w).step_by(2) {
            sum += frame.luma(x, y);
        }
        row_luma[y] = sum / ((w + 1) / 2) as f32;
    }

    // 2. Find top of active content (skip black letterbox bars at top)
    let mut roll_top_y = 0usize;
    for y in 0..(h / 3) {
        if row_luma[y] > 18.0 {
            roll_top_y = y;
            break;
        }
    }

    // 3. Find keyboard_top_y: sharpest upward jump from dark roll background (above < 90) to bright keyboard (below > 105)
    let search_start = (h as f32 * 0.45) as usize;
    let search_end = (h as f32 * 0.92) as usize;
    let mut best_y = 0usize;
    let mut best_jump = 0.0f32;

    for y in search_start..search_end {
        let above: f32 = (2..=8).map(|d| row_luma[y.saturating_sub(d)]).sum::<f32>() / 7.0;
        let below: f32 = (2..=9)
            .map(|d| row_luma[(y + d).min(h - 1)])
            .sum::<f32>()
            / 8.0;
        let jump = below - above;
        if above < 90.0 && below > 105.0 && jump > best_jump {
            best_jump = jump;
            best_y = y;
        }
    }

    if best_jump < 40.0 {
        return None;
    }

    // Refine keyboard_top_y to exact first bright row
    let mut keyboard_top_y = best_y;
    while keyboard_top_y + 1 < h && row_luma[keyboard_top_y] < 100.0 {
        keyboard_top_y += 1;
    }

    // 4. Find keyboard_bottom_y by walking downward from keyboard_top_y until dark bottom border
    let mut keyboard_bottom_y = h - 1;
    for y in (keyboard_top_y + 15)..h {
        if row_luma[y] < 60.0 {
            keyboard_bottom_y = y.saturating_sub(1);
            break;
        }
    }

    let kb_height = keyboard_bottom_y.saturating_sub(keyboard_top_y);
    if kb_height < 20 {
        return None;
    }

    // 5. Find left/right horizontal bounds of the keyboard (skip side black bars)
    let lower_y1 = keyboard_top_y + (kb_height as f32 * 0.65) as usize;
    let lower_y2 = keyboard_top_y + (kb_height as f32 * 0.90) as usize;

    let mut col_lower_luma = vec![0.0f32; w];
    for x in 0..w {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for y in lower_y1..=lower_y2.min(h - 1) {
            sum += frame.luma(x, y);
            cnt += 1;
        }
        col_lower_luma[x] = sum / cnt.max(1) as f32;
    }

    let kb_left = (0..w).find(|&x| col_lower_luma[x] > 100.0).unwrap_or(0);
    let kb_right = (0..w)
        .rev()
        .find(|&x| col_lower_luma[x] > 100.0)
        .unwrap_or(w - 1);
    if kb_right <= kb_left + 100 {
        return None;
    }

    // 6. Detect black key centers in the upper band of the keyboard (20%..48% height)
    let upper_y1 = keyboard_top_y + (kb_height as f32 * 0.20) as usize;
    let upper_y2 = keyboard_top_y + (kb_height as f32 * 0.48) as usize;

    let mut is_dark_col = vec![false; w];
    for x in kb_left..=kb_right {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for y in upper_y1..=upper_y2.min(h - 1) {
            sum += frame.luma(x, y);
            cnt += 1;
        }
        let avg = sum / cnt.max(1) as f32;
        is_dark_col[x] = avg < 70.0;
    }

    // Extract contiguous dark runs = candidate black keys
    let mut black_runs: Vec<(usize, usize)> = Vec::new();
    let mut in_run = false;
    let mut run_start = 0usize;
    for x in kb_left..=kb_right {
        if is_dark_col[x] && !in_run {
            in_run = true;
            run_start = x;
        } else if !is_dark_col[x] && in_run {
            in_run = false;
            let len = x - run_start;
            if len >= 3 {
                black_runs.push((run_start, x - 1));
            }
        }
    }
    if in_run && kb_right >= run_start + 3 {
        black_runs.push((run_start, kb_right));
    }

    // Filter out thin divider lines (black keys have consistent width ~median width)
    if black_runs.len() < 10 {
        return None;
    }
    let mut widths: Vec<usize> = black_runs.iter().map(|(a, b)| b - a + 1).collect();
    widths.sort_unstable();
    let median_bw = widths[widths.len() / 2] as f32;
    let black_keys: Vec<(f32, f32, f32)> = black_runs
        .into_iter()
        .filter(|(a, b)| {
            let len = (b - a + 1) as f32;
            len >= median_bw * 0.55 && len <= median_bw * 1.65
        })
        .map(|(a, b)| ((a as f32 + b as f32) * 0.5, a as f32, b as f32))
        .collect();

    if black_keys.len() < 10 {
        return None;
    }

    // 7. Group black keys into 2-groups (C#, D#) and 3-groups (F#, G#, A#) via inter-key gap
    let mut gaps: Vec<f32> = black_keys
        .windows(2)
        .map(|pair| pair[1].0 - pair[0].0)
        .collect();
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let small_gap = gaps[gaps.len() / 3]; // gap within a group ≈ 1 white key width
    let large_gap_thresh = small_gap * 1.45;

    let mut groups: Vec<Vec<(f32, f32, f32)>> = Vec::new();
    let mut cur = vec![black_keys[0]];
    for i in 1..black_keys.len() {
        if black_keys[i].0 - black_keys[i - 1].0 > large_gap_thresh {
            groups.push(cur);
            cur = vec![black_keys[i]];
        } else {
            cur.push(black_keys[i]);
        }
    }
    groups.push(cur);

    // Estimate average white key width from octave spans (5 black keys = 7 white keys)
    let mut octave_spans = Vec::new();
    for i in 0..black_keys.len().saturating_sub(5) {
        octave_spans.push(black_keys[i + 5].0 - black_keys[i].0);
    }
    let white_key_w = if !octave_spans.is_empty() {
        octave_spans.sort_by(|a, b| a.partial_cmp(b).unwrap());
        octave_spans[octave_spans.len() / 2] / 7.0
    } else {
        small_gap
    };

    // Determine starting MIDI note by finding the first clean 2-group (C#, D#) or 3-group (F#, G#, A#)
    // Standard 88-key piano has 36 black keys: [1 (Bb0), 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3]
    // Find the first group of size 2 followed by 3 (or 3 followed by 2) to anchor C# or F#
    let mut anchor_black_idx = 0usize;
    let mut anchor_pc = 1u8; // 1 = C#, 6 = F#
    let mut running_idx = 0usize;
    for gi in 0..groups.len() {
        if groups[gi].len() == 2 && gi + 1 < groups.len() && groups[gi + 1].len() == 3 {
            anchor_black_idx = running_idx;
            anchor_pc = 1; // C#
            break;
        }
        if groups[gi].len() == 3 && gi + 1 < groups.len() && groups[gi + 1].len() == 2 {
            anchor_black_idx = running_idx;
            anchor_pc = 6; // F#
            break;
        }
        running_idx += groups[gi].len();
    }

    // Choose octave so middle of keyboard is near Middle C / F4 (MIDI ~64 for 88-key)
    let total_white_keys_est = ((kb_right - kb_left) as f32 / white_key_w).round() as i32;
    let anchor_x = black_keys[anchor_black_idx].0;
    let white_keys_before_anchor = ((anchor_x - kb_left as f32) / white_key_w).round() as i32;

    // For a standard 88-key keyboard (52 white keys), A0=21, B0=23, C1=24, C#1=25 (2 white keys before C#1)
    let best_anchor_midi: u8 = if (total_white_keys_est - 52).abs() <= 2 {
        // Standard 88-key keyboard: anchor_pc=1 -> C#1 (25) if ~2 white keys before it
        let mut candidates = Vec::new();
        for oct in 0..=8 {
            let m = (oct + 1) * 12 + anchor_pc as i32;
            if (21..=108).contains(&m) {
                // Count white keys between A0 (21) and m
                let wk_before = (21..m).filter(|&k| !is_black_key(k as u8)).count() as i32;
                candidates.push(((wk_before - white_keys_before_anchor).abs(), m as u8));
            }
        }
        candidates.sort_by_key(|&(err, _)| err);
        candidates[0].1
    } else {
        // Partial keyboard (e.g., 61-key or cropped): center around MIDI 60..64
        let center_x = (kb_left + kb_right) as f32 * 0.5;
        let white_offset_from_center = ((anchor_x - center_x) / white_key_w).round() as i32;
        let approx_midi = 64 + (white_offset_from_center as f32 * (12.0 / 7.0)).round() as i32;
        let mut best_m = 60 + anchor_pc;
        let mut best_diff = 999;
        for oct in 0..=8 {
            let m = (oct + 1) * 12 + anchor_pc as i32;
            let diff = (m - approx_midi).abs();
            if diff < best_diff && (21..=108).contains(&m) {
                best_diff = diff;
                best_m = m as u8;
            }
        }
        best_m
    };

    // Map every detected black key to its exact MIDI pitch
    let mut black_midi_map: Vec<(u8, f32, f32, f32)> = Vec::new();
    // Walk backward from anchor_black_idx
    let mut cur_m = best_anchor_midi;
    let mut rev_entries = Vec::new();
    for i in (0..anchor_black_idx).rev() {
        cur_m = prev_black_midi(cur_m);
        rev_entries.push((cur_m, black_keys[i].0, black_keys[i].1, black_keys[i].2));
    }
    rev_entries.reverse();
    black_midi_map.extend(rev_entries);
    black_midi_map.push((
        best_anchor_midi,
        black_keys[anchor_black_idx].0,
        black_keys[anchor_black_idx].1,
        black_keys[anchor_black_idx].2,
    ));
    cur_m = best_anchor_midi;
    for bk in black_keys.iter().skip(anchor_black_idx + 1) {
        cur_m = next_black_midi(cur_m);
        if cur_m <= 108 {
            black_midi_map.push((cur_m, bk.0, bk.1, bk.2));
        }
    }

    // Linear regression of white-key index -> x_left to place all white keys with sub-pixel accuracy
    // White key index w_idx: C0 = 0, D0 = 1, E0 = 2, F0 = 3, G0 = 4, A0 = 5, B0 = 6, ...
    // Black key sits near the boundary between white_index(m-1) and white_index(m+1)
    let mut sum_w = 0.0f64;
    let mut sum_x = 0.0f64;
    let mut sum_ww = 0.0f64;
    let mut sum_wx = 0.0f64;
    let n = black_midi_map.len() as f64;
    for &(m, cx, _, _) in &black_midi_map {
        // The boundary between the two adjacent white keys is white_idx(m + 1)
        let boundary_w = midi_to_white_index(m + 1) as f64;
        sum_w += boundary_w;
        sum_x += cx as f64;
        sum_ww += boundary_w * boundary_w;
        sum_wx += boundary_w * cx as f64;
    }
    let denom = (n * sum_ww - sum_w * sum_w).max(1e-6);
    let slope = (n * sum_wx - sum_w * sum_x) / denom; // exact white_key_w
    let intercept = (sum_x - slope * sum_w) / n;

    // Build full list of keys visible within [kb_left, kb_right]
    let min_midi = black_midi_map
        .first()
        .map(|(m, _, _, _)| m.saturating_sub(2).max(21))
        .unwrap_or(21);
    let max_midi = black_midi_map
        .last()
        .map(|(m, _, _, _)| (m + 2).min(108))
        .unwrap_or(108);

    let mut keys = Vec::new();
    for m in min_midi..=max_midi {
        if is_black_key(m) {
            if let Some(&(_, cx, xl, xr)) = black_midi_map.iter().find(|&&(bm, _, _, _)| bm == m) {
                keys.push(KeyGeometry {
                    midi: m,
                    name: midi_to_name(m),
                    is_black: true,
                    x_center: cx,
                    x_left: xl,
                    x_right: xr,
                });
            }
        } else {
            let wi = midi_to_white_index(m) as f64;
            let xl = (intercept + slope * wi) as f32;
            let xr = (intercept + slope * (wi + 1.0)) as f32;
            let cx = (xl + xr) * 0.5;
            if cx >= kb_left as f32 - 2.0 && cx <= kb_right as f32 + 2.0 {
                keys.push(KeyGeometry {
                    midi: m,
                    name: midi_to_name(m),
                    is_black: false,
                    x_center: cx.clamp(0.0, (w - 1) as f32),
                    x_left: xl.clamp(0.0, (w - 1) as f32),
                    x_right: xr.clamp(0.0, (w - 1) as f32),
                });
            }
        }
    }

    Some(KeyboardLayout {
        frame_width: w,
        frame_height: h,
        roll_top_y,
        keyboard_top_y,
        keyboard_bottom_y,
        keys,
    })
}

fn prev_black_midi(m: u8) -> u8 {
    let mut k = m.saturating_sub(1);
    while k > 0 && !is_black_key(k) {
        k -= 1;
    }
    k
}

fn next_black_midi(m: u8) -> u8 {
    let mut k = m + 1;
    while k <= 127 && !is_black_key(k) {
        k += 1;
    }
    k
}

/// Returns a monotonic integer index for white keys (C0=0, D0=1, ..., A0=5, B0=6, C1=7, ...)
fn midi_to_white_index(midi: u8) -> i32 {
    let oct = (midi / 12) as i32 - 1;
    let pc = midi % 12;
    let offset = match pc {
        0 => 0,  // C
        2 => 1,  // D
        4 => 2,  // E
        5 => 3,  // F
        7 => 4,  // G
        9 => 5,  // A
        11 => 6, // B
        _ => 0,
    };
    oct * 7 + offset
}
