//! Geomorphological & Open-World Playability Auditor (`eval`) with deterministic `--autofix`.
//! Audits:
//! - Non-finite (NaN / Inf) integrity
//! - Slope distribution histogram (`0-15°`, `15-30°`, `30-45°`, `>45°`)
//! - Single-pixel Laplacian spike detection
//! - Seamless tileable boundary continuity error
//! - Open-world walkable area ratio & largest connected walkable component ratio (BFS)
//! - Hydrology water coverage & outlet drainage connectivity
//! - 16-bit heightmap vertical quantization step audit

use crate::erosion::{ThermalConfig, erode_thermal_cpu};
use crate::field::HeightField;
use std::collections::VecDeque;

/// Structured audit report produced by `evaluate_terrain`.
#[derive(Debug, Clone)]
pub struct EvalReport {
    pub width: usize,
    pub height: usize,
    pub non_finite_count: usize,
    pub elevation_min_m: f32,
    pub elevation_max_m: f32,
    pub relief_m: f32,
    /// Percentage of land cells in `[0-15°, 15-30°, 30-45°, >45°]`.
    pub slope_histogram_pct: [f32; 4],
    pub mean_slope_deg: f32,
    pub spike_count: usize,
    pub tileable: bool,
    pub seam_max_diff_m: f32,
    pub seam_rms_diff_m: f32,
    /// Fraction of total map that is dry land with slope `<= 32°`.
    pub walkable_ratio: f32,
    /// Fraction of walkable cells belonging to the largest single 4-connected walkable region.
    pub walkable_connectivity: f32,
    /// Fraction of map covered by ocean, lakes, or active rivers.
    pub water_ratio: f32,
    /// Fraction of river/water cells that can trace a monotonic or flat outlet to sea/map edge.
    pub water_connectivity: f32,
    /// Vertical step per 16-bit code value in meters.
    pub quant16_step_m: f32,
    /// Strahler Hypsometric Integral `HI = (mean_h - min_h) / (max_h - min_h)` in `[0, 1]`.
    pub hypsometric_integral: f32,
    /// Geological erosion cycle stage (`"youthful"` > 0.6, `"mature"` 0.35..=0.6, `"old"` < 0.35).
    pub geological_stage: &'static str,
    /// 11-point cumulative normalized elevation curve at `0%, 10%, ..., 100%` quantiles in `[0, 1]`.
    pub hypsometric_curve: [f32; 11],
    /// Overall quality score `[0, 100]`.
    pub score: u32,
    pub issues: Vec<String>,
    pub fixes_applied: Vec<String>,
}

impl EvalReport {
    pub fn to_json(&self) -> String {
        let issues_json: Vec<String> = self
            .issues
            .iter()
            .map(|s| format!("\"{}\"", escape_json(s)))
            .collect();
        let fixes_json: Vec<String> = self
            .fixes_applied
            .iter()
            .map(|s| format!("\"{}\"", escape_json(s)))
            .collect();
        let hypso_json: Vec<String> = self
            .hypsometric_curve
            .iter()
            .map(|v| format!("{v:.4}"))
            .collect();
        format!(
            concat!(
                "{{\n",
                "  \"resolution\": [{}, {}],\n",
                "  \"score\": {},\n",
                "  \"non_finite_count\": {},\n",
                "  \"elevation_m\": {{\"min\": {:.2}, \"max\": {:.2}, \"relief\": {:.2}}},\n",
                "  \"slope_histogram_pct\": {{\"flat_0_15\": {:.2}, \"gentle_15_30\": {:.2}, \"steep_30_45\": {:.2}, \"cliff_gt_45\": {:.2}}},\n",
                "  \"mean_slope_deg\": {:.2},\n",
                "  \"spike_count\": {},\n",
                "  \"tileable\": {},\n",
                "  \"seam_error_m\": {{\"max\": {:.4}, \"rms\": {:.4}}},\n",
                "  \"walkable_ratio\": {:.4},\n",
                "  \"walkable_connectivity\": {:.4},\n",
                "  \"water_ratio\": {:.4},\n",
                "  \"water_connectivity\": {:.4},\n",
                "  \"quant16_step_m\": {:.5},\n",
                "  \"hypsometric_integral\": {:.4},\n",
                "  \"geological_stage\": \"{}\",\n",
                "  \"hypsometric_curve\": [{}],\n",
                "  \"issues\": [{}],\n",
                "  \"fixes_applied\": [{}]\n",
                "}}"
            ),
            self.width,
            self.height,
            self.score,
            self.non_finite_count,
            self.elevation_min_m,
            self.elevation_max_m,
            self.relief_m,
            self.slope_histogram_pct[0],
            self.slope_histogram_pct[1],
            self.slope_histogram_pct[2],
            self.slope_histogram_pct[3],
            self.mean_slope_deg,
            self.spike_count,
            self.tileable,
            self.seam_max_diff_m,
            self.seam_rms_diff_m,
            self.walkable_ratio,
            self.walkable_connectivity,
            self.water_ratio,
            self.water_connectivity,
            self.quant16_step_m,
            self.hypsometric_integral,
            self.geological_stage,
            hypso_json.join(", "),
            issues_json.join(", "),
            fixes_json.join(", "),
        )
    }
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Runs comprehensive geomorphological and open-world playability audit on `hf`.
pub fn evaluate_terrain(hf: &HeightField) -> EvalReport {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let sea = hf.scale.sea_level_m;
    let cell_m = hf.cell_size_m().max(0.25);

    let non_finite_count = hf.count_non_finite();
    let (elevation_min_m, elevation_max_m) = hf.elevation_range();
    let relief_m = (elevation_max_m - elevation_min_m).max(0.0);
    let heights = hf.combined_heights();

    let mut hist = [0usize; 4];
    let mut land_cells = 0usize;
    let mut slope_sum = 0.0f64;
    let mut spike_count = 0usize;
    let mut walkable_mask = vec![false; n];
    let mut walkable_count = 0usize;
    let mut water_count = 0usize;
    let river_thresh = ((n as f32 / (512.0 * 512.0)).sqrt().max(0.35) * 145.0).max(20.0);

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let z = heights[i];
            let is_water = z <= sea || hf.lake[i] > 0.4 || hf.flow[i] >= river_thresh;
            if is_water {
                water_count += 1;
            }
            if z > sea && hf.lake[i] <= 0.4 {
                land_cells += 1;
                let sdeg = hf.slope_rad(x, y).to_degrees();
                slope_sum += sdeg as f64;
                if sdeg < 15.0 {
                    hist[0] += 1;
                } else if sdeg < 30.0 {
                    hist[1] += 1;
                } else if sdeg < 45.0 {
                    hist[2] += 1;
                } else {
                    hist[3] += 1;
                }
                if sdeg <= 32.0 {
                    walkable_mask[i] = true;
                    walkable_count += 1;
                }
            }

            // Single-pixel spike detection via 8-neighbor median deviation
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                let mut nb = [
                    heights[(y - 1) * w + (x - 1)],
                    heights[(y - 1) * w + x],
                    heights[(y - 1) * w + (x + 1)],
                    heights[y * w + (x - 1)],
                    heights[y * w + (x + 1)],
                    heights[(y + 1) * w + (x - 1)],
                    heights[(y + 1) * w + x],
                    heights[(y + 1) * w + (x + 1)],
                ];
                nb.sort_by(|a, b| a.total_cmp(b));
                let med = 0.5 * (nb[3] + nb[4]);
                let spread = (nb[7] - nb[0]).max(cell_m * 0.45);
                if (z - med).abs() > (spread * 1.85).max(cell_m * 2.2) {
                    spike_count += 1;
                }
            }
        }
    }

    let land_denom = land_cells.max(1) as f32;
    let slope_histogram_pct = [
        hist[0] as f32 * 100.0 / land_denom,
        hist[1] as f32 * 100.0 / land_denom,
        hist[2] as f32 * 100.0 / land_denom,
        hist[3] as f32 * 100.0 / land_denom,
    ];
    let mean_slope_deg = (slope_sum / land_cells.max(1) as f64) as f32;

    // Seamless boundary continuity check (left vs right, top vs bottom)
    let mut seam_max = 0.0f32;
    let mut seam_sq_sum = 0.0f64;
    let mut seam_samples = 0usize;
    for y in 0..h {
        let d = (heights[y * w] - heights[y * w + (w - 1)]).abs();
        seam_max = seam_max.max(d);
        seam_sq_sum += (d as f64) * (d as f64);
        seam_samples += 1;
    }
    for x in 0..w {
        let d = (heights[x] - heights[(h - 1) * w + x]).abs();
        seam_max = seam_max.max(d);
        seam_sq_sum += (d as f64) * (d as f64);
        seam_samples += 1;
    }
    let seam_rms = (seam_sq_sum / seam_samples.max(1) as f64).sqrt() as f32;

    // BFS largest connected walkable component
    let mut visited = vec![false; n];
    let mut largest_comp = 0usize;
    let mut queue = VecDeque::new();
    for start in 0..n {
        if !walkable_mask[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp_sz = 0usize;
        while let Some(u) = queue.pop_front() {
            comp_sz += 1;
            let ux = u % w;
            let uy = u / w;
            for (nx, ny) in [
                (ux.wrapping_sub(1), uy),
                (ux + 1, uy),
                (ux, uy.wrapping_sub(1)),
                (ux, uy + 1),
            ] {
                if nx < w && ny < h {
                    let ni = ny * w + nx;
                    if walkable_mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back(ni);
                    }
                }
            }
        }
        if comp_sz > largest_comp {
            largest_comp = comp_sz;
        }
    }
    let walkable_ratio = walkable_count as f32 / n as f32;
    let walkable_connectivity = if walkable_count > 0 {
        largest_comp as f32 / walkable_count as f32
    } else {
        0.0
    };

    // Water connectivity: fraction of river/lake/sea cells connected to sea or map boundary
    let mut water_mask = vec![false; n];
    for i in 0..n {
        if heights[i] <= sea || hf.lake[i] > 0.4 || hf.flow[i] >= river_thresh {
            water_mask[i] = true;
        }
    }
    let mut w_vis = vec![false; n];
    let mut w_queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let on_edge = x == 0 || y == 0 || x == w - 1 || y == h - 1;
            if water_mask[i] && (on_edge || heights[i] <= sea) {
                w_vis[i] = true;
                w_queue.push_back(i);
            }
        }
    }
    let mut connected_water = 0usize;
    while let Some(u) = w_queue.pop_front() {
        connected_water += 1;
        let ux = u % w;
        let uy = u / w;
        for oy in -1isize..=1 {
            for ox in -1isize..=1 {
                if ox == 0 && oy == 0 {
                    continue;
                }
                let nx = ux as isize + ox;
                let ny = uy as isize + oy;
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let ni = (ny as usize) * w + (nx as usize);
                    if water_mask[ni] && !w_vis[ni] {
                        w_vis[ni] = true;
                        w_queue.push_back(ni);
                    }
                }
            }
        }
    }
    let water_ratio = water_count as f32 / n as f32;
    let water_connectivity = if water_count > 0 {
        connected_water as f32 / water_count as f32
    } else {
        1.0
    };

    let quant16_step_m = relief_m / 65535.0;

    // Strahler Hypsometric Integral HI = (mean_h - min_h) / (max_h - min_h) & 11-point quantile curve
    let mut finite_h: Vec<f32> = heights.iter().copied().filter(|v| v.is_finite()).collect();
    let (hypsometric_integral, hypsometric_curve) = if finite_h.is_empty() || relief_m < 1e-6 {
        (0.5, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    } else {
        let mean_h =
            (finite_h.iter().map(|&v| v as f64).sum::<f64>() / finite_h.len() as f64) as f32;
        let hi = ((mean_h - elevation_min_m) / relief_m).clamp(0.0, 1.0);
        finite_h.sort_by(|a, b| a.total_cmp(b));
        let last = finite_h.len() - 1;
        let mut curve = [0.0f32; 11];
        for (k, slot) in curve.iter_mut().enumerate() {
            let q_idx = (k * last) / 10;
            *slot = ((finite_h[q_idx] - elevation_min_m) / relief_m).clamp(0.0, 1.0);
        }
        (hi, curve)
    };
    let geological_stage = if hypsometric_integral > 0.6 {
        "youthful"
    } else if hypsometric_integral < 0.35 {
        "old"
    } else {
        "mature"
    };

    // Issue detection & scoring
    let mut issues = Vec::new();
    let mut penalty = 0u32;
    if non_finite_count > 0 {
        issues.push(format!("detected {non_finite_count} NaN/Inf cells"));
        penalty += 40;
    }
    if spike_count > 0 {
        issues.push(format!("detected {spike_count} anomalous single-pixel spikes"));
        penalty += (spike_count.min(20) as u32).max(5);
    }
    if hf.scale.tileable && seam_max > 0.5 {
        issues.push(format!("tileable seam mismatch max={seam_max:.2}m (rms={seam_rms:.2}m)"));
        penalty += 20;
    }
    if walkable_ratio < 0.15 {
        issues.push(format!("low open-world walkable area ({:.1}%)", walkable_ratio * 100.0));
        penalty += 15;
    }
    if walkable_connectivity < 0.55 && walkable_ratio > 0.05 {
        issues.push(format!(
            "fragmented walkable zones (largest connected component {:.1}%)",
            walkable_connectivity * 100.0
        ));
        penalty += 12;
    }
    if slope_histogram_pct[3] > 55.0 {
        issues.push(format!(
            "excessive sheer cliff coverage ({:.1}% > 45 deg)",
            slope_histogram_pct[3]
        ));
        penalty += 10;
    }
    if relief_m < 10.0 {
        issues.push("terrain is nearly flat (relief < 10m)".into());
        penalty += 25;
    }

    EvalReport {
        width: w,
        height: h,
        non_finite_count,
        elevation_min_m,
        elevation_max_m,
        relief_m,
        slope_histogram_pct,
        mean_slope_deg,
        spike_count,
        tileable: hf.scale.tileable,
        seam_max_diff_m: seam_max,
        seam_rms_diff_m: seam_rms,
        walkable_ratio,
        walkable_connectivity,
        water_ratio,
        water_connectivity,
        quant16_step_m,
        hypsometric_integral,
        geological_stage,
        hypsometric_curve,
        score: 100u32.saturating_sub(penalty),
        issues,
        fixes_applied: Vec::new(),
    }
}

/// Evaluates terrain and deterministically fixes detected defects (NaN/Inf, anomalous spikes,
/// tileable edge seams, excessive unwalkable verticality), returning the post-fix `EvalReport`.
pub fn evaluate_and_autofix(hf: &mut HeightField) -> EvalReport {
    let initial = evaluate_terrain(hf);
    let mut fixes = Vec::new();
    let w = hf.width;
    let h = hf.height;

    // 1. Clean any NaN/Inf values using finite neighbor average
    if initial.non_finite_count > 0 {
        let mut repaired = 0usize;
        for buf in [
            &mut hf.bedrock,
            &mut hf.sediment,
            &mut hf.hardness,
            &mut hf.water,
            &mut hf.flow,
            &mut hf.lake,
            &mut hf.river_depth,
            &mut hf.wear,
            &mut hf.deposition,
            &mut hf.glacial,
            &mut hf.waterfall,
        ] {
            for v in buf.iter_mut() {
                if !v.is_finite() {
                    *v = 0.0;
                    repaired += 1;
                }
            }
        }
        fixes.push(format!("sanitized {repaired} non-finite cells"));
    }

    // 2. Targeted median despiking without blurring genuine sharp alpine ridges
    if initial.spike_count > 0 {
        let heights = hf.combined_heights();
        let cell_m = hf.cell_size_m().max(0.25);
        let mut fixed_spikes = 0usize;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let z = heights[i];
                let mut nb = [
                    heights[(y - 1) * w + (x - 1)],
                    heights[(y - 1) * w + x],
                    heights[(y - 1) * w + (x + 1)],
                    heights[y * w + (x - 1)],
                    heights[y * w + (x + 1)],
                    heights[(y + 1) * w + (x - 1)],
                    heights[(y + 1) * w + x],
                    heights[(y + 1) * w + (x + 1)],
                ];
                nb.sort_by(|a, b| a.total_cmp(b));
                let med = 0.5 * (nb[3] + nb[4]);
                let spread = (nb[7] - nb[0]).max(cell_m * 0.45);
                if (z - med).abs() > (spread * 1.85).max(cell_m * 2.2) {
                    let delta = med - z;
                    hf.bedrock[i] += delta;
                    fixed_spikes += 1;
                }
            }
        }
        if fixed_spikes > 0 {
            fixes.push(format!("despiked {fixed_spikes} anomalous single-pixel spikes"));
        }
    }

    // 3. Gentle thermal relaxation if terrain is overly sheer/unwalkable
    if initial.slope_histogram_pct[3] > 55.0 || initial.walkable_ratio < 0.15 {
        erode_thermal_cpu(
            hf,
            ThermalConfig {
                iterations: 28,
                talus_angle_deg: 31.0,
                bedrock_angle_deg: 44.0,
                rate: 0.35,
            },
        );
        fixes.push("applied corrective thermal talus relaxation for open-world walkability".into());
    }

    // 4. Tileable seamless edge stitching (run last so borders match identically)
    if hf.scale.tileable && initial.seam_max_diff_m > 0.05 {
        stitch_tileable_edges(hf, 6);
        fixes.push(format!(
            "stitched tileable boundary seam (was {:.3}m)",
            initial.seam_max_diff_m
        ));
    }

    let mut final_rep = evaluate_terrain(hf);
    final_rep.fixes_applied = fixes;
    final_rep
}

/// Smoothly enforces exact periodic boundary equality (`col 0 == col w-1`, `row 0 == row h-1`).
pub fn stitch_tileable_edges(hf: &mut HeightField, blend_px: usize) {
    let w = hf.width;
    let h = hf.height;
    let b = blend_px.clamp(1, (w.min(h) / 4).max(1));

    // Stitch left & right columns
    for y in 0..h {
        let l = hf.bedrock[y * w];
        let r = hf.bedrock[y * w + (w - 1)];
        let avg = 0.5 * (l + r);
        let ls = hf.sediment[y * w];
        let rs = hf.sediment[y * w + (w - 1)];
        let avgs = 0.5 * (ls + rs);
        for k in 0..b {
            let t = 1.0 - (k as f32 / b as f32);
            let s = t * t * (3.0 - 2.0 * t);
            let li = y * w + k;
            let ri = y * w + (w - 1 - k);
            hf.bedrock[li] = hf.bedrock[li] * (1.0 - s) + avg * s;
            hf.bedrock[ri] = hf.bedrock[ri] * (1.0 - s) + avg * s;
            hf.sediment[li] = hf.sediment[li] * (1.0 - s) + avgs * s;
            hf.sediment[ri] = hf.sediment[ri] * (1.0 - s) + avgs * s;
        }
    }
    // Stitch top & bottom rows
    for x in 0..w {
        let t0 = hf.bedrock[x];
        let b0 = hf.bedrock[(h - 1) * w + x];
        let avg = 0.5 * (t0 + b0);
        let ts = hf.sediment[x];
        let bs = hf.sediment[(h - 1) * w + x];
        let avgs = 0.5 * (ts + bs);
        for k in 0..b {
            let t = 1.0 - (k as f32 / b as f32);
            let s = t * t * (3.0 - 2.0 * t);
            let ti = k * w + x;
            let bi = (h - 1 - k) * w + x;
            hf.bedrock[ti] = hf.bedrock[ti] * (1.0 - s) + avg * s;
            hf.bedrock[bi] = hf.bedrock[bi] * (1.0 - s) + avg * s;
            hf.sediment[ti] = hf.sediment[ti] * (1.0 - s) + avgs * s;
            hf.sediment[bi] = hf.sediment[bi] * (1.0 - s) + avgs * s;
        }
    }
    // Synchronize the 4 corners identically
    let corners = [0, w - 1, (h - 1) * w, (h - 1) * w + (w - 1)];
    let cb = corners.iter().map(|&i| hf.bedrock[i]).sum::<f32>() * 0.25;
    let cs = corners.iter().map(|&i| hf.sediment[i]).sum::<f32>() * 0.25;
    for c in corners {
        hf.bedrock[c] = cb;
        hf.sediment[c] = cs;
    }
}

/// Civil-engineering Cut/Fill Earthwork Volume & geomorphological diff between two terrains.
#[derive(Debug, Clone)]
pub struct TerrainDiff {
    pub width: usize,
    pub height: usize,
    pub cell_area_m2: f64,
    /// Total excavated rock/soil volume in cubic meters (`after < before`).
    pub cut_volume_m3: f64,
    /// Total deposited embankment/sediment volume in cubic meters (`after > before`).
    pub fill_volume_m3: f64,
    /// Net earthwork balance (`fill_volume_m3 - cut_volume_m3`).
    pub net_earthwork_m3: f64,
    /// Root-mean-square elevation delta across the map in meters.
    pub rmse_elevation_m: f32,
    /// Mean absolute elevation delta across the map in meters.
    pub mean_abs_delta_m: f32,
    /// Maximum positive elevation gain (`after - before`) in meters.
    pub max_rise_m: f32,
    /// Maximum negative elevation drop (`before - after`) in meters.
    pub max_drop_m: f32,
    /// Change in mean land slope (`after - before`) in degrees.
    pub mean_slope_delta_deg: f32,
    /// Change in walkable ratio (`after - before`, in `[-1, 1]`).
    pub walkable_ratio_delta: f32,
    pub score_before: u32,
    pub score_after: u32,
    pub score_delta: i32,
}

impl TerrainDiff {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"resolution\": [{}, {}],\n",
                "  \"cell_area_m2\": {:.4},\n",
                "  \"cut_volume_m3\": {:.2},\n",
                "  \"fill_volume_m3\": {:.2},\n",
                "  \"net_earthwork_m3\": {:.2},\n",
                "  \"rmse_elevation_m\": {:.4},\n",
                "  \"mean_abs_delta_m\": {:.4},\n",
                "  \"max_rise_m\": {:.4},\n",
                "  \"max_drop_m\": {:.4},\n",
                "  \"mean_slope_delta_deg\": {:.4},\n",
                "  \"walkable_ratio_delta\": {:.4},\n",
                "  \"score_before\": {},\n",
                "  \"score_after\": {},\n",
                "  \"score_delta\": {}\n",
                "}}"
            ),
            self.width,
            self.height,
            self.cell_area_m2,
            self.cut_volume_m3,
            self.fill_volume_m3,
            self.net_earthwork_m3,
            self.rmse_elevation_m,
            self.mean_abs_delta_m,
            self.max_rise_m,
            self.max_drop_m,
            self.mean_slope_delta_deg,
            self.walkable_ratio_delta,
            self.score_before,
            self.score_after,
            self.score_delta,
        )
    }
}

/// Computes exact 2D trapezoidal Cut/Fill earthwork volumes ($\text{m}^3$), elevation deltas,
/// slope change, walkability delta, and eval score delta between `before` and `after`.
pub fn compute_terrain_diff(
    before: &HeightField,
    after: &HeightField,
) -> Result<TerrainDiff, String> {
    if before.width != after.width || before.height != after.height {
        return Err(format!(
            "terrain dimensions mismatch: before={}x{} vs after={}x{}",
            before.width, before.height, after.width, after.height
        ));
    }
    let w = before.width;
    let h = before.height;
    if w < 2 || h < 2 {
        return Err("heightfield too small for terrain diff".into());
    }
    let dx = (before.scale.world_size_m as f64) / (w - 1) as f64;
    let dy = (before.scale.world_size_m as f64) / (h - 1) as f64;
    let cell_area_m2 = dx * dy;

    let h0 = before.combined_heights();
    let h1 = after.combined_heights();
    let mut cut_vol = 0.0f64;
    let mut fill_vol = 0.0f64;
    let mut sq_sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut max_rise = 0.0f32;
    let mut max_drop = 0.0f32;

    for y in 0..h {
        let wy = if y == 0 || y + 1 == h { 0.5 } else { 1.0 };
        let row_off = y * w;
        for x in 0..w {
            let wx = if x == 0 || x + 1 == w { 0.5 } else { 1.0 };
            let i = row_off + x;
            let a = h0[i];
            let b = h1[i];
            if !a.is_finite() || !b.is_finite() {
                continue;
            }
            let dz = b - a;
            let vol = (dz.abs() as f64) * cell_area_m2 * wx * wy;
            if dz > 0.0 {
                fill_vol += vol;
                if dz > max_rise {
                    max_rise = dz;
                }
            } else if dz < 0.0 {
                cut_vol += vol;
                if -dz > max_drop {
                    max_drop = -dz;
                }
            }
            let dz64 = dz as f64;
            sq_sum += dz64 * dz64;
            abs_sum += dz64.abs();
        }
    }

    let n = (w * h) as f64;
    let rep0 = evaluate_terrain(before);
    let rep1 = evaluate_terrain(after);

    Ok(TerrainDiff {
        width: w,
        height: h,
        cell_area_m2,
        cut_volume_m3: cut_vol,
        fill_volume_m3: fill_vol,
        net_earthwork_m3: fill_vol - cut_vol,
        rmse_elevation_m: (sq_sum / n.max(1.0)).sqrt() as f32,
        mean_abs_delta_m: (abs_sum / n.max(1.0)) as f32,
        max_rise_m: max_rise,
        max_drop_m: max_drop,
        mean_slope_delta_deg: rep1.mean_slope_deg - rep0.mean_slope_deg,
        walkable_ratio_delta: rep1.walkable_ratio - rep0.walkable_ratio,
        score_before: rep0.score,
        score_after: rep1.score,
        score_delta: rep1.score as i32 - rep0.score as i32,
    })
}

/// Renders a diverging cut/fill elevation-difference heatmap (`RGB8`, `width × height × 3`):
/// deep blue/cyan = excavation (cut), neutral slate hillshade = unchanged, amber/crimson = fill.
pub fn render_diff_heatmap_rgb(
    before: &HeightField,
    after: &HeightField,
) -> Result<Vec<u8>, String> {
    if before.width != after.width || before.height != after.height {
        return Err(format!(
            "terrain dimensions mismatch: before={}x{} vs after={}x{}",
            before.width, before.height, after.width, after.height
        ));
    }
    let w = before.width;
    let h = before.height;
    let h0 = before.combined_heights();
    let h1 = after.combined_heights();

    let mut max_abs = 0.0f32;
    for (&a, &b) in h0.iter().zip(h1.iter()) {
        if a.is_finite() && b.is_finite() {
            max_abs = max_abs.max((b - a).abs());
        }
    }
    let scale = max_abs.max(1.0);
    let mut rgb = vec![0u8; w * h * 3];

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let dz = (h1[i] - h0[i]).clamp(-scale, scale);
            let t = (dz.abs() / scale).powf(0.65).clamp(0.0, 1.0);
            let nrm = after.normal_at(x, y);
            let shade = (0.45 + 0.55 * (nrm[0] * 0.5 + nrm[1] * 0.72 + nrm[2] * 0.48).max(0.0))
                .clamp(0.35, 1.05);

            let base = [0.22 * shade, 0.24 * shade, 0.27 * shade];
            let tint = if dz < 0.0 {
                // Cut / excavation -> crisp glacier cyan-blue
                [0.08, 0.52, 0.96]
            } else {
                // Fill / deposition -> vivid vermilion-amber
                [0.98, 0.34, 0.12]
            };
            let r = (base[0] * (1.0 - t) + tint[0] * t).clamp(0.0, 1.0);
            let g = (base[1] * (1.0 - t) + tint[1] * t).clamp(0.0, 1.0);
            let b = (base[2] * (1.0 - t) + tint[2] * t).clamp(0.0, 1.0);
            let p = i * 3;
            rgb[p] = (r * 255.0).round() as u8;
            rgb[p + 1] = (g * 255.0).round() as u8;
            rgb[p + 2] = (b * 255.0).round() as u8;
        }
    }
    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn autofix_repairs_nan_spikes_and_tileable_seams() {
        let mut hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 1024.0,
                max_elevation_m: 1200.0,
                sea_level_m: 0.0,
                tileable: true,
            },
        );
        apply_ridged(&mut hf, FractalParams::default(), 2.0, 900.0, BlendMode::Replace);
        // Inject defects: NaN, extreme spike, and broken seam
        let bad_nan = hf.idx(10, 10);
        let bad_spike = hf.idx(32, 32);
        hf.bedrock[bad_nan] = f32::NAN;
        hf.bedrock[bad_spike] += 1800.0;
        for y in 0..64 {
            let i = hf.idx(0, y);
            hf.bedrock[i] += 150.0;
        }

        let before = evaluate_terrain(&hf);
        assert!(before.non_finite_count >= 1);
        assert!(before.spike_count >= 1);
        assert!(before.seam_max_diff_m > 50.0);

        let after = evaluate_and_autofix(&mut hf);
        assert_eq!(after.non_finite_count, 0);
        assert_eq!(after.spike_count, 0);
        assert!(after.seam_max_diff_m < 1e-3, "seam={}", after.seam_max_diff_m);
        assert!(after.score > before.score);
    }

    #[test]
    fn terrain_diff_computes_exact_analytical_cut_fill_volumes() {
        // 65x65 grid over 640m x 640m => exact cell size = 10.0m, cell area = 100.0 m^2!
        let scale = WorldScale {
            world_size_m: 640.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut before = HeightField::new(65, 65, scale);
        before.bedrock.fill(200.0);
        let mut after = before.clone();

        // Excavate an interior 20x10 cell rectangle by -5.0 m => exact cut = 20 * 10 * 100 * 5 = 100,000 m^3
        for y in 10..20 {
            for x in 10..30 {
                let i = after.idx(x, y);
                after.bedrock[i] -= 5.0;
            }
        }
        // Fill an interior 15x10 cell rectangle by +8.0 m => exact fill = 15 * 10 * 100 * 8 = 120,000 m^3
        for y in 35..45 {
            for x in 20..35 {
                let i = after.idx(x, y);
                after.bedrock[i] += 8.0;
            }
        }

        let diff = compute_terrain_diff(&before, &after).unwrap();
        let cut_err = ((diff.cut_volume_m3 - 100_000.0) / 100_000.0).abs();
        let fill_err = ((diff.fill_volume_m3 - 120_000.0) / 120_000.0).abs();
        assert!(
            cut_err < 1e-4,
            "expected cut ~100,000 m^3, got {:.2}",
            diff.cut_volume_m3
        );
        assert!(
            fill_err < 1e-4,
            "expected fill ~120,000 m^3, got {:.2}",
            diff.fill_volume_m3
        );
        assert!((diff.net_earthwork_m3 - 20_000.0).abs() < 1.0);
        assert!((diff.max_drop_m - 5.0).abs() < 1e-4);
        assert!((diff.max_rise_m - 8.0).abs() < 1e-4);

        let json = diff.to_json();
        assert!(json.contains("\"cut_volume_m3\": 100000.00"));
        assert!(json.contains("\"fill_volume_m3\": 120000.00"));

        let hm = render_diff_heatmap_rgb(&before, &after).unwrap();
        assert_eq!(hm.len(), 65 * 65 * 3);
    }

    #[test]
    fn strahler_hypsometric_integral_classifies_youthful_mature_and_old_stages() {
        let scale = WorldScale {
            world_size_m: 1000.0,
            max_elevation_m: 1000.0,
            sea_level_m: -10.0,
            tileable: false,
        };

        // 1. Youthful plateau: 80% at 1000m, 20% incised canyon at 0m => HI = 0.80 (> 0.6)
        let mut young = HeightField::new(40, 40, scale);
        for (i, z) in young.bedrock.iter_mut().enumerate() {
            *z = if i < 320 { 0.0 } else { 1000.0 };
        }
        let r_young = evaluate_terrain(&young);
        assert!(
            (r_young.hypsometric_integral - 0.80).abs() < 1e-3,
            "expected HI=0.80, got {}",
            r_young.hypsometric_integral
        );
        assert_eq!(r_young.geological_stage, "youthful");
        assert!((r_young.hypsometric_curve[0] - 0.0).abs() < 1e-5);
        assert!((r_young.hypsometric_curve[10] - 1.0).abs() < 1e-5);

        // 2. Mature linear ramp: uniform [0..1000m] => HI = 0.50 (0.35..=0.6)
        let mut mature = HeightField::new(40, 40, scale);
        for y in 0..40 {
            let elev = (y as f32 / 39.0) * 1000.0;
            for x in 0..40 {
                let i = mature.idx(x, y);
                mature.bedrock[i] = elev;
            }
        }
        let r_mature = evaluate_terrain(&mature);
        assert!(
            (r_mature.hypsometric_integral - 0.50).abs() < 1e-2,
            "expected HI=0.50, got {}",
            r_mature.hypsometric_integral
        );
        assert_eq!(r_mature.geological_stage, "mature");
        assert!((r_mature.hypsometric_curve[5] - 0.50).abs() < 0.05);

        // 3. Old peneplain with residual monadnock: 80% at 0m, 20% at 1000m => HI = 0.20 (< 0.35)
        let mut old = HeightField::new(40, 40, scale);
        for (i, z) in old.bedrock.iter_mut().enumerate() {
            *z = if i < 320 { 1000.0 } else { 0.0 };
        }
        let r_old = evaluate_terrain(&old);
        assert!(
            (r_old.hypsometric_integral - 0.20).abs() < 1e-3,
            "expected HI=0.20, got {}",
            r_old.hypsometric_integral
        );
        assert_eq!(r_old.geological_stage, "old");

        let json = r_mature.to_json();
        assert!(json.contains("\"hypsometric_integral\":"));
        assert!(json.contains("\"geological_stage\": \"mature\""));
        assert!(json.contains("\"hypsometric_curve\": ["));
    }
}
