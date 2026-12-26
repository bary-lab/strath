//! Hydrological network solver (v1.1.0):
//! - Barnes (2014) Priority-Flood depression filling with connected-basin whole-lake validation
//!   (eliminates hollow "donut" lakes and prevents flooding open canyon river channels)
//! - Freeman MFD (Multiple Flow Direction) flow accumulation with topological sort
//! - Hydraulic-geometry adaptive river channel carving
//! - Strict high-flow escarpment waterfall detection & river spline vectorization

use crate::field::HeightField;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::f32::consts::SQRT_2;

/// Hydrology solver configuration.
#[derive(Debug, Clone, Copy)]
pub struct HydrologyConfig {
    /// Fill closed depressions to form natural alpine/caldera/valley lakes.
    pub fill_lakes: bool,
    /// Minimum depression depth (m) required to classify as a standing lake.
    pub min_lake_depth_m: f32,
    /// Maximum basin max-depth (m) eligible to form a lake; deeper macro-basins are drained instead of flooded.
    pub max_lake_depth_m: f32,
    /// Flow accumulation threshold (in equivalent cells at 512²) for river channel classification.
    pub min_river_flow: f32,
    /// Adaptive river channel carve depth scale in meters (`0.0` disables carving).
    pub carve_depth_m: f32,
    /// Minimum slope (degrees) for waterfall detection along major rivers.
    pub waterfall_slope_deg: f32,
    /// Minimum flow accumulation (at 512²) required for a waterfall site (must be a real river, not a dry gully).
    pub min_waterfall_flow: f32,
    /// MFD flow concentration exponent (`1.0` = diffusive, `1.5..2.0` = sharp rivers).
    pub mfd_exponent: f32,
}

impl Default for HydrologyConfig {
    fn default() -> Self {
        Self {
            fill_lakes: true,
            min_lake_depth_m: 2.0,
            max_lake_depth_m: 140.0,
            min_river_flow: 380.0,
            carve_depth_m: 14.0,
            waterfall_slope_deg: 30.0,
            min_waterfall_flow: 1800.0,
            mfd_exponent: 1.65,
        }
    }
}

/// Extracted continuous river centerline polyline in grid and metric world coordinates.
#[derive(Debug, Clone)]
pub struct RiverPolyline {
    /// Points as `(x_grid, y_grid, elevation_m, flow)`.
    pub points: Vec<[f32; 4]>,
    pub max_flow: f32,
}

/// Detected waterfall drop point along high-flow steep escarpments.
#[derive(Debug, Clone, Copy)]
pub struct WaterfallSite {
    pub x: usize,
    pub y: usize,
    pub elevation_m: f32,
    pub drop_m: f32,
    pub flow: f32,
}

/// Summary report returned by the hydrology solver.
#[derive(Debug, Clone)]
pub struct HydrologyResult {
    pub rivers: Vec<RiverPolyline>,
    pub waterfalls: Vec<WaterfallSite>,
    pub lake_cell_count: usize,
    pub river_cell_count: usize,
    pub max_flow: f32,
}

#[derive(Copy, Clone)]
struct MinCell {
    elev: f32,
    idx: usize,
}

impl PartialEq for MinCell {
    fn eq(&self, other: &Self) -> bool {
        self.elev.to_bits() == other.elev.to_bits() && self.idx == other.idx
    }
}
impl Eq for MinCell {}

impl Ord for MinCell {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .elev
            .total_cmp(&self.elev)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for MinCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

const NB8: [(isize, isize, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, SQRT_2),
    (1, -1, SQRT_2),
    (-1, 1, SQRT_2),
    (1, 1, SQRT_2),
];

/// Runs Barnes Priority-Flood depression filling.
/// Returns the hydrologically conditioned `filled` elevation surface with tiny epsilon gradients
/// across flats so every cell drains cleanly to a boundary or ocean cell.
pub fn priority_flood(heights: &[f32], width: usize, height: usize, sea_level_m: f32) -> Vec<f32> {
    let n = width * height;
    let mut filled = heights.to_vec();
    let mut visited = vec![false; n];
    let mut open = BinaryHeap::with_capacity(width * 2 + height * 2);

    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let on_edge = x == 0 || y == 0 || x == width - 1 || y == height - 1;
            if on_edge || heights[i] <= sea_level_m {
                visited[i] = true;
                let seed_e = heights[i].max(sea_level_m - 1000.0);
                filled[i] = heights[i];
                open.push(MinCell {
                    elev: seed_e,
                    idx: i,
                });
            }
        }
    }

    let eps = 1e-4_f32;
    while let Some(MinCell { elev, idx }) = open.pop() {
        let cx = (idx % width) as isize;
        let cy = (idx / width) as isize;
        for &(ox, oy, _) in &NB8 {
            let nx = cx + ox;
            let ny = cy + oy;
            if nx < 0 || nx >= width as isize || ny < 0 || ny >= height as isize {
                continue;
            }
            let ni = (ny as usize) * width + (nx as usize);
            if visited[ni] {
                continue;
            }
            visited[ni] = true;
            let orig = heights[ni];
            let new_e = if orig <= elev { elev + eps } else { orig };
            filled[ni] = new_e;
            open.push(MinCell {
                elev: new_e,
                idx: ni,
            });
        }
    }
    filled
}

/// Runs complete hydrological conditioning, connected-basin lake extraction, MFD flow accumulation,
/// river channel carving, strict waterfall detection, and river spline vectorization.
pub fn solve_hydrology(hf: &mut HeightField, cfg: HydrologyConfig) -> HydrologyResult {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let sea = hf.scale.sea_level_m;
    let cell_m = hf.cell_size_m().max(0.25);

    let orig_heights = hf.combined_heights();
    let filled = priority_flood(&orig_heights, w, h, sea);

    // 1. Extract natural depression lakes per connected basin (guarantees flat mirror lakes, NEVER hollow rings!)
    let mut lake_cell_count = 0usize;
    hf.lake.fill(0.0);
    if cfg.fill_lakes && cfg.max_lake_depth_m > cfg.min_lake_depth_m {
        let mut raw_dep = vec![0.0f32; n];
        for i in 0..n {
            if orig_heights[i] > sea + 0.5 {
                let d = (filled[i] - orig_heights[i]).max(0.0);
                if d > 0.15 {
                    raw_dep[i] = d;
                }
            }
        }

        // Connected-component BFS over depressed basins
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        let min_basin_cells = ((n as f32 / (512.0 * 512.0)) * 95.0).max(18.0) as usize;
        let max_basin_cells = (n as f32 * 0.25) as usize;

        for start in 0..n {
            if raw_dep[start] <= 0.15 || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back(start);
            let mut cells = Vec::new();
            let mut max_depth = 0.0f32;
            let mut spill_level = f32::INFINITY;

            while let Some(u) = queue.pop_front() {
                cells.push(u);
                if raw_dep[u] > max_depth {
                    max_depth = raw_dep[u];
                }
                if filled[u] < spill_level {
                    spill_level = filled[u];
                }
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
                        if raw_dep[ni] > 0.15 && !visited[ni] {
                            visited[ni] = true;
                            queue.push_back(ni);
                        }
                    }
                }
            }

            // Accept only natural-sized lakes; reject tiny noisy puddles and overly deep flooded canyons
            if cells.len() >= min_basin_cells
                && cells.len() <= max_basin_cells
                && max_depth >= cfg.min_lake_depth_m
                && max_depth <= cfg.max_lake_depth_m
            {
                // Cap water surface uniformly at the basin's exact spill level -> guaranteed flat mirror lake
                let lake_surface = spill_level;
                for &u in &cells {
                    let d = (lake_surface - orig_heights[u]).max(0.0);
                    if d > 0.05 {
                        hf.lake[u] = d;
                        lake_cell_count += 1;
                    }
                }
            }
        }
    }

    // 2. Topological sort by descending conditioned elevation (acyclic by construction)
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| filled[b].total_cmp(&filled[a]));

    // 3. Hybrid MFD / D8 flow accumulation:
    //    - Steep natural slopes use Freeman MFD for smooth dendritic hillslope dispersion
    //    - Flat Priority-Flood-filled planes (`filled - orig > 0.05`) use strict D8 steepest path
    //      so drained basins never fan out into diamond/triangular wavefront artifacts!
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1.0);
    let mut flow = vec![0.0f32; n];
    for i in 0..n {
        if orig_heights[i] > sea {
            let elev_norm = ((orig_heights[i] - lo) / span).clamp(0.0, 1.0);
            flow[i] = 0.75 + 0.65 * elev_norm;
        }
    }

    let mut d8_down = vec![usize::MAX; n];
    let p_exp = cfg.mfd_exponent.clamp(1.0, 3.0);

    for &i in &order {
        let z = filled[i];
        if orig_heights[i] <= sea {
            continue;
        }
        let cx = (i % w) as isize;
        let cy = (i / w) as isize;
        let in_filled_flat = (filled[i] - orig_heights[i]) > 0.05;

        let mut weights = [0.0f32; 8];
        let mut sum_w = 0.0f32;
        let mut best_slope = 0.0f32;
        let mut best_ni = usize::MAX;

        for (k, &(ox, oy, dist)) in NB8.iter().enumerate() {
            let nx = cx + ox;
            let ny = cy + oy;
            if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                continue;
            }
            let ni = (ny as usize) * w + (nx as usize);
            let dz = z - filled[ni];
            if dz > 0.0 {
                let slope = dz / (cell_m * dist);
                let w_k = slope.powf(p_exp);
                weights[k] = w_k;
                sum_w += w_k;
                if slope > best_slope {
                    best_slope = slope;
                    best_ni = ni;
                }
            }
        }
        d8_down[i] = best_ni;
        if in_filled_flat {
            if best_ni != usize::MAX {
                flow[best_ni] += flow[i];
            }
        } else if sum_w > 0.0 {
            let f_self = flow[i];
            for (k, &(ox, oy, _)) in NB8.iter().enumerate() {
                if weights[k] > 0.0 {
                    let ni = ((cy + oy) as usize) * w + ((cx + ox) as usize);
                    flow[ni] += f_self * (weights[k] / sum_w);
                }
            }
        }
    }

    // Scale thresholds with map area (`(w*h) / 512^2`) since flow accumulation scales linearly with cell count!
    let area_scale = (n as f32 / (512.0 * 512.0)).max(0.06);
    let eff_river_thresh = (cfg.min_river_flow * area_scale).max(16.0);
    let eff_wf_thresh = (cfg.min_waterfall_flow * area_scale).max(20.0);

    // 4. Adaptive fluvial channel carving & gentle bank rounding
    if cfg.carve_depth_m > 0.0 {
        let mut carve_map = vec![0.0f32; n];
        for i in 0..n {
            if orig_heights[i] <= sea + 0.5 || hf.lake[i] > 0.3 {
                continue;
            }
            if flow[i] > eff_river_thresh * 0.5 {
                let q = (flow[i] / eff_river_thresh).clamp(0.0, 64.0);
                let depth = (q.ln_1p() / 4.2).min(1.0) * cfg.carve_depth_m;
                carve_map[i] = depth;
            }
        }
        let mut smoothed_carve = carve_map.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let nb_avg = 0.25
                    * (carve_map[i - 1] + carve_map[i + 1] + carve_map[i - w] + carve_map[i + w]);
                smoothed_carve[i] = carve_map[i].max(nb_avg * 0.72);
            }
        }
        for (i, &c) in smoothed_carve.iter().enumerate() {
            if c > 0.02 {
                let _ = hf.erode_cell(i, c);
                let cur = hf.elevation_idx(i);
                if orig_heights[i] > sea && cur < sea - 2.0 {
                    hf.bedrock[i] += (sea - 2.0) - cur;
                }
            }
        }
    }

    // 5. Strict waterfall detection: ONLY major accumulated rivers plunging over steep escarpment ledges!
    hf.waterfall.fill(0.0);
    let mut waterfalls = Vec::new();
    let min_wf_tan = cfg.waterfall_slope_deg.clamp(15.0, 82.0).to_radians().tan();
    let post_heights = hf.combined_heights();

    if cfg.min_waterfall_flow < 1e7 {
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let i = y * w + x;
                if post_heights[i] <= sea + 4.0 || hf.lake[i] > 0.5 || flow[i] < eff_wf_thresh {
                    continue;
                }
                let down = d8_down[i];
                if down == usize::MAX {
                    continue;
                }
                let dx = (down % w) as isize - x as isize;
                let dy = (down / w) as isize - y as isize;
                let dist = ((dx * dx + dy * dy) as f32).sqrt() * cell_m;
                let drop_m = (post_heights[i] - post_heights[down]).max(0.0);
                let slope_tan = drop_m / dist.max(1e-3);
                if slope_tan >= min_wf_tan && drop_m >= cell_m * 0.45 {
                    let intensity = ((flow[i] / eff_wf_thresh).ln_1p() * (slope_tan / min_wf_tan))
                        .clamp(0.0, 3.0);
                    hf.waterfall[i] = intensity;
                    waterfalls.push(WaterfallSite {
                        x,
                        y,
                        elevation_m: post_heights[i],
                        drop_m,
                        flow: flow[i],
                    });
                }
            }
        }
    }

    waterfalls.sort_by(|a, b| (b.drop_m * b.flow).total_cmp(&(a.drop_m * a.flow)));
    let mut filtered_wf: Vec<WaterfallSite> = Vec::new();
    for wf in waterfalls {
        let too_close = filtered_wf.iter().any(|o| {
            let dx = o.x as isize - wf.x as isize;
            let dy = o.y as isize - wf.y as isize;
            dx * dx + dy * dy < 100
        });
        if !too_close {
            filtered_wf.push(wf);
            if filtered_wf.len() >= 16 {
                break;
            }
        }
    }

    // 6. Vectorize major river centerlines upstream from outlets
    let mut max_flow = 0.0f32;
    let mut river_cell_count = 0usize;
    for &f in &flow {
        if f > max_flow {
            max_flow = f;
        }
        if f >= eff_river_thresh {
            river_cell_count += 1;
        }
    }

    let rivers = extract_river_polylines(w, h, &post_heights, &flow, &d8_down, eff_river_thresh);

    // Smoothly widen major high-flow river channels & compute physical river_depth (meters)
    // along low-slope valley floors so major rivers reflect canyon walls & alpine peaks physically!
    let mut smooth_flow = flow.clone();
    hf.river_depth.fill(0.0);
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            if flow[i] < eff_river_thresh * 0.35 && hf.lake[i] <= 0.1 {
                let nb_max = flow[i - 1]
                    .max(flow[i + 1])
                    .max(flow[i - w])
                    .max(flow[i + w]);
                if nb_max >= eff_river_thresh * 1.4 {
                    let nb_avg = 0.25
                        * (flow[i - 1] + flow[i + 1] + flow[i - w] + flow[i + w]);
                    let z_self = post_heights[i];
                    let z_min_nb = post_heights[i - 1]
                        .min(post_heights[i + 1])
                        .min(post_heights[i - w])
                        .min(post_heights[i + w]);
                    if z_self - z_min_nb < cell_m * 0.45 {
                        smooth_flow[i] = smooth_flow[i].max(nb_avg * 0.82);
                    }
                }
            }
        }
    }

    // Stamp coherent hydraulic-geometry river surface depth along gentle major river courses
    for r in &rivers {
        if r.max_flow < eff_river_thresh * 1.6 {
            continue;
        }
        // Smooth elevation monotonically downstream along the spline
        let mut mono_z: Vec<f32> = r.points.iter().map(|p| p[2]).collect();
        for k in 1..mono_z.len() {
            if mono_z[k] > mono_z[k - 1] {
                mono_z[k] = mono_z[k - 1];
            }
        }
        for (k, pt) in r.points.iter().enumerate() {
            let cx = pt[0].round() as isize;
            let cy = pt[1].round() as isize;
            let q_ratio = (pt[3] / eff_river_thresh).clamp(0.5, 40.0);
            let half_w_cells = ((q_ratio.powf(0.32) * 1.35 * (w as f32 / 512.0)).clamp(1.2, 6.5)) as isize;
            let center_depth = (1.5 + q_ratio.ln_1p() * 1.8).clamp(1.5, 8.5);
            let surf_z = mono_z[k] + 0.6;
            for oy in -half_w_cells..=half_w_cells {
                for ox in -half_w_cells..=half_w_cells {
                    let nx = cx + ox;
                    let ny = cy + oy;
                    if nx < 1 || nx >= (w - 1) as isize || ny < 1 || ny >= (h - 1) as isize {
                        continue;
                    }
                    let dist = ((ox * ox + oy * oy) as f32).sqrt() / (half_w_cells as f32 + 0.5);
                    if dist >= 1.0 {
                        continue;
                    }
                    let ni = (ny as usize) * w + (nx as usize);
                    if post_heights[ni] <= sea + 0.5 || hf.lake[ni] > 0.3 || hf.waterfall[ni] > 0.2 {
                        continue;
                    }
                    let slope_deg = hf.slope_rad(nx as usize, ny as usize).to_degrees();
                    if slope_deg > 18.0 {
                        continue;
                    }
                    let prof = (1.0 - dist * dist).powf(1.2);
                    let target_bed = surf_z - center_depth * prof;
                    let cur = hf.elevation_idx(ni);
                    if cur > target_bed && (cur - surf_z) < 6.0 {
                        let cut = (cur - target_bed).min(center_depth * 1.2);
                        let from_sed = cut.min(hf.sediment[ni]);
                        hf.sediment[ni] -= from_sed;
                        hf.bedrock[ni] -= cut - from_sed;
                    }
                    let new_bed = hf.elevation_idx(ni);
                    let depth = (surf_z - new_bed).clamp(0.0, center_depth * 1.25);
                    if depth > hf.river_depth[ni] {
                        hf.river_depth[ni] = depth;
                    }
                }
            }
        }
    }

    hf.flow = smooth_flow;

    HydrologyResult {
        rivers,
        waterfalls: filtered_wf,
        lake_cell_count,
        river_cell_count,
        max_flow,
    }
}

fn extract_river_polylines(
    w: usize,
    h: usize,
    heights: &[f32],
    flow: &[f32],
    d8_down: &[usize],
    min_flow: f32,
) -> Vec<RiverPolyline> {
    let n = w * h;
    let mut best_up = vec![usize::MAX; n];
    let mut best_up_flow = vec![0.0f32; n];
    for i in 0..n {
        let d = d8_down[i];
        if d < n && flow[i] > best_up_flow[d] {
            best_up_flow[d] = flow[i];
            best_up[d] = i;
        }
    }

    let mut mouths: Vec<usize> = (0..n)
        .filter(|&i| {
            flow[i] >= min_flow * 1.5
                && (d8_down[i] == usize::MAX
                    || flow[d8_down[i]] < flow[i]
                    || (i % w == 0 || i % w == w - 1 || i / w == 0 || i / w == h - 1))
        })
        .collect();
    mouths.sort_by(|&a, &b| flow[b].total_cmp(&flow[a]));

    let mut visited = vec![false; n];
    let mut rivers = Vec::new();
    for mouth in mouths {
        if visited[mouth] {
            continue;
        }
        let mut pts = Vec::new();
        let mut cur = mouth;
        let mut max_f = flow[mouth];
        let mut steps = 0usize;
        while cur < n && !visited[cur] && flow[cur] >= min_flow * 0.45 && steps < w + h {
            visited[cur] = true;
            max_f = max_f.max(flow[cur]);
            pts.push([
                (cur % w) as f32,
                (cur / w) as f32,
                heights[cur],
                flow[cur],
            ]);
            cur = best_up[cur];
            steps += 1;
        }
        if pts.len() >= 6 {
            pts.reverse();
            rivers.push(RiverPolyline {
                points: pts,
                max_flow: max_f,
            });
            if rivers.len() >= 24 {
                break;
            }
        }
    }
    rivers
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;

    #[test]
    fn priority_flood_fills_closed_basin_to_exact_spill_level() {
        let w = 32;
        let h = 32;
        let mut elev = vec![100.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - 16.0;
                let dy = y as f32 - 16.0;
                let r = (dx * dx + dy * dy).sqrt();
                if r < 8.0 {
                    elev[y * w + x] = 40.0 + (r / 8.0) * 60.0;
                }
            }
        }
        for x in 20..w {
            elev[16 * w + x] = 80.0;
        }
        let filled = priority_flood(&elev, w, h, -100.0);
        let center_fill = filled[16 * w + 16];
        assert!(
            (center_fill - 80.0).abs() < 0.05,
            "expected basin filled to lip ~80m, got {center_fill}"
        );
    }

    #[test]
    fn lakes_never_form_hollow_rings_and_have_flat_surface() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        for y in 0..64 {
            for x in 0..64 {
                let dx = x as f32 - 32.0;
                let dy = y as f32 - 32.0;
                let r = (dx * dx + dy * dy).sqrt();
                let i = hf.idx(x, y);
                hf.bedrock[i] = if r < 14.0 {
                    500.0 - (1.0 - r / 14.0) * 80.0
                } else {
                    500.0
                };
            }
        }
        let res = solve_hydrology(
            &mut hf,
            HydrologyConfig {
                fill_lakes: true,
                min_lake_depth_m: 2.0,
                max_lake_depth_m: 120.0,
                carve_depth_m: 0.0,
                ..HydrologyConfig::default()
            },
        );
        assert!(res.lake_cell_count > 100);
        // Deepest center must be flooded (no hollow donut!)
        assert!(hf.lake[hf.idx(32, 32)] > 70.0);
        // All lake surface elevations must lie on a single flat mirror plane
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for i in 0..hf.len() {
            if hf.lake[i] > 0.5 {
                let s = hf.elevation_idx(i) + hf.lake[i];
                lo = lo.min(s);
                hi = hi.max(s);
            }
        }
        assert!(hi - lo < 0.05, "lake surface not flat: {lo}..{hi}");
    }

    #[test]
    fn hydrology_detects_rivers_lakes_and_waterfalls() {
        let mut hf = HeightField::new(
            96,
            96,
            WorldScale {
                world_size_m: 2048.0,
                max_elevation_m: 1200.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..96 {
            for x in 0..96 {
                let u = (x as f32 - 48.0).abs() / 48.0;
                let v = y as f32 / 95.0;
                let cliff = if v < 0.45 {
                    850.0 - v * 200.0
                } else if v < 0.50 {
                    760.0 - ((v - 0.45) / 0.05) * 320.0
                } else {
                    440.0 - (v - 0.50) * 360.0
                };
                let i = hf.idx(x, y);
                hf.bedrock[i] = cliff + u * 350.0;
            }
        }
        let res = solve_hydrology(
            &mut hf,
            HydrologyConfig {
                min_river_flow: 180.0,
                min_waterfall_flow: 400.0,
                waterfall_slope_deg: 22.0,
                ..HydrologyConfig::default()
            },
        );
        assert_eq!(hf.count_non_finite(), 0);
        assert!(res.max_flow > 200.0, "max_flow={}", res.max_flow);
        assert!(!res.rivers.is_empty(), "should extract main river");
        assert!(!res.waterfalls.is_empty(), "should detect escarpment waterfall");
    }
}
