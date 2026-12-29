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
        for ((rd, &oh), &fl) in raw_dep.iter_mut().zip(&orig_heights).zip(&filled) {
            if oh > sea + 0.5 {
                let d = (fl - oh).max(0.0);
                if d > 0.15 {
                    *rd = d;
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
    crate::parallel::sort_indices_by_f32_desc(&mut order, &filled);

    // 3. Hybrid MFD / D8 flow accumulation:
    //    - Steep natural slopes use Freeman MFD for smooth dendritic hillslope dispersion
    //    - Flat Priority-Flood-filled planes (`filled - orig > 0.05`) use strict D8 steepest path
    //      so drained basins never fan out into diamond/triangular wavefront artifacts!
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1.0);
    let mut flow = vec![0.0f32; n];
    for (fl, &oh) in flow.iter_mut().zip(&orig_heights) {
        if oh > sea {
            let elev_norm = ((oh - lo) / span).clamp(0.0, 1.0);
            *fl = 0.75 + 0.65 * elev_norm;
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
        for (((cm, &oh), &lk), &fl) in carve_map
            .iter_mut()
            .zip(&orig_heights)
            .zip(&hf.lake)
            .zip(&flow)
        {
            if oh <= sea + 0.5 || lk > 0.3 {
                continue;
            }
            if fl > eff_river_thresh * 0.5 {
                let q = (fl / eff_river_thresh).clamp(0.0, 64.0);
                *cm = (q.ln_1p() / 4.2).min(1.0) * cfg.carve_depth_m;
            }
        }
        let mut smoothed_carve = carve_map.clone();
        for y in 1..h - 1 {
            let prev = &carve_map[(y - 1) * w..y * w];
            let cur = &carve_map[y * w..(y + 1) * w];
            let next = &carve_map[(y + 1) * w..(y + 2) * w];
            let out = &mut smoothed_carve[y * w..(y + 1) * w];
            for x in 1..w - 1 {
                let nb_avg = 0.25 * (cur[x - 1] + cur[x + 1] + prev[x] + next[x]);
                out[x] = cur[x].max(nb_avg * 0.72);
            }
        }
        for (i, (&c, &oh)) in smoothed_carve.iter().zip(&orig_heights).enumerate() {
            if c > 0.02 {
                let _ = hf.erode_cell(i, c);
                let cur = hf.elevation_idx(i);
                if oh > sea && cur < sea - 2.0 {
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

    let mut wf_ord: Vec<usize> = (0..waterfalls.len()).collect();
    crate::parallel::sort_slice_by(&mut wf_ord, |&a, &b| {
        (waterfalls[b].drop_m * waterfalls[b].flow)
            .total_cmp(&(waterfalls[a].drop_m * waterfalls[a].flow))
    });
    let mut filtered_wf: Vec<WaterfallSite> = Vec::new();
    for wi in wf_ord {
        let wf = waterfalls[wi];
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
        let fl_u = &flow[(y - 1) * w..y * w];
        let fl_c = &flow[y * w..(y + 1) * w];
        let fl_d = &flow[(y + 1) * w..(y + 2) * w];
        let ph_u = &post_heights[(y - 1) * w..y * w];
        let ph_c = &post_heights[y * w..(y + 1) * w];
        let ph_d = &post_heights[(y + 1) * w..(y + 2) * w];
        let lk_c = &hf.lake[y * w..(y + 1) * w];
        let sf_c = &mut smooth_flow[y * w..(y + 1) * w];
        for x in 2..w - 2 {
            if fl_c[x] < eff_river_thresh * 0.35 && lk_c[x] <= 0.1 {
                let nb_max = fl_c[x - 1].max(fl_c[x + 1]).max(fl_u[x]).max(fl_d[x]);
                if nb_max >= eff_river_thresh * 1.4 {
                    let nb_avg = 0.25 * (fl_c[x - 1] + fl_c[x + 1] + fl_u[x] + fl_d[x]);
                    let z_min_nb = ph_c[x - 1].min(ph_c[x + 1]).min(ph_u[x]).min(ph_d[x]);
                    if ph_c[x] - z_min_nb < cell_m * 0.45 {
                        sf_c[x] = sf_c[x].max(nb_avg * 0.82);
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
                    let depth = (surf_z - new_bed).max(0.0).min(center_depth * 1.25);
                    if depth > hf.river_depth[ni] {
                        hf.river_depth[ni] = depth;
                    }
                }
            }
        }
    }

    hf.flow = smooth_flow;

    // 7. Carve waterfall plunge pools & deposit valley-exit alluvial sediment fans
    apply_plunge_pools_and_alluvial_fans(hf, &filtered_wf, &d8_down, eff_river_thresh);

    HydrologyResult {
        rivers,
        waterfalls: filtered_wf,
        lake_cell_count,
        river_cell_count,
        max_flow,
    }
}

/// Carves realistic circular plunge pools at detected waterfall bases (`bedrock` depression +
/// deepened `river_depth`) and deposits smooth alluvial sediment fans where high-flow streams
/// exit steep canyons (`> 18°`) onto flat valley floors (`< 5°`).
pub fn apply_plunge_pools_and_alluvial_fans(
    hf: &mut HeightField,
    waterfalls: &[WaterfallSite],
    d8_down: &[usize],
    eff_river_thresh: f32,
) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 5 || h < 5 || d8_down.len() != n {
        return;
    }
    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;

    // A. Waterfall plunge pools at the foot of each detected escarpment drop
    for wf in waterfalls {
        let mut base_idx = wf.y * w + wf.x;
        // Trace 1..=3 cells downstream to locate the plunge base beneath the waterfall lip
        for _ in 0..3 {
            let nxt = d8_down[base_idx];
            if nxt == usize::MAX || nxt >= n {
                break;
            }
            let drop_step = hf.elevation_idx(base_idx) - hf.elevation_idx(nxt);
            base_idx = nxt;
            if drop_step < cell_m * 0.25 {
                break;
            }
        }
        let bx = (base_idx % w) as isize;
        let by = (base_idx / w) as isize;
        let base_elev = hf.elevation_idx(base_idx);
        if base_elev <= sea + 0.5 {
            continue;
        }
        let radius_cells = ((wf.drop_m / cell_m).sqrt() * 1.15).clamp(1.6, 5.5);
        let r_i = radius_cells.ceil() as isize;
        let pool_depth = (wf.drop_m * 0.24).clamp(2.5, 18.0);
        let rim_surface = base_elev + 0.4;

        for oy in -r_i..=r_i {
            let ny = by + oy;
            if ny < 1 || ny >= (h - 1) as isize {
                continue;
            }
            for ox in -r_i..=r_i {
                let nx = bx + ox;
                if nx < 1 || nx >= (w - 1) as isize {
                    continue;
                }
                let r_norm = ((ox * ox + oy * oy) as f32).sqrt() / radius_cells;
                if r_norm >= 1.0 {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                let prof = (1.0 - r_norm * r_norm).powf(1.5);
                let carve = pool_depth * prof;
                let from_sed = carve.min(hf.sediment[ni]);
                hf.sediment[ni] -= from_sed;
                hf.bedrock[ni] -= carve - from_sed;
                hf.wear[ni] += carve * 0.65;
                let new_bed = hf.elevation_idx(ni);
                let water_d = (rim_surface - new_bed).clamp(0.0, pool_depth * 1.15);
                if water_d > hf.river_depth[ni] {
                    hf.river_depth[ni] = water_d;
                }
            }
        }
    }

    // B. Alluvial sediment fans where high-flow steep canyon streams (>18°) emerge onto flat valleys (<5°)
    let flow_snap = hf.flow.clone();
    let mut slopes_deg = vec![0.0f32; n];
    for (idx, dst) in slopes_deg.iter_mut().enumerate() {
        *dst = hf.slope_rad(idx % w, idx / w).to_degrees();
    }

    // Find canyon-mouth apexes: flat (<5°) high-flow cells receiving drainage from a steep (>18°) neighbor
    let mut fan_apexes: Vec<(usize, f32, f32, f32)> = Vec::new();
    let min_fan_flow = (eff_river_thresh * 0.75).max(12.0);
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            if slopes_deg[i] >= 5.0
                || flow_snap[i] < min_fan_flow
                || hf.lake[i] > 0.25
                || hf.elevation_idx(i) <= sea + 1.0
            {
                continue;
            }
            let mut best_steep = 0.0f32;
            let mut best_dir = (0.0f32, 0.0f32);
            for &(ox, oy, _) in &NB8 {
                let ux = (x as isize + ox) as usize;
                let uy = (y as isize + oy) as usize;
                let ui = uy * w + ux;
                // Check direct or 1-cell-upstream steep canyon mouth feeding into (x, y)
                let steep_here = slopes_deg[ui];
                let steep_2 = {
                    let u2x = (x as isize + ox * 2).clamp(0, (w - 1) as isize) as usize;
                    let u2y = (y as isize + oy * 2).clamp(0, (h - 1) as isize) as usize;
                    slopes_deg[u2y * w + u2x]
                };
                let eff_steep = steep_here.max(steep_2);
                if d8_down[ui] == i && eff_steep > 18.0 && eff_steep > best_steep {
                    best_steep = eff_steep;
                    // Downstream direction points away from steep canyon wall into flat valley
                    let dlen = ((ox * ox + oy * oy) as f32).sqrt().max(1.0);
                    best_dir = (-ox as f32 / dlen, -oy as f32 / dlen);
                }
            }
            if best_steep > 18.0 {
                fan_apexes.push((i, flow_snap[i], best_dir.0, best_dir.1));
            }
        }
    }

    // Keep up to 16 strongest well-spaced alluvial fans
    let mut fan_ord: Vec<usize> = (0..fan_apexes.len()).collect();
    crate::parallel::sort_slice_by(&mut fan_ord, |&a, &b| {
        fan_apexes[b].1.total_cmp(&fan_apexes[a].1)
    });
    let mut selected_fans: Vec<(usize, f32, f32, f32)> = Vec::new();
    for fi in fan_ord {
        let cand = fan_apexes[fi];
        let cx = (cand.0 % w) as isize;
        let cy = (cand.0 / w) as isize;
        let too_close = selected_fans.iter().any(|&(oi, _, _, _)| {
            let dx = (oi % w) as isize - cx;
            let dy = (oi / w) as isize - cy;
            dx * dx + dy * dy < 36
        });
        if !too_close {
            selected_fans.push(cand);
            if selected_fans.len() >= 16 {
                break;
            }
        }
    }

    let mut fan_dep = vec![0.0f32; n];
    for (apex, q, dir_x, dir_y) in selected_fans {
        let ax = (apex % w) as isize;
        let ay = (apex / w) as isize;
        let q_ratio = (q / min_fan_flow).clamp(1.0, 40.0);
        let radius_cells = (q_ratio.powf(0.28) * 2.8).clamp(2.5, 9.0);
        let r_i = radius_cells.ceil() as isize;
        let peak_thick = (1.8 + q_ratio.ln_1p() * 2.2).clamp(2.0, 11.0);

        for oy in -r_i..=r_i {
            let ny = ay + oy;
            if ny < 1 || ny >= (h - 1) as isize {
                continue;
            }
            for ox in -r_i..=r_i {
                let nx = ax + ox;
                if nx < 1 || nx >= (w - 1) as isize {
                    continue;
                }
                let dist = ((ox * ox + oy * oy) as f32).sqrt();
                if dist >= radius_cells {
                    continue;
                }
                let cos_ang = if dist > 1e-4 {
                    (ox as f32 * dir_x + oy as f32 * dir_y) / dist
                } else {
                    1.0
                };
                // Conical 105° alluvial fan lobe (`cos_ang > 0.55` -> ~±56° half-angle)
                if cos_ang <= 0.45 {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                if hf.lake[ni] > 0.25 || hf.elevation_idx(ni) <= sea + 0.5 {
                    continue;
                }
                let ang_w = ((cos_ang - 0.45) / 0.55).clamp(0.0, 1.0);
                let rad_w = (1.0 - dist / radius_cells).powf(1.35);
                let thick = peak_thick * rad_w * ang_w * ang_w;
                if thick > fan_dep[ni] {
                    fan_dep[ni] = thick;
                }
            }
        }
    }

    for (i, &dep) in fan_dep.iter().enumerate() {
        if dep > 0.02 {
            hf.sediment[i] += dep;
            hf.deposition[i] += dep;
        }
    }
}

/// Standalone helper carving plunge pools & valley alluvial fans on an existing `HeightField`
/// (reuses `hf.flow` or runs a lightweight D8 pass if hydrology hasn't run yet).
pub fn apply_plunge_pools_standalone(hf: &mut HeightField, min_slope_deg: f32) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 5 || h < 5 {
        return;
    }
    let heights = hf.combined_heights();
    let cell_m = hf.cell_size_m().max(0.25);
    let mut d8_down = vec![usize::MAX; n];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let hc = heights[i];
            let mut best_slope = 0.0f32;
            let mut best_nb = usize::MAX;
            for &(ox, oy, dist) in &NB8 {
                let nx = (x as isize + ox) as usize;
                let ny = (y as isize + oy) as usize;
                let ni = ny * w + nx;
                let s = (hc - heights[ni]) / dist;
                if s > best_slope {
                    best_slope = s;
                    best_nb = ni;
                }
            }
            d8_down[i] = best_nb;
        }
    }

    let area_scale = (n as f32 / (512.0 * 512.0)).max(0.06);
    let eff_river_thresh = (300.0 * area_scale).max(16.0);
    let min_wf_tan = min_slope_deg.clamp(15.0, 80.0).to_radians().tan();
    let mut waterfalls = Vec::new();
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            let down = d8_down[i];
            if down == usize::MAX || hf.flow[i] < eff_river_thresh {
                continue;
            }
            let dx = (down % w) as isize - x as isize;
            let dy = (down / w) as isize - y as isize;
            let dist = ((dx * dx + dy * dy) as f32).sqrt() * cell_m;
            let drop_m = (heights[i] - heights[down]).max(0.0);
            if drop_m / dist.max(1e-3) >= min_wf_tan && drop_m >= cell_m * 0.4 {
                waterfalls.push(WaterfallSite {
                    x,
                    y,
                    elevation_m: heights[i],
                    drop_m,
                    flow: hf.flow[i],
                });
            }
        }
    }
    let mut wf_ord: Vec<usize> = (0..waterfalls.len()).collect();
    crate::parallel::sort_slice_by(&mut wf_ord, |&a, &b| {
        (waterfalls[b].drop_m * waterfalls[b].flow)
            .total_cmp(&(waterfalls[a].drop_m * waterfalls[a].flow))
    });
    let top_wf: Vec<WaterfallSite> = wf_ord.into_iter().take(16).map(|i| waterfalls[i]).collect();
    apply_plunge_pools_and_alluvial_fans(hf, &top_wf, &d8_down, eff_river_thresh);
}

/// Summary metadata for one major hydrological watershed (drainage basin).
#[derive(Debug, Clone)]
pub struct WatershedBasin {
    /// 1-based basin rank ID (`1` = largest watershed).
    pub id: u32,
    pub outlet_x: usize,
    pub outlet_y: usize,
    pub outlet_elevation_m: f32,
    pub cell_count: usize,
    pub area_km2: f64,
}

/// Complete hydrological watershed segmentation labeling every terrain cell with its terminal
/// drainage basin ID (`1..=K` for top-K major basins, `0` for minor basins outside top-K).
#[derive(Debug, Clone)]
pub struct WatershedMap {
    pub width: usize,
    pub height: usize,
    pub basin_ids: Vec<u32>,
    pub basins: Vec<WatershedBasin>,
}

impl WatershedMap {
    pub fn to_json(&self) -> String {
        let mut s = format!(
            "{{\n  \"resolution\": [{}, {}],\n  \"basin_count\": {},\n  \"basins\": [\n",
            self.width,
            self.height,
            self.basins.len()
        );
        for (idx, b) in self.basins.iter().enumerate() {
            let comma = if idx + 1 < self.basins.len() { "," } else { "" };
            s.push_str(&format!(
                "    {{\"id\": {}, \"outlet\": [{}, {}], \"outlet_elevation_m\": {:.2}, \"cells\": {}, \"area_km2\": {:.4}}}{}\n",
                b.id, b.outlet_x, b.outlet_y, b.outlet_elevation_m, b.cell_count, b.area_km2, comma
            ));
        }
        s.push_str("  ]\n}");
        s
    }
}

/// Segments `hf` into terminal hydrological drainage basins (watersheds) via Priority-Flood
/// conditioning + steepest-descent D8 path compression, keeping the top `top_k` largest basins.
pub fn compute_watersheds(hf: &HeightField, top_k: usize) -> WatershedMap {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return WatershedMap {
            width: w,
            height: h,
            basin_ids: vec![0; n],
            basins: Vec::new(),
        };
    }

    let heights = hf.combined_heights();
    let sea = hf.scale.sea_level_m;
    let filled = priority_flood(&heights, w, h, sea);

    // 1. Compute D8 steepest-descent downstream pointer for every cell
    let mut d8_down = vec![usize::MAX; n];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if heights[i] <= sea {
                continue;
            }
            let hc = filled[i];
            let mut best_slope = 0.0f32;
            let mut best_nb = usize::MAX;
            for &(ox, oy, dist) in &NB8 {
                let nx = x as isize + ox;
                let ny = y as isize + oy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                let s = (hc - filled[ni]) / dist;
                if s > best_slope {
                    best_slope = s;
                    best_nb = ni;
                }
            }
            d8_down[i] = best_nb;
        }
    }

    // 2. O(N) path-compressed trace from every cell to its terminal pour-point (outlet)
    let mut outlet_of = vec![usize::MAX; n];
    let mut stack = Vec::with_capacity(64);
    for start in 0..n {
        if outlet_of[start] != usize::MAX {
            continue;
        }
        stack.clear();
        let mut cur = start;
        let sink = loop {
            if outlet_of[cur] != usize::MAX {
                break outlet_of[cur];
            }
            let nxt = d8_down[cur];
            if nxt == usize::MAX || nxt == cur {
                break cur;
            }
            stack.push(cur);
            if stack.len() > n {
                break cur;
            }
            cur = nxt;
        };
        outlet_of[cur] = sink;
        for &node in &stack {
            outlet_of[node] = sink;
        }
    }

    // 3. Tally basin cell counts and rank top-K largest watersheds deterministically
    let mut counts = vec![0usize; n];
    for &sink in &outlet_of {
        if sink < n {
            counts[sink] += 1;
        }
    }
    let mut ranked: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter_map(|(sink, &cnt)| (cnt > 0).then_some(sink))
        .collect();
    crate::parallel::sort_slice_by(&mut ranked, |&a, &b| {
        counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b))
    });

    let keep = top_k.max(1).min(ranked.len());
    let cell_m = hf.cell_size_m() as f64;
    let cell_area_km2 = (cell_m * cell_m) / 1_000_000.0;

    let mut sink_to_id = vec![0u32; n];
    let mut basins = Vec::with_capacity(keep);
    for (rank_idx, &sink) in ranked.iter().take(keep).enumerate() {
        let cnt = counts[sink];
        let id = (rank_idx + 1) as u32;
        sink_to_id[sink] = id;
        basins.push(WatershedBasin {
            id,
            outlet_x: sink % w,
            outlet_y: sink / w,
            outlet_elevation_m: heights[sink],
            cell_count: cnt,
            area_km2: cnt as f64 * cell_area_km2,
        });
    }

    let basin_ids = outlet_of
        .iter()
        .map(|&sink| if sink < n { sink_to_id[sink] } else { 0 })
        .collect();

    WatershedMap {
        width: w,
        height: h,
        basin_ids,
        basins,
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
    crate::parallel::sort_indices_by_f32_desc(&mut mouths, flow);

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

/// Configuration for the Meandering River & Alluvial Floodplain operator (`river_meander`).
#[derive(Debug, Clone, Copy)]
pub struct RiverMeanderConfig {
    /// Sinusoidal meander wavelength along the valley axis in meters (default `600.0`).
    pub wavelength_m: f32,
    /// Lateral meander bend amplitude in meters (default `180.0`).
    pub amplitude_m: f32,
    /// Active river channel width in meters (default `55.0`).
    pub width_m: f32,
    /// Channel incision depth below the alluvial floodplain in meters (default `18.0`).
    pub depth_m: f32,
    /// Half-width of the surrounding flat alluvial floodplain terrace in meters (default `180.0`).
    pub floodplain_m: f32,
    /// Valley axis orientation angle in degrees (`0°` = West-to-East `+X`, `90°` = North-to-South `+Y`).
    pub angle_deg: f32,
    /// Deterministic phase seed (default `42`).
    pub seed: u32,
}

impl Default for RiverMeanderConfig {
    fn default() -> Self {
        Self {
            wavelength_m: 600.0,
            amplitude_m: 180.0,
            width_m: 55.0,
            depth_m: 18.0,
            floodplain_m: 180.0,
            angle_deg: 0.0,
            seed: 42,
        }
    }
}

/// Carves a geomorphologically realistic sinusoidal meandering river channel with asymmetric
/// cross-sections (steep outer concave cutbank + gentle inner convex point-bar deposition)
/// nested inside a wide, smooth alluvial floodplain terrace.
#[inline(never)]
pub fn apply_river_meander(hf: &mut HeightField, cfg: RiverMeanderConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 4 || h < 4 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let wl = cfg.wavelength_m.clamp(cell_m * 6.0, world * 4.0);
    let amp = cfg.amplitude_m.clamp(0.0, world * 0.45);
    let half_w = (cfg.width_m * 0.5).clamp(cell_m * 0.75, world * 0.25);
    let depth = cfg.depth_m.clamp(0.5, 500.0);
    let fp_w = cfg.floodplain_m.clamp(half_w, world * 0.6);

    let rad = cfg.angle_deg.to_radians();
    let (sin_a, cos_a) = rad.sin_cos();
    let cx = world * 0.5;
    let cy = world * 0.5;
    let k = std::f32::consts::TAU / wl;
    let phase = ((cfg.seed.wrapping_mul(2654435761) & 0xFFFF) as f32 / 65536.0) * std::f32::consts::TAU;

    // Sample baseline centerline profile along s in [-half_diag, +half_diag] and fit a smooth
    // linear valley slope so the riverbed has zero discontinuities or artificial steps.
    let half_diag = world * 0.72;
    let n_prof = 65usize;
    let mut sum_s = 0.0f64;
    let mut sum_z = 0.0f64;
    let mut sum_ss = 0.0f64;
    let mut sum_sz = 0.0f64;
    let gx_scale = (w - 1) as f32 / world;
    let gy_scale = (h - 1) as f32 / world;
    for idx in 0..n_prof {
        let s = -half_diag + (idx as f32 / (n_prof - 1) as f32) * (2.0 * half_diag);
        let c_lat = amp * (k * s + phase).sin();
        let wx = (cx + s * cos_a - c_lat * sin_a).clamp(0.0, world);
        let wy = (cy + s * sin_a + c_lat * cos_a).clamp(0.0, world);
        let z = hf.sample_height_and_grad(wx * gx_scale, wy * gy_scale).0;
        let zf = if z.is_finite() { z } else { hf.scale.sea_level_m + depth };
        let sf = s as f64;
        sum_s += sf;
        sum_z += zf as f64;
        sum_ss += sf * sf;
        sum_sz += sf * (zf as f64);
    }
    let nf = n_prof as f64;
    let denom = (nf * sum_ss - sum_s * sum_s).max(1.0);
    let mut slope_s = ((nf * sum_sz - sum_s * sum_z) / denom) as f32;
    let mean_z = (sum_z / nf) as f32;
    if slope_s.abs() < 0.0008 {
        slope_s = -0.0015;
    }
    let smoothstep = |t: f32| -> f32 {
        let c = t.clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c)
    };

    for y in 0..h {
        let wy = y as f32 * cell_m;
        for x in 0..w {
            let wx = x as f32 * cell_m;
            let dx = wx - cx;
            let dy = wy - cy;
            let s = dx * cos_a + dy * sin_a;
            let lat = -dx * sin_a + dy * cos_a;

            let ang = k * s + phase;
            let (sin_m, cos_m) = ang.sin_cos();
            let c_lat = amp * sin_m;
            let dc_ds = amp * k * cos_m;
            let d2c_ds2 = -amp * k * k * sin_m;
            let inv_sec = 1.0 / (1.0 + dc_ds * dc_ds).sqrt();
            let signed_d = (lat - c_lat) * inv_sec;
            let abs_d = signed_d.abs();

            let fp_outer = half_w + fp_w;
            let blend_outer = fp_outer + fp_w * 0.45;
            if abs_d >= blend_outer {
                continue;
            }

            let i = y * w + x;
            let z_cur = hf.bedrock[i] + hf.sediment[i];
            if !z_cur.is_finite() {
                continue;
            }

            let z_fp = (mean_z + slope_s * s).max(hf.scale.sea_level_m + depth * 0.6);

            let bend_mag = (d2c_ds2.abs() * amp).clamp(0.0, 1.5);
            let outer_sign = -d2c_ds2.signum();
            let is_outer = signed_d * outer_sign > 0.0;

            let thalweg_shift = outer_sign * half_w * 0.28 * bend_mag.min(1.0);
            let rel_d = signed_d - thalweg_shift;
            let abs_rel = rel_d.abs();

            let bank_span = if is_outer {
                (half_w * (0.45 / (1.0 + 0.85 * bend_mag))).max(cell_m * 0.9)
            } else {
                half_w * (1.10 + 0.85 * bend_mag)
            };
            let chan_edge = half_w * 0.55 + bank_span;

            let z_target = if abs_rel <= chan_edge {
                let bed_flat = half_w * 0.35;
                if abs_rel <= bed_flat {
                    z_fp - depth
                } else {
                    let u = ((abs_rel - bed_flat) / (chan_edge - bed_flat).max(1e-3)).clamp(0.0, 1.0);
                    let prof = if is_outer {
                        smoothstep(u).powf(0.62)
                    } else {
                        u.powf(1.35)
                    };
                    (z_fp - depth) + depth * prof
                }
            } else if abs_d <= fp_outer {
                let c_lo = chan_edge.min(fp_outer);
                let u_fp = ((abs_d - c_lo) / (fp_outer - c_lo).max(1.0)).clamp(0.0, 1.0);
                z_fp + depth * 0.08 * u_fp
            } else {
                let u_blend = ((abs_d - fp_outer) / (blend_outer - fp_outer).max(1.0)).clamp(0.0, 1.0);
                let s_blend = smoothstep(u_blend);
                let z_edge = z_fp + depth * 0.08;
                z_edge + (z_cur - z_edge) * s_blend
            };

            let dz = z_target - z_cur;
            if dz < 0.0 {
                hf.erode_cell(i, -dz);
            } else if dz > 0.0 {
                hf.deposit_cell(i, dz);
            }

            let water_surface = z_fp - depth * 0.28;
            if z_target < water_surface {
                hf.river_depth[i] = hf.river_depth[i].max(water_surface - z_target);
                hf.flow[i] = hf.flow[i].max(400.0);
            } else if !is_outer && abs_rel <= chan_edge * 1.15 && bend_mag > 0.15 {
                hf.deposition[i] += 0.35 * bend_mag;
            }
        }
    }
}

/// Configuration for Bifurcating River Delta & Alluvial Distributary Lobes (`river_delta`).
#[derive(Debug, Clone, Copy)]
pub struct RiverDeltaConfig {
    /// Delta apex X (`[0, 1]` UV or `> 1.0` physical meters; default `0.5`).
    pub x: f32,
    /// Delta apex Y (`[0, 1]` UV or `> 1.0` physical meters; default `0.2`).
    pub y: f32,
    /// Seaward progradation compass/math angle in degrees (`0° = +X`, `90° = +Y`; default `90.0`).
    pub angle_deg: f32,
    /// Total fan opening spread angle in degrees (`15..=170`, default `65.0`).
    pub spread_deg: f32,
    /// Number of primary bifurcating distributary channels (`2..=12`, default `5`).
    pub branches: u32,
    /// Seaward delta fan length in meters (default `800.0`).
    pub length_m: f32,
    /// Distributary channel cut depth below sea level in meters (default `12.0`).
    pub depth_m: f32,
    /// Prograding alluvial delta shoal/lobe height above `sea_level_m` in meters (default `14.0`).
    pub lobe_height_m: f32,
    /// Base sea or lake level in meters (default `0.0`).
    pub sea_level_m: f32,
    /// Deterministic distributary sinuosity & sub-bifurcation seed (default `42`).
    pub seed: u32,
}

impl Default for RiverDeltaConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.2,
            angle_deg: 90.0,
            spread_deg: 65.0,
            branches: 5,
            length_m: 800.0,
            depth_m: 12.0,
            lobe_height_m: 14.0,
            sea_level_m: 0.0,
            seed: 42,
        }
    }
}

/// Sculpts a prograding bifurcating river delta (`river_delta`): deposits a fan-shaped alluvial
/// shoal apron radiating seaward from `(x, y)` and carves multi-level sinuous distributary channels
/// bordered by subtle natural levees.
#[inline(never)]
pub fn apply_river_delta(hf: &mut HeightField, cfg: RiverDeltaConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || cfg.length_m <= 1.0 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let ax = if (0.0..=1.0).contains(&cfg.x) {
        cfg.x * world
    } else {
        cfg.x.clamp(0.0, world)
    };
    let ay = if (0.0..=1.0).contains(&cfg.y) {
        cfg.y * world
    } else {
        cfg.y.clamp(0.0, world)
    };
    let len = cfg.length_m.clamp(cell_m * 4.0, world * 1.5);
    let depth = cfg.depth_m.clamp(0.5, 250.0);
    let lobe_h = cfg.lobe_height_m.clamp(0.5, 300.0);
    let sea = cfg.sea_level_m;
    let half_spread = (cfg.spread_deg.clamp(15.0, 170.0) * 0.5).to_radians();
    let base_ang = cfg.angle_deg.to_radians();
    let branches = cfg.branches.clamp(2, 12) as usize;
    let phase = ((cfg.seed.wrapping_mul(1664525) & 0xFFFF) as f32 / 65536.0) * std::f32::consts::TAU;

    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    // Build multi-level distributary channel segments: (p0, p1, half_width_m, cut_depth_m)
    let mut segs: Vec<([f32; 2], [f32; 2], f32, f32)> = Vec::new();
    let trunk_w = (len * 0.042).max(cell_m * 1.15);
    let split_r = len * 0.16;
    let split_pt = [ax + split_r * base_ang.cos(), ay + split_r * base_ang.sin()];
    segs.push(([ax, ay], split_pt, trunk_w, depth));

    let steps = 8usize;
    for b in 0..branches {
        let frac = if branches > 1 {
            (b as f32 / (branches - 1) as f32) * 2.0 - 1.0
        } else {
            0.0
        };
        let b_ang = base_ang + frac * half_spread * 0.86;
        let b_phase = phase + (b as f32) * 1.73;
        let b_len = len * (0.94 + 0.10 * (b_phase * 1.3).sin());
        let b_w = (trunk_w * 0.66).max(cell_m * 0.9);

        let mut prev = split_pt;
        let mut mid_pt = split_pt;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let r = split_r + (b_len - split_r) * t;
            let wiggle = (len * 0.032) * (t * std::f32::consts::TAU + b_phase).sin() * t;
            let (sa, ca) = b_ang.sin_cos();
            let cur = [ax + r * ca - wiggle * sa, ay + r * sa + wiggle * ca];
            let local_w = b_w * (1.0 - 0.35 * t);
            let local_d = depth * (0.92 - 0.32 * t);
            segs.push((prev, cur, local_w, local_d));
            if s == steps / 2 {
                mid_pt = cur;
            }
            prev = cur;
        }

        // Secondary seaward sub-bifurcation on alternating primary distributaries
        if b % 2 == 0 {
            let sub_sign = if (b / 2).is_multiple_of(2) { 1.0f32 } else { -1.0f32 };
            let sub_ang = b_ang + sub_sign * (half_spread * 0.24 / (branches as f32 * 0.35).max(1.0));
            let sub_w = (b_w * 0.62).max(cell_m * 0.75);
            let mut sprev = mid_pt;
            for s in 1..=4 {
                let t = s as f32 / 4.0;
                let dr = (b_len * 0.50) * t;
                let swig = (len * 0.018) * (t * std::f32::consts::PI + b_phase).sin();
                let (sa, ca) = sub_ang.sin_cos();
                let scur = [mid_pt[0] + dr * ca - swig * sa, mid_pt[1] + dr * sa + swig * ca];
                segs.push((sprev, scur, sub_w * (1.0 - 0.30 * t), depth * (0.62 - 0.22 * t)));
                sprev = scur;
            }
        }
    }

    let max_r = len * 1.24;
    let x_min = ((ax - max_r) / cell_m).floor().max(0.0) as usize;
    let x_max = (((ax + max_r) / cell_m).ceil() as usize).min(w - 1);
    let y_min = ((ay - max_r) / cell_m).floor().max(0.0) as usize;
    let y_max = (((ay + max_r) / cell_m).ceil() as usize).min(h - 1);

    for y in y_min..=y_max {
        let wy = y as f32 * cell_m;
        for x in x_min..=x_max {
            let wx = x as f32 * cell_m;
            let dx = wx - ax;
            let dy = wy - ay;
            let r = dx.hypot(dy);
            if r > max_r {
                continue;
            }
            let i = y * w + x;
            let z_cur = hf.bedrock[i] + hf.sediment[i];
            if !z_cur.is_finite() {
                continue;
            }

            // Relative angle wrapped cleanly into [-PI, PI]
            let mut d_ang = dy.atan2(dx) - base_ang;
            while d_ang > std::f32::consts::PI {
                d_ang -= std::f32::consts::TAU;
            }
            while d_ang < -std::f32::consts::PI {
                d_ang += std::f32::consts::TAU;
            }
            let u_r = r / len;
            let u_ang = d_ang.abs() / half_spread.max(0.05);

            // 1. Prograding alluvial delta fan shoal deposition with lobate shoreline scalloping
            let lobe_mod = 1.0 + 0.08 * ((branches as f32) * d_ang + phase).cos();
            let rad_env = 1.0 - smoothstep(0.06, 1.08 * lobe_mod, u_r);
            let ang_env = 1.0 - smoothstep(0.68, 1.22, u_ang);
            let fan_w = rad_env * ang_env;
            if fan_w > 1e-4 {
                let z_shoal = sea + lobe_h * (0.28 + 0.72 * rad_env) * ang_env;
                if z_shoal > z_cur {
                    hf.deposit_cell(i, z_shoal - z_cur);
                }
            }

            // 2. Nearest distributary channel distance for carving & natural levee berms
            let mut best_norm = f32::INFINITY;
            let mut best_depth = 0.0f32;
            for &(p0, p1, hw, cd) in &segs {
                let vx = p1[0] - p0[0];
                let vy = p1[1] - p0[1];
                let l2 = vx * vx + vy * vy;
                let t = if l2 > 1e-6 {
                    (((wx - p0[0]) * vx + (wy - p0[1]) * vy) / l2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = p0[0] + t * vx;
                let py = p0[1] + t * vy;
                let d_norm = (wx - px).hypot(wy - py) / hw.max(0.5);
                if d_norm < best_norm {
                    best_norm = d_norm;
                    best_depth = cd;
                }
            }

            if best_norm < 2.2 {
                let z_now = hf.bedrock[i] + hf.sediment[i];
                if best_norm < 1.15 {
                    let bank = smoothstep(0.25, 1.15, best_norm);
                    let z_bed = sea - best_depth * (1.0 - bank) + lobe_h * 0.12 * bank;
                    if z_bed < z_now {
                        let rem = z_now - z_bed;
                        let take_sed = hf.sediment[i].min(rem);
                        hf.sediment[i] -= take_sed;
                        hf.bedrock[i] -= rem - take_sed;
                        hf.wear[i] += rem;
                    }
                    if z_bed < sea {
                        hf.river_depth[i] = hf.river_depth[i].max(sea - z_bed);
                        hf.flow[i] = hf.flow[i].max(320.0);
                    }
                } else if fan_w > 0.08 {
                    // Subtle raised natural sandy levee along channel banks
                    let lev = 1.0 - ((best_norm - 1.55) / 0.65).abs().clamp(0.0, 1.0);
                    hf.deposit_cell(i, lobe_h * 0.14 * lev * fan_w);
                }
            }
        }
    }
}

/// Configuration for piedmont alluvial fan & braided distributary rills (`alluvial_fan`).
#[derive(Debug, Clone, Copy)]
pub struct AlluvialFanConfig {
    /// Mountain-mouth apex X (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub x: f32,
    /// Mountain-mouth apex Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.2`).
    pub y: f32,
    /// Fan outflow axis direction in degrees (`0° = +x`, `90° = +y`; default `90.0`).
    pub angle_deg: f32,
    /// Radial reach of the alluvial apron in meters (default `700.0`).
    pub radius_m: f32,
    /// Angular fan sector spread in degrees (`20..=240`, default `85.0`).
    pub spread_deg: f32,
    /// Peak alluvial sediment cone thickness near the apex in meters (default `65.0`).
    pub height_m: f32,
    /// Number of radiating braided shallow distributary channels across the fan (default `7`).
    pub channels: u32,
    pub seed: u32,
}

impl Default for AlluvialFanConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.2,
            angle_deg: 90.0,
            radius_m: 700.0,
            spread_deg: 85.0,
            height_m: 65.0,
            channels: 7,
            seed: 42,
        }
    }
}

/// Deposits a concave exponential piedmont alluvial fan apron (Death Valley / Kunlun piedmont)
/// into loose `hf.sediment` while incising shallow radiating braided distributary channels.
#[inline(never)]
pub fn apply_alluvial_fan(hf: &mut HeightField, cfg: AlluvialFanConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || !cfg.radius_m.is_finite() || cfg.radius_m <= 1.0 || cfg.height_m <= 0.1 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let to_m = |v: f32| -> f32 {
        if (0.0..=1.0).contains(&v) {
            v * world
        } else {
            v
        }
    };
    let ax = to_m(cfg.x);
    let ay = to_m(cfg.y);
    let radius = cfg.radius_m.clamp(cell_m * 2.0, world * 1.5);
    let height = cfg.height_m.clamp(0.1, 600.0);
    let axis = cfg.angle_deg.to_radians();
    let half_spread = (cfg.spread_deg.clamp(15.0, 260.0) * 0.5).to_radians();
    let n_ch = cfg.channels.min(32) as usize;

    // Deterministic per-channel angular spacing & braided meander phase
    let mut ch_angles = Vec::with_capacity(n_ch);
    let mut ch_phases = Vec::with_capacity(n_ch);
    for c in 0..n_ch {
        let hash = (c as u32)
            .wrapping_mul(747_796_405)
            .wrapping_add(cfg.seed.wrapping_mul(2_891_336_453));
        let jitter = (((hash ^ (hash >> 15)) & 0xFFFF) as f32 / 65_535.0) - 0.5;
        let frac = if n_ch == 1 {
            0.0
        } else {
            (c as f32 / (n_ch - 1) as f32) * 2.0 - 1.0
        };
        ch_angles.push((frac * 0.78 + jitter * 0.14) * half_spread);
        ch_phases.push(jitter * std::f32::consts::TAU);
    }

    let pi = std::f32::consts::PI;
    let tau = std::f32::consts::TAU;
    let ch_half_w = (half_spread / (n_ch.max(2) as f32 * 2.6)).max(0.025);

    for y in 0..h {
        let py = y as f32 * cell_m;
        let row_off = y * w;
        for x in 0..w {
            let px = x as f32 * cell_m;
            let dx = px - ax;
            let dy = py - ay;
            let r = dx.hypot(dy);
            if r >= radius {
                continue;
            }
            let rn = (r / radius).clamp(0.0, 1.0);
            let mut rel = (dy.atan2(dx) - axis).rem_euclid(tau);
            if rel > pi {
                rel -= tau;
            }
            let abs_rel = rel.abs();
            if abs_rel >= half_spread {
                continue;
            }

            let ang_t = ((abs_rel - half_spread * 0.68) / (half_spread * 0.32).max(1e-4)).clamp(0.0, 1.0);
            let ang_env = 1.0 - ang_t * ang_t * (3.0 - 2.0 * ang_t);
            let toe_t = ((rn - 0.80) / 0.20).clamp(0.0, 1.0);
            let toe_env = 1.0 - toe_t * toe_t * (3.0 - 2.0 * toe_t);
            let cone = (1.0 - rn).powf(1.45) * toe_env * ang_env;
            if cone <= 1e-4 {
                continue;
            }

            // Radiating braided shallow distributary rills across the cone
            let mut rill = 0.0f32;
            for (&ca, &ph) in ch_angles.iter().zip(ch_phases.iter()) {
                let meander = 0.045 * half_spread * (rn * tau * 2.2 + ph).sin();
                let d_ang = (rel - (ca + meander)).abs();
                if d_ang < ch_half_w {
                    let u = 1.0 - d_ang / ch_half_w;
                    rill = rill.max(u * u);
                }
            }

            let net_dep = (height * cone * (1.0 - 0.26 * rill * (0.35 + 0.65 * rn))).max(0.0);
            if net_dep > 1e-4 {
                let i = row_off + x;
                hf.sediment[i] += net_dep;
                hf.deposition[i] += net_dep;
                let soft = (net_dep / height).clamp(0.0, 1.0);
                hf.hardness[i] = (hf.hardness[i] - 0.16 * soft).clamp(0.08, 1.0);
            }
        }
    }
}

/// Configuration for multi-strand braided gravel riverbed geomorphology (`braided_river`).
#[derive(Debug, Clone, Copy)]
pub struct BraidedRiverConfig {
    /// Start X (`0..=1` normalized UV or meters if `> 1.0`; default `0.0`).
    pub x0: f32,
    /// Start Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub y0: f32,
    /// End X (`0..=1` normalized UV or meters if `> 1.0`; default `1.0`).
    pub x1: f32,
    /// End Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub y1: f32,
    /// Total gravel braidplain corridor width in meters (default `320.0`).
    pub width_m: f32,
    /// Number of intertwining shallow braided channels (`2..=16`, default `5`).
    pub strands: u32,
    /// Channel incision depth below braidplain datum in meters (default `10.0`).
    pub depth_m: f32,
    /// Mid-channel spindle gravel bar height in meters (default `4.0`).
    pub bar_height_m: f32,
    pub seed: u32,
}

impl Default for BraidedRiverConfig {
    fn default() -> Self {
        Self {
            x0: 0.0,
            y0: 0.5,
            x1: 1.0,
            y1: 0.5,
            width_m: 320.0,
            strands: 5,
            depth_m: 10.0,
            bar_height_m: 4.0,
            seed: 42,
        }
    }
}

/// Sculpts a wide Alaskan / New Zealand braided gravel riverbed: levels a broad alluvial
/// braidplain, weaves multiple splitting & rejoining shallow water strands (`hf.river_depth`),
/// and deposits spindle-shaped mid-channel gravel bars into `hf.sediment`.
#[inline(never)]
pub fn apply_braided_river(hf: &mut HeightField, cfg: BraidedRiverConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || !cfg.width_m.is_finite() || cfg.width_m <= 1.0 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let to_m = |v: f32| -> f32 {
        if (0.0..=1.0).contains(&v) {
            v * world
        } else {
            v
        }
    };
    let ax = to_m(cfg.x0);
    let ay = to_m(cfg.y0);
    let bx = to_m(cfg.x1);
    let by = to_m(cfg.y1);
    let dx = bx - ax;
    let dy = by - ay;
    let seg_len = dx.hypot(dy);
    if seg_len < cell_m {
        return;
    }
    let tx = dx / seg_len;
    let ty = dy / seg_len;
    let nx = -ty;
    let ny = tx;

    let half_w = (cfg.width_m * 0.5).clamp(cell_m * 2.0, world * 0.48);
    let outer_w = half_w * 1.25;
    let n_strands = cfg.strands.clamp(2, 16) as usize;
    let depth = cfg.depth_m.clamp(0.5, 120.0);
    let bar_h = cfg.bar_height_m.clamp(0.0, 40.0);
    let strand_hw = (half_w / (n_strands as f32 * 1.55)).max(cell_m * 0.75);

    // Precompute deterministic weaving parameters for each braided strand
    let mut s_params: Vec<[f32; 5]> = Vec::with_capacity(n_strands);
    for s in 0..n_strands {
        let mut hsh = (s as u32)
            .wrapping_mul(747_796_405)
            .wrapping_add(cfg.seed.wrapping_mul(2_891_336_453));
        let mut nxt = || -> f32 {
            hsh = (hsh ^ (hsh >> 15)).wrapping_mul(2_246_822_519);
            hsh ^= hsh >> 13;
            (hsh & 0xFFFF) as f32 / 65_535.0
        };
        let base_off = (((s as f32 + 0.5) / n_strands as f32) * 2.0 - 1.0) * half_w * 0.52;
        let amp1 = half_w * (0.24 + 0.24 * nxt());
        let freq1 = 2.0 + 2.5 * nxt();
        let ph1 = nxt() * std::f32::consts::TAU;
        let ph2 = nxt() * std::f32::consts::TAU;
        s_params.push([base_off, amp1, freq1, ph1, ph2]);
    }

    // Sample smooth longitudinal datum along centerline
    let n_prof = 64usize;
    let mut axis_z = Vec::with_capacity(n_prof + 1);
    let inv_cell = 1.0 / cell_m;
    for k in 0..=n_prof {
        let t = k as f32 / n_prof as f32;
        let gx = ((ax + dx * t) * inv_cell).clamp(0.0, (w - 1) as f32);
        let gy = ((ay + dy * t) * inv_cell).clamp(0.0, (h - 1) as f32);
        let (z, _, _) = hf.sample_height_and_grad(gx, gy);
        axis_z.push(if z.is_finite() { z } else { 0.0 });
    }
    let sample_axis = |t: f32| -> f32 {
        let f = t.clamp(0.0, 1.0) * n_prof as f32;
        let i0 = (f.floor() as usize).min(n_prof);
        let i1 = (i0 + 1).min(n_prof);
        let a = f - i0 as f32;
        axis_z[i0] * (1.0 - a) + axis_z[i1] * a
    };

    let heights = hf.combined_heights();
    let pi = std::f32::consts::PI;

    for y in 0..h {
        let py = y as f32 * cell_m;
        let row_off = y * w;
        for x in 0..w {
            let px = x as f32 * cell_m;
            let rx = px - ax;
            let ry = py - ay;
            let along = rx * tx + ry * ty;
            let t = along / seg_len;
            if !(-0.05..=1.05).contains(&t) {
                continue;
            }
            let perp = rx * nx + ry * ny;
            let ap = perp.abs();
            if ap >= outer_w {
                continue;
            }

            let bank_t = ((ap - half_w * 0.78) / (outer_w - half_w * 0.78).max(1e-3)).clamp(0.0, 1.0);
            let env = 1.0 - bank_t * bank_t * (3.0 - 2.0 * bank_t);
            if env <= 1e-4 {
                continue;
            }

            let tc = t.clamp(0.0, 1.0);
            let mut min_d = f32::INFINITY;
            for &[base_off, amp1, freq1, ph1, ph2] in &s_params {
                let c_pos = (base_off
                    + amp1 * (freq1 * pi * tc + ph1).sin()
                    + amp1 * 0.42 * (freq1 * 1.85 * pi * tc + ph2).sin())
                .clamp(-half_w * 0.82, half_w * 0.82);
                let d = (perp - c_pos).abs();
                if d < min_d {
                    min_d = d;
                }
            }

            let datum = sample_axis(tc);
            let (target_z, is_wet, water_d) = if min_d < strand_hw {
                let u = min_d / strand_hw;
                let ch_d = depth * (1.0 - u * u);
                (datum - ch_d, true, (ch_d * 0.65).max(0.4))
            } else {
                // Spindle gravel bar between adjacent strands
                let bar_u = ((min_d - strand_hw) / (strand_hw * 1.4).max(1.0)).clamp(0.0, 1.0);
                let bar_bump = bar_h * bar_u * (1.0 - 0.5 * bar_u) * env;
                (datum + bar_bump, false, 0.0)
            };

            let i = row_off + x;
            let z = heights[i];
            let new_z = z + (target_z - z) * env;
            let dz = new_z - z;
            if dz >= 0.0 {
                hf.sediment[i] += dz;
                hf.deposition[i] += dz;
                hf.hardness[i] = (hf.hardness[i] - 0.14 * env).clamp(0.10, 1.0);
            } else {
                let cut = -dz;
                let take_sed = hf.sediment[i].min(cut);
                hf.sediment[i] -= take_sed;
                hf.bedrock[i] -= cut - take_sed;
                hf.wear[i] += cut;
            }
            if is_wet && env > 0.35 {
                hf.river_depth[i] = hf.river_depth[i].max(water_d * env);
                hf.flow[i] = hf.flow[i].max(260.0 * env);
            }
        }
    }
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
        for (i, &lk) in hf.lake.iter().enumerate() {
            if lk > 0.5 {
                let s = hf.elevation_idx(i) + lk;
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

    #[test]
    fn waterfall_carves_plunge_pool_and_steep_exit_deposits_alluvial_fan() {
        // Stepped plateau -> >30° cliff -> flat (<2°) valley floor with converging channel
        let mut hf = HeightField::new(
            96,
            96,
            WorldScale {
                world_size_m: 1920.0,
                max_elevation_m: 1000.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..96 {
            for x in 0..96 {
                let u = (x as f32 - 48.0).abs() / 48.0;
                let base = if y < 40 {
                    600.0 - y as f32 * 2.0 + u * 220.0
                } else if y < 48 {
                    // Steep ~38° escarpment drop (240m over 8 cells = 160m)
                    let t = (y - 40) as f32 / 8.0;
                    520.0 - t * 260.0 + u * 220.0 * (1.0 - t * 0.85)
                } else {
                    // Flat < 2° alluvial valley floor
                    260.0 - (y - 48) as f32 * 0.4 + u * 22.0
                };
                let i = hf.idx(x, y);
                hf.bedrock[i] = base;
            }
        }
        let before_base_elev = hf.elevation(48, 49);
        let res = solve_hydrology(
            &mut hf,
            HydrologyConfig {
                fill_lakes: false,
                min_river_flow: 140.0,
                min_waterfall_flow: 220.0,
                waterfall_slope_deg: 22.0,
                carve_depth_m: 4.0,
                ..HydrologyConfig::default()
            },
        );
        assert_eq!(hf.count_non_finite(), 0);
        assert!(!res.waterfalls.is_empty(), "expected waterfall over steep cliff");

        // Plunge pool must deepen bedrock & water depth at the foot of the waterfall
        let mut min_pool_delta = 0.0f32;
        let mut max_pool_depth = 0.0f32;
        for y in 46..54 {
            for x in 44..53 {
                let i = hf.idx(x, y);
                max_pool_depth = max_pool_depth.max(hf.river_depth[i]);
                if x == 48 && y == 49 {
                    min_pool_delta = before_base_elev - hf.elevation(x, y);
                }
            }
        }
        assert!(
            max_pool_depth > 2.5 && min_pool_delta > 2.0,
            "expected carved plunge pool at waterfall base (depth={max_pool_depth:.2}m, carve={min_pool_delta:.2}m)"
        );

        // Alluvial fan must deposit sediment on the flat valley floor downstream of the steep-to-flat break
        let mut fan_sed = 0.0f32;
        for y in 48..62 {
            for x in 40..56 {
                fan_sed += hf.deposition[hf.idx(x, y)];
            }
        }
        assert!(
            fan_sed > 5.0,
            "expected alluvial fan sediment deposition on valley floor, got {fan_sed:.2}"
        );
    }

    #[test]
    fn watersheds_partition_dual_valley_divide_into_exact_two_basins() {
        // Synthetic dual-valley divide: central N-S ridge at x = 32 separates
        // Valley A draining to pour-point (16, 63) and Valley B draining to (48, 63).
        let mut hf = HeightField::new(
            65,
            65,
            WorldScale {
                world_size_m: 3200.0,
                max_elevation_m: 1200.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..65 {
            let down_y = (64 - y) as f32 * 4.0;
            for x in 0..65 {
                let valley_dist = if x <= 32 {
                    (x as f32 - 16.0).abs()
                } else {
                    (x as f32 - 48.0).abs()
                };
                // Gentle lateral slope into valley trough + smooth downstream slope to y = 64
                let ridge_bump = if x == 32 { 25.0 } else { 0.0 };
                let i = hf.idx(x, y);
                hf.bedrock[i] = 100.0 + down_y + valley_dist * 12.0 + ridge_bump;
            }
        }

        let ws = compute_watersheds(&hf, 8);
        assert_eq!(ws.basins.len(), 2, "expected exact 2-basin partition, got {:?}", ws.basins);
        let id_left = ws.basin_ids[30 * 65 + 16];
        let id_right = ws.basin_ids[30 * 65 + 48];
        assert!(id_left > 0 && id_right > 0 && id_left != id_right);

        // 100% of left-valley cells (x < 32) belong to Basin A; 100% of right-valley cells (x > 32) belong to Basin B
        for y in 0..65 {
            for x in 0..32 {
                assert_eq!(
                    ws.basin_ids[y * 65 + x],
                    id_left,
                    "left cell ({x},{y}) assigned to wrong watershed"
                );
            }
            for x in 33..65 {
                assert_eq!(
                    ws.basin_ids[y * 65 + x],
                    id_right,
                    "right cell ({x},{y}) assigned to wrong watershed"
                );
            }
        }

        let json = ws.to_json();
        assert!(json.contains("\"basin_count\": 2"));
        assert!(json.contains("\"area_km2\""));
    }

    #[test]
    fn river_meander_carves_steeper_outer_cutbank_than_inner_point_bar_and_smooth_bed() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 600.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = 220.0 - (x as f32) * 0.4;
            }
        }

        apply_river_meander(
            &mut hf,
            RiverMeanderConfig {
                wavelength_m: 640.0,
                amplitude_m: 180.0,
                width_m: 80.0,
                depth_m: 22.0,
                floodplain_m: 180.0,
                angle_deg: 0.0,
                seed: 0,
            },
        );
        assert_eq!(hf.count_non_finite(), 0);

        // At x = 40 (s = +160m = wavelength/4), sin(k*s) = +1.0 => bend apex pushes toward +Y (y ~ 41).
        let outer_max_slope = (41..50)
            .map(|y| hf.slope_rad(40, y).to_degrees())
            .fold(0.0f32, f32::max);
        let inner_max_slope = (31..40)
            .map(|y| hf.slope_rad(40, y).to_degrees())
            .fold(0.0f32, f32::max);
        assert!(
            outer_max_slope > inner_max_slope * 1.35,
            "outer cutbank slope ({outer_max_slope:.2}°) must exceed inner point-bar slope ({inner_max_slope:.2}°)"
        );

        let mut prev_z: Option<f32> = None;
        for x in 4..61 {
            let s = (x as f32 - 32.0) * 20.0;
            let c_lat = 180.0 * (std::f32::consts::TAU * s / 640.0).sin();
            let cy_f = 32.0 + c_lat / 20.0;
            let (z, _, _) = hf.sample_height_and_grad(x as f32, cy_f);
            if let Some(pz) = prev_z {
                assert!(
                    (z - pz).abs() < 6.0,
                    "channel bottom discontinuity at x={x}: prev={pz:.2} cur={z:.2}"
                );
            }
            prev_z = Some(z);
        }
    }

    #[test]
    fn river_delta_deposits_prograding_shoals_carves_distributaries_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1600.0, // 65x65 => cell_m = 25m
            max_elevation_m: 600.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Shallow coastal shelf at -6m sloping slightly seaward
        let mut a = HeightField::new(65, 65, scale);
        a.bedrock.fill(-6.0);
        let mut b = a.clone();

        let cfg = RiverDeltaConfig {
            x: 0.5,
            y: 0.15,
            angle_deg: 90.0,
            spread_deg: 70.0,
            branches: 5,
            length_m: 900.0,
            depth_m: 12.0,
            lobe_height_m: 14.0,
            sea_level_m: 0.0,
            seed: 42,
        };
        apply_river_delta(&mut a, cfg);
        apply_river_delta(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.sediment, b.sediment);

        // Inside the delta fan (mid-fan row y = 28): must have BOTH emergent deposited shoals (> +4m)
        // AND carved sub-sea distributary channels (< -2m with positive river_depth)
        let mut shoal_cells = 0usize;
        let mut channel_cells = 0usize;
        for x in 12..53 {
            let z = a.elevation(x, 28);
            if z > 4.0 {
                shoal_cells += 1;
            }
            if z < -2.0 && a.river_depth[a.idx(x, 28)] > 2.0 {
                channel_cells += 1;
            }
        }
        assert!(
            shoal_cells >= 6,
            "delta fan must deposit emergent alluvial shoals (>4m), got {shoal_cells}"
        );
        assert!(
            channel_cells >= 3,
            "delta fan must carve multiple bifurcating distributary channels (<-2m), got {channel_cells}"
        );
    }

    #[test]
    fn alluvial_fan_deposits_concave_sediment_apron_with_braided_rills_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1600.0, // 65x65 => cell_m = 25m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        a.bedrock.fill(100.0);
        let mut b = a.clone();

        let cfg = AlluvialFanConfig {
            x: 0.5,
            y: 0.15,
            angle_deg: 90.0,
            radius_m: 800.0,
            spread_deg: 90.0,
            height_m: 65.0,
            channels: 7,
            seed: 42,
        };
        apply_alluvial_fan(&mut a, cfg);
        apply_alluvial_fan(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.sediment, b.sediment);

        // Concave profile: sediment near apex (y=12) > mid-fan (y=24) > toe (y=38), and outside sector (y=4) == 0
        let s_apex = a.sediment[a.idx(32, 12)];
        let s_mid = a.sediment[a.idx(32, 24)];
        let s_toe = a.sediment[a.idx(32, 38)];
        let s_behind = a.sediment[a.idx(32, 4)];
        assert!(
            s_apex > s_mid && s_mid > s_toe && s_toe > 0.5,
            "fan sediment must decrease smoothly down-cone: apex={s_apex:.1}, mid={s_mid:.1}, toe={s_toe:.1}"
        );
        assert!(s_behind < 1e-4, "behind apex must have zero deposit, got {s_behind}");

        // Verify braided channel micro-relief across mid-fan arc (variance > 0 among interior sector cells)
        let mut arc_min = f32::INFINITY;
        let mut arc_max = f32::NEG_INFINITY;
        for x in 24..=40 {
            let s = a.sediment[a.idx(x, 24)];
            arc_min = arc_min.min(s);
            arc_max = arc_max.max(s);
        }
        assert!(arc_max - arc_min > 2.5, "braided rills should modulate fan arc: {arc_min:.2}..{arc_max:.2}");
    }

    #[test]
    fn braided_river_weaves_multi_strand_channels_and_gravel_bars_deterministically() {
        let scale = WorldScale {
            world_size_m: 1600.0, // 81x81 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(81, 81, scale);
        for y in 0..81 {
            for x in 0..81 {
                let i = a.idx(x, y);
                a.bedrock[i] = 200.0 - x as f32 * 0.5;
            }
        }
        let mut b = a.clone();
        let cfg = BraidedRiverConfig {
            x0: 0.0,
            y0: 0.5,
            x1: 1.0,
            y1: 0.5,
            width_m: 420.0,
            strands: 5,
            depth_m: 10.0,
            bar_height_m: 4.0,
            seed: 42,
        };
        apply_braided_river(&mut a, cfg);
        apply_braided_river(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.sediment, b.sediment);
        assert_eq!(a.river_depth, b.river_depth);

        // Across mid-corridor cross-section x = 40 (datum = 180m): verify multiple wet channel strands AND raised gravel bars
        let mut wet_cells = 0usize;
        let mut bar_cells = 0usize;
        for y in 26..=54 {
            let i = a.idx(40, y);
            if a.river_depth[i] > 1.0 {
                wet_cells += 1;
            }
            if a.sediment[i] > 0.8 && a.elevation(40, y) > 180.5 {
                bar_cells += 1;
            }
        }
        assert!(wet_cells >= 6, "braided river must carve wet strands, got {wet_cells}");
        assert!(bar_cells >= 3, "braided river must deposit gravel bars between strands, got {bar_cells}");
        // Far outside braidplain stays untouched
        assert!((a.elevation(40, 4) - 180.0).abs() < 1e-4);
    }
}
