//! Hydrological network solver:
//! - Barnes (2014) Priority-Flood depression filling for alpine/crater/valley lakes
//! - Freeman MFD (Multiple Flow Direction) flow accumulation with topological sort
//! - Hydraulic-geometry adaptive river channel carving
//! - Waterfall drop detection & river spline centerline extraction

use crate::field::HeightField;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f32::consts::SQRT_2;

/// Hydrology solver configuration.
#[derive(Debug, Clone, Copy)]
pub struct HydrologyConfig {
    /// Fill closed depressions to form natural alpine/caldera/valley lakes.
    pub fill_lakes: bool,
    /// Minimum depression depth (m) required to classify as a standing lake.
    pub min_lake_depth_m: f32,
    /// Maximum lake fill depth (m) clamped to avoid flooding entire macro-basins.
    pub max_lake_depth_m: f32,
    /// Flow accumulation threshold (in equivalent cells) for river channel classification.
    pub min_river_flow: f32,
    /// Adaptive river channel carve depth scale in meters (`0.0` disables carving).
    pub carve_depth_m: f32,
    /// Minimum slope (degrees) for waterfall detection along rivers.
    pub waterfall_slope_deg: f32,
    /// Minimum flow accumulation required for a waterfall site.
    pub min_waterfall_flow: f32,
    /// MFD flow concentration exponent (`1.0` = diffusive, `1.5..2.0` = sharp rivers).
    pub mfd_exponent: f32,
}

impl Default for HydrologyConfig {
    fn default() -> Self {
        Self {
            fill_lakes: true,
            min_lake_depth_m: 1.5,
            max_lake_depth_m: 160.0,
            min_river_flow: 180.0,
            carve_depth_m: 14.0,
            waterfall_slope_deg: 24.0,
            min_waterfall_flow: 95.0,
            mfd_exponent: 1.45,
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
        // Reversed order so BinaryHeap acts as a min-heap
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

    // Seed edges and ocean cells below sea level as drainage outlets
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
            let new_e = if orig <= elev {
                elev + eps
            } else {
                orig
            };
            filled[ni] = new_e;
            open.push(MinCell {
                elev: new_e,
                idx: ni,
            });
        }
    }
    filled
}

/// Runs complete hydrological conditioning, lake extraction, MFD flow accumulation,
/// river channel carving, waterfall detection, and river spline vectorization.
pub fn solve_hydrology(hf: &mut HeightField, cfg: HydrologyConfig) -> HydrologyResult {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let sea = hf.scale.sea_level_m;
    let cell_m = hf.cell_size_m().max(0.25);

    let orig_heights = hf.combined_heights();
    let filled = priority_flood(&orig_heights, w, h, sea);

    // 1. Extract natural depression lakes
    let mut lake_cell_count = 0usize;
    hf.lake.fill(0.0);
    if cfg.fill_lakes {
        for i in 0..n {
            if orig_heights[i] <= sea {
                continue;
            }
            let depth = (filled[i] - orig_heights[i]).max(0.0);
            if depth >= cfg.min_lake_depth_m && depth <= cfg.max_lake_depth_m {
                hf.lake[i] = depth;
                lake_cell_count += 1;
            }
        }
    }

    // 2. Topological sort by descending conditioned elevation (acyclic by construction)
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| filled[b].total_cmp(&filled[a]));

    // 3. Multiple Flow Direction (Freeman MFD) flow accumulation with orographic rainfall weight
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1.0);
    let mut flow = vec![0.0f32; n];
    for i in 0..n {
        if orig_heights[i] > sea {
            let elev_norm = ((orig_heights[i] - lo) / span).clamp(0.0, 1.0);
            flow[i] = 0.75 + 0.65 * elev_norm;
        }
    }

    // Also record primary steepest-descent downstream index for river vector extraction
    let mut d8_down = vec![usize::MAX; n];
    let p_exp = cfg.mfd_exponent.clamp(1.0, 3.0);

    for &i in &order {
        let z = filled[i];
        if orig_heights[i] <= sea {
            continue;
        }
        let cx = (i % w) as isize;
        let cy = (i / w) as isize;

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
        if sum_w > 0.0 {
            let f_self = flow[i];
            for (k, &(ox, oy, _)) in NB8.iter().enumerate() {
                if weights[k] > 0.0 {
                    let ni = ((cy + oy) as usize) * w + ((cx + ox) as usize);
                    flow[ni] += f_self * (weights[k] / sum_w);
                }
            }
        }
    }

    // Scale threshold gracefully with map resolution so 256..4096 terrains share natural river density
    let res_scale = (n as f32 / (512.0 * 512.0)).sqrt().max(0.35);
    let eff_river_thresh = (cfg.min_river_flow * res_scale).max(16.0);
    let eff_wf_thresh = (cfg.min_waterfall_flow * res_scale).max(12.0);

    // 4. Adaptive fluvial channel carving & bank smoothing
    if cfg.carve_depth_m > 0.0 {
        let mut carve_map = vec![0.0f32; n];
        for i in 0..n {
            if orig_heights[i] <= sea + 0.5 || hf.lake[i] > 0.5 {
                continue;
            }
            if flow[i] > eff_river_thresh * 0.45 {
                let q = (flow[i] / eff_river_thresh).clamp(0.0, 64.0);
                // Hydraulic power law: deeper & wider downstream, soft shoulder near threshold
                let depth = (q.ln_1p() / 4.2).min(1.0) * cfg.carve_depth_m;
                carve_map[i] = depth;
            }
        }
        // 1-pass gentle lateral bank diffusion so channels have smooth sloped banks instead of 1-px trenches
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
                let cut = hf.erode_cell(i, c);
                // Keep carved channel cleanly above sea floor unless near coast
                let cur = hf.elevation_idx(i);
                if orig_heights[i] > sea && cur < sea - 2.5 {
                    hf.bedrock[i] += (sea - 2.5) - cur;
                }
                let _ = cut;
            }
        }
    }

    // 5. Waterfall detection on high-flow steep escarpments
    hf.waterfall.fill(0.0);
    let mut waterfalls = Vec::new();
    let min_wf_tan = cfg.waterfall_slope_deg.clamp(10.0, 80.0).to_radians().tan();
    let post_heights = hf.combined_heights();

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if post_heights[i] <= sea + 2.0 || hf.lake[i] > 1.0 || flow[i] < eff_wf_thresh {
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
            if slope_tan >= min_wf_tan && drop_m >= cell_m * 0.35 {
                let intensity = ((flow[i] / eff_wf_thresh).ln_1p() * (slope_tan / min_wf_tan))
                    .clamp(0.0, 5.0);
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
    // Keep top non-overlapping waterfall sites sorted by drop * flow
    waterfalls.sort_by(|a, b| (b.drop_m * b.flow).total_cmp(&(a.drop_m * a.flow)));
    let mut filtered_wf: Vec<WaterfallSite> = Vec::new();
    for wf in waterfalls {
        let too_close = filtered_wf.iter().any(|o| {
            let dx = o.x as isize - wf.x as isize;
            let dy = o.y as isize - wf.y as isize;
            dx * dx + dy * dy < 64
        });
        if !too_close {
            filtered_wf.push(wf);
            if filtered_wf.len() >= 32 {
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
    hf.flow = flow;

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
    // Build highest-flow upstream parent for each cell along D8 tree
    let mut best_up = vec![usize::MAX; n];
    let mut best_up_flow = vec![0.0f32; n];
    for i in 0..n {
        let d = d8_down[i];
        if d < n && flow[i] > best_up_flow[d] {
            best_up_flow[d] = flow[i];
            best_up[d] = i;
        }
    }

    // Find river mouths / sinks with highest flow
    let mut mouths: Vec<usize> = (0..n)
        .filter(|&i| {
            flow[i] >= min_flow * 2.0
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
        while cur < n && !visited[cur] && flow[cur] >= min_flow * 0.5 && steps < w + h {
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
            pts.reverse(); // headwater -> mouth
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
        // Bowl crater centered at (16, 16) down to 40m with rim at 100m, lowest lip at 80m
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
        // Carve spill lip on east rim down to 80m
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
        // Sloping V-valley with a steep waterfall cliff halfway down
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
                min_river_flow: 40.0,
                min_waterfall_flow: 25.0,
                waterfall_slope_deg: 20.0,
                ..HydrologyConfig::default()
            },
        );
        assert_eq!(hf.count_non_finite(), 0);
        assert!(res.max_flow > 200.0, "max_flow={}", res.max_flow);
        assert!(!res.rivers.is_empty(), "should extract main river");
        assert!(!res.waterfalls.is_empty(), "should detect escarpment waterfall");
    }
}
