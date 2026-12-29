//! Open-world level-design terrain grading tools:
//! - [`apply_flatten_spline`]: Hermite-smooth road / river / railway corridor grading with
//!   longitudinal max-grade clamping and realistic rock-cut / fill-embankment slopes.
//! - [`apply_stamp_plateau`]: Flat architectural / outpost / arena pad grading with
//!   optional organic perimeter irregularity and cut/fill slope preservation.

use crate::field::HeightField;
use crate::noise::{FractalParams, fbm};
use crate::parallel::par_for_each_row_mut;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f32::consts::SQRT_2;

/// Quintic C² Hermite smoothstep (`6t^5 - 15t^4 + 10t^3`) with zero 1st & 2nd derivatives at endpoints.
#[inline]
fn smootherstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// Configuration for Hermite-smooth spline road / corridor flattening.
#[derive(Debug, Clone)]
pub struct SplineFlattenConfig {
    /// Control points along the corridor in normalized `[0, 1] × [0, 1]` UV coordinates (`>= 2`).
    pub points: Vec<[f32; 2]>,
    /// Flat roadbed full width in meters (`>= 2.0`).
    pub width_m: f32,
    /// Grading embankment / cut-bank transition width outside the flat roadbed in meters (`>= 2.0`).
    pub falloff_m: f32,
    /// Optional fixed target elevation in meters. When `None`, samples terrain along the spline
    /// and applies longitudinal smoothing + `max_grade` slope enforcement.
    pub elevation_m: Option<f32>,
    /// Maximum allowed longitudinal road slope (`dh / ds`, e.g. `0.12` = 12% grade).
    pub max_grade: f32,
    /// Rock cut-bank slope ratio (`rise / run`, e.g. `0.85` ≈ 40° cut into hillsides).
    pub cut_slope: f32,
    /// Compacted fill-embankment slope ratio (`rise / run`, e.g. `0.55` ≈ 29° fill across valleys).
    pub fill_slope: f32,
}

impl Default for SplineFlattenConfig {
    fn default() -> Self {
        Self {
            points: vec![[0.15, 0.50], [0.50, 0.45], [0.85, 0.55]],
            width_m: 28.0,
            falloff_m: 75.0,
            elevation_m: None,
            max_grade: 0.14,
            cut_slope: 0.85,
            fill_slope: 0.55,
        }
    }
}

/// Evaluates Catmull-Rom cubic Hermite spline segment between `p1` and `p2`.
#[inline]
fn catmull_rom(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let t2 = t * t;
    let t3 = t2 * t;
    let eval = |a: f32, b: f32, c: f32, d: f32| -> f32 {
        0.5 * ((2.0 * b)
            + (-a + c) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
            + (-a + 3.0 * b - 3.0 * c + d) * t3)
    };
    [
        eval(p0[0], p1[0], p2[0], p3[0]),
        eval(p0[1], p1[1], p2[1], p3[1]),
    ]
}

/// Grades a Hermite-smooth road / trail / railway corridor across `hf` with configurable width,
/// bank falloff, longitudinal max-grade clamping, and realistic cut/fill slope preservation.
pub fn apply_flatten_spline(hf: &mut HeightField, cfg: &SplineFlattenConfig) -> Result<(), String> {
    let _ = apply_flatten_spline_inner(hf, cfg)?;
    Ok(())
}

fn apply_flatten_spline_inner(
    hf: &mut HeightField,
    cfg: &SplineFlattenConfig,
) -> Result<Vec<[f32; 3]>, String> {
    if cfg.points.len() < 2 {
        return Err("flatten_spline requires at least 2 control points".into());
    }
    let w = hf.width;
    let h = hf.height;
    let world_m = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    // Prevent sub-pixel Nyquist aliasing on coarse grids (`sqrt(2)/2 ≈ 0.707` cell corner reach)
    let half_w = (cfg.width_m.max(2.0) * 0.5).max(cell_m * 0.80);
    let falloff = cfg.falloff_m.max(cell_m);
    let outer_r = half_w + falloff;
    let cut_slope = cfg.cut_slope.clamp(0.1, 4.0);
    let fill_slope = cfg.fill_slope.clamp(0.1, 4.0);
    let max_grade = cfg.max_grade.clamp(0.01, 2.0);

    // 1. Densify Catmull-Rom spline in world meters (spacing <= ~0.6 * cell_m)
    let pts = &cfg.points;
    let mut dense: Vec<[f32; 3]> = Vec::new(); // (x_m, y_m, z_m)
    let n_segs = pts.len() - 1;
    for seg in 0..n_segs {
        let p0 = if seg == 0 { pts[0] } else { pts[seg - 1] };
        let p1 = pts[seg];
        let p2 = pts[seg + 1];
        let p3 = if seg + 2 < pts.len() {
            pts[seg + 2]
        } else {
            pts[pts.len() - 1]
        };
        let chord_m =
            (((p2[0] - p1[0]) * world_m).hypot((p2[1] - p1[1]) * world_m)).max(cell_m);
        let steps = ((chord_m / (cell_m * 0.65)).ceil() as usize).clamp(8, 512);
        // Avoid Catmull-Rom overshoot across sharp switchback hairpins
        let sharp_corner = {
            let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
            let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
            let d3 = [p3[0] - p2[0], p3[1] - p2[1]];
            let l1 = d1[0].hypot(d1[1]);
            let l2 = d2[0].hypot(d2[1]).max(1e-6);
            let l3 = d3[0].hypot(d3[1]);
            let c1 = if l1 > 1e-6 {
                (d1[0] * d2[0] + d1[1] * d2[1]) / (l1 * l2)
            } else {
                1.0
            };
            let c2 = if l3 > 1e-6 {
                (d2[0] * d3[0] + d2[1] * d3[1]) / (l2 * l3)
            } else {
                1.0
            };
            c1 < 0.35 || c2 < 0.35
        };
        let start_k = if seg == 0 { 0 } else { 1 };
        for k in start_k..=steps {
            let t = k as f32 / steps as f32;
            let uv = if sharp_corner {
                [p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t]
            } else {
                catmull_rom(p0, p1, p2, p3, t)
            };
            let xm = uv[0].clamp(0.0, 1.0) * world_m;
            let ym = uv[1].clamp(0.0, 1.0) * world_m;
            let z = match cfg.elevation_m {
                Some(fixed_z) => fixed_z,
                None => {
                    let fx = (uv[0].clamp(0.0, 1.0)) * (w - 1) as f32;
                    let fy = (uv[1].clamp(0.0, 1.0)) * (h - 1) as f32;
                    hf.sample_height_and_grad(fx, fy).0
                }
            };
            dense.push([xm, ym, z]);
        }
    }

    // 2. Smooth longitudinal elevation profile & enforce max_grade if auto-following terrain
    if cfg.elevation_m.is_none() && dense.len() >= 3 {
        let mut z_prof: Vec<f32> = dense.iter().map(|p| p[2]).collect();
        let mut tmp = z_prof.clone();
        // Low-pass smoothing passes to remove local terrain bumps along road profile
        for _ in 0..12 {
            for i in 1..z_prof.len() - 1 {
                tmp[i] = 0.25 * z_prof[i - 1] + 0.5 * z_prof[i] + 0.25 * z_prof[i + 1];
            }
            z_prof.copy_from_slice(&tmp);
        }
        // Exact bidirectional Gauss-Seidel max_grade enforcement (converges globally in O(N))
        let seg_lens: Vec<f32> = dense
            .windows(2)
            .map(|ab| (ab[1][0] - ab[0][0]).hypot(ab[1][1] - ab[0][1]).max(1e-3))
            .collect();
        for _ in 0..32 {
            let mut changed = false;
            // Forward pass: clamp rise/drop from i -> i+1
            for (i, &seg_len) in seg_lens.iter().enumerate() {
                let max_dz = seg_len * max_grade;
                let dz = z_prof[i + 1] - z_prof[i];
                if dz.abs() > max_dz + 1e-5 {
                    let excess = (dz.abs() - max_dz) * 0.5 * dz.signum();
                    z_prof[i] += excess;
                    z_prof[i + 1] -= excess;
                    changed = true;
                }
            }
            // Backward pass: propagate smoothly back from i+1 -> i
            for (i, &seg_len) in seg_lens.iter().enumerate().rev() {
                let max_dz = seg_len * max_grade;
                let dz = z_prof[i + 1] - z_prof[i];
                if dz.abs() > max_dz + 1e-5 {
                    let excess = (dz.abs() - max_dz) * 0.5 * dz.signum();
                    z_prof[i] += excess;
                    z_prof[i + 1] -= excess;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Final strict forward clamp guarantees every segment satisfies |dz|/ds <= max_grade
        for (i, &seg_len) in seg_lens.iter().enumerate() {
            let max_dz = seg_len * max_grade;
            let dz = z_prof[i + 1] - z_prof[i];
            if dz > max_dz {
                z_prof[i + 1] = z_prof[i] + max_dz;
            } else if dz < -max_dz {
                z_prof[i + 1] = z_prof[i] - max_dz;
            }
        }
        for (pt, &z) in dense.iter_mut().zip(z_prof.iter()) {
            pt[2] = z;
        }
    }

    // 3. Precompute spline bounding box for fast rejection
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &dense {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let bb_min_x = min_x - outer_r;
    let bb_max_x = max_x + outer_r;
    let bb_min_y = min_y - outer_r;
    let bb_max_y = max_y + outer_r;

    // 4. Compute target elevations in parallel across rows, then commit cleanly to bedrock/sediment
    let orig_heights = hf.combined_heights();
    let mut new_heights = orig_heights.clone();
    let segs = &dense;
    let inv_wm1 = world_m / (w - 1).max(1) as f32;
    let inv_hm1 = world_m / (h - 1).max(1) as f32;

    par_for_each_row_mut(&mut new_heights, w, |y, row| {
        let wy = y as f32 * inv_hm1;
        if wy < bb_min_y || wy > bb_max_y {
            return;
        }
        for (x, dst_h) in row.iter_mut().enumerate() {
            let wx = x as f32 * inv_wm1;
            if wx < bb_min_x || wx > bb_max_x {
                continue;
            }
            // Closest point projection across polyline segments
            let mut best_d2 = outer_r * outer_r;
            let mut best_z = 0.0f32;
            let mut hit = false;
            for ab in segs.windows(2) {
                let ax = ab[0][0];
                let ay = ab[0][1];
                let az = ab[0][2];
                let dx = ab[1][0] - ax;
                let dy = ab[1][1] - ay;
                let len2 = dx * dx + dy * dy;
                let t = if len2 > 1e-8 {
                    (((wx - ax) * dx + (wy - ay) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = ax + dx * t;
                let py = ay + dy * t;
                let d2 = (wx - px) * (wx - px) + (wy - py) * (wy - py);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_z = az + (ab[1][2] - az) * t;
                    hit = true;
                }
            }
            if !hit {
                continue;
            }
            let d = best_d2.sqrt();
            let cur = *dst_h;
            *dst_h = grade_elevation(cur, best_z, d, half_w, falloff, cut_slope, fill_slope);
        }
    });

    commit_graded_heights(hf, &orig_heights, &new_heights);
    Ok(dense)
}

/// Configuration for stamping a flat architectural / village / arena plateau pad.
#[derive(Debug, Clone, Copy)]
pub struct PlateauConfig {
    /// Center X in normalized `[0, 1]` UV coordinates.
    pub cx: f32,
    /// Center Y in normalized `[0, 1]` UV coordinates.
    pub cy: f32,
    /// Flat core radius in meters (`>= 2.0`).
    pub radius_m: f32,
    /// Transition embankment / cut-bank width outside the flat core in meters (`>= 2.0`).
    pub falloff_m: f32,
    /// Optional fixed pad elevation in meters; when `None`, uses mean local elevation inside the core.
    pub elevation_m: Option<f32>,
    /// Rock cut-bank slope ratio (`rise / run`, default `0.90`).
    pub cut_slope: f32,
    /// Compacted fill embankment slope ratio (`rise / run`, default `0.55`).
    pub fill_slope: f32,
    /// Optional organic perimeter irregularity in `[0.0, 0.35]` (`0.0` = exact circular pad).
    pub irregularity: f32,
    pub seed: u32,
}

impl Default for PlateauConfig {
    fn default() -> Self {
        Self {
            cx: 0.5,
            cy: 0.5,
            radius_m: 160.0,
            falloff_m: 120.0,
            elevation_m: None,
            cut_slope: 0.90,
            fill_slope: 0.55,
            irregularity: 0.0,
            seed: 777,
        }
    }
}

/// Stamps a flat open-world plateau / outpost / arena pad into `hf` with quintic Hermite
/// cut/fill embankment transitions.
pub fn apply_stamp_plateau(hf: &mut HeightField, cfg: &PlateauConfig) {
    let w = hf.width;
    let h = hf.height;
    let world_m = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let radius = cfg.radius_m.max(cell_m);
    let falloff = cfg.falloff_m.max(cell_m);
    let cut_slope = cfg.cut_slope.clamp(0.1, 4.0);
    let fill_slope = cfg.fill_slope.clamp(0.1, 4.0);
    let irreg = cfg.irregularity.clamp(0.0, 0.35);

    let cx_m = cfg.cx.clamp(0.0, 1.0) * world_m;
    let cy_m = cfg.cy.clamp(0.0, 1.0) * world_m;
    let inv_wm1 = world_m / (w - 1).max(1) as f32;
    let inv_hm1 = world_m / (h - 1).max(1) as f32;

    let orig_heights = hf.combined_heights();
    let target_z = match cfg.elevation_m {
        Some(z) => z,
        None => {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for y in 0..h {
                let wy = y as f32 * inv_hm1;
                let dy = wy - cy_m;
                if dy.abs() > radius {
                    continue;
                }
                for x in 0..w {
                    let wx = x as f32 * inv_wm1;
                    let dx = wx - cx_m;
                    if dx * dx + dy * dy <= radius * radius {
                        sum += orig_heights[y * w + x] as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                (sum / cnt as f64) as f32
            } else {
                hf.sample_height_and_grad(cfg.cx * (w - 1) as f32, cfg.cy * (h - 1) as f32)
                    .0
            }
        }
    };

    let noise_p = FractalParams {
        freq: 3.5,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        seed: cfg.seed,
        tileable: hf.scale.tileable,
    };

    let outer_bound = radius * (1.0 + irreg) + falloff;
    let mut new_heights = orig_heights.clone();

    par_for_each_row_mut(&mut new_heights, w, |y, row| {
        let wy = y as f32 * inv_hm1;
        let dy = wy - cy_m;
        if dy.abs() > outer_bound {
            return;
        }
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, dst_h) in row.iter_mut().enumerate() {
            let wx = x as f32 * inv_wm1;
            let dx = wx - cx_m;
            let raw_d = dx.hypot(dy);
            if raw_d > outer_bound {
                continue;
            }
            let eff_radius = if irreg > 1e-4 {
                let u = x as f32 / (w - 1).max(1) as f32;
                radius * (1.0 + irreg * fbm(u, v, noise_p))
            } else {
                radius
            };
            if raw_d >= eff_radius + falloff {
                continue;
            }
            *dst_h = grade_elevation(
                *dst_h,
                target_z,
                raw_d,
                eff_radius,
                falloff,
                cut_slope,
                fill_slope,
            );
        }
    });

    commit_graded_heights(hf, &orig_heights, &new_heights);
}

#[inline]
fn grade_elevation(
    cur: f32,
    target_z: f32,
    dist: f32,
    core_radius: f32,
    falloff: f32,
    cut_slope: f32,
    fill_slope: f32,
) -> f32 {
    if dist <= core_radius {
        return target_z;
    }
    let d_bank = dist - core_radius;
    if d_bank >= falloff {
        return cur;
    }
    let t = smootherstep(d_bank / falloff);
    // Preserve physical cut-bank & fill-embankment slopes inside the transition collar
    let shaped = if cur > target_z {
        // Cutting into higher hillside: cap at cut_slope envelope from shoulder
        let cut_env = target_z + d_bank * cut_slope;
        cur.min(cut_env)
    } else {
        // Filling across lower valley: support from fill_slope embankment
        let fill_env = target_z - d_bank * fill_slope;
        cur.max(fill_env)
    };
    shaped * (1.0 - t) + cur * t
}

fn commit_graded_heights(hf: &mut HeightField, orig: &[f32], updated: &[f32]) {
    for (((&o, &u), sv), bv) in orig
        .iter()
        .zip(updated)
        .zip(&mut hf.sediment)
        .zip(&mut hf.bedrock)
    {
        let delta = u - o;
        if delta.abs() <= 1e-6 {
            continue;
        }
        if delta < 0.0 {
            let cut = -delta;
            let from_sed = cut.min(*sv);
            *sv -= from_sed;
            *bv -= cut - from_sed;
        } else {
            *bv += delta;
        }
    }
}

/// Footprint geometry for civil-engineering site grading (`grade_pad`).
#[derive(Debug, Clone, Copy)]
pub enum PadShape {
    /// Circular site pad of given radius in meters.
    Circle { radius_m: f32 },
    /// Oriented rectangular site pad (`width_m × length_m`, rotated by `angle_deg` degrees).
    Rect {
        width_m: f32,
        length_m: f32,
        angle_deg: f32,
    },
}

/// Target elevation policy for civil site grading (`grade_pad`).
#[derive(Debug, Clone, Copy)]
pub enum PadElevation {
    /// Automatically bisect zero-net-earthwork balanced elevation where `cut_m3 == fill_m3`.
    Balanced,
    /// Fixed engineering datum elevation in meters.
    Fixed(f32),
}

/// Configuration for civil-engineering / open-world site grading with cut/fill daylight slopes (`grade_pad`).
#[derive(Debug, Clone, Copy)]
pub struct GradePadConfig {
    /// Pad center X: `[0.0, 1.0]` = normalized UV, `> 1.0` = physical meters.
    pub x: f32,
    /// Pad center Y: `[0.0, 1.0]` = normalized UV, `> 1.0` = physical meters.
    pub y: f32,
    /// Circular or oriented rectangular footprint.
    pub shape: PadShape,
    /// Target datum elevation (`Balanced` auto-solves zero net earthwork).
    pub elevation: PadElevation,
    /// Civil cut-slope horizontal-to-vertical ratio (`H:V`, e.g. `1.5` = `1:1.5` cut into hillside).
    pub cut_slope_hv: f32,
    /// Civil fill-slope horizontal-to-vertical ratio (`H:V`, e.g. `2.0` = `1:2.0` fill across valley).
    pub fill_slope_hv: f32,
    /// Smooth daylight rounding collar in meters (default `15.0`).
    pub blend_m: f32,
}

impl Default for GradePadConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            shape: PadShape::Circle { radius_m: 150.0 },
            elevation: PadElevation::Balanced,
            cut_slope_hv: 1.5,
            fill_slope_hv: 2.0,
            blend_m: 15.0,
        }
    }
}

/// Earthwork volume & grading telemetry returned by [`apply_grade_pad`].
#[derive(Debug, Clone, Copy)]
pub struct GradePadResult {
    pub center_m: [f32; 2],
    pub elevation_m: f32,
    pub balanced: bool,
    pub cut_m3: f64,
    pub fill_m3: f64,
    pub net_m3: f64,
    pub graded_cells: usize,
}

#[inline]
fn pad_signed_distance_m(wx: f32, wy: f32, cx_m: f32, cy_m: f32, shape: PadShape) -> f32 {
    let dx = wx - cx_m;
    let dy = wy - cy_m;
    match shape {
        PadShape::Circle { radius_m } => dx.hypot(dy) - radius_m.max(2.0),
        PadShape::Rect {
            width_m,
            length_m,
            angle_deg,
        } => {
            let (sin_a, cos_a) = (-angle_deg.to_radians()).sin_cos();
            let lx = dx * cos_a - dy * sin_a;
            let ly = dx * sin_a + dy * cos_a;
            let qx = lx.abs() - 0.5 * width_m.max(2.0);
            let qy = ly.abs() - 0.5 * length_m.max(2.0);
            qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0)
        }
    }
}

#[inline]
fn civil_daylight_height(
    cur: f32,
    pad_z: f32,
    sd_m: f32,
    inv_cut: f32,
    inv_fill: f32,
    blend_m: f32,
) -> f32 {
    if sd_m <= 0.0 {
        return pad_z;
    }
    if cur > pad_z {
        // Hillside cut: plane rises at `1 : cut_slope_hv` (`inv_cut = 1 / cut_slope_hv`)
        let cut_env = pad_z + sd_m * inv_cut;
        let k = (blend_m * inv_cut * 0.25).min((cut_env - pad_z) * 0.45);
        if k > 1e-4 {
            // Smooth-min daylight fillet: strictly in [pad_z, min(cur, cut_env)] and never steeper than inv_cut
            let h = (0.5 + 0.5 * (cut_env - cur) / k).clamp(0.0, 1.0);
            let sm = cut_env * (1.0 - h) + cur * h - k * h * (1.0 - h);
            sm.clamp(pad_z, cur.min(cut_env))
        } else {
            cur.min(cut_env)
        }
    } else if cur < pad_z {
        // Valley fill: embankment descends at `1 : fill_slope_hv` (`inv_fill = 1 / fill_slope_hv`)
        let fill_env = pad_z - sd_m * inv_fill;
        let k = (blend_m * inv_fill * 0.25).min((pad_z - fill_env) * 0.45);
        if k > 1e-4 {
            // Smooth-max toe fillet: strictly in [max(cur, fill_env), pad_z] and never steeper than inv_fill
            let h = (0.5 + 0.5 * (cur - fill_env) / k).clamp(0.0, 1.0);
            let sm = fill_env * (1.0 - h) + cur * h + k * h * (1.0 - h);
            sm.clamp(cur.max(fill_env), pad_z)
        } else {
            cur.max(fill_env)
        }
    } else {
        cur
    }
}

/// Grades a circular or oriented rectangular civil-engineering pad onto `hf` with strict
/// `1:cut_slope` excavation slopes and `1:fill_slope` embankment slopes.
/// When `cfg.elevation == PadElevation::Balanced`, bisects the exact zero-net-earthwork datum
/// (`cut_m3 == fill_m3`) before committing graded heights.
pub fn apply_grade_pad(hf: &mut HeightField, cfg: &GradePadConfig) -> Result<GradePadResult, String> {
    let w = hf.width;
    let h = hf.height;
    if w < 2 || h < 2 {
        return Err("heightfield too small for grade_pad".into());
    }
    if !cfg.cut_slope_hv.is_finite()
        || cfg.cut_slope_hv <= 0.05
        || !cfg.fill_slope_hv.is_finite()
        || cfg.fill_slope_hv <= 0.05
    {
        return Err("grade_pad `cut_slope` and `fill_slope` must be finite and > 0.05".into());
    }

    let world_m = hf.scale.world_size_m.max(1.0);
    let resolve_coord = |c: f32| -> f32 {
        if (0.0..=1.0).contains(&c) {
            c * world_m
        } else {
            c.clamp(0.0, world_m)
        }
    };
    let cx_m = resolve_coord(cfg.x);
    let cy_m = resolve_coord(cfg.y);
    let inv_cut = 1.0 / cfg.cut_slope_hv.clamp(0.1, 20.0);
    let inv_fill = 1.0 / cfg.fill_slope_hv.clamp(0.1, 20.0);
    let blend_m = cfg.blend_m.clamp(0.0, world_m * 0.25);

    let orig_heights = hf.combined_heights();
    let dx = (world_m as f64) / (w - 1) as f64;
    let dy = (world_m as f64) / (h - 1) as f64;
    let cell_area_m2 = dx * dy;
    let inv_wm1 = world_m / (w - 1) as f32;
    let inv_hm1 = world_m / (h - 1) as f32;

    // Precompute signed distance to pad boundary and trapezoidal cell weights once
    let n = w * h;
    let mut sds = vec![0.0f32; n];
    let mut min_pad_h = f32::INFINITY;
    let mut max_pad_h = f32::NEG_INFINITY;
    let mut any_in_pad = false;
    for y in 0..h {
        let wy = y as f32 * inv_hm1;
        let row_off = y * w;
        for x in 0..w {
            let wx = x as f32 * inv_wm1;
            let i = row_off + x;
            let sd = pad_signed_distance_m(wx, wy, cx_m, cy_m, cfg.shape);
            sds[i] = sd;
            if sd <= 0.0 {
                any_in_pad = true;
                let z = orig_heights[i];
                if z < min_pad_h {
                    min_pad_h = z;
                }
                if z > max_pad_h {
                    max_pad_h = z;
                }
            }
        }
    }

    let eval_earthwork = |pad_z: f32| -> (f64, f64) {
        let mut cut = 0.0f64;
        let mut fill = 0.0f64;
        for y in 0..h {
            let wy_t = if y == 0 || y + 1 == h { 0.5 } else { 1.0 };
            let row_off = y * w;
            for x in 0..w {
                let wx_t = if x == 0 || x + 1 == w { 0.5 } else { 1.0 };
                let i = row_off + x;
                let cur = orig_heights[i];
                let nh = civil_daylight_height(cur, pad_z, sds[i], inv_cut, inv_fill, blend_m);
                let dz = (nh - cur) as f64;
                let vol = dz.abs() * cell_area_m2 * wx_t * wy_t;
                if dz > 0.0 {
                    fill += vol;
                } else if dz < 0.0 {
                    cut += vol;
                }
            }
        }
        (cut, fill)
    };

    let (target_z, balanced) = match cfg.elevation {
        PadElevation::Fixed(z) => {
            if !z.is_finite() {
                return Err("grade_pad fixed `elev` must be finite".into());
            }
            (z, false)
        }
        PadElevation::Balanced => {
            let (mut lo, mut hi) = if any_in_pad {
                (min_pad_h, max_pad_h)
            } else {
                hf.elevation_range()
            };
            if (hi - lo).abs() > 1e-5 {
                // Monotonic bisection: `fill(z) - cut(z)` is strictly increasing in `z`
                for _ in 0..32 {
                    let mid = 0.5 * (lo + hi);
                    let (c, f) = eval_earthwork(mid);
                    if f < c {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            (0.5 * (lo + hi), true)
        }
    };

    let mut new_heights = orig_heights.clone();
    let mut cut_m3 = 0.0f64;
    let mut fill_m3 = 0.0f64;
    let mut graded_cells = 0usize;

    for y in 0..h {
        let wy_t = if y == 0 || y + 1 == h { 0.5 } else { 1.0 };
        let row_off = y * w;
        for x in 0..w {
            let wx_t = if x == 0 || x + 1 == w { 0.5 } else { 1.0 };
            let i = row_off + x;
            let cur = orig_heights[i];
            let nh = civil_daylight_height(cur, target_z, sds[i], inv_cut, inv_fill, blend_m);
            new_heights[i] = nh;
            let dz = (nh - cur) as f64;
            if dz.abs() > 1e-5 {
                graded_cells += 1;
                let vol = dz.abs() * cell_area_m2 * wx_t * wy_t;
                if dz > 0.0 {
                    fill_m3 += vol;
                } else {
                    cut_m3 += vol;
                }
            }
        }
    }

    commit_graded_heights(hf, &orig_heights, &new_heights);

    Ok(GradePadResult {
        center_m: [cx_m, cy_m],
        elevation_m: target_z,
        balanced,
        cut_m3,
        fill_m3,
        net_m3: fill_m3 - cut_m3,
        graded_cells,
    })
}

/// Excavation / embankment mode for trapezoidal vector corridor grading (`carve_corridor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorridorMode {
    /// Excavate a trapezoidal channel / canal / road cut below terrain (`depth_m`).
    Carve,
    /// Build a trapezoidal levee / dike / embankment crest above terrain (`depth_m`).
    Raise,
    /// Grade a smooth flat roadbed following smoothed centerline elevation with `1:bank_slope` daylight slopes.
    Flatten,
}

impl CorridorMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "carve" | "cut" | "canal" | "channel" | "river" => Some(Self::Carve),
            "raise" | "fill" | "levee" | "berm" | "embankment" => Some(Self::Raise),
            "flatten" | "grade" | "road" => Some(Self::Flatten),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Carve => "carve",
            Self::Raise => "raise",
            Self::Flatten => "flatten",
        }
    }
}

/// Configuration for trapezoidal vector corridor excavation / embankment (`carve_corridor`).
#[derive(Debug, Clone)]
pub struct CorridorConfig {
    /// Centerline polyline vertices (normalized `[0, 1]` UV if all coords are in `[0, 1]`, else physical meters).
    pub points: Vec<[f32; 2]>,
    /// Flat channel bed / levee crest width $W$ in meters (`> 0`, default `40.0`).
    pub width_m: f32,
    /// Excavation depth or embankment height $D$ in meters (`>= 0`, default `12.0`).
    pub depth_m: f32,
    /// Bank slope horizontal-to-vertical ratio $s$ (`1:s`, e.g. `1.5` = `1.5m` run per `1m` rise).
    pub bank_slope_hv: f32,
    /// Corridor grading mode (`Carve`, `Raise`, or `Flatten`).
    pub mode: CorridorMode,
}

impl Default for CorridorConfig {
    fn default() -> Self {
        Self {
            points: vec![[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]],
            width_m: 40.0,
            depth_m: 12.0,
            bank_slope_hv: 1.5,
            mode: CorridorMode::Carve,
        }
    }
}

/// Earthwork volume & geometric summary returned by [`apply_carve_corridor`].
#[derive(Debug, Clone, Copy)]
pub struct CorridorResult {
    pub mode: CorridorMode,
    pub length_m: f64,
    pub cut_m3: f64,
    pub fill_m3: f64,
    pub net_m3: f64,
    pub modified_cells: usize,
}

/// Executes trapezoidal cross-section corridor excavation (`Carve`), embankment construction
/// (`Raise`), or smooth centerline flattening (`Flatten`) along `cfg.points`, returning exact
/// 2D trapezoidal earthwork volumes (`cut_m3`, `fill_m3`, `length_m`).
pub fn apply_carve_corridor(
    hf: &mut HeightField,
    cfg: &CorridorConfig,
) -> Result<CorridorResult, String> {
    if cfg.points.len() < 2 {
        return Err("carve_corridor requires at least 2 centerline points".into());
    }
    if !cfg.width_m.is_finite() || cfg.width_m <= 0.0 {
        return Err("carve_corridor `width` must be finite and > 0".into());
    }
    if !cfg.depth_m.is_finite() || cfg.depth_m < 0.0 {
        return Err("carve_corridor `depth` must be finite and >= 0".into());
    }
    if !cfg.bank_slope_hv.is_finite() || cfg.bank_slope_hv <= 0.05 {
        return Err("carve_corridor `bank_slope` must be finite and > 0.05".into());
    }

    let w = hf.width;
    let h = hf.height;
    if w < 2 || h < 2 {
        return Err("heightfield too small for carve_corridor".into());
    }
    let world_m = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);

    // Detect UV [0..1] vs physical meter coordinates
    let is_uv = cfg
        .points
        .iter()
        .all(|&[x, y]| x.is_finite() && y.is_finite() && (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y));
    let mut pts_m: Vec<[f32; 2]> = Vec::with_capacity(cfg.points.len());
    for &[x, y] in &cfg.points {
        if !x.is_finite() || !y.is_finite() {
            return Err("carve_corridor contains non-finite coordinate".into());
        }
        if is_uv {
            pts_m.push([x * world_m, y * world_m]);
        } else {
            pts_m.push([x.clamp(0.0, world_m), y.clamp(0.0, world_m)]);
        }
    }

    // Densify centerline stations to sample smooth terrain elevation along the corridor
    let mut dense: Vec<[f32; 3]> = Vec::new();
    let mut total_len_m = 0.0f64;
    for (seg_idx, ab) in pts_m.windows(2).enumerate() {
        let seg_len = (ab[1][0] - ab[0][0]).hypot(ab[1][1] - ab[0][1]);
        if seg_len < 1e-4 {
            continue;
        }
        total_len_m += seg_len as f64;
        let steps = ((seg_len / (cell_m * 0.75)).ceil() as usize).clamp(4, 512);
        let k0 = usize::from(seg_idx > 0);
        for k in k0..=steps {
            let t = k as f32 / steps as f32;
            let xm = ab[0][0] + (ab[1][0] - ab[0][0]) * t;
            let ym = ab[0][1] + (ab[1][1] - ab[0][1]) * t;
            let fx = (xm / world_m).clamp(0.0, 1.0) * (w - 1) as f32;
            let fy = (ym / world_m).clamp(0.0, 1.0) * (h - 1) as f32;
            let z = hf.sample_height_and_grad(fx, fy).0;
            dense.push([xm, ym, z]);
        }
    }
    if dense.len() < 2 {
        return Err("carve_corridor centerline has zero length".into());
    }

    // For Flatten mode, gently smooth longitudinal station elevation
    if cfg.mode == CorridorMode::Flatten {
        let m = dense.len();
        let mut zs: Vec<f32> = dense.iter().map(|p| p[2]).collect();
        let mut tmp = zs.clone();
        for _ in 0..8 {
            for k in 1..m - 1 {
                tmp[k] = 0.25 * zs[k - 1] + 0.5 * zs[k] + 0.25 * zs[k + 1];
            }
            zs.copy_from_slice(&tmp);
        }
        for (p, &z) in dense.iter_mut().zip(zs.iter()) {
            p[2] = z;
        }
    }

    let half_w = 0.5 * cfg.width_m;
    let depth = cfg.depth_m;
    let bank_s = cfg.bank_slope_hv.clamp(0.1, 20.0);
    let inv_bank = 1.0 / bank_s;
    let max_reach = half_w + bank_s * depth.max(40.0) + cell_m * 2.0;

    let orig_heights = hf.combined_heights();
    let mut new_heights = orig_heights.clone();
    let inv_wm1 = world_m / (w - 1) as f32;
    let inv_hm1 = world_m / (h - 1) as f32;
    let last_seg = dense.len() - 2;
    let segs = &dense;
    let mode = cfg.mode;

    // Bounding box of polyline + max reach for fast culling
    let mut bb_x0 = f32::INFINITY;
    let mut bb_x1 = f32::NEG_INFINITY;
    let mut bb_y0 = f32::INFINITY;
    let mut bb_y1 = f32::NEG_INFINITY;
    for p in segs {
        bb_x0 = bb_x0.min(p[0] - max_reach);
        bb_x1 = bb_x1.max(p[0] + max_reach);
        bb_y0 = bb_y0.min(p[1] - max_reach);
        bb_y1 = bb_y1.max(p[1] + max_reach);
    }

    par_for_each_row_mut(&mut new_heights, w, |y, row| {
        let wy = y as f32 * inv_hm1;
        if wy < bb_y0 || wy > bb_y1 {
            return;
        }
        for (x, dst_h) in row.iter_mut().enumerate() {
            let wx = x as f32 * inv_wm1;
            if wx < bb_x0 || wx > bb_x1 {
                continue;
            }
            let mut best_d2 = max_reach * max_reach;
            let mut best_z = 0.0f32;
            let mut best_si = 0usize;
            let mut best_u = 0.0f32;
            let mut hit = false;

            for (si, ab) in segs.windows(2).enumerate() {
                let ax = ab[0][0];
                let ay = ab[0][1];
                let dx = ab[1][0] - ax;
                let dy = ab[1][1] - ay;
                let len2 = dx * dx + dy * dy;
                if len2 <= 1e-8 {
                    continue;
                }
                let u = ((wx - ax) * dx + (wy - ay) * dy) / len2;
                let t = u.clamp(0.0, 1.0);
                let px = ax + dx * t;
                let py = ay + dy * t;
                let d2 = (wx - px) * (wx - px) + (wy - py) * (wy - py);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_z = ab[0][2] + (ab[1][2] - ab[0][2]) * t;
                    best_si = si;
                    best_u = u;
                    hit = true;
                }
            }

            // Perpendicular square end-stations at corridor start/end portals (no endcap bulge)
            if !hit || (best_si == 0 && best_u < -1e-4) || (best_si == last_seg && best_u > 1.0 + 1e-4) {
                continue;
            }
            let d = best_d2.sqrt();
            let cur = *dst_h;
            let bank_d = (d - half_w).max(0.0);
            *dst_h = match mode {
                CorridorMode::Carve => {
                    let bed = best_z - depth;
                    let env = bed + bank_d * inv_bank;
                    cur.min(env)
                }
                CorridorMode::Raise => {
                    let crest = best_z + depth;
                    let env = crest - bank_d * inv_bank;
                    cur.max(env)
                }
                CorridorMode::Flatten => {
                    if d <= half_w {
                        best_z
                    } else if cur > best_z {
                        cur.min(best_z + bank_d * inv_bank)
                    } else {
                        cur.max(best_z - bank_d * inv_bank)
                    }
                }
            };
        }
    });

    // Compute exact 2D trapezoidal earthwork volumes and commit heights
    let dx = (world_m as f64) / (w - 1) as f64;
    let dy = (world_m as f64) / (h - 1) as f64;
    let cell_area_m2 = dx * dy;
    let mut cut_m3 = 0.0f64;
    let mut fill_m3 = 0.0f64;
    let mut modified_cells = 0usize;

    for y in 0..h {
        let wy_t = if y == 0 || y + 1 == h { 0.5 } else { 1.0 };
        let row_off = y * w;
        for x in 0..w {
            let wx_t = if x == 0 || x + 1 == w { 0.5 } else { 1.0 };
            let i = row_off + x;
            let dz = (new_heights[i] - orig_heights[i]) as f64;
            if dz.abs() > 1e-5 {
                modified_cells += 1;
                let vol = dz.abs() * cell_area_m2 * wx_t * wy_t;
                if dz > 0.0 {
                    fill_m3 += vol;
                } else {
                    cut_m3 += vol;
                }
            }
        }
    }

    commit_graded_heights(hf, &orig_heights, &new_heights);

    Ok(CorridorResult {
        mode,
        length_m: total_len_m,
        cut_m3,
        fill_m3,
        net_m3: fill_m3 - cut_m3,
        modified_cells,
    })
}

/// Loads one or more `LineString`/`MultiLineString`/`Polygon` features from a GeoJSON file
/// and applies [`apply_carve_corridor`] to each centerline, aggregating total volumes and length.
pub fn apply_carve_corridor_geojson(
    hf: &mut HeightField,
    path: &std::path::Path,
    width_m: f32,
    depth_m: f32,
    bank_slope_hv: f32,
    mode: CorridorMode,
) -> Result<CorridorResult, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read corridor GeoJSON `{}`: {e}", path.display()))?;
    let parsed = crate::io::geojson::parse_geojson(&text)?;
    let all_lines: Vec<&Vec<[f64; 2]>> = parsed
        .lines
        .iter()
        .chain(parsed.polygons.iter())
        .filter(|l| l.len() >= 2)
        .collect();
    if all_lines.is_empty() {
        return Err("corridor GeoJSON contains no LineString or Polygon with >= 2 vertices".into());
    }

    // Auto-project lon/lat or metric coordinates cleanly onto [0, world_size_m]
    let world_m = hf.scale.world_size_m as f64;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for line in &all_lines {
        for &[x, y] in *line {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    let is_uv = min_x >= 0.0 && max_x <= 1.0 && min_y >= 0.0 && max_y <= 1.0;
    let is_metric = !is_uv && min_x >= 0.0 && max_x <= world_m * 1.05 && min_y >= 0.0 && max_y <= world_m * 1.05;

    let mut agg = CorridorResult {
        mode,
        length_m: 0.0,
        cut_m3: 0.0,
        fill_m3: 0.0,
        net_m3: 0.0,
        modified_cells: 0,
    };
    for line in all_lines {
        let pts: Vec<[f32; 2]> = if is_uv || is_metric {
            line.iter().map(|&[x, y]| [x as f32, y as f32]).collect()
        } else {
            let span = (max_x - min_x).max(max_y - min_y).max(1e-6);
            line.iter()
                .map(|&[x, y]| {
                    let u = 0.08 + 0.84 * ((x - min_x) / span);
                    let v = 0.08 + 0.84 * ((y - min_y) / span);
                    [u as f32, v as f32]
                })
                .collect()
        };
        let r = apply_carve_corridor(
            hf,
            &CorridorConfig {
                points: pts,
                width_m,
                depth_m,
                bank_slope_hv,
                mode,
            },
        )?;
        agg.length_m += r.length_m;
        agg.cut_m3 += r.cut_m3;
        agg.fill_m3 += r.fill_m3;
        agg.net_m3 += r.net_m3;
        agg.modified_cells += r.modified_cells;
    }
    Ok(agg)
}

/// Configuration for least-cost 8-neighbor A* switchback terrain road pathfinding (`auto_road`).
#[derive(Debug, Clone, Copy)]
pub struct AutoRoadConfig {
    /// Starting endpoint in normalized `[0, 1] × [0, 1]` UV coordinates.
    pub from: [f32; 2],
    /// Destination endpoint in normalized `[0, 1] × [0, 1]` UV coordinates.
    pub to: [f32; 2],
    /// Target maximum longitudinal road grade (`dh / ds`, e.g. `0.12` = 12% grade).
    pub max_grade: f32,
    /// Flat roadbed width in meters.
    pub width_m: f32,
    /// Cut/fill embankment transition width in meters.
    pub falloff_m: f32,
    /// Rock cut-bank slope ratio (`rise / run`).
    pub cut_slope: f32,
    /// Fill embankment slope ratio (`rise / run`).
    pub fill_slope: f32,
}

impl Default for AutoRoadConfig {
    fn default() -> Self {
        Self {
            from: [0.15, 0.20],
            to: [0.85, 0.80],
            max_grade: 0.12,
            width_m: 14.0,
            falloff_m: 18.0,
            cut_slope: 0.85,
            fill_slope: 0.55,
        }
    }
}

/// Result of routing & grading a least-cost switchback road across terrain.
#[derive(Debug, Clone)]
pub struct RoutedRoad {
    /// Smoothed road control points in normalized `[0, 1]` UV coordinates.
    pub points_uv: Vec<[f32; 2]>,
    /// Densely sampled graded centerline coordinates `[x_m, y_m, elevation_m]` in meters.
    pub points_m: Vec<[f32; 3]>,
    /// Total 2D path length in meters.
    pub length_m: f32,
    /// Measured maximum longitudinal grade (`|dh| / ds`) along the graded centerline.
    pub max_grade: f32,
    /// Graded roadbed width in meters.
    pub width_m: f32,
}

#[derive(Copy, Clone)]
struct AStarNode {
    f_cost: f32,
    g_cost: f32,
    idx: usize,
}

impl PartialEq for AStarNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_cost.to_bits() == other.f_cost.to_bits() && self.idx == other.idx
    }
}
impl Eq for AStarNode {}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_cost
            .total_cmp(&self.f_cost)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn rdp_simplify_uv(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;

    let mut max_d = 0.0f32;
    let mut split_idx = 0usize;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = if len2 > 1e-12 {
            let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
            let px = a[0] + dx * t;
            let py = a[1] + dy * t;
            (p[0] - px).hypot(p[1] - py)
        } else {
            (p[0] - a[0]).hypot(p[1] - a[1])
        };
        if d > max_d {
            max_d = d;
            split_idx = i;
        }
    }

    if max_d > eps && split_idx > 0 && split_idx + 1 < pts.len() {
        let mut left = rdp_simplify_uv(&pts[..=split_idx], eps);
        let right = rdp_simplify_uv(&pts[split_idx..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

fn smooth_road_uv<F>(pts: &[[f32; 2]], turn_pad_uv: f32, is_wet: F) -> Vec<[f32; 2]>
where
    F: Fn([f32; 2]) -> bool,
{
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    // Smooth gentle bends while shaping sharp switchback hairpins into real-world
    // contoured hairpin landings, never cutting corners into lakes/oceans.
    let mut cur = pts.to_vec();
    let mut next = Vec::with_capacity(cur.len() * 3);
    next.push(cur[0]);
    for i in 1..cur.len() - 1 {
        let p0 = cur[i - 1];
        let p1 = cur[i];
        let p2 = cur[i + 1];
        let v1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let v2 = [p2[0] - p1[0], p2[1] - p1[1]];
        let l1 = v1[0].hypot(v1[1]).max(1e-6);
        let l2 = v2[0].hypot(v2[1]).max(1e-6);
        let u1 = [v1[0] / l1, v1[1] / l1];
        let u2 = [v2[0] / l2, v2[1] / l2];
        let cos_turn = u1[0] * u2[0] + u1[1] * u2[1];
        if cos_turn > 0.25 {
            let qa = [0.80 * p1[0] + 0.20 * p0[0], 0.80 * p1[1] + 0.20 * p0[1]];
            let qb = [0.80 * p1[0] + 0.20 * p2[0], 0.80 * p1[1] + 0.20 * p2[1]];
            if is_wet(qa) || is_wet(qb) {
                next.push(p1);
            } else {
                next.push(qa);
                next.push(qb);
            }
        } else {
            // Outward contour bisector widens the hairpin turn instead of cutting straight uphill
            let bx = u1[0] - u2[0];
            let by = u1[1] - u2[1];
            let bl = bx.hypot(by).max(1e-6);
            let out_p = [
                (p1[0] + (bx / bl) * turn_pad_uv).clamp(0.01, 0.99),
                (p1[1] + (by / bl) * turn_pad_uv).clamp(0.01, 0.99),
            ];
            next.push(if is_wet(out_p) { p1 } else { out_p });
        }
    }
    next.push(cur[cur.len() - 1]);
    cur = next;

    // Decimate if very long while preserving endpoints
    if cur.len() > 72 {
        let mut dec = Vec::with_capacity(72);
        for k in 0..72 {
            let idx = (k * (cur.len() - 1)) / 71;
            dec.push(cur[idx]);
        }
        cur = dec;
    }
    cur
}

/// Finds an 8-neighbor A* least-cost switchback road between `cfg.from` and `cfg.to` that respects
/// `cfg.max_grade` (synthesizing contour-following alpine switchbacks on steep ridges) and avoids
/// lakes/oceans (`water_depth > 0.5 m`), then grades the corridor onto `hf` via `apply_flatten_spline`.
pub fn route_road(hf: &mut HeightField, cfg: &AutoRoadConfig) -> Result<RoutedRoad, String> {
    let w = hf.width;
    let h = hf.height;
    if w < 4 || h < 4 {
        return Err("heightfield too small for auto_road".into());
    }
    let from = [cfg.from[0].clamp(0.0, 1.0), cfg.from[1].clamp(0.0, 1.0)];
    let to = [cfg.to[0].clamp(0.0, 1.0), cfg.to[1].clamp(0.0, 1.0)];
    if (from[0] - to[0]).hypot(from[1] - to[1]) < 1e-4 {
        return Err("auto_road `from` and `to` endpoints are identical".into());
    }

    let max_grade = cfg.max_grade.clamp(0.02, 1.5);
    let world_m = hf.scale.world_size_m.max(1.0);
    let sea = hf.scale.sea_level_m;

    // Navigation grid capped at 160x160 so 2K/4K A* completes in milliseconds while staying 1:1 on <=160
    let nav_n = w.min(h).clamp(16, 160);
    let nav_cell_m = world_m / (nav_n - 1) as f32;
    let nav_total = nav_n * nav_n;

    let mut nav_h = vec![0.0f32; nav_total];
    let mut nav_water = vec![0.0f32; nav_total];
    for ny in 0..nav_n {
        let v = ny as f32 / (nav_n - 1) as f32;
        let fy = v * (h - 1) as f32;
        let iy = (fy.round() as usize).min(h - 1);
        for nx in 0..nav_n {
            let u = nx as f32 / (nav_n - 1) as f32;
            let fx = u * (w - 1) as f32;
            let ix = (fx.round() as usize).min(w - 1);
            let hi = iy * w + ix;
            let elev = hf.sample_height_and_grad(fx, fy).0;
            let wd = hf.lake[hi]
                .max(hf.river_depth[hi])
                .max((sea - elev).max(0.0));
            let ni = ny * nav_n + nx;
            nav_h[ni] = elev;
            nav_water[ni] = wd;
        }
    }

    let sx = (from[0] * (nav_n - 1) as f32).round() as usize;
    let sy = (from[1] * (nav_n - 1) as f32).round() as usize;
    let gx = (to[0] * (nav_n - 1) as f32).round() as usize;
    let gy = (to[1] * (nav_n - 1) as f32).round() as usize;
    let start_idx = sy * nav_n + sx;
    let goal_idx = gy * nav_n + gx;

    // 24-direction multi-angle stencil: 8 cardinal/diagonal + 8 knight (±2,±1) + 8 shallow (±3,±1)
    // Shallow traverse moves allow A* to hug contours at <= max_grade and naturally synthesize alpine switchbacks!
    const SQRT_5: f32 = 2.236_068;
    const SQRT_10: f32 = 3.162_277_7;
    const NB24: [(isize, isize, f32); 24] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, SQRT_2),
        (1, -1, SQRT_2),
        (-1, 1, SQRT_2),
        (1, 1, SQRT_2),
        (-2, -1, SQRT_5),
        (-2, 1, SQRT_5),
        (2, -1, SQRT_5),
        (2, 1, SQRT_5),
        (-1, -2, SQRT_5),
        (1, -2, SQRT_5),
        (-1, 2, SQRT_5),
        (1, 2, SQRT_5),
        (-3, -1, SQRT_10),
        (-3, 1, SQRT_10),
        (3, -1, SQRT_10),
        (3, 1, SQRT_10),
        (-1, -3, SQRT_10),
        (1, -3, SQRT_10),
        (-1, 3, SQRT_10),
        (1, 3, SQRT_10),
    ];

    let mut g_score = vec![f32::INFINITY; nav_total];
    let mut came_from = vec![usize::MAX; nav_total];
    let mut heap = BinaryHeap::with_capacity(nav_n * 4);
    g_score[start_idx] = 0.0;
    let h0 = ((gx as f32 - sx as f32).hypot(gy as f32 - sy as f32)) * nav_cell_m;
    heap.push(AStarNode {
        f_cost: h0,
        g_cost: 0.0,
        idx: start_idx,
    });

    while let Some(cur) = heap.pop() {
        if cur.idx == goal_idx {
            break;
        }
        if cur.g_cost > g_score[cur.idx] + 1e-4 {
            continue;
        }
        let cx = (cur.idx % nav_n) as isize;
        let cy = (cur.idx / nav_n) as isize;
        let hc = nav_h[cur.idx];
        let prev_idx = came_from[cur.idx];
        let prev_dir = if prev_idx != usize::MAX {
            Some((
                cx - (prev_idx % nav_n) as isize,
                cy - (prev_idx / nav_n) as isize,
            ))
        } else {
            None
        };

        for &(ox, oy, dist_cells) in &NB24 {
            let nx = cx + ox;
            let ny = cy + oy;
            if nx < 0 || nx >= nav_n as isize || ny < 0 || ny >= nav_n as isize {
                continue;
            }
            let ni = (ny as usize) * nav_n + (nx as usize);
            let step_m = dist_cells * nav_cell_m;
            let grade = (nav_h[ni] - hc).abs() / step_m.max(1e-3);

            // Cubic over-grade penalty forces natural contour-hugging switchbacks on steep ridges
            let grade_mult = if grade <= max_grade {
                1.0 + (grade / max_grade).powi(2) * 0.45
            } else {
                let ratio = grade / max_grade;
                1.45 + 42.0 * (ratio - 1.0).powi(2) + 16.0 * ratio.powi(3)
            };

            // Turn/hairpin cost prevents 1-cell micro-zigzags and produces wide sweeping alpine switchbacks
            let turn_pen = if let Some((px, py)) = prev_dir {
                if px == ox && py == oy {
                    0.0
                } else {
                    let dot = (px * ox + py * oy) as f32;
                    let plen = ((px * px + py * py) as f32).sqrt().max(1.0);
                    let cos_a = (dot / (plen * dist_cells)).clamp(-1.0, 1.0);
                    (1.0 - cos_a) * nav_cell_m * 3.5
                }
            } else {
                0.0
            };

            // Sample worst water depth along multi-cell moves so roads never leap across water
            let mut wd = nav_water[ni];
            let steps = ox.abs().max(oy.abs());
            if steps > 1 {
                for s in 1..steps {
                    let t = s as f32 / steps as f32;
                    let mx = (cx as f32 + ox as f32 * t).round() as usize;
                    let my = (cy as f32 + oy as f32 * t).round() as usize;
                    wd = wd.max(nav_water[my * nav_n + mx]);
                }
            }
            let water_pen = if wd > 0.5 {
                step_m * (350.0 + wd * 80.0)
            } else if wd > 0.1 {
                step_m * 8.0
            } else {
                0.0
            };

            let tent_g = cur.g_cost + step_m * grade_mult + turn_pen + water_pen;
            if tent_g < g_score[ni] {
                g_score[ni] = tent_g;
                came_from[ni] = cur.idx;
                let h_rem = ((gx as f32 - nx as f32).hypot(gy as f32 - ny as f32)) * nav_cell_m;
                heap.push(AStarNode {
                    f_cost: tent_g + h_rem,
                    g_cost: tent_g,
                    idx: ni,
                });
            }
        }
    }

    // Reconstruct path from goal back to start
    let mut raw_uv = Vec::new();
    let mut cur = goal_idx;
    let mut guard = 0usize;
    while cur != usize::MAX && guard <= nav_total {
        let ux = (cur % nav_n) as f32 / (nav_n - 1) as f32;
        let uy = (cur / nav_n) as f32 / (nav_n - 1) as f32;
        raw_uv.push([ux, uy]);
        if cur == start_idx {
            break;
        }
        cur = came_from[cur];
        guard += 1;
    }
    if raw_uv.len() < 2 {
        return Err("auto_road failed to connect endpoints".into());
    }
    raw_uv.reverse();
    raw_uv[0] = from;
    if let Some(last) = raw_uv.last_mut() {
        *last = to;
    }

    let eps_uv = (0.75 / (nav_n - 1) as f32).max(0.004);
    let simplified = rdp_simplify_uv(&raw_uv, eps_uv);
    let turn_pad_uv = (1.5 / (nav_n - 1) as f32).clamp(0.008, 0.03);
    let is_wet = |uv: [f32; 2]| -> bool {
        let ix = (uv[0].clamp(0.0, 1.0) * (nav_n - 1) as f32).round() as usize;
        let iy = (uv[1].clamp(0.0, 1.0) * (nav_n - 1) as f32).round() as usize;
        nav_water[iy * nav_n + ix] > 0.5
    };
    let control_uv = smooth_road_uv(&simplified, turn_pad_uv, is_wet);

    // Grade corridor onto heightfield and obtain the exact carved 3D spline centerline
    let points_m = apply_flatten_spline_inner(
        hf,
        &SplineFlattenConfig {
            points: control_uv.clone(),
            width_m: cfg.width_m,
            falloff_m: cfg.falloff_m,
            elevation_m: None,
            max_grade,
            cut_slope: cfg.cut_slope,
            fill_slope: cfg.fill_slope,
        },
    )?;

    let mut length_m = 0.0f32;
    let mut realized_grade = 0.0f32;
    for ab in points_m.windows(2) {
        let ds = (ab[1][0] - ab[0][0]).hypot(ab[1][1] - ab[0][1]);
        length_m += ds;
        if ds > 1.0 {
            let g = (ab[1][2] - ab[0][2]).abs() / ds;
            if g > realized_grade {
                realized_grade = g;
            }
        }
    }

    Ok(RoutedRoad {
        points_uv: control_uv,
        points_m,
        length_m,
        max_grade: realized_grade,
        width_m: cfg.width_m.max(2.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn flatten_spline_grades_smooth_corridor_within_max_grade() {
        let mut hf = HeightField::new(
            128,
            128,
            WorldScale {
                world_size_m: 2048.0,
                max_elevation_m: 1200.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        apply_ridged(&mut hf, FractalParams::default(), 2.1, 900.0, BlendMode::Replace);

        let cfg = SplineFlattenConfig {
            points: vec![[0.12, 0.50], [0.40, 0.38], [0.68, 0.62], [0.88, 0.50]],
            width_m: 48.0,
            falloff_m: 96.0,
            elevation_m: Some(450.0),
            max_grade: 0.12,
            cut_slope: 0.85,
            fill_slope: 0.55,
        };
        apply_flatten_spline(&mut hf, &cfg).unwrap();
        assert_eq!(hf.count_non_finite(), 0);

        // Control points along the roadbed must sit exactly at 450.0m
        for &[u, v] in &cfg.points {
            let x = (u * 127.0).round() as usize;
            let y = (v * 127.0).round() as usize;
            let z = hf.elevation(x, y);
            assert!(
                (z - 450.0).abs() < 1.0,
                "road centerline at ({u},{v}) not flattened: {z}m"
            );
        }

        // Auto-elevation mode with strict max_grade must also succeed with zero NaNs
        let mut hf2 = HeightField::new(96, 96, WorldScale::default());
        apply_ridged(&mut hf2, FractalParams::default(), 2.2, 1400.0, BlendMode::Replace);
        let auto_cfg = SplineFlattenConfig {
            elevation_m: None,
            max_grade: 0.10,
            ..cfg
        };
        apply_flatten_spline(&mut hf2, &auto_cfg).unwrap();
        assert_eq!(hf2.count_non_finite(), 0);
    }

    #[test]
    fn stamp_plateau_creates_flat_playable_pad_with_smooth_banks() {
        let mut hf = HeightField::new(
            128,
            128,
            WorldScale {
                world_size_m: 2048.0,
                max_elevation_m: 1200.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1100.0, BlendMode::Replace);

        let cfg = PlateauConfig {
            cx: 0.5,
            cy: 0.5,
            radius_m: 180.0,
            falloff_m: 140.0,
            elevation_m: Some(620.0),
            cut_slope: 0.9,
            fill_slope: 0.55,
            irregularity: 0.0,
            seed: 42,
        };
        apply_stamp_plateau(&mut hf, &cfg);
        assert_eq!(hf.count_non_finite(), 0);

        // Interior of plateau must be completely flat at 620m
        let center_z = hf.elevation(64, 64);
        assert!((center_z - 620.0).abs() < 1e-3);
        let slope_deg = hf.slope_rad(64, 64).to_degrees();
        assert!(slope_deg < 0.05, "plateau center not flat: {slope_deg} deg");

        // Auto-elevation plateau with organic irregularity also stays clean & finite
        let mut hf2 = hf.clone();
        apply_stamp_plateau(
            &mut hf2,
            &PlateauConfig {
                cx: 0.28,
                cy: 0.72,
                radius_m: 120.0,
                falloff_m: 90.0,
                elevation_m: None,
                irregularity: 0.15,
                ..cfg
            },
        );
        assert_eq!(hf2.count_non_finite(), 0);
    }

    #[test]
    fn auto_road_synthesizes_switchbacks_on_steep_ridge_and_avoids_lake() {
        // 1. Steep inclined ramp (~28% straight-line slope) requiring switchbacks to stay near max_grade=0.12
        let mut hf = HeightField::new(
            80,
            80,
            WorldScale {
                world_size_m: 1600.0,
                max_elevation_m: 800.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..80 {
            let v = y as f32 / 79.0;
            // Steep ramp across middle third (dy ~ 533m, dz = 160m -> ~30% straight-up slope!)
            let z = if v < 0.25 {
                100.0
            } else if v < 0.75 {
                100.0 + ((v - 0.25) / 0.50) * 210.0
            } else {
                310.0
            };
            for x in 0..80 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = z;
            }
        }
        let straight_dist = (0.85 - 0.15) * 1600.0;
        let road = route_road(
            &mut hf,
            &AutoRoadConfig {
                from: [0.50, 0.15],
                to: [0.50, 0.85],
                max_grade: 0.12,
                width_m: 16.0,
                falloff_m: 20.0,
                ..AutoRoadConfig::default()
            },
        )
        .unwrap();
        assert_eq!(hf.count_non_finite(), 0);
        // Switchbacking lengthens path significantly beyond the straight-line distance
        assert!(
            road.length_m > straight_dist * 1.15,
            "expected switchback lengthening > {:.1}m, got {:.1}m",
            straight_dist * 1.15,
            road.length_m
        );
        assert!(
            road.max_grade <= 0.121,
            "expected graded switchback max_grade <= 0.121, got {:.4}",
            road.max_grade
        );
        // Verify terrain heightfield itself was actually graded to match the roadbed along switchback arms
        let mid_pt = road.points_m[road.points_m.len() / 3];
        let hf_z = hf
            .sample_height_and_grad(
                (mid_pt[0] / 1600.0) * 79.0,
                (mid_pt[1] / 1600.0) * 79.0,
            )
            .0;
        assert!(
            (hf_z - mid_pt[2]).abs() < 2.5,
            "graded heightfield ({hf_z:.2}m) must match carved switchback elevation ({:.2}m)",
            mid_pt[2]
        );

        // 2. Central deep lake obstacle: road must route cleanly around water_depth > 0.5m
        let mut hf_lake = HeightField::new(64, 64, hf.scale);
        hf_lake.bedrock.fill(200.0);
        for y in 0..64 {
            for x in 0..64 {
                let dx = x as f32 - 32.0;
                let dy = y as f32 - 32.0;
                if dx * dx + dy * dy <= 11.0 * 11.0 {
                    let i = hf_lake.idx(x, y);
                    hf_lake.lake[i] = 15.0;
                }
            }
        }
        let detour = route_road(
            &mut hf_lake,
            &AutoRoadConfig {
                from: [0.15, 0.50],
                to: [0.85, 0.50],
                max_grade: 0.12,
                width_m: 14.0,
                falloff_m: 18.0,
                ..AutoRoadConfig::default()
            },
        )
        .unwrap();
        // Verify no routed centerline vertex passes through the deep lake center
        let wet_hits = detour
            .points_uv
            .iter()
            .filter(|&&[u, v]| {
                let ix = (u * 63.0).round() as usize;
                let iy = (v * 63.0).round() as usize;
                hf_lake.lake[iy * 64 + ix] > 0.5
            })
            .count();
        assert_eq!(
            wet_hits, 0,
            "auto_road must route cleanly around deep central lake"
        );
    }

    #[test]
    fn grade_pad_balances_cut_fill_flattens_interior_and_respects_civil_slopes() {
        // Uniform tilted hillside: 81x81 grid over 800m x 800m (cell_m = 10.0m), 18% slope along X
        let scale = WorldScale {
            world_size_m: 800.0,
            max_elevation_m: 500.0,
            sea_level_m: -50.0,
            tileable: false,
        };
        let mut hf = HeightField::new(81, 81, scale);
        for y in 0..81 {
            for x in 0..81 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = 100.0 + (x as f32) * 10.0 * 0.18;
            }
        }

        let cfg = GradePadConfig {
            x: 0.5,
            y: 0.5,
            shape: PadShape::Rect {
                width_m: 200.0,
                length_m: 160.0,
                angle_deg: 0.0,
            },
            elevation: PadElevation::Balanced,
            cut_slope_hv: 1.5,
            fill_slope_hv: 2.0,
            blend_m: 15.0,
        };
        let res = apply_grade_pad(&mut hf, &cfg).unwrap();
        assert!(res.balanced);
        assert!(res.cut_m3 > 10_000.0 && res.fill_m3 > 10_000.0);

        // 1. Balanced cut/fill earthwork error strictly < 2%
        let imbalance = (res.cut_m3 - res.fill_m3).abs() / (res.cut_m3 + res.fill_m3);
        assert!(
            imbalance < 0.02,
            "expected cut/fill balance < 2%, got {:.4}% (cut={:.1}, fill={:.1})",
            imbalance * 100.0,
            res.cut_m3,
            res.fill_m3
        );

        // 2. Pad interior elevation variance strictly < 1e-4 and every cell matches target datum
        let mut pad_vals = Vec::new();
        for y in 33..=47 {
            for x in 31..=49 {
                let z = hf.elevation(x, y);
                assert!(
                    (z - res.elevation_m).abs() < 1e-4,
                    "pad cell ({x},{y}) = {z:.5}m deviates from target {:.5}m",
                    res.elevation_m
                );
                pad_vals.push(z as f64);
            }
        }
        let mean = pad_vals.iter().sum::<f64>() / pad_vals.len() as f64;
        let var = pad_vals
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / pad_vals.len() as f64;
        assert!(var < 1e-4, "pad interior variance {var:.6} exceeds 1e-4");
        assert!((mean - res.elevation_m as f64).abs() < 1e-4);

        // 3. Exterior graded slopes strictly obey cut_slope (1:1.5 -> tan <= 0.667) & fill_slope (1:2.0 -> tan <= 0.500)
        let max_cut_tan = 1.0 / cfg.cut_slope_hv + 0.03;
        let max_fill_tan = 1.0 / cfg.fill_slope_hv + 0.03;
        for y in 20..60 {
            for x in 52..75 {
                // Cut side (+X)
                let tan_s = hf.slope_rad(x, y).tan();
                assert!(
                    tan_s <= max_cut_tan,
                    "cut slope tan={tan_s:.3} at ({x},{y}) exceeds 1:1.5 ({max_cut_tan:.3})"
                );
            }
            for x in 6..29 {
                // Fill side (-X)
                let tan_s = hf.slope_rad(x, y).tan();
                assert!(
                    tan_s <= max_fill_tan,
                    "fill slope tan={tan_s:.3} at ({x},{y}) exceeds 1:2.0 ({max_fill_tan:.3})"
                );
            }
        }

        // Also verify circular pad in physical meter coordinates
        let mut hf_circ = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = hf_circ.idx(x, y);
                hf_circ.bedrock[i] = 100.0 + (y as f32) * 12.5 * 0.15;
            }
        }
        let rc = apply_grade_pad(
            &mut hf_circ,
            &GradePadConfig {
                x: 400.0,
                y: 400.0,
                shape: PadShape::Circle { radius_m: 120.0 },
                elevation: PadElevation::Balanced,
                ..GradePadConfig::default()
            },
        )
        .unwrap();
        assert!((rc.cut_m3 - rc.fill_m3).abs() / (rc.cut_m3 + rc.fill_m3) < 0.02);
    }

    #[test]
    fn carve_corridor_matches_analytical_trapezoidal_canal_volume_and_imports_geojson() {
        // 161x161 grid over 1600m x 1600m => exact cell_m = 10.0m, cell_area = 100.0 m^2
        let scale = WorldScale {
            world_size_m: 1600.0,
            max_elevation_m: 500.0,
            sea_level_m: -50.0,
            tileable: false,
        };
        let mut hf = HeightField::new(161, 161, scale);
        hf.bedrock.fill(200.0);

        // Carve straight trapezoidal canal: W = 40m, D = 12m, bank_slope s = 1.5, L = 1280m (0.1..0.9)
        let w_m = 40.0f64;
        let d_m = 12.0f64;
        let s = 1.5f64;
        let l_m = 0.8 * 1600.0;
        let exact_vol = (w_m + s * d_m) * d_m * l_m;

        let res = apply_carve_corridor(
            &mut hf,
            &CorridorConfig {
                points: vec![[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]],
                width_m: w_m as f32,
                depth_m: d_m as f32,
                bank_slope_hv: s as f32,
                mode: CorridorMode::Carve,
            },
        )
        .unwrap();

        let rel_err = ((res.cut_m3 - exact_vol) / exact_vol).abs();
        assert!(
            rel_err < 0.025,
            "trapezoidal canal cut volume {:.1} m^3 deviates from exact {:.1} m^3 by {:.3}%",
            res.cut_m3,
            exact_vol,
            rel_err * 100.0
        );
        assert!(res.fill_m3 < 1.0);
        assert!((res.length_m - l_m).abs() < 1.0);
        assert!((hf.elevation(80, 80) - (200.0 - 12.0)).abs() < 1e-4);

        // Verify Raise mode builds an embankment with exact analytical fill volume
        let mut hf_raise = HeightField::new(161, 161, scale);
        hf_raise.bedrock.fill(100.0);
        let r_fill = apply_carve_corridor(
            &mut hf_raise,
            &CorridorConfig {
                points: vec![[0.1, 0.5], [0.9, 0.5]],
                width_m: w_m as f32,
                depth_m: d_m as f32,
                bank_slope_hv: s as f32,
                mode: CorridorMode::Raise,
            },
        )
        .unwrap();
        assert!(((r_fill.fill_m3 - exact_vol) / exact_vol).abs() < 0.025);
        assert!((hf_raise.elevation(80, 80) - 112.0).abs() < 1e-4);

        // Verify GeoJSON LineString import & malformed input zero-panic rejection
        let dir = std::env::temp_dir().join("strath_corridor_geojson_v3513");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gj_path = dir.join("canal.geojson");
        std::fs::write(
            &gj_path,
            r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"LineString","coordinates":[[0.15,0.5],[0.85,0.5]]}}]}"#,
        )
        .unwrap();
        let mut hf_gj = HeightField::new(81, 81, scale);
        hf_gj.bedrock.fill(150.0);
        let rgj = apply_carve_corridor_geojson(&mut hf_gj, &gj_path, 40.0, 10.0, 1.5, CorridorMode::Carve).unwrap();
        assert!(rgj.cut_m3 > 400_000.0);

        let bad_gj = dir.join("bad.geojson");
        std::fs::write(&bad_gj, "{not valid json").unwrap();
        assert!(apply_carve_corridor_geojson(&mut hf_gj, &bad_gj, 40.0, 10.0, 1.5, CorridorMode::Carve).is_err());
        assert!(apply_carve_corridor(&mut hf_gj, &CorridorConfig { points: vec![[0.5, 0.5]], ..CorridorConfig::default() }).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
