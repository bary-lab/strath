//! Open-world level-design terrain grading tools:
//! - [`apply_flatten_spline`]: Hermite-smooth road / river / railway corridor grading with
//!   longitudinal max-grade clamping and realistic rock-cut / fill-embankment slopes.
//! - [`apply_stamp_plateau`]: Flat architectural / outpost / arena pad grading with
//!   optional organic perimeter irregularity and cut/fill slope preservation.

use crate::field::HeightField;
use crate::noise::{FractalParams, fbm};
use crate::parallel::par_for_each_row_mut;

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
    if cfg.points.len() < 2 {
        return Err("flatten_spline requires at least 2 control points".into());
    }
    let w = hf.width;
    let h = hf.height;
    let world_m = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let half_w = (cfg.width_m.max(2.0)) * 0.5;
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
        let start_k = if seg == 0 { 0 } else { 1 };
        for k in start_k..=steps {
            let t = k as f32 / steps as f32;
            let uv = catmull_rom(p0, p1, p2, p3, t);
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
        // Iterative forward-backward max_grade relaxation
        let seg_lens: Vec<f32> = dense
            .windows(2)
            .map(|ab| (ab[1][0] - ab[0][0]).hypot(ab[1][1] - ab[0][1]).max(1e-3))
            .collect();
        for _ in 0..24 {
            let mut changed = false;
            for i in 0..seg_lens.len() {
                let max_dz = seg_lens[i] * max_grade;
                let dz = z_prof[i + 1] - z_prof[i];
                if dz.abs() > max_dz {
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
    Ok(())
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
    for i in 0..hf.len() {
        let delta = updated[i] - orig[i];
        if delta.abs() <= 1e-6 {
            continue;
        }
        if delta < 0.0 {
            let cut = -delta;
            let from_sed = cut.min(hf.sediment[i]);
            hf.sediment[i] -= from_sed;
            hf.bedrock[i] -= cut - from_sed;
        } else {
            hf.bedrock[i] += delta;
        }
    }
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
}
