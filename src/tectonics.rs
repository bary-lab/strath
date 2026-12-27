//! Geological tectonic primitives and macro-landform generators (v1.1.0):
//! Realistic Earth-scale proportions — no Voronoi honeycomb artifacts, no artificial umbrella volcano ribs!

use crate::field::HeightField;
use crate::noise::{
    FractalParams, domain_warp_offset, fbm, hash2f, ridged_multifractal, swiss_turbulence,
};
use crate::parallel::par_for_each_row_mut;

/// How a generator combines with the existing bedrock elevation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendMode {
    Replace,
    Add,
    Multiply,
    Max,
}

#[inline]
fn apply_blend(dst: &mut f32, val: f32, weight: f32, mode: BlendMode) {
    match mode {
        BlendMode::Replace => *dst = val * weight,
        BlendMode::Add => *dst += val * weight,
        BlendMode::Multiply => *dst *= 1.0 - weight + val * weight,
        BlendMode::Max => *dst = dst.max(val * weight),
    }
}

/// Applies Musgrave sharp alpine ridged multifractal relief.
pub fn apply_ridged(
    hf: &mut HeightField,
    params: FractalParams,
    sharpness: f32,
    amp_m: f32,
    mode: BlendMode,
) {
    let w = hf.width;
    let h = hf.height;
    let mut p = params;
    p.tileable = p.tileable || hf.scale.tileable;
    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let r = ridged_multifractal(u, v, p, sharpness);
            apply_blend(cell, r * amp_m, 1.0, mode);
        }
    });
}

/// Applies analytical-derivative Swiss turbulence (steep slopes damped, crisp ridge crests).
pub fn apply_swiss(
    hf: &mut HeightField,
    params: FractalParams,
    warp: f32,
    amp_m: f32,
    mode: BlendMode,
) {
    let w = hf.width;
    let h = hf.height;
    let mut p = params;
    p.tileable = p.tileable || hf.scale.tileable;
    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let s = swiss_turbulence(u, v, p, warp);
            apply_blend(cell, s * amp_m, 1.0, mode);
        }
    });
}

/// Applies multi-octave FBM relief.
pub fn apply_fbm(hf: &mut HeightField, params: FractalParams, amp_m: f32, mode: BlendMode) {
    let w = hf.width;
    let h = hf.height;
    let mut p = params;
    p.tileable = p.tileable || hf.scale.tileable;
    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let n = fbm(u, v, p) * 0.5 + 0.5;
            apply_blend(cell, n * amp_m, 1.0, mode);
        }
    });
}

/// Warps the entire existing bedrock & hardness field using multi-octave vector displacement
/// to simulate tectonic crustal folding and arcuate mountain chains.
pub fn apply_domain_warp(hf: &mut HeightField, params: FractalParams, strength: f32) {
    let w = hf.width;
    let h = hf.height;
    let src_bed = hf.bedrock.clone();
    let src_hard = hf.hardness.clone();
    let tileable = hf.scale.tileable;
    let mut p = params;
    p.tileable = p.tileable || tileable;

    let sample_buf = |buf: &[f32], fx: f32, fy: f32| -> f32 {
        let (x0, x1, tx) = if tileable {
            let wf = w as f32;
            let wx = fx.rem_euclid(wf);
            let ix = wx.floor() as usize % w;
            (ix, (ix + 1) % w, wx - wx.floor())
        } else {
            let cx = fx.clamp(0.0, (w - 1) as f32 - 1e-4);
            let ix = cx.floor() as usize;
            (ix, (ix + 1).min(w - 1), cx - ix as f32)
        };
        let (y0, y1, ty) = if tileable {
            let hf_f = h as f32;
            let wy = fy.rem_euclid(hf_f);
            let iy = wy.floor() as usize % h;
            (iy, (iy + 1) % h, wy - wy.floor())
        } else {
            let cy = fy.clamp(0.0, (h - 1) as f32 - 1e-4);
            let iy = cy.floor() as usize;
            (iy, (iy + 1).min(h - 1), cy - iy as f32)
        };
        let a = buf[y0 * w + x0];
        let b = buf[y0 * w + x1];
        let c = buf[y1 * w + x0];
        let d = buf[y1 * w + x1];
        a * (1.0 - tx) * (1.0 - ty) + b * tx * (1.0 - ty) + c * (1.0 - tx) * ty + d * tx * ty
    };

    let mut new_bed = vec![0.0f32; w * h];
    let mut new_hard = vec![0.5f32; w * h];

    par_for_each_row_mut(&mut new_bed, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, dst) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let (du, dv) = domain_warp_offset(u, v, p, strength);
            let sx = (u + du) * (w - 1) as f32;
            let sy = (v + dv) * (h - 1) as f32;
            *dst = sample_buf(&src_bed, sx, sy);
        }
    });
    par_for_each_row_mut(&mut new_hard, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, dst) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let (du, dv) = domain_warp_offset(u, v, p, strength);
            let sx = (u + du) * (w - 1) as f32;
            let sy = (v + dv) * (h - 1) as f32;
            *dst = sample_buf(&src_hard, sx, sy);
        }
    });

    hf.bedrock = new_bed;
    hf.hardness = new_hard;
}

/// Parameters for Voronoi tectonic plate uplift and thrust-fault ridges.
#[derive(Debug, Clone, Copy)]
pub struct TectonicConfig {
    /// Grid density of macro tectonic plates (`2..4` produces grand arcuate mountain ranges, not honeycomb!).
    pub plates: u32,
    /// Convergent suture mountain belt uplift amplitude in meters.
    pub uplift_m: f32,
    /// Smooth thrust-fault block elevation differential in meters.
    pub fault_m: f32,
    /// Warp amplitude applied to plate boundaries for natural arcuate orogens.
    pub boundary_warp: f32,
    pub seed: u32,
}

impl Default for TectonicConfig {
    fn default() -> Self {
        Self {
            plates: 2,
            uplift_m: 950.0,
            fault_m: 260.0,
            boundary_warp: 0.28,
            seed: 101,
        }
    }
}

/// Organic tectonic plate collision uplift & fault scarps:
/// Uses low-count strongly warped plates modulated by fractal suture intensity so mountain chains
/// form realistic sweeping alpine arcs instead of artificial closed honeycomb polygons.
pub fn apply_tectonic_voronoi(hf: &mut HeightField, cfg: TectonicConfig) {
    let w = hf.width;
    let h = hf.height;
    let n_cells = cfg.plates.clamp(2, 6) as i32;
    let tileable = hf.scale.tileable;
    let warp_p = FractalParams {
        freq: 1.8,
        octaves: 4,
        lacunarity: 2.05,
        gain: 0.52,
        seed: cfg.seed.wrapping_add(313),
        tileable,
    };
    let mod_p = FractalParams {
        freq: 1.5,
        octaves: 4,
        lacunarity: 2.1,
        gain: 0.5,
        seed: cfg.seed.wrapping_add(881),
        tileable,
    };

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let (du, dv) = domain_warp_offset(u, v, warp_p, cfg.boundary_warp);
            let px = (u + du) * n_cells as f32;
            let py = (v + dv) * n_cells as f32;
            let ix = px.floor() as i32;
            let iy = py.floor() as i32;

            let mut d1 = f32::INFINITY;
            let mut d2 = f32::INFINITY;
            let mut p1_h = 0.5f32;
            let mut p2_h = 0.5f32;

            for oy in -1..=1 {
                for ox in -1..=1 {
                    let cx = ix + ox;
                    let cy = iy + oy;
                    let (hx, hy) = if tileable {
                        (cx.rem_euclid(n_cells), cy.rem_euclid(n_cells))
                    } else {
                        (cx, cy)
                    };
                    let (jx, jy) = hash2f(hx, hy, cfg.seed);
                    let sx = cx as f32 + 0.12 + 0.76 * jx;
                    let sy = cy as f32 + 0.12 + 0.76 * jy;
                    let dx = sx - px;
                    let dy = sy - py;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let (ph, _) = hash2f(hx, hy, cfg.seed.wrapping_add(7919));
                    if dist < d1 {
                        d2 = d1;
                        p2_h = p1_h;
                        d1 = dist;
                        p1_h = ph;
                    } else if dist < d2 {
                        d2 = dist;
                        p2_h = ph;
                    }
                }
            }

            // Smooth cross-boundary blend eliminates razor-step cell edges; only colliding sutures uplift strongly
            let edge_dist = (d2 - d1).max(0.0);
            let collision_strength = ((p1_h - p2_h).abs() * 1.4 + 0.35).clamp(0.25, 1.0);
            let belt_mod = (fbm(u, v, mod_p) * 0.5 + 0.5).clamp(0.15, 1.0);
            // Broad exponential alpine range profile (peaks at suture, tapers organically into foothills)
            let range_uplift = (-edge_dist * 3.1).exp() * collision_strength * belt_mod;
            let smooth_plate = p1_h + (p2_h - p1_h) * (0.5 * (-edge_dist * 6.0).exp());
            let fault = (smooth_plate - 0.5) * cfg.fault_m;
            *cell += range_uplift * cfg.uplift_m + fault;
        }
    });
}

/// Sedimentary rock strata & terrace configuration (Grand Canyon / Badlands / Highland ledges).
#[derive(Debug, Clone, Copy)]
pub struct StrataConfig {
    pub bands: f32,
    pub terrace_strength: f32,
    pub tilt_x_m: f32,
    pub tilt_y_m: f32,
    pub fold_amp_m: f32,
    pub hardness_contrast: f32,
    pub seed: u32,
}

impl Default for StrataConfig {
    fn default() -> Self {
        Self {
            bands: 14.0,
            terrace_strength: 0.52,
            tilt_x_m: 110.0,
            tilt_y_m: -65.0,
            fold_amp_m: 75.0,
            hardness_contrast: 0.80,
            seed: 503,
        }
    }
}

/// Applies non-uniform tilted/folded sedimentary rock strata to bedrock and writes alternating
/// hard caprock sandstone / soft shale bands into `hf.hardness`.
pub fn apply_strata_terrace(hf: &mut HeightField, cfg: StrataConfig) {
    let w = hf.width;
    let h = hf.height;
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1.0);
    let band_h = span / cfg.bands.max(1.0);
    let tileable = hf.scale.tileable;
    let fold_p = FractalParams {
        freq: 1.5,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        seed: cfg.seed,
        tileable,
    };

    let mut new_hard = vec![0.5f32; w * h];
    let src_bed = hf.bedrock.clone();
    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let fold = fbm(u, v, fold_p) * cfg.fold_amp_m;
            let tilt = (u - 0.5) * cfg.tilt_x_m + (v - 0.5) * cfg.tilt_y_m;
            let z_strat = (src_bed[y * w + x] + fold + tilt) / band_h;
            let phase = z_strat + 0.16 * (z_strat * 1.73).sin() + 0.08 * (z_strat * 3.17).cos();
            let base = phase.floor();
            let frac = phase - base;
            // Steep cliff wall (0..0.30) + broad flat sandstone bench (0.30..1.0)
            let stepped = if frac < 0.30 {
                let t = frac / 0.30;
                t * t * (3.0 - 2.0 * t) * 0.76
            } else {
                let t = (frac - 0.30) / 0.70;
                0.76 + 0.24 * t
            };
            let terraced_phase = base + stepped;
            let delta = (terraced_phase - phase) * band_h * cfg.terrace_strength.clamp(0.0, 0.92);
            *cell = src_bed[y * w + x] + delta;
        }
    });

    par_for_each_row_mut(&mut new_hard, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, dst) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let fold = fbm(u, v, fold_p) * cfg.fold_amp_m;
            let tilt = (u - 0.5) * cfg.tilt_x_m + (v - 0.5) * cfg.tilt_y_m;
            let z_strat = (hf.bedrock[y * w + x] + fold + tilt) / band_h;
            let wave = 0.5
                + 0.34 * (z_strat * std::f32::consts::TAU).sin()
                + 0.16 * (z_strat * std::f32::consts::TAU * 2.3 + 0.9).cos();
            let c = cfg.hardness_contrast.clamp(0.0, 1.0);
            *dst = (0.5 * (1.0 - c) + wave * c).clamp(0.08, 0.96);
        }
    });
    hf.hardness = new_hard;
}

/// Volcanic island / caldera configuration.
#[derive(Debug, Clone, Copy)]
pub struct VolcanoConfig {
    pub cx: f32,
    pub cy: f32,
    pub radius: f32,
    pub height_m: f32,
    pub crater_ratio: f32,
    pub crater_depth: f32,
    pub flank_ridges: f32,
    pub seed: u32,
}

impl Default for VolcanoConfig {
    fn default() -> Self {
        Self {
            cx: 0.48,
            cy: 0.48,
            radius: 0.34,
            height_m: 1320.0,
            crater_ratio: 0.23,
            crater_depth: 0.42,
            flank_ridges: 0.20,
            seed: 709,
        }
    }
}

/// Adds a natural stratovolcano with organic concave volcanic apron, asymmetric caldera rim,
/// natural non-periodic ridged lava shoulders (zero umbrella-spoke artifacts!), and crater lake basin.
pub fn apply_volcano_caldera(hf: &mut HeightField, cfg: VolcanoConfig) {
    let w = hf.width;
    let h = hf.height;
    let tileable = hf.scale.tileable;
    let shape_p = FractalParams {
        freq: 2.2,
        octaves: 4,
        lacunarity: 2.05,
        gain: 0.5,
        seed: cfg.seed,
        tileable,
    };
    let ridge_p = FractalParams {
        freq: 4.2,
        octaves: 6,
        lacunarity: 2.12,
        gain: 0.52,
        seed: cfg.seed.wrapping_add(521),
        tileable,
    };

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let (wu, wv) = domain_warp_offset(u, v, shape_p, 0.045);
            let dx = (u + wu) - cfg.cx;
            let dy = (v + wv) - cfg.cy;
            let raw_r = (dx * dx + dy * dy).sqrt();
            let r = raw_r / cfg.radius.max(0.05);

            // Realistic graceful concave stratovolcano profile (broad gentle rainforest skirt -> steeper upper cone)
            let cone = (1.0 / (1.0 + (r * 1.95).powf(2.05)))
                * (1.0 - smoothstep(0.92, 1.55, r));

            // Organic fractal lava buttresses, parasitic ridge spurs & asymmetric jagged caldera peaks
            // (breaks uniform cone silhouette into dramatic Bora-Bora / Santorini volcanic massif!)
            let ang = dy.atan2(dx);
            let asym_rim = 1.0
                + 0.16 * (ang - 0.85).cos()
                + 0.11 * (ang * 2.0 + 1.1).sin()
                + 0.08 * (ang * 3.0 - 0.6).cos();
            let lava_ridge = ridged_multifractal(u, v, ridge_p, 2.2)
                * smoothstep(cfg.crater_ratio * 0.75, cfg.crater_ratio * 1.35, r)
                * (1.0 - smoothstep(0.55, 1.25, r));

            // Slightly irregular jagged caldera crest around the crater rim
            let rim_noise = 1.0 + 0.18 * fbm(u * 2.6, v * 2.6, shape_p);
            let crater_r = cfg.crater_ratio.clamp(0.08, 0.50) * rim_noise;
            let in_crater = 1.0 - smoothstep(crater_r * 0.42, crater_r * 1.02, r);
            // Dramatic jagged caldera rim pinnacles (higher on one side, breached lower saddle on opposite side)
            let rim_lip = (-(r - crater_r * 1.08).powi(2) / (0.062 * 0.062)).exp()
                * (0.14 * asym_rim + 0.08 * lava_ridge);

            let profile = (cone * (0.92 + 0.12 * asym_rim) * (1.0 + cfg.flank_ridges * 1.25 * lava_ridge)
                + rim_lip
                - in_crater * cfg.crater_depth)
                .max(0.0);

            *cell += profile * cfg.height_m;
        }
    });
}

/// Parameters for a sinuous meandering river canyon (Grand Canyon / Horseshoe Bend archetype).
#[derive(Debug, Clone, Copy)]
pub struct CanyonMeanderConfig {
    pub depth_m: f32,
    pub floor_width: f32,
    pub rim_width: f32,
    pub meander_amp: f32,
    pub meander_freq: f32,
    pub tributaries: f32,
    pub seed: u32,
}

impl Default for CanyonMeanderConfig {
    fn default() -> Self {
        Self {
            depth_m: 860.0,
            floor_width: 0.022,
            rim_width: 0.165,
            meander_amp: 0.21,
            meander_freq: 1.45,
            tributaries: 0.65,
            seed: 907,
        }
    }
}

/// Carves a grand Horseshoe-bend meandering river gorge with strictly monotonic downstream riverbed slope
/// and branching desert side canyons & isolated mesas/buttes.
pub fn apply_canyon_meander(hf: &mut HeightField, cfg: CanyonMeanderConfig) {
    let w = hf.width;
    let h = hf.height;
    let noise_p = FractalParams {
        freq: 3.0,
        octaves: 5,
        lacunarity: 2.12,
        gain: 0.50,
        seed: cfg.seed,
        tileable: hf.scale.tileable,
    };
    let trib_p = FractalParams {
        freq: 4.2,
        octaves: 5,
        lacunarity: 2.1,
        gain: 0.52,
        seed: cfg.seed.wrapping_add(443),
        tileable: hf.scale.tileable,
    };

    let samples = 280usize;
    let mut curve = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = i as f32 / (samples - 1) as f32;
        let phase = t * std::f32::consts::TAU * cfg.meander_freq + 0.35;
        let cx = 0.50 + cfg.meander_amp * phase.sin() + 0.12 * (t - 0.5);
        let cy = t;
        curve.push((cx, cy, t));
    }

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let wall_jitter = fbm(u, v, noise_p) * 0.032;

            let mut min_d = f32::INFINITY;
            let mut best_t = 0.0f32;
            for &(cx, cy, t) in &curve {
                let dx = u - cx;
                let dy = v - cy;
                let d = (dx * dx + dy * dy).sqrt();
                if d < min_d {
                    min_d = d;
                    best_t = t;
                }
            }

            let d_eff = (min_d + wall_jitter).max(0.0);
            let river_bed = 1.0 - smoothstep(cfg.floor_width * 0.55, cfg.floor_width * 1.35, min_d + wall_jitter * 0.22);
            let inner = 1.0 - smoothstep(cfg.floor_width, cfg.floor_width * 2.8, d_eff);
            let mid_bench = 1.0 - smoothstep(cfg.floor_width * 2.2, cfg.rim_width * 0.68, d_eff);
            let outer = 1.0 - smoothstep(cfg.rim_width * 0.55, cfg.rim_width, d_eff);
            let wall_profile = (0.40 * inner + 0.35 * mid_bench + 0.25 * outer).clamp(0.0, 1.0);

            let trib_sig = 1.0 - ridged_multifractal(u, v, trib_p, 2.2);
            let trib_zone = smoothstep(cfg.floor_width * 1.5, cfg.rim_width * 0.85, min_d)
                * (1.0 - smoothstep(cfg.rim_width * 0.9, cfg.rim_width * 2.6, min_d));
            let trib_cut = (1.0 - smoothstep(0.20, 0.52, trib_sig)) * trib_zone * cfg.tributaries * 0.58;

            let base_plateau = *cell;
            let river_floor_m = 620.0 - 210.0 * best_t;
            let target_carved = base_plateau - wall_profile.max(trib_cut) * cfg.depth_m;
            let carved = target_carved * (1.0 - inner * 0.84) + (river_floor_m + 32.0) * (inner * 0.84);
            *cell = carved * (1.0 - river_bed) + river_floor_m * river_bed;
        }
    });
}

/// Fills a continuous, broad emerald Colorado-style river ribbon cleanly along the canyon centerline
/// post-erosion so the incised canyon floor carries a lustrous, mirror-reflective river.
pub fn apply_canyon_river_ribbon(hf: &mut HeightField, cfg: CanyonMeanderConfig, river_depth_m: f32) {
    let w = hf.width;
    let h = hf.height;
    let noise_p = FractalParams {
        freq: 3.0,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        seed: cfg.seed,
        tileable: hf.scale.tileable,
    };
    let samples = 280usize;
    let mut curve = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = i as f32 / (samples - 1) as f32;
        let phase = t * std::f32::consts::TAU * cfg.meander_freq + 0.35;
        let cx = 0.50 + cfg.meander_amp * phase.sin() + 0.12 * (t - 0.5);
        let cy = t;
        // Sample smoothed natural floor height along the river centerline
        let gx = (cx * (w - 1) as f32).clamp(0.0, (w - 1) as f32) as usize;
        let gy = (cy * (h - 1) as f32).clamp(0.0, (h - 1) as f32) as usize;
        let z = hf.elevation(gx, gy);
        curve.push((cx, cy, t, z));
    }
    // Enforce monotonic downstream water surface along the canyon river
    let mut surf = vec![0.0f32; samples];
    surf[0] = curve[0].3 + 5.0;
    for i in 1..samples {
        surf[i] = (curve[i].3 + 5.0).min(surf[i - 1] - 0.35);
    }
    // Smooth the water surface gently over 5-sample window
    let surf_copy = surf.clone();
    for i in 2..samples - 2 {
        surf[i] = 0.2 * (surf_copy[i - 2] + surf_copy[i - 1] + surf_copy[i] + surf_copy[i + 1] + surf_copy[i + 2]);
    }

    let half_w = (cfg.floor_width * 0.72).max(0.011);
    for y in 0..h {
        let v = y as f32 / (h - 1).max(1) as f32;
        for x in 0..w {
            let u = x as f32 / (w - 1).max(1) as f32;
            let mut min_d = f32::INFINITY;
            let mut best_idx = 0usize;
            for (idx, &(cx, cy, _, _)) in curve.iter().enumerate() {
                let dx = u - cx;
                let dy = v - cy;
                let d = (dx * dx + dy * dy).sqrt();
                if d < min_d {
                    min_d = d;
                    best_idx = idx;
                }
            }
            let jitter = fbm(u * 2.0, v * 2.0, noise_p) * 0.0032;
            let d = (min_d + jitter).max(0.0);
            let outer_bank = half_w * 2.1;
            if d < outer_bank {
                let i = y * w + x;
                let water_surf = surf[best_idx];
                let cur = hf.elevation_idx(i);
                if d < half_w {
                    // Smooth U-shaped submerged riverbed profile tapering strictly to 0 at shoreline
                    let u_r = (d / half_w).clamp(0.0, 1.0);
                    let depth_prof = (1.0 - u_r * u_r).powf(1.15);
                    let target_bed = water_surf - river_depth_m * depth_prof;
                    if cur > target_bed {
                        let drop = cur - target_bed;
                        let from_sed = drop.min(hf.sediment[i]);
                        hf.sediment[i] -= from_sed;
                        hf.bedrock[i] -= drop - from_sed;
                    }
                } else {
                    // Gentle tapered red-sandstone riverbank collar preventing harsh vertical cut-ins
                    let t_bank = smoothstep(half_w, outer_bank, d);
                    let gentle_shore = water_surf + 0.6 + t_bank.powf(1.35) * 42.0;
                    let blend = 1.0 - t_bank;
                    let target = cur * (1.0 - blend * 0.82) + gentle_shore * (blend * 0.82);
                    if target < cur {
                        let drop = cur - target;
                        let from_sed = drop.min(hf.sediment[i]);
                        hf.sediment[i] -= from_sed;
                        hf.bedrock[i] -= drop - from_sed;
                    } else {
                        hf.bedrock[i] += target - cur;
                    }
                }
                let final_z = hf.elevation_idx(i);
                if final_z < water_surf {
                    hf.river_depth[i] = hf.river_depth[i].max(water_surf - final_z);
                }
            }
        }
    }
}

/// Configuration for a cohesive glacially scoured lake / Scottish Loch basin.
#[derive(Debug, Clone, Copy)]
pub struct LochConfig {
    pub cx: f32,
    pub cy: f32,
    pub rx: f32,
    pub ry: f32,
    pub water_level_bias_m: f32,
    pub max_depth_m: f32,
    pub seed: u32,
}

/// Carves a continuous, gently sloping Scottish Loch / valley lake basin anchored to the lowest
/// natural perimeter elevation so there is NEVER an artificial cliff wall and Priority-Flood
/// fills a single cohesive mirror lake.
pub fn apply_river_or_loch_basin(hf: &mut HeightField, cfg: LochConfig) {
    let w = hf.width;
    let h = hf.height;
    let p = FractalParams {
        freq: 2.4,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        seed: cfg.seed,
        tileable: hf.scale.tileable,
    };
    let sea_floor_guard = hf.scale.sea_level_m + 14.0;
    // Measure minimum & 25th-percentile rim height along perimeter so water sits naturally in the valley floor
    let mut rim_samples = Vec::with_capacity(48);
    for k in 0..48 {
        let ang = (k as f32 / 48.0) * std::f32::consts::TAU;
        let px = ((cfg.cx + ang.cos() * cfg.rx * 1.1) * (w - 1) as f32)
            .clamp(0.0, (w - 1) as f32) as usize;
        let py = ((cfg.cy + ang.sin() * cfg.ry * 1.1) * (h - 1) as f32)
            .clamp(0.0, (h - 1) as f32) as usize;
        rim_samples.push(hf.elevation(px, py));
    }
    rim_samples.sort_by(|a, b| a.total_cmp(b));
    let natural_water_level = (rim_samples[rim_samples.len() / 4] + cfg.water_level_bias_m)
        .max(sea_floor_guard + cfg.max_depth_m + 6.0);

    for y in 0..h {
        let v = y as f32 / (h - 1).max(1) as f32;
        for x in 0..w {
            let u = x as f32 / (w - 1).max(1) as f32;
            let dx = (u - cfg.cx) / cfg.rx.max(0.02);
            let dy = (v - cfg.cy) / cfg.ry.max(0.02);
            let r = (dx * dx + dy * dy).sqrt() + fbm(u * 2.2, v * 2.2, p) * 0.24;
            if r < 1.85 {
                let i = y * w + x;
                let cur = hf.elevation_idx(i);
                if r < 1.0 {
                    // Smooth bowl floor below natural water level (gently sloping shores, zero vertical walls)
                    let depth_profile = (1.0 - r * r).powf(1.35);
                    let bed_target =
                        (natural_water_level - depth_profile * cfg.max_depth_m).max(sea_floor_guard);
                    let shore_blend = 1.0 - smoothstep(0.68, 1.0, r);
                    let target = cur.min(bed_target) * shore_blend + bed_target * (1.0 - shore_blend);
                    // Only lower high bumps inside the lake footprint smoothly toward shore level
                    let final_h = if cur > natural_water_level {
                        cur * smoothstep(0.55, 1.0, r) + bed_target * (1.0 - smoothstep(0.55, 1.0, r))
                    } else {
                        target
                    };
                    hf.bedrock[i] += final_h - cur;
                    hf.sediment[i] = hf.sediment[i].min(1.0);
                } else {
                    // Gently raise any low outlet notches around the rim to seal the lake organically
                    let rim_t = 1.0 - smoothstep(1.0, 1.85, r);
                    let seal_h = natural_water_level + 8.0 * (1.0 - smoothstep(1.0, 1.45, r));
                    if cur < seal_h {
                        hf.bedrock[i] += (seal_h - cur) * rim_t;
                    }
                }
            }
        }
    }
}

/// Carves a sweeping open-ended glacial U-shaped valley and flanking alpine massif framing
/// (guarantees valley drains freely to map boundary while nurturing high-altitude glacial cirque tarns).
pub fn apply_glacial_valley(
    hf: &mut HeightField,
    depth_m: f32,
    valley_width: f32,
    bend: f32,
    seed: u32,
) {
    let w = hf.width;
    let h = hf.height;
    let p = FractalParams {
        freq: 2.2,
        octaves: 4,
        lacunarity: 2.0,
        gain: 0.5,
        seed,
        tileable: hf.scale.tileable,
    };

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            // Sweeping primary glacial valley running from upper-right massif down toward foreground-left
            let center_x = 0.48
                + bend * ((v * std::f32::consts::PI * 1.15 - 0.4).sin())
                + (0.5 - v) * 0.14
                + fbm(u, v, p) * 0.038;
            let dist = (u - center_x).abs();
            let norm_d = (dist / valley_width.max(0.04)).clamp(0.0, 2.0);
            let u_shape = if norm_d < 1.0 {
                (1.0 - norm_d.powf(2.4)).max(0.0)
            } else {
                0.0
            };

            // Tributary hanging glacier valley joining from the east
            let trib_y = 0.46 + 0.12 * (u * 5.0).sin() + fbm(u + 0.3, v, p) * 0.025;
            let trib_d = ((v - trib_y).abs() / (valley_width * 0.62)).clamp(0.0, 2.0);
            let trib_u = if trib_d < 1.0 && u > center_x {
                (1.0 - trib_d.powf(2.2)) * smoothstep(center_x, center_x + 0.15, u) * 0.55
            } else {
                0.0
            };

            // Valley floor descends cleanly toward foreground (v -> 1.0) while rising to dramatic alpine headwall peaks at v ~ 0.18
            let headwall_boost = (1.0 - smoothstep(0.05, 0.52, v)) * 0.42;
            let valley_grade = 0.35 + 0.65 * smoothstep(0.14, 0.92, v);
            let cut = (u_shape * valley_grade).max(trib_u) * depth_m;
            // Frame flanking peaks taller on either side of the main glacial valley
            let ridge_framing = smoothstep(valley_width * 0.65, valley_width * 1.45, dist) * 0.25;
            *cell = (*cell) * (1.0 + headwall_boost + ridge_framing) - cut;
        }
    });
}

/// Shapes a scenic tropical volcanic archipelago with wide turquoise coral lagoon shelf,
/// outer crescent barrier atoll & sandy islet, and deep cobalt ocean.
pub fn apply_island_archipelago(
    hf: &mut HeightField,
    sea_floor_m: f32,
    shelf_depth_m: f32,
    coast_radius: f32,
    seed: u32,
) {
    let w = hf.width;
    let h = hf.height;
    let coast_p = FractalParams {
        freq: 2.8,
        octaves: 5,
        lacunarity: 2.1,
        gain: 0.52,
        seed,
        tileable: hf.scale.tileable,
    };

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let warp = fbm(u, v, coast_p) * 0.068;

            // Main volcanic island
            let dx1 = u - 0.45;
            let dy1 = v - 0.48;
            let d1 = (dx1 * dx1 + dy1 * dy1).sqrt() + warp;

            // Scenic satellite volcanic islet across the turquoise channel
            let dx2 = u - 0.77;
            let dy2 = v - 0.31;
            let d2 = (dx2 * dx2 + dy2 * dy2).sqrt() * 2.1 + warp * 0.65;

            // Low sandy coral barrier motu / atoll islands rising cleanly inside the turquoise lagoon!
            let ang = dy1.atan2(dx1);
            let atoll_arc = smoothstep(-0.25, 0.35, (ang - 0.78).cos());
            let motu_break = smoothstep(-0.10, 0.28, (ang * 5.0 + 0.3).sin());
            let reef_r = coast_radius * 1.24;
            let reef_strip = (-(d1 - reef_r).powi(2) / (0.032 * 0.032)).exp() * atoll_arc;
            let motu_sand = reef_strip * (0.35 + 0.65 * motu_break);

            let d_land = d1.min(d2);
            let land_mask = (1.0 - smoothstep(coast_radius * 0.55, coast_radius * 0.98, d_land))
                .clamp(0.0, 1.0);
            // Wide shallow coral lagoon shelf extending out to & slightly beyond the barrier reef
            let lagoon_shelf = 1.0 - smoothstep(coast_radius * 0.88, coast_radius * 1.56, d_land);

            let current = *cell;
            let land_elev = current * land_mask + motu_sand * 42.0;
            let ocean_base = sea_floor_m + (shelf_depth_m - sea_floor_m) * lagoon_shelf;
            let combined_mask = (land_mask + motu_sand * 0.92).clamp(0.0, 1.0);
            *cell = ocean_base * (1.0 - combined_mask) + land_elev;
        }
    });
}

/// Shapes Scottish Highlands glaciated amphitheater:
/// Upper peat moorland plateau -> dramatic basalt escarpment (forming real waterfalls along the main glen river)
/// -> broad sweeping green/heather Strath valley -> mirror Highland Loch & surrounding rugged Munros.
pub fn apply_highland_escarpment(hf: &mut HeightField, relief_m: f32, seed: u32) {
    let w = hf.width;
    let h = hf.height;
    let macro_p = FractalParams {
        freq: 1.5,
        octaves: 5,
        lacunarity: 2.05,
        gain: 0.52,
        seed,
        tileable: hf.scale.tileable,
    };
    let crag_p = FractalParams {
        freq: 2.8,
        octaves: 6,
        lacunarity: 2.12,
        gain: 0.52,
        seed: seed.wrapping_add(617),
        tileable: hf.scale.tileable,
    };

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let warp_u = u + fbm(u, v, macro_p) * 0.085;
            let warp_v = v + fbm(u + 0.4, v + 0.2, macro_p) * 0.085;

            // Main river glen meandering from northern highland plateau (v ~ 0.1) across two basalt waterfall shelves into a scenic Loch (v ~ 0.68)
            let glen_x = 0.50 + 0.10 * (warp_v * 5.0 - 0.6).sin();
            let glen_dist = (warp_u - glen_x).abs();

            // Upper highland shelf -> steep waterfall drop around v=0.38 -> middle bench -> drop around v=0.56 -> lower wet strath
            let upper_step = 1.0 - smoothstep(0.35, 0.40, warp_v);
            let mid_step = 1.0 - smoothstep(0.55, 0.60, warp_v);
            let base_tier = 0.10 + 0.16 * mid_step + 0.22 * upper_step;

            // Deepened river glen funneling upper plateau runoff right across the escarpment cliffs!
            let glen_carve = (1.0 - smoothstep(0.015, 0.11, glen_dist)) * 0.11;

            // Organic winding Highland Loch basin nestled naturally in the lower strath (v ~ 0.68..0.84)
            let lx = (warp_u - 0.50) / 0.21;
            let ly = (warp_v - 0.74) / 0.10;
            let loch_r = (lx * lx + ly * ly).sqrt() + fbm(u * 2.8, v * 2.8, macro_p) * 0.34;
            let loch_basin = (1.0 - smoothstep(0.25, 1.05, loch_r)).powf(1.4) * 0.085;
            // Subtle glacial terminal moraine lip downstream of the loch (v ~ 0.85..0.95) so water naturally pools
            let moraine_lip = (-(warp_v - 0.89).powi(2) / (0.065 * 0.065)).exp()
                * (1.0 - smoothstep(0.16, 0.38, glen_dist))
                * 0.042;

            // Majestic Glencoe-style sharp flanking Highland Munros rising dramatically on west & east sides
            let flank_peaks = smoothstep(0.10, 0.38, glen_dist)
                * (0.56 * ridged_multifractal(u, v, crag_p, 2.25)
                    + 0.28 * swiss_turbulence(u, v, crag_p, 0.20))
                * (1.0 - 0.28 * smoothstep(0.76, 1.0, v));

            // Smooth wetland strath floor (zero pitted craters inside the valley & loch!)
            let valley_flat_mask = smoothstep(0.08, 0.28, glen_dist)
                * (1.0 - 0.72 * smoothstep(0.54, 0.90, v));
            let moor_undulation = (fbm(u, v, crag_p) * 0.5 + 0.5) * 0.050 * (0.20 + 0.80 * valley_flat_mask);
            let h_norm = (base_tier + flank_peaks + moor_undulation + moraine_lip - glen_carve - loch_basin).max(0.04);
            *cell = h_norm * relief_m;
        }
    });
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;

    #[test]
    fn tectonic_and_strata_produce_finite_varied_relief_and_hardness() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1400.0, BlendMode::Replace);
        apply_tectonic_voronoi(&mut hf, TectonicConfig::default());
        apply_domain_warp(&mut hf, FractalParams::default(), 0.12);
        apply_strata_terrace(&mut hf, StrataConfig::default());
        assert_eq!(hf.count_non_finite(), 0);
        let (lo, hi) = hf.elevation_range();
        assert!(hi - lo > 400.0, "insufficient relief: {lo}..{hi}");
        let h_min = hf.hardness.iter().copied().fold(f32::INFINITY, f32::min);
        let h_max = hf.hardness.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(h_max - h_min > 0.3, "hardness should stratify: {h_min}..{h_max}");
    }

    #[test]
    fn volcano_canyon_island_highland_are_clean_and_distinct() {
        for kind in 0..4 {
            let mut hf = HeightField::new(64, 64, WorldScale::default());
            match kind {
                0 => apply_volcano_caldera(&mut hf, VolcanoConfig::default()),
                1 => {
                    apply_fbm(&mut hf, FractalParams::default(), 1600.0, BlendMode::Replace);
                    apply_canyon_meander(&mut hf, CanyonMeanderConfig::default());
                }
                2 => {
                    apply_volcano_caldera(&mut hf, VolcanoConfig::default());
                    apply_island_archipelago(&mut hf, -180.0, -10.0, 0.35, 17);
                }
                _ => apply_highland_escarpment(&mut hf, 1150.0, 33),
            }
            assert_eq!(hf.count_non_finite(), 0);
            let (lo, hi) = hf.elevation_range();
            assert!(hi > lo + 50.0, "kind {kind} flat: {lo}..{hi}");
        }
    }
}
