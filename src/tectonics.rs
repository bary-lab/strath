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

/// Parameters for high-fidelity Mount Fuji / Mount St. Helens stratovolcano & caldera modeling
/// (`stratovolcano` / enhanced `volcano` with exponential concave flanks, caldera pit, optional flank
/// collapse breach notch, and radial tephra gullies).
#[derive(Debug, Clone, Copy)]
pub struct StratovolcanoConfig {
    /// Center X: `[0.0, 1.0]` = normalized UV, `> 1.0` = physical meters.
    pub x: f32,
    /// Center Y: `[0.0, 1.0]` = normalized UV, `> 1.0` = physical meters.
    pub y: f32,
    /// Base volcanic apron radius: `<= 1.0` = UV fraction of world size, `> 1.0` = physical meters (default `1200.0`).
    pub radius_m: f32,
    /// Rim peak height above surrounding datum in meters (default `1600.0`).
    pub height_m: f32,
    /// Caldera rim radius as a fraction of `radius_m` in `[0.08, 0.50]` (default `0.22`).
    pub caldera_ratio: f32,
    /// Vertical caldera collapse depth below rim in meters (default `350.0`).
    pub caldera_depth_m: f32,
    /// Optional Mount St. Helens-style directional flank breach angle in degrees (`0°` = +X East, `90°` = +Y South).
    pub breach_angle_deg: Option<f32>,
    /// Number of radial tephra erosion gullies carved into mid/lower slopes (default `16`).
    pub gullies: usize,
    pub seed: u32,
}

impl Default for StratovolcanoConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            radius_m: 1200.0,
            height_m: 1600.0,
            caldera_ratio: 0.22,
            caldera_depth_m: 350.0,
            breach_angle_deg: None,
            gullies: 16,
            seed: 42,
        }
    }
}

/// Shapes a high-fidelity stratovolcano onto `hf` with concave exponential flanks (Mount Fuji),
/// central steep-walled caldera (ready for Priority-Flood crater lakes), optional directional flank
/// collapse breach notch (Mount St. Helens), and radial tephra gullies.
#[inline(never)]
pub fn apply_stratovolcano(hf: &mut HeightField, cfg: StratovolcanoConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || cfg.height_m <= 0.0 || cfg.radius_m <= 0.0 {
        return;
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
    let radius_m = if cfg.radius_m <= 1.0 {
        (cfg.radius_m * world_m).max(16.0)
    } else {
        cfg.radius_m.max(16.0)
    };
    let height_m = cfg.height_m.max(1.0);
    let r_c = cfg.caldera_ratio.clamp(0.08, 0.50);
    let cal_depth = cfg.caldera_depth_m.clamp(0.0, height_m * 0.92);
    let breach_rad = cfg.breach_angle_deg.map(|d| d.to_radians());
    let gullies = cfg.gullies.min(64) as f32;

    let noise_p = FractalParams {
        freq: 3.4,
        octaves: 4,
        lacunarity: 2.08,
        gain: 0.50,
        seed: cfg.seed,
        tileable: hf.scale.tileable,
    };
    let phase_off = ((cfg.seed.wrapping_mul(2_654_435_761) >> 16) as f32 / 65535.0) * std::f32::consts::TAU;

    let inv_wm1 = world_m / (w - 1) as f32;
    let inv_hm1 = world_m / (h - 1) as f32;

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let wy = y as f32 * inv_hm1;
        let v = y as f32 / (h - 1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let wx = x as f32 * inv_wm1;
            let u = x as f32 / (w - 1) as f32;
            let dx = wx - cx_m;
            let dy = wy - cy_m;
            let dist_m = dx.hypot(dy);
            let r = dist_m / radius_m;
            if r > 1.45 {
                continue;
            }

            let ang = dy.atan2(dx);
            let n_org = fbm(u, v, noise_p);
            let r_eff = (r * (1.0 + 0.055 * n_org)).max(0.0);

            // 1. Concave exponential Mount Fuji flank profile (steep near rim, broad gentle apron)
            let base_elev = if r_eff >= r_c {
                let flank_u = ((r_eff - r_c) / (1.0 - r_c).max(0.1)).max(0.0);
                let concave = (-2.25 * flank_u).exp();
                let apron_fade = 1.0 - smoothstep(0.88, 1.38, r_eff);
                height_m * concave * apron_fade
            } else {
                // 2. Central steep-walled caldera collapse pit with flat crater floor
                let u_in = (r_eff / r_c).clamp(0.0, 1.0);
                let wall = smoothstep(0.32, 1.0, u_in.powf(2.2));
                (height_m - cal_depth) + wall * cal_depth
            };

            // 3. Radial tephra gullies carved into mid/lower slopes (keeping caldera rim intact)
            let gully_cut = if gullies > 0.5 && r_eff > r_c * 1.08 {
                let flank_band = smoothstep(r_c * 1.08, r_c * 1.42, r_eff)
                    * (1.0 - smoothstep(0.75, 1.25, r_eff));
                let warped_ang = ang + 0.14 * n_org + phase_off;
                let g1 = (1.0 - (warped_ang * gullies * 0.5).sin().abs()).powi(3);
                let g2 = (1.0 - (warped_ang * gullies * 0.25 + 1.1).cos().abs()).powi(3);
                flank_band * (0.65 * g1 + 0.35 * g2) * height_m * 0.065
            } else {
                0.0
            };

            let mut volcano_h = (base_elev - gully_cut).max(0.0);

            // 4. Optional Mount St. Helens directional flank breach notch draining the caldera
            if let Some(b_ang) = breach_rad
                && r_eff > r_c * 0.18
            {
                let d_ang = (ang - b_ang).sin().atan2((ang - b_ang).cos()).abs();
                let notch_w = 0.24 + 0.14 * smoothstep(r_c, 0.95, r_eff);
                if d_ang < notch_w {
                    let ang_w = 1.0 - smoothstep(0.0, notch_w, d_ang);
                    let rad_w = smoothstep(r_c * 0.18, r_c * 0.65, r_eff)
                        * (1.0 - smoothstep(0.95, 1.35, r_eff));
                    // Lower breach chute floor strictly below caldera bottom so crater lake drains out
                    let chute_t = ((r_eff - r_c) / (1.0 - r_c).max(0.1)).max(0.0);
                    let breach_floor = ((height_m - cal_depth * 1.18) * (-2.6 * chute_t).exp()).max(0.0);
                    let cut_amt = (volcano_h - breach_floor).max(0.0) * ang_w * rad_w;
                    volcano_h -= cut_amt;
                }
            }

            *cell += volcano_h;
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
    crate::parallel::sort_f32_asc(&mut rim_samples);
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

/// Configuration for physically driven karst limestone dissolution sinkholes & karren fissures (`karst_dissolve`).
#[derive(Debug, Clone, Copy)]
pub struct KarstConfig {
    /// Number of doline / cenote collapse sinkholes to nucleate (default `24`).
    pub count: usize,
    /// Mean sinkhole radius in meters (default `80.0`).
    pub radius_m: f32,
    /// Maximum vertical limestone dissolution drop in meters (strict upper bound; default `35.0`).
    pub depth_m: f32,
    /// Sinkhole wall steepness exponent (`1.0` = shallow bowl, `2.5` = steep cenote walls + flat floor).
    pub steepness: f32,
    /// Directional limestone joint karren fissure intensity in `[0.0, 1.0]` (default `0.35`).
    pub fissures: f32,
    pub seed: u32,
}

impl Default for KarstConfig {
    fn default() -> Self {
        Self {
            count: 24,
            radius_m: 80.0,
            depth_m: 35.0,
            steepness: 2.5,
            fissures: 0.35,
            seed: 42,
        }
    }
}

/// Carves physically grounded karst limestone doline/cenote sinkholes biased toward gentler
/// high-flow plateaus plus directional limestone joint karren fissures, strictly bounded by `cfg.depth_m`.
#[inline(never)]
pub fn apply_karst_dissolve(hf: &mut HeightField, cfg: KarstConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 4 || h < 4 || cfg.count == 0 || cfg.depth_m <= 0.0 || cfg.radius_m <= 0.0 {
        return;
    }

    let world_m = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let count = cfg.count.clamp(1, 512);
    let base_r = cfg.radius_m.clamp(cell_m * 1.5, world_m * 0.35);
    let max_depth = cfg.depth_m.max(0.0);
    let steepness = cfg.steepness.clamp(0.6, 8.0);
    let fissure_amp = cfg.fissures.clamp(0.0, 1.0) * max_depth * 0.22;

    // Deterministic SplitMix64 PRNG
    let mut state = (cfg.seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x517C_C1B7_2722_0A95);
    let mut next_f32 = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    };

    // Margin keeps sinkhole rims strictly interior so depressions form genuine closed basins
    let margin = (base_r * 1.15).max(cell_m * 2.0).min(world_m * 0.40);
    let span = (world_m - 2.0 * margin).max(cell_m);

    // Nucleate sinkholes with slope & flow accumulation bias plus soft non-overlap repulsion
    #[derive(Clone, Copy)]
    struct Doline {
        cx_m: f32,
        cy_m: f32,
        rx_m: f32,
        ry_m: f32,
        cos_a: f32,
        sin_a: f32,
        depth_m: f32,
    }

    let mut dolines: Vec<Doline> = Vec::with_capacity(count);
    for _ in 0..count {
        let mut best_pos = [margin + next_f32() * span, margin + next_f32() * span];
        let mut best_score = f32::NEG_INFINITY;
        for _ in 0..10 {
            let cx = margin + next_f32() * span;
            let cy = margin + next_f32() * span;
            let gx = ((cx / world_m) * (w - 1) as f32).round() as usize;
            let gy = ((cy / world_m) * (h - 1) as f32).round() as usize;
            let gx = gx.min(w - 1);
            let gy = gy.min(h - 1);
            let idx = gy * w + gx;
            let slope_deg = hf.slope_rad(gx, gy).to_degrees();
            let flow_boost = 1.0 + 0.30 * hf.flow[idx].ln_1p();
            let flat_pref = 1.0 / (1.0 + (slope_deg / 14.0).powi(2));

            let mut min_d = f32::INFINITY;
            for d in &dolines {
                let dist = (cx - d.cx_m).hypot(cy - d.cy_m);
                if dist < min_d {
                    min_d = dist;
                }
            }
            let sep_pen = if min_d < base_r * 1.15 {
                0.25 + 0.75 * (min_d / (base_r * 1.15))
            } else {
                1.0
            };
            let score = flat_pref * flow_boost * sep_pen;
            if score > best_score {
                best_score = score;
                best_pos = [cx, cy];
            }
        }
        let r_scale = 0.72 + next_f32() * 0.56;
        let aspect = 0.84 + next_f32() * 0.32;
        let ang = next_f32() * std::f32::consts::TAU;
        let (sin_a, cos_a) = ang.sin_cos();
        let d_m = (0.68 + next_f32() * 0.32) * max_depth;
        dolines.push(Doline {
            cx_m: best_pos[0],
            cy_m: best_pos[1],
            rx_m: base_r * r_scale * aspect,
            ry_m: base_r * r_scale / aspect,
            cos_a,
            sin_a,
            depth_m: d_m,
        });
    }

    let rim_noise = FractalParams {
        freq: 4.5,
        octaves: 3,
        lacunarity: 2.05,
        gain: 0.5,
        seed: cfg.seed.wrapping_add(313),
        tileable: hf.scale.tileable,
    };
    let joint_a1 = (next_f32() * std::f32::consts::PI).sin_cos();
    let joint_a2 = (next_f32() * std::f32::consts::PI + 1.35).sin_cos();

    let inv_wm1 = world_m / (w - 1) as f32;
    let inv_hm1 = world_m / (h - 1) as f32;
    let n = w * h;
    let mut drops = vec![0.0f32; n];
    let mut floor_sed = vec![0.0f32; n];
    let dol_ref = &dolines;

    // Pack [total_drop, floor_sediment_deposit] in parallel rows
    let mut pairs = vec![[0.0f32; 2]; n];
    par_for_each_row_mut(&mut pairs, w, |y, row| {
        let wy = y as f32 * inv_hm1;
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, dst) in row.iter_mut().enumerate() {
            let wx = x as f32 * inv_wm1;
            let u = x as f32 / (w - 1).max(1) as f32;
            let n_rim = fbm(u, v, rim_noise);

            let mut max_sink_drop = 0.0f32;
            let mut floor_weight = 0.0f32;
            for d in dol_ref {
                let dx = wx - d.cx_m;
                let dy = wy - d.cy_m;
                let bound = d.rx_m.max(d.ry_m) * 1.25;
                if dx.abs() > bound || dy.abs() > bound {
                    continue;
                }
                let lx = (dx * d.cos_a + dy * d.sin_a) / d.rx_m.max(1.0);
                let ly = (-dx * d.sin_a + dy * d.cos_a) / d.ry_m.max(1.0);
                let r_norm = (lx.hypot(ly) * (1.0 + 0.14 * n_rim)).max(0.0);
                if r_norm < 1.0 {
                    // Steep-walled cenote/doline funnel with flat collapsed sediment floor
                    let shaped = r_norm.powf(steepness);
                    let prof = 1.0 - smoothstep(0.16, 1.0, shaped);
                    let drop_k = prof * d.depth_m;
                    if drop_k > max_sink_drop {
                        max_sink_drop = drop_k;
                        floor_weight = 1.0 - smoothstep(0.0, 0.45, shaped);
                    }
                }
            }

            // Directional limestone karren joint fissures (subtle narrow solution grooves)
            let fissure_drop = if fissure_amp > 1e-4 {
                let edge_fade = smoothstep(0.0, 0.06, u)
                    * smoothstep(0.0, 0.06, 1.0 - u)
                    * smoothstep(0.0, 0.06, v)
                    * smoothstep(0.0, 0.06, 1.0 - v);
                let p1 = (wx * joint_a1.1 + wy * joint_a1.0) / (base_r * 0.42) + n_rim * 0.85;
                let p2 = (wx * joint_a2.1 + wy * joint_a2.0) / (base_r * 0.58) - n_rim * 0.70;
                let g1 = (1.0 - p1.sin().abs()).powi(7);
                let g2 = (1.0 - p2.sin().abs()).powi(7);
                fissure_amp * edge_fade * g1.max(g2 * 0.72)
            } else {
                0.0
            };

            let total_drop = (max_sink_drop + fissure_drop).min(max_depth);
            let sed = floor_weight * max_sink_drop * 0.08;
            *dst = [total_drop, sed];
        }
    });

    for (i, [drop, sed]) in pairs.into_iter().enumerate() {
        drops[i] = drop;
        floor_sed[i] = sed;
    }

    for i in 0..n {
        let drop = drops[i];
        if drop > 1e-5 {
            let from_sed = drop.min(hf.sediment[i]);
            hf.sediment[i] -= from_sed;
            hf.bedrock[i] -= drop - from_sed;
            hf.wear[i] += drop;
            // Re-deposit thin collapsed talus floor sediment without raising total elevation above drop bound
            let add_s = floor_sed[i].min(drop * 0.20);
            hf.bedrock[i] -= add_s;
            hf.sediment[i] += add_s;
        }
    }
}

/// Configuration for Asymmetric Aeolian Barchan / Transverse Sand Dunes (`sand_dunes`).
#[derive(Debug, Clone, Copy)]
pub struct SandDunesConfig {
    /// Meteorological direction wind blows **FROM** in degrees (`270°` = West wind pushing dunes East `+X`).
    pub azimuth_deg: f32,
    /// Crest-to-crest dune wavelength in meters (default `180.0`).
    pub wavelength_m: f32,
    /// Maximum dune crest height in meters (default `28.0`).
    pub height_m: f32,
    /// Crest asymmetry fraction in `[0.55, 0.90]` (`0.72` = 72% gentle windward stoss + 28% steep leeward slip face).
    pub asymmetry: f32,
    /// Barchan crescentic horn curvature & lateral modulation in `[0.0, 1.0]` (`0.0` = transverse, `0.45` = barchanoid).
    pub barchan: f32,
    /// Deterministic ridge sinuosity seed (default `42`).
    pub seed: u32,
}

impl Default for SandDunesConfig {
    fn default() -> Self {
        Self {
            azimuth_deg: 270.0,
            wavelength_m: 180.0,
            height_m: 28.0,
            asymmetry: 0.72,
            barchan: 0.45,
            seed: 42,
        }
    }
}

/// Sculpts asymmetric aeolian barchan & transverse sand dunes aligned with prevailing wind `azimuth_deg`:
/// gentle windward stoss slopes rising to sharp crests followed by steep angle-of-repose leeward
/// slip faces, depositing loose wind-blown sand into the terrain `sediment` layer.
#[inline(never)]
pub fn apply_sand_dunes(hf: &mut HeightField, cfg: SandDunesConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || cfg.height_m <= 0.0 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let wl = cfg.wavelength_m.clamp(cell_m * 4.0, world * 2.0);
    let dh = cfg.height_m.clamp(0.1, 400.0);
    let asym = cfg.asymmetry.clamp(0.55, 0.90);
    let barchan = cfg.barchan.clamp(0.0, 1.0);
    let sea = hf.scale.sea_level_m;

    // Wind travel vector `w_to` (downwind direction): West wind (270°) pushes sand toward +X East (1, 0)
    let az_rad = cfg.azimuth_deg.to_radians();
    let w_to_x = -az_rad.sin();
    let w_to_y = az_rad.cos();
    let w_cr_x = az_rad.cos();
    let w_cr_y = az_rad.sin();

    let cx = world * 0.5;
    let cy = world * 0.5;
    let phase_off = ((cfg.seed.wrapping_mul(1664525) & 0xFFFF) as f32) / 65536.0;
    let ripple_p = FractalParams {
        freq: 2.2,
        octaves: 3,
        lacunarity: 2.05,
        gain: 0.48,
        seed: cfg.seed.wrapping_add(733),
        tileable: hf.scale.tileable,
    };

    let mut sand_add = vec![0.0f32; n];
    let inv_w = 1.0 / (w - 1).max(1) as f32;
    let inv_h = 1.0 / (h - 1).max(1) as f32;

    par_for_each_row_mut(&mut sand_add, w, |y, row| {
        let wy = y as f32 * cell_m;
        let vn = y as f32 * inv_h;
        for (x, dst) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let z = hf.bedrock[i] + hf.sediment[i];
            if !z.is_finite() || z <= sea {
                *dst = 0.0;
                continue;
            }
            let wx = x as f32 * cell_m;
            let dx = wx - cx;
            let dy = wy - cy;
            let u_m = dx * w_to_x + dy * w_to_y;
            let v_m = dx * w_cr_x + dy * w_cr_y;

            // Barchan crescentic horn bowing (center bows slightly upwind, horns sweep downwind)
            let v_cell = v_m / (wl * 1.45);
            let v_frac = (2.0 * (v_cell - v_cell.round())).abs().clamp(0.0, 1.0);
            let bow = barchan * 0.34 * (1.0 - v_frac.powf(1.65));
            let horn_env = 1.0 - 0.38 * barchan * (0.5 - 0.5 * (std::f32::consts::TAU * v_cell).cos());

            // Subtle deterministic crest sinuosity preserving sharp asymmetric slip face
            let sinuosity = fbm(x as f32 * inv_w, vn, ripple_p) * (0.10 + 0.14 * barchan);
            let phi = (u_m / wl + bow + sinuosity + phase_off).rem_euclid(1.0);

            // Asymmetric smooth dune cross-section:
            // [0, asym) = gentle windward stoss slope; [asym, 1) = steep leeward slip face
            let prof = if phi < asym {
                let t = phi / asym;
                0.5 - 0.5 * (std::f32::consts::PI * t).cos()
            } else {
                let t = (phi - asym) / (1.0 - asym).max(1e-4);
                0.5 + 0.5 * (std::f32::consts::PI * t).cos()
            };

            *dst = dh * horn_env * prof;
        }
    });

    for (i, &ds) in sand_add.iter().enumerate() {
        if ds > 0.0 {
            hf.deposit_cell(i, ds);
        }
    }
}

/// Configuration for Differential-Weathering Mesa & Canyon Caprock Strata (`mesa_strata`).
#[derive(Debug, Clone, Copy)]
pub struct MesaStrataConfig {
    /// Number of alternating sandstone-caprock / shale-slope strata bands across relief (default `5`).
    pub layers: u32,
    /// Caprock bench & vertical cliff prominence in `[0.05, 1.0]` (default `0.75`).
    pub caprock: f32,
    /// Cliff-wall sigmoid steepness (`>= 1.0`, default `4.0`).
    pub sharpness: f32,
    /// Geological bedding dip slope along +X in m/m (`0.0` = horizontal mesa, non-zero = tilted cuesta).
    pub dip_x: f32,
    /// Geological bedding dip slope along +Y in m/m.
    pub dip_y: f32,
    /// Deterministic bedding-plane undulation seed (`0` = pure geometric strata, default `42`).
    pub seed: u32,
}

impl Default for MesaStrataConfig {
    fn default() -> Self {
        Self {
            layers: 5,
            caprock: 0.75,
            sharpness: 4.0,
            dip_x: 0.0,
            dip_y: 0.0,
            seed: 42,
        }
    }
}

/// Applies Grand Canyon / Monument Valley differential-weathering sedimentary rock strata:
/// transforms continuous slopes into alternating flat resistant caprock benches, crisp vertical
/// sandstone cliffs, and soft shale talus aprons (updating `bedrock` and `hardness` layers),
/// with optional stratigraphic dip `(dip_x, dip_y)` for asymmetrical cuesta escarpments.
#[inline(never)]
pub fn apply_mesa_strata(hf: &mut HeightField, cfg: MesaStrataConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return;
    }

    let (lo, hi) = hf.elevation_range();
    let span = hi - lo;
    if span < 1.0 {
        return;
    }

    let layers = cfg.layers.clamp(1, 32) as f32;
    let cap = cfg.caprock.clamp(0.05, 1.0);
    let ks = cfg.sharpness.clamp(1.0, 16.0) * 2.4;
    let dip_x = cfg.dip_x.clamp(-0.5, 0.5);
    let dip_y = cfg.dip_y.clamp(-0.5, 0.5);
    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let cx = world * 0.5;
    let cy = world * 0.5;
    let inv_w = 1.0 / (w - 1).max(1) as f32;
    let inv_h = 1.0 / (h - 1).max(1) as f32;

    // Exact C-infinity monotonic caprock transfer on [0, 1]: flat bench [0..0.5], steep cliff around 0.62
    let c0 = 0.62f32;
    let t_lo = (-ks * c0).tanh();
    let t_hi = (ks * (1.0 - c0)).tanh();
    let inv_t = 1.0 / (t_hi - t_lo).max(1e-5);
    let bed_amp = if cfg.seed == 0 {
        0.0
    } else {
        (span / layers) * 0.06
    };
    let bed_p = FractalParams {
        freq: 1.8,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.45,
        seed: cfg.seed.wrapping_add(911),
        tileable: hf.scale.tileable,
    };

    let heights = hf.combined_heights();
    let mut new_h = vec![0.0f32; n];
    let mut new_hard = vec![0.5f32; n];

    for y in 0..h {
        let wy = y as f32 * cell_m;
        let vn = y as f32 * inv_h;
        for x in 0..w {
            let i = y * w + x;
            let z = heights[i];
            if !z.is_finite() {
                new_h[i] = lo;
                new_hard[i] = hf.hardness[i];
                continue;
            }
            let wx = x as f32 * cell_m;
            let dip_off = dip_x * (wx - cx) + dip_y * (wy - cy);
            let bed_off = if bed_amp > 0.0 {
                fbm(x as f32 * inv_w, vn, bed_p) * bed_amp
            } else {
                0.0
            };
            let z_s = z - dip_off + bed_off;
            let s = ((z_s - lo) / span) * layers;
            let k = s.floor();
            let f = (s - k).clamp(0.0, 1.0);
            let stepped = (((ks * (f - c0)).tanh() - t_lo) * inv_t).clamp(0.0, 1.0);
            let f_out = f * (1.0 - cap) + stepped * cap;

            // Derivative of stepped curve encodes rock resistance: cliffs = hard caprock, benches = softer shale
            let sech = 1.0 / (ks * (f - c0)).cosh();
            let cliff_fac = (sech * sech).clamp(0.0, 1.0);
            new_hard[i] = (0.28 + 0.64 * cliff_fac).clamp(0.15, 0.96);

            let z_s_new = lo + ((k + f_out) / layers) * span;
            new_h[i] = z_s_new + dip_off - bed_off;
        }
    }

    for ((bed, &nh), &oh) in hf.bedrock.iter_mut().zip(new_h.iter()).zip(heights.iter()) {
        *bed += nh - oh;
    }
    hf.hardness.copy_from_slice(&new_hard);
}

/// Configuration for Complex Planetary Impact Crater & Central Rebound Peak (`impact_crater`).
#[derive(Debug, Clone, Copy)]
pub struct ImpactCraterConfig {
    /// Crater center X (`0.0..=1.0` normalized UV, or `> 1.0` physical meters; default `0.5`).
    pub x: f32,
    /// Crater center Y (`0.0..=1.0` normalized UV, or `> 1.0` physical meters; default `0.5`).
    pub y: f32,
    /// Crater rim radius $R$ in meters (default `600.0`).
    pub radius_m: f32,
    /// Excavation depth below ambient datum in meters (default `180.0`).
    pub depth_m: f32,
    /// Structural rim uplift height above ambient datum in meters (default `65.0`).
    pub rim_height_m: f32,
    /// Central rebound peak height as a fraction of `depth_m` (`0.0` = simple bowl, `0.35` = complex crater).
    pub central_peak: f32,
    /// Radial ejecta blanket & ray amplitude in `[0.0, 1.5]` (default `0.4`).
    pub ejecta: f32,
    /// Deterministic rim & ejecta ray seed (default `42`).
    pub seed: u32,
}

impl Default for ImpactCraterConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            radius_m: 600.0,
            depth_m: 180.0,
            rim_height_m: 65.0,
            central_peak: 0.35,
            ejecta: 0.4,
            seed: 42,
        }
    }
}

/// Sculpts a planetary impact crater: excavated parabolic cavity, optional complex-crater central
/// rebound peak (`central_peak > 0`) & terraced inner rim wall, uplifted circular rim crest, and
/// power-law radial ejecta blanket (`u^-3`) with ejecta ray modulation.
#[inline(never)]
pub fn apply_impact_crater(hf: &mut HeightField, cfg: ImpactCraterConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || cfg.radius_m <= 1.0 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let cx = if (0.0..=1.0).contains(&cfg.x) {
        cfg.x * world
    } else {
        cfg.x.clamp(0.0, world)
    };
    let cy = if (0.0..=1.0).contains(&cfg.y) {
        cfg.y * world
    } else {
        cfg.y.clamp(0.0, world)
    };
    let rad = cfg.radius_m.clamp(cell_m * 2.0, world * 0.9);
    let depth = cfg.depth_m.clamp(1.0, 4000.0);
    let rim_h = cfg.rim_height_m.clamp(0.0, 2000.0);
    let cpeak = cfg.central_peak.clamp(0.0, 0.90);
    let ejecta = cfg.ejecta.clamp(0.0, 1.5);
    let outer_u = 2.6f32;
    let phase = ((cfg.seed.wrapping_mul(2654435761) & 0xFFFF) as f32 / 65536.0) * std::f32::consts::TAU;

    let mut deltas = vec![0.0f32; n];
    par_for_each_row_mut(&mut deltas, w, |y, row| {
        let wy = y as f32 * cell_m;
        let dy = wy - cy;
        for (x, dst) in row.iter_mut().enumerate() {
            let wx = x as f32 * cell_m;
            let dx = wx - cx;
            let r = dx.hypot(dy);
            let u = r / rad;
            if u >= outer_u {
                *dst = 0.0;
                continue;
            }
            let ang = dy.atan2(dx) + phase;
            // Subtle deterministic rim irregularity & radial ejecta rays
            let rim_var = 1.0 + 0.04 * (3.0 * ang).sin() + 0.03 * (7.0 * ang + 1.1).cos();
            let u_eff = u / rim_var;

            let dz = if u_eff < 1.0 {
                // Excavated parabolic cavity rising cleanly to uplifted rim crest at u = 1.0
                let bowl = -depth + (depth + rim_h) * u_eff.powf(2.15);
                // Complex crater central rebound uplift peak (strictly zero when cpeak == 0)
                let uplift = if cpeak > 0.0 {
                    let peak_h = cpeak * depth * (-(u_eff / 0.17).powi(2)).exp();
                    // Subtle inner-wall slump terrace ring near u ~ 0.80
                    let terrace = 0.035 * depth * cpeak * (-(u_eff - 0.80).powi(2) / 0.008).exp();
                    peak_h + terrace
                } else {
                    0.0
                };
                bowl + uplift
            } else {
                // Classic planetary power-law rim & ejecta blanket decay (u^-3) with smooth taper
                let decay = u_eff.powf(-3.0);
                let taper = 1.0 - smoothstep(1.95, outer_u, u_eff);
                let ray = if ejecta > 0.0 {
                    let rpat = 0.5 + 0.30 * (9.0 * ang).sin() + 0.20 * (15.0 * ang + 0.7).cos();
                    1.0 + ejecta * 0.55 * rpat * (-(u_eff - 1.0) * 1.1).exp()
                } else {
                    1.0
                };
                rim_h * decay * ray * taper
            };
            *dst = dz;
        }
    });

    for (i, &dz) in deltas.iter().enumerate() {
        if dz < 0.0 {
            let rem = -dz;
            let take_sed = hf.sediment[i].min(rem);
            hf.sediment[i] -= take_sed;
            hf.bedrock[i] -= rem - take_sed;
            hf.wear[i] += rem;
        } else if dz > 0.0 {
            hf.deposit_cell(i, dz);
        }
    }
}

/// Configuration for Arid Badlands / Danxia Dense Knife-Ridge Rill Erosion (`badlands`).
#[derive(Debug, Clone, Copy)]
pub struct BadlandsConfig {
    /// Dominant knife-ridge & rill spacing in meters (default `120.0`).
    pub scale_m: f32,
    /// Maximum gully incision depth in meters (default `45.0`).
    pub depth_m: f32,
    /// Ridge-fin sharpness exponent (`1.0..=6.0`, default `3.0`).
    pub sharpness: f32,
    /// Secondary branching micro-rill weight in `[0.0, 1.0]` (default `0.65`).
    pub rills: f32,
    /// Deterministic rill-network seed (default `42`).
    pub seed: u32,
}

impl Default for BadlandsConfig {
    fn default() -> Self {
        Self {
            scale_m: 120.0,
            depth_m: 45.0,
            sharpness: 3.0,
            rills: 0.65,
            seed: 42,
        }
    }
}

/// Sculpts South Dakota Badlands / Zhangye Danxia geomorphology: etches high-density branching
/// sharp knife-ridges and rib-like rill gullies across moderate slopes while stiffening resistant
/// crest fins in `hf.hardness`.
#[inline(never)]
pub fn apply_badlands(hf: &mut HeightField, cfg: BadlandsConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || cfg.depth_m <= 0.1 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let scale_m = cfg.scale_m.clamp(cell_m * 2.0, world);
    let depth = cfg.depth_m.clamp(0.5, 500.0);
    let sharp = cfg.sharpness.clamp(1.0, 6.0);
    let rills_w = cfg.rills.clamp(0.0, 1.0);
    let sea = hf.scale.sea_level_m;
    let base_freq = (world / scale_m).clamp(1.0, 96.0);

    let p_warp = FractalParams {
        freq: (base_freq * 0.45).max(1.0),
        octaves: 3,
        lacunarity: 2.1,
        gain: 0.5,
        seed: cfg.seed.wrapping_add(17),
        tileable: hf.scale.tileable,
    };
    let p_main = FractalParams {
        freq: base_freq,
        octaves: 3,
        lacunarity: 2.15,
        gain: 0.50,
        seed: cfg.seed.wrapping_add(97),
        tileable: hf.scale.tileable,
    };
    let p_micro = FractalParams {
        freq: (base_freq * 2.35).min(192.0),
        octaves: 2,
        lacunarity: 2.0,
        gain: 0.48,
        seed: cfg.seed.wrapping_add(311),
        tileable: hf.scale.tileable,
    };

    let heights = hf.combined_heights();
    let mut cuts = vec![0.0f32; n];
    let mut crest_sig = vec![0.0f32; n];
    let inv_w = 1.0 / (w - 1).max(1) as f32;
    let inv_h = 1.0 / (h - 1).max(1) as f32;
    let inv_2l = 1.0 / (2.0 * cell_m);

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let vn = y as f32 * inv_h;
        for x in 0..w {
            let i = y * w + x;
            let z = heights[i];
            if !z.is_finite() || z <= sea {
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let gx = (heights[y * w + xp] - heights[y * w + xm]) * inv_2l;
            let gy = (heights[yp * w + x] - heights[ym * w + x]) * inv_2l;
            let slope_mag = gx.hypot(gy);
            let slope_deg = slope_mag.atan().to_degrees();

            // Active across moderate badlands hillslopes (6°..50°), with gentle pediment base factor
            let slope_env = if slope_deg < 4.0 {
                0.28 + 0.72 * (slope_deg / 4.0)
            } else {
                (1.0 - smoothstep(46.0, 68.0, slope_deg)).max(0.20)
            };

            let un = x as f32 * inv_w;
            // Domain warp aligned gently with local downslope vector to form branching dendritic rills
            let (dir_x, dir_y) = if slope_mag > 1e-4 {
                (gx / slope_mag, gy / slope_mag)
            } else {
                (
                    std::f32::consts::FRAC_1_SQRT_2,
                    std::f32::consts::FRAC_1_SQRT_2,
                )
            };
            let wv = fbm(un, vn, p_warp) * (0.22 / base_freq.max(1.0));
            let wu = un + wv * dir_y;
            let wv_y = vn - wv * dir_x;

            // Knife-ridge billow/ridged profile: 1.0 at razor crest, 0.0 at incised V-gully floor
            let n1 = fbm(wu, wv_y, p_main).abs().clamp(0.0, 1.0);
            let fin1 = (1.0 - n1).powf(sharp);
            let n2 = fbm(wu + 0.13 * dir_x, wv_y + 0.13 * dir_y, p_micro)
                .abs()
                .clamp(0.0, 1.0);
            let fin2 = (1.0 - n2).powf((sharp * 0.85).max(1.2));

            let ridge = (fin1 * (1.0 - 0.42 * rills_w) + fin2 * (0.42 * rills_w)).clamp(0.0, 1.0);
            let gully = (1.0 - ridge) * slope_env;
            cuts[i] = (depth * gully).clamp(0.0, depth);
            crest_sig[i] = ridge * slope_env;
        }
    }

    for i in 0..n {
        let cut = cuts[i];
        if cut > 1e-4 {
            let take_sed = hf.sediment[i].min(cut);
            hf.sediment[i] -= take_sed;
            hf.bedrock[i] -= cut - take_sed;
            hf.wear[i] += cut;
        }
        if crest_sig[i] > 0.35 {
            hf.hardness[i] = (hf.hardness[i] + 0.20 * crest_sig[i]).clamp(0.15, 0.96);
        }
    }
}

/// Configuration for terrain-routed viscous basalt lava flow (`lava_flow`).
#[derive(Debug, Clone, Copy)]
pub struct LavaFlowConfig {
    /// Vent X coordinate (`<= 1.0` normalized UV in `[0, 1]`, or meters if `> 1.0`; default `0.5`).
    pub x: f32,
    /// Vent Y coordinate (`<= 1.0` normalized UV in `[0, 1]`, or meters if `> 1.0`; default `0.5`).
    pub y: f32,
    /// Total erupted lava volume in cubic meters (default `2_000_000.0` m³).
    pub volume_m3: f32,
    /// Characteristic cooled basalt lobe thickness in meters (default `18.0` m).
    pub thickness_m: f32,
    /// Rheological viscosity in `[0.05, 0.98]` (`0.2` runny pahoehoe, `0.8` thick aa; default `0.6`).
    pub viscosity: f32,
    /// Number of cellular flow & cooling iterations (default `60`).
    pub steps: u32,
    pub seed: u32,
}

impl Default for LavaFlowConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            volume_m3: 2_000_000.0,
            thickness_m: 18.0,
            viscosity: 0.6,
            steps: 60,
            seed: 42,
        }
    }
}

/// Physical telemetry returned by [`apply_lava_flow`].
#[derive(Debug, Clone, Copy)]
pub struct LavaFlowResult {
    /// Vent world coordinates `[x_m, y_m]`.
    pub vent_m: [f32; 2],
    /// Total solidified basalt volume added to bedrock in cubic meters (strictly mass-conserving).
    pub added_volume_m3: f64,
    /// Peak solidified lava thickness in meters.
    pub max_thickness_m: f32,
    /// Area covered by solidified lava (`>= 0.05 m`) in km².
    pub covered_area_km2: f64,
    /// Maximum downslope runout distance from vent in meters.
    pub runout_m: f32,
    /// Number of grid cells covered by solidified lava.
    pub covered_cells: usize,
}

#[inline]
fn lava_cell_jitter(x: usize, y: usize, dir: usize, seed: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((y as u32).wrapping_mul(668_265_263))
        .wrapping_add((dir as u32).wrapping_mul(2_246_822_519))
        .wrapping_add(seed.wrapping_mul(326_648_991));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    ((h & 0xFFFF) as f32 / 32_767.5) - 1.0
}

/// Routes a mass-conserving Bingham-plastic viscous lava flow down real topography from a vent,
/// cooling with time and distance into steep-margined, flat-topped basalt tongues that raise
/// `hf.bedrock` and harden `hf.hardness`. Returns telemetry and a normalized `[0, 1]` lava mask.
#[inline(never)]
pub fn apply_lava_flow(hf: &mut HeightField, cfg: LavaFlowConfig) -> (LavaFlowResult, crate::mask::MaskField) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let empty_mask = crate::mask::MaskField {
        width: w,
        height: h,
        values: vec![0.0; n],
    };
    if w < 3 || h < 3 || !cfg.volume_m3.is_finite() || cfg.volume_m3 <= 0.0 {
        return (
            LavaFlowResult {
                vent_m: [0.0, 0.0],
                added_volume_m3: 0.0,
                max_thickness_m: 0.0,
                covered_area_km2: 0.0,
                runout_m: 0.0,
                covered_cells: 0,
            },
            empty_mask,
        );
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let cell_area = (cell_m as f64) * (cell_m as f64);

    let to_grid = |v: f32, dim: usize| -> usize {
        let u = if (0.0..=1.0).contains(&v) {
            v
        } else {
            (v / world).clamp(0.0, 1.0)
        };
        ((u * (dim - 1) as f32).round() as usize).min(dim - 1)
    };
    let vx = to_grid(cfg.x, w);
    let vy = to_grid(cfg.y, h);
    let vent_idx = vy * w + vx;

    let steps = cfg.steps.clamp(4, 400);
    let visc = cfg.viscosity.clamp(0.05, 0.98);
    let thick = cfg.thickness_m.clamp(0.5, 250.0);
    let base_yield = thick * (0.16 + 0.68 * visc);
    let flow_rate = (0.52 * (1.0 - 0.55 * visc)).clamp(0.14, 0.48);

    let base_h = hf.combined_heights();
    let target_h_sum = (cfg.volume_m3 as f64 / cell_area) as f32;
    let feed_steps = (steps / 3).clamp(1, 24);
    let inject_per_step = target_h_sum / feed_steps as f32;

    let mut lava = vec![0.0f32; n];
    let mut delta = vec![0.0f32; n];

    const NB8: [(isize, isize, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (1, 1, std::f32::consts::SQRT_2),
    ];
    let wi = w as isize;
    let hi = h as isize;

    for step in 0..steps {
        if step < feed_steps {
            lava[vent_idx] += inject_per_step;
        }
        let cool = step as f32 / steps as f32;
        delta.fill(0.0);

        for y in 0..h {
            let row_off = y * w;
            let yi = y as isize;
            for x in 0..w {
                let i = row_off + x;
                let li = lava[i];
                if li <= 1e-4 {
                    continue;
                }
                let zi = base_h[i];
                let surf_i = zi + li;
                let d_vent = ((x as f32 - vx as f32).hypot(y as f32 - vy as f32)) * cell_m;
                let dist_cool = 1.0 + 0.35 * (d_vent / (world * 0.35)).min(1.5);
                let local_yield = base_yield * (0.28 + 0.72 * cool) * dist_cool;

                let mut weights = [0.0f32; 8];
                let mut targets = [usize::MAX; 8];
                let mut sum_w = 0.0f32;
                let mut max_dh = 0.0f32;
                let mut max_tan = 0.0f32;
                let xi = x as isize;

                // Prefer draining toward lower/level bedrock before allowing rim spillover
                let mut has_downhill_bed = false;
                for &(ox, oy, _) in &NB8 {
                    let nx = xi + ox;
                    let ny = yi + oy;
                    if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                        continue;
                    }
                    let ni = (ny as usize) * w + (nx as usize);
                    if base_h[ni] <= zi + 0.05 && base_h[ni] + lava[ni] < surf_i - 1e-4 {
                        has_downhill_bed = true;
                        break;
                    }
                }

                for (k, &(ox, oy, d_scale)) in NB8.iter().enumerate() {
                    let nx = xi + ox;
                    let ny = yi + oy;
                    if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                        continue;
                    }
                    let ni = (ny as usize) * w + (nx as usize);
                    let zn = base_h[ni];
                    let ln = lava[ni];
                    let surf_n = zn + ln;
                    let dh = surf_i - surf_n;
                    if dh <= 1e-4 {
                        continue;
                    }
                    if zn > zi + 0.05 && (has_downhill_bed || (ln <= 1e-5 && surf_i < zn + local_yield * 0.5)) {
                        continue;
                    }
                    let tan_k = dh / (d_scale * cell_m);
                    if dh > max_dh {
                        max_dh = dh;
                    }
                    if tan_k > max_tan {
                        max_tan = tan_k;
                    }
                    let jitter = 1.0 + 0.08 * lava_cell_jitter(x, y, k, cfg.seed);
                    let wk = (dh / d_scale).powf(1.35) * jitter;
                    weights[k] = wk;
                    targets[k] = ni;
                    sum_w += wk;
                }

                if sum_w <= 1e-7 {
                    continue;
                }
                // Hulme (1974) Bingham plastic yield thickness decreases on steep flanks and thickens on flats
                let h_crit = local_yield / (1.0 + 2.5 * max_tan);
                let mobile = (li - h_crit).max(0.0);
                if mobile <= 1e-5 {
                    continue;
                }
                let outflow = (mobile * flow_rate).min(max_dh * 0.45).min(li * 0.85);
                if outflow <= 1e-6 {
                    continue;
                }

                delta[i] -= outflow;
                let inv_w = outflow / sum_w;
                for k in 0..8 {
                    let ni = targets[k];
                    if ni != usize::MAX && weights[k] > 0.0 {
                        delta[ni] += weights[k] * inv_w;
                    }
                }
            }
        }

        for (l, &d) in lava.iter_mut().zip(delta.iter()) {
            *l = (*l + d).max(0.0);
        }
    }

    let mut total_h_sum = 0.0f64;
    let mut max_thick = 0.0f32;
    let mut covered_cells = 0usize;
    let mut max_runout_m = 0.0f32;

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let i = row_off + x;
            let li = lava[i];
            if li > 1e-5 && li.is_finite() {
                hf.bedrock[i] += li;
                hf.deposition[i] += li;
                let harden = (li / (thick * 0.5).max(1.0)).clamp(0.0, 1.0);
                hf.hardness[i] = (hf.hardness[i] + 0.35 * harden).clamp(0.05, 1.0);
                total_h_sum += li as f64;
                if li > max_thick {
                    max_thick = li;
                }
                if li >= 0.05 {
                    covered_cells += 1;
                    let dist = ((x as f32 - vx as f32).hypot(y as f32 - vy as f32)) * cell_m;
                    if dist > max_runout_m {
                        max_runout_m = dist;
                    }
                }
            }
        }
    }

    let inv_max = if max_thick > 1e-4 { 1.0 / max_thick } else { 0.0 };
    let mask = crate::mask::MaskField {
        width: w,
        height: h,
        values: lava.iter().map(|&l| (l * inv_max).clamp(0.0, 1.0)).collect(),
    };
    let result = LavaFlowResult {
        vent_m: [vx as f32 * cell_m, vy as f32 * cell_m],
        added_volume_m3: total_h_sum * cell_area,
        max_thickness_m: max_thick,
        covered_area_km2: (covered_cells as f64 * cell_area) / 1_000_000.0,
        runout_m: max_runout_m,
        covered_cells,
    };
    (result, mask)
}

/// Configuration for geological dip-slip & strike-slip tectonic fault scarp (`fault_scarp`).
#[derive(Debug, Clone, Copy)]
pub struct FaultScarpConfig {
    /// Fault start X (`0..=1` normalized UV or meters if `> 1.0`; default `0.1`).
    pub x0: f32,
    /// Fault start Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub y0: f32,
    /// Fault end X (`0..=1` normalized UV or meters if `> 1.0`; default `0.9`).
    pub x1: f32,
    /// Fault end Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub y1: f32,
    /// Vertical dip-slip throw in meters (`> 0` uplifts left/+normal block relative to right block; default `80.0`).
    pub throw_m: f32,
    /// Lateral strike-slip offset in meters along the fault tangent (`+` shifts left block forward; default `0.0`).
    pub strike_slip_m: f32,
    /// Width of the fault shear/scarp transition zone in meters (default `40.0`).
    pub width_m: f32,
    pub seed: u32,
}

impl Default for FaultScarpConfig {
    fn default() -> Self {
        Self {
            x0: 0.1,
            y0: 0.5,
            x1: 0.9,
            y1: 0.5,
            throw_m: 80.0,
            strike_slip_m: 0.0,
            width_m: 40.0,
            seed: 42,
        }
    }
}

#[inline]
fn sample_bilinear_slice(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
    let cx = fx.clamp(0.0, (w - 1) as f32);
    let cy = fy.clamp(0.0, (h - 1) as f32);
    let x0 = (cx.floor() as usize).min(w - 1);
    let y0 = (cy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let a = buf[y0 * w + x0] * (1.0 - tx) + buf[y0 * w + x1] * tx;
    let b = buf[y1 * w + x0] * (1.0 - tx) + buf[y1 * w + x1] * tx;
    a * (1.0 - ty) + b * ty
}

/// Applies a geological dip-slip fault scarp (`throw_m`) and/or lateral strike-slip offset
/// (`strike_slip_m`) along the fault trace `(x0, y0) -> (x1, y1)`, reproducing Basin-and-Range
/// normal/reverse scarps and San Andreas / Wallace Creek laterally offset ridges & streams.
#[inline(never)]
pub fn apply_fault_scarp(hf: &mut HeightField, cfg: FaultScarpConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || (!cfg.throw_m.is_finite()) || (!cfg.strike_slip_m.is_finite()) {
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
    if seg_len < 1e-3 {
        return;
    }
    let tx = dx / seg_len;
    let ty = dy / seg_len;
    // Left-hand unit normal perpendicular to fault trace
    let nx = -ty;
    let ny = tx;

    let width_m = cfg.width_m.max(cell_m * 0.5);
    let half_w = width_m * 0.5;
    let taper_m = (seg_len * 0.20).max(width_m);
    let inv_cell = 1.0 / cell_m;

    let src_bed = hf.bedrock.clone();
    let src_sed = hf.sediment.clone();
    let src_hard = hf.hardness.clone();

    let p_scarp = FractalParams {
        freq: (world / (width_m * 2.5).max(cell_m * 2.0)).clamp(2.0, 64.0),
        octaves: 3,
        lacunarity: 2.1,
        gain: 0.5,
        seed: cfg.seed.wrapping_add(137),
        tileable: hf.scale.tileable,
    };
    let inv_w = 1.0 / (w - 1).max(1) as f32;
    let inv_h = 1.0 / (h - 1).max(1) as f32;
    let scarp_rough_amp = cfg.throw_m.abs().min(120.0) * 0.04;

    let mut new_bed = vec![0.0f32; n];
    let mut new_sed = vec![0.0f32; n];
    let mut new_hard = vec![0.0f32; n];

    for y in 0..h {
        let py = y as f32 * cell_m;
        let vn = y as f32 * inv_h;
        let row_off = y * w;
        for x in 0..w {
            let px = x as f32 * cell_m;
            let un = x as f32 * inv_w;
            let rx = px - ax;
            let ry = py - ay;
            let along = rx * tx + ry * ty;
            let perp = rx * nx + ry * ny;

            // Full amplitude along the defined fault segment [0..seg_len], smoothly tapered past tips
            let seg_env = if along < 0.0 {
                1.0 - smoothstep(0.0, taper_m, -along)
            } else if along > seg_len {
                1.0 - smoothstep(0.0, taper_m, along - seg_len)
            } else {
                1.0
            };

            let side = smoothstep(-half_w, half_w, perp);
            let scarp_band = 4.0 * side * (1.0 - side); // strictly 0 outside [-half_w, +half_w]

            // 1. Tangential strike-slip backward advection (shifts hanging-wall block by +strike_slip_m)
            let slip = side * seg_env * cfg.strike_slip_m;
            let (bed, sed, hard) = if slip.abs() > 1e-4 {
                let sx = (px - slip * tx) * inv_cell;
                let sy = (py - slip * ty) * inv_cell;
                (
                    sample_bilinear_slice(&src_bed, w, h, sx, sy),
                    sample_bilinear_slice(&src_sed, w, h, sx, sy),
                    sample_bilinear_slice(&src_hard, w, h, sx, sy),
                )
            } else {
                let i = row_off + x;
                (src_bed[i], src_sed[i], src_hard[i])
            };

            // 2. Symmetric dip-slip vertical throw + fault-face breccia micro-roughness strictly inside scarp band
            let dz = (side - 0.5) * cfg.throw_m * seg_env;
            let face_noise = if scarp_band > 1e-4 && scarp_rough_amp > 1e-4 {
                fbm(un, vn, p_scarp) * scarp_rough_amp * scarp_band * seg_env
            } else {
                0.0
            };

            let i = row_off + x;
            new_bed[i] = bed + dz + face_noise;
            new_sed[i] = sed;
            new_hard[i] = (hard + 0.16 * scarp_band * seg_env).clamp(0.05, 1.0);
        }
    }

    hf.bedrock = new_bed;
    hf.sediment = new_sed;
    hf.hardness = new_hard;
}

/// Configuration for contour agricultural rice terraces & open-pit mine benches (`contour_terraces`).
#[derive(Debug, Clone, Copy)]
pub struct ContourTerracesConfig {
    /// Vertical elevation step between successive terrace benches in meters (default `25.0`).
    pub step_m: f32,
    /// Bench tread flatness in `[0.0, 0.99]` (`0.82` = wide flat treads & crisp riser walls).
    pub flatness: f32,
    /// Raised outer-edge irrigation bund / safety berm height in meters (default `1.5`).
    pub berm_m: f32,
    /// Minimum local slope in degrees where terracing engages (preserves valley flats; default `4.0`).
    pub min_slope_deg: f32,
    /// Maximum local slope in degrees where terracing engages (preserves sheer cliffs; default `38.0`).
    pub max_slope_deg: f32,
}

impl Default for ContourTerracesConfig {
    fn default() -> Self {
        Self {
            step_m: 25.0,
            flatness: 0.82,
            berm_m: 1.5,
            min_slope_deg: 4.0,
            max_slope_deg: 38.0,
        }
    }
}

/// Sculpted contour agricultural terraces (Longji / Bali rice paddies) or open-pit mine benches:
/// quantizes elevations into crisp `step_m` flat treads with optional outer-lip retention berms,
/// active strictly within `[min_slope_deg..max_slope_deg]` to preserve flats and sheer rock cliffs.
#[inline(never)]
pub fn apply_contour_terraces(hf: &mut HeightField, cfg: ContourTerracesConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || !cfg.step_m.is_finite() || cfg.step_m < 0.5 {
        return;
    }

    let step = cfg.step_m.clamp(0.5, 500.0);
    let flat = cfg.flatness.clamp(0.0, 0.99);
    let berm = cfg.berm_m.clamp(0.0, step * 0.35);
    let min_s = cfg.min_slope_deg.clamp(0.0, 80.0);
    let max_s = cfg.max_slope_deg.clamp(min_s + 1.0, 88.0);
    let sea = hf.scale.sea_level_m;
    let heights = hf.combined_heights();
    let tread = (0.20 + 0.68 * flat).clamp(0.20, 0.88);
    let tread_slope = (1.0 - flat) * 0.30;

    let mut deltas = vec![0.0f32; n];
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let i = row_off + x;
            let z = heights[i];
            if !z.is_finite() || z <= sea {
                continue;
            }
            let s_deg = hf.slope_rad(x, y).to_degrees();
            if s_deg <= min_s * 0.5 || s_deg >= max_s + 6.0 {
                continue;
            }
            let lo_env = if min_s > 1e-3 {
                smoothstep(min_s * 0.5, min_s + 1.5, s_deg)
            } else {
                1.0
            };
            let hi_env = 1.0 - smoothstep((max_s - 2.0).max(min_s), max_s + 4.0, s_deg);
            let env = (lo_env * hi_env).clamp(0.0, 1.0);
            if env <= 1e-4 {
                continue;
            }

            let u = z / step;
            let k = u.floor();
            let f = u - k;
            let f_base = if f < tread {
                f * tread_slope
            } else {
                let t = smoothstep(tread, 1.0, f);
                tread * tread_slope + (1.0 - tread * tread_slope) * t
            };

            // Optional outer-rim retention bund peaking near the lower edge of the bench tread
            let berm_add = if berm > 1e-4 && f > 0.02 && f < 0.28 {
                let p = ((f - 0.02) / 0.26).clamp(0.0, 1.0);
                let s = (p * std::f32::consts::PI).sin();
                berm * s * s
            } else {
                0.0
            };

            let z_terr = (k + f_base) * step + berm_add;
            deltas[i] = (z_terr - z) * env;
        }
    }

    for (i, &dz) in deltas.iter().enumerate() {
        if dz.abs() <= 1e-5 {
            continue;
        }
        if dz > 0.0 {
            hf.sediment[i] += dz;
        } else {
            let cut = -dz;
            let take_sed = hf.sediment[i].min(cut);
            hf.sediment[i] -= take_sed;
            hf.bedrock[i] -= cut - take_sed;
        }
    }
}

/// Configuration for deep glacial fjord & ice-scoured hanging-wall trough (`fjord_carve`).
#[derive(Debug, Clone, Copy)]
pub struct FjordCarveConfig {
    /// Seaward mouth X (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub x0: f32,
    /// Seaward mouth Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.0`).
    pub y0: f32,
    /// Inland cirque headwall X (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub x1: f32,
    /// Inland cirque headwall Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.8`).
    pub y1: f32,
    /// Full U-trough width at plateau rim in meters (default `220.0`).
    pub width_m: f32,
    /// Glacial trough excavation depth in meters (default `260.0`).
    pub depth_m: f32,
    /// U-profile wall steepness exponent (`2.0` parabolic U, `3.5+` sheer Norwegian fjord walls; default `2.5`).
    pub wall_steepness: f32,
    /// Sea level reference in meters (trough floor carves below sea level to form deep sea-water fjord; default `0.0`).
    pub sea_level_m: f32,
    /// Lateral S-curve meander amplitude as a fraction of fjord length (default `0.15`).
    pub meanders: f32,
    pub seed: u32,
}

impl Default for FjordCarveConfig {
    fn default() -> Self {
        Self {
            x0: 0.5,
            y0: 0.0,
            x1: 0.5,
            y1: 0.8,
            width_m: 220.0,
            depth_m: 260.0,
            wall_steepness: 2.5,
            sea_level_m: 0.0,
            meanders: 0.15,
            seed: 42,
        }
    }
}

/// Carves a deep Norwegian / Milford Sound glacial fjord: a flat-bottomed, sub-sea-level U-shaped
/// trough with steep ice-scoured granite walls, gentle glacial meanders, and an inland cirque headwall.
#[inline(never)]
pub fn apply_fjord_carve(hf: &mut HeightField, cfg: FjordCarveConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || !cfg.width_m.is_finite() || cfg.width_m <= 1.0 || cfg.depth_m <= 1.0 {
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

    let half_w = (cfg.width_m * 0.5).clamp(cell_m, world * 0.45);
    let depth = cfg.depth_m.clamp(5.0, 2000.0);
    let steep = cfg.wall_steepness.clamp(1.2, 8.0);
    let meander_amp = cfg.meanders.clamp(0.0, 0.45) * seg_len;
    let sub_sea_floor = cfg.sea_level_m - depth * 0.35;

    let ph1 = ((cfg.seed.wrapping_mul(1_664_525) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let ph2 = ((cfg.seed.wrapping_mul(2_269_547) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let heights = hf.combined_heights();

    for y in 0..h {
        let py = y as f32 * cell_m;
        let row_off = y * w;
        for x in 0..w {
            let px = x as f32 * cell_m;
            let rx = px - ax;
            let ry = py - ay;
            let along = rx * tx + ry * ty;
            let t = along / seg_len;
            if !(-0.10..=1.12).contains(&t) {
                continue;
            }

            let tc = t.clamp(0.0, 1.0);
            // Smooth inland cirque headwall closure past t = 0.85..1.08, open at seaward mouth t <= 0
            let head_env = 1.0 - smoothstep(0.84, 1.08, t);
            let mouth_env = smoothstep(-0.10, 0.0, t);
            let long_env = (head_env * mouth_env).clamp(0.0, 1.0);
            if long_env <= 1e-4 {
                continue;
            }

            let m_taper = (1.0 - tc * tc).max(0.0);
            let lat_shift = meander_amp
                * m_taper
                * (0.68 * (std::f32::consts::PI * tc * 1.6 + ph1).sin()
                    + 0.32 * (std::f32::consts::PI * tc * 3.2 + ph2).sin());
            let perp = (rx * nx + ry * ny) - lat_shift;

            // Slight natural trumpet widening toward the seaward mouth
            let local_hw = half_w * (1.12 - 0.24 * tc);
            let u = (perp.abs() / local_hw).clamp(0.0, 1.5);
            if u >= 1.0 {
                continue;
            }
            // Flat-bottomed U-shaped glacial fjord profile: (1 - u^steepness)
            let u_prof = (1.0 - u.powf(steep)).clamp(0.0, 1.0);
            let strength = u_prof * long_env;
            if strength <= 1e-4 {
                continue;
            }

            let i = row_off + x;
            let z = heights[i];
            if !z.is_finite() {
                continue;
            }
            let target_z = (z - depth).min(sub_sea_floor);
            let new_z = z + (target_z - z) * strength;
            let cut = (z - new_z).max(0.0);
            if cut > 1e-4 {
                let take_sed = hf.sediment[i].min(cut);
                hf.sediment[i] -= take_sed;
                hf.bedrock[i] -= cut - take_sed;
                hf.glacial[i] += cut;
                hf.wear[i] += cut;
                // Harden exposed ice-scoured fjord walls
                let wall_band = 4.0 * u_prof * (1.0 - u_prof);
                hf.hardness[i] = (hf.hardness[i] + 0.22 * wall_band).clamp(0.15, 0.98);
            }
        }
    }
}

/// Configuration for high-alpine glacial cirque / armchair amphitheater carving (`cirque`).
#[derive(Debug, Clone, Copy)]
pub struct CirqueConfig {
    /// Center X (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub x: f32,
    /// Center Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub y: f32,
    /// Compass azimuth of the open glacier outlet mouth in degrees (`0=N, 90=E, 180=S, 270=W`; default `0.0`).
    pub azimuth_deg: f32,
    /// Amphitheater radius in meters (default `300.0`).
    pub radius_m: f32,
    /// Maximum cirque floor excavation depth in meters (default `140.0`).
    pub depth_m: f32,
    /// Headwall cliff steepness factor (`1.2..=4.0`, higher = steeper semicircular arête headwall; default `2.2`).
    pub headwall: f32,
}

impl Default for CirqueConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 0.0,
            radius_m: 300.0,
            depth_m: 140.0,
            headwall: 2.2,
        }
    }
}

/// Carves a classic alpine semicircular glacial cirque with a sheer curved headwall opposite
/// `azimuth_deg`, an overdeepened tarn basin floor, and an open glaciated threshold mouth.
#[inline(never)]
pub fn apply_cirque(hf: &mut HeightField, cfg: CirqueConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || !cfg.radius_m.is_finite() || cfg.radius_m <= 1.0 || cfg.depth_m <= 0.5 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let to_m = |v: f32| if (0.0..=1.0).contains(&v) { v * world } else { v };
    let cx = to_m(cfg.x);
    let cy = to_m(cfg.y);
    let radius = cfg.radius_m.clamp(cell_m * 2.0, world * 0.48);
    let depth = cfg.depth_m.clamp(2.0, 1500.0);
    let hw = cfg.headwall.clamp(1.0, 4.5);

    // Compass opening vector: 0° = N (-y), 90° = E (+x)
    let az = cfg.azimuth_deg.to_radians();
    let ox = az.sin();
    let oy = -az.cos();
    let max_r = radius * 1.45;
    let heights = hf.combined_heights();

    for y in 0..h {
        let dy = y as f32 * cell_m - cy;
        if dy.abs() > max_r {
            continue;
        }
        let row_off = y * w;
        for x in 0..w {
            let dx = x as f32 * cell_m - cx;
            let r = dx.hypot(dy);
            if r > max_r {
                continue;
            }
            let u = r / radius;
            let align = if r > 1e-4 { (dx * ox + dy * oy) / r } else { 0.0 };
            // Open mouth factor: 0 on headwall/flanks, 1 directly out the glacial outlet
            let mouth = smoothstep(0.15, 0.92, align);
            let r_eff = 1.0 + 0.35 * mouth;
            let un = u / r_eff;
            if un >= 1.08 {
                continue;
            }

            // Headwall uses high exponent (sheer vertical back cliff); mouth transitions gently
            let wall_exp = (hw * 2.1) * (1.0 - mouth) + 1.25 * mouth;
            let bowl = (1.0 - un.clamp(0.0, 1.0).powf(wall_exp)).clamp(0.0, 1.0);
            // Gentle glacial overdeepening hollow near center, lip rises slightly toward mouth threshold
            let tarn = 1.0 + 0.14 * (1.0 - smoothstep(0.0, 0.65, u)) * (1.0 - 0.6 * mouth);
            let mouth_taper = 1.0 - 0.42 * mouth * smoothstep(0.35, 1.0, un);
            let cut = (depth * bowl * tarn * mouth_taper).min(depth * 1.15);

            // Subtle arête rim sharpening along the back headwall crest
            let head_mask = smoothstep(-0.15, -0.85, align);
            let rim_band = (1.0 - ((u - 1.02) / 0.14).abs()).clamp(0.0, 1.0);
            let arete_lift = depth * 0.08 * head_mask * rim_band * rim_band;

            let i = row_off + x;
            if !heights[i].is_finite() {
                continue;
            }
            if cut > 1e-4 {
                let take_sed = hf.sediment[i].min(cut);
                hf.sediment[i] -= take_sed;
                hf.bedrock[i] -= cut - take_sed;
                hf.glacial[i] += cut;
                hf.wear[i] += cut;
                let wall_band = 4.0 * bowl * (1.0 - bowl);
                hf.hardness[i] =
                    (hf.hardness[i] + 0.25 * wall_band * (1.0 - 0.6 * mouth)).clamp(0.15, 0.98);
            }
            if arete_lift > 1e-4 {
                hf.bedrock[i] += arete_lift;
            }
        }
    }
}

/// Configuration for tropical coral atoll, central lagoon & reef pass (`atoll`).
#[derive(Debug, Clone, Copy)]
pub struct AtollConfig {
    /// Center X (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub x: f32,
    /// Center Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub y: f32,
    /// Annular reef ring radius in meters (default `600.0`).
    pub radius_m: f32,
    /// Coral reef rim width in meters (default `90.0`).
    pub rim_width_m: f32,
    /// Emergent reef motu crest height above sea level in meters (default `12.0`).
    pub rim_height_m: f32,
    /// Central lagoon floor depth below sea level in meters (default `35.0`).
    pub lagoon_depth_m: f32,
    /// Optional compass azimuth (degrees) for a navigable deep reef pass opening (`None` = closed ring).
    pub pass_angle_deg: Option<f32>,
    pub seed: u32,
}

impl Default for AtollConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            radius_m: 600.0,
            rim_width_m: 90.0,
            rim_height_m: 12.0,
            lagoon_depth_m: 35.0,
            pass_angle_deg: Some(90.0),
            seed: 42,
        }
    }
}

/// Shapes a tropical coral atoll with an emergent annular coral reef ring (`+rim_height_m`),
/// a shallow turquoise central lagoon (`-lagoon_depth_m`), a steep outer submarine fore-reef
/// dropoff, and an optional navigable deep pass channel at `pass_angle_deg`.
#[inline(never)]
pub fn apply_atoll(hf: &mut HeightField, cfg: AtollConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || !cfg.radius_m.is_finite() || cfg.radius_m <= 1.0 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let to_m = |v: f32| if (0.0..=1.0).contains(&v) { v * world } else { v };
    let cx = to_m(cfg.x);
    let cy = to_m(cfg.y);
    let radius = cfg.radius_m.clamp(cell_m * 3.0, world * 0.45);
    let rim_w = cfg.rim_width_m.clamp(cell_m * 1.5, radius * 0.6);
    let rim_h = cfg.rim_height_m.clamp(0.5, 200.0);
    let lag_d = cfg.lagoon_depth_m.clamp(1.0, 400.0);
    let sea = hf.scale.sea_level_m;
    let abyss_z = sea - (lag_d * 2.6).max(90.0);

    let ph1 = ((cfg.seed.wrapping_mul(1_664_525) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let ph2 = ((cfg.seed.wrapping_mul(2_269_547) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let ph3 = ((cfg.seed.wrapping_mul(69_069) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let pass_half_deg = ((rim_w * 0.85) / radius).to_degrees().clamp(7.0, 22.0);
    let outer_limit = radius * 1.95 + rim_w;

    for y in 0..h {
        let dy = y as f32 * cell_m - cy;
        if dy.abs() > outer_limit {
            continue;
        }
        let row_off = y * w;
        for x in 0..w {
            let dx = x as f32 * cell_m - cx;
            let r = dx.hypot(dy);
            if r > outer_limit {
                continue;
            }
            let ang_rad = dx.atan2(-dy); // compass: 0 = N (-y), pi/2 = E (+x)
            let ang_deg = ang_rad.to_degrees().rem_euclid(360.0);

            // Subtle organic reef-ring modulation (stays cleanly circular for analytical checks)
            let r_mod = radius
                * (1.0
                    + 0.045 * (3.0 * ang_rad + ph1).sin()
                    + 0.025 * (5.0 * ang_rad + ph2).cos());
            let d_rim = r - r_mod;
            let hw = rim_w * 0.5;

            // 1. Annular emergent reef crown (Gaussian-like bell centered on r = r_mod)
            let rim_t = (d_rim / hw).abs();
            let rim_profile = (-1.6 * rim_t * rim_t).exp();
            let motu_var = 0.88 + 0.12 * (4.0 * ang_rad + ph3).sin();

            // 2. Reef pass channel breach at optional pass_angle_deg
            let pass_cut = if let Some(pa) = cfg.pass_angle_deg {
                let mut da = (ang_deg - pa.rem_euclid(360.0)).abs();
                if da > 180.0 {
                    da = 360.0 - da;
                }
                1.0 - smoothstep(pass_half_deg * 0.45, pass_half_deg * 1.35, da)
            } else {
                0.0
            };

            // 3. Base radial elevation: central lagoon bowl -> reef flat -> steep outer fore-reef drop
            let base_z = if d_rim <= 0.0 {
                let lag_u = (r / (r_mod - hw * 0.6).max(1.0)).clamp(0.0, 1.0);
                // Flat lagoon floor rising gently on inner sandy apron
                let apron = smoothstep(0.62, 1.0, lag_u);
                (sea - lag_d) + apron * (lag_d * 0.85)
            } else {
                let out_u = (d_rim / (radius * 0.75 + rim_w)).clamp(0.0, 1.0);
                let drop = smoothstep(0.0, 1.0, out_u.powf(0.7));
                (sea - lag_d * 0.15) * (1.0 - drop) + abyss_z * drop
            };

            let rim_top = sea + rim_h * motu_var;
            let pass_floor = sea - lag_d * 0.72;
            let eff_rim_top = rim_top * (1.0 - pass_cut) + pass_floor * pass_cut;
            let target_z = base_z * (1.0 - rim_profile) + eff_rim_top * rim_profile;

            // Smooth blend with surrounding ocean floor beyond outer fore-reef
            let blend = 1.0 - smoothstep(radius * 1.45 + rim_w, outer_limit, r);
            let i = row_off + x;
            let cur_z = hf.bedrock[i] + hf.sediment[i];
            if !cur_z.is_finite() {
                continue;
            }
            let new_z = cur_z + (target_z - cur_z) * blend;
            // Deposit coral sand on emergent motus & shallow inner lagoon apron
            let coral_sand = (rim_profile * (1.0 - pass_cut) * 2.5 + if d_rim < 0.0 { 1.2 } else { 0.0 }) * blend;
            hf.sediment[i] = coral_sand.max(0.0);
            hf.bedrock[i] = new_z - hf.sediment[i];
        }
    }
}

/// Configuration for glacial terminal & lateral moraine deposition (`moraine`).
#[derive(Debug, Clone, Copy)]
pub struct MoraineConfig {
    /// Center X (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub x: f32,
    /// Center Y (`0..=1` normalized UV or meters if `> 1.0`; default `0.5`).
    pub y: f32,
    /// Glacier downstream exit azimuth in degrees (`0=N, 90=E, 180=S, 270=W`; default `0.0`).
    pub azimuth_deg: f32,
    /// Terminal moraine arc radius in meters (default `320.0`).
    pub radius_m: f32,
    /// Characteristic moraine ridge width in meters (default `70.0`).
    pub width_m: f32,
    /// Peak moraine crest height in meters (default `55.0`).
    pub height_m: f32,
    /// Cross-sectional asymmetry in `[0.0, 1.0]` (higher = steeper ice-contact inner face vs gentler distal outwash; default `0.65`).
    pub asymmetry: f32,
    /// Lateral moraine flank strength in `[0.0, 1.0]` extending upstream (default `0.55`).
    pub lateral: f32,
    pub seed: u32,
}

impl Default for MoraineConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 0.0,
            radius_m: 320.0,
            width_m: 70.0,
            height_m: 55.0,
            asymmetry: 0.65,
            lateral: 0.55,
            seed: 42,
        }
    }
}

/// Deposits an asymmetric arc-shaped glacial terminal moraine with optional upstream lateral
/// moraine arms into loose glacial till (`sediment`), naturally connecting with `cirque` & `glacial_carve`.
#[inline(never)]
pub fn apply_moraine(hf: &mut HeightField, cfg: MoraineConfig) {
    let w = hf.width;
    let h = hf.height;
    if w < 3 || h < 3 || !cfg.radius_m.is_finite() || cfg.radius_m <= 1.0 || cfg.height_m <= 0.1 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let to_m = |v: f32| if (0.0..=1.0).contains(&v) { v * world } else { v };
    let cx = to_m(cfg.x);
    let cy = to_m(cfg.y);
    let radius = cfg.radius_m.clamp(cell_m * 2.0, world * 0.46);
    let width = cfg.width_m.clamp(cell_m * 1.5, radius * 0.9);
    let height = cfg.height_m.clamp(0.5, 600.0);
    let asym = cfg.asymmetry.clamp(0.0, 1.0);
    let lat_k = cfg.lateral.clamp(0.0, 1.0);

    // Compass downstream vector: 0° = N (-y), 90° = E (+x)
    let az = cfg.azimuth_deg.to_radians();
    let fx = az.sin();
    let fy = -az.cos();
    let px = -fy;
    let py = fx;

    let w_in = width * (0.58 - 0.34 * asym).max(0.18);
    let w_out = width * (0.58 + 0.62 * asym);
    let ph1 = ((cfg.seed.wrapping_mul(1_664_525) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let ph2 = ((cfg.seed.wrapping_mul(2_269_547) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let max_reach = radius * 1.85 + w_out * 2.2;

    let n = w * h;
    let sed = &mut hf.sediment[..n];
    let dep_f = &mut hf.deposition[..n];
    let glac = &mut hf.glacial[..n];
    let hard = &mut hf.hardness[..n];

    for y in 0..h {
        let dy = y as f32 * cell_m - cy;
        if dy.abs() > max_reach {
            continue;
        }
        let row_off = y * w;
        let s_row = &mut sed[row_off..row_off + w];
        let d_row = &mut dep_f[row_off..row_off + w];
        let g_row = &mut glac[row_off..row_off + w];
        let h_row = &mut hard[row_off..row_off + w];
        for (x, (((sv, dv), gv), hv)) in s_row
            .iter_mut()
            .zip(d_row)
            .zip(g_row)
            .zip(h_row)
            .enumerate()
        {
            let dx = x as f32 * cell_m - cx;
            if dx.abs() > max_reach {
                continue;
            }
            let along = dx * fx + dy * fy;
            let perp = dx * px + dy * py;

            let (dr, env, phase_ang) = if along >= 0.0 {
                let r = along.hypot(perp);
                let ang = perp.atan2(along);
                let r_arc = radius * (1.0 + 0.035 * (3.0 * ang + ph1).sin());
                (r - r_arc, 1.0, ang)
            } else {
                let back = -along;
                if lat_k <= 1e-3 || back > radius * 1.55 {
                    continue;
                }
                let taper = (1.0 - smoothstep(0.0, radius * 1.55, back)) * lat_k;
                let r_lat = radius * (1.0 + 0.025 * (back / radius * 3.5 + ph1).sin());
                (perp.abs() - r_lat, taper, back / radius)
            };

            let w_side = if dr < 0.0 { w_in } else { w_out };
            let t = dr / w_side;
            if t.abs() > 3.2 {
                continue;
            }
            let prof = (-2.2 * t * t).exp();
            let hummock = 0.90 + 0.10 * (5.0 * phase_ang + ph2).cos();
            let dep = height * prof * env * hummock;
            if dep <= 1e-4 {
                continue;
            }

            *sv += dep;
            *dv += dep;
            *gv += dep * 0.5;
            *hv = (*hv - 0.18 * prof * env).clamp(0.12, 0.98);
        }
    }
}

/// Configuration for endorheic evaporite salt flat / playa crust flattening (`salt_flat`).
#[derive(Debug, Clone, Copy)]
pub struct SaltFlatConfig {
    /// Basin fill/crust elevation in meters (`None` = auto 20th percentile elevation).
    pub level_m: Option<f32>,
    /// Interior flattening strength in `[0.0, 1.0]` (default `0.96`).
    pub flatness: f32,
    /// Evaporite polygon cell diameter in meters (default `45.0`).
    pub polygon_scale_m: f32,
    /// Polygonal salt pressure-ridge micro-relief height in meters (`0.0` = mirror flat; default `0.35`).
    pub ridge_height_m: f32,
    /// Vertical shoreline transition blend band above `level_m` in meters (default `25.0`).
    pub blend_m: f32,
    pub seed: u32,
}

impl Default for SaltFlatConfig {
    fn default() -> Self {
        Self {
            level_m: None,
            flatness: 0.96,
            polygon_scale_m: 45.0,
            ridge_height_m: 0.35,
            blend_m: 25.0,
            seed: 42,
        }
    }
}

#[inline]
fn cell_hash_2d(ix: i32, iy: i32, seed: u32) -> (f32, f32) {
    let mut h = (ix as u32).wrapping_mul(374_761_393)
        ^ (iy as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let hx = ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65_535.0;
    let h2 = h.wrapping_mul(2_654_435_761);
    let hy = ((h2 ^ (h2 >> 16)) & 0xFFFF) as f32 / 65_535.0;
    (0.15 + 0.70 * hx, 0.15 + 0.70 * hy)
}

/// Flattens endorheic basins below `level_m` into an evaporite salt flat / dry playa with optional
/// Voronoi polygonal pressure-ridge salt crusts, leaving external high terrain completely untouched.
#[inline(never)]
pub fn apply_salt_flat(hf: &mut HeightField, cfg: SaltFlatConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return;
    }

    let heights = hf.combined_heights();
    let level = match cfg.level_m {
        Some(v) if v.is_finite() => v,
        _ => {
            let mut vals: Vec<f32> = heights.iter().copied().filter(|z| z.is_finite()).collect();
            if vals.is_empty() {
                return;
            }
            crate::parallel::sort_f32_asc(&mut vals);
            vals[(vals.len() - 1) / 5]
        }
    };

    let flat = cfg.flatness.clamp(0.0, 1.0);
    let blend = cfg.blend_m.max(0.5);
    let poly_scale = cfg.polygon_scale_m.max(hf.cell_size_m().max(0.5));
    let ridge_h = cfg.ridge_height_m.clamp(0.0, 5.0);
    let cell_m = hf.cell_size_m().max(0.25);

    let bed = &mut hf.bedrock[..n];
    let sed = &mut hf.sediment[..n];
    let lake = &mut hf.lake[..n];
    let hard = &mut hf.hardness[..n];

    for y in 0..h {
        let py = y as f32 * cell_m;
        let row_off = y * w;
        let h_row = &heights[row_off..row_off + w];
        let b_row = &mut bed[row_off..row_off + w];
        let s_row = &mut sed[row_off..row_off + w];
        let l_row = &mut lake[row_off..row_off + w];
        let hd_row = &mut hard[row_off..row_off + w];
        for (x, ((((&z, bv), sv), lv), hdv)) in h_row
            .iter()
            .zip(b_row)
            .zip(s_row)
            .zip(l_row)
            .zip(hd_row)
            .enumerate()
        {
            if !z.is_finite() || z >= level + blend {
                continue;
            }
            let t = 1.0 - smoothstep(level, level + blend, z);
            if t <= 1e-5 {
                continue;
            }

            let mut target_z = z + (level - z) * flat * t;
            if ridge_h > 1e-5 {
                let gx = (x as f32 * cell_m) / poly_scale;
                let gy = py / poly_scale;
                let cx = gx.floor() as i32;
                let cy = gy.floor() as i32;
                let mut d1 = f32::INFINITY;
                let mut d2 = f32::INFINITY;
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let (rx, ry) = cell_hash_2d(cx + ox, cy + oy, cfg.seed);
                        let dx = (cx + ox) as f32 + rx - gx;
                        let dy = (cy + oy) as f32 + ry - gy;
                        let d = dx.hypot(dy);
                        if d < d1 {
                            d2 = d1;
                            d1 = d;
                        } else if d < d2 {
                            d2 = d;
                        }
                    }
                }
                let edge = 1.0 - smoothstep(0.0, 0.16, (d2 - d1).max(0.0));
                target_z += ridge_h * edge * t;
            }

            let delta = target_z - z;
            if delta >= 0.0 {
                *sv += delta;
            } else {
                let cut = -delta;
                let from_sed = (*sv).min(cut);
                *sv -= from_sed;
                *bv -= cut - from_sed;
            }
            if z <= level {
                *lv = 0.0;
                *hdv = (*hdv + 0.15 * t).clamp(0.15, 0.95);
            }
        }
    }
}

/// Configuration for narrow steep-walled slot canyon incision (`canyon_slot`, DSL op #98).
#[derive(Debug, Clone, Copy)]
pub struct CanyonSlotConfig {
    /// Center X in normalized `[0, 1]` or meters if `> 1.0` (default `0.5`).
    pub x: f32,
    /// Center Y in normalized `[0, 1]` or meters if `> 1.0` (default `0.5`).
    pub y: f32,
    /// Canyon axis azimuth in compass degrees (`0=N`, `90=E`, `180=S`, `270=W`, default `90.0`).
    pub azimuth_deg: f32,
    /// Total slot canyon length in meters (default `2400.0`).
    pub length_m: f32,
    /// Rim-to-rim slot canyon width in meters (default `65.0`).
    pub width_m: f32,
    /// Vertical canyon incision depth in meters (default `260.0`).
    pub depth_m: f32,
    /// Lateral sinuous meander amplitude in meters (default `120.0`).
    pub meander_amp_m: f32,
    /// Number of sinuous meander cycles along canyon length (default `2.0`).
    pub meander_freq: f32,
    /// Subtle sedimentary rock strata ledge count along canyon walls (`0..=16`, default `5`).
    pub strata_steps: u32,
    /// Deterministic seed controlling meander phase (default `42`).
    pub seed: u32,
}

impl Default for CanyonSlotConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 90.0,
            length_m: 2400.0,
            width_m: 65.0,
            depth_m: 260.0,
            meander_amp_m: 120.0,
            meander_freq: 2.0,
            strata_steps: 5,
            seed: 42,
        }
    }
}

/// Carves a narrow, steep-walled Antelope/Zion-style slot canyon with sinuous meanders, subtle
/// sedimentary wall ledges, and a thin alluvial floor while leaving distant plateau terrain
/// completely untouched (`delta == 0.0` outside the canyon envelope).
#[inline(never)]
pub fn apply_canyon_slot(hf: &mut HeightField, cfg: CanyonSlotConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || cfg.depth_m <= 0.0 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let cx = if cfg.x.abs() <= 1.0 { cfg.x * world } else { cfg.x };
    let cy = if cfg.y.abs() <= 1.0 { cfg.y * world } else { cfg.y };
    let half_len = (cfg.length_m * 0.5).clamp(cell_m * 2.0, world * 2.0);
    let half_w = (cfg.width_m * 0.5).clamp(cell_m * 0.75, world * 0.5);
    let depth = cfg.depth_m.clamp(1.0, 2500.0);
    let m_amp = cfg.meander_amp_m.clamp(0.0, world * 0.45);
    let m_freq = cfg.meander_freq.clamp(0.0, 12.0);
    let steps = cfg.strata_steps.min(16) as f32;

    let az = cfg.azimuth_deg.to_radians();
    let dir_x = az.sin();
    let dir_y = -az.cos();
    let perp_x = az.cos();
    let perp_y = az.sin();

    let phase1 = ((cfg.seed.wrapping_mul(747_796_405) ^ 0x9E37_79B9) & 0xFFFF) as f32
        * (std::f32::consts::TAU / 65_536.0);
    let phase2 = ((cfg.seed.wrapping_mul(2_891_336_453) ^ 0x517C_C1B7) & 0xFFFF) as f32
        * (std::f32::consts::TAU / 65_536.0);
    let end_taper = (half_len * 0.14).max(half_w * 1.2);
    let max_reach_across = half_w + m_amp + cell_m;

    let bed = &mut hf.bedrock[..n];
    let sed = &mut hf.sediment[..n];
    let hard = &mut hf.hardness[..n];
    let rdep = &mut hf.river_depth[..n];

    for y in 0..h {
        let dy = y as f32 * cell_m - cy;
        let row_off = y * w;
        let b_row = &mut bed[row_off..row_off + w];
        let s_row = &mut sed[row_off..row_off + w];
        let hd_row = &mut hard[row_off..row_off + w];
        let rd_row = &mut rdep[row_off..row_off + w];
        for (x, (((bv, sv), hdv), rdv)) in b_row
            .iter_mut()
            .zip(s_row)
            .zip(hd_row)
            .zip(rd_row)
            .enumerate()
        {
            let dx = x as f32 * cell_m - cx;
            let along = dx * dir_x + dy * dir_y;
            let abs_along = along.abs();
            if abs_along >= half_len {
                continue;
            }
            let across = dx * perp_x + dy * perp_y;
            if across.abs() >= max_reach_across {
                continue;
            }

            let t_end = 1.0 - smoothstep(half_len - end_taper, half_len, abs_along);
            if t_end <= 1e-5 {
                continue;
            }

            let s = (along + half_len) / (2.0 * half_len);
            let center_off = m_amp
                * t_end
                * (0.72 * (std::f32::consts::TAU * m_freq * s + phase1).sin()
                    + 0.28 * (std::f32::consts::TAU * 2.0 * m_freq * s + phase2).sin());
            let dist = (across - center_off).abs();
            let u = dist / half_w;
            if u >= 1.0 {
                continue;
            }

            let raw_wall = smoothstep(0.22, 0.96, u).powf(1.55);
            let wall = if steps > 0.0 && u > 0.22 && u < 0.96 {
                let ledge = (raw_wall * steps * std::f32::consts::TAU).sin() * (0.045 / steps.sqrt());
                (raw_wall + ledge).clamp(0.0, 1.0)
            } else {
                raw_wall
            };
            let cut = depth * (1.0 - wall) * t_end;
            if cut > 1e-5 {
                let from_sed = (*sv).min(cut);
                *sv -= from_sed;
                *bv -= cut - from_sed;

                if u < 0.30 {
                    let floor_w = (1.0 - u / 0.30) * t_end;
                    *sv += 1.6 * floor_w;
                    let r = 1.8 * floor_w;
                    if r > *rdv {
                        *rdv = r;
                    }
                    *hdv = (*hdv * (1.0 - 0.35 * floor_w)).clamp(0.15, 0.95);
                } else {
                    *hdv = (*hdv + 0.18 * (1.0 - u) * t_end).clamp(0.15, 0.98);
                }
            }
        }
    }
}

/// Configuration for exponentially flared tidal funnel estuary & intertidal mudflats (`estuary`, DSL op #99).
#[derive(Debug, Clone, Copy)]
pub struct EstuaryConfig {
    /// Estuary center X in normalized `[0, 1]` or meters if `> 1.0` (default `0.5`).
    pub x: f32,
    /// Estuary center Y in normalized `[0, 1]` or meters if `> 1.0` (default `0.5`).
    pub y: f32,
    /// Seaward direction azimuth in compass degrees (`0=N`, `90=E`, `180=S`, `270=W`, default `90.0`).
    pub azimuth_deg: f32,
    /// Total estuarine reach length from upstream river head to seaward mouth in meters (default `1600.0`).
    pub length_m: f32,
    /// Narrow upstream river-head width in meters (default `70.0`).
    pub head_width_m: f32,
    /// Wide exponentially flared seaward mouth width in meters (default `520.0`).
    pub mouth_width_m: f32,
    /// Subtidal main channel depth below sea level at the mouth in meters (default `24.0`).
    pub depth_m: f32,
    /// Intertidal mudflat elevation band half-range around sea level in meters (default `3.5`).
    pub tidal_flat_m: f32,
    /// Optional sea level override in meters (`None` = use `hf.scale.sea_level_m`).
    pub sea_level_m: Option<f32>,
    /// Deterministic seed controlling gentle tidal channel sinuosity (default `42`).
    pub seed: u32,
}

impl Default for EstuaryConfig {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 90.0,
            length_m: 1600.0,
            head_width_m: 70.0,
            mouth_width_m: 520.0,
            depth_m: 24.0,
            tidal_flat_m: 3.5,
            sea_level_m: None,
            seed: 42,
        }
    }
}

/// Sculpts a convergent tidal funnel estuary (`W(s) = W_head * (W_mouth / W_head)^s`, Savenije 2005)
/// flaring exponentially toward `azimuth_deg`, with a deepening subtidal main channel and smoothly
/// graded intertidal silt mudflats near sea level.
#[inline(never)]
pub fn apply_estuary(hf: &mut HeightField, cfg: EstuaryConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || cfg.length_m <= 0.0 {
        return;
    }

    let world = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let cx = if cfg.x.abs() <= 1.0 { cfg.x * world } else { cfg.x };
    let cy = if cfg.y.abs() <= 1.0 { cfg.y * world } else { cfg.y };
    let len = cfg.length_m.clamp(cell_m * 4.0, world * 2.5);
    let half_len = len * 0.5;
    let head_w = cfg.head_width_m.clamp(cell_m * 1.5, world * 0.5);
    let mouth_w = cfg.mouth_width_m.clamp(head_w * 1.1, world * 1.2);
    let flare_ratio = mouth_w / head_w;
    let depth = cfg.depth_m.clamp(1.0, 300.0);
    let flat_band = cfg.tidal_flat_m.clamp(0.25, 30.0);
    let sea = cfg.sea_level_m.unwrap_or(hf.scale.sea_level_m);

    let az = cfg.azimuth_deg.to_radians();
    let dir_x = az.sin();
    let dir_y = -az.cos();
    let perp_x = az.cos();
    let perp_y = az.sin();

    let phase = ((cfg.seed.wrapping_mul(1_597_334_677) ^ 0xA5A5_5A5A) & 0xFFFF) as f32
        * (std::f32::consts::TAU / 65_536.0);
    let heights = hf.combined_heights();

    let bed = &mut hf.bedrock[..n];
    let sed = &mut hf.sediment[..n];
    let hard = &mut hf.hardness[..n];
    let rdep = &mut hf.river_depth[..n];

    for y in 0..h {
        let dy = y as f32 * cell_m - cy;
        let row_off = y * w;
        let h_row = &heights[row_off..row_off + w];
        let b_row = &mut bed[row_off..row_off + w];
        let s_row = &mut sed[row_off..row_off + w];
        let hd_row = &mut hard[row_off..row_off + w];
        let rd_row = &mut rdep[row_off..row_off + w];
        for (x, ((((&z, bv), sv), hdv), rdv)) in h_row
            .iter()
            .zip(b_row)
            .zip(s_row)
            .zip(hd_row)
            .zip(rd_row)
            .enumerate()
        {
            if !z.is_finite() {
                continue;
            }
            let dx = x as f32 * cell_m - cx;
            let along = dx * dir_x + dy * dir_y;
            if along < -half_len || along > half_len {
                continue;
            }

            let s = ((along + half_len) / len).clamp(0.0, 1.0);
            let head_taper = smoothstep(0.0, 0.10, s);
            let half_w = 0.5 * head_w * flare_ratio.powf(s);
            let sinuosity = (half_w * 0.14) * (std::f32::consts::TAU * 1.15 * s + phase).sin();
            let across = dx * perp_x + dy * perp_y - sinuosity;
            let u = across.abs() / half_w.max(1.0);
            if u >= 1.35 {
                continue;
            }

            let bank_blend = (1.0 - smoothstep(0.95, 1.35, u)) * head_taper;
            if bank_blend <= 1e-5 {
                continue;
            }

            let chan_depth = depth * (0.42 + 0.58 * s);
            let target_z = if u < 0.48 {
                let cu = u / 0.48;
                let bed_shape = 1.0 - smoothstep(0.0, 1.0, cu);
                sea - chan_depth * bed_shape - flat_band * 0.25 * (1.0 - bed_shape)
            } else {
                let fu = ((u - 0.48) / 0.52).clamp(0.0, 1.0);
                sea - flat_band * 0.25 + flat_band * 1.25 * smoothstep(0.0, 1.0, fu)
            };

            let new_z = z + (target_z - z) * bank_blend;
            let delta = new_z - z;
            if delta < 0.0 {
                let cut = -delta;
                let from_sed = (*sv).min(cut);
                *sv -= from_sed;
                *bv -= cut - from_sed;
            } else {
                *sv += delta;
            }

            if u < 1.0 {
                let silt_w = (1.0 - u) * head_taper;
                *hdv = (*hdv * (1.0 - 0.45 * silt_w)).clamp(0.12, 0.95);
                if new_z < sea {
                    let wd = (sea - new_z) * head_taper;
                    if wd > *rdv {
                        *rdv = wd;
                    }
                }
            }
        }
    }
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

    #[test]
    fn karst_dissolve_creates_bounded_closed_sinkholes_and_is_deterministic() {
        use crate::mask::{FloodConfig, FloodMode, simulate_flood};

        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 600.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        a.bedrock.fill(300.0);
        let mut b = a.clone();

        let cfg = KarstConfig {
            count: 14,
            radius_m: 75.0,
            depth_m: 35.0,
            steepness: 2.5,
            fissures: 0.35,
            seed: 77,
        };
        apply_karst_dissolve(&mut a, cfg);
        apply_karst_dissolve(&mut b, cfg);

        // 1. Deterministic bit-exact reproducibility & zero non-finite cells
        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.sediment, b.sediment);

        // 2. Elevation drop strictly bounded by `cfg.depth_m` and carves genuine dolines
        let (lo, hi) = a.elevation_range();
        let max_drop = 300.0 - lo;
        assert!(
            max_drop > 18.0 && max_drop <= cfg.depth_m + 1e-3,
            "karst drop {max_drop:.2}m must be in (18, {}]",
            cfg.depth_m
        );
        assert!((hi - 300.0).abs() < 1e-3);

        // 3. Enclosed karst dolines hold strictly positive Priority-Flood storage volume
        let fl = simulate_flood(
            &a,
            FloodConfig {
                mode: FloodMode::Lake,
                level_m: 0.0,
                max_depth_m: None,
            },
        );
        assert!(
            fl.total_volume_m3 > 50_000.0 && fl.max_depth_m > 15.0,
            "expected positive closed-basin karst sinkhole storage, got vol={:.1} max_d={:.2}",
            fl.total_volume_m3,
            fl.max_depth_m
        );
    }

    #[test]
    fn stratovolcano_forms_concave_caldera_lake_and_drains_on_directional_breach() {
        use crate::mask::{FloodConfig, FloodMode, simulate_flood};

        let scale = WorldScale {
            world_size_m: 3200.0, // 81x81 => cell_m = 40m
            max_elevation_m: 2000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let base_cfg = StratovolcanoConfig {
            x: 0.5,
            y: 0.5,
            radius_m: 1200.0,
            height_m: 1600.0,
            caldera_ratio: 0.24,
            caldera_depth_m: 350.0,
            breach_angle_deg: None,
            gullies: 16,
            seed: 42,
        };

        // 1. Sealed stratovolcano caldera
        let mut sealed = HeightField::new(81, 81, scale);
        apply_stratovolcano(&mut sealed, base_cfg);
        assert_eq!(sealed.count_non_finite(), 0);

        let h_center = sealed.elevation(40, 40);
        // Sample rim around r = caldera_ratio * radius_m = 288m (~7.2 cells from center)
        let h_rim = [
            sealed.elevation(47, 40),
            sealed.elevation(33, 40),
            sealed.elevation(40, 47),
            sealed.elevation(40, 33),
        ]
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
        assert!(
            h_center < h_rim - 0.5 * base_cfg.caldera_depth_m,
            "caldera center ({h_center:.1}m) must sit > 0.5*caldera_depth below rim ({h_rim:.1}m)"
        );

        let fl_sealed = simulate_flood(
            &sealed,
            FloodConfig {
                mode: FloodMode::Lake,
                level_m: 0.0,
                max_depth_m: None,
            },
        );
        assert!(
            fl_sealed.total_volume_m3 > 5_000_000.0 && fl_sealed.max_depth_m > 200.0,
            "sealed caldera must retain crater lake, got vol={:.1} max_d={:.1}",
            fl_sealed.total_volume_m3,
            fl_sealed.max_depth_m
        );

        // 2. Breached stratovolcano (breach_angle = 0 deg East) drains crater lake dramatically
        let mut breached = HeightField::new(81, 81, scale);
        apply_stratovolcano(
            &mut breached,
            StratovolcanoConfig {
                breach_angle_deg: Some(0.0),
                ..base_cfg
            },
        );
        let fl_breached = simulate_flood(
            &breached,
            FloodConfig {
                mode: FloodMode::Lake,
                level_m: 0.0,
                max_depth_m: None,
            },
        );
        assert!(
            fl_breached.total_volume_m3 < fl_sealed.total_volume_m3 * 0.20,
            "breached caldera must drain crater lake: breached={:.1} vs sealed={:.1}",
            fl_breached.total_volume_m3,
            fl_sealed.total_volume_m3
        );
    }

    #[test]
    fn sand_dunes_forms_steeper_leeward_slip_face_and_flips_on_wind_reversal() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 129x129 => cell_m = 10m
            max_elevation_m: 400.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut west_wind = HeightField::new(129, 129, scale);
        west_wind.bedrock.fill(60.0);
        let mut east_wind = west_wind.clone();

        // West wind (270°) pushes sand East (+X): stoss faces West (+dh/dx), steep slip face faces East (-dh/dx)
        apply_sand_dunes(
            &mut west_wind,
            SandDunesConfig {
                azimuth_deg: 270.0,
                wavelength_m: 200.0,
                height_m: 28.0,
                asymmetry: 0.72,
                barchan: 0.35,
                seed: 42,
            },
        );
        // Reversed East wind (90°) pushes sand West (-X): steep slip face now faces West (+dh/dx)
        apply_sand_dunes(
            &mut east_wind,
            SandDunesConfig {
                azimuth_deg: 90.0,
                wavelength_m: 200.0,
                height_m: 28.0,
                asymmetry: 0.72,
                barchan: 0.35,
                seed: 42,
            },
        );

        assert_eq!(west_wind.count_non_finite(), 0);
        assert_eq!(east_wind.count_non_finite(), 0);

        let measure_x_slopes = |hf: &HeightField| -> (f32, f32) {
            let mut max_pos = 0.0f32;
            let mut max_neg = 0.0f32;
            for x in 10..118 {
                let dh_dx = (hf.elevation(x + 1, 64) - hf.elevation(x - 1, 64)) / 20.0;
                if dh_dx > max_pos {
                    max_pos = dh_dx;
                }
                if -dh_dx > max_neg {
                    max_neg = -dh_dx;
                }
            }
            (max_pos, max_neg)
        };

        let (w_stoss, w_slip) = measure_x_slopes(&west_wind);
        assert!(
            w_slip > w_stoss * 1.8,
            "west-wind leeward slip ({w_slip:.3}) must exceed windward stoss ({w_stoss:.3}) by >1.8x"
        );

        let (e_slip, e_stoss) = measure_x_slopes(&east_wind);
        assert!(
            e_slip > e_stoss * 1.8,
            "reversed east-wind leeward slip ({e_slip:.3}) must flip direction and exceed stoss ({e_stoss:.3}) by >1.8x"
        );
    }

    #[test]
    fn mesa_strata_turns_uniform_ramp_into_bimodal_bench_and_cliff_slopes() {
        // Uniform linear ramp at ~21.8° slope (0.40 m/m): 100% cells start in [20°, 24°]
        let scale = WorldScale {
            world_size_m: 1280.0, // 129x129 => cell_m = 10m
            max_elevation_m: 800.0,
            sea_level_m: -50.0,
            tileable: false,
        };
        let mut hf = HeightField::new(129, 129, scale);
        for y in 0..129 {
            for x in 0..129 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = 40.0 + (x as f32) * 4.0; // 40m -> 552m (0.40 m/m => 21.80°)
            }
        }

        apply_mesa_strata(
            &mut hf,
            MesaStrataConfig {
                layers: 5,
                caprock: 0.78,
                sharpness: 4.0,
                dip_x: 0.0,
                dip_y: 0.0,
                seed: 0,
            },
        );
        assert_eq!(hf.count_non_finite(), 0);

        let mut flat_bench = 0usize; // < 12°
        let mut mid_band = 0usize; // 18°..26° (original ramp slope band)
        let mut steep_cliff = 0usize; // > 35°
        let mut total = 0usize;
        for x in 8..120 {
            let deg = hf.slope_rad(x, 64).to_degrees();
            total += 1;
            if deg < 12.0 {
                flat_bench += 1;
            } else if (18.0..=26.0).contains(&deg) {
                mid_band += 1;
            } else if deg > 35.0 {
                steep_cliff += 1;
            }
        }
        assert!(
            flat_bench > total / 3,
            "expected prominent flat caprock benches (<12°), got {flat_bench}/{total}"
        );
        assert!(
            steep_cliff > total / 10,
            "expected prominent vertical sandstone cliffs (>35°), got {steep_cliff}/{total}"
        );
        assert!(
            mid_band < flat_bench && mid_band < steep_cliff,
            "expected bimodal slope distribution with trough in mid band: flat={flat_bench}, mid={mid_band}, cliff={steep_cliff}"
        );
    }

    #[test]
    fn impact_crater_forms_complex_central_peak_rim_and_simple_bowl_lake() {
        use crate::mask::{FloodConfig, FloodMode, simulate_flood};

        let scale = WorldScale {
            world_size_m: 2560.0, // 81x81 => cell_m = 32m
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let datum = 300.0f32;

        // 1. Complex crater with central rebound peak
        let mut complex = HeightField::new(81, 81, scale);
        complex.bedrock.fill(datum);
        apply_impact_crater(
            &mut complex,
            ImpactCraterConfig {
                x: 0.5,
                y: 0.5,
                radius_m: 560.0,
                depth_m: 180.0,
                rim_height_m: 65.0,
                central_peak: 0.40,
                ejecta: 0.45,
                seed: 42,
            },
        );
        assert_eq!(complex.count_non_finite(), 0);
        let h_center = complex.elevation(40, 40);
        // Annular moat sits ~7 cells (~224m = 0.40 R) from center
        let h_moat = complex.elevation(47, 40);
        // Rim crest sits ~17-18 cells (~560m = 1.0 R) from center
        let h_rim = (55..=60)
            .map(|x| complex.elevation(x, 40))
            .fold(0.0f32, f32::max);
        assert!(
            h_center > h_moat + 20.0,
            "complex crater central peak ({h_center:.1}m) must rise >20m above annular moat ({h_moat:.1}m)"
        );
        assert!(
            h_rim > datum + 45.0,
            "crater rim ({h_rim:.1}m) must rise well above ambient datum ({datum:.1}m)"
        );

        // 2. Simple crater (central_peak == 0) degenerates into monotonic concave bowl holding positive lake volume
        let mut simple = HeightField::new(81, 81, scale);
        simple.bedrock.fill(datum);
        apply_impact_crater(
            &mut simple,
            ImpactCraterConfig {
                x: 0.5,
                y: 0.5,
                radius_m: 560.0,
                depth_m: 180.0,
                rim_height_m: 65.0,
                central_peak: 0.0,
                ejecta: 0.3,
                seed: 42,
            },
        );
        assert_eq!(simple.count_non_finite(), 0);
        assert!(simple.elevation(40, 40) < simple.elevation(47, 40));
        assert!(simple.elevation(47, 40) < simple.elevation(57, 40));
        let fl = simulate_flood(
            &simple,
            FloodConfig {
                mode: FloodMode::Lake,
                level_m: 0.0,
                max_depth_m: None,
            },
        );
        assert!(
            fl.total_volume_m3 > 50_000_000.0 && fl.max_depth_m > 180.0,
            "simple crater bowl must hold deep Priority-Flood lake: vol={:.1} max_d={:.1}",
            fl.total_volume_m3,
            fl.max_depth_m
        );
    }

    #[test]
    fn impact_crater_ejecta_is_deterministic_and_bounded_finite() {
        let scale = WorldScale {
            world_size_m: 3600.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let cfg = ImpactCraterConfig::default();
        let mut a = HeightField::new(65, 65, scale);
        a.bedrock.fill(250.0);
        let mut b = a.clone();
        apply_impact_crater(&mut a, cfg);
        apply_impact_crater(&mut b, cfg);
        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.sediment, b.sediment);
        // Far corner (~2545m = 4.24*R > 2.6*R) stays completely undisturbed
        assert!((a.elevation(0, 0) - 250.0).abs() < 1e-4);
    }

    #[test]
    fn badlands_etches_dense_knife_ridge_rills_bounded_by_depth_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = a.idx(x, y);
                // Smooth 20° dome/hillslope
                let r = ((x as f32 - 32.0).hypot(y as f32 - 32.0)) * 20.0;
                a.bedrock[i] = (420.0 - r * 0.36).max(60.0);
            }
        }
        let orig = a.bedrock.clone();
        let mut b = a.clone();
        let cfg = BadlandsConfig {
            scale_m: 120.0,
            depth_m: 45.0,
            sharpness: 3.0,
            rills: 0.65,
            seed: 42,
        };
        apply_badlands(&mut a, cfg);
        apply_badlands(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        let mut max_cut = 0.0f32;
        let mut cut_cells = 0usize;
        for (&z0, &z1) in orig.iter().zip(a.bedrock.iter()) {
            let cut = z0 - z1;
            assert!(
                (-1e-4..=45.01).contains(&cut),
                "badlands cut {cut:.2}m out of [0, 45m]"
            );
            if cut > 8.0 {
                cut_cells += 1;
            }
            if cut > max_cut {
                max_cut = cut;
            }
        }
        assert!(max_cut > 20.0 && cut_cells > 500, "badlands must carve dense rills: max={max_cut:.1}m cells={cut_cells}");
    }

    #[test]
    fn lava_flow_conserves_volume_flows_strictly_downslope_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = a.idx(x, y);
                // Uniform 20° plane sloping down toward +y
                a.bedrock[i] = 600.0 - (y as f32) * 7.28;
            }
        }
        let orig = a.bedrock.clone();
        let mut b = a.clone();

        let cfg = LavaFlowConfig {
            x: 0.5,
            y: 0.25,
            volume_m3: 1_500_000.0,
            thickness_m: 14.0,
            viscosity: 0.55,
            steps: 70,
            seed: 42,
        };
        let (res_a, mask_a) = apply_lava_flow(&mut a, cfg);
        let (res_b, _) = apply_lava_flow(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert!((res_a.added_volume_m3 - res_b.added_volume_m3).abs() < 1e-3);
        let vol_err = (res_a.added_volume_m3 - cfg.volume_m3 as f64).abs() / cfg.volume_m3 as f64;
        assert!(
            vol_err < 0.005,
            "lava volume conservation error {:.3}% (got {:.1} vs {:.1})",
            vol_err * 100.0,
            res_a.added_volume_m3,
            cfg.volume_m3
        );
        assert!(res_a.runout_m > 120.0, "lava must flow clearly downslope, runout={:.1}m", res_a.runout_m);

        // Vent is at y = 16; strictly zero lava may creep uphill to y <= 13
        let mut uphill_added = 0.0f32;
        let mut downslope_added = 0.0f32;
        for y in 0..65 {
            for x in 0..65 {
                let i = y * 65 + x;
                let dh = a.bedrock[i] - orig[i];
                assert!(dh >= -1e-5, "lava must never erode terrain");
                if y <= 13 {
                    uphill_added += dh;
                } else if y >= 18 {
                    downslope_added += dh;
                }
            }
        }
        assert!(uphill_added < 1e-4, "lava crept uphill: {uphill_added:.3}m");
        assert!(downslope_added > 100.0, "expected substantial downslope tongue: {downslope_added:.1}m");
        let (mlo, mhi) = mask_a.range();
        assert!(mlo >= 0.0 && mhi > 0.99);
    }

    #[test]
    fn lava_flow_converges_into_transverse_valley_and_raises_basalt_hardness() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        hf.hardness.fill(0.35);
        for y in 0..65 {
            for x in 0..65 {
                let i = hf.idx(x, y);
                // Sloping toward +y with a V-shaped valley centered along x = 32
                let slope_z = 500.0 - (y as f32) * 5.0;
                let valley_wall = ((x as f32 - 32.0).abs() * 3.5).min(120.0);
                hf.bedrock[i] = slope_z + valley_wall;
            }
        }
        let orig = hf.bedrock.clone();
        // Release lava slightly off-axis on the valley flank (x = 0.38, y = 0.20)
        let (res, _) = apply_lava_flow(
            &mut hf,
            LavaFlowConfig {
                x: 0.38,
                y: 0.20,
                volume_m3: 2_000_000.0,
                thickness_m: 16.0,
                viscosity: 0.50,
                steps: 90,
                seed: 77,
            },
        );
        assert_eq!(hf.count_non_finite(), 0);
        assert!(res.added_volume_m3 > 1_900_000.0);

        // Downslope valley floor (x in 30..=34, y in 26..50) must collect much more lava than far ridge (x in 52..60)
        let mut valley_sum = 0.0f32;
        let mut ridge_sum = 0.0f32;
        let mut max_hard = 0.0f32;
        for y in 26..50 {
            for x in 30..=34 {
                let i = y * 65 + x;
                valley_sum += hf.bedrock[i] - orig[i];
                max_hard = max_hard.max(hf.hardness[i]);
            }
            for x in 52..=56 {
                let i = y * 65 + x;
                ridge_sum += hf.bedrock[i] - orig[i];
            }
        }
        assert!(
            valley_sum > 200.0 && valley_sum > ridge_sum * 10.0,
            "lava must channel into valley floor (valley={valley_sum:.1}m vs ridge={ridge_sum:.1}m)"
        );
        assert!(max_hard > 0.55, "cooled basalt must harden bedrock: {max_hard:.3}");
    }

    #[test]
    fn fault_scarp_produces_exact_vertical_throw_and_lateral_strike_slip_offset() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };

        // 1. Pure dip-slip throw = 80m on horizontal datum => exact 80.0m step between blocks (< 0.1m)
        let mut flat = HeightField::new(65, 65, scale);
        flat.bedrock.fill(300.0);
        apply_fault_scarp(
            &mut flat,
            FaultScarpConfig {
                x0: 0.1,
                y0: 0.5,
                x1: 0.9,
                y1: 0.5,
                throw_m: 80.0,
                strike_slip_m: 0.0,
                width_m: 40.0,
                seed: 42,
            },
        );
        assert_eq!(flat.count_non_finite(), 0);
        let z_footwall = flat.elevation(32, 16); // y = 320m (s = -320m << -half_w)
        let z_hanging = flat.elevation(32, 48); // y = 960m (s = +320m >> +half_w)
        let diff = z_hanging - z_footwall;
        assert!(
            (diff - 80.0).abs() < 0.1,
            "expected exact 80.0m throw, got {diff:.4}m (foot={z_footwall:.2}, hang={z_hanging:.2})"
        );

        // 2. Pure strike-slip = 120m across a straight N-S ridge centered at x = 500m (col 25)
        let mut ridge = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let px = x as f32 * 20.0;
                let dist = (px - 500.0).abs();
                let i = ridge.idx(x, y);
                ridge.bedrock[i] = 200.0 + 150.0 * (-0.5 * (dist / 50.0).powi(2)).exp();
            }
        }
        apply_fault_scarp(
            &mut ridge,
            FaultScarpConfig {
                x0: 0.0,
                y0: 0.5,
                x1: 1.0,
                y1: 0.5,
                throw_m: 0.0,
                strike_slip_m: 120.0,
                width_m: 40.0,
                seed: 42,
            },
        );
        assert_eq!(ridge.count_non_finite(), 0);
        let find_crest_x = |row: usize| -> f32 {
            let mut best_x = 0usize;
            let mut best_z = f32::NEG_INFINITY;
            for x in 0..65 {
                let z = ridge.elevation(x, row);
                if z > best_z {
                    best_z = z;
                    best_x = x;
                }
            }
            best_x as f32 * 20.0
        };
        let north_crest = find_crest_x(16); // footwall stays at 500m
        let south_crest = find_crest_x(48); // hanging wall shifted +120m to 620m
        assert!(
            (north_crest - 500.0).abs() < 1e-3,
            "footwall crest must remain at 500m, got {north_crest}"
        );
        assert!(
            (south_crest - 620.0).abs() < 1e-3,
            "hanging-wall crest must shift by exact +120m to 620m, got {south_crest}"
        );
    }

    #[test]
    fn fault_scarp_is_deterministic_finite_and_handles_reverse_throw() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(49, 49, scale);
        a.bedrock.fill(400.0);
        let mut b = a.clone();
        let cfg = FaultScarpConfig {
            x0: 0.2,
            y0: 0.2,
            x1: 0.8,
            y1: 0.8,
            throw_m: -60.0,
            strike_slip_m: -80.0,
            width_m: 50.0,
            seed: 99,
        };
        apply_fault_scarp(&mut a, cfg);
        apply_fault_scarp(&mut b, cfg);
        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.hardness, b.hardness);
        // Negative throw reverses block order: (x=10, y=38) is on s > 0 (dropped) vs (x=38, y=10) on s < 0 (raised)
        let z_left = a.elevation(10, 38);
        let z_right = a.elevation(38, 10);
        assert!((z_left - z_right + 60.0).abs() < 0.2, "expected -60m reverse throw, got {:.2}", z_left - z_right);
    }

    #[test]
    fn contour_terraces_creates_exact_step_benches_and_reduces_tread_slope() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 129x129 => cell_m = 10m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Uniform ~15° ramp rising from 20m to 360m along +y
        let mut ramp = HeightField::new(129, 129, scale);
        for y in 0..129 {
            for x in 0..129 {
                let i = ramp.idx(x, y);
                ramp.bedrock[i] = 20.0 + (y as f32) * 2.68; // tan(15°) = 0.268 => 2.68 m/cell
            }
        }
        let mut clone_b = ramp.clone();
        let cfg = ContourTerracesConfig {
            step_m: 25.0,
            flatness: 0.85,
            berm_m: 1.5,
            min_slope_deg: 4.0,
            max_slope_deg: 38.0,
        };
        apply_contour_terraces(&mut ramp, cfg);
        apply_contour_terraces(&mut clone_b, cfg);
        assert_eq!(ramp.count_non_finite(), 0);
        assert_eq!(ramp.bedrock, clone_b.bedrock);
        assert_eq!(ramp.sediment, clone_b.sediment);

        // Verify bench treads drop dramatically below the original 15° slope and sit at 25.0m steps
        let mut flat_tread_cells = 0usize;
        for y in 15..115 {
            let s = ramp.slope_rad(64, y).to_degrees();
            if s < 5.5 {
                flat_tread_cells += 1;
            }
        }
        assert!(
            flat_tread_cells >= 40,
            "expected wide flat terrace treads (<5.5°), got only {flat_tread_cells} rows"
        );

        // Sample two successive mid-tread benches separated by 25m of original ramp (~9.33 cells -> compare k=3 vs k=4)
        let mut z_k3 = None;
        let mut z_k4 = None;
        for y in 10..120 {
            let orig_z = 20.0 + (y as f32) * 2.68;
            let f = (orig_z / 25.0).fract();
            if (0.38..=0.62).contains(&f) {
                let k = (orig_z / 25.0).floor() as i32;
                if k == 3 && z_k3.is_none() {
                    z_k3 = Some(ramp.elevation(64, y));
                } else if k == 4 && z_k4.is_none() {
                    z_k4 = Some(ramp.elevation(64, y));
                }
            }
        }
        let step_gap = z_k4.unwrap() - z_k3.unwrap();
        assert!(
            (step_gap - 25.0).abs() < 1.0,
            "terrace bench vertical spacing must be ~25.0m, got {step_gap:.2}m"
        );
    }

    #[test]
    fn contour_terraces_respects_slope_band_preserving_flats_and_sheer_cliffs() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let cfg = ContourTerracesConfig::default();

        // 1. 0° horizontal plateau (< min_slope=4°) must remain completely untouched
        let mut flat = HeightField::new(33, 33, scale);
        flat.bedrock.fill(112.5);
        apply_contour_terraces(&mut flat, cfg);
        assert!((flat.elevation(16, 16) - 112.5).abs() < 1e-4);

        // 2. 62° sheer rock cliff (> max_slope=38°) must remain untouched
        let mut cliff = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                let i = cliff.idx(x, y);
                cliff.bedrock[i] = 100.0 + (y as f32) * 75.0; // tan 62° = 1.88 * 40m = 75m/cell
            }
        }
        let before = cliff.combined_heights();
        apply_contour_terraces(&mut cliff, cfg);
        assert!((cliff.elevation(16, 16) - before[16 * 33 + 16]).abs() < 1e-4);
    }

    #[test]
    fn fjord_carve_cuts_deep_sub_sea_u_trough_with_steep_walls_and_headwall() {
        let scale = WorldScale {
            world_size_m: 1600.0, // 81x81 => cell_m = 20m
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(81, 81, scale);
        hf.bedrock.fill(220.0); // Coastal granite plateau at +220m

        apply_fjord_carve(
            &mut hf,
            FjordCarveConfig {
                x0: 0.5,
                y0: 0.0,
                x1: 0.5,
                y1: 0.78,
                width_m: 240.0,
                depth_m: 260.0,
                wall_steepness: 3.0,
                sea_level_m: 0.0,
                meanders: 0.0,
                seed: 42,
            },
        );
        assert_eq!(hf.count_non_finite(), 0);
        // Center of fjord trough (x=40, y=30) must excavate deeply below sea level (< -40m)
        let floor_z = hf.elevation(40, 30);
        assert!(floor_z < -40.0, "fjord trough floor must be deep sub-sea, got {floor_z:.1}m");
        // Flat U-bottom: adjacent center cell (x=42, +40m from axis) also deeply submerged
        assert!(hf.elevation(42, 30) < -30.0);
        // Steep glaciated wall along rim (x=45..47) vs untouched plateau (x=65)
        assert!((hf.elevation(65, 30) - 220.0).abs() < 1e-4);
        let wall_slope = (44..=47)
            .map(|x| hf.slope_rad(x, 30).to_degrees())
            .fold(0.0f32, f32::max);
        assert!(wall_slope > 45.0, "fjord wall must be steep (>45°), got {wall_slope:.1}°");
        // Behind cirque headwall (y=75, t=0.94/0.78 > 1.15) stays high plateau
        assert!((hf.elevation(40, 75) - 220.0).abs() < 1e-4);
    }

    #[test]
    fn fjord_carve_is_deterministic_finite_and_preserves_distant_plateau() {
        let scale = WorldScale {
            world_size_m: 1600.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        a.bedrock.fill(260.0);
        let mut b = a.clone();
        let cfg = FjordCarveConfig {
            meanders: 0.15,
            seed: 87,
            ..FjordCarveConfig::default()
        };
        apply_fjord_carve(&mut a, cfg);
        apply_fjord_carve(&mut b, cfg);
        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.glacial, b.glacial);
        assert!((a.elevation(2, 32) - 260.0).abs() < 1e-4);
        assert!(a.elevation_range().0 < -40.0);
    }

    #[test]
    fn cirque_carves_steep_headwall_opposite_open_mouth_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1600.0, // 81x81 => cell_m = 20m
            max_elevation_m: 1600.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(81, 81, scale);
        a.bedrock.fill(900.0);
        let mut b = a.clone();

        // Opening faces North (azimuth = 0°, -y); steep headwall faces South (+y)
        let cfg = CirqueConfig {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 0.0,
            radius_m: 320.0,
            depth_m: 160.0,
            headwall: 2.5,
        };
        apply_cirque(&mut a, cfg);
        apply_cirque(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.glacial, b.glacial);

        // Basin floor depressed deeply near center (x=40, y=40)
        let floor_z = a.elevation(40, 40);
        assert!(floor_z < 760.0, "cirque floor expected < 760m, got {floor_z:.1}m");
        assert!(a.glacial[a.idx(40, 40)] > 100.0);

        // Max slope along South headwall (y=50..=58) must strictly exceed open North mouth slope (y=22..=30)
        let headwall_max = (50..=58)
            .map(|y| a.slope_rad(40, y).to_degrees())
            .fold(0.0f32, f32::max);
        let mouth_max = (22..=30)
            .map(|y| a.slope_rad(40, y).to_degrees())
            .fold(0.0f32, f32::max);
        assert!(
            headwall_max > mouth_max + 8.0,
            "cirque headwall ({headwall_max:.1}°) must be significantly steeper than open mouth ({mouth_max:.1}°)"
        );
    }

    #[test]
    fn atoll_builds_emergent_coral_rim_lagoon_and_navigable_reef_pass() {
        let scale = WorldScale {
            world_size_m: 2560.0, // 65x65 => cell_m = 40m
            max_elevation_m: 400.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        a.bedrock.fill(-120.0);
        let mut b = a.clone();

        // Reef pass at East (90° = +x); intact opposite rim at West (270° = -x)
        let cfg = AtollConfig {
            x: 0.5,
            y: 0.5,
            radius_m: 560.0,
            rim_width_m: 120.0,
            rim_height_m: 14.0,
            lagoon_depth_m: 36.0,
            pass_angle_deg: Some(90.0),
            seed: 93,
        };
        apply_atoll(&mut a, cfg);
        apply_atoll(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.sediment, b.sediment);

        // Central lagoon submerged near -lagoon_depth_m
        let lag_z = a.elevation(32, 32);
        assert!(lag_z < -20.0 && lag_z > -45.0, "lagoon center expected near -36m, got {lag_z:.1}m");

        // Intact West rim (x = 15..22, y = 32) rises clearly above sea level
        let west_rim_max = (15..=22)
            .map(|x| a.elevation(x, 32))
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(west_rim_max > 8.0, "intact coral rim must emerge above sea level, got {west_rim_max:.2}m");

        // East reef pass (x = 42..49, y = 32) is breached below sea level & far lower than intact rim
        let east_pass_max = (42..=49)
            .map(|x| a.elevation(x, 32))
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            east_pass_max < -5.0 && east_pass_max + 15.0 < west_rim_max,
            "reef pass ({east_pass_max:.2}m) must breach below sea level vs intact rim ({west_rim_max:.2}m)"
        );

        // Closed atoll (pass_angle_deg = None) keeps East rim emergent too
        let mut closed = HeightField::new(65, 65, scale);
        closed.bedrock.fill(-120.0);
        apply_atoll(&mut closed, AtollConfig { pass_angle_deg: None, ..cfg });
        let closed_east = (42..=49)
            .map(|x| closed.elevation(x, 32))
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(closed_east > 8.0, "closed atoll East rim expected > 8m, got {closed_east:.2}m");
    }

    #[test]
    fn moraine_deposits_asymmetric_terminal_arc_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1600.0, // 81x81 => cell_m = 20m
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(81, 81, scale);
        a.bedrock.fill(400.0);
        let mut b = a.clone();

        // Downstream exit faces North (0° = -y): crest at y = 40 - 320/20 = 24
        let cfg = MoraineConfig {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 0.0,
            radius_m: 320.0,
            width_m: 80.0,
            height_m: 60.0,
            asymmetry: 0.75,
            lateral: 0.6,
            seed: 94,
        };
        apply_moraine(&mut a, cfg);
        apply_moraine(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.sediment, b.sediment);
        assert_eq!(a.bedrock, b.bedrock);

        // Crest along North terminal arc (x=40, y=20..=28) rises strongly via sediment till
        let mut peak_y = 24usize;
        let mut peak_z = f32::NEG_INFINITY;
        for y in 20..=28 {
            let z = a.elevation(40, y);
            if z > peak_z {
                peak_z = z;
                peak_y = y;
            }
        }
        assert!(peak_z > 440.0, "moraine terminal crest expected > 440m, got {peak_z:.1}m");
        assert!(a.sediment[a.idx(40, peak_y)] > 40.0);

        // Asymmetric cross-section: proximal inner slope (y > peak_y) steeper than distal outer slope (y < peak_y)
        let inner_drop = a.elevation(40, peak_y) - a.elevation(40, peak_y + 2);
        let outer_drop = a.elevation(40, peak_y) - a.elevation(40, peak_y - 2);
        assert!(
            inner_drop > outer_drop + 4.0,
            "proximal inner drop ({inner_drop:.2}m) must exceed distal outwash drop ({outer_drop:.2}m)"
        );
    }

    #[test]
    fn salt_flat_flattens_basin_interior_and_preserves_external_high_terrain() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let r = ((x as f32 - 32.0).hypot(y as f32 - 32.0)) * 20.0;
                let ripple = 14.0 * (x as f32 * 0.4).sin() * (y as f32 * 0.35).cos();
                let i = hf.idx(x, y);
                hf.bedrock[i] = if r < 260.0 {
                    160.0 + ripple
                } else {
                    160.0 + (r - 260.0) * 1.2
                };
            }
        }
        let before_rim = hf.elevation(2, 2);

        apply_salt_flat(
            &mut hf,
            SaltFlatConfig {
                level_m: Some(190.0),
                flatness: 0.99,
                polygon_scale_m: 50.0,
                ridge_height_m: 0.0,
                blend_m: 20.0,
                seed: 95,
            },
        );
        assert_eq!(hf.count_non_finite(), 0);
        // External high terrain (r >> 260, z >> 210) must be strictly untouched
        assert!((hf.elevation(2, 2) - before_rim).abs() < 1e-4);

        // Basin interior (26..=38, 26..=38) must converge to near-zero std dev around level_m = 190m
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        let mut cnt = 0usize;
        for y in 26..=38 {
            for x in 26..=38 {
                let z = hf.elevation(x, y) as f64;
                sum += z;
                sq += z * z;
                cnt += 1;
            }
        }
        let mean = sum / cnt as f64;
        let std = (sq / cnt as f64 - mean * mean).max(0.0).sqrt();
        assert!((mean - 190.0).abs() < 1.0, "playa mean expected ~190m, got {mean:.2}m");
        assert!(std < 0.6, "playa interior std expected < 0.6m, got {std:.3}m");

        // With polygonal salt ridges enabled, micro-relief stays strictly bounded by ridge_height_m
        let mut poly = hf.clone();
        apply_salt_flat(
            &mut poly,
            SaltFlatConfig {
                level_m: Some(190.0),
                flatness: 1.0,
                polygon_scale_m: 60.0,
                ridge_height_m: 0.45,
                blend_m: 20.0,
                seed: 95,
            },
        );
        let mut p_min = f32::INFINITY;
        let mut p_max = f32::NEG_INFINITY;
        for y in 26..=38 {
            for x in 26..=38 {
                let z = poly.elevation(x, y);
                p_min = p_min.min(z);
                p_max = p_max.max(z);
            }
        }
        assert!(p_max - p_min > 0.05 && p_max - p_min <= 0.50);
    }

    #[test]
    fn canyon_slot_carves_deep_steep_slot_leaves_far_plateau_untouched_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        a.bedrock.fill(800.0);
        let mut b = a.clone();

        let cfg = CanyonSlotConfig {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 90.0,
            length_m: 900.0,
            width_m: 90.0,
            depth_m: 260.0,
            meander_amp_m: 45.0,
            meander_freq: 1.5,
            strata_steps: 5,
            seed: 19,
        };
        apply_canyon_slot(&mut a, cfg);
        apply_canyon_slot(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.sediment, b.sediment);

        let hs = a.combined_heights();
        let min_center = (20..=44)
            .map(|y| hs[y * 65 + 32])
            .fold(f32::INFINITY, f32::min);
        assert!(
            800.0 - min_center > 180.0,
            "slot canyon should carve deeply: min_center={min_center}"
        );

        let cell_m = a.cell_size_m();
        let mut max_wall_deg = 0.0f32;
        for y in 20..=44 {
            let dz = (hs[(y + 1) * 65 + 32] - hs[(y - 1) * 65 + 32]).abs() / (2.0 * cell_m);
            max_wall_deg = max_wall_deg.max(dz.atan().to_degrees());
        }
        assert!(
            max_wall_deg > 35.0,
            "slot canyon walls should be steep (>35 deg), got {max_wall_deg:.1} deg"
        );

        for y in (0..=6).chain(58..65) {
            for x in 0..65 {
                assert!(
                    (hs[y * 65 + x] - 800.0).abs() < 1e-5,
                    "far plateau perturbed at ({x},{y}): {}",
                    hs[y * 65 + x]
                );
            }
        }
    }

    #[test]
    fn estuary_flares_exponentially_toward_sea_with_smooth_tidal_flats_and_is_deterministic() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 300.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut a = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let u = x as f32 / 64.0;
                a.bedrock[y * 65 + x] = 45.0 * (1.0 - 0.65 * u);
            }
        }
        let mut b = a.clone();

        let cfg = EstuaryConfig {
            x: 0.5,
            y: 0.5,
            azimuth_deg: 90.0,
            length_m: 1000.0,
            head_width_m: 80.0,
            mouth_width_m: 560.0,
            depth_m: 26.0,
            tidal_flat_m: 3.5,
            sea_level_m: Some(0.0),
            seed: 42,
        };
        apply_estuary(&mut a, cfg);
        apply_estuary(&mut b, cfg);

        assert_eq!(a.count_non_finite(), 0);
        assert_eq!(a.bedrock, b.bedrock);
        assert_eq!(a.sediment, b.sediment);

        let hs = a.combined_heights();
        let upstream_w = (0..65).filter(|&y| hs[y * 65 + 18] <= 4.0).count();
        let mouth_w = (0..65).filter(|&y| hs[y * 65 + 52] <= 4.0).count();
        assert!(
            upstream_w >= 2 && mouth_w >= upstream_w * 2,
            "estuary must flare strongly seaward: upstream_w={upstream_w}, mouth_w={mouth_w}"
        );

        let intertidal_cnt = (0..65)
            .filter(|&y| (-5.0..=5.0).contains(&hs[y * 65 + 52]))
            .count();
        assert!(
            intertidal_cnt >= 4,
            "estuary should form graded intertidal tidal flats near sea level: count={intertidal_cnt}"
        );
    }

    #[test]
    fn canyon_slot_and_estuary_honor_north_south_azimuth_orientation() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // North-South slot canyon (azimuth=0) cuts along x = 32, leaving x <= 6 and x >= 58 untouched
        let mut slot = HeightField::new(65, 65, scale);
        slot.bedrock.fill(700.0);
        apply_canyon_slot(
            &mut slot,
            CanyonSlotConfig {
                azimuth_deg: 0.0,
                length_m: 850.0,
                width_m: 80.0,
                depth_m: 200.0,
                meander_amp_m: 25.0,
                ..CanyonSlotConfig::default()
            },
        );
        let hs = slot.combined_heights();
        let center_drop = 700.0
            - (22..=42)
                .map(|x| hs[32 * 65 + x])
                .fold(f32::INFINITY, f32::min);
        assert!(center_drop > 150.0, "N-S slot canyon should cut deeply: {center_drop}");
        assert!((hs[32 * 65 + 4] - 700.0).abs() < 1e-5);
        assert!((hs[32 * 65 + 60] - 700.0).abs() < 1e-5);

        // South-flaring estuary (azimuth=180) is wider at y=52 than at y=18
        let mut est = HeightField::new(65, 65, scale);
        est.bedrock.fill(25.0);
        apply_estuary(
            &mut est,
            EstuaryConfig {
                azimuth_deg: 180.0,
                length_m: 1000.0,
                head_width_m: 70.0,
                mouth_width_m: 500.0,
                depth_m: 22.0,
                sea_level_m: Some(0.0),
                ..EstuaryConfig::default()
            },
        );
        let eh = est.combined_heights();
        let north_w = (0..65).filter(|&x| eh[18 * 65 + x] <= 4.0).count();
        let south_w = (0..65).filter(|&x| eh[52 * 65 + x] <= 4.0).count();
        assert!(
            north_w >= 2 && south_w >= north_w * 2,
            "southward estuary must flare wider toward +y: north_w={north_w}, south_w={south_w}"
        );
    }
}
