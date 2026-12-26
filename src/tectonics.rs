//! Geological tectonic primitives and macro-landform generators:
//! Ridged multifractal, Swiss turbulence, Domain Warping, Voronoi tectonic plates & faults,
//! sedimentary Strata/Terraces (with hardness stratification), Volcano Calderas,
//! Canyon Meanders, Glacial U-Valleys/Fjords, Island/Lagoon Shelves, and Highland Plateaus.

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

/// Applies multi-octave FBM relief (useful for macro undulation or micro rock detail).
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
    /// Grid density of Voronoi plate cells (e.g. `4..10`).
    pub plates: u32,
    /// Mountain belt uplift amplitude along plate boundaries in meters.
    pub uplift_m: f32,
    /// Asymmetric fault scarp offset amplitude in meters.
    pub fault_m: f32,
    /// Warp amplitude applied to plate boundaries for natural arcuate orogens.
    pub boundary_warp: f32,
    pub seed: u32,
}

impl Default for TectonicConfig {
    fn default() -> Self {
        Self {
            plates: 5,
            uplift_m: 900.0,
            fault_m: 320.0,
            boundary_warp: 0.16,
            seed: 101,
        }
    }
}

/// Voronoi tectonic plate collision uplift & fault scarps (`F2 - F1` orogenic ridges + plate elevation steps).
pub fn apply_tectonic_voronoi(hf: &mut HeightField, cfg: TectonicConfig) {
    let w = hf.width;
    let h = hf.height;
    let n_cells = cfg.plates.max(2) as i32;
    let tileable = hf.scale.tileable;
    let warp_p = FractalParams {
        freq: 2.0,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        seed: cfg.seed.wrapping_add(313),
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
            let mut best_plate_h = 0.0f32;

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
                    let sx = cx as f32 + 0.15 + 0.70 * jx;
                    let sy = cy as f32 + 0.15 + 0.70 * jy;
                    let dx = sx - px;
                    let dy = sy - py;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist < d1 {
                        d2 = d1;
                        d1 = dist;
                        let (ph, _) = hash2f(hx, hy, cfg.seed.wrapping_add(7919));
                        best_plate_h = ph;
                    } else if dist < d2 {
                        d2 = dist;
                    }
                }
            }

            // Sharp convergent orogen along plate sutures (small F2 - F1)
            let edge_dist = (d2 - d1).max(0.0);
            let ridge = (1.0 - (edge_dist * 2.1).clamp(0.0, 1.0)).powf(1.85);
            // Smooth tectonic plate shelf difference (thrust fault step)
            let fault = (best_plate_h - 0.5) * cfg.fault_m;
            *cell += ridge * cfg.uplift_m + fault;
        }
    });
}

/// Sedimentary rock strata & terrace configuration (ideal for Grand Canyon / Badlands / Highland ledges).
#[derive(Debug, Clone, Copy)]
pub struct StrataConfig {
    /// Approximate number of major stratigraphic rock beds across the elevation range.
    pub bands: f32,
    /// Terrace flattening strength in `[0.0, 1.0]` (`0.6` = pronounced sandstone ledges & cliff faces).
    pub terrace_strength: f32,
    /// 3D bedding plane tilt along X and Y in meters across the domain.
    pub tilt_x_m: f32,
    pub tilt_y_m: f32,
    /// Geological fold warp amplitude in meters.
    pub fold_amp_m: f32,
    /// Contrast of the rock `hardness` map generated from strata bands (`0..1`).
    pub hardness_contrast: f32,
    pub seed: u32,
}

impl Default for StrataConfig {
    fn default() -> Self {
        Self {
            bands: 14.0,
            terrace_strength: 0.52,
            tilt_x_m: 120.0,
            tilt_y_m: -75.0,
            fold_amp_m: 95.0,
            hardness_contrast: 0.75,
            seed: 503,
        }
    }
}

/// Applies non-uniform tilted/folded sedimentary rock strata to bedrock and writes alternating
/// hard sandstone / soft shale resistance bands into `hf.hardness` so subsequent hydraulic erosion
/// naturally undercuts soft layers and leaves dramatic stepped cliffs.
pub fn apply_strata_terrace(hf: &mut HeightField, cfg: StrataConfig) {
    let w = hf.width;
    let h = hf.height;
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1.0);
    let band_h = span / cfg.bands.max(1.0);
    let tileable = hf.scale.tileable;
    let fold_p = FractalParams {
        freq: 1.6,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        seed: cfg.seed,
        tileable,
    };

    let mut new_hard = vec![0.5f32; w * h];
    // Compute both terraced bedrock and rock hardness in synchronized row pass
    let src_bed = hf.bedrock.clone();
    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let fold = fbm(u, v, fold_p) * cfg.fold_amp_m;
            let tilt = (u - 0.5) * cfg.tilt_x_m + (v - 0.5) * cfg.tilt_y_m;
            let z_strat = (src_bed[y * w + x] + fold + tilt) / band_h;
            // Non-uniform layer thickness via gentle phase modulation
            let phase = z_strat + 0.18 * (z_strat * 1.73).sin() + 0.09 * (z_strat * 3.17).cos();
            let base = phase.floor();
            let frac = phase - base;
            // Smooth cliff-ledge profile: steep riser near 0..0.28, flatter bench 0.28..1.0
            let stepped = if frac < 0.28 {
                let t = frac / 0.28;
                t * t * (3.0 - 2.0 * t) * 0.78
            } else {
                let t = (frac - 0.28) / 0.72;
                0.78 + 0.22 * t
            };
            let terraced_phase = base + stepped;
            let delta = (terraced_phase - phase) * band_h * cfg.terrace_strength.clamp(0.0, 0.95);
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
            // Alternating hard caprock sandstone and soft erodible shale beds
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
    /// Center in normalized UV `(0..1, 0..1)`.
    pub cx: f32,
    pub cy: f32,
    /// Outer cone radius in UV space (e.g. `0.36`).
    pub radius: f32,
    /// Summit rim height in meters above base.
    pub height_m: f32,
    /// Caldera crater radius as fraction of cone radius (e.g. `0.24`).
    pub crater_ratio: f32,
    /// Caldera collapse depth as fraction of summit height (e.g. `0.42`).
    pub crater_depth: f32,
    /// Radial lava ridge / flank gully amplitude.
    pub flank_ridges: f32,
    pub seed: u32,
}

impl Default for VolcanoConfig {
    fn default() -> Self {
        Self {
            cx: 0.48,
            cy: 0.50,
            radius: 0.36,
            height_m: 1650.0,
            crater_ratio: 0.24,
            crater_depth: 0.44,
            flank_ridges: 0.22,
            seed: 709,
        }
    }
}

/// Carves/adds a realistic stratovolcano with concave flanks, jagged caldera collapse rim,
/// eccentric vent breach, and radial lava ribs.
pub fn apply_volcano_caldera(hf: &mut HeightField, cfg: VolcanoConfig) {
    let w = hf.width;
    let h = hf.height;
    let tileable = hf.scale.tileable;
    let rim_p = FractalParams {
        freq: 3.5,
        octaves: 4,
        lacunarity: 2.1,
        gain: 0.5,
        seed: cfg.seed,
        tileable,
    };

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let dx = u - cfg.cx;
            let dy = v - cfg.cy;
            let angle = dy.atan2(dx);
            let radial_mod = 1.0
                + 0.14 * (angle * 3.0 + 0.5).sin()
                + 0.08 * (angle * 7.0 - 1.2).cos()
                + 0.09 * fbm(u, v, rim_p);
            let r = (dx * dx + dy * dy).sqrt() / (cfg.radius.max(0.05) * radial_mod.max(0.5));

            // Realistic concave stratovolcano profile (hyperbolic + Gaussian shoulder)
            let cone = (1.0 / (1.0 + (r * 1.85).powf(2.15)))
                * (1.0 - smoothstep(0.95, 1.55, r));

            // Jagged radial lava ribs & flank chutes
            let rib_signal = ((angle * 11.0 + fbm(u * 2.0, v * 2.0, rim_p) * 2.2).sin().abs())
                .powf(1.6)
                * smoothstep(cfg.crater_ratio * 0.85, cfg.crater_ratio * 1.4, r)
                * (1.0 - smoothstep(0.65, 1.25, r));

            // Caldera collapse pit with steep inner wall & flat volcanic lake floor
            let crater_r = cfg.crater_ratio.clamp(0.08, 0.55);
            let in_crater = 1.0 - smoothstep(crater_r * 0.52, crater_r * 1.04, r);
            // Breach notch on one flank (classic volcanic lagoon entrance)
            let breach_ang = (angle - 0.75).sin().abs();
            let breach = (1.0 - smoothstep(0.0, 0.32, breach_ang))
                * smoothstep(crater_r * 0.5, crater_r * 1.05, r)
                * (1.0 - smoothstep(crater_r * 1.1, crater_r * 2.1, r))
                * 0.28;

            let profile = (cone * (1.0 + cfg.flank_ridges * rib_signal)
                - in_crater * cfg.crater_depth
                - breach)
                .max(-0.25);

            *cell += profile * cfg.height_m;
        }
    });
}

/// Parameters for a sinuous meandering river canyon (Grand Canyon / Horseshoe Bend archetype).
#[derive(Debug, Clone, Copy)]
pub struct CanyonMeanderConfig {
    /// Canyon carve depth in meters.
    pub depth_m: f32,
    /// River channel bottom half-width in normalized UV units.
    pub floor_width: f32,
    /// Upper canyon rim half-width in normalized UV units.
    pub rim_width: f32,
    /// Sinusoidal meander amplitude in UV space.
    pub meander_amp: f32,
    /// Number of S-bends across the map.
    pub meander_freq: f32,
    /// Tributary side-canyon intensity in `[0, 1]`.
    pub tributaries: f32,
    pub seed: u32,
}

impl Default for CanyonMeanderConfig {
    fn default() -> Self {
        Self {
            depth_m: 1180.0,
            floor_width: 0.022,
            rim_width: 0.165,
            meander_amp: 0.21,
            meander_freq: 1.55,
            tributaries: 0.65,
            seed: 907,
        }
    }
}

/// Carves a dramatic meandering river gorge with terraced canyon walls and branching side canyons.
pub fn apply_canyon_meander(hf: &mut HeightField, cfg: CanyonMeanderConfig) {
    let w = hf.width;
    let h = hf.height;
    let noise_p = FractalParams {
        freq: 3.2,
        octaves: 5,
        lacunarity: 2.15,
        gain: 0.52,
        seed: cfg.seed,
        tileable: hf.scale.tileable,
    };
    let trib_p = FractalParams {
        freq: 4.5,
        octaves: 5,
        lacunarity: 2.1,
        gain: 0.52,
        seed: cfg.seed.wrapping_add(443),
        tileable: hf.scale.tileable,
    };

    // Sample a smooth meandering centerline running diagonally across the map for iconic aerial framing
    let samples = 160usize;
    let mut curve = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = i as f32 / (samples - 1) as f32;
        // Diagonal trend from (0.15, 0.0) to (0.85, 1.0) plus strong S-meanders (Horseshoe bend)
        let base_x = 0.22 + 0.56 * t;
        let base_y = t;
        let phase = t * std::f32::consts::TAU * cfg.meander_freq + 0.55;
        let sway = cfg.meander_amp * phase.sin() + 0.35 * cfg.meander_amp * (phase * 1.9 - 0.8).cos();
        // Perpendicular to diagonal
        let cx = base_x + sway * 0.88;
        let cy = base_y - sway * 0.32;
        curve.push((cx, cy, t));
    }

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let wall_jitter = fbm(u, v, noise_p) * 0.042;

            // Distance to main canyon spline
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
            // Inner river gorge (steep) + outer grand amphitheater (stepped wide rim)
            let inner = 1.0 - smoothstep(cfg.floor_width, cfg.floor_width * 2.8, d_eff);
            let outer = 1.0 - smoothstep(cfg.floor_width * 1.4, cfg.rim_width, d_eff);
            let wall_profile = (0.48 * inner + 0.52 * outer.powf(1.35)).clamp(0.0, 1.0);

            // Dendritic tributary side canyons branching off the main gorge
            let trib_ridge = 1.0 - ridged_multifractal(u, v, trib_p, 2.2);
            let trib_zone = smoothstep(cfg.floor_width * 1.5, cfg.rim_width * 0.9, min_d)
                * (1.0 - smoothstep(cfg.rim_width * 0.8, cfg.rim_width * 2.4, min_d));
            let trib_cut = (1.0 - smoothstep(0.18, 0.52, trib_ridge)) * trib_zone * cfg.tributaries * 0.58;

            // Gentle downstream river grade along best_t so water flows naturally from t=0 to t=1
            let river_slope = (1.0 - best_t) * 140.0 * inner;
            let carve = wall_profile.max(trib_cut) * cfg.depth_m - river_slope;
            *cell -= carve.max(0.0);
        }
    });
}

/// Carves a sweeping glacial U-shaped trough and flanking cirque basins (Alpine glacier / Fjord valley).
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
        freq: 2.5,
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
            let center_x = 0.5 + bend * ((v * std::f32::consts::PI * 1.35 - 0.3).sin())
                + fbm(u, v, p) * 0.045;
            let dist = (u - center_x).abs();
            // Classic parabolic U-shaped glacial trough (flat floor + steep glacially scoured walls)
            let norm_d = (dist / valley_width.max(0.03)).clamp(0.0, 2.0);
            let u_shape = if norm_d < 1.0 {
                1.0 - norm_d.powf(2.6)
            } else {
                0.0
            };
            // Valley deepens smoothly downstream toward v=1 (valley mouth / fjord)
            let longitudinal = 0.45 + 0.55 * smoothstep(0.08, 0.92, v);
            let cut = u_shape * longitudinal * depth_m;
            *cell -= cut;
        }
    });
}

/// Shapes an archipelago / volcanic island landmass with shallow turquoise coral lagoon shelf
/// and deep surrounding oceanic abyssal slope.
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
        freq: 3.0,
        octaves: 5,
        lacunarity: 2.1,
        gain: 0.52,
        seed,
        tileable: hf.scale.tileable,
    };

    // Main volcanic island + crescent outer atoll barrier reef + satellite islet
    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let warp = fbm(u, v, coast_p) * 0.09;

            // Primary island distance
            let dx1 = u - 0.47;
            let dy1 = v - 0.49;
            let d1 = (dx1 * dx1 + dy1 * dy1).sqrt() + warp;

            // Secondary volcanic islet
            let dx2 = u - 0.77;
            let dy2 = v - 0.30;
            let d2 = (dx2 * dx2 + dy2 * dy2).sqrt() * 1.75 + warp * 0.7;

            // Curved coral barrier / lagoon reef rim on the south-east side
            let ang = dy1.atan2(dx1);
            let atoll_arc = smoothstep(-0.3, 0.35, (ang - 0.75).cos());
            let reef_ring = (-(d1 - (coast_radius * 1.18)).powi(2) / (0.042 * 0.042)).exp()
                * atoll_arc
                * 0.55;

            let d = d1.min(d2);
            let land_mask = (1.0 - smoothstep(coast_radius * 0.55, coast_radius * 1.02, d) + reef_ring)
                .clamp(0.0, 1.0);
            let lagoon_shelf = 1.0 - smoothstep(coast_radius * 0.95, coast_radius * 1.48, d);

            let current = *cell;
            let land_elev = current * land_mask;
            // Blend into shallow coral lagoon shelf then drop to deep ocean floor
            let ocean_base = sea_floor_m + (shelf_depth_m - sea_floor_m) * lagoon_shelf;
            *cell = ocean_base * (1.0 - land_mask) + land_elev;
        }
    });
}

/// Applies Scottish Highland glaciated plateau, stepped glen escarpments (ideal for waterfalls),
/// and peaty moorland valley basins.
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
        freq: 3.4,
        octaves: 6,
        lacunarity: 2.15,
        gain: 0.54,
        seed: seed.wrapping_add(617),
        tileable: hf.scale.tileable,
    };

    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1).max(1) as f32;
            let warp_u = u + fbm(u, v, macro_p) * 0.12;
            let warp_v = v + fbm(u + 0.4, v + 0.2, macro_p) * 0.12;

            // Stepped highland amphitheater dropping from upper moor (v ~ 0.15) across two basalt escarpments into a loch/wetland strath (v ~ 0.78)
            let shelf_upper = 1.0 - smoothstep(0.32, 0.42, warp_v);
            let shelf_mid = 1.0 - smoothstep(0.58, 0.67, warp_v);
            let plateau = 0.16 + 0.34 * shelf_mid + 0.36 * shelf_upper;

            // Flanking rugged highland Munros / ridges framing the wet strath
            let valley_center = 0.5 + 0.14 * (warp_v * 4.2).sin();
            let valley_dist = (warp_u - valley_center).abs();
            let side_peaks = smoothstep(0.07, 0.34, valley_dist)
                * ridged_multifractal(u, v, crag_p, 2.0)
                * 0.68;

            // Craggy basalt outcrops & glacial hummocks
            let hummocks = swiss_turbulence(u, v, crag_p, 0.18) * 0.22;
            *cell = (plateau + side_peaks + hummocks) * relief_m;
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
                    apply_island_archipelago(&mut hf, -220.0, -14.0, 0.38, 17);
                }
                _ => apply_highland_escarpment(&mut hf, 1200.0, 33),
            }
            assert_eq!(hf.count_non_finite(), 0);
            let (lo, hi) = hf.elevation_range();
            assert!(hi > lo + 50.0, "kind {kind} flat: {lo}..{hi}");
        }
    }
}
