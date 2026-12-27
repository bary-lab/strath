//! Ecological Biome classification (v1.2.0):
//! Crisp snow-vs-granite alpine contrast, vivid Scottish heather & moss glens,
//! lush emerald tropical volcano slopes, and stratified red-rock canyon benches,
//! plus Bridson O(N) Poisson-disk vegetation scatter.

use crate::field::HeightField;
use crate::mask::compute_insolation;
use crate::noise::{FractalParams, Rng, fbm};
use crate::parallel::par_for_each_row_mut;
use std::f32::consts::TAU;

/// Distinct geological & ecological preset themes matching iconic world regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiomeTheme {
    Alpine,
    Canyon,
    Volcanic,
    Highland,
}

impl BiomeTheme {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "alpine" | "alps" | "glacier" => Some(Self::Alpine),
            "canyon" | "grand_canyon" | "redrock" => Some(Self::Canyon),
            "volcanic" | "volcano" | "island" | "lagoon" => Some(Self::Volcanic),
            "highland" | "scottish" | "scotland" | "waterfall" => Some(Self::Highland),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Alpine => "alpine",
            Self::Canyon => "canyon",
            Self::Volcanic => "volcanic",
            Self::Highland => "highland",
        }
    }
}

/// Biome classification parameters.
#[derive(Debug, Clone, Copy)]
pub struct BiomeConfig {
    pub theme: BiomeTheme,
    pub snowline: f32,
    pub timberline: f32,
    pub moisture: f32,
    pub sun_azimuth_deg: f32,
    /// Geographic latitude in degrees (`+45` = Northern Hemisphere; controls multi-azimuth solar insolation).
    pub latitude_deg: f32,
    pub seed: u32,
}

impl BiomeConfig {
    pub fn for_theme(theme: BiomeTheme) -> Self {
        match theme {
            BiomeTheme::Alpine => Self {
                theme,
                snowline: 0.56,
                timberline: 0.44,
                moisture: 1.15,
                sun_azimuth_deg: 122.0,
                latitude_deg: 46.0,
                seed: 101,
            },
            BiomeTheme::Canyon => Self {
                theme,
                snowline: 1.40,
                timberline: 0.22,
                moisture: 0.32,
                sun_azimuth_deg: 228.0,
                latitude_deg: 36.0,
                seed: 202,
            },
            BiomeTheme::Volcanic => Self {
                theme,
                snowline: 1.35,
                timberline: 0.66,
                moisture: 1.45,
                sun_azimuth_deg: 132.0,
                latitude_deg: 21.0,
                seed: 303,
            },
            BiomeTheme::Highland => Self {
                theme,
                snowline: 0.96,
                timberline: 0.38,
                moisture: 1.70,
                sun_azimuth_deg: 118.0,
                latitude_deg: 57.0,
                seed: 404,
            },
        }
    }
}

/// Eight semantic biome channels stored per cell (weights strictly sum to `1.0`):
/// - `0`: Snow / Glacial Ice
/// - `1`: Exposed Cliff Rock (granite / basalt / canyon wall)
/// - `2`: Alpine Meadow / Heather / Desert Scrub
/// - `3`: Conifer / Tropical Forest
/// - `4`: Talus Scree / Alluvial Sand / Beach
/// - `5`: Wetland / Peat Moss / Riparian
/// - `6`: Stratified Sandstone / Volcanic Ash / Bedrock Ledge
/// - `7`: Deep Water / Lagoon / River / Lake
#[derive(Debug, Clone)]
pub struct BiomeMap {
    pub width: usize,
    pub height: usize,
    pub theme: BiomeTheme,
    pub weights: Vec<[f32; 8]>,
    pub wetness: Vec<f32>,
    pub curvature: Vec<f32>,
    /// Multi-azimuth physical solar insolation in `[0.0, 1.0]`.
    pub insolation: Vec<f32>,
    /// Hemispherical Sky-View Factor in `[0.0, 1.0]`.
    pub sky_view: Vec<f32>,
}

impl BiomeMap {
    pub fn splat0_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.weights.len() * 4);
        for w in &self.weights {
            out.push((w[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((w[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((w[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((w[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out
    }

    pub fn splat1_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.weights.len() * 4);
        for w in &self.weights {
            out.push((w[4].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((w[5].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((w[6].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((w[7].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out
    }
}

/// Computes normalized 8-channel Biome Splatmap + topographic wetness & curvature maps.
pub fn compute_biomes(hf: &HeightField, cfg: BiomeConfig) -> BiomeMap {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;
    let (lo, hi) = hf.elevation_range();
    let land_lo = lo.max(sea);
    let land_span = (hi - land_lo).max(1.0);
    let max_flow = hf.flow.iter().copied().fold(1.0f32, f32::max);
    let flow_log_max = max_flow.ln_1p().max(1.0);

    let sun_az = cfg.sun_azimuth_deg.to_radians();
    let sun_dx = sun_az.cos();
    let sun_dz = sun_az.sin();

    let heights = hf.combined_heights();
    let solar = compute_insolation(hf, cfg.latitude_deg);
    let mut weights = vec![[0.0f32; 8]; n];
    let mut wetness = vec![0.0f32; n];
    let mut curvature = vec![0.0f32; n];

    let noise_p = FractalParams {
        freq: 5.5,
        octaves: 4,
        lacunarity: 2.1,
        gain: 0.5,
        seed: cfg.seed,
        tileable: hf.scale.tileable,
    };

    par_for_each_row_mut(&mut curvature, w, |y, row| {
        for (x, c_out) in row.iter_mut().enumerate() {
            let (xm, ym) = hf.coord(x as isize - 1, y as isize);
            let (xp, yp) = hf.coord(x as isize + 1, y as isize);
            let (x2, ym2) = hf.coord(x as isize, y as isize - 1);
            let (x3, yp2) = hf.coord(x as isize, y as isize + 1);
            let hc = heights[y * w + x];
            let avg = 0.25
                * (heights[ym * w + xm]
                    + heights[yp * w + xp]
                    + heights[ym2 * w + x2]
                    + heights[yp2 * w + x3]);
            *c_out = ((hc - avg) / cell_m).clamp(-1.5, 1.5);
        }
    });

    par_for_each_row_mut(&mut wetness, w, |y, row| {
        for (x, wet_out) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let slope_tan = hf.slope_rad(x, y).tan();
            let flow_norm = (hf.flow[i].ln_1p() / flow_log_max).clamp(0.0, 1.0);
            let twi = ((hf.flow[i] + 1.0) / (slope_tan + 0.08)).ln() * 0.14;
            let lake_boost = if hf.lake[i] > 0.2 || heights[i] <= sea + 1.0 {
                1.0
            } else {
                0.0
            };
            let wf_mist = (hf.waterfall[i] * 0.45).min(0.6);
            *wet_out = ((twi * 0.55 + flow_norm * 0.6 + lake_boost + wf_mist) * cfg.moisture)
                .clamp(0.0, 1.0);
        }
    });

    let wet_ref = &wetness;
    let curv_ref = &curvature;
    let h_ref = &heights;
    let insol_ref = &solar.insolation;
    let svf_ref = &solar.sky_view;
    let area_scale = (n as f32 / (512.0 * 512.0)).max(0.06);
    let river_thresh = (340.0 * area_scale).max(20.0);

    par_for_each_row_mut(&mut weights, w, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, dst) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let u = x as f32 / (w - 1).max(1) as f32;
            let elev = h_ref[i];
            let norm_h = ((elev - land_lo) / land_span).clamp(0.0, 1.0);
            let nrm = hf.normal_at(x, y);
            let slope_deg = nrm[1].clamp(0.0, 1.0).acos().to_degrees();
            // Combine physical multi-azimuth solar insolation with local azimuth aspect
            let phys_insol = insol_ref[i];
            let svf = svf_ref[i];
            let aspect_dot = (nrm[0] * sun_dx + nrm[2] * sun_dz).clamp(-1.0, 1.0);
            // Signed insolation anomaly: negative on shaded north slopes, positive on sun-baked south slopes
            let insolation = ((phys_insol - 0.50) * 1.75 + aspect_dot * 0.25).clamp(-1.0, 1.0);
            let shade_cool = (1.0 - phys_insol).clamp(0.0, 1.0);
            let jitter = fbm(u, v, noise_p) * 0.075;
            let wet = (wet_ref[i] + shade_cool * 0.14 * cfg.moisture).clamp(0.0, 1.0);
            let curv = curv_ref[i];
            let sed = hf.sediment[i];
            let wear = hf.wear[i];
            let hard = hf.hardness[i];
            let is_lake = hf.lake[i] > 0.35 || hf.river_depth[i] > 0.25;
            let is_sea = elev < sea;
            let river_w = ((hf.flow[i] / river_thresh) - 0.55).clamp(0.0, 1.0);

            let mut ch = [0.0f32; 8];

            // 7: Water (ocean, lakes, major river channels)
            if is_sea || is_lake {
                ch[7] = 1.0;
            } else {
                ch[7] = (river_w * (1.0 - smoothstep(22.0, 36.0, slope_deg))).clamp(0.0, 0.92);
            }

            let dry = (1.0 - ch[7]).max(0.0);
            if dry > 1e-4 {
                // 0: Snow & glacial ice — shaded north-facing slopes & sheltered gullies (low insolation/SVF)
                // retain deeper snowpacks at lower elevation while sun-baked south slopes melt earlier!
                let snow_elev = norm_h + jitter * 0.85 - insolation * 0.11 + (1.0 - svf) * 0.045 - curv * 0.22;
                let (snow_s0, snow_s1) = match cfg.theme {
                    BiomeTheme::Alpine => (37.0, 53.0),
                    _ => (28.0, 44.0),
                };
                let snow_slope_hold = 1.0 - smoothstep(snow_s0, snow_s1, slope_deg);
                let glacial_bonus = (hf.glacial[i] * 0.14).min(0.48) * snow_slope_hold;
                let snow_w = (smoothstep(cfg.snowline - 0.09, cfg.snowline + 0.12, snow_elev)
                    * snow_slope_hold
                    + glacial_bonus * smoothstep(cfg.snowline - 0.18, cfg.snowline, snow_elev))
                .clamp(0.0, 1.0);

                // 1: Exposed cliff rock — crisp granite/basalt faces on steep slopes & heavily scoured gullies
                let cliff_min = match cfg.theme {
                    BiomeTheme::Highland => 34.0,
                    BiomeTheme::Volcanic => 41.0,
                    BiomeTheme::Alpine => 31.0,
                    BiomeTheme::Canyon => 26.0,
                };
                let cliff_slope = smoothstep(cliff_min, cliff_min + 14.0, slope_deg + jitter * 24.0);
                let wear_expose = (wear / (wear + 18.0)).clamp(0.0, 0.58)
                    * smoothstep(22.0, 38.0, slope_deg);
                let cliff_w = (cliff_slope * 1.2
                    + wear_expose * 0.45
                    + (curv * 0.45).clamp(0.0, 0.28)
                    + insolation.max(0.0) * 0.14 * smoothstep(14.0, 32.0, slope_deg))
                .clamp(0.0, 1.0);

                // 6: Stratified sandstone / volcanic summit cinder / basalt ledges
                let strata_w = match cfg.theme {
                    BiomeTheme::Canyon => {
                        let bench = 0.58 + 0.42 * hard;
                        (bench * smoothstep(10.0, 34.0, slope_deg) + 0.45 * hard).clamp(0.0, 1.0)
                    }
                    BiomeTheme::Volcanic => {
                        (smoothstep(0.68, 0.88, norm_h + jitter) * (0.85 + 0.15 * (1.0 - wet)))
                            .clamp(0.0, 1.0)
                    }
                    BiomeTheme::Highland => smoothstep(30.0, 46.0, slope_deg) * hard * 0.46,
                    BiomeTheme::Alpine => smoothstep(34.0, 50.0, slope_deg) * hard * 0.34,
                };

                // 4: Talus scree / alluvial sand / tropical coral white-sand beach
                let beach_band = if elev >= sea && elev < sea + 22.0 {
                    (1.0 - (elev - sea) / 22.0).powf(1.25)
                        * (1.0 - smoothstep(16.0, 32.0, slope_deg))
                } else {
                    0.0
                };
                let scree_w = (sed / (sed + 7.5)).clamp(0.0, 1.0)
                    * smoothstep(18.0, 34.0, slope_deg)
                    * (1.0 - smoothstep(40.0, 52.0, slope_deg));
                let sand_w = match cfg.theme {
                    BiomeTheme::Volcanic => (beach_band * 2.6 + scree_w * 0.15).clamp(0.0, 1.0),
                    BiomeTheme::Canyon => (scree_w * 0.72 + river_w * 0.24).clamp(0.0, 0.85),
                    _ => (beach_band * 0.8 + scree_w * 0.65 + river_w * 0.22).clamp(0.0, 0.85),
                };

                // 5: Wetland / Peat moss / Riparian green — thrives on cooler shaded north aspects & sheltered valleys
                let moss_shade = 0.78 + 0.52 * shade_cool;
                let riparian = smoothstep(0.32, 0.78, wet)
                    * moss_shade
                    * (1.0 - smoothstep(18.0, 34.0, slope_deg))
                    * (1.0 - smoothstep(cfg.timberline + 0.16, cfg.snowline, norm_h));
                let wetland_w = match cfg.theme {
                    BiomeTheme::Highland => (riparian * 1.65 * (1.0 - norm_h * 0.40)).clamp(0.0, 1.0),
                    BiomeTheme::Canyon => {
                        (smoothstep(0.35, 0.85, river_w + wet * 0.45) * (1.0 - smoothstep(0.0, 0.22, norm_h)))
                            .clamp(0.0, 0.95)
                    }
                    _ => (riparian * 0.72).clamp(0.0, 0.88),
                };

                // 3: Forest (rich alpine conifer valleys, Na-Pali lush tropical emerald ridges on Volcanic!)
                let (f_s0, f_s1) = match cfg.theme {
                    BiomeTheme::Volcanic => (38.0, 52.0),
                    BiomeTheme::Alpine => (26.0, 40.0),
                    _ => (24.0, 38.0),
                };
                let forest_slope = 1.0 - smoothstep(f_s0, f_s1, slope_deg);
                let forest_elev =
                    1.0 - smoothstep(cfg.timberline - 0.10, cfg.timberline + 0.10, norm_h + jitter);
                let forest_w = match cfg.theme {
                    BiomeTheme::Canyon => 0.02 * forest_slope * wet,
                    BiomeTheme::Volcanic => {
                        let above_beach = smoothstep(sea + 6.0, sea + 24.0, elev);
                        (forest_slope * forest_elev * above_beach * 2.2).clamp(0.0, 1.0)
                    }
                    BiomeTheme::Highland => {
                        (forest_slope * forest_elev * 0.72 * (1.0 - wetland_w * 0.42)).clamp(0.0, 0.85)
                    }
                    BiomeTheme::Alpine => {
                        (forest_slope * forest_elev * (1.25 + 0.40 * wet + 0.28 * shade_cool)).clamp(0.0, 1.0)
                    }
                };

                // 2: Alpine meadow / Scottish purple-gold heather moor / canyon desert scrub
                let meadow_base = (1.0 - cliff_w * 0.88)
                    * (1.0 - snow_w * 0.96)
                    * (1.0 - forest_w * 0.76)
                    * (1.0 - sand_w * 0.78);
                let meadow_w = match cfg.theme {
                    BiomeTheme::Highland => (meadow_base * 1.45).clamp(0.08, 1.0),
                    BiomeTheme::Canyon => (meadow_base * (1.0 - strata_w * 0.58) * 0.82).clamp(0.04, 0.82),
                    _ => meadow_base.clamp(0.03, 1.0),
                };

                ch[0] = snow_w * dry * 1.35;
                ch[1] = cliff_w * dry * (1.0 - snow_w * 0.65);
                ch[2] = meadow_w * dry * (1.0 - snow_w * 0.92);
                ch[3] = forest_w * dry * (1.0 - snow_w * 0.96) * (1.0 - cliff_w * 0.72);
                ch[4] = sand_w * dry * (1.0 - snow_w * 0.75);
                ch[5] = wetland_w * dry * (1.0 - snow_w * 0.92) * (1.0 - cliff_w * 0.75);
                ch[6] = strata_w * dry * (1.0 - snow_w * 0.85);
            }

            let sum: f32 = ch.iter().sum();
            if sum > 1e-6 {
                for v in &mut ch {
                    *v /= sum;
                }
            } else {
                ch[1] = 1.0;
            }
            *dst = ch;
        }
    });

    BiomeMap {
        width: w,
        height: h,
        theme: cfg.theme,
        weights,
        wetness,
        curvature,
        insolation: solar.insolation,
        sky_view: solar.sky_view,
    }
}

/// Vegetation or rock scatter instance in metric world space.
#[derive(Debug, Clone, Copy)]
pub struct ScatterInstance {
    pub x_m: f32,
    pub y_m: f32,
    pub elevation_m: f32,
    pub scale: f32,
    pub yaw_rad: f32,
    pub species: &'static str,
}

/// Configuration for Bridson Poisson-disk vegetation & boulder scattering.
#[derive(Debug, Clone, Copy)]
pub struct ScatterConfig {
    pub min_distance_m: f32,
    pub max_instances: usize,
    pub max_slope_deg: f32,
    pub seed: u64,
}

impl Default for ScatterConfig {
    fn default() -> Self {
        Self {
            min_distance_m: 28.0,
            max_instances: 15_000,
            max_slope_deg: 33.0,
            seed: 4242,
        }
    }
}

/// Bridson O(N) Poisson-disk sampling over the terrain filtered by biome habitat suitability,
/// optionally modulated by a `[0, 1]` density mask (`density_mask`).
pub fn scatter_vegetation_masked(
    hf: &HeightField,
    biomes: &BiomeMap,
    cfg: ScatterConfig,
    density_mask: Option<&[f32]>,
) -> Vec<ScatterInstance> {
    let r = cfg.min_distance_m.max(2.0);
    let world_m = hf.scale.world_size_m;
    let grid_cell = r / std::f32::consts::SQRT_2;
    let gw = (world_m / grid_cell).ceil().max(1.0) as usize;
    let gh = gw;
    let mut grid = vec![usize::MAX; gw * gh];
    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    let mut out: Vec<ScatterInstance> = Vec::new();
    let mut rng = Rng::new(cfg.seed);

    let r_sq = r * r;

    let fits = |x: f32, y: f32, grid: &[usize], points: &[[f32; 2]]| -> bool {
        if x < 0.0 || y < 0.0 || x >= world_m || y >= world_m {
            return false;
        }
        let gx = (x / grid_cell) as usize;
        let gy = (y / grid_cell) as usize;
        let x0 = gx.saturating_sub(2);
        let y0 = gy.saturating_sub(2);
        let x1 = (gx + 2).min(gw - 1);
        let y1 = (gy + 2).min(gh - 1);
        for yy in y0..=y1 {
            for xx in x0..=x1 {
                let idx = grid[yy * gw + xx];
                if idx != usize::MAX {
                    let p = points[idx];
                    let dx = p[0] - x;
                    let dy = p[1] - y;
                    if dx * dx + dy * dy < r_sq {
                        return false;
                    }
                }
            }
        }
        true
    };

    for _ in 0..24 {
        let sx = rng.range_f32(0.0, world_m);
        let sy = rng.range_f32(0.0, world_m);
        if fits(sx, sy, &grid, &points) {
            let idx = points.len();
            points.push([sx, sy]);
            active.push(idx);
            let gx = ((sx / grid_cell) as usize).min(gw - 1);
            let gy = ((sy / grid_cell) as usize).min(gh - 1);
            grid[gy * gw + gx] = idx;
        }
    }

    let k_attempts = 18;
    let max_pts = (cfg.max_instances * 4).min(200_000);
    while !active.is_empty() && points.len() < max_pts {
        let a_i = (rng.next_u64() as usize) % active.len();
        let base = points[active[a_i]];
        let mut found = false;
        for _ in 0..k_attempts {
            let ang = rng.next_f32() * TAU;
            let rad = rng.range_f32(r, 2.0 * r);
            let cx = base[0] + ang.cos() * rad;
            let cy = base[1] + ang.sin() * rad;
            if fits(cx, cy, &grid, &points) {
                let idx = points.len();
                points.push([cx, cy]);
                active.push(idx);
                let gx = ((cx / grid_cell) as usize).min(gw - 1);
                let gy = ((cy / grid_cell) as usize).min(gh - 1);
                grid[gy * gw + gx] = idx;
                found = true;
                break;
            }
        }
        if !found {
            active.swap_remove(a_i);
        }
    }

    for p in points {
        if out.len() >= cfg.max_instances {
            break;
        }
        let gx = ((p[0] / world_m) * (hf.width - 1) as f32).clamp(0.0, (hf.width - 1) as f32) as usize;
        let gy = ((p[1] / world_m) * (hf.height - 1) as f32).clamp(0.0, (hf.height - 1) as f32) as usize;
        let i = hf.idx(gx, gy);
        let elev = hf.elevation_idx(i);
        if elev <= hf.scale.sea_level_m + 1.2 || hf.lake[i] > 0.25 {
            continue;
        }
        let slope_deg = hf.slope_rad(gx, gy).to_degrees();
        if slope_deg > cfg.max_slope_deg {
            continue;
        }
        let bw = biomes.weights[i];
        if bw[7] > 0.25 || bw[0] > 0.55 {
            continue;
        }
        let (prob, species) = if bw[3] > 0.24 {
            let sp = match biomes.theme {
                BiomeTheme::Volcanic => "tropical_palm_canopy",
                _ => "alpine_conifer",
            };
            ((bw[3] * 1.15).min(0.95), sp)
        } else if bw[5] > 0.24 {
            (bw[5] * 0.78, "riparian_reed_shrub")
        } else if bw[2] > 0.26 {
            let sp = match biomes.theme {
                BiomeTheme::Canyon => "desert_sagebrush",
                BiomeTheme::Highland => "heather_gorse",
                _ => "alpine_shrub",
            };
            (bw[2] * 0.48, sp)
        } else if bw[4] > 0.28 && slope_deg < 28.0 {
            (bw[4] * 0.30, "talus_boulder")
        } else {
            continue;
        };

        let mask_mul = density_mask
            .and_then(|m| m.get(i).copied())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        if mask_mul <= 1e-4 {
            continue;
        }
        if rng.next_f32() < prob * mask_mul {
            out.push(ScatterInstance {
                x_m: p[0],
                y_m: p[1],
                elevation_m: elev,
                scale: rng.range_f32(0.72, 1.38),
                yaw_rad: rng.next_f32() * TAU,
                species,
            });
        }
    }
    out
}

/// Bridson O(N) Poisson-disk sampling over the terrain filtered by biome habitat suitability.
pub fn scatter_vegetation(
    hf: &HeightField,
    biomes: &BiomeMap,
    cfg: ScatterConfig,
) -> Vec<ScatterInstance> {
    scatter_vegetation_masked(hf, biomes, cfg, None)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn biome_splatmap_weights_strictly_sum_to_one() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 2200.0, BlendMode::Replace);
        for theme in [
            BiomeTheme::Alpine,
            BiomeTheme::Canyon,
            BiomeTheme::Volcanic,
            BiomeTheme::Highland,
        ] {
            let bm = compute_biomes(&hf, BiomeConfig::for_theme(theme));
            for w in &bm.weights {
                let s: f32 = w.iter().sum();
                assert!((s - 1.0).abs() < 1e-4, "sum={s} for {theme:?}");
                assert!(w.iter().all(|x| x.is_finite() && *x >= 0.0));
            }
        }
    }

    #[test]
    fn poisson_scatter_respects_min_distance_and_avoids_water() {
        let mut hf = HeightField::new(64, 64, WorldScale {
            world_size_m: 1000.0,
            max_elevation_m: 1000.0,
            sea_level_m: 200.0,
            tileable: false,
        });
        apply_ridged(&mut hf, FractalParams::default(), 2.0, 900.0, BlendMode::Replace);
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Alpine));
        let cfg = ScatterConfig {
            min_distance_m: 30.0,
            max_instances: 500,
            max_slope_deg: 40.0,
            seed: 99,
        };
        let pts = scatter_vegetation(&hf, &bm, cfg);
        assert!(!pts.is_empty(), "expected vegetation instances");
        for (i, a) in pts.iter().enumerate() {
            assert!(a.elevation_m > hf.scale.sea_level_m);
            for b in &pts[i + 1..] {
                let d2 = (a.x_m - b.x_m).powi(2) + (a.y_m - b.y_m).powi(2);
                assert!(d2 + 1e-3 >= cfg.min_distance_m * cfg.min_distance_m);
            }
        }
    }

    #[test]
    fn alpine_north_vs_south_slope_retains_more_snow_and_moss() {
        // Symmetric East-West alpine ridge: y < 32 faces North (-Z), y > 32 faces South (+Z)
        let mut hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 3200.0,
                max_elevation_m: 2000.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..64 {
            let d = (y as f32 - 32.0).abs();
            // ~25° realistic alpine mountain flank (ideal for both snowline & conifer/moss belts)
            let elev = 1700.0 - d * 24.0;
            for x in 0..64 {
                hf.bedrock[y * 64 + x] = elev;
            }
        }
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Alpine));
        // Near snowline (y=18 north-facing vs y=46 south-facing) and conifer/moss belt (y=8 vs y=56)
        let mut north_snow = 0.0f32;
        let mut south_snow = 0.0f32;
        let mut north_moss_forest = 0.0f32;
        let mut south_moss_forest = 0.0f32;
        for x in 12..52 {
            north_snow += bm.weights[18 * 64 + x][0];
            south_snow += bm.weights[46 * 64 + x][0];
            north_moss_forest += bm.weights[8 * 64 + x][5] + bm.weights[8 * 64 + x][3];
            south_moss_forest += bm.weights[56 * 64 + x][5] + bm.weights[56 * 64 + x][3];
        }
        assert!(
            north_snow > south_snow + 1.5,
            "shaded north alpine slope must retain deeper snowpack ({north_snow:.2}) than sun-baked south ({south_snow:.2})"
        );
        assert!(
            north_moss_forest > south_moss_forest + 1.0,
            "shaded north slope must retain richer moss/conifer cover ({north_moss_forest:.2}) than south ({south_moss_forest:.2})"
        );
    }
}
