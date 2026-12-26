//! Built-in cinematic 3D aerial raymarching preview renderer, orthographic satellite renderer,
//! and 4-quadrant hydrology/erosion/slope diagnostic renderer.
//! Features:
//! - Analytical soft terrain self-shadowing & horizon AO
//! - Beer-Lambert depth-attenuated water & Schlick Fresnel sky/mountain reflections
//! - Rayleigh + Mie physical sky, valley height mist, procedural high clouds & ACES filmic tone mapping
//! - Theme-aware geological micro-shading (alpine snow/granite, canyon red-rock strata, volcanic lagoon, highland heather & waterfalls)

use crate::biome::{BiomeMap, BiomeTheme};
use crate::field::HeightField;
use crate::noise::{FractalParams, fbm};
use crate::parallel::par_for_each_row_mut;

/// Camera and atmosphere configuration for 3D aerial rendering.
#[derive(Debug, Clone, Copy)]
pub struct AerialConfig {
    pub width: usize,
    pub height: usize,
    /// Camera position in normalized terrain space `(u, height_frac_above_max, v)` where `u,v` can be outside `[0,1]`.
    pub cam_uv: [f32; 2],
    /// Camera altitude in meters above `sea_level` (if `<= 0`, auto-placed above local terrain).
    pub cam_alt_m: f32,
    /// Look-at target in normalized UV `[0,1]`.
    pub look_uv: [f32; 2],
    /// Look-at altitude bias in meters relative to terrain at `look_uv`.
    pub look_alt_bias_m: f32,
    /// Vertical field of view in degrees (e.g. `36..48` for cinematic telephoto aerial look).
    pub fov_deg: f32,
    /// Sun elevation angle above horizon in degrees (e.g. `18..32` golden hour).
    pub sun_elev_deg: f32,
    /// Sun azimuth angle in degrees.
    pub sun_azimuth_deg: f32,
    /// Atmospheric aerial perspective haze density (`0.4..1.5`).
    pub haze_density: f32,
    /// Valley mist density (`0.0..1.2`).
    pub valley_mist: f32,
    /// Exposure multiplier before ACES filmic tone mapping.
    pub exposure: f32,
}

impl AerialConfig {
    pub fn for_theme(theme: BiomeTheme, width: usize, height: usize) -> Self {
        match theme {
            BiomeTheme::Alpine => Self {
                width,
                height,
                cam_uv: [0.10, 0.92],
                cam_alt_m: 0.0,
                look_uv: [0.54, 0.44],
                look_alt_bias_m: 220.0,
                fov_deg: 40.0,
                sun_elev_deg: 21.0,
                sun_azimuth_deg: 118.0,
                haze_density: 0.85,
                valley_mist: 0.55,
                exposure: 1.12,
            },
            BiomeTheme::Canyon => Self {
                width,
                height,
                cam_uv: [0.08, 0.90],
                cam_alt_m: 0.0,
                look_uv: [0.52, 0.46],
                look_alt_bias_m: -40.0,
                fov_deg: 42.0,
                sun_elev_deg: 22.0,
                sun_azimuth_deg: 232.0,
                haze_density: 0.72,
                valley_mist: 0.25,
                exposure: 1.15,
            },
            BiomeTheme::Volcanic => Self {
                width,
                height,
                cam_uv: [0.92, 0.88],
                cam_alt_m: 0.0,
                look_uv: [0.47, 0.49],
                look_alt_bias_m: 120.0,
                fov_deg: 42.0,
                sun_elev_deg: 28.0,
                sun_azimuth_deg: 132.0,
                haze_density: 0.68,
                valley_mist: 0.30,
                exposure: 1.14,
            },
            BiomeTheme::Highland => Self {
                width,
                height,
                cam_uv: [0.52, 0.95],
                cam_alt_m: 0.0,
                look_uv: [0.50, 0.42],
                look_alt_bias_m: 80.0,
                fov_deg: 42.0,
                sun_elev_deg: 19.0,
                sun_azimuth_deg: 112.0,
                haze_density: 1.05,
                valley_mist: 0.82,
                exposure: 1.15,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct Vec3(f32, f32, f32);

impl Vec3 {
    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1, self.2 + o.2)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1, self.2 - o.2)
    }
    #[inline]
    fn mul(self, s: f32) -> Self {
        Self(self.0 * s, self.1 * s, self.2 * s)
    }
    #[inline]
    fn mul_v(self, o: Self) -> Self {
        Self(self.0 * o.0, self.1 * o.1, self.2 * o.2)
    }
    #[inline]
    fn dot(self, o: Self) -> f32 {
        self.0 * o.0 + self.1 * o.1 + self.2 * o.2
    }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }
    #[inline]
    fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    #[inline]
    fn norm(self) -> Self {
        let l = self.len().max(1e-8);
        Self(self.0 / l, self.1 / l, self.2 / l)
    }
    #[inline]
    fn lerp(self, o: Self, t: f32) -> Self {
        let tc = t.clamp(0.0, 1.0);
        Self(
            self.0 + (o.0 - self.0) * tc,
            self.1 + (o.1 - self.1) * tc,
            self.2 + (o.2 - self.2) * tc,
        )
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sun_direction(elev_deg: f32, az_deg: f32) -> Vec3 {
    let el = elev_deg.clamp(4.0, 85.0).to_radians();
    let az = az_deg.to_radians();
    Vec3(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()).norm()
}

/// Physical Rayleigh + Mie sky radiance with warm horizon, subtle high cirrus clouds, and sun disk.
fn sky_radiance(dir: Vec3, sun: Vec3, theme: BiomeTheme) -> Vec3 {
    let y = dir.1.clamp(0.0, 1.0);
    let (zenith, horizon, sun_tint) = match theme {
        BiomeTheme::Alpine => (
            Vec3(0.09, 0.24, 0.56),
            Vec3(0.56, 0.72, 0.88),
            Vec3(1.0, 0.88, 0.70),
        ),
        BiomeTheme::Canyon => (
            Vec3(0.11, 0.28, 0.58),
            Vec3(0.82, 0.66, 0.52),
            Vec3(1.0, 0.78, 0.52),
        ),
        BiomeTheme::Volcanic => (
            Vec3(0.08, 0.30, 0.64),
            Vec3(0.58, 0.80, 0.90),
            Vec3(1.0, 0.92, 0.78),
        ),
        BiomeTheme::Highland => (
            Vec3(0.14, 0.24, 0.42),
            Vec3(0.62, 0.70, 0.78),
            Vec3(1.0, 0.84, 0.66),
        ),
    };

    let horiz_blend = (1.0 - y).powf(2.6);
    let mut col = zenith.lerp(horizon, horiz_blend);

    // Mie forward scattering solar aureole & sun disk
    let cos_theta = dir.dot(sun).clamp(-1.0, 1.0);
    let mie_wide = ((cos_theta * 0.5 + 0.5).max(0.0)).powf(6.0) * 0.38;
    let mie_tight = cos_theta.max(0.0).powf(64.0) * 0.95;
    let sun_disk = smoothstep(0.9988, 0.9997, cos_theta) * 5.0;
    col = col.add(sun_tint.mul(mie_wide + mie_tight + sun_disk));

    // Procedural high-altitude wispy clouds
    if y > 0.03 {
        let cp = FractalParams {
            freq: 2.2,
            octaves: 4,
            lacunarity: 2.15,
            gain: 0.52,
            seed: 777,
            tileable: false,
        };
        let cu = dir.0 / (y + 0.14) * 0.35;
        let cv = dir.2 / (y + 0.14) * 0.35;
        let cloud_n = fbm(cu, cv, cp) * 0.5 + 0.5;
        let cloud_cov = match theme {
            BiomeTheme::Highland => smoothstep(0.46, 0.76, cloud_n) * 0.55,
            BiomeTheme::Canyon => smoothstep(0.62, 0.85, cloud_n) * 0.28,
            _ => smoothstep(0.55, 0.82, cloud_n) * 0.42,
        };
        let fade = smoothstep(0.03, 0.22, y);
        let cloud_col = Vec3(0.86, 0.89, 0.94)
            .lerp(sun_tint.mul(1.15), cos_theta.max(0.0).powf(3.0) * 0.65);
        col = col.lerp(cloud_col, cloud_cov * fade);
    }
    col
}

/// ACES Filmic tone mapping (Narkowicz 2015 fit) + sRGB gamma.
#[inline]
fn aces_to_srgb(c: Vec3, exposure: f32) -> [u8; 3] {
    let map = |x: f32| -> u8 {
        let v = (x * exposure).max(0.0);
        let mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
        let clamped = mapped.clamp(0.0, 1.0);
        // sRGB transfer
        let srgb = if clamped <= 0.003_130_8 {
            clamped * 12.92
        } else {
            1.055 * clamped.powf(1.0 / 2.4) - 0.055
        };
        (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [map(c.0), map(c.1), map(c.2)]
}

/// Precomputed terrain surface caches for fast high-resolution raymarching & shading.
struct RenderScene<'a> {
    hf: &'a HeightField,
    biomes: &'a BiomeMap,
    heights: Vec<f32>,
    water_surf: Vec<f32>,
    normals: Vec<Vec3>,
    ao: Vec<f32>,
    max_h: f32,
    min_h: f32,
    river_thresh: f32,
}

impl<'a> RenderScene<'a> {
    fn build(hf: &'a HeightField, biomes: &'a BiomeMap) -> Self {
        let w = hf.width;
        let h = hf.height;
        let n = w * h;
        let sea = hf.scale.sea_level_m;
        let heights = hf.combined_heights();
        let mut water_surf = vec![0.0f32; n];
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for i in 0..n {
            let z = heights[i];
            let ws = z.max(sea).max(z + hf.lake[i]);
            water_surf[i] = ws;
            if z < min_h {
                min_h = z;
            }
            if ws > max_h {
                max_h = ws;
            }
        }

        let mut normals = vec![Vec3(0.0, 1.0, 0.0); n];
        let mut ao = vec![1.0f32; n];
        let cell_m = hf.cell_size_m().max(0.25);

        par_for_each_row_mut(&mut normals, w, |y, row| {
            for (x, n_out) in row.iter_mut().enumerate() {
                let nrm = hf.normal_at(x, y);
                *n_out = Vec3(nrm[0], nrm[1], nrm[2]);
            }
        });

        // Multi-scale horizon-based ambient occlusion (8 compass rays, 3 radii)
        let h_ref = &heights;
        par_for_each_row_mut(&mut ao, w, |y, row| {
            let dirs: [(isize, isize); 8] = [
                (1, 0), (-1, 0), (0, 1), (0, -1),
                (1, 1), (-1, 1), (1, -1), (-1, -1),
            ];
            for (x, ao_out) in row.iter_mut().enumerate() {
                let hc = h_ref[y * w + x];
                let mut occ = 0.0f32;
                for &(dx, dy) in &dirs {
                    let mut max_ang = 0.0f32;
                    for &step in &[2isize, 6, 14] {
                        let nx = (x as isize + dx * step).clamp(0, (w - 1) as isize) as usize;
                        let ny = (y as isize + dy * step).clamp(0, (h - 1) as isize) as usize;
                        let dist = ((dx * dx + dy * dy) as f32).sqrt() * (step as f32) * cell_m;
                        let dh = h_ref[ny * w + nx] - hc;
                        if dh > 0.0 {
                            let s = dh / dist.max(1e-3);
                            let ang = s / (1.0 + s * s).sqrt();
                            if ang > max_ang {
                                max_ang = ang;
                            }
                        }
                    }
                    occ += max_ang;
                }
                *ao_out = (1.0 - (occ / 8.0) * 0.95).clamp(0.22, 1.0);
            }
        });

        let river_thresh = ((n as f32 / (512.0 * 512.0)).sqrt().max(0.35) * 145.0).max(20.0);
        Self {
            hf,
            biomes,
            heights,
            water_surf,
            normals,
            ao,
            max_h,
            min_h,
            river_thresh,
        }
    }

    #[inline]
    fn sample_surface(&self, wx: f32, wz: f32) -> (f32, f32) {
        let world = self.hf.scale.world_size_m;
        let fx = (wx / world + 0.5) * (self.hf.width - 1) as f32;
        let fz = (wz / world + 0.5) * (self.hf.height - 1) as f32;
        let cx = fx.clamp(0.0, (self.hf.width - 1) as f32 - 1e-4);
        let cz = fz.clamp(0.0, (self.hf.height - 1) as f32 - 1e-4);
        let x0 = cx.floor() as usize;
        let z0 = cz.floor() as usize;
        let x1 = (x0 + 1).min(self.hf.width - 1);
        let z1 = (z0 + 1).min(self.hf.height - 1);
        let tx = cx - x0 as f32;
        let tz = cz - z0 as f32;
        let w = self.hf.width;

        let i00 = z0 * w + x0;
        let i10 = z0 * w + x1;
        let i01 = z1 * w + x0;
        let i11 = z1 * w + x1;

        let h_solid = self.heights[i00] * (1.0 - tx) * (1.0 - tz)
            + self.heights[i10] * tx * (1.0 - tz)
            + self.heights[i01] * (1.0 - tx) * tz
            + self.heights[i11] * tx * tz;
        let h_water = self.water_surf[i00] * (1.0 - tx) * (1.0 - tz)
            + self.water_surf[i10] * tx * (1.0 - tz)
            + self.water_surf[i01] * (1.0 - tx) * tz
            + self.water_surf[i11] * tx * tz;
        (h_solid, h_water)
    }

    #[inline]
    fn in_bounds(&self, wx: f32, wz: f32) -> bool {
        let half = self.hf.scale.world_size_m * 0.5;
        wx >= -half && wx <= half && wz >= -half && wz <= half
    }

    /// Analytical soft shadow factor in `[0.06, 1.0]` cast by surrounding ridges toward `sun`.
    fn soft_shadow(&self, origin: Vec3, sun: Vec3) -> f32 {
        let cell = self.hf.cell_size_m();
        let max_dist = self.hf.scale.world_size_m * 0.95;
        let mut t = cell * 1.4;
        let mut res = 1.0f32;
        while t < max_dist {
            let p = origin.add(sun.mul(t));
            if !self.in_bounds(p.0, p.2) || p.1 > self.max_h + 15.0 {
                break;
            }
            let (h_solid, _) = self.sample_surface(p.0, p.2);
            let clearance = p.1 - h_solid;
            if clearance < -0.25 {
                return 0.05;
            }
            res = res.min((9.0 * clearance / t).clamp(0.05, 1.0));
            let dt = (clearance * 0.45).clamp(cell * 0.75, cell * 8.0 + t * 0.04);
            t += dt;
        }
        res
    }

    /// Evaluates physically inspired PBR surface & water shading at world point `hit`.
    fn shade_hit(&self, hit: Vec3, ray_dir: Vec3, sun: Vec3, theme: BiomeTheme) -> Vec3 {
        let world = self.hf.scale.world_size_m;
        let u = (hit.0 / world + 0.5).clamp(0.0, 0.9999);
        let v = (hit.2 / world + 0.5).clamp(0.0, 0.9999);
        let gx = (u * (self.hf.width - 1) as f32).round() as usize;
        let gy = (v * (self.hf.height - 1) as f32).round() as usize;
        let idx = gy * self.hf.width + gx;

        let (h_solid, h_water) = self.sample_surface(hit.0, hit.2);
        let water_depth = (h_water - h_solid).max(0.0);
        let sea = self.hf.scale.sea_level_m;
        let bw = self.biomes.weights[idx];
        let base_nrm = self.normals[idx];
        let ao = self.ao[idx];
        let wf = self.hf.waterfall[idx];
        let flow_ratio = (self.hf.flow[idx] / self.river_thresh).clamp(0.0, 4.0);

        // Micro-texture procedural detail for geological realism (eliminates plastic look)
        let micro_p = FractalParams {
            freq: 26.0,
            octaves: 3,
            lacunarity: 2.2,
            gain: 0.52,
            seed: 991,
            tileable: false,
        };
        let micro = fbm(u, v, micro_p);
        let strata_band = ((h_solid * 0.055 + micro * 1.6).sin() * 0.5 + 0.5)
            * 0.65
            + ((h_solid * 0.145 + micro * 0.9).cos() * 0.5 + 0.5) * 0.35;

        // Theme-tailored geological palettes in linear RGB
        let (c_snow, c_cliff, c_meadow, c_forest, c_sand, c_wet, c_strata) = match theme {
            BiomeTheme::Alpine => (
                Vec3(0.84, 0.89, 0.96),                                            // crisp alpine snow
                Vec3(0.19, 0.21, 0.24).mul(0.82 + 0.36 * strata_band),             // cold granite arêtes
                Vec3(0.20, 0.30, 0.13).mul(0.88 + 0.24 * micro),                   // alpine meadow
                Vec3(0.06, 0.13, 0.07).mul(0.85 + 0.30 * micro),                   // dark spruce/pine forest
                Vec3(0.32, 0.31, 0.29).mul(0.90 + 0.20 * micro),                   // granite scree / glacial moraine
                Vec3(0.13, 0.24, 0.12),                                            // wet alpine riparian
                Vec3(0.24, 0.26, 0.30).mul(0.85 + 0.30 * strata_band),             // metamorphic rock bands
            ),
            BiomeTheme::Canyon => {
                // Colorado Plateau red-rock stratigraphic palette (Navajo / Redwall / Supai / Kaibab)
                let band_red = Vec3(0.46, 0.15, 0.08);
                let band_ochre = Vec3(0.62, 0.31, 0.14);
                let band_buff = Vec3(0.66, 0.49, 0.31);
                let rock_strat = if strata_band < 0.45 {
                    band_red.lerp(band_ochre, strata_band / 0.45)
                } else {
                    band_ochre.lerp(band_buff, (strata_band - 0.45) / 0.55)
                };
                (
                    Vec3(0.82, 0.78, 0.72),
                    rock_strat.mul(0.86),
                    Vec3(0.42, 0.29, 0.17).mul(0.9 + 0.2 * micro),                 // desert mesa scrub
                    Vec3(0.14, 0.21, 0.09),                                        // sparse piñon juniper
                    Vec3(0.56, 0.34, 0.19).mul(0.92 + 0.18 * micro),               // red canyon talus & sandbars
                    Vec3(0.14, 0.28, 0.11),                                        // riparian oasis along river
                    rock_strat.mul(1.06),                                          // sunlit stratified ledges
                )
            }
            BiomeTheme::Volcanic => (
                Vec3(0.86, 0.90, 0.94),
                Vec3(0.08, 0.08, 0.09).mul(0.75 + 0.45 * strata_band),             // dark volcanic basalt
                Vec3(0.14, 0.32, 0.10).mul(0.86 + 0.28 * micro),                   // lush tropical ridge grass
                Vec3(0.05, 0.19, 0.06).mul(0.82 + 0.35 * micro),                   // deep emerald rainforest
                Vec3(0.74, 0.68, 0.54).mul(0.94 + 0.12 * micro),                   // warm coral sand beach
                Vec3(0.10, 0.26, 0.10),                                            // humid coastal jungle
                Vec3(0.12, 0.11, 0.11).mul(0.80 + 0.40 * micro),                   // volcanic cinder & ash cone
            ),
            BiomeTheme::Highland => (
                Vec3(0.84, 0.88, 0.94),
                Vec3(0.14, 0.15, 0.16).mul(0.82 + 0.36 * strata_band),             // wet dark Highland basalt/schist
                Vec3(0.24, 0.22, 0.12).lerp(Vec3(0.22, 0.14, 0.17), (micro * 0.5 + 0.5) * 0.55), // heather & golden bracken
                Vec3(0.07, 0.14, 0.08),                                            // Caledonian pine
                Vec3(0.22, 0.20, 0.17),                                            // river shingle & gravel
                Vec3(0.12, 0.24, 0.09).mul(0.85 + 0.30 * micro),                   // vibrant mossy peat bog
                Vec3(0.17, 0.17, 0.18).mul(0.85 + 0.30 * strata_band),             // terraced crag rock
            ),
        };

        // Perturb terrain normal subtly with micro-relief for tactile rock sharpness
        let nrm = Vec3(
            base_nrm.0 + micro * 0.075,
            base_nrm.1,
            base_nrm.2 - micro * 0.075,
        )
        .norm();

        let shadow = self.soft_shadow(hit.add(Vec3(0.0, 1.5, 0.0)), sun);

        // Lighting colors (warm golden sunlight + cool sky fill + subtle ground bounce)
        let sun_col = match theme {
            BiomeTheme::Canyon => Vec3(1.55, 1.18, 0.82),
            BiomeTheme::Highland => Vec3(1.28, 1.16, 0.98),
            BiomeTheme::Volcanic => Vec3(1.45, 1.34, 1.14),
            BiomeTheme::Alpine => Vec3(1.42, 1.28, 1.08),
        };
        let sky_fill = match theme {
            BiomeTheme::Alpine => Vec3(0.26, 0.42, 0.72),
            BiomeTheme::Canyon => Vec3(0.32, 0.42, 0.62),
            BiomeTheme::Volcanic => Vec3(0.26, 0.48, 0.74),
            BiomeTheme::Highland => Vec3(0.28, 0.36, 0.52),
        };
        let bounce_col = match theme {
            BiomeTheme::Canyon => Vec3(0.24, 0.11, 0.05),
            _ => Vec3(0.08, 0.10, 0.09),
        };

        // Check if we hit open ocean or a filled mountain lake
        if water_depth > 0.12 {
            // Subtle wind-rippled water normal
            let rip_p = FractalParams {
                freq: 48.0,
                octaves: 2,
                lacunarity: 2.3,
                gain: 0.5,
                seed: 551,
                tileable: false,
            };
            let rx = fbm(u * 1.4, v * 1.4, rip_p) * 0.032;
            let rz = fbm(u * 1.4 + 0.5, v * 1.4 + 0.3, rip_p) * 0.032;
            let wn = Vec3(rx, 1.0, rz).norm();

            let view = ray_dir.mul(-1.0).norm();
            let ndotv = wn.dot(view).clamp(0.0, 1.0);
            let fresnel = 0.03 + 0.97 * (1.0 - ndotv).powf(5.0);

            // Reflected sky radiance (darkened slightly in shadowed valleys/lochs)
            let refl_dir = ray_dir.sub(wn.mul(2.0 * ray_dir.dot(wn))).norm();
            let refl_sky = sky_radiance(Vec3(refl_dir.0, refl_dir.1.abs(), refl_dir.2), sun, theme)
                .mul(0.55 + 0.45 * shadow);

            // Beer-Lambert water depth color: shallow turquoise/emerald -> deep indigo/loch blue
            let (shallow_col, deep_col, absorb_scale) = match theme {
                BiomeTheme::Volcanic => (Vec3(0.06, 0.62, 0.58), Vec3(0.012, 0.075, 0.22), 0.065),
                BiomeTheme::Alpine => (Vec3(0.07, 0.42, 0.48), Vec3(0.015, 0.09, 0.20), 0.08),
                BiomeTheme::Canyon => (Vec3(0.09, 0.38, 0.34), Vec3(0.02, 0.11, 0.13), 0.09),
                BiomeTheme::Highland => (Vec3(0.06, 0.16, 0.14), Vec3(0.015, 0.04, 0.07), 0.12),
            };
            let depth_t = 1.0 - (-water_depth * absorb_scale).exp();
            let water_body = shallow_col
                .lerp(deep_col, depth_t)
                .mul(0.42 + 0.78 * shadow * sun.1.max(0.2));

            // Shoreline foam on surf zone / shallow lake edge
            let shore_foam = (1.0 - smoothstep(0.12, 2.4, water_depth))
                * smoothstep(-0.2, 0.55, micro)
                * if theme == BiomeTheme::Volcanic { 0.52 } else { 0.22 };

            // Sun specular glint
            let half_v = sun.add(view).norm();
            let spec = wn.dot(half_v).max(0.0).powf(180.0) * shadow * 2.4;

            let mut col = water_body.lerp(refl_sky, fresnel * 0.85);
            col = col.add(sun_col.mul(spec));
            col = col.lerp(Vec3(0.88, 0.92, 0.95).mul(0.6 + 0.5 * shadow), shore_foam);
            return col;
        }

        // Blend dry biome albedo
        let mut albedo = c_snow
            .mul(bw[0])
            .add(c_cliff.mul(bw[1]))
            .add(c_meadow.mul(bw[2]))
            .add(c_forest.mul(bw[3]))
            .add(c_sand.mul(bw[4]))
            .add(c_wet.mul(bw[5]))
            .add(c_strata.mul(bw[6]));

        // Normalize dry weight if partial river weight exists
        let dry_sum = (1.0 - bw[7]).max(0.05);
        albedo = albedo.mul(1.0 / dry_sum);

        // Darken wet rock/sand just above shorelines & riverbanks (wetness darkening)
        let near_shore = if h_solid >= sea && h_solid < sea + 8.0 {
            1.0 - (h_solid - sea) / 8.0
        } else {
            0.0
        };
        let wetness_dark = (near_shore * 0.35 + (flow_ratio * 0.25).min(0.35)).clamp(0.0, 0.45);
        albedo = albedo.mul(1.0 - wetness_dark);

        // Diffuse + hemisphere sky + bounce lighting
        let ndotl = nrm.dot(sun).max(0.0);
        let sky_hemi = (nrm.1 * 0.5 + 0.5).clamp(0.15, 1.0);
        let direct = sun_col.mul(ndotl * shadow);
        let ambient = sky_fill
            .mul(sky_hemi * ao * 0.58)
            .add(bounce_col.mul((1.0 - sky_hemi) * ao * 0.45));

        let mut lit = albedo.mul_v(direct.add(ambient));

        // Subtle crisp snow sparkle / icy sheen on sunlit snow
        let view = ray_dir.mul(-1.0).norm();
        let half_v = sun.add(view).norm();
        if bw[0] > 0.2 {
            let snow_spec = nrm.dot(half_v).max(0.0).powf(28.0) * bw[0] * shadow * 0.28;
            lit = lit.add(sun_col.mul(snow_spec));
        }

        // Flowing river ribbon specular & teal water tint along carved channels
        if bw[7] > 0.08 && h_solid >= sea {
            let river_t = smoothstep(0.08, 0.65, bw[7]);
            let r_col = match theme {
                BiomeTheme::Canyon => Vec3(0.07, 0.34, 0.31),
                BiomeTheme::Alpine => Vec3(0.09, 0.42, 0.52),
                BiomeTheme::Highland => Vec3(0.07, 0.16, 0.18),
                BiomeTheme::Volcanic => Vec3(0.06, 0.38, 0.40),
            };
            let r_spec = nrm.dot(half_v).max(0.0).powf(96.0) * shadow * 1.4;
            let refl_sky = sky_radiance(Vec3(ray_dir.0, 0.35, ray_dir.2).norm(), sun, theme);
            let river_lit = r_col
                .mul(0.45 + 0.75 * shadow)
                .lerp(refl_sky, 0.38)
                .add(sun_col.mul(r_spec));
            lit = lit.lerp(river_lit, river_t);
        }

        // White frothy cascading waterfall foam & mist glow!
        if wf > 0.15 {
            let foam = smoothstep(0.15, 1.25, wf + micro * 0.35);
            let foam_col = Vec3(0.92, 0.96, 1.0).mul(0.58 + 0.62 * shadow);
            lit = lit.lerp(foam_col, (foam * 0.92).clamp(0.0, 0.95));
        }

        lit
    }
}

/// Renders a cinematic 3D perspective aerial photograph (`RGB8` buffer of `cfg.width * cfg.height * 3`).
pub fn render_aerial(hf: &HeightField, biomes: &BiomeMap, cfg: AerialConfig) -> Vec<u8> {
    let scene = RenderScene::build(hf, biomes);
    let sun = sun_direction(cfg.sun_elev_deg, cfg.sun_azimuth_deg);
    let world = hf.scale.world_size_m;
    let sea = hf.scale.sea_level_m;
    let relief = (scene.max_h - scene.min_h.max(sea)).max(200.0);

    let cam_x = (cfg.cam_uv[0] - 0.5) * world;
    let cam_z = (cfg.cam_uv[1] - 0.5) * world;
    let (cam_ground, cam_water) = scene.sample_surface(cam_x, cam_z);
    let cam_y = if cfg.cam_alt_m > 0.0 {
        cfg.cam_alt_m.max(cam_water + 120.0)
    } else {
        (cam_ground.max(cam_water) + relief * 0.58).max(scene.max_h * 0.88)
    };
    let cam_pos = Vec3(cam_x, cam_y, cam_z);

    let look_x = (cfg.look_uv[0] - 0.5) * world;
    let look_z = (cfg.look_uv[1] - 0.5) * world;
    let (look_ground, look_water) = scene.sample_surface(look_x, look_z);
    let look_y = look_ground.max(look_water) + cfg.look_alt_bias_m;
    let look_pos = Vec3(look_x, look_y, look_z);

    let forward = look_pos.sub(cam_pos).norm();
    let right = forward.cross(Vec3(0.0, 1.0, 0.0)).norm();
    let up = right.cross(forward).norm();

    let aspect = cfg.width as f32 / cfg.height.max(1) as f32;
    let tan_half_fov = (cfg.fov_deg.clamp(18.0, 90.0) * 0.5).to_radians().tan();
    let cell = hf.cell_size_m().max(0.5);
    let max_t = world * 2.25;
    let half_w = world * 0.5;
    let theme = biomes.theme;

    let mut rgb = vec![0u8; cfg.width * cfg.height * 3];
    let scene_ref = &scene;

    par_for_each_row_mut(&mut rgb, cfg.width * 3, |py, row| {
        let ndc_y = 1.0 - 2.0 * ((py as f32 + 0.5) / cfg.height as f32);
        for px in 0..cfg.width {
            let ndc_x = 2.0 * ((px as f32 + 0.5) / cfg.width as f32) - 1.0;
            let ray_dir = forward
                .add(right.mul(ndc_x * aspect * tan_half_fov))
                .add(up.mul(ndc_y * tan_half_fov))
                .norm();

            // Ray-AABB entry into terrain bounding box `[-half_w, half_w] × [-1000, max_h+20] × [-half_w, half_w]`
            let mut t_min = 0.0f32;
            let mut t_max = max_t;
            let mut hit_box = true;

            for (o, d, bmin, bmax) in [
                (cam_pos.0, ray_dir.0, -half_w, half_w),
                (cam_pos.2, ray_dir.2, -half_w, half_w),
                (cam_pos.1, ray_dir.1, scene_ref.min_h - 50.0, scene_ref.max_h + 25.0),
            ] {
                if d.abs() < 1e-7 {
                    if o < bmin || o > bmax {
                        hit_box = false;
                        break;
                    }
                } else {
                    let inv = 1.0 / d;
                    let mut t0 = (bmin - o) * inv;
                    let mut t1 = (bmax - o) * inv;
                    if t0 > t1 {
                        std::mem::swap(&mut t0, &mut t1);
                    }
                    t_min = t_min.max(t0);
                    t_max = t_max.min(t1);
                    if t_min > t_max {
                        hit_box = false;
                        break;
                    }
                }
            }

            let mut radiance = sky_radiance(ray_dir, sun, theme);

            if hit_box {
                let mut t = t_min.max(cell * 0.5);
                let mut prev_t = t;
                let mut hit_t = -1.0f32;

                while t <= t_max {
                    let p = cam_pos.add(ray_dir.mul(t));
                    let (hs, hw) = scene_ref.sample_surface(p.0, p.2);
                    let surf = hs.max(hw);
                    if p.1 <= surf {
                        // Binary search refinement (6 iterations -> sub-pixel crisp silhouette)
                        let mut lo = prev_t;
                        let mut hi = t;
                        for _ in 0..6 {
                            let mid = 0.5 * (lo + hi);
                            let mp = cam_pos.add(ray_dir.mul(mid));
                            let (mhs, mhw) = scene_ref.sample_surface(mp.0, mp.2);
                            if mp.1 <= mhs.max(mhw) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        hit_t = hi;
                        break;
                    }
                    prev_t = t;
                    let clearance = p.1 - surf;
                    let step = (clearance * 0.36).clamp(cell * 0.45, cell * 3.5 + t * 0.012);
                    t += step;
                }

                if hit_t > 0.0 {
                    let hit_p = cam_pos.add(ray_dir.mul(hit_t));
                    let mut col = scene_ref.shade_hit(hit_p, ray_dir, sun, theme);

                    // Atmospheric aerial perspective + low-altitude valley mist
                    let dist_norm = hit_t / world;
                    let aerial = (1.0 - (-dist_norm * 0.72 * cfg.haze_density).exp()).clamp(0.0, 0.88);
                    let alt_norm = ((hit_p.1 - sea) / relief).clamp(0.0, 1.0);
                    let valley_fog = (1.0 - smoothstep(0.0, 0.42, alt_norm))
                        * (1.0 - (-dist_norm * 1.45 * cfg.valley_mist).exp())
                        * cfg.valley_mist
                        * 0.52;

                    let haze_col = sky_radiance(Vec3(ray_dir.0, 0.06, ray_dir.2).norm(), sun, theme);
                    let mist_col = haze_col.lerp(Vec3(0.82, 0.88, 0.94), 0.35);
                    col = col.lerp(mist_col, valley_fog.clamp(0.0, 0.65));
                    col = col.lerp(haze_col, aerial);
                    radiance = col;
                }
            }

            let pix = aces_to_srgb(radiance, cfg.exposure);
            row[px * 3] = pix[0];
            row[px * 3 + 1] = pix[1];
            row[px * 3 + 2] = pix[2];
        }
    });

    rgb
}

/// Renders a crisp top-down orthographic satellite photograph (`width × height` RGB8).
pub fn render_satellite(
    hf: &HeightField,
    biomes: &BiomeMap,
    out_w: usize,
    out_h: usize,
    sun_elev_deg: f32,
    sun_az_deg: f32,
) -> Vec<u8> {
    let scene = RenderScene::build(hf, biomes);
    let sun = sun_direction(sun_elev_deg, sun_az_deg);
    let world = hf.scale.world_size_m;
    let theme = biomes.theme;
    let ray_down = Vec3(0.0, -1.0, 0.0);

    let mut rgb = vec![0u8; out_w * out_h * 3];
    let scene_ref = &scene;

    par_for_each_row_mut(&mut rgb, out_w * 3, |py, row| {
        let v = (py as f32 + 0.5) / out_h as f32;
        let wz = (v - 0.5) * world;
        for px in 0..out_w {
            let u = (px as f32 + 0.5) / out_w as f32;
            let wx = (u - 0.5) * world;
            let (hs, hw) = scene_ref.sample_surface(wx, wz);
            let hit = Vec3(wx, hs.max(hw), wz);
            let lit = scene_ref.shade_hit(hit, ray_down, sun, theme);
            let pix = aces_to_srgb(lit, 1.12);
            row[px * 3] = pix[0];
            row[px * 3 + 1] = pix[1];
            row[px * 3 + 2] = pix[2];
        }
    });
    rgb
}

/// Renders a 2×2 diagnostic quad-view (`width × height` RGB8):
/// - Top-Left: Hypsometric elevation + topographic contour lines
/// - Top-Right: Erosion wear (red) vs Deposition (blue) bipolar map
/// - Bottom-Left: Hydrology (log flow rivers cyan/white + lakes royal blue + waterfalls bright yellow)
/// - Bottom-Right: Slope & Open-World Walkability (green <25°, yellow 25-38°, magenta >38° cliff)
pub fn render_diagnostic(hf: &HeightField, out_w: usize, out_h: usize) -> Vec<u8> {
    let qw = (out_w / 2).max(1);
    let qh = (out_h / 2).max(1);
    let w = qw * 2;
    let h = qh * 2;
    let heights = hf.combined_heights();
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1.0);
    let max_wear = hf.wear.iter().copied().fold(1e-3f32, f32::max);
    let max_dep = hf.deposition.iter().copied().fold(1e-3f32, f32::max);
    let max_flow = hf.flow.iter().copied().fold(1.0f32, f32::max);
    let flow_log_max = max_flow.ln_1p().max(1.0);
    let sea = hf.scale.sea_level_m;

    let mut rgb = vec![0u8; w * h * 3];

    let sample_idx = |px: usize, py: usize| -> (usize, usize, usize) {
        let gx = ((px as f32 / qw as f32) * (hf.width - 1) as f32).round() as usize;
        let gy = ((py as f32 / qh as f32) * (hf.height - 1) as f32).round() as usize;
        (gx.min(hf.width - 1), gy.min(hf.height - 1), gy.min(hf.height - 1) * hf.width + gx.min(hf.width - 1))
    };

    for py in 0..h {
        for px in 0..w {
            // Crisp 2px dark divider cross between quadrants
            if px == qw || py == qh {
                let o = (py * w + px) * 3;
                rgb[o] = 28;
                rgb[o + 1] = 32;
                rgb[o + 2] = 38;
                continue;
            }
            let quad = (usize::from(px >= qw)) + 2 * (usize::from(py >= qh));
            let lx = px % qw;
            let ly = py % qh;
            let (gx, gy, idx) = sample_idx(lx, ly);
            let z = heights[idx];
            let n = hf.normal_at(gx, gy);
            let hillshade = (n[0] * 0.55 + n[1] * 0.72 + n[2] * 0.42).clamp(0.25, 1.15);

            let col: [f32; 3] = match quad {
                // TL: Hypsometric + contours
                0 => {
                    if z <= sea {
                        [0.08, 0.24, 0.48]
                    } else {
                        let t = ((z - lo.max(sea)) / (hi - lo.max(sea)).max(1.0)).clamp(0.0, 1.0);
                        let base = if t < 0.33 {
                            let k = t / 0.33;
                            [0.18 + 0.35 * k, 0.45 + 0.28 * k, 0.22]
                        } else if t < 0.70 {
                            let k = (t - 0.33) / 0.37;
                            [0.53 + 0.16 * k, 0.73 - 0.32 * k, 0.22 + 0.08 * k]
                        } else {
                            let k = (t - 0.70) / 0.30;
                            [0.69 + 0.27 * k, 0.41 + 0.55 * k, 0.30 + 0.68 * k]
                        };
                        let contour_phase = ((z - lo) / (span / 18.0)).fract().abs();
                        let contour = if contour_phase < 0.055 { 0.55 } else { 1.0 };
                        [
                            base[0] * hillshade * contour,
                            base[1] * hillshade * contour,
                            base[2] * hillshade * contour,
                        ]
                    }
                }
                // TR: Erosion wear (red/orange) vs Deposition (cyan/blue)
                1 => {
                    let w_norm = (hf.wear[idx] / (max_wear * 0.35 + 1e-4)).clamp(0.0, 1.0);
                    let d_norm = (hf.deposition[idx] / (max_dep * 0.35 + 1e-4)).clamp(0.0, 1.0);
                    let base = 0.20 * hillshade;
                    [
                        (base + w_norm * 0.85).clamp(0.0, 1.0),
                        (base + w_norm * 0.22 + d_norm * 0.48).clamp(0.0, 1.0),
                        (base + d_norm * 0.90).clamp(0.0, 1.0),
                    ]
                }
                // BL: Hydrology flow network + lakes + waterfalls
                2 => {
                    if z <= sea {
                        [0.04, 0.12, 0.28]
                    } else if hf.waterfall[idx] > 0.15 {
                        [1.0, 0.92, 0.15] // bright yellow waterfall marker
                    } else if hf.lake[idx] > 0.4 {
                        [0.08, 0.42, 0.92] // alpine / valley lake
                    } else {
                        let f_norm = (hf.flow[idx].ln_1p() / flow_log_max).clamp(0.0, 1.0);
                        let river = smoothstep(0.32, 0.88, f_norm);
                        let bg = 0.14 * hillshade;
                        [
                            (bg + river * 0.55).clamp(0.0, 1.0),
                            (bg + river * 0.92).clamp(0.0, 1.0),
                            (bg + 0.06 + river * 0.98).clamp(0.0, 1.0),
                        ]
                    }
                }
                // BR: Slope & Walkability map
                _ => {
                    if z <= sea || hf.lake[idx] > 0.4 {
                        [0.10, 0.22, 0.44]
                    } else {
                        let slope_deg = n[1].clamp(0.0, 1.0).acos().to_degrees();
                        let base = if slope_deg < 25.0 {
                            [0.18, 0.72, 0.30] // walkable green
                        } else if slope_deg < 38.0 {
                            [0.92, 0.76, 0.16] // steep amber
                        } else {
                            [0.88, 0.18, 0.46] // cliff magenta
                        };
                        [base[0] * hillshade, base[1] * hillshade, base[2] * hillshade]
                    }
                }
            };

            let o = (py * w + px) * 3;
            rgb[o] = (col[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[o + 1] = (col[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[o + 2] = (col[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biome::{BiomeConfig, compute_biomes};
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn aerial_satellite_and_diagnostic_render_rich_non_blank_images() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 2000.0, BlendMode::Replace);
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Alpine));

        let aerial = render_aerial(&hf, &bm, AerialConfig::for_theme(BiomeTheme::Alpine, 160, 90));
        assert_eq!(aerial.len(), 160 * 90 * 3);
        let mean: f32 = aerial.iter().map(|&b| b as f32).sum::<f32>() / aerial.len() as f32;
        assert!(mean > 15.0 && mean < 245.0, "aerial looks blank/clipped: mean={mean}");

        let sat = render_satellite(&hf, &bm, 64, 64, 28.0, 130.0);
        assert_eq!(sat.len(), 64 * 64 * 3);

        let diag = render_diagnostic(&hf, 128, 128);
        assert_eq!(diag.len(), 128 * 128 * 3);
    }
}
