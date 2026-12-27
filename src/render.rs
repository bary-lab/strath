//! Built-in National-Geographic-grade 3D aerial raymarching preview renderer (v1.2.0):
//! - Continuous bilinear normal/biome/AO/erosion-wear sampling (zero blocky nearest-neighbor facets)
//! - Golden-hour warm key sunlight vs deep cool-blue sky shadow contrast (zero gray washout!)
//! - Deep cobalt Rayleigh + Mie physical sky with crisp cirrus clouds & restrained aerial perspective
//! - Triplanar-style multi-octave micro-rock normal perturbation & strata banding
//! - Beer-Lambert turquoise-to-indigo water absorption, Schlick Fresnel reflections & silky waterfall mist

use crate::biome::{BiomeMap, BiomeTheme};
use crate::field::HeightField;
use crate::noise::{FractalParams, fbm, gradient_noise_2d_deriv};
use crate::parallel::par_for_each_row_mut;
use crate::volumetric::{VolumetricFeature, VolumetricSdf};

/// Time-of-day physical atmosphere & sky lighting preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightingPreset {
    /// Warm low-angle golden hour sunlight against crisp deep cobalt sky fill.
    GoldenHour,
    /// High-altitude midday sun, vivid bright azure sky, neutral crisp light.
    Noon,
    /// Dramatic rosy-magenta & crimson twilight alpenglow grazing high peaks.
    Alpenglow,
    /// Soft diffused moody overcast cloud deck with elevated valley mist.
    Overcast,
}

impl LightingPreset {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "golden_hour" | "golden" | "default" => Some(Self::GoldenHour),
            "noon" | "midday" | "day" => Some(Self::Noon),
            "alpenglow" | "sunset" | "dusk" | "twilight" => Some(Self::Alpenglow),
            "overcast" | "cloudy" | "moody" => Some(Self::Overcast),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::GoldenHour => "golden_hour",
            Self::Noon => "noon",
            Self::Alpenglow => "alpenglow",
            Self::Overcast => "overcast",
        }
    }
}

/// Camera and atmosphere configuration for 3D aerial rendering.
#[derive(Debug, Clone, Copy)]
pub struct AerialConfig {
    pub width: usize,
    pub height: usize,
    /// Camera position in normalized terrain UV (may lie outside `[0,1]` for sweeping panoramic framing).
    pub cam_uv: [f32; 2],
    /// Camera altitude in meters above `sea_level` (if `<= 0`, auto-placed using theme elevation ratio).
    pub cam_alt_m: f32,
    /// Auto-camera altitude multiplier relative to total relief when `cam_alt_m <= 0`.
    pub cam_relief_ratio: f32,
    /// Look-at target in normalized UV `[0,1]`.
    pub look_uv: [f32; 2],
    /// Look-at altitude bias in meters relative to terrain at `look_uv`.
    pub look_alt_bias_m: f32,
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
    /// Sun elevation angle above horizon in degrees (golden hour `16..26`).
    pub sun_elev_deg: f32,
    /// Sun azimuth angle in degrees.
    pub sun_azimuth_deg: f32,
    /// Atmospheric aerial perspective haze density (`0.0..2.0`).
    pub haze_density: f32,
    /// Low valley mist intensity (`0.0..1.0`).
    pub valley_mist: f32,
    /// Volumetric 2-layer sky cloud coverage in `[0.0, 1.0]`.
    pub cloud_coverage: f32,
    /// Time-of-day physical atmosphere lighting preset.
    pub lighting: LightingPreset,
    /// Exposure multiplier before ACES filmic tone mapping.
    pub exposure: f32,
    /// Supersampling factor per axis (`1` = fast 1 spp, `2` = rotated-grid 4x SSAA cinema quality).
    pub aa_samples: usize,
    /// Enable raymarched terrain/peak/waterfall reflections on lakes, rivers, and oceans.
    pub water_reflections: bool,
}

impl AerialConfig {
    /// Applies a time-of-day lighting preset to sun elevation, haze, mist, and cloud cover.
    pub fn apply_lighting_preset(&mut self, preset: LightingPreset) {
        self.lighting = preset;
        match preset {
            LightingPreset::GoldenHour => {}
            LightingPreset::Noon => {
                self.sun_elev_deg = 56.0;
                self.haze_density = (self.haze_density * 0.65).clamp(0.12, 0.35);
                self.valley_mist = (self.valley_mist * 0.35).clamp(0.0, 0.12);
                self.cloud_coverage = 0.28;
                self.exposure = 1.12;
            }
            LightingPreset::Alpenglow => {
                self.sun_elev_deg = 8.5;
                self.haze_density = (self.haze_density * 1.15).clamp(0.28, 0.65);
                self.valley_mist = (self.valley_mist * 1.25).clamp(0.12, 0.48);
                self.cloud_coverage = 0.50;
                self.exposure = 1.04;
            }
            LightingPreset::Overcast => {
                self.sun_elev_deg = 32.0;
                self.haze_density = (self.haze_density * 1.45).clamp(0.45, 0.85);
                self.valley_mist = (self.valley_mist * 1.65).clamp(0.28, 0.65);
                self.cloud_coverage = 0.86;
                self.exposure = 1.06;
            }
        }
    }

    pub fn for_theme(theme: BiomeTheme, width: usize, height: usize) -> Self {
        match theme {
            BiomeTheme::Alpine => Self {
                width,
                height,
                // Low-flying helicopter inside the sweeping green conifer & glacial valley looking up at sunlit knife-edge snow peaks
                cam_uv: [0.42, 1.02],
                cam_alt_m: 0.0,
                cam_relief_ratio: 0.68,
                look_uv: [0.49, 0.34],
                look_alt_bias_m: 260.0,
                fov_deg: 38.0,
                sun_elev_deg: 19.0,
                sun_azimuth_deg: 112.0,
                haze_density: 0.36,
                valley_mist: 0.22,
                cloud_coverage: 0.42,
                lighting: LightingPreset::GoldenHour,
                exposure: 1.08,
                aa_samples: 1,
                water_reflections: true,
            },
            BiomeTheme::Canyon => Self {
                width,
                height,
                // Horseshoe-Bend rim overlook sweeping straight down the winding emerald Colorado river & crimson stepped walls
                cam_uv: [0.68, 0.96],
                cam_alt_m: 0.0,
                cam_relief_ratio: 1.15,
                look_uv: [0.43, 0.38],
                look_alt_bias_m: -260.0,
                fov_deg: 42.0,
                sun_elev_deg: 21.0,
                sun_azimuth_deg: 228.0,
                haze_density: 0.28,
                valley_mist: 0.06,
                cloud_coverage: 0.26,
                lighting: LightingPreset::GoldenHour,
                exposure: 1.06,
                aa_samples: 1,
                water_reflections: true,
            },
            BiomeTheme::Volcanic => Self {
                width,
                height,
                // Elevated panoramic oblique revealing the crater lake inside the caldera, lush rainforest slopes, turquoise lagoon & coral motu
                cam_uv: [1.04, 1.06],
                cam_alt_m: 0.0,
                cam_relief_ratio: 1.72,
                look_uv: [0.49, 0.49],
                look_alt_bias_m: -140.0,
                fov_deg: 37.0,
                sun_elev_deg: 29.0,
                sun_azimuth_deg: 138.0,
                haze_density: 0.26,
                valley_mist: 0.08,
                cloud_coverage: 0.42,
                lighting: LightingPreset::GoldenHour,
                exposure: 1.08,
                aa_samples: 1,
                water_reflections: true,
            },
            BiomeTheme::Highland => Self {
                width,
                height,
                // Panoramic sweep over the mirror Loch & mossy green wetlands toward stepped heather escarpments, cascading waterfalls & Munros
                cam_uv: [0.52, 1.05],
                cam_alt_m: 0.0,
                cam_relief_ratio: 0.80,
                look_uv: [0.50, 0.44],
                look_alt_bias_m: -20.0,
                fov_deg: 40.0,
                sun_elev_deg: 17.0,
                sun_azimuth_deg: 108.0,
                haze_density: 0.42,
                valley_mist: 0.26,
                cloud_coverage: 0.62,
                lighting: LightingPreset::GoldenHour,
                exposure: 1.08,
                aa_samples: 1,
                water_reflections: true,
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

/// Crisp physical Rayleigh + Mie sky radiance with time-of-day scattering tinting and
/// 2-layer volumetric FBM clouds (cumulus + high cirrus) with sun silver-lining forward scattering.
fn sky_radiance(
    dir: Vec3,
    sun: Vec3,
    theme: BiomeTheme,
    lighting: LightingPreset,
    cloud_coverage: f32,
) -> Vec3 {
    let y = dir.1.clamp(0.0, 1.0);
    let (mut zenith, mut mid_sky, mut horizon, mut sun_tint) = match theme {
        BiomeTheme::Alpine => (
            Vec3(0.032, 0.115, 0.36),
            Vec3(0.11, 0.27, 0.56),
            Vec3(0.48, 0.62, 0.78),
            Vec3(1.0, 0.80, 0.55),
        ),
        BiomeTheme::Canyon => (
            Vec3(0.038, 0.145, 0.42),
            Vec3(0.15, 0.34, 0.62),
            Vec3(0.76, 0.56, 0.38),
            Vec3(1.0, 0.72, 0.42),
        ),
        BiomeTheme::Volcanic => (
            Vec3(0.028, 0.155, 0.46),
            Vec3(0.12, 0.38, 0.68),
            Vec3(0.48, 0.72, 0.84),
            Vec3(1.0, 0.88, 0.68),
        ),
        BiomeTheme::Highland => (
            Vec3(0.055, 0.125, 0.27),
            Vec3(0.16, 0.26, 0.42),
            Vec3(0.50, 0.56, 0.62),
            Vec3(1.0, 0.76, 0.50),
        ),
    };

    // Time-of-day Rayleigh/Mie atmospheric tinting
    match lighting {
        LightingPreset::GoldenHour => {}
        LightingPreset::Noon => {
            zenith = Vec3(0.045, 0.21, 0.62);
            mid_sky = Vec3(0.16, 0.45, 0.86);
            horizon = Vec3(0.56, 0.78, 0.96);
            sun_tint = Vec3(1.0, 0.97, 0.90);
        }
        LightingPreset::Alpenglow => {
            zenith = Vec3(0.042, 0.048, 0.19);
            mid_sky = Vec3(0.28, 0.14, 0.32);
            horizon = Vec3(0.95, 0.36, 0.26);
            sun_tint = Vec3(1.18, 0.48, 0.26);
        }
        LightingPreset::Overcast => {
            zenith = Vec3(0.22, 0.25, 0.30);
            mid_sky = Vec3(0.36, 0.40, 0.45);
            horizon = Vec3(0.54, 0.57, 0.60);
            sun_tint = Vec3(0.76, 0.78, 0.82);
        }
    }

    // Sharp realistic horizon decay so blue sky is richly visible even at shallow aerial camera pitch
    let low_band = (1.0 - y).powf(6.5);
    let mid_band = (1.0 - y).powf(2.0);
    let mut col = zenith.lerp(mid_sky, mid_band).lerp(horizon, low_band);

    // Mie forward scattering solar glow & sun disk (attenuated under thick overcast)
    let cos_theta = dir.dot(sun).clamp(-1.0, 1.0);
    let clear_sun = if lighting == LightingPreset::Overcast {
        0.18
    } else {
        1.0
    };
    let mie_wide =
        ((cos_theta * 0.5 + 0.5).max(0.0)).powf(8.0) * 0.26 * (0.4 + 0.6 * low_band) * clear_sun;
    let mie_tight = cos_theta.max(0.0).powf(96.0) * 0.85 * clear_sun;
    let sun_disk = smoothstep(0.9990, 0.9998, cos_theta) * 5.5 * clear_sun;
    col = col.add(sun_tint.mul(mie_wide + mie_tight + sun_disk));

    // Procedural 2-layer volumetric sky clouds (sculpted cumulus + wispy cirrus) with sun silver-lining
    let cov = cloud_coverage.clamp(0.0, 1.0);
    if y > 0.02 && cov > 0.01 {
        let fade = smoothstep(0.02, 0.15, y);
        let silver = cos_theta.max(0.0).powf(12.0) * (1.0 - 0.65 * (1.0 - clear_sun));

        // Layer 1: High wispy cirrus veil
        let p_cirrus = FractalParams {
            freq: 4.8,
            octaves: 4,
            lacunarity: 2.25,
            gain: 0.48,
            seed: 409,
            tileable: false,
        };
        let cu1 = dir.0 / (y + 0.18) * 0.42;
        let cv1 = dir.2 / (y + 0.18) * 0.24;
        let c1 = fbm(cu1, cv1, p_cirrus) * 0.5 + 0.5;
        let c1_alpha = smoothstep(0.58 - cov * 0.22, 0.86, c1) * (0.28 * cov) * fade;
        let c1_col = Vec3(0.76, 0.80, 0.88).lerp(sun_tint.mul(1.12), 0.35 + 0.55 * silver);
        col = col.lerp(c1_col, c1_alpha);

        // Layer 2: Lower sculpted volumetric cumulus deck with directional self-shadow & silver rim
        let p_cumulus = FractalParams {
            freq: 2.6,
            octaves: 5,
            lacunarity: 2.15,
            gain: 0.52,
            seed: 777,
            tileable: false,
        };
        let cu2 = dir.0 / (y + 0.12) * 0.30;
        let cv2 = dir.2 / (y + 0.12) * 0.30;
        let c2 = fbm(cu2, cv2, p_cumulus) * 0.5 + 0.5;
        let c2_sun = fbm(cu2 + sun.0 * 0.06, cv2 + sun.2 * 0.06, p_cumulus) * 0.5 + 0.5;
        let c2_thresh = (0.72 - cov * 0.44).clamp(0.18, 0.72);
        let c2_alpha = smoothstep(c2_thresh, c2_thresh + 0.26, c2) * (0.45 + 0.52 * cov) * fade;
        let self_lit = (0.55 + (c2 - c2_sun) * 1.8).clamp(0.0, 1.0);
        let cloud_shadow = match lighting {
            LightingPreset::Alpenglow => Vec3(0.22, 0.14, 0.24),
            LightingPreset::Overcast => Vec3(0.28, 0.31, 0.35),
            _ => Vec3(0.32, 0.38, 0.48),
        };
        let cloud_lit = Vec3(0.86, 0.87, 0.90)
            .lerp(sun_tint.mul(1.12), 0.32 + 0.50 * cos_theta.max(0.0))
            .add(sun_tint.mul(silver * 0.85));
        let cloud_col = cloud_shadow.lerp(cloud_lit, self_lit);
        col = col.lerp(cloud_col, c2_alpha.clamp(0.0, 0.95));
    }
    col
}

/// ACES Filmic tone mapping + subtle photographic vibrance & sRGB transfer.
#[inline]
fn aces_to_srgb(c: Vec3, exposure: f32) -> [u8; 3] {
    let tone = |x: f32| -> f32 {
        let v = (x * exposure).max(0.0);
        ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0)
    };
    let mut r = tone(c.0);
    let mut g = tone(c.1);
    let mut b = tone(c.2);
    // Gentle 8% contrast/saturation polish for crisp National Geographic dynamic range
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    r = (lum + (r - lum) * 1.09).clamp(0.0, 1.0);
    g = (lum + (g - lum) * 1.09).clamp(0.0, 1.0);
    b = (lum + (b - lum) * 1.09).clamp(0.0, 1.0);

    let to_srgb = |u: f32| -> u8 {
        let s = if u <= 0.003_130_8 {
            u * 12.92
        } else {
            1.055 * u.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [to_srgb(r), to_srgb(g), to_srgb(b)]
}

struct RenderScene<'a> {
    hf: &'a HeightField,
    biomes: &'a BiomeMap,
    heights: Vec<f32>,
    water_surf: Vec<f32>,
    wf_mist: Vec<f32>,
    normals: Vec<Vec3>,
    ao: Vec<f32>,
    /// Conservative 3×3-dilated max-height pyramids (L1: 16×16 cells, L2: 64×64 cells)
    /// for mathematically exact empty-space skipping in primary, shadow, and reflection rays.
    l1_max: Vec<f32>,
    l1_w: usize,
    l1_h: usize,
    l2_max: Vec<f32>,
    l2_w: usize,
    l2_h: usize,
    max_h: f32,
    min_h: f32,
    river_thresh: f32,
    max_wear: f32,
}

const PYR_L1_BLOCK: usize = 16;
const PYR_L2_BLOCK: usize = 64;

fn build_dilated_max_grid(surf: &[f32], w: usize, h: usize, block: usize) -> (Vec<f32>, usize, usize) {
    let bw = w.div_ceil(block).max(1);
    let bh = h.div_ceil(block).max(1);
    let mut raw = vec![f32::NEG_INFINITY; bw * bh];
    for y in 0..h {
        let by = y / block;
        let row_off = y * w;
        for x in 0..w {
            let bx = x / block;
            let idx = by * bw + bx;
            let v = surf[row_off + x];
            if v > raw[idx] {
                raw[idx] = v;
            }
        }
    }
    // 3×3 neighborhood dilation guarantees that any ray segment moving <= 0.92 * block_world
    // in L_inf from a point inside cell (bx, by) stays strictly within the max-bounded envelope.
    let mut dil = vec![f32::NEG_INFINITY; bw * bh];
    for by in 0..bh {
        let y0 = by.saturating_sub(1);
        let y1 = (by + 1).min(bh - 1);
        for bx in 0..bw {
            let x0 = bx.saturating_sub(1);
            let x1 = (bx + 1).min(bw - 1);
            let mut m = f32::NEG_INFINITY;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let v = raw[ny * bw + nx];
                    if v > m {
                        m = v;
                    }
                }
            }
            dil[by * bw + bx] = m;
        }
    }
    (dil, bw, bh)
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
        let mut max_wear = 1.0f32;
        for i in 0..n {
            let z = heights[i];
            let ws = z.max(sea).max(z + hf.lake[i]).max(z + hf.river_depth[i]);
            water_surf[i] = ws;
            if z < min_h {
                min_h = z;
            }
            if ws > max_h {
                max_h = ws;
            }
            if hf.wear[i] > max_wear {
                max_wear = hf.wear[i];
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

        // Multi-scale 8-compass horizon AO (carves rich shadow depth inside eroded gullies & canyons)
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
                    for &step in &[2isize, 5, 12, 24] {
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
                *ao_out = (1.0 - (occ / 8.0) * 1.15).clamp(0.16, 1.0);
            }
        });

        // Soft volumetric mist halo around active waterfalls (2 separable box-blur passes)
        let mut wf_mist = vec![0.0f32; n];
        let has_wf = hf.waterfall.iter().any(|&v| v > 0.2);
        if has_wf {
            let mut tmp = vec![0.0f32; n];
            let r = ((w / 128).clamp(3, 10)) as isize;
            for y in 0..h {
                for x in 0..w {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for ox in -r..=r {
                        let nx = (x as isize + ox).clamp(0, (w - 1) as isize) as usize;
                        sum += hf.waterfall[y * w + nx].min(2.0);
                        cnt += 1.0;
                    }
                    tmp[y * w + x] = sum / cnt;
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for oy in -r..=r {
                        let ny = (y as isize + oy).clamp(0, (h - 1) as isize) as usize;
                        sum += tmp[ny * w + x];
                        cnt += 1.0;
                    }
                    wf_mist[y * w + x] = (sum / cnt * 2.8).clamp(0.0, 1.0);
                }
            }
        }

        let (l1_max, l1_w, l1_h) = build_dilated_max_grid(&water_surf, w, h, PYR_L1_BLOCK);
        let (l2_max, l2_w, l2_h) = build_dilated_max_grid(&water_surf, w, h, PYR_L2_BLOCK);

        let area_scale = (n as f32 / (512.0 * 512.0)).max(0.06);
        let river_thresh = (340.0 * area_scale).max(20.0);
        Self {
            hf,
            biomes,
            heights,
            water_surf,
            wf_mist,
            normals,
            ao,
            l1_max,
            l1_w,
            l1_h,
            l2_max,
            l2_w,
            l2_h,
            max_h,
            min_h,
            river_thresh,
            max_wear,
        }
    }

    #[inline]
    fn bilinear_indices(&self, wx: f32, wz: f32) -> (usize, usize, usize, usize, f32, f32) {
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
        (z0 * w + x0, z0 * w + x1, z1 * w + x0, z1 * w + x1, tx, tz)
    }

    #[inline]
    fn bilerp(buf: &[f32], i00: usize, i10: usize, i01: usize, i11: usize, tx: f32, tz: f32) -> f32 {
        buf[i00] * (1.0 - tx) * (1.0 - tz)
            + buf[i10] * tx * (1.0 - tz)
            + buf[i01] * (1.0 - tx) * tz
            + buf[i11] * tx * tz
    }

    #[inline]
    fn sample_surface(&self, wx: f32, wz: f32) -> (f32, f32) {
        let (i00, i10, i01, i11, tx, tz) = self.bilinear_indices(wx, wz);
        (
            Self::bilerp(&self.heights, i00, i10, i01, i11, tx, tz),
            Self::bilerp(&self.water_surf, i00, i10, i01, i11, tx, tz),
        )
    }

    #[inline]
    fn in_bounds(&self, wx: f32, wz: f32) -> bool {
        let half = self.hf.scale.world_size_m * 0.5;
        wx >= -half && wx <= half && wz >= -half && wz <= half
    }

    /// Queries conservative 3×3-dilated max height at world (wx, wz) for L1 and L2 pyramid blocks.
    #[inline]
    fn sample_pyr_max(&self, wx: f32, wz: f32, block: usize, grid: &[f32], bw: usize, bh: usize) -> f32 {
        let world = self.hf.scale.world_size_m;
        let gx = ((wx / world + 0.5) * (self.hf.width - 1) as f32)
            .clamp(0.0, (self.hf.width - 1) as f32) as usize;
        let gz = ((wz / world + 0.5) * (self.hf.height - 1) as f32)
            .clamp(0.0, (self.hf.height - 1) as f32) as usize;
        let bx = (gx / block).min(bw - 1);
        let bz = (gz / block).min(bh - 1);
        grid[bz * bw + bx]
    }

    /// Computes a mathematically safe empty-space skip step `dt` using the 2-level max-height
    /// pyramid when `p` sits above the 3×3 local envelope; returns `None` when near terrain.
    #[inline]
    fn pyramid_safe_step(&self, p: Vec3, dir: Vec3) -> Option<f32> {
        if !self.in_bounds(p.0, p.2) {
            return None;
        }
        let cell = self.hf.cell_size_m().max(0.5);
        let horiz_inf = dir.0.abs().max(dir.2.abs()).max(1e-5);
        // Try coarse L2 (64×64) block first for long aerial empty-space leaps
        let m2 = self.sample_pyr_max(p.0, p.2, PYR_L2_BLOCK, &self.l2_max, self.l2_w, self.l2_h);
        if p.1 > m2 + 2.0 {
            let max_h_dt = (PYR_L2_BLOCK as f32 * cell * 0.85) / horiz_inf;
            let dt = if dir.1 < -1e-5 {
                max_h_dt.min((p.1 - (m2 + 1.0)) / (-dir.1))
            } else {
                max_h_dt
            };
            if dt > cell * 2.0 {
                return Some(dt);
            }
        }
        // Fallback to fine L1 (16×16) block
        let m1 = self.sample_pyr_max(p.0, p.2, PYR_L1_BLOCK, &self.l1_max, self.l1_w, self.l1_h);
        if p.1 > m1 + 1.5 {
            let max_h_dt = (PYR_L1_BLOCK as f32 * cell * 0.85) / horiz_inf;
            let dt = if dir.1 < -1e-5 {
                max_h_dt.min((p.1 - (m1 + 0.5)) / (-dir.1))
            } else {
                max_h_dt
            };
            if dt > cell * 1.2 {
                return Some(dt);
            }
        }
        None
    }

    /// Analytical soft shadow factor in `[0.04, 1.0]` accelerated with conservative pyramid leaps.
    fn soft_shadow(&self, origin: Vec3, sun: Vec3) -> f32 {
        let cell = self.hf.cell_size_m();
        let max_dist = self.hf.scale.world_size_m * 1.1;
        let horiz_inf = sun.0.abs().max(sun.2.abs()).max(1e-5);
        let mut t = cell * 1.2;
        let mut res = 1.0f32;
        while t < max_dist {
            let p = origin.add(sun.mul(t));
            if !self.in_bounds(p.0, p.2) || p.1 > self.max_h + 15.0 {
                break;
            }
            // Safe skip in shadow ray: sun always rises (sun.1 > 0), so if the entire 3×3 block
            // ceiling cannot tighten the current penumbra bound `res`, we can leap across it safely.
            if t > cell * 8.0 {
                let m1 = self.sample_pyr_max(p.0, p.2, PYR_L1_BLOCK, &self.l1_max, self.l1_w, self.l1_h);
                let block_clear = p.1 - m1;
                if block_clear > 2.0 && (10.0 * block_clear / (t + PYR_L1_BLOCK as f32 * cell)) >= res {
                    let dt = (PYR_L1_BLOCK as f32 * cell * 0.86) / horiz_inf;
                    t += dt;
                    continue;
                }
            }
            let (h_solid, _) = self.sample_surface(p.0, p.2);
            let clearance = p.1 - h_solid;
            if clearance < -0.2 {
                return 0.04;
            }
            res = res.min((10.0 * clearance / t).clamp(0.04, 1.0));
            let dt = (clearance * 0.42).clamp(cell * 0.65, cell * 7.0 + t * 0.035);
            t += dt;
        }
        res
    }

    /// Traces a secondary reflection ray off water surfaces to reflect real surrounding
    /// mountains, red-rock canyon walls, snow peaks, and waterfalls into lakes & rivers!
    fn trace_water_reflection(
        &self,
        origin: Vec3,
        refl_dir: Vec3,
        sun: Vec3,
        theme: BiomeTheme,
        lighting: LightingPreset,
        cloud_coverage: f32,
    ) -> Vec3 {
        let sky = sky_radiance(
            Vec3(refl_dir.0, refl_dir.1.abs().max(0.03), refl_dir.2).norm(),
            sun,
            theme,
            lighting,
            cloud_coverage,
        );
        if refl_dir.1 > 0.62 {
            return sky;
        }
        let cell = self.hf.cell_size_m().max(0.5);
        let world = self.hf.scale.world_size_m;
        let max_t = world * 0.72;
        let mut t = cell * 2.5;
        let mut prev_t = t;
        let mut steps = 0u32;

        while t < max_t && steps < 52 {
            let p = origin.add(refl_dir.mul(t));
            if !self.in_bounds(p.0, p.2) || p.1 > self.max_h + 15.0 {
                break;
            }
            if let Some(skip) = self.pyramid_safe_step(p, refl_dir) {
                prev_t = t;
                t += skip;
                steps += 1;
                continue;
            }
            let (hs, _) = self.sample_surface(p.0, p.2);
            if p.1 <= hs {
                let mut lo = prev_t;
                let mut hi = t;
                for _ in 0..4 {
                    let mid = 0.5 * (lo + hi);
                    let mp = origin.add(refl_dir.mul(mid));
                    let (mhs, _) = self.sample_surface(mp.0, mp.2);
                    if mp.1 <= mhs {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let hit = origin.add(refl_dir.mul(hi));
                let mut col =
                    self.shade_hit_inner(hit, refl_dir, sun, theme, lighting, cloud_coverage, false);
                let fade = (1.0 - (-hi / (world * 0.55)).exp()).clamp(0.0, 0.72);
                col = col.lerp(sky, fade);
                return col;
            }
            prev_t = t;
            let clearance = p.1 - hs;
            t += (clearance * 0.55).clamp(cell * 1.4, cell * 8.0 + t * 0.045);
            steps += 1;
        }
        sky
    }

    /// Evaluates rich geological PBR shading with continuous bilinear interpolation & analytical micro-normals.
    #[allow(clippy::too_many_arguments)]
    fn shade_hit(
        &self,
        hit: Vec3,
        ray_dir: Vec3,
        sun: Vec3,
        theme: BiomeTheme,
        lighting: LightingPreset,
        cloud_coverage: f32,
        allow_reflections: bool,
    ) -> Vec3 {
        self.shade_hit_inner(hit, ray_dir, sun, theme, lighting, cloud_coverage, allow_reflections)
    }

    #[allow(clippy::too_many_arguments)]
    fn shade_hit_inner(
        &self,
        hit: Vec3,
        ray_dir: Vec3,
        sun: Vec3,
        theme: BiomeTheme,
        lighting: LightingPreset,
        cloud_coverage: f32,
        allow_reflections: bool,
    ) -> Vec3 {
        let world = self.hf.scale.world_size_m;
        let u = (hit.0 / world + 0.5).clamp(0.0, 0.9999);
        let v = (hit.2 / world + 0.5).clamp(0.0, 0.9999);
        let (i00, i10, i01, i11, tx, tz) = self.bilinear_indices(hit.0, hit.2);
        let w00 = (1.0 - tx) * (1.0 - tz);
        let w10 = tx * (1.0 - tz);
        let w01 = (1.0 - tx) * tz;
        let w11 = tx * tz;

        let h_solid = Self::bilerp(&self.heights, i00, i10, i01, i11, tx, tz);
        let h_water = Self::bilerp(&self.water_surf, i00, i10, i01, i11, tx, tz);
        let water_depth = (h_water - h_solid).max(0.0);
        let sea = self.hf.scale.sea_level_m;

        // Smooth bilinear interpolation of normal, AO, biomes, wear, deposition, flow & waterfall
        let base_nrm = self.normals[i00]
            .mul(w00)
            .add(self.normals[i10].mul(w10))
            .add(self.normals[i01].mul(w01))
            .add(self.normals[i11].mul(w11))
            .norm();
        let ao = Self::bilerp(&self.ao, i00, i10, i01, i11, tx, tz);
        let wear = Self::bilerp(&self.hf.wear, i00, i10, i01, i11, tx, tz);
        let dep = Self::bilerp(&self.hf.deposition, i00, i10, i01, i11, tx, tz);
        let flow = Self::bilerp(&self.hf.flow, i00, i10, i01, i11, tx, tz);
        let wf = Self::bilerp(&self.hf.waterfall, i00, i10, i01, i11, tx, tz);
        let wf_halo = Self::bilerp(&self.wf_mist, i00, i10, i01, i11, tx, tz);
        let hard = Self::bilerp(&self.hf.hardness, i00, i10, i01, i11, tx, tz);

        let mut bw = [0.0f32; 8];
        for (k, dst) in bw.iter_mut().enumerate() {
            *dst = self.biomes.weights[i00][k] * w00
                + self.biomes.weights[i10][k] * w10
                + self.biomes.weights[i01][k] * w01
                + self.biomes.weights[i11][k] * w11;
        }

        let flow_ratio = (flow / self.river_thresh).clamp(0.0, 5.0);
        let wear_norm = (wear / (self.max_wear * 0.25 + 1.0)).clamp(0.0, 1.0);
        let dep_norm = (dep / (dep + 8.0)).clamp(0.0, 1.0);

        // Multi-scale analytical micro-rock detail + forest canopy stipple + vertical strata variation
        let (m1, mdx1, mdy1) = gradient_noise_2d_deriv(u * 46.0, v * 46.0, 991, 0);
        let (m2, mdx2, mdy2) = gradient_noise_2d_deriv(u * 140.0, v * 140.0, 1483, 0);
        let (canopy_n, cdx, cdy) = gradient_noise_2d_deriv(u * 320.0, v * 320.0, 2719, 0);
        let micro = m1 * 0.65 + m2 * 0.35;
        let strata_phase = h_solid * 0.048 + m1 * 1.35 + (u - 0.5) * 3.8 - (v - 0.5) * 2.4;
        let strata_band = ((strata_phase.sin() * 0.5 + 0.5) * 0.58
            + ((strata_phase * 2.45 + 0.7).cos() * 0.5 + 0.5) * 0.28
            + ((strata_phase * 5.3 - 0.4).sin() * 0.5 + 0.5) * 0.14)
            .clamp(0.0, 1.0);
        // Steep diagonal granite fracture cleavage for Alpine/Volcanic peaks (avoids horizontal sedimentary stripes on granite!)
        let granite_fracture = (((u * 28.0 + v * 16.0 + m1 * 2.4).sin() * 0.5 + 0.5) * 0.55
            + ((u * 65.0 - v * 48.0 + m2 * 1.8).cos() * 0.5 + 0.5) * 0.45)
            .clamp(0.0, 1.0);

        // Rich, earthy, physically grounded linear-RGB geological palettes
        let (c_snow, c_cliff, c_meadow, c_forest, c_sand, c_wet, c_strata) = match theme {
            BiomeTheme::Alpine => (
                Vec3(0.86, 0.91, 0.97),                                             // crisp luminous alpine snow
                Vec3(0.052, 0.064, 0.086).mul(0.72 + 0.50 * granite_fracture),      // deep charcoal-slate alpine granite arêtes
                Vec3(0.095, 0.22, 0.058).mul(0.82 + 0.34 * micro),                  // lush emerald alpine meadow
                Vec3(0.018, 0.072, 0.028).mul(0.76 + 0.44 * micro),                 // dense deep spruce/fir forest canopy
                Vec3(0.115, 0.120, 0.132).mul(0.84 + 0.32 * micro),                 // dark granite talus scree & moraine
                Vec3(0.055, 0.165, 0.052),                                          // alpine valley wetland
                Vec3(0.072, 0.085, 0.108).mul(0.78 + 0.40 * granite_fracture),      // crystalline slate-gneiss ribs
            ),
            BiomeTheme::Canyon => {
                // Iconic Grand Canyon multi-formation red-rock strata (Redwall crimson -> Supai terracotta -> Coconino buff)
                let deep_crimson = Vec3(0.36, 0.085, 0.045);
                let terracotta = Vec3(0.56, 0.19, 0.075);
                let warm_ochre = Vec3(0.68, 0.36, 0.15);
                let cream_lime = Vec3(0.72, 0.56, 0.36);
                let rock_strat = if strata_band < 0.34 {
                    deep_crimson.lerp(terracotta, strata_band / 0.34)
                } else if strata_band < 0.72 {
                    terracotta.lerp(warm_ochre, (strata_band - 0.34) / 0.38)
                } else {
                    warm_ochre.lerp(cream_lime, (strata_band - 0.72) / 0.28)
                };
                (
                    Vec3(0.80, 0.75, 0.68),
                    rock_strat.mul(0.78 + 0.22 * hard),
                    Vec3(0.32, 0.22, 0.11).lerp(Vec3(0.18, 0.21, 0.09), (micro * 0.5 + 0.5) * 0.45), // plateau sage & juniper scrub
                    Vec3(0.08, 0.14, 0.055),
                    Vec3(0.48, 0.24, 0.11).mul(0.88 + 0.24 * micro),               // red sandstone talus aprons
                    Vec3(0.08, 0.24, 0.075),                                       // bright riparian willow oasis
                    rock_strat.mul(1.04),                                          // sunlit caprock ledges
                )
            }
            BiomeTheme::Volcanic => (
                Vec3(0.84, 0.88, 0.92),
                Vec3(0.032, 0.033, 0.038).mul(0.68 + 0.56 * granite_fracture),      // rugged dark basalt cliffs & lava ribs
                Vec3(0.075, 0.22, 0.042).mul(0.82 + 0.34 * micro),                  // vivid tropical mountain fern/grass
                Vec3(0.018, 0.125, 0.026).mul(0.74 + 0.46 * micro),                 // deep emerald Na Pali rainforest
                Vec3(0.72, 0.65, 0.48).mul(0.90 + 0.16 * micro),                    // natural warm coral sand beach
                Vec3(0.045, 0.18, 0.042),                                           // coastal palms & lush ravine
                Vec3(0.042, 0.038, 0.040).mul(0.66 + 0.58 * granite_fracture),      // charred basalt cinder & lava flows
            ),
            BiomeTheme::Highland => {
                // Authentic Scottish Highlands Glencoe / Skye palette: deep mossy emerald, russet bracken, purple heather, dark wet schist
                let heather_purple = Vec3(0.20, 0.11, 0.15);
                let russet_bracken = Vec3(0.28, 0.19, 0.075);
                let moor_olive = Vec3(0.13, 0.20, 0.068);
                let t_m = (micro * 0.5 + 0.5).clamp(0.0, 1.0);
                let highland_moor = if t_m < 0.48 {
                    moor_olive.lerp(russet_bracken, t_m / 0.48)
                } else {
                    russet_bracken.lerp(heather_purple, (t_m - 0.48) / 0.52)
                };
                (
                    Vec3(0.85, 0.89, 0.95),
                    Vec3(0.09, 0.098, 0.11).mul(0.76 + 0.42 * strata_band),        // wet dark basalt/schist cliffs
                    highland_moor,
                    Vec3(0.035, 0.095, 0.042),                                     // Caledonian pinewood
                    Vec3(0.18, 0.16, 0.13),                                        // wet highland shingle
                    Vec3(0.075, 0.22, 0.055).mul(0.84 + 0.32 * micro),             // vibrant emerald peat moss bog
                    Vec3(0.12, 0.125, 0.135).mul(0.80 + 0.38 * strata_band),       // terraced wet crags
                )
            }
        };

        // Tactile rock normal bump + granular conifer/rainforest canopy micro-bump!
        let rock_rough = (bw[1] + bw[6] + bw[4] * 0.45).clamp(0.12, 1.0);
        let canopy_weight = (bw[3] + bw[2] * 0.25).clamp(0.0, 1.0);
        let bump_s = 0.072 * rock_rough;
        let canopy_s = 0.11 * canopy_weight;
        let nrm = Vec3(
            base_nrm.0 - (mdx1 * 0.55 + mdx2 * 0.45) * bump_s - cdx * canopy_s,
            base_nrm.1,
            base_nrm.2 - (mdy1 * 0.55 + mdy2 * 0.45) * bump_s - cdy * canopy_s,
        )
        .norm();

        // Large-scale passing cumulus cloud shadow modulation (gives authentic National Geographic dappled sunlight!)
        let cloud_p = FractalParams {
            freq: 2.3,
            octaves: 3,
            lacunarity: 2.05,
            gain: 0.5,
            seed: 881,
            tileable: false,
        };
        let cloud_n = fbm(u + 0.18, v + 0.12, cloud_p) * 0.5 + 0.5;
        let cloud_dark = match theme {
            BiomeTheme::Highland => 0.46,
            BiomeTheme::Alpine => 0.30,
            BiomeTheme::Volcanic => 0.24,
            BiomeTheme::Canyon => 0.18,
        };
        let cloud_shadow = 1.0 - smoothstep(0.56, 0.80, cloud_n) * cloud_dark;

        let shadow = if allow_reflections {
            self.soft_shadow(hit.add(Vec3(0.0, 1.8, 0.0)), sun) * cloud_shadow
        } else {
            // Fast approximate shadow for secondary reflected mountain bounce
            (0.25 + 0.75 * smoothstep(-0.05, 0.35, nrm.dot(sun))) * cloud_shadow
        };

        // Time-of-day physical direct sun key vs cool sky hemisphere fill vs ground bounce
        let (mut sun_col, mut sky_fill, bounce_col) = match theme {
            BiomeTheme::Alpine => (
                Vec3(2.15, 1.82, 1.42),
                Vec3(0.18, 0.34, 0.68),
                Vec3(0.07, 0.09, 0.12),
            ),
            BiomeTheme::Canyon => (
                Vec3(2.25, 1.62, 1.02),
                Vec3(0.20, 0.31, 0.56),
                Vec3(0.28, 0.11, 0.045),
            ),
            BiomeTheme::Volcanic => (
                Vec3(2.10, 1.92, 1.56),
                Vec3(0.18, 0.40, 0.68),
                Vec3(0.06, 0.10, 0.08),
            ),
            BiomeTheme::Highland => (
                Vec3(1.95, 1.64, 1.24),
                Vec3(0.20, 0.30, 0.48),
                Vec3(0.07, 0.09, 0.06),
            ),
        };
        match lighting {
            LightingPreset::GoldenHour => {}
            LightingPreset::Noon => {
                sun_col = Vec3(2.45, 2.40, 2.32);
                sky_fill = Vec3(0.26, 0.48, 0.82);
            }
            LightingPreset::Alpenglow => {
                sun_col = Vec3(2.35, 1.02, 0.66);
                sky_fill = Vec3(0.24, 0.17, 0.42);
            }
            LightingPreset::Overcast => {
                sun_col = Vec3(0.75, 0.78, 0.84);
                sky_fill = Vec3(0.58, 0.62, 0.68);
            }
        }

        // --- Water shading (Ocean, Turquoise Coral Lagoon, Alpine Tarn, Scottish Loch, Canyon River) ---
        if water_depth > 0.10 {
            let (r1, rdx1, rdy1) = gradient_noise_2d_deriv(u * 95.0, v * 95.0, 551, 0);
            let (_, rdx2, rdy2) = gradient_noise_2d_deriv(u * 230.0, v * 230.0, 811, 0);
            let ripple_amp = if theme == BiomeTheme::Highland || theme == BiomeTheme::Alpine {
                0.011
            } else {
                0.016
            };
            let wn = Vec3(
                (rdx1 * 0.6 + rdx2 * 0.4) * ripple_amp,
                1.0,
                (rdy1 * 0.6 + rdy2 * 0.4) * ripple_amp,
            )
            .norm();

            let view = ray_dir.mul(-1.0).norm();
            let ndotv = wn.dot(view).clamp(0.0, 1.0);
            let fresnel = 0.045 + 0.955 * (1.0 - ndotv).powf(4.4);

            let refl_raw = ray_dir.sub(wn.mul(2.0 * ray_dir.dot(wn))).norm();
            let refl_dir = Vec3(refl_raw.0, refl_raw.1.abs().max(0.015), refl_raw.2).norm();
            let refl_env = if allow_reflections {
                self.trace_water_reflection(
                    hit.add(Vec3(0.0, 1.6, 0.0)),
                    refl_dir,
                    sun,
                    theme,
                    lighting,
                    cloud_coverage,
                )
            } else {
                sky_radiance(refl_dir, sun, theme, lighting, cloud_coverage)
            }
            .mul(0.58 + 0.42 * shadow);

            // Beer-Lambert spectral depth attenuation: natural crystal shallow reefs -> deep sapphire ocean
            let (shallow_col, mid_col, deep_col, absorb_scale) = match theme {
                BiomeTheme::Volcanic => (
                    Vec3(0.042, 0.40, 0.42),  // natural clear turquoise coral shallow (no neon glow)
                    Vec3(0.014, 0.22, 0.34),  // lagoon teal
                    Vec3(0.006, 0.042, 0.15), // deep cobalt Pacific
                    0.062,
                ),
                BiomeTheme::Alpine => (
                    Vec3(0.05, 0.48, 0.54), // glacial rock-flour turquoise
                    Vec3(0.02, 0.22, 0.36),
                    Vec3(0.008, 0.055, 0.16),
                    0.075,
                ),
                BiomeTheme::Canyon => (
                    Vec3(0.06, 0.42, 0.35), // emerald Colorado river
                    Vec3(0.025, 0.20, 0.20),
                    Vec3(0.01, 0.07, 0.09),
                    0.09,
                ),
                BiomeTheme::Highland => (
                    Vec3(0.045, 0.14, 0.13), // peaty Scottish loch
                    Vec3(0.018, 0.065, 0.09),
                    Vec3(0.007, 0.025, 0.055),
                    0.10,
                ),
            };
            let depth_t = 1.0 - (-water_depth * absorb_scale).exp();
            let body_base = if depth_t < 0.45 {
                shallow_col.lerp(mid_col, depth_t / 0.45)
            } else {
                mid_col.lerp(deep_col, (depth_t - 0.45) / 0.55)
            };
            let water_body = body_base.mul(0.32 + 0.95 * shadow * sun.1.max(0.25));

            // Subtle crisp white surf line right at coral shore / rocky beach edge
            let shore_foam = (1.0 - smoothstep(0.10, 2.2, water_depth))
                * smoothstep(-0.15, 0.55, r1)
                * if theme == BiomeTheme::Volcanic { 0.65 } else { 0.22 };

            let half_v = sun.add(view).norm();
            let spec = wn.dot(half_v).max(0.0).powf(240.0) * shadow * 3.2;

            let mut col = water_body.lerp(refl_env, fresnel * 0.88);
            col = col.add(sun_col.mul(spec));
            col = col.lerp(Vec3(0.90, 0.94, 0.96).mul(0.55 + 0.55 * shadow), shore_foam);
            if wf_halo > 0.04 {
                let mist_glow = Vec3(0.86, 0.92, 0.98).mul(0.55 + 0.65 * shadow);
                col = col.lerp(mist_glow, (wf_halo * 0.42).clamp(0.0, 0.48));
            }
            return col;
        }

        // --- Dry terrain PBR shading ---
        let mut albedo = c_snow
            .mul(bw[0])
            .add(c_cliff.mul(bw[1]))
            .add(c_meadow.mul(bw[2]))
            .add(c_forest.mul(bw[3]))
            .add(c_sand.mul(bw[4]))
            .add(c_wet.mul(bw[5]))
            .add(c_strata.mul(bw[6]));

        let dry_sum = (1.0 - bw[7]).max(0.05);
        albedo = albedo.mul(1.0 / dry_sum);

        // Erosion wear darkens carved gully channels; canopy stipple adds realistic tree-crown depth
        albedo = albedo.mul(1.0 - wear_norm * 0.22 * (1.0 - bw[0]));
        albedo = albedo.mul(1.0 + canopy_n * 0.18 * canopy_weight);
        albedo = albedo.lerp(c_sand, dep_norm * 0.15 * (1.0 - bw[0]));

        // Wetness darkening near shoreline & riverbanks
        let near_shore = if h_solid >= sea && h_solid < sea + 6.0 {
            1.0 - (h_solid - sea) / 6.0
        } else {
            0.0
        };
        let wet_dark = (near_shore * 0.34 + (flow_ratio * 0.18).min(0.28)).clamp(0.0, 0.42);
        albedo = albedo.mul(1.0 - wet_dark);

        let ndotl = nrm.dot(sun).max(0.0);
        let sky_hemi = (nrm.1 * 0.5 + 0.5).clamp(0.12, 1.0);
        let ao_shaped = ao.powf(1.35);

        let direct = sun_col.mul(ndotl * shadow);
        let ambient = sky_fill
            .mul(sky_hemi * ao_shaped * 0.36)
            .add(bounce_col.mul((1.0 - sky_hemi) * ao_shaped * 0.40));

        let mut lit = albedo.mul_v(direct.add(ambient));

        // Crisp glacial snow sheen & subtle rim highlight
        let view = ray_dir.mul(-1.0).norm();
        let half_v = sun.add(view).norm();
        if bw[0] > 0.18 {
            let snow_spec = nrm.dot(half_v).max(0.0).powf(36.0) * bw[0] * shadow * 0.34;
            lit = lit.add(sun_col.mul(snow_spec));
        }

        // Flowing river ribbon with deep natural alpine/emerald tint & glossy sky reflection (never neon cyan!)
        if bw[7] > 0.12 && h_solid >= sea {
            let river_t = smoothstep(0.12, 0.65, bw[7]);
            let r_col = match theme {
                BiomeTheme::Canyon => Vec3(0.024, 0.18, 0.15),
                BiomeTheme::Alpine => Vec3(0.022, 0.17, 0.25),
                BiomeTheme::Highland => Vec3(0.022, 0.075, 0.095),
                BiomeTheme::Volcanic => Vec3(0.020, 0.18, 0.21),
            };
            let r_spec = nrm.dot(half_v).max(0.0).powf(120.0) * shadow * 1.4;
            let refl_sky = sky_radiance(
                Vec3(ray_dir.0, 0.28, ray_dir.2).norm(),
                sun,
                theme,
                lighting,
                cloud_coverage,
            );
            let river_lit = r_col
                .mul(0.45 + 0.85 * shadow)
                .lerp(refl_sky, 0.26)
                .add(sun_col.mul(r_spec));
            lit = lit.lerp(river_lit, river_t);
        }

        // Silky translucent cascading waterfall streaks + sunlit volumetric spray mist halo!
        if wf > 0.25 {
            let streak = smoothstep(0.25, 1.4, wf) * (0.55 + 0.45 * (m2 * 0.5 + 0.5));
            let foam_col = Vec3(0.84, 0.91, 0.97).mul(0.45 + 0.72 * shadow);
            lit = lit.lerp(foam_col, (streak * 0.84).clamp(0.0, 0.86));
        }
        if wf_halo > 0.04 {
            let mist_col = Vec3(0.84, 0.90, 0.96).mul(0.48 + 0.68 * shadow);
            lit = lit.lerp(mist_col, (wf_halo * 0.36).clamp(0.0, 0.42));
        }

        lit
    }
}

/// Marches a primary camera ray against the heightfield + water surface, optionally accelerating
/// empty-space traversal using the conservative 2-level 3×3-dilated max-height pyramid.
#[inline]
fn march_primary_ray(
    scene: &RenderScene<'_>,
    cam_pos: Vec3,
    ray_dir: Vec3,
    t_start: f32,
    t_max: f32,
    cell: f32,
    use_pyramid: bool,
) -> f32 {
    let mut t = t_start;
    let mut prev_t = t;
    while t <= t_max {
        let p = cam_pos.add(ray_dir.mul(t));
        if use_pyramid && let Some(skip) = scene.pyramid_safe_step(p, ray_dir) {
            prev_t = t;
            t += skip;
            continue;
        }
        let (hs, hw) = scene.sample_surface(p.0, p.2);
        let surf = hs.max(hw);
        if p.1 <= surf {
            let mut lo = prev_t;
            let mut hi = t;
            for _ in 0..7 {
                let mid = 0.5 * (lo + hi);
                let mp = cam_pos.add(ray_dir.mul(mid));
                let (mhs, mhw) = scene.sample_surface(mp.0, mp.2);
                if mp.1 <= mhs.max(mhw) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return hi;
        }
        prev_t = t;
        let clearance = p.1 - surf;
        let step = (clearance * 0.25).clamp(cell * 0.35, cell * 2.2 + t * 0.008);
        t += step;
    }
    -1.0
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
        let base_elev = scene.min_h.max(sea) + relief * cfg.cam_relief_ratio;
        base_elev.max(cam_ground.max(cam_water) + 220.0)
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
    let max_t = world * 2.6;
    let half_w = world * 0.5;
    let theme = biomes.theme;

    let mut rgb = vec![0u8; cfg.width * cfg.height * 3];
    let scene_ref = &scene;
    let aa = cfg.aa_samples.clamp(1, 2);
    // Rotated-grid subpixel offsets (RGSS 4x when aa==2, centered single ray when aa==1)
    let sub_offsets: &[(f32, f32)] = if aa == 2 {
        &[(0.125, 0.375), (0.625, 0.125), (0.375, 0.875), (0.875, 0.625)]
    } else {
        &[(0.5, 0.5)]
    };
    let inv_spp = 1.0 / sub_offsets.len() as f32;

    par_for_each_row_mut(&mut rgb, cfg.width * 3, |py, row| {
        for px in 0..cfg.width {
            let mut accum = Vec3(0.0, 0.0, 0.0);
            for &(ox, oy) in sub_offsets {
                let ndc_y = 1.0 - 2.0 * ((py as f32 + oy) / cfg.height as f32);
                let ndc_x = 2.0 * ((px as f32 + ox) / cfg.width as f32) - 1.0;
                let ray_dir = forward
                    .add(right.mul(ndc_x * aspect * tan_half_fov))
                    .add(up.mul(ndc_y * tan_half_fov))
                    .norm();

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

                let mut radiance = sky_radiance(ray_dir, sun, theme, cfg.lighting, cfg.cloud_coverage);
                let mut hit_ocean_bg = false;
                if theme == BiomeTheme::Volcanic && ray_dir.1 < -1e-4 {
                    let t_sea = (sea - cam_pos.1) / ray_dir.1;
                    if t_sea > 0.0 && (!hit_box || t_sea < t_max * 10.0) {
                        hit_ocean_bg = true;
                    }
                }

                let mut hit_t = -1.0f32;
                if hit_box {
                    hit_t = march_primary_ray(scene_ref, cam_pos, ray_dir, t_min.max(cell * 0.5), t_max, cell, true);
                }

                if hit_t > 0.0 {
                    let hit_p = cam_pos.add(ray_dir.mul(hit_t));
                    let mut col = scene_ref.shade_hit(
                        hit_p,
                        ray_dir,
                        sun,
                        theme,
                        cfg.lighting,
                        cfg.cloud_coverage,
                        cfg.water_reflections,
                    );

                    let dist_norm = (hit_t / world).max(0.0);
                    let aerial = (1.0 - (-dist_norm * 0.34 * cfg.haze_density).exp()).clamp(0.0, 0.65);
                    let alt_norm = ((hit_p.1 - sea) / relief).clamp(0.0, 1.0);
                    let valley_fog = (1.0 - smoothstep(0.02, 0.42, alt_norm))
                        * (1.0 - (-dist_norm * 0.95 * cfg.valley_mist).exp())
                        * cfg.valley_mist
                        * 0.42;

                    let haze_col = match cfg.lighting {
                        LightingPreset::Alpenglow => Vec3(0.62, 0.30, 0.32),
                        LightingPreset::Overcast => Vec3(0.46, 0.49, 0.53),
                        LightingPreset::Noon => Vec3(0.40, 0.62, 0.86),
                        LightingPreset::GoldenHour => match theme {
                            BiomeTheme::Canyon => Vec3(0.56, 0.46, 0.39),
                            BiomeTheme::Highland => Vec3(0.32, 0.40, 0.50),
                            BiomeTheme::Volcanic => Vec3(0.28, 0.50, 0.68),
                            BiomeTheme::Alpine => Vec3(0.28, 0.42, 0.64),
                        },
                    };
                    let mist_col = haze_col.lerp(Vec3(0.72, 0.76, 0.84), 0.38);
                    col = col.lerp(mist_col, valley_fog.clamp(0.0, 0.48));
                    col = col.lerp(haze_col, aerial);
                    radiance = col;
                } else if hit_ocean_bg {
                    let t_sea = ((sea - cam_pos.1) / ray_dir.1).min(world * 12.0);
                    let dist_norm = (t_sea / world).max(0.0);
                    let view = ray_dir.mul(-1.0).norm();
                    let fresnel = 0.045 + 0.955 * (1.0 - view.1.clamp(0.0, 1.0)).powf(4.4);
                    let refl_sky = sky_radiance(
                        Vec3(ray_dir.0, (-ray_dir.1).max(0.05), ray_dir.2).norm(),
                        sun,
                        theme,
                        cfg.lighting,
                        cfg.cloud_coverage,
                    );
                    let deep_sea = Vec3(0.006, 0.042, 0.15).mul(0.32 + 0.95 * sun.1.max(0.25));
                    let half_v = sun.add(view).norm();
                    let spec = half_v.1.max(0.0).powf(240.0) * 2.2;
                    let ocean_col = deep_sea
                        .lerp(refl_sky, fresnel * 0.88)
                        .add(Vec3(2.10, 1.92, 1.56).mul(spec));
                    let aerial = (1.0 - (-dist_norm * 0.34 * cfg.haze_density).exp()).clamp(0.0, 0.94);
                    let haze_col = Vec3(0.28, 0.50, 0.68);
                    let hor_blend = smoothstep(2.2, 8.0, dist_norm);
                    let far_col = haze_col.lerp(
                        sky_radiance(
                            Vec3(ray_dir.0, 0.03, ray_dir.2).norm(),
                            sun,
                            theme,
                            cfg.lighting,
                            cfg.cloud_coverage,
                        ),
                        hor_blend,
                    );
                    radiance = ocean_col.lerp(far_col, aerial);
                }
                accum = accum.add(radiance);
            }

            let pix = aces_to_srgb(accum.mul(inv_spp), cfg.exposure);
            row[px * 3] = pix[0];
            row[px * 3 + 1] = pix[1];
            row[px * 3 + 2] = pix[2];
        }
    });

    rgb
}

/// Renders a true 3D volumetric SDF sphere-traced perspective view (`RGB8` buffer of
/// `cfg.width * cfg.height * 3`) capable of seeing open sky directly THROUGH carved natural
/// stone arches and casting deep 3D shadows & ambient occlusion UNDER overhanging sea cliffs
/// and inside caves — impossible in 2.5D heightfield raymarchers!
pub fn render_volumetric(
    hf: &HeightField,
    biomes: &BiomeMap,
    features: &[VolumetricFeature],
    cfg: AerialConfig,
) -> Vec<u8> {
    if features.is_empty() {
        return render_aerial(hf, biomes, cfg);
    }

    let sdf = VolumetricSdf::new(hf, features);
    let scene = RenderScene::build(hf, biomes);
    let sun = sun_direction(cfg.sun_elev_deg, cfg.sun_azimuth_deg);
    let world = hf.scale.world_size_m.max(1.0);
    let sea = hf.scale.sea_level_m;
    let relief = (sdf.max_y - scene.min_h.max(sea)).max(200.0);

    let cam_x = (cfg.cam_uv[0] - 0.5) * world;
    let cam_z = (cfg.cam_uv[1] - 0.5) * world;
    let (cam_ground, cam_water) = scene.sample_surface(cam_x, cam_z);
    let cam_y = if cfg.cam_alt_m > 0.0 {
        cfg.cam_alt_m
    } else {
        let base_elev = scene.min_h.max(sea) + relief * cfg.cam_relief_ratio;
        base_elev.max(cam_ground.max(cam_water) + 180.0)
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
    let max_t = world * 2.6;
    let half_w = world * 0.5;
    let theme = biomes.theme;

    let (mut sun_col, mut sky_fill, bounce_col) = match theme {
        BiomeTheme::Alpine => (
            Vec3(2.15, 1.82, 1.42),
            Vec3(0.18, 0.34, 0.68),
            Vec3(0.07, 0.09, 0.12),
        ),
        BiomeTheme::Canyon => (
            Vec3(2.25, 1.62, 1.02),
            Vec3(0.20, 0.31, 0.56),
            Vec3(0.28, 0.11, 0.045),
        ),
        BiomeTheme::Volcanic => (
            Vec3(2.10, 1.92, 1.56),
            Vec3(0.18, 0.40, 0.68),
            Vec3(0.06, 0.10, 0.08),
        ),
        BiomeTheme::Highland => (
            Vec3(1.95, 1.64, 1.24),
            Vec3(0.20, 0.30, 0.48),
            Vec3(0.07, 0.09, 0.06),
        ),
    };
    match cfg.lighting {
        LightingPreset::GoldenHour => {}
        LightingPreset::Noon => {
            sun_col = Vec3(2.45, 2.40, 2.32);
            sky_fill = Vec3(0.26, 0.48, 0.82);
        }
        LightingPreset::Alpenglow => {
            sun_col = Vec3(2.35, 1.02, 0.66);
            sky_fill = Vec3(0.24, 0.17, 0.42);
        }
        LightingPreset::Overcast => {
            sun_col = Vec3(0.75, 0.78, 0.84);
            sky_fill = Vec3(0.58, 0.62, 0.68);
        }
    }

    let haze_col = match cfg.lighting {
        LightingPreset::Alpenglow => Vec3(0.62, 0.30, 0.32),
        LightingPreset::Overcast => Vec3(0.46, 0.49, 0.53),
        LightingPreset::Noon => Vec3(0.40, 0.62, 0.86),
        LightingPreset::GoldenHour => match theme {
            BiomeTheme::Canyon => Vec3(0.56, 0.46, 0.39),
            BiomeTheme::Highland => Vec3(0.32, 0.40, 0.50),
            BiomeTheme::Volcanic => Vec3(0.28, 0.50, 0.68),
            BiomeTheme::Alpine => Vec3(0.28, 0.42, 0.64),
        },
    };

    let aa = cfg.aa_samples.clamp(1, 2);
    let sub_offsets: &[(f32, f32)] = if aa == 2 {
        &[(0.125, 0.375), (0.625, 0.125), (0.375, 0.875), (0.875, 0.625)]
    } else {
        &[(0.5, 0.5)]
    };
    let inv_spp = 1.0 / sub_offsets.len() as f32;

    let mut rgb = vec![0u8; cfg.width * cfg.height * 3];
    let sdf_ref = &sdf;
    let scene_ref = &scene;

    par_for_each_row_mut(&mut rgb, cfg.width * 3, |py, row| {
        for px in 0..cfg.width {
            let mut accum = Vec3(0.0, 0.0, 0.0);
            for &(ox, oy) in sub_offsets {
                let ndc_y = 1.0 - 2.0 * ((py as f32 + oy) / cfg.height as f32);
                let ndc_x = 2.0 * ((px as f32 + ox) / cfg.width as f32) - 1.0;
                let ray_dir = forward
                    .add(right.mul(ndc_x * aspect * tan_half_fov))
                    .add(up.mul(ndc_y * tan_half_fov))
                    .norm();

                let mut t_min = 0.0f32;
                let mut t_max = max_t;
                let mut hit_box = true;
                for (o, d, bmin, bmax) in [
                    (cam_pos.0, ray_dir.0, -half_w, half_w),
                    (cam_pos.2, ray_dir.2, -half_w, half_w),
                    (cam_pos.1, ray_dir.1, sdf_ref.min_y, sdf_ref.max_y),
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

                let mut radiance = sky_radiance(ray_dir, sun, theme, cfg.lighting, cfg.cloud_coverage);

                if hit_box
                    && let Some(hit_t) = sdf_ref.sphere_trace(
                        [cam_pos.0, cam_pos.1, cam_pos.2],
                        [ray_dir.0, ray_dir.1, ray_dir.2],
                        t_min.max(0.5),
                        t_max,
                    )
                {
                    let hit_p = cam_pos.add(ray_dir.mul(hit_t));
                    let n_arr = sdf_ref.normal(hit_p.0, hit_p.1, hit_p.2);
                    let nrm = Vec3(n_arr[0], n_arr[1], n_arr[2]);
                    let ao = sdf_ref.ambient_occlusion([hit_p.0, hit_p.1, hit_p.2], n_arr);
                    let shd_orig = [
                        hit_p.0 + n_arr[0] * 2.2,
                        hit_p.1 + n_arr[1] * 2.2,
                        hit_p.2 + n_arr[2] * 2.2,
                    ];
                    let shadow = sdf_ref.soft_shadow(shd_orig, [sun.0, sun.1, sun.2], world * 0.75);

                    // Triplanar geological strata & overhanging rock albedo
                    let strata = (hit_p.1 * 0.085
                        + (hit_p.0 * 0.008).sin() * 1.4
                        + (hit_p.2 * 0.008).cos() * 1.1)
                        .sin()
                        * 0.5
                        + 0.5;
                    let rock_col = match theme {
                        BiomeTheme::Canyon => Vec3(0.42, 0.14, 0.065)
                            .lerp(Vec3(0.56, 0.25, 0.11), strata)
                            .mul(0.85 + 0.25 * strata),
                        BiomeTheme::Alpine => Vec3(0.18, 0.19, 0.22).mul(0.80 + 0.35 * strata),
                        BiomeTheme::Volcanic => Vec3(0.10, 0.10, 0.11).mul(0.78 + 0.36 * strata),
                        BiomeTheme::Highland => Vec3(0.17, 0.18, 0.16).mul(0.80 + 0.32 * strata),
                    };

                    // Upward-facing terrain blends smoothly with biome surface shading; vertical walls &
                    // downward overhang/arch ceilings (`nrm.1 < 0.35`) reveal true 3D stratified rock!
                    let top_blend = smoothstep(0.45, 0.85, nrm.1);
                    let surface_albedo = if top_blend > 0.01 {
                        let base_col = scene_ref.shade_hit(
                            hit_p,
                            ray_dir,
                            sun,
                            theme,
                            cfg.lighting,
                            cfg.cloud_coverage,
                            false,
                        );
                        // Extract approximate diffuse reflectance for smooth transition
                        let ndotl = nrm.dot(sun).max(0.0);
                        let sky_hemi = (nrm.1 * 0.5 + 0.5).clamp(0.06, 1.0);
                        let rock_lit = rock_col.mul_v(
                            sun_col
                                .mul(ndotl * shadow)
                                .add(sky_fill.mul(sky_hemi * ao * 0.38))
                                .add(bounce_col.mul((1.0 - sky_hemi) * ao * 0.45)),
                        );
                        rock_lit.lerp(base_col.mul(0.65 + 0.35 * shadow * ao), top_blend)
                    } else {
                        let ndotl = nrm.dot(sun).max(0.0);
                        let sky_hemi = (nrm.1 * 0.5 + 0.5).clamp(0.05, 1.0);
                        rock_col.mul_v(
                            sun_col
                                .mul(ndotl * shadow)
                                .add(sky_fill.mul(sky_hemi * ao * 0.36))
                                .add(bounce_col.mul((1.0 - sky_hemi) * ao * 0.42)),
                        )
                    };

                    let dist_norm = (hit_t / world).max(0.0);
                    let aerial = (1.0 - (-dist_norm * 0.34 * cfg.haze_density).exp()).clamp(0.0, 0.65);
                    let alt_norm = ((hit_p.1 - sea) / relief).clamp(0.0, 1.0);
                    let valley_fog = (1.0 - smoothstep(0.02, 0.42, alt_norm))
                        * (1.0 - (-dist_norm * 0.95 * cfg.valley_mist).exp())
                        * cfg.valley_mist
                        * 0.42;
                    let mist_col = haze_col.lerp(Vec3(0.72, 0.76, 0.84), 0.38);
                    let mut col = surface_albedo.lerp(mist_col, valley_fog.clamp(0.0, 0.48));
                    col = col.lerp(haze_col, aerial);
                    radiance = col;
                }
                accum = accum.add(radiance);
            }

            let pix = aces_to_srgb(accum.mul(inv_spp), cfg.exposure);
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
            let lit = scene_ref.shade_hit(
                hit,
                ray_down,
                sun,
                theme,
                LightingPreset::GoldenHour,
                0.35,
                false,
            );
            let pix = aces_to_srgb(lit, 1.06);
            row[px * 3] = pix[0];
            row[px * 3 + 1] = pix[1];
            row[px * 3 + 2] = pix[2];
        }
    });
    rgb
}

/// Renders a 2×2 diagnostic quad-view (`width × height` RGB8).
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
        let cx = gx.min(hf.width - 1);
        let cy = gy.min(hf.height - 1);
        (cx, cy, cy * hf.width + cx)
    };

    for py in 0..h {
        for px in 0..w {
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
                1 => {
                    let w_norm = (hf.wear[idx] / (max_wear * 0.30 + 1e-4)).clamp(0.0, 1.0);
                    let d_norm = (hf.deposition[idx] / (max_dep * 0.30 + 1e-4)).clamp(0.0, 1.0);
                    let base = 0.20 * hillshade;
                    [
                        (base + w_norm * 0.85).clamp(0.0, 1.0),
                        (base + w_norm * 0.22 + d_norm * 0.48).clamp(0.0, 1.0),
                        (base + d_norm * 0.90).clamp(0.0, 1.0),
                    ]
                }
                2 => {
                    if z <= sea {
                        [0.04, 0.12, 0.28]
                    } else if hf.waterfall[idx] > 0.25 {
                        [1.0, 0.92, 0.15]
                    } else if hf.lake[idx] > 0.35 {
                        [0.08, 0.42, 0.92]
                    } else {
                        let f_norm = (hf.flow[idx].ln_1p() / flow_log_max).clamp(0.0, 1.0);
                        let river = smoothstep(0.38, 0.88, f_norm);
                        let bg = 0.14 * hillshade;
                        [
                            (bg + river * 0.55).clamp(0.0, 1.0),
                            (bg + river * 0.92).clamp(0.0, 1.0),
                            (bg + 0.06 + river * 0.98).clamp(0.0, 1.0),
                        ]
                    }
                }
                _ => {
                    if z <= sea || hf.lake[idx] > 0.35 {
                        [0.10, 0.22, 0.44]
                    } else {
                        let slope_deg = n[1].clamp(0.0, 1.0).acos().to_degrees();
                        let base = if slope_deg < 25.0 {
                            [0.18, 0.72, 0.30]
                        } else if slope_deg < 38.0 {
                            [0.92, 0.76, 0.16]
                        } else {
                            [0.88, 0.18, 0.46]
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

    #[test]
    fn water_reflection_waterfall_mist_and_rgss_ssaa_render_cleanly() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1600.0, BlendMode::Replace);
        // Carve a reflective lake basin and add a waterfall streak to exercise mist + reflection raymarch
        for y in 20..44 {
            for x in 20..44 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = 200.0;
                hf.lake[i] = 45.0;
            }
        }
        for y in 16..22 {
            let i = hf.idx(32, y);
            hf.waterfall[i] = 2.0;
        }
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Highland));
        let mut cfg_1x = AerialConfig::for_theme(BiomeTheme::Highland, 120, 68);
        cfg_1x.aa_samples = 1;
        cfg_1x.water_reflections = true;
        let img_1x = render_aerial(&hf, &bm, cfg_1x);

        let mut cfg_4x = cfg_1x;
        cfg_4x.aa_samples = 2;
        let img_4x = render_aerial(&hf, &bm, cfg_4x);
        assert_eq!(img_1x.len(), img_4x.len());

        let mean_diff: f32 = img_1x
            .iter()
            .zip(img_4x.iter())
            .map(|(&a, &b)| (a as f32 - b as f32).abs())
            .sum::<f32>()
            / img_1x.len() as f32;
        assert!(
            mean_diff > 0.05 && mean_diff < 25.0,
            "RGSS 4x should smoothly anti-alias without diverging: mean_diff={mean_diff}"
        );
    }

    #[test]
    fn pyramid_raymarch_matches_brute_force_with_zero_missed_ridges() {
        let mut hf = HeightField::new(128, 128, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.4, 2400.0, BlendMode::Replace);
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Alpine));
        let scene = RenderScene::build(&hf, &bm);
        let world = hf.scale.world_size_m;
        let cell = hf.cell_size_m();
        let half_w = world * 0.5;
        let cam_pos = Vec3(-half_w * 0.72, scene.max_h + 280.0, half_w * 0.72);
        let look = Vec3(0.0, scene.min_h + (scene.max_h - scene.min_h) * 0.35, 0.0);
        let forward = look.sub(cam_pos).norm();
        let right = forward.cross(Vec3(0.0, 1.0, 0.0)).norm();
        let up = right.cross(forward).norm();

        let mut leaps_verified = 0usize;
        let mut hit_count = 0usize;
        let mut exact_matches = 0usize;
        for py in 0..24 {
            for px in 0..32 {
                let nx = 2.0 * ((px as f32 + 0.5) / 32.0) - 1.0;
                let ny = 1.0 - 2.0 * ((py as f32 + 0.5) / 24.0);
                let dir = forward.add(right.mul(nx * 0.75)).add(up.mul(ny * 0.45)).norm();
                let t_max = world * 2.2;

                // 1) Mathematical invariant check: every pyramid leap interval [t, t + skip]
                //    must remain strictly above the true terrain surface at all 16 sub-samples!
                let mut t = cell * 0.5;
                while t <= t_max {
                    let p = cam_pos.add(dir.mul(t));
                    if let Some(skip) = scene.pyramid_safe_step(p, dir) {
                        for k in 1..=16 {
                            let st = t + skip * (k as f32 / 16.0);
                            let sp = cam_pos.add(dir.mul(st));
                            let (hs, hw) = scene.sample_surface(sp.0, sp.2);
                            assert!(
                                sp.1 > hs.max(hw),
                                "pyramid leap penetrated surface at ({px},{py}) t={st:.1}: y={:.2} <= surf={:.2}",
                                sp.1,
                                hs.max(hw)
                            );
                        }
                        leaps_verified += 1;
                        t += skip;
                        continue;
                    }
                    let (hs, hw) = scene.sample_surface(p.0, p.2);
                    if p.1 <= hs.max(hw) {
                        break;
                    }
                    let clearance = p.1 - hs.max(hw);
                    t += (clearance * 0.25).clamp(cell * 0.35, cell * 2.2 + t * 0.008);
                }

                // 2) Full raymarch comparison against brute-force reference
                let t_ref = march_primary_ray(&scene, cam_pos, dir, cell * 0.5, t_max, cell, false);
                let t_acc = march_primary_ray(&scene, cam_pos, dir, cell * 0.5, t_max, cell, true);
                assert_eq!(t_ref > 0.0, t_acc > 0.0, "hit/miss mismatch at ({px},{py})");
                if t_ref > 0.0 {
                    hit_count += 1;
                    if (t_acc - t_ref).abs() / t_ref.max(1.0) < 0.015 {
                        exact_matches += 1;
                    }
                }
            }
        }
        assert!(leaps_verified > 1000, "pyramid barely activated: leaps={leaps_verified}");
        assert!(hit_count > 300);
        let match_ratio = exact_matches as f32 / hit_count as f32;
        assert!(
            match_ratio > 0.995,
            "too many grazing mismatches: {exact_matches}/{hit_count} ({match_ratio:.4})"
        );
    }

    #[test]
    fn lighting_presets_produce_distinct_color_temperature_and_luminance_without_nans() {
        use crate::biome::{BiomeConfig, compute_biomes};
        use crate::field::WorldScale;
        use crate::tectonics::{BlendMode, apply_ridged};

        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 2000.0, BlendMode::Replace);
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Alpine));

        let stats = |preset: LightingPreset| -> (f64, f64, f64) {
            let mut cfg = AerialConfig::for_theme(BiomeTheme::Alpine, 96, 54);
            cfg.apply_lighting_preset(preset);
            let rgb = render_aerial(&hf, &bm, cfg);
            assert_eq!(rgb.len(), 96 * 54 * 3);
            let mut sum_r = 0.0f64;
            let mut sum_g = 0.0f64;
            let mut sum_b = 0.0f64;
            let mut lum = 0.0f64;
            for px in rgb.chunks_exact(3) {
                let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
                sum_r += r;
                sum_g += g;
                sum_b += b;
                lum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            }
            let n = (96 * 54) as f64;
            (lum / n, sum_r / sum_b.max(1.0), (sum_r + sum_g + sum_b) / (3.0 * n))
        };

        let (lum_gold, rb_gold, _) = stats(LightingPreset::GoldenHour);
        let (lum_noon, rb_noon, _) = stats(LightingPreset::Noon);
        let (lum_alp, rb_alp, _) = stats(LightingPreset::Alpenglow);
        let (lum_ovc, rb_ovc, _) = stats(LightingPreset::Overcast);

        // Noon is brighter than dramatic low-angle twilight Alpenglow
        assert!(
            lum_noon > lum_alp + 5.0,
            "expected Noon ({lum_noon:.1}) brighter than Alpenglow ({lum_alp:.1})"
        );
        // Alpenglow has significantly warmer R/B color temperature than Noon and Overcast
        assert!(
            rb_alp > rb_noon + 0.12 && rb_alp > rb_ovc + 0.12,
            "expected Alpenglow warmer R/B ({rb_alp:.3}) than Noon ({rb_noon:.3}) and Overcast ({rb_ovc:.3})"
        );
        // All 4 presets produce distinct renderings
        assert!((lum_gold - lum_noon).abs() > 2.0 || (rb_gold - rb_noon).abs() > 0.05);
        assert!(lum_ovc > 20.0 && lum_gold > 20.0);
    }

    #[test]
    fn volumetric_renderer_sees_sky_through_carved_arch_and_rock_above_and_below() {
        use crate::biome::{BiomeConfig, compute_biomes};
        use crate::field::WorldScale;
        use crate::volumetric::{ArchConfig, VolumetricFeature};

        let mut hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 1024.0,
                max_elevation_m: 600.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for v in &mut hf.bedrock {
            *v = 120.0;
        }
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Canyon));
        let features = [VolumetricFeature::Arch(ArchConfig {
            cx: 0.50,
            cz: 0.50,
            azimuth_deg: 0.0,
            span_m: 180.0,
            height_m: 130.0,
            length_m: 140.0,
            roof_thickness_m: 60.0,
            base_elev_m: Some(120.0),
            build_bridge: true,
            roughness: 0.05,
            seed: 17,
        })];

        // Place camera facing horizontally straight through the arch opening along +X!
        let mut cfg = AerialConfig::for_theme(BiomeTheme::Canyon, 96, 64);
        cfg.cam_uv = [0.18, 0.50];
        cfg.cam_alt_m = 185.0;
        cfg.look_uv = [0.50, 0.50];
        cfg.look_alt_bias_m = 65.0; // look at y = 185 right through arch center
        cfg.fov_deg = 52.0;
        cfg.apply_lighting_preset(LightingPreset::Noon);

        let rgb = render_volumetric(&hf, &bm, &features, cfg);
        assert_eq!(rgb.len(), 96 * 64 * 3);

        // Center pixel looks through the open arch -> blue noon sky (B > R)!
        let center_idx = (32 * 96 + 48) * 3;
        let (cr, _cg, cb) = (rgb[center_idx], rgb[center_idx + 1], rgb[center_idx + 2]);
        assert!(
            cb > cr + 15,
            "center ray through sandstone arch must see blue sky (got RGB={cr},{_cg},{cb})"
        );

        // Upper-center row hits the warm sandstone lintel bridge above the opening (R > B)!
        let roof_idx = (17 * 96 + 48) * 3;
        let (rr, _rg, rb) = (rgb[roof_idx], rgb[roof_idx + 1], rgb[roof_idx + 2]);
        assert!(
            rr > rb + 10,
            "ray aimed above arch opening must hit warm sandstone lintel (got RGB={rr},{_rg},{rb})"
        );

        // Lower-center row hits the solid canyon floor below the opening (R > B)!
        let floor_idx = (54 * 96 + 48) * 3;
        let (fr, _fg, fb) = (rgb[floor_idx], rgb[floor_idx + 1], rgb[floor_idx + 2]);
        assert!(
            fr > fb + 10,
            "ray aimed below arch opening must hit warm terrain floor (got RGB={fr},{_fg},{fb})"
        );
    }
}
