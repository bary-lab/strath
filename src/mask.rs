//! First-class Named Mask Graph (Gaea 2 / Houdini HeightField workflow):
//! - Procedural selectors: height, slope, curvature, flow, cavity
//! - Mask algebra: multiply, add, subtract, min, max, invert, separable blur
//! - Mask-driven rock hardness painting & selective terrain/erosion/scatter modulation

use crate::field::HeightField;
use crate::hydrology::compute_watersheds;
use crate::parallel::par_for_each_row_mut;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// Normalized `[0.0, 1.0]` single-channel mask matching a `HeightField`'s dimensions.
#[derive(Debug, Clone)]
pub struct MaskField {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

impl MaskField {
    pub fn filled(width: usize, height: usize, value: f32) -> Self {
        Self {
            width,
            height,
            values: vec![value.clamp(0.0, 1.0); width * height],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn range(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &self.values {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        if !lo.is_finite() {
            (0.0, 0.0)
        } else {
            (lo, hi)
        }
    }

    pub fn mean(&self) -> f32 {
        if self.values.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.values.iter().map(|&v| v as f64).sum();
        (sum / self.values.len() as f64) as f32
    }
}

/// Deterministic sorted named mask register stored alongside a `TerrainPackage`.
#[derive(Debug, Clone, Default)]
pub struct MaskRegister {
    pub masks: Vec<(String, MaskField)>,
}

impl MaskRegister {
    pub fn new() -> Self {
        Self { masks: Vec::new() }
    }

    pub fn insert(&mut self, name: impl Into<String>, mask: MaskField) {
        self.insert_str(name.into(), mask);
    }

    #[inline(never)]
    fn insert_str(&mut self, name: String, mask: MaskField) {
        match self.masks.binary_search_by(|(k, _)| k.as_str().cmp(name.as_str())) {
            Ok(idx) => self.masks[idx].1 = mask,
            Err(idx) => self.masks.insert(idx, (name, mask)),
        }
    }

    #[inline(never)]
    pub fn get(&self, name: &str) -> Option<&MaskField> {
        self.masks
            .binary_search_by(|(k, _)| k.as_str().cmp(name))
            .ok()
            .map(|idx| &self.masks[idx].1)
    }

    pub fn len(&self) -> usize {
        self.masks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.masks.is_empty()
    }

    pub fn names(&self) -> Vec<&str> {
        self.masks.iter().map(|(k, _)| k.as_str()).collect()
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn bandpass(val: f32, lo: f32, hi: f32, falloff: f32) -> f32 {
    let f = falloff.max(0.0);
    let up = if f > 1e-6 {
        smoothstep(lo - f, lo, val)
    } else if val >= lo {
        1.0
    } else {
        0.0
    };
    let dn = if f > 1e-6 {
        1.0 - smoothstep(hi, hi + f, val)
    } else if val <= hi {
        1.0
    } else {
        0.0
    };
    (up * dn).clamp(0.0, 1.0)
}

/// Selects elevations inside `[min_m, max_m]` with smooth Hermite falloff `falloff_m`.
pub fn mask_height(hf: &HeightField, min_m: f32, max_m: f32, falloff_m: f32) -> MaskField {
    let w = hf.width;
    let h = hf.height;
    let lo = min_m.min(max_m);
    let hi = min_m.max(max_m);
    let mut values = vec![0.0f32; w * h];
    let bed = &hf.bedrock;
    let sed = &hf.sediment;
    par_for_each_row_mut(&mut values, w, |y, row| {
        let base = y * w;
        for (x, dst) in row.iter_mut().enumerate() {
            let z = bed[base + x] + sed[base + x];
            *dst = bandpass(z, lo, hi, falloff_m);
        }
    });
    MaskField {
        width: w,
        height: h,
        values,
    }
}

/// Selects surface slopes inside `[min_deg, max_deg]` degrees with smooth Hermite falloff.
pub fn mask_slope(hf: &HeightField, min_deg: f32, max_deg: f32, falloff_deg: f32) -> MaskField {
    let w = hf.width;
    let h = hf.height;
    let lo = min_deg.min(max_deg).clamp(0.0, 90.0);
    let hi = min_deg.max(max_deg).clamp(0.0, 90.0);
    let mut values = vec![0.0f32; w * h];
    par_for_each_row_mut(&mut values, w, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let deg = hf.slope_rad(x, y).to_degrees();
            *dst = bandpass(deg, lo, hi, falloff_deg);
        }
    });
    MaskField {
        width: w,
        height: h,
        values,
    }
}

/// Curvature selector mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurvatureMode {
    Convex,
    Concave,
    Both,
}

impl CurvatureMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "convex" | "ridge" | "peak" => Some(Self::Convex),
            "concave" | "valley" | "crevice" => Some(Self::Concave),
            "both" | "abs" | "all" => Some(Self::Both),
            _ => None,
        }
    }
}

/// Selects surface curvature (convex ridges, concave gullies, or both) via metric Laplacian.
pub fn mask_curvature(hf: &HeightField, mode: CurvatureMode, strength: f32) -> MaskField {
    let w = hf.width;
    let h = hf.height;
    let cell_m = hf.cell_size_m().max(0.25);
    let str_c = strength.max(0.05);
    let heights = hf.combined_heights();
    let tileable = hf.scale.tileable;
    let mut values = vec![0.0f32; w * h];
    let h_ref = &heights;

    par_for_each_row_mut(&mut values, w, |y, row| {
        let ym = if tileable {
            (y + h - 1) % h
        } else {
            y.saturating_sub(1)
        };
        let yp = if tileable {
            (y + 1) % h
        } else {
            (y + 1).min(h - 1)
        };
        for (x, dst) in row.iter_mut().enumerate() {
            let xm = if tileable {
                (x + w - 1) % w
            } else {
                x.saturating_sub(1)
            };
            let xp = if tileable {
                (x + 1) % w
            } else {
                (x + 1).min(w - 1)
            };
            let hc = h_ref[y * w + x];
            let avg = 0.25
                * (h_ref[y * w + xm]
                    + h_ref[y * w + xp]
                    + h_ref[ym * w + x]
                    + h_ref[yp * w + x]);
            // Positive for convex peaks/ridges, negative for concave gullies/valleys
            let curv = (hc - avg) / cell_m;
            let raw = match mode {
                CurvatureMode::Convex => curv.max(0.0),
                CurvatureMode::Concave => (-curv).max(0.0),
                CurvatureMode::Both => curv.abs(),
            };
            *dst = (raw * str_c * 6.0).tanh().clamp(0.0, 1.0);
        }
    });

    MaskField {
        width: w,
        height: h,
        values,
    }
}

/// Selects hydrological flow & carved gully channels above `threshold`.
/// Uses `hf.flow` when hydrology has run, gracefully falling back to erosion `wear` + `water`.
pub fn mask_flow(hf: &HeightField, threshold: f32, falloff: f32) -> MaskField {
    let w = hf.width;
    let h = hf.height;
    let has_flow = hf.flow.iter().any(|&v| v > 1.5);
    let thresh = threshold.max(1e-4);
    let f = falloff.max(thresh * 0.5);
    let mut values = vec![0.0f32; w * h];

    if has_flow {
        let log_lo = (thresh - f).max(0.0).ln_1p();
        let log_hi = (thresh + f).ln_1p().max(log_lo + 1e-4);
        for (dst, &fl) in values.iter_mut().zip(hf.flow.iter()) {
            *dst = smoothstep(log_lo, log_hi, fl.max(0.0).ln_1p());
        }
    } else {
        for (i, dst) in values.iter_mut().enumerate().take(hf.len()) {
            let sig = hf.wear[i] + hf.water[i] * 25.0;
            *dst = smoothstep((thresh - f).max(0.0), thresh + f, sig);
        }
    }

    MaskField {
        width: w,
        height: h,
        values,
    }
}

/// Fast separable box blur over a 2D `f32` slice (clamped boundaries).
fn separable_box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w < 2 || h < 2 {
        return src.to_vec();
    }
    let r = radius.min(w.min(h) / 2).max(1);
    let mut horiz = vec![0.0f32; w * h];

    // Horizontal pass with sliding prefix accumulator
    par_for_each_row_mut(&mut horiz, w, |y, row| {
        let base = y * w;
        let mut acc = 0.0f64;
        for k in -(r as isize)..=(r as isize) {
            let sx = k.clamp(0, (w - 1) as isize) as usize;
            acc += src[base + sx] as f64;
        }
        let inv = 1.0 / (2 * r + 1) as f64;
        row[0] = (acc * inv) as f32;
        for (x, dst) in row.iter_mut().enumerate().take(w).skip(1) {
            let add_x = (x + r).min(w - 1);
            let sub_x = x.saturating_sub(r + 1);
            acc += src[base + add_x] as f64 - src[base + sub_x] as f64;
            *dst = (acc * inv) as f32;
        }
    });

    // Vertical pass
    let mut out = vec![0.0f32; w * h];
    let inv = 1.0 / (2 * r + 1) as f64;
    for x in 0..w {
        let mut acc = 0.0f64;
        for k in -(r as isize)..=(r as isize) {
            let sy = k.clamp(0, (h - 1) as isize) as usize;
            acc += horiz[sy * w + x] as f64;
        }
        out[x] = (acc * inv) as f32;
        for y in 1..h {
            let add_y = (y + r).min(h - 1);
            let sub_y = y.saturating_sub(r + 1);
            acc += horiz[add_y * w + x] as f64 - horiz[sub_y * w + x] as f64;
            out[y * w + x] = (acc * inv) as f32;
        }
    }
    out
}

/// Multi-scale recessed cavity / crevice mask (highlights sheltered bowls, gullies, and cliff bases).
pub fn mask_cavity(hf: &HeightField, radius: usize, strength: f32) -> MaskField {
    let w = hf.width;
    let h = hf.height;
    let heights = hf.combined_heights();
    let rad = radius.clamp(1, 64);
    let smooth = separable_box_blur(&heights, w, h, rad);
    let scale = (hf.cell_size_m() * rad as f32).max(1.0);
    let gain = strength.max(0.1) * 3.5;

    let mut values = vec![0.0f32; w * h];
    for ((dst, &sm), &hc) in values.iter_mut().zip(smooth.iter()).zip(heights.iter()) {
        let recess = (sm - hc).max(0.0) / scale;
        *dst = (recess * gain).tanh().clamp(0.0, 1.0);
    }

    MaskField {
        width: w,
        height: h,
        values,
    }
}

/// Mask combination operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskCombineOp {
    Mul,
    Add,
    Sub,
    Min,
    Max,
    Invert,
}

impl MaskCombineOp {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mul" | "multiply" | "and" => Some(Self::Mul),
            "add" | "sum" => Some(Self::Add),
            "sub" | "subtract" | "diff" => Some(Self::Sub),
            "min" => Some(Self::Min),
            "max" | "or" => Some(Self::Max),
            "invert" | "inv" | "not" => Some(Self::Invert),
            _ => None,
        }
    }
}

/// Combines one or two masks using algebraic operations (`mul|add|sub|min|max|invert`).
pub fn mask_combine(
    a: &MaskField,
    b: Option<&MaskField>,
    op: MaskCombineOp,
) -> Result<MaskField, String> {
    if op == MaskCombineOp::Invert {
        let values = a
            .values
            .iter()
            .map(|&v| (1.0 - v).clamp(0.0, 1.0))
            .collect();
        return Ok(MaskField {
            width: a.width,
            height: a.height,
            values,
        });
    }
    let Some(b) = b else {
        return Err(format!("mask_combine op `{op:?}` requires second mask `b`"));
    };
    if a.width != b.width || a.height != b.height {
        return Err(format!(
            "mask dimension mismatch: {}x{} vs {}x{}",
            a.width, a.height, b.width, b.height
        ));
    }
    let values = a
        .values
        .iter()
        .zip(b.values.iter())
        .map(|(&va, &vb)| match op {
            MaskCombineOp::Mul => (va * vb).clamp(0.0, 1.0),
            MaskCombineOp::Add => (va + vb).clamp(0.0, 1.0),
            MaskCombineOp::Sub => (va - vb).clamp(0.0, 1.0),
            MaskCombineOp::Min => va.min(vb).clamp(0.0, 1.0),
            MaskCombineOp::Max => va.max(vb).clamp(0.0, 1.0),
            MaskCombineOp::Invert => unreachable!(),
        })
        .collect();
    Ok(MaskField {
        width: a.width,
        height: a.height,
        values,
    })
}

/// Smooths a mask using a 2-pass separable box filter (fast Gaussian approximation).
pub fn mask_blur(src: &MaskField, radius: usize) -> MaskField {
    if radius == 0 {
        return src.clone();
    }
    let p1 = separable_box_blur(&src.values, src.width, src.height, radius);
    let mut p2 = separable_box_blur(&p1, src.width, src.height, radius);
    for v in &mut p2 {
        *v = v.clamp(0.0, 1.0);
    }
    MaskField {
        width: src.width,
        height: src.height,
        values: p2,
    }
}

/// Paints spatially varying rock resistance (`hf.hardness`) driven by a mask into `[min_h, max_h]`.
pub fn apply_hardness_mask(hf: &mut HeightField, mask: &MaskField, min_h: f32, max_h: f32) {
    let lo = min_h.clamp(0.05, 0.98);
    let hi = max_h.clamp(0.05, 0.98);
    for (dst, &m) in hf.hardness.iter_mut().zip(mask.values.iter()) {
        *dst = (lo + (hi - lo) * m.clamp(0.0, 1.0)).clamp(0.05, 0.98);
    }
}

/// Solar season preset determining Earth's axial declination angle $\delta$ for clear-sky insolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolarSeason {
    /// Summer solstice ($\delta = +23.44^\circ$).
    Summer,
    /// Spring/Autumn equinox ($\delta = 0.0^\circ$).
    Equinox,
    /// Winter solstice ($\delta = -23.44^\circ$).
    Winter,
}

impl SolarSeason {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "summer" | "june" | "solstice_summer" => Some(Self::Summer),
            "equinox" | "spring" | "autumn" | "fall" => Some(Self::Equinox),
            "winter" | "december" | "solstice_winter" => Some(Self::Winter),
            _ => None,
        }
    }

    pub fn declination_deg(self) -> f32 {
        match self {
            Self::Summer => 23.44,
            Self::Equinox => 0.0,
            Self::Winter => -23.44,
        }
    }
}

/// Configuration for the clear-sky horizon-occluded daily solar irradiance integrator (`mask_insolation`).
#[derive(Debug, Clone, Copy)]
pub struct InsolationConfig {
    /// Geographic latitude in degrees (`+45` = Northern Hemisphere, `-45` = Southern Hemisphere).
    pub latitude_deg: f32,
    /// Solar declination in degrees in `[-23.44, +23.44]` (default `0.0` equinox).
    pub declination_deg: f32,
    /// Number of sunrise-to-sunset solar trajectory samples (default `13`, clamped `3..=49`).
    pub samples: usize,
}

impl Default for InsolationConfig {
    fn default() -> Self {
        Self {
            latitude_deg: 45.0,
            declination_deg: 0.0,
            samples: 13,
        }
    }
}

impl InsolationConfig {
    pub fn from_latitude(latitude_deg: f32) -> Self {
        Self {
            latitude_deg,
            ..Self::default()
        }
    }
}

/// Multi-azimuth clear-sky daily solar irradiance ($\text{kWh/m}^2/\text{day}$) & Sky-View Factor field.
#[derive(Debug, Clone)]
pub struct InsolationField {
    pub width: usize,
    pub height: usize,
    /// Normalized `[0.0, 1.0]` daily integrated solar insolation (direct self-shadowed + diffuse sky).
    pub insolation: Vec<f32>,
    /// Physical clear-sky daily solar irradiance in $\text{kWh/m}^2/\text{day}$ per cell.
    pub daily_kwh: Vec<f32>,
    /// Normalized `[0.0, 1.0]` hemispherical sky-view factor (`1.0` = open ridge, `0.0` = deep cleft).
    pub sky_view: Vec<f32>,
    /// Spatial mean daily solar irradiance ($\text{kWh/m}^2/\text{day}$).
    pub mean_kwh: f32,
    /// Spatial maximum daily solar irradiance ($\text{kWh/m}^2/\text{day}$).
    pub max_kwh: f32,
    /// Percentage of cells experiencing terrain horizon self-shadowing (`> 10%` of sunlit hours occluded).
    pub shadowed_pct: f32,
}

/// Computes clear-sky daily solar irradiance ($\text{kWh/m}^2/\text{day}$) with sunrise-to-sunset
/// ray-marched terrain horizon self-shadowing plus an 8-azimuth hemispherical Sky-View Factor (SVF).
pub fn compute_insolation_with_config(hf: &HeightField, cfg: InsolationConfig) -> InsolationField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return InsolationField {
            width: w,
            height: h,
            insolation: vec![0.0; n],
            daily_kwh: vec![0.0; n],
            sky_view: vec![1.0; n],
            mean_kwh: 0.0,
            max_kwh: 0.0,
            shadowed_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let heights = hf.combined_heights();
    let tileable = hf.scale.tileable;

    let lat = cfg.latitude_deg.clamp(-85.0, 85.0).to_radians();
    let dec = cfg.declination_deg.clamp(-23.44, 23.44).to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_dec, cos_dec) = dec.sin_cos();

    // Sunrise/sunset hour angle H0: cos(H0) = -tan(lat)*tan(dec)
    let cos_h0 = -(lat.tan() * dec.tan());
    let (h0, day_hours) = if cos_h0 >= 1.0 {
        (0.0f32, 0.0f32)
    } else if cos_h0 <= -1.0 {
        (std::f32::consts::PI, 24.0f32)
    } else {
        let a = cos_h0.acos();
        (a, 24.0 * a / std::f32::consts::PI)
    };

    let sample_count = cfg.samples.clamp(3, 49);
    const SOLAR_CONST_KW: f32 = 1.361; // 1361 W/m^2 extraterrestrial solar constant
    let mut solar_samples: Vec<([f32; 3], f32, f32)> = Vec::with_capacity(sample_count);
    let mut max_possible_kwh = 0.0f32;

    if day_hours > 1e-3 {
        let dt_h = day_hours / sample_count as f32;
        for s in 0..sample_count {
            let frac = (s as f32 + 0.5) / sample_count as f32;
            let ha = -h0 + 2.0 * h0 * frac;
            let (sin_h, cos_h) = ha.sin_cos();
            // Coordinate convention: +X = East, +Y = Up, +Z = South (-Z = North)
            let sx = -cos_dec * sin_h;
            let sy = sin_lat * sin_dec + cos_lat * cos_dec * cos_h;
            let sz = sin_lat * cos_dec * cos_h - cos_lat * sin_dec;
            if sy <= 0.025 {
                continue;
            }
            let alt_deg = sy.clamp(-1.0, 1.0).asin().to_degrees();
            // Kasten-Young (1989) air mass + Meinel clear-sky transmittance
            let air_mass = 1.0 / (sy + 0.15 * (alt_deg + 3.885).max(0.5).powf(-1.253));
            let trans = 0.7f32.powf(air_mass.clamp(1.0, 38.0).powf(0.678));
            let dir_kwh = SOLAR_CONST_KW * trans * dt_h;
            let diff_kwh = 0.12 * SOLAR_CONST_KW * sy * trans * dt_h;
            max_possible_kwh += dir_kwh + diff_kwh;
            solar_samples.push(([sx, sy, sz], dir_kwh, diff_kwh));
        }
    }
    let norm_scale = max_possible_kwh.max(1e-4);

    // 8 compass azimuths for hemispherical Sky-View Factor
    const COMPASS: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [0.707_106_77, 0.707_106_77],
        [0.0, 1.0],
        [-0.707_106_77, 0.707_106_77],
        [-1.0, 0.0],
        [-0.707_106_77, -0.707_106_77],
        [0.0, -1.0],
        [0.707_106_77, -0.707_106_77],
    ];

    let max_march = ((w.max(h) as f32) * 0.45).clamp(12.0, 180.0);
    let svf_steps: [f32; 8] = [1.0, 2.5, 5.0, 10.0, 20.0, 38.0, 68.0, 120.0];

    // Dense near-field + progressive far-field horizon ray-march steps (catches narrow canyons accurately)
    let mut shd_steps = Vec::with_capacity(48);
    let mut sc = 1.0f32;
    while sc <= max_march {
        shd_steps.push(sc);
        sc += if sc < 16.0 {
            1.0
        } else if sc < 48.0 {
            2.0
        } else {
            4.0
        };
    }

    let sample_h = |fx: f32, fy: f32| -> Option<f32> {
        let (x0, x1, tx) = if tileable {
            let wf = w as f32;
            let wx = fx.rem_euclid(wf);
            let ix = (wx.floor() as usize) % w;
            (ix, (ix + 1) % w, wx - wx.floor())
        } else {
            if fx < 0.0 || fx > (w - 1) as f32 {
                return None;
            }
            let ix = (fx.floor() as usize).min(w - 1);
            (ix, (ix + 1).min(w - 1), fx - ix as f32)
        };
        let (y0, y1, ty) = if tileable {
            let hf_f = h as f32;
            let wy = fy.rem_euclid(hf_f);
            let iy = (wy.floor() as usize) % h;
            (iy, (iy + 1) % h, wy - wy.floor())
        } else {
            if fy < 0.0 || fy > (h - 1) as f32 {
                return None;
            }
            let iy = (fy.floor() as usize).min(h - 1);
            (iy, (iy + 1).min(h - 1), fy - iy as f32)
        };
        let h00 = heights[y0 * w + x0];
        let h10 = heights[y0 * w + x1];
        let h01 = heights[y1 * w + x0];
        let h11 = heights[y1 * w + x1];
        Some(
            h00 * (1.0 - tx) * (1.0 - ty)
                + h10 * tx * (1.0 - ty)
                + h01 * (1.0 - tx) * ty
                + h11 * tx * ty,
        )
    };

    // Pack [norm_insolation, daily_kwh, svf, horizon_shadow_frac] per cell
    let mut quads = vec![[0.0f32; 4]; n];
    let solar_ref = &solar_samples;
    let steps_ref = &shd_steps;

    par_for_each_row_mut(&mut quads, w, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let h0 = heights[y * w + x];
            let nrm = hf.normal_at(x, y);

            // 1. Hemispherical Sky-View Factor across 8 compass azimuths
            let mut svf_sum = 0.0f32;
            for &[dx, dz] in &COMPASS {
                let mut max_tan = 0.0f32;
                for &dist_c in &svf_steps {
                    if dist_c > max_march {
                        break;
                    }
                    let Some(hs) = sample_h(x as f32 + dx * dist_c, y as f32 + dz * dist_c) else {
                        break;
                    };
                    let tan_el = (hs - h0) / (dist_c * cell_m);
                    if tan_el > max_tan {
                        max_tan = tan_el;
                    }
                }
                svf_sum += 1.0 / (1.0 + max_tan * max_tan);
            }
            let svf = (svf_sum * 0.125).clamp(0.0, 1.0);

            // 2. Sunrise-to-sunset clear-sky irradiance integration with horizon self-shadowing
            let mut kwh = 0.0f32;
            let mut lit_samples = 0u32;
            let mut occluded_samples = 0u32;

            for &(sdir, dir_kwh, diff_kwh) in solar_ref {
                kwh += diff_kwh * svf;
                let ndotl = (nrm[0] * sdir[0] + nrm[1] * sdir[1] + nrm[2] * sdir[2]).max(0.0);
                if ndotl <= 1e-4 {
                    continue;
                }
                lit_samples += 1;
                let horiz = (sdir[0] * sdir[0] + sdir[2] * sdir[2]).sqrt();
                let mut vis = 1.0f32;
                if horiz > 1e-4 {
                    let step_dx = sdir[0] / horiz;
                    let step_dz = sdir[2] / horiz;
                    let ray_slope = sdir[1] / horiz;
                    for &dist_c in steps_ref {
                        let Some(hs) =
                            sample_h(x as f32 + step_dx * dist_c, y as f32 + step_dz * dist_c)
                        else {
                            break;
                        };
                        let dist_m = dist_c * cell_m;
                        let ray_y = h0 + ray_slope * dist_m;
                        if hs > ray_y + 1e-3 {
                            vis = 0.0;
                            break;
                        }
                    }
                }
                if vis < 0.5 {
                    occluded_samples += 1;
                }
                kwh += dir_kwh * ndotl * vis;
            }

            let shadow_frac = if lit_samples > 0 {
                occluded_samples as f32 / lit_samples as f32
            } else {
                0.0
            };
            let norm = (kwh / norm_scale).clamp(0.0, 1.0);
            *dst = [norm, kwh, svf, shadow_frac];
        }
    });

    let mut insolation = Vec::with_capacity(n);
    let mut daily_kwh = Vec::with_capacity(n);
    let mut sky_view = Vec::with_capacity(n);
    let mut kwh_sum = 0.0f64;
    let mut max_kwh = 0.0f32;
    let mut shadowed_cells = 0usize;

    for [ins, kwh, svf, sh_frac] in quads {
        insolation.push(ins);
        daily_kwh.push(kwh);
        sky_view.push(svf);
        kwh_sum += kwh as f64;
        if kwh > max_kwh {
            max_kwh = kwh;
        }
        if sh_frac > 0.10 {
            shadowed_cells += 1;
        }
    }

    let mean_kwh = (kwh_sum / n.max(1) as f64) as f32;
    let shadowed_pct = (shadowed_cells as f32 * 100.0) / n.max(1) as f32;

    InsolationField {
        width: w,
        height: h,
        insolation,
        daily_kwh,
        sky_view,
        mean_kwh,
        max_kwh,
        shadowed_pct,
    }
}

/// Computes multi-azimuth physical solar insolation at equinox for `latitude_deg`
/// alongside an 8-azimuth hemispherical Sky-View Factor (SVF).
pub fn compute_insolation(hf: &HeightField, latitude_deg: f32) -> InsolationField {
    compute_insolation_with_config(hf, InsolationConfig::from_latitude(latitude_deg))
}

/// Procedural selector generating a normalized `[0.0, 1.0]` physical solar insolation mask
/// plus full clear-sky $\text{kWh/m}^2/\text{day}$ irradiance statistics.
pub fn mask_insolation_with_config(
    hf: &HeightField,
    cfg: InsolationConfig,
) -> (MaskField, InsolationField) {
    let field = compute_insolation_with_config(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.insolation.clone(),
    };
    (mask, field)
}

/// Procedural selector generating a normalized `[0.0, 1.0]` physical solar insolation mask
/// at `latitude_deg` (`+45` = Northern Hemisphere where south-facing slopes are sun-baked).
pub fn mask_insolation(hf: &HeightField, latitude_deg: f32) -> MaskField {
    mask_insolation_with_config(hf, InsolationConfig::from_latitude(latitude_deg)).0
}

/// Procedural selector encoding the top `top_k` hydrological drainage basins (watersheds)
/// into distinct normalized `[0.0, 1.0]` levels (`0.0` = outside top-K, `rank / K` for top-K).
pub fn mask_watershed(hf: &HeightField, top_k: usize) -> MaskField {
    let ws = compute_watersheds(hf, top_k.max(1));
    let denom = ws.basins.len().max(1) as f32;
    let values = ws
        .basin_ids
        .iter()
        .map(|&id| {
            if id == 0 {
                0.0
            } else {
                (id as f32 / denom).clamp(0.0, 1.0)
            }
        })
        .collect();
    MaskField {
        width: ws.width,
        height: ws.height,
        values,
    }
}

/// Configuration for mass-conserving physical snow avalanche & wind-drift redistribution.
#[derive(Debug, Clone, Copy)]
pub struct SnowDriftConfig {
    /// Minimum elevation (m) above which snow accumulates.
    pub snowline_m: f32,
    /// Critical avalanche repose angle (degrees); steeper slopes shed snow into sheltered hollows.
    pub max_slope_deg: f32,
    /// Prevailing wind direction azimuth (degrees; `0` = blowing toward +X, `90` = toward +Z).
    pub wind_azimuth_deg: f32,
    /// Number of synchronous avalanche & wind-drift redistribution iterations.
    pub iterations: u32,
    /// Wind-drift leeward bias strength in `[0.0, 2.0]`.
    pub drift_strength: f32,
}

impl Default for SnowDriftConfig {
    fn default() -> Self {
        Self {
            snowline_m: 1200.0,
            max_slope_deg: 38.0,
            wind_azimuth_deg: 305.0,
            iterations: 20,
            drift_strength: 0.65,
        }
    }
}

/// Physical snowpack redistribution field with mass conservation audit telemetry.
#[derive(Debug, Clone)]
pub struct SnowDriftField {
    pub width: usize,
    pub height: usize,
    /// Redistributed snowpack depth in meters per cell.
    pub depth_m: Vec<f32>,
    /// Total initial snow mass (sum of `depth_m` before avalanche/drift).
    pub initial_mass: f64,
    /// Total final snow mass (strictly conserved: `|final - initial| / initial < 1e-4`).
    pub final_mass: f64,
}

/// Computes strictly mass-conserving gravity-driven snow avalanche & wind-drift redistribution.
/// Snow initially accumulates above `cfg.snowline_m`, then slides off slopes steeper than
/// `cfg.max_slope_deg` into concave basins and leeward wind-sheltered pockets along `cfg.wind_azimuth_deg`.
pub fn compute_snow_drift(hf: &HeightField, cfg: SnowDriftConfig) -> SnowDriftField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 {
        return SnowDriftField {
            width: w,
            height: h,
            depth_m: vec![0.0; n],
            initial_mass: 0.0,
            final_mass: 0.0,
        };
    }

    let base_h = hf.combined_heights();
    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;
    let (_, max_h) = hf.elevation_range();
    let span = (max_h - cfg.snowline_m).max(150.0);

    // 1. Initial snow accumulation above snowline (zero over ocean/lakes)
    let mut snow = vec![0.0f32; n];
    for (i, dst) in snow.iter_mut().enumerate() {
        let z = base_h[i];
        if z <= sea || hf.lake[i] > 0.4 {
            continue;
        }
        let ramp = smoothstep(cfg.snowline_m - 60.0, cfg.snowline_m + 140.0, z);
        if ramp > 0.0 {
            let elev_gain = ((z - cfg.snowline_m).max(0.0) / span).clamp(0.0, 1.5);
            *dst = ramp * (1.2 + 2.4 * elev_gain);
        }
    }
    let initial_mass: f64 = snow.iter().map(|&v| v as f64).sum();

    let max_tan = cfg.max_slope_deg.clamp(12.0, 75.0).to_radians().tan();
    let az = cfg.wind_azimuth_deg.to_radians();
    let wind_x = az.cos();
    let wind_z = az.sin();
    let drift_s = cfg.drift_strength.clamp(0.0, 2.0);
    let iters = cfg.iterations.clamp(1, 200);

    const NB8: [(isize, isize, f32, f32, f32); 8] = [
        (1, 0, 1.0, 1.0, 0.0),
        (-1, 0, 1.0, -1.0, 0.0),
        (0, 1, 1.0, 0.0, 1.0),
        (0, -1, 1.0, 0.0, -1.0),
        (1, 1, std::f32::consts::SQRT_2, 0.707_106_77, 0.707_106_77),
        (-1, 1, std::f32::consts::SQRT_2, -0.707_106_77, 0.707_106_77),
        (1, -1, std::f32::consts::SQRT_2, 0.707_106_77, -0.707_106_77),
        (-1, -1, std::f32::consts::SQRT_2, -0.707_106_77, -0.707_106_77),
    ];

    let mut delta = vec![0.0f32; n];
    for _ in 0..iters {
        delta.fill(0.0);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let s_here = snow[i];
                if s_here <= 1e-5 {
                    continue;
                }
                let surf_i = base_h[i] + s_here;
                let mut weights = [0.0f32; 8];
                let mut targets = [usize::MAX; 8];
                let mut sum_w = 0.0f32;
                let mut max_excess = 0.0f32;
                let mut wind_transfer = 0.0f32;

                for (k, &(ox, oy, dist_cells, dx_u, dz_u)) in NB8.iter().enumerate() {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                        continue;
                    }
                    let ni = (ny as usize) * w + (nx as usize);
                    targets[k] = ni;
                    let surf_n = base_h[ni] + snow[ni];
                    let dh = surf_i - surf_n;
                    let talus_dh = max_tan * dist_cells * cell_m;
                    let wind_align = (dx_u * wind_x + dz_u * wind_z).max(0.0);

                    // 1) Gravity avalanche shedding when slope exceeds max_slope_deg
                    let mut w_k = 0.0f32;
                    if dh > talus_dh {
                        let excess = dh - talus_dh;
                        if excess > max_excess {
                            max_excess = excess;
                        }
                        w_k += excess * (1.0 + 0.75 * drift_s * wind_align);
                    }
                    // 2) Wind-drift saltation into downwind sheltered/lower pockets
                    if drift_s > 0.01 && wind_align > 0.25 && dh > -cell_m * 0.15 {
                        let drift_w = wind_align * drift_s * 0.18 * (1.0 + (dh / cell_m).clamp(0.0, 2.0));
                        w_k += drift_w;
                        wind_transfer = wind_transfer.max(s_here * 0.08 * drift_s * wind_align);
                    }
                    if w_k > 0.0 {
                        weights[k] = w_k;
                        sum_w += w_k;
                    }
                }

                if sum_w <= 1e-7 {
                    continue;
                }
                let av_move = (max_excess * 0.45).min(s_here * 0.72);
                let total_move = av_move.max(wind_transfer).min(s_here * 0.80);
                if total_move <= 1e-6 {
                    continue;
                }

                // Exact mass-conserving split: subtract `total_move` from cell `i`, add exact shares to neighbors
                delta[i] -= total_move;
                let inv_sum = total_move / sum_w;
                for k in 0..8 {
                    let ni = targets[k];
                    if ni != usize::MAX && weights[k] > 0.0 {
                        delta[ni] += weights[k] * inv_sum;
                    }
                }
            }
        }

        for (s, &d) in snow.iter_mut().zip(delta.iter()) {
            *s = (*s + d).max(0.0);
        }
    }

    let final_mass: f64 = snow.iter().map(|&v| v as f64).sum();
    SnowDriftField {
        width: w,
        height: h,
        depth_m: snow,
        initial_mass,
        final_mass,
    }
}

/// Procedural selector computing a normalized `[0.0, 1.0]` physical snowpack depth mask
/// after mass-conserving avalanche shedding and wind-drift redistribution.
pub fn mask_snow_drift(hf: &HeightField, cfg: SnowDriftConfig) -> MaskField {
    let field = compute_snow_drift(hf, cfg);
    let max_d = field
        .depth_m
        .iter()
        .copied()
        .fold(0.0f32, f32::max)
        .max(1e-4);
    let values = field
        .depth_m
        .iter()
        .map(|&d| (d / max_d).clamp(0.0, 1.0))
        .collect();
    MaskField {
        width: field.width,
        height: field.height,
        values,
    }
}

/// Configuration for 3D terrain viewshed / line-of-sight visibility analysis (`mask_viewshed`).
#[derive(Debug, Clone, Copy)]
pub struct ViewshedConfig {
    /// Observer position in normalized `[0, 1] × [0, 1]` UV coordinates.
    pub observer_uv: [f32; 2],
    /// Observer tower / eye height above local ground elevation in meters (`> 0`).
    pub observer_height_m: f32,
    /// Optional target height offset above ground in meters (default `0.0`).
    pub target_height_m: f32,
    /// Maximum line-of-sight range in meters (`<= 0` = unlimited across entire world).
    pub radius_m: f32,
}

impl Default for ViewshedConfig {
    fn default() -> Self {
        Self {
            observer_uv: [0.5, 0.5],
            observer_height_m: 25.0,
            target_height_m: 0.0,
            radius_m: 3000.0,
        }
    }
}

/// Exact 3D line-of-sight viewshed field with visible area telemetry.
#[derive(Debug, Clone)]
pub struct ViewshedField {
    pub width: usize,
    pub height: usize,
    /// Binary line-of-sight visibility per cell (`1.0` = visible, `0.0` = occluded or out of range).
    pub visibility: Vec<f32>,
    pub visible_cells: usize,
    pub tested_cells: usize,
    /// Total visible surface footprint in square kilometers.
    pub visible_area_km2: f64,
    /// Percentage of in-range cells visible from the observer (`0.0..=100.0`).
    pub visible_pct: f32,
}

/// Computes exact 3D terrain viewshed / line-of-sight visibility from an observer located at
/// `cfg.observer_uv` elevated by `cfg.observer_height_m` meters above local ground.
#[inline(never)]
pub fn compute_viewshed(hf: &HeightField, cfg: ViewshedConfig) -> ViewshedField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return ViewshedField {
            width: w,
            height: h,
            visibility: vec![0.0; n],
            visible_cells: 0,
            tested_cells: 0,
            visible_area_km2: 0.0,
            visible_pct: 0.0,
        };
    }

    let heights = hf.combined_heights();
    let cell_m = hf.cell_size_m().max(0.25);
    let ox = cfg.observer_uv[0].clamp(0.0, 1.0) * (w - 1) as f32;
    let oy = cfg.observer_uv[1].clamp(0.0, 1.0) * (h - 1) as f32;
    let obs_z = hf.sample_height_and_grad(ox, oy).0 + cfg.observer_height_m.max(0.05);
    let target_off = cfg.target_height_m.max(0.0);
    let max_r = if cfg.radius_m > 0.0 {
        cfg.radius_m
    } else {
        f32::INFINITY
    };

    let sample_h = |fx: f32, fy: f32| -> f32 {
        let cx = fx.clamp(0.0, (w - 1) as f32);
        let cy = fy.clamp(0.0, (h - 1) as f32);
        let x0 = (cx.floor() as usize).min(w - 1);
        let y0 = (cy.floor() as usize).min(h - 1);
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;
        let h00 = heights[y0 * w + x0];
        let h10 = heights[y0 * w + x1];
        let h01 = heights[y1 * w + x0];
        let h11 = heights[y1 * w + x1];
        h00 * (1.0 - tx) * (1.0 - ty)
            + h10 * tx * (1.0 - ty)
            + h01 * (1.0 - tx) * ty
            + h11 * tx * ty
    };

    // Pack (vis_bit, in_range_bit) per cell in parallel rows
    let mut flags = vec![0u8; n];
    par_for_each_row_mut(&mut flags, w, |y, row| {
        let dy = y as f32 - oy;
        for (x, dst) in row.iter_mut().enumerate() {
            let dx = x as f32 - ox;
            let dist_cells = dx.hypot(dy);
            let dist_m = dist_cells * cell_m;
            if dist_m > max_r {
                *dst = 0;
                continue;
            }
            if dist_cells < 0.75 {
                *dst = 3; // in-range + visible
                continue;
            }
            let target_z = heights[y * w + x] + target_off;
            let target_slope = (target_z - obs_z) / dist_m;
            // March at 0.5-cell resolution from observer toward target, checking exact horizon clearance
            let steps = (dist_cells * 2.0).ceil() as usize;
            let mut visible = true;
            for k in 1..steps {
                let t = k as f32 / steps as f32;
                let ray_z = obs_z + target_slope * (dist_m * t);
                let terrain_z = sample_h(ox + dx * t, oy + dy * t);
                if terrain_z > ray_z + 1e-3 {
                    visible = false;
                    break;
                }
            }
            *dst = if visible { 3 } else { 1 };
        }
    });

    let mut visibility = Vec::with_capacity(n);
    let mut visible_cells = 0usize;
    let mut tested_cells = 0usize;
    for f in flags {
        if f & 1 != 0 {
            tested_cells += 1;
        }
        if f & 2 != 0 {
            visible_cells += 1;
            visibility.push(1.0);
        } else {
            visibility.push(0.0);
        }
    }
    let cell_area_km2 = ((cell_m as f64) * (cell_m as f64)) / 1_000_000.0;
    let visible_area_km2 = visible_cells as f64 * cell_area_km2;
    let visible_pct = if tested_cells > 0 {
        (visible_cells as f32 * 100.0) / tested_cells as f32
    } else {
        0.0
    };

    ViewshedField {
        width: w,
        height: h,
        visibility,
        visible_cells,
        tested_cells,
        visible_area_km2,
        visible_pct,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` 3D line-of-sight viewshed mask from an observer.
pub fn mask_viewshed(hf: &HeightField, cfg: ViewshedConfig) -> MaskField {
    let field = compute_viewshed(hf, cfg);
    MaskField {
        width: field.width,
        height: field.height,
        values: field.visibility,
    }
}

/// Aggregation mode for multi-observer 3D viewshed analysis (`mask_viewshed_multi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiViewshedMode {
    /// Binary union coverage: `1.0` if visible from at least one observer, else `0.0`.
    Union,
    /// Normalized overlap density: `visible_observer_count / total_observers` in `[0.0, 1.0]`.
    Count,
}

impl MultiViewshedMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "union" | "any" | "coverage" => Some(Self::Union),
            "count" | "overlap" | "redundancy" => Some(Self::Count),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Union => "union",
            Self::Count => "count",
        }
    }
}

/// Configuration for multi-tower 3D viewshed coverage & blind-spot analysis (`mask_viewshed_multi`).
#[derive(Debug, Clone)]
pub struct MultiViewshedConfig {
    /// Observer positions (`[0, 1]` UV or `> 1.0` physical meters; `1..=64` observers).
    pub observers_uv: Vec<[f32; 2]>,
    /// Observer tower height above ground in meters (default `30.0`).
    pub observer_height_m: f32,
    /// Target / receiver height above ground in meters (default `2.0`).
    pub target_height_m: f32,
    /// Maximum line-of-sight range per tower in meters (`<= 0` = unlimited; default `2000.0`).
    pub radius_m: f32,
    /// Aggregation output mode (`Union` or `Count`).
    pub mode: MultiViewshedMode,
}

impl Default for MultiViewshedConfig {
    fn default() -> Self {
        Self {
            observers_uv: vec![[0.2, 0.2], [0.8, 0.8]],
            observer_height_m: 30.0,
            target_height_m: 2.0,
            radius_m: 2000.0,
            mode: MultiViewshedMode::Union,
        }
    }
}

/// Multi-observer 3D viewshed coverage, blind-spot, and redundancy overlap field.
#[derive(Debug, Clone)]
pub struct MultiViewshedField {
    pub width: usize,
    pub height: usize,
    pub mode: MultiViewshedMode,
    pub observers: usize,
    /// Exact count of observers with unobstructed line-of-sight to each cell.
    pub counts: Vec<u16>,
    /// Normalized `[0.0, 1.0]` output mask according to `mode`.
    pub values: Vec<f32>,
    /// Percentage of terrain cells covered by at least 1 observer (`0.0..=100.0`).
    pub coverage_pct: f32,
    /// Percentage of terrain cells in complete blind spot (`100.0 - coverage_pct`).
    pub blind_spot_pct: f32,
    /// Percentage of terrain cells covered by `>= 2` observers (redundant overlap zone).
    pub overlap_pct: f32,
}

/// Computes multi-observer joint 3D viewshed coverage, blind spots, and multi-tower overlap.
#[inline(never)]
pub fn compute_viewshed_multi(
    hf: &HeightField,
    cfg: &MultiViewshedConfig,
) -> Result<MultiViewshedField, String> {
    if cfg.observers_uv.is_empty() {
        return Err("mask_viewshed_multi requires at least 1 observer point".into());
    }
    if cfg.observers_uv.len() > 64 {
        return Err("mask_viewshed_multi supports at most 64 observers".into());
    }
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let world = hf.scale.world_size_m.max(1.0);
    let mut counts = vec![0u16; n];
    let obs_count = cfg.observers_uv.len();

    for &[ox, oy] in &cfg.observers_uv {
        if !ox.is_finite() || !oy.is_finite() {
            return Err("mask_viewshed_multi observer coordinate must be finite".into());
        }
        let u = if (0.0..=1.0).contains(&ox) {
            ox
        } else {
            (ox / world).clamp(0.0, 1.0)
        };
        let v = if (0.0..=1.0).contains(&oy) {
            oy
        } else {
            (oy / world).clamp(0.0, 1.0)
        };
        let vf = compute_viewshed(
            hf,
            ViewshedConfig {
                observer_uv: [u, v],
                observer_height_m: cfg.observer_height_m,
                target_height_m: cfg.target_height_m,
                radius_m: cfg.radius_m,
            },
        );
        for (dst, &vis) in counts.iter_mut().zip(vf.visibility.iter()) {
            if vis > 0.5 {
                *dst = dst.saturating_add(1);
            }
        }
    }

    let inv_obs = 1.0 / obs_count as f32;
    let mut values = Vec::with_capacity(n);
    let mut covered = 0usize;
    let mut overlap = 0usize;
    for &c in &counts {
        if c >= 1 {
            covered += 1;
        }
        if c >= 2 {
            overlap += 1;
        }
        let val = match cfg.mode {
            MultiViewshedMode::Union => {
                if c >= 1 { 1.0 } else { 0.0 }
            }
            MultiViewshedMode::Count => (c as f32 * inv_obs).clamp(0.0, 1.0),
        };
        values.push(val);
    }

    let total = n.max(1) as f32;
    let coverage_pct = (covered as f32 * 100.0) / total;
    let blind_spot_pct = (100.0 - coverage_pct).max(0.0);
    let overlap_pct = (overlap as f32 * 100.0) / total;

    Ok(MultiViewshedField {
        width: w,
        height: h,
        mode: cfg.mode,
        observers: obs_count,
        counts,
        values,
        coverage_pct,
        blind_spot_pct,
        overlap_pct,
    })
}

/// Procedural selector computing a `[0.0, 1.0]` multi-observer 3D viewshed mask (`Union` or `Count`).
pub fn mask_viewshed_multi(
    hf: &HeightField,
    cfg: &MultiViewshedConfig,
) -> Result<(MaskField, MultiViewshedField), String> {
    let field = compute_viewshed_multi(hf, cfg)?;
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.values.clone(),
    };
    Ok((mask, field))
}

/// Configuration for the geotechnical Infinite-Slope Landslide Factor-of-Safety model (`mask_landslide`).
#[derive(Debug, Clone, Copy)]
pub struct LandslideConfig {
    /// Effective soil + root cohesion $c$ in kPa (default `4.0`).
    pub cohesion_kpa: f32,
    /// Soil internal friction angle $\phi$ in degrees (default `32.0`).
    pub friction_deg: f32,
    /// Baseline pore-water saturation ratio $m \in [0, 1]$ (default `0.5`).
    pub wetness: f32,
    /// Saturated soil unit weight $\gamma_s$ in kN/m³ (default `19.6`).
    pub soil_unit_weight: f32,
    /// Minimum weathered regolith depth $z$ in meters when `hf.sediment` is thin (default `0.5`).
    pub min_depth_m: f32,
}

impl Default for LandslideConfig {
    fn default() -> Self {
        Self {
            cohesion_kpa: 4.0,
            friction_deg: 32.0,
            wetness: 0.5,
            soil_unit_weight: 19.6,
            min_depth_m: 0.5,
        }
    }
}

/// Infinite-Slope geotechnical slope-stability & landslide hazard analysis field.
#[derive(Debug, Clone)]
pub struct LandslideField {
    pub width: usize,
    pub height: usize,
    /// Geotechnical Factor of Safety ($FoS < 1.0$ indicates active failure / instability).
    pub factor_of_safety: Vec<f32>,
    /// Normalized instability hazard mask in `[0.0, 1.0]` (`1.0` where $FoS \le 1.0$).
    pub hazard: Vec<f32>,
    /// Count of unstable cells with $FoS < 1.0$.
    pub high_risk_cells: usize,
    /// Total unstable landslide area ($FoS < 1.0$) in square kilometers.
    pub high_risk_area_km2: f64,
    /// Percentage of land cells with $FoS < 1.0$.
    pub high_risk_pct: f32,
}

/// Computes Infinite-Slope geotechnical Factor of Safety and landslide hazard:
/// `FoS = c / (gamma_s * z * sin(theta) * cos(theta)) + (tan(phi) / tan(theta)) * (1 - m * gamma_w / gamma_s)`.
#[inline(never)]
pub fn compute_landslide_risk(hf: &HeightField, cfg: LandslideConfig) -> LandslideField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return LandslideField {
            width: w,
            height: h,
            factor_of_safety: vec![10.0; n],
            hazard: vec![0.0; n],
            high_risk_cells: 0,
            high_risk_area_km2: 0.0,
            high_risk_pct: 0.0,
        };
    }

    const GAMMA_W: f32 = 9.81;
    let c = cfg.cohesion_kpa.max(0.0);
    let tan_phi = cfg.friction_deg.clamp(5.0, 65.0).to_radians().tan();
    let gamma_s = cfg.soil_unit_weight.clamp(12.0, 28.0);
    let base_m = cfg.wetness.clamp(0.0, 1.0);
    let min_z = cfg.min_depth_m.max(0.1);
    let sea = hf.scale.sea_level_m;
    let cell_m = hf.cell_size_m().max(0.25);

    // Modulate pore-pressure ratio `m` by hydrological flow accumulation when hydrology has run
    let max_flow = hf.flow.iter().copied().fold(0.0f32, f32::max);
    let has_hydro = max_flow > 2.0;
    let log_max_flow = max_flow.ln_1p().max(1.0);

    let mut pairs = vec![[10.0f32, 0.0f32]; n];
    par_for_each_row_mut(&mut pairs, w, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let elev = hf.elevation_idx(i);
            if elev <= sea || hf.lake[i] > 0.4 {
                *dst = [10.0, 0.0];
                continue;
            }
            let theta = hf.slope_rad(x, y);
            if theta < 0.0087 {
                // < 0.5 deg flat ground is unconditionally stable
                *dst = [10.0, 0.0];
                continue;
            }
            let (sin_t, cos_t) = theta.sin_cos();
            let tan_t = (sin_t / cos_t.max(1e-5)).max(1e-5);
            let z = hf.sediment[i].max(min_z);
            let m = if has_hydro {
                let flow_boost = (hf.flow[i].ln_1p() / log_max_flow).clamp(0.0, 1.0);
                (base_m * (0.75 + 0.50 * flow_boost)).clamp(0.0, 1.0)
            } else {
                base_m
            };

            let cohesion_term = c / (gamma_s * z * sin_t * cos_t).max(1e-5);
            let friction_term = (tan_phi / tan_t) * (1.0 - m * (GAMMA_W / gamma_s)).max(0.0);
            let fos = (cohesion_term + friction_term).clamp(0.0, 10.0);
            let haz = if fos <= 1.0 {
                1.0
            } else if fos >= 2.5 {
                0.0
            } else {
                ((2.5 - fos) / 1.5).powf(1.5).clamp(0.0, 1.0)
            };
            *dst = [fos, haz];
        }
    });

    let mut factor_of_safety = Vec::with_capacity(n);
    let mut hazard = Vec::with_capacity(n);
    let mut high_risk_cells = 0usize;
    let mut land_cells = 0usize;
    for (i, [fos, haz]) in pairs.into_iter().enumerate() {
        factor_of_safety.push(fos);
        hazard.push(haz);
        if hf.elevation_idx(i) > sea && hf.lake[i] <= 0.4 {
            land_cells += 1;
            if fos < 1.0 {
                high_risk_cells += 1;
            }
        }
    }
    let cell_area_km2 = ((cell_m as f64) * (cell_m as f64)) / 1_000_000.0;
    let high_risk_area_km2 = high_risk_cells as f64 * cell_area_km2;
    let high_risk_pct = if land_cells > 0 {
        (high_risk_cells as f32 * 100.0) / land_cells as f32
    } else {
        0.0
    };

    LandslideField {
        width: w,
        height: h,
        factor_of_safety,
        hazard,
        high_risk_cells,
        high_risk_area_km2,
        high_risk_pct,
    }
}

/// Procedural selector computing a normalized `[0.0, 1.0]` Infinite-Slope landslide hazard mask
/// (`1.0` where geotechnical Factor of Safety $FoS \le 1.0$).
pub fn mask_landslide(hf: &HeightField, cfg: LandslideConfig) -> MaskField {
    let field = compute_landslide_risk(hf, cfg);
    MaskField {
        width: field.width,
        height: field.height,
        values: field.hazard,
    }
}

/// Canonical 10 landform classes from Jasiewicz & Stepinski (2013) Geomorphons (GRASS GIS `r.geomorphon`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GeomorphonClass {
    Flat = 1,
    Peak = 2,
    Ridge = 3,
    Shoulder = 4,
    Spur = 5,
    Slope = 6,
    Hollow = 7,
    Footslope = 8,
    Valley = 9,
    Pit = 10,
}

impl GeomorphonClass {
    /// Parses a landform class name (case-insensitive).
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "flat" | "fl" => Some(Self::Flat),
            "peak" | "summit" | "pk" => Some(Self::Peak),
            "ridge" | "ri" => Some(Self::Ridge),
            "shoulder" | "sh" => Some(Self::Shoulder),
            "spur" | "sp" => Some(Self::Spur),
            "slope" | "sl" => Some(Self::Slope),
            "hollow" | "hl" => Some(Self::Hollow),
            "footslope" | "fs" => Some(Self::Footslope),
            "valley" | "vl" => Some(Self::Valley),
            "pit" | "depression" | "pt" => Some(Self::Pit),
            _ => None,
        }
    }

    /// Canonical lowercase name of this geomorphon landform class.
    pub fn name(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Peak => "peak",
            Self::Ridge => "ridge",
            Self::Shoulder => "shoulder",
            Self::Spur => "spur",
            Self::Slope => "slope",
            Self::Hollow => "hollow",
            Self::Footslope => "footslope",
            Self::Valley => "valley",
            Self::Pit => "pit",
        }
    }

    /// Jasiewicz & Stepinski (2013) Table 1 canonical lookup from `(pos, neg)` counts (`pos + neg <= 8`),
    /// where `pos` is the number of compass directions strictly higher (`+`) and `neg` strictly lower (`-`).
    pub fn from_counts(pos: usize, neg: usize) -> Self {
        use GeomorphonClass::{
            Flat as FL, Footslope as FS, Hollow as HL, Peak as PK, Pit as PT, Ridge as RI,
            Shoulder as SH, Slope as SL, Spur as SP, Valley as VL,
        };
        const LUT: [[GeomorphonClass; 9]; 9] = [
            // pos: 0   1   2   3   4   5   6   7   8
            [FL, FL, FL, FS, FS, VL, VL, VL, PT], // neg = 0
            [FL, FL, FS, FS, FS, VL, VL, VL, FL], // neg = 1
            [FL, SH, SL, SL, HL, HL, VL, FL, FL], // neg = 2
            [SH, SH, SL, SL, SL, HL, FL, FL, FL], // neg = 3
            [SH, SH, SP, SL, SL, FL, FL, FL, FL], // neg = 4
            [RI, RI, SP, SP, FL, FL, FL, FL, FL], // neg = 5
            [RI, RI, RI, FL, FL, FL, FL, FL, FL], // neg = 6
            [RI, RI, FL, FL, FL, FL, FL, FL, FL], // neg = 7
            [PK, FL, FL, FL, FL, FL, FL, FL, FL], // neg = 8
        ];
        LUT[neg.min(8)][pos.min(8)]
    }
}

/// Configuration for Jasiewicz & Stepinski (2013) 10-class Geomorphon landform classification.
#[derive(Debug, Clone, Copy)]
pub struct GeomorphonConfig {
    /// Maximum line-of-sight lookup radius in meters (default `120.0`).
    pub lookup_m: f32,
    /// Angular flatness threshold in degrees (default `1.5`); gentler slopes classify as flat (`0`).
    pub flatness_deg: f32,
}

impl Default for GeomorphonConfig {
    fn default() -> Self {
        Self {
            lookup_m: 120.0,
            flatness_deg: 1.5,
        }
    }
}

/// Complete 10-class Geomorphon landform map and per-class cell counts.
#[derive(Debug, Clone)]
pub struct GeomorphonField {
    pub width: usize,
    pub height: usize,
    pub classes: Vec<GeomorphonClass>,
    /// Cell counts for each of the 10 classes (`index = class as usize - 1`).
    pub class_counts: [usize; 10],
}

impl GeomorphonField {
    /// Returns the fraction of total grid cells belonging to `class` in `[0.0, 1.0]`.
    pub fn class_fraction(&self, class: GeomorphonClass) -> f32 {
        let total = self.classes.len().max(1) as f32;
        self.class_counts[(class as usize) - 1] as f32 / total
    }
}

/// Classifies every terrain cell into one of the 10 canonical Jasiewicz & Stepinski (2013)
/// Geomorphon landform classes via 8-compass zenith/nadir ternary line-of-sight patterns.
#[inline(never)]
pub fn classify_geomorphons(hf: &HeightField, cfg: GeomorphonConfig) -> GeomorphonField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 {
        let mut counts = [0usize; 10];
        counts[0] = n;
        return GeomorphonField {
            width: w,
            height: h,
            classes: vec![GeomorphonClass::Flat; n],
            class_counts: counts,
        };
    }

    let heights = hf.combined_heights();
    let cell_m = hf.cell_size_m().max(0.25);
    let max_dim = w.min(h) / 2;
    let lookup_m = cfg.lookup_m.max(cell_m);
    let max_steps = ((lookup_m / cell_m).ceil() as usize).clamp(1, max_dim.max(1));
    let flat_rad = cfg.flatness_deg.clamp(0.1, 30.0).to_radians();

    // 8 compass directions: E, NE, N, NW, W, SW, S, SE
    const DIRS: [(isize, isize, f32); 8] = [
        (1, 0, 1.0),
        (1, -1, std::f32::consts::SQRT_2),
        (0, -1, 1.0),
        (-1, -1, std::f32::consts::SQRT_2),
        (-1, 0, 1.0),
        (-1, 1, std::f32::consts::SQRT_2),
        (0, 1, 1.0),
        (1, 1, std::f32::consts::SQRT_2),
    ];

    let mut classes = vec![GeomorphonClass::Flat; n];
    par_for_each_row_mut(&mut classes, w, |y, row| {
        let yi = y as isize;
        let wi = w as isize;
        let hi = h as isize;
        for (x, dst) in row.iter_mut().enumerate() {
            let xi = x as isize;
            let h0 = heights[y * w + x];
            let mut pos = 0usize;
            let mut neg = 0usize;

            for &(dx, dy, scale) in &DIRS {
                let mut max_elev = f32::NEG_INFINITY;
                let mut min_elev = f32::INFINITY;
                let mut sampled = false;
                let step_m = scale * cell_m;
                for s in 1..=max_steps {
                    let dist_m = (s as f32) * step_m;
                    if s > 1 && dist_m > lookup_m {
                        break;
                    }
                    let nx = xi + dx * (s as isize);
                    let ny = yi + dy * (s as isize);
                    if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                        break;
                    }
                    let dh = heights[(ny as usize) * w + (nx as usize)] - h0;
                    let ang = dh.atan2(dist_m);
                    if ang > max_elev {
                        max_elev = ang;
                    }
                    if ang < min_elev {
                        min_elev = ang;
                    }
                    sampled = true;
                }
                if sampled {
                    // Equivalent to 0.5 * (nadir - zenith) where zenith = pi/2 - max_elev, nadir = pi/2 + min_elev
                    let diff = 0.5 * (max_elev + min_elev);
                    if diff > flat_rad {
                        pos += 1;
                    } else if diff < -flat_rad {
                        neg += 1;
                    }
                }
            }

            *dst = GeomorphonClass::from_counts(pos, neg);
        }
    });

    let mut class_counts = [0usize; 10];
    for &c in &classes {
        class_counts[(c as usize) - 1] += 1;
    }

    GeomorphonField {
        width: w,
        height: h,
        classes,
        class_counts,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` Geomorphon landform mask.
/// `class_spec` accepts a single class (`ridge`), comma/pipe-separated set (`peak,ridge`),
/// or `all` (encodes classes `1..=10` uniformly into `[0.0, 1.0]`).
pub fn mask_landform(
    hf: &HeightField,
    class_spec: &str,
    cfg: GeomorphonConfig,
) -> Result<MaskField, String> {
    let trimmed = class_spec.trim();
    if trimmed.is_empty() {
        return Err("mask_landform requires a non-empty `class` specification".into());
    }
    let encode_all = trimmed.eq_ignore_ascii_case("all");
    let mut selected = [false; 10];
    if !encode_all {
        for tok in trimmed.split([',', '|', '+']) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let cls = GeomorphonClass::from_str_name(t).ok_or_else(|| {
                format!(
                    "unknown geomorphon class `{t}` (expected: flat, peak, ridge, shoulder, spur, slope, hollow, footslope, valley, pit, or all)"
                )
            })?;
            selected[(cls as usize) - 1] = true;
        }
        if !selected.iter().any(|&b| b) {
            return Err("mask_landform `class` matched no valid landform classes".into());
        }
    }

    let gf = classify_geomorphons(hf, cfg);
    let values = if encode_all {
        gf.classes
            .iter()
            .map(|&c| ((c as u8 - 1) as f32) / 9.0)
            .collect()
    } else {
        gf.classes
            .iter()
            .map(|&c| if selected[(c as usize) - 1] { 1.0 } else { 0.0 })
            .collect()
    };

    Ok(MaskField {
        width: gf.width,
        height: gf.height,
        values,
    })
}

/// Physical hydrological flood inundation mode (`mask_flood` / `flood_sim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloodMode {
    /// Coastal storm-surge / sea-level rise connected inundation from map boundaries:
    /// strictly blocked by intact continuous levees/ridges above `level_m`.
    Surge,
    /// Barnes (2014) Priority-Flood $O(N \log N)$ depression filling solving exact natural
    /// spill elevations and storage depths for enclosed basins, calderas, and pluvial lakes.
    Lake,
}

impl FloodMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "surge" | "coastal" | "sea" | "tide" => Some(Self::Surge),
            "lake" | "pluvial" | "basin" | "fill" | "depression" => Some(Self::Lake),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Surge => "surge",
            Self::Lake => "lake",
        }
    }
}

/// Configuration for physical flood inundation & Priority-Flood depression filling (`mask_flood`).
#[derive(Debug, Clone, Copy)]
pub struct FloodConfig {
    /// Simulation mode (`Surge` coastal boundary inundation or `Lake` Priority-Flood filling).
    pub mode: FloodMode,
    /// Target storm-surge / sea-level elevation in meters (used by `Surge` mode; default `20.0`).
    pub level_m: f32,
    /// Optional depth clamp / normalization ceiling in meters (`None` = natural spill depth).
    pub max_depth_m: Option<f32>,
}

impl Default for FloodConfig {
    fn default() -> Self {
        Self {
            mode: FloodMode::Lake,
            level_m: 20.0,
            max_depth_m: None,
        }
    }
}

/// Complete physical flood inundation result with depth field and volumetric storage telemetry.
#[derive(Debug, Clone)]
pub struct FloodField {
    pub width: usize,
    pub height: usize,
    pub mode: FloodMode,
    /// Water depth in meters per cell (`0.0` where dry).
    pub depth_m: Vec<f32>,
    /// Post-flood water surface elevation in meters per cell (`h + depth_m`).
    pub filled_elevation_m: Vec<f32>,
    /// Total inundated water volume in cubic meters (2D trapezoidal quadrature).
    pub total_volume_m3: f64,
    /// Number of inundated grid cells (`depth_m > 1e-4`).
    pub flooded_cells: usize,
    /// Flooded surface area in square kilometers.
    pub flooded_area_km2: f64,
    /// Percentage of total grid cells inundated (`0.0..=100.0`).
    pub flooded_area_pct: f32,
    /// Maximum water depth in meters across the entire terrain.
    pub max_depth_m: f32,
}

#[inline]
fn f32_to_ordered_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Executes physically grounded flood inundation (`Surge` boundary-connected levee-respecting
/// flooding or `Lake` Barnes Priority-Flood $O(N \log N)$ depression filling) and computes exact
/// water depth, flooded area, and 2D trapezoidal storage volume ($\text{m}^3$).
#[inline(never)]
pub fn simulate_flood(hf: &HeightField, cfg: FloodConfig) -> FloodField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return FloodField {
            width: w,
            height: h,
            mode: cfg.mode,
            depth_m: vec![0.0; n],
            filled_elevation_m: hf.combined_heights(),
            total_volume_m3: 0.0,
            flooded_cells: 0,
            flooded_area_km2: 0.0,
            flooded_area_pct: 0.0,
            max_depth_m: 0.0,
        };
    }

    let raw_h = hf.combined_heights();
    let heights: Vec<f32> = raw_h
        .iter()
        .map(|&z| if z.is_finite() { z } else { 0.0 })
        .collect();
    let mut filled = heights.clone();

    match cfg.mode {
        FloodMode::Surge => {
            let level = if cfg.level_m.is_finite() {
                cfg.level_m
            } else {
                0.0
            };
            let mut visited = vec![false; n];
            let mut queue = VecDeque::new();

            for y in 0..h {
                for x in 0..w {
                    let on_edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h;
                    if !on_edge {
                        continue;
                    }
                    let i = y * w + x;
                    if heights[i] <= level && !visited[i] {
                        visited[i] = true;
                        filled[i] = level;
                        queue.push_back(i);
                    }
                }
            }

            // 4-connected flood fill strictly respects continuous levees/ridges above `level`
            while let Some(u) = queue.pop_front() {
                let ux = u % w;
                let uy = u / w;
                let nbrs = [
                    (ux.wrapping_sub(1), uy, ux > 0),
                    (ux + 1, uy, ux + 1 < w),
                    (ux, uy.wrapping_sub(1), uy > 0),
                    (ux, uy + 1, uy + 1 < h),
                ];
                for (nx, ny, ok) in nbrs {
                    if !ok {
                        continue;
                    }
                    let ni = ny * w + nx;
                    if !visited[ni] && heights[ni] <= level {
                        visited[ni] = true;
                        filled[ni] = level;
                        queue.push_back(ni);
                    }
                }
            }
        }
        FloodMode::Lake => {
            // Barnes (2014) Priority-Flood O(N log N) exact spill-elevation solver
            let mut visited = vec![false; n];
            let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(w * 2 + h * 2);

            for y in 0..h {
                for x in 0..w {
                    let on_edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h;
                    if !on_edge {
                        continue;
                    }
                    let i = y * w + x;
                    visited[i] = true;
                    filled[i] = heights[i];
                    heap.push(Reverse((f32_to_ordered_u32(heights[i]), i)));
                }
            }

            const OFF8: [(isize, isize); 8] = [
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            ];
            let wi = w as isize;
            let hi = h as isize;

            while let Some(Reverse((_, u))) = heap.pop() {
                let cur_z = filled[u];
                let ux = (u % w) as isize;
                let uy = (u / w) as isize;
                for &(ox, oy) in &OFF8 {
                    let nx = ux + ox;
                    let ny = uy + oy;
                    if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                        continue;
                    }
                    let ni = (ny as usize) * w + (nx as usize);
                    if !visited[ni] {
                        visited[ni] = true;
                        let spill_z = heights[ni].max(cur_z);
                        filled[ni] = spill_z;
                        heap.push(Reverse((f32_to_ordered_u32(spill_z), ni)));
                    }
                }
            }
        }
    }

    let clamp_depth = cfg.max_depth_m.filter(|d| d.is_finite() && *d > 0.0);
    let dx = (hf.scale.world_size_m as f64) / (w - 1) as f64;
    let dy = (hf.scale.world_size_m as f64) / (h - 1) as f64;
    let cell_area_m2 = dx * dy;

    let mut depth_m = vec![0.0f32; n];
    let mut total_volume_m3 = 0.0f64;
    let mut flooded_cells = 0usize;
    let mut max_depth_m = 0.0f32;

    for y in 0..h {
        let wy = if y == 0 || y + 1 == h { 0.5 } else { 1.0 };
        let row_off = y * w;
        for x in 0..w {
            let wx = if x == 0 || x + 1 == w { 0.5 } else { 1.0 };
            let i = row_off + x;
            let mut d = (filled[i] - heights[i]).max(0.0);
            if let Some(cap) = clamp_depth
                && d > cap
            {
                d = cap;
                filled[i] = heights[i] + d;
            }
            depth_m[i] = d;
            if d > 1e-4 {
                flooded_cells += 1;
                if d > max_depth_m {
                    max_depth_m = d;
                }
                total_volume_m3 += (d as f64) * cell_area_m2 * wx * wy;
            }
        }
    }

    let flooded_area_km2 = (flooded_cells as f64 * cell_area_m2) / 1_000_000.0;
    let flooded_area_pct = (flooded_cells as f32 * 100.0) / n as f32;

    FloodField {
        width: w,
        height: h,
        mode: cfg.mode,
        depth_m,
        filled_elevation_m: filled,
        total_volume_m3,
        flooded_cells,
        flooded_area_km2,
        flooded_area_pct,
        max_depth_m,
    }
}

/// Procedural selector running flood inundation (`Surge` or `Lake` Priority-Flood) and returning
/// both the normalized `[0.0, 1.0]` flood depth mask and the full volumetric `FloodField`.
pub fn mask_flood(hf: &HeightField, cfg: FloodConfig) -> (MaskField, FloodField) {
    let field = simulate_flood(hf, cfg);
    let norm_denom = cfg
        .max_depth_m
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(field.max_depth_m)
        .max(1e-4);
    let values = field
        .depth_m
        .iter()
        .map(|&d| (d / norm_denom).clamp(0.0, 1.0))
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Configuration for Beven & Kirkby (1979) Topographic Wetness Index (`mask_twi`).
#[derive(Debug, Clone, Copy)]
pub struct TwiConfig {
    /// Minimum slope tangent floor $\epsilon$ preventing division by zero on flats (default `0.01`).
    pub min_slope: f32,
    /// Optional lower TWI bound for `[0, 1]` mask normalization (`None` = auto 2nd percentile).
    pub min_twi: Option<f32>,
    /// Optional upper TWI bound for `[0, 1]` mask normalization (`None` = auto 98th percentile).
    pub max_twi: Option<f32>,
    /// Physical TWI threshold classifying saturated wetland / marsh cells (default `8.5`).
    pub wetland_threshold: f32,
}

impl Default for TwiConfig {
    fn default() -> Self {
        Self {
            min_slope: 0.01,
            min_twi: None,
            max_twi: None,
            wetland_threshold: 8.5,
        }
    }
}

/// Physical Beven & Kirkby (1979) Topographic Wetness Index field & summary statistics.
#[derive(Debug, Clone)]
pub struct TwiField {
    pub width: usize,
    pub height: usize,
    /// Physical Topographic Wetness Index `ln(a / max(tan(beta), min_slope))` per cell.
    pub twi: Vec<f32>,
    /// Specific upslope catchment area `a = A_upslope / cell_m` in meters per cell.
    pub specific_catchment_m: Vec<f32>,
    /// Spatial mean TWI across all cells.
    pub mean_twi: f32,
    /// 95th-percentile TWI across all cells.
    pub p95_twi: f32,
    /// Percentage of cells exceeding `cfg.wetland_threshold` (`0.0..=100.0`).
    pub wetland_area_pct: f32,
}

/// Computes Beven & Kirkby (1979) Topographic Wetness Index:
/// `TWI = ln(a / max(tan(beta), min_slope))` using Priority-Flood hydrological conditioning
/// and Freeman/Quinn Multiple Flow Direction (MFD) specific upslope catchment area `a`.
#[inline(never)]
pub fn compute_twi(hf: &HeightField, cfg: TwiConfig) -> TwiField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return TwiField {
            width: w,
            height: h,
            twi: vec![0.0; n],
            specific_catchment_m: vec![0.0; n],
            mean_twi: 0.0,
            p95_twi: 0.0,
            wetland_area_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let min_slope = cfg.min_slope.clamp(1e-4, 1.0);
    let raw_h = hf.combined_heights();
    let heights: Vec<f32> = raw_h
        .iter()
        .map(|&z| if z.is_finite() { z } else { 0.0 })
        .collect();

    // 1. Priority-Flood depression conditioning with infinitesimal flat-drainage eps
    let mut filled = heights.clone();
    let mut visited = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(w * 2 + h * 2);
    for y in 0..h {
        for x in 0..w {
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                let i = y * w + x;
                visited[i] = true;
                heap.push(Reverse((f32_to_ordered_u32(filled[i]), i)));
            }
        }
    }

    const DIRS8: [(isize, isize, f32, f32); 8] = [
        (1, 0, 1.0, 0.5),
        (-1, 0, 1.0, 0.5),
        (0, 1, 1.0, 0.5),
        (0, -1, 1.0, 0.5),
        (1, 1, std::f32::consts::SQRT_2, 0.353_553_38),
        (-1, 1, std::f32::consts::SQRT_2, 0.353_553_38),
        (1, -1, std::f32::consts::SQRT_2, 0.353_553_38),
        (-1, -1, std::f32::consts::SQRT_2, 0.353_553_38),
    ];
    let wi = w as isize;
    let hi = h as isize;

    while let Some(Reverse((_, u))) = heap.pop() {
        let cur_z = filled[u];
        let ux = (u % w) as isize;
        let uy = (u / w) as isize;
        for &(ox, oy, _, _) in &DIRS8 {
            let nx = ux + ox;
            let ny = uy + oy;
            if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                continue;
            }
            let ni = (ny as usize) * w + (nx as usize);
            if !visited[ni] {
                visited[ni] = true;
                let z = heights[ni];
                let cond = if z <= cur_z { cur_z + 1e-4 } else { z };
                filled[ni] = cond;
                heap.push(Reverse((f32_to_ordered_u32(cond), ni)));
            }
        }
    }

    // 2. Topological descending sort for exact acyclic Freeman/Quinn MFD flow accumulation
    let mut order: Vec<usize> = (0..n).collect();
    crate::parallel::sort_indices_by_f32_desc(&mut order, &filled);

    let mut area_cells = vec![1.0f32; n];
    for &u in &order {
        let zu = filled[u];
        let ux = (u % w) as isize;
        let uy = (u / w) as isize;
        let mut weights = [0.0f32; 8];
        let mut targets = [usize::MAX; 8];
        let mut w_sum = 0.0f32;

        for (k, &(ox, oy, dist_scale, contour_w)) in DIRS8.iter().enumerate() {
            let nx = ux + ox;
            let ny = uy + oy;
            if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                continue;
            }
            let ni = (ny as usize) * w + (nx as usize);
            let dz = zu - filled[ni];
            if dz > 0.0 {
                let slope = dz / (dist_scale * cell_m);
                let wk = slope.powf(1.1) * contour_w;
                weights[k] = wk;
                targets[k] = ni;
                w_sum += wk;
            }
        }
        if w_sum > 0.0 {
            let inv_w = area_cells[u] / w_sum;
            for k in 0..8 {
                let ni = targets[k];
                if ni != usize::MAX && weights[k] > 0.0 {
                    area_cells[ni] += weights[k] * inv_w;
                }
            }
        }
    }

    // 3. Evaluate TWI = ln(a / max(tan(beta), min_slope)) per cell
    let mut specific_catchment_m = vec![0.0f32; n];
    let mut twi = vec![0.0f32; n];
    let mut twi_sum = 0.0f64;
    let mut wetland_cells = 0usize;
    let wet_thresh = cfg.wetland_threshold;

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let i = row_off + x;
            let a_m = (area_cells[i] * cell_m).max(cell_m);
            specific_catchment_m[i] = a_m;
            let tan_b = hf.slope_rad(x, y).tan().max(min_slope);
            let val = (a_m / tan_b).ln();
            twi[i] = val;
            twi_sum += val as f64;
            if val >= wet_thresh {
                wetland_cells += 1;
            }
        }
    }

    let mut sorted = twi.clone();
    crate::parallel::sort_f32_asc(&mut sorted);
    let p95_idx = ((n.saturating_sub(1)) * 95) / 100;
    let p95_twi = sorted[p95_idx];
    let mean_twi = (twi_sum / n as f64) as f32;
    let wetland_area_pct = (wetland_cells as f32 * 100.0) / n as f32;

    TwiField {
        width: w,
        height: h,
        twi,
        specific_catchment_m,
        mean_twi,
        p95_twi,
        wetland_area_pct,
    }
}

#[inline(never)]
fn normalize_percentile_mask(
    dims: (usize, usize),
    vals: &[f32],
    bounds: (Option<f32>, Option<f32>),
    defaults: [f32; 3],
) -> MaskField {
    let (width, height) = dims;
    let [def_lo, def_hi, min_span] = defaults;
    let n = vals.len();
    let (lo, hi) = match bounds {
        (Some(a), Some(b)) if b > a + 1e-4 => (a, b),
        (opt_a, opt_b) => {
            let mut s = vals.to_vec();
            crate::parallel::sort_f32_asc(&mut s);
            let auto_lo = if n > 0 { s[(n - 1) * 2 / 100] } else { def_lo };
            let auto_hi = if n > 0 { s[(n - 1) * 98 / 100] } else { def_hi };
            let a = opt_a.unwrap_or(auto_lo);
            let b = opt_b.unwrap_or(auto_hi.max(a + min_span));
            (a, b.max(a + 1e-4))
        }
    };
    let inv = 1.0 / (hi - lo);
    MaskField {
        width,
        height,
        values: vals.iter().map(|&v| ((v - lo) * inv).clamp(0.0, 1.0)).collect(),
    }
}

/// Procedural selector computing a normalized `[0.0, 1.0]` Beven & Kirkby Topographic Wetness
/// Index mask plus full physical `TwiField` statistics.
#[inline(never)]
pub fn mask_twi(hf: &HeightField, cfg: TwiConfig) -> (MaskField, TwiField) {
    let field = compute_twi(hf, cfg);
    let mask = normalize_percentile_mask(
        (field.width, field.height),
        &field.twi,
        (cfg.min_twi, cfg.max_twi),
        [2.0, 14.0, 1.0],
    );
    (mask, field)
}

/// Configuration for Winstral (2002) upwind terrain wind exposure & shelter index (`mask_wind_exposure`).
#[derive(Debug, Clone, Copy)]
pub struct WindExposureConfig {
    /// Meteorological direction wind is blowing **FROM** in degrees:
    /// `0°` = North (`-Z`), `90°` = East (`+X`), `180°` = South (`+Z`), `270°` = West (`-X`).
    pub azimuth_deg: f32,
    /// Upwind sector averaging width in degrees (default `30.0`, Winstral 2002 standard; `0` = single ray).
    pub sector_deg: f32,
    /// Maximum upwind search distance in meters (default `300.0`).
    pub max_dist_m: f32,
}

impl Default for WindExposureConfig {
    fn default() -> Self {
        Self {
            azimuth_deg: 270.0,
            sector_deg: 30.0,
            max_dist_m: 300.0,
        }
    }
}

/// Winstral (2002) upwind wind exposure & shelter field ($Sx$ in degrees + normalized `[0, 1]` exposure).
#[derive(Debug, Clone)]
pub struct WindExposureField {
    pub width: usize,
    pub height: usize,
    /// Winstral $Sx$ upwind maximum horizon elevation angle in degrees:
    /// negative = windward exposed ridge, positive = leeward sheltered basin.
    pub sx_deg: Vec<f32>,
    /// Normalized `[0.0, 1.0]` wind exposure mask (`1.0` = windward exposed, `0.0` = leeward sheltered).
    pub exposure: Vec<f32>,
    /// Spatial mean Winstral $Sx$ angle in degrees.
    pub mean_sx_deg: f32,
    /// Percentage of cells classified as wind-exposed (`sx_deg < -2.0°`).
    pub exposed_pct: f32,
    /// Percentage of cells classified as leeward-sheltered (`sx_deg > +5.0°`).
    pub sheltered_pct: f32,
}

/// Computes Winstral (2002) upwind terrain exposure index $Sx$:
/// `Sx = max atan2(h_upwind - h0, d)` averaged over an upwind sector `cfg.sector_deg` centered at
/// meteorological wind-from azimuth `cfg.azimuth_deg` up to `cfg.max_dist_m`.
#[inline(never)]
pub fn compute_wind_exposure(hf: &HeightField, cfg: WindExposureConfig) -> WindExposureField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return WindExposureField {
            width: w,
            height: h,
            sx_deg: vec![0.0; n],
            exposure: vec![0.5; n],
            mean_sx_deg: 0.0,
            exposed_pct: 0.0,
            sheltered_pct: 0.0,
        };
    }

    let heights = hf.combined_heights();
    let cell_m = hf.cell_size_m().max(0.25);
    let max_dist = cfg.max_dist_m.max(cell_m);
    let max_steps = ((max_dist / cell_m).ceil() as usize).clamp(1, w.max(h));
    let tileable = hf.scale.tileable;

    // Build upwind sector ray directions (`+X` = East, `-Y` = North, `+Y` = South, `-X` = West)
    let sector = cfg.sector_deg.clamp(0.0, 120.0);
    let ray_count = if sector < 1.0 {
        1usize
    } else {
        (((sector / 5.0).round() as usize) | 1).clamp(3, 15)
    };
    let mut rays: Vec<[f32; 2]> = Vec::with_capacity(ray_count);
    for k in 0..ray_count {
        let offset = if ray_count == 1 {
            0.0
        } else {
            -0.5 * sector + sector * (k as f32 / (ray_count - 1) as f32)
        };
        let az_rad = (cfg.azimuth_deg + offset).to_radians();
        // Meteorological wind-FROM direction: 0° = North (-Y), 90° = East (+X), 270° = West (-X)
        rays.push([az_rad.sin(), -az_rad.cos()]);
    }

    // Progressive step distances: 1-cell near-field precision, 2-cell far-field efficiency
    let mut step_cells: Vec<f32> = Vec::with_capacity(64);
    let mut s = 1.0f32;
    let max_s = max_steps as f32;
    while s <= max_s {
        step_cells.push(s);
        s += if s < 24.0 { 1.0 } else { 2.0 };
    }

    let sample_h = |fx: f32, fy: f32| -> Option<f32> {
        let (x0, x1, tx) = if tileable {
            let wf = w as f32;
            let wx = fx.rem_euclid(wf);
            let ix = (wx.floor() as usize) % w;
            (ix, (ix + 1) % w, wx - wx.floor())
        } else {
            if fx < 0.0 || fx > (w - 1) as f32 {
                return None;
            }
            let ix = (fx.floor() as usize).min(w - 1);
            (ix, (ix + 1).min(w - 1), fx - ix as f32)
        };
        let (y0, y1, ty) = if tileable {
            let hf_f = h as f32;
            let wy = fy.rem_euclid(hf_f);
            let iy = (wy.floor() as usize) % h;
            (iy, (iy + 1) % h, wy - wy.floor())
        } else {
            if fy < 0.0 || fy > (h - 1) as f32 {
                return None;
            }
            let iy = (fy.floor() as usize).min(h - 1);
            (iy, (iy + 1).min(h - 1), fy - iy as f32)
        };
        let h00 = heights[y0 * w + x0];
        let h10 = heights[y0 * w + x1];
        let h01 = heights[y1 * w + x0];
        let h11 = heights[y1 * w + x1];
        Some(
            h00 * (1.0 - tx) * (1.0 - ty)
                + h10 * tx * (1.0 - ty)
                + h01 * (1.0 - tx) * ty
                + h11 * tx * ty,
        )
    };

    let mut pairs = vec![[0.0f32, 0.5f32]; n];
    let rays_ref = &rays;
    let steps_ref = &step_cells;

    par_for_each_row_mut(&mut pairs, w, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let h0 = heights[y * w + x];
            let mut sx_sum = 0.0f32;
            let mut valid_rays = 0u32;

            for &[dx, dy] in rays_ref {
                let mut max_ang = f32::NEG_INFINITY;
                for &sc in steps_ref {
                    let dist_m = sc * cell_m;
                    if dist_m > max_dist {
                        break;
                    }
                    let Some(hs) = sample_h(x as f32 + dx * sc, y as f32 + dy * sc) else {
                        break;
                    };
                    let ang_deg = (hs - h0).atan2(dist_m).to_degrees();
                    if ang_deg > max_ang {
                        max_ang = ang_deg;
                    }
                }
                if max_ang.is_finite() {
                    sx_sum += max_ang;
                    valid_rays += 1;
                }
            }

            let sx = if valid_rays > 0 {
                sx_sum / valid_rays as f32
            } else {
                0.0
            };
            // Map Sx in [-30°, +30°] -> exposure in [1.0 (exposed ridge), 0.0 (sheltered valley)]
            let exp = ((30.0 - sx) / 60.0).clamp(0.0, 1.0);
            *dst = [sx, exp];
        }
    });

    let mut sx_deg = Vec::with_capacity(n);
    let mut exposure = Vec::with_capacity(n);
    let mut sx_sum = 0.0f64;
    let mut exposed_cells = 0usize;
    let mut sheltered_cells = 0usize;

    for [sx, exp] in pairs {
        sx_deg.push(sx);
        exposure.push(exp);
        sx_sum += sx as f64;
        if sx < -2.0 {
            exposed_cells += 1;
        }
        if sx > 5.0 {
            sheltered_cells += 1;
        }
    }

    WindExposureField {
        width: w,
        height: h,
        sx_deg,
        exposure,
        mean_sx_deg: (sx_sum / n as f64) as f32,
        exposed_pct: (exposed_cells as f32 * 100.0) / n as f32,
        sheltered_pct: (sheltered_cells as f32 * 100.0) / n as f32,
    }
}

/// Procedural selector computing a normalized `[0.0, 1.0]` Winstral (2002) wind exposure mask
/// (`1.0` = windward exposed ridge, `0.0` = leeward sheltered basin) plus full $Sx$ statistics.
pub fn mask_wind_exposure(hf: &HeightField, cfg: WindExposureConfig) -> (MaskField, WindExposureField) {
    let field = compute_wind_exposure(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.exposure.clone(),
    };
    (mask, field)
}

/// Output normalization mode for Weiss (2001) Topographic Position Index (`mask_tpi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpiMode {
    /// Symmetric mapping around `0.5` (`1.0` = prominent ridge/peak, `0.5` = flat/midslope, `0.0` = deep valley/pit).
    Both,
    /// Positive landforms only (`1.0` = ridge/peak, `0.0` = flat or valley).
    Ridge,
    /// Negative landforms only (`1.0` = deep valley/trough, `0.0` = flat or ridge).
    Valley,
}

impl TpiMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "both" | "signed" | "all" => Some(Self::Both),
            "ridge" | "positive" | "convex" | "peak" => Some(Self::Ridge),
            "valley" | "negative" | "concave" | "trough" => Some(Self::Valley),
            _ => None,
        }
    }
}

/// Configuration for $O(N)$ Summed-Area Table Weiss (2001) TPI & Riley (1999) TRI (`mask_tpi`).
#[derive(Debug, Clone, Copy)]
pub struct TpiConfig {
    /// Outer window half-width radius in meters (default `150.0`).
    pub radius_m: f32,
    /// Optional inner annulus exclusion radius in meters (`0.0` = full box excluding center cell).
    pub inner_radius_m: f32,
    /// Mask output mode (`Both`, `Ridge`, or `Valley`).
    pub mode: TpiMode,
}

impl Default for TpiConfig {
    fn default() -> Self {
        Self {
            radius_m: 150.0,
            inner_radius_m: 0.0,
            mode: TpiMode::Both,
        }
    }
}

/// Multiscale Weiss (2001) Topographic Position Index (TPI) & Riley (1999) Terrain Ruggedness Index (TRI).
#[derive(Debug, Clone)]
pub struct TpiField {
    pub width: usize,
    pub height: usize,
    /// Weiss (2001) TPI in meters (`h0 - mean_window(r)`): positive = ridge/peak, negative = valley/pit.
    pub tpi: Vec<f32>,
    /// Riley (1999) 8-neighbor Terrain Ruggedness Index `sqrt(sum((h_i - h0)^2))` in meters.
    pub tri: Vec<f32>,
    /// Spatial mean Riley TRI in meters.
    pub mean_tri: f32,
    /// Spatial standard deviation of TPI in meters (Weiss 2001 classification scale).
    pub tpi_std: f32,
    /// Percentage of cells classified as prominent ridges/peaks (`TPI > +1.0 * tpi_std`).
    pub ridge_pct: f32,
    /// Percentage of cells classified as incised valleys/pits (`TPI < -1.0 * tpi_std`).
    pub valley_pct: f32,
}

/// Computes $O(N)$ multiscale Weiss (2001) Topographic Position Index via an `f64` 2D Summed-Area
/// Table (integral image) alongside exact Riley (1999) 8-neighbor Terrain Ruggedness Index (TRI).
#[inline(never)]
pub fn compute_tpi(hf: &HeightField, cfg: TpiConfig) -> TpiField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return TpiField {
            width: w,
            height: h,
            tpi: vec![0.0; n],
            tri: vec![0.0; n],
            mean_tri: 0.0,
            tpi_std: 0.0,
            ridge_pct: 0.0,
            valley_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let r_out = ((cfg.radius_m / cell_m).round() as usize).clamp(1, w.max(h));
    let r_in = if cfg.inner_radius_m > 0.0 {
        ((cfg.inner_radius_m / cell_m).round() as usize).min(r_out.saturating_sub(1))
    } else {
        0usize
    };

    let raw_h = hf.combined_heights();
    let heights: Vec<f32> = raw_h
        .iter()
        .map(|&z| if z.is_finite() { z } else { 0.0 })
        .collect();

    // 1. Build exact f64 2D Summed-Area Table (Integral Image) in O(N)
    let sw = w + 1;
    let mut sat = vec![0.0f64; (h + 1) * sw];
    for y in 0..h {
        let mut row_acc = 0.0f64;
        let h_off = y * w;
        let prev_sat = y * sw;
        let cur_sat = (y + 1) * sw;
        for x in 0..w {
            row_acc += heights[h_off + x] as f64;
            sat[cur_sat + x + 1] = sat[prev_sat + x + 1] + row_acc;
        }
    }

    let rect_sum = |x0: usize, y0: usize, x1: usize, y1: usize| -> f64 {
        sat[(y1 + 1) * sw + (x1 + 1)]
            - sat[y0 * sw + (x1 + 1)]
            - sat[(y1 + 1) * sw + x0]
            + sat[y0 * sw + x0]
    };

    // 2. Evaluate O(1)-per-cell TPI and 8-neighbor Riley TRI in parallel rows
    let mut pairs = vec![[0.0f32; 2]; n];
    par_for_each_row_mut(&mut pairs, w, |y, row| {
        let oy0 = y.saturating_sub(r_out);
        let oy1 = (y + r_out).min(h - 1);
        let iy0 = y.saturating_sub(r_in);
        let iy1 = (y + r_in).min(h - 1);
        let y_up = y.saturating_sub(1);
        let y_dn = (y + 1).min(h - 1);

        for (x, dst) in row.iter_mut().enumerate() {
            let h0 = heights[y * w + x];

            let ox0 = x.saturating_sub(r_out);
            let ox1 = (x + r_out).min(w - 1);
            let outer_sum = rect_sum(ox0, oy0, ox1, oy1);
            let outer_cnt = (ox1 - ox0 + 1) * (oy1 - oy0 + 1);

            let (win_sum, win_cnt) = if r_in > 0 {
                let ix0 = x.saturating_sub(r_in);
                let ix1 = (x + r_in).min(w - 1);
                let inner_sum = rect_sum(ix0, iy0, ix1, iy1);
                let inner_cnt = (ix1 - ix0 + 1) * (iy1 - iy0 + 1);
                if outer_cnt > inner_cnt {
                    (outer_sum - inner_sum, outer_cnt - inner_cnt)
                } else {
                    (outer_sum, outer_cnt)
                }
            } else if outer_cnt > 1 {
                (outer_sum - h0 as f64, outer_cnt - 1)
            } else {
                (outer_sum, outer_cnt)
            };

            let mean_nb = win_sum / win_cnt.max(1) as f64;
            let tpi_v = (h0 as f64 - mean_nb) as f32;

            // Riley (1999) TRI = sqrt(sum_{(nx,ny) in 8-neighbors} (h_nb - h0)^2)
            let x_lt = x.saturating_sub(1);
            let x_rt = (x + 1).min(w - 1);
            let nbs = [
                heights[y_up * w + x_lt],
                heights[y_up * w + x],
                heights[y_up * w + x_rt],
                heights[y * w + x_lt],
                heights[y * w + x_rt],
                heights[y_dn * w + x_lt],
                heights[y_dn * w + x],
                heights[y_dn * w + x_rt],
            ];
            let mut sq_sum = 0.0f32;
            for nb in nbs {
                let d = nb - h0;
                sq_sum += d * d;
            }
            let tri_v = sq_sum.sqrt();

            *dst = [tpi_v, tri_v];
        }
    });

    let mut tpi = Vec::with_capacity(n);
    let mut tri = Vec::with_capacity(n);
    let mut tpi_sum = 0.0f64;
    let mut tri_sum = 0.0f64;
    for [tv, rv] in pairs {
        tpi.push(tv);
        tri.push(rv);
        tpi_sum += tv as f64;
        tri_sum += rv as f64;
    }

    let mean_tpi = tpi_sum / n as f64;
    let var_tpi = tpi
        .iter()
        .map(|&v| {
            let d = v as f64 - mean_tpi;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let tpi_std = var_tpi.sqrt() as f32;
    let mean_tri = (tri_sum / n as f64) as f32;

    let mut ridge_cells = 0usize;
    let mut valley_cells = 0usize;
    if tpi_std > 1e-4 {
        for &v in &tpi {
            if v > tpi_std {
                ridge_cells += 1;
            } else if v < -tpi_std {
                valley_cells += 1;
            }
        }
    }

    TpiField {
        width: w,
        height: h,
        tpi,
        tri,
        mean_tri,
        tpi_std,
        ridge_pct: (ridge_cells as f32 * 100.0) / n as f32,
        valley_pct: (valley_cells as f32 * 100.0) / n as f32,
    }
}

/// Procedural selector generating a normalized `[0.0, 1.0]` Weiss (2001) TPI landform mask
/// (`Both`, `Ridge`, or `Valley`) plus full `TpiField` & Riley (1999) TRI statistics.
pub fn mask_tpi(hf: &HeightField, cfg: TpiConfig) -> (MaskField, TpiField) {
    let field = compute_tpi(hf, cfg);
    let scale = (field.tpi_std * 2.5).max(1e-3);
    let values = field
        .tpi
        .iter()
        .map(|&v| match cfg.mode {
            TpiMode::Both => (0.5 + 0.5 * (v / scale).clamp(-1.0, 1.0)).clamp(0.0, 1.0),
            TpiMode::Ridge => (v / scale).clamp(0.0, 1.0),
            TpiMode::Valley => (-v / scale).clamp(0.0, 1.0),
        })
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Configuration for Rothermel (1972) slope-wind coupled wildfire spread hazard (`mask_wildfire`).
#[derive(Debug, Clone, Copy)]
pub struct WildfireConfig {
    /// Meteorological direction wind is blowing **FROM** in degrees:
    /// `0°` = North (`-Z`), `90°` = East (`+X`), `180°` = South (`+Z`), `270°` = West (`-X`).
    pub azimuth_deg: f32,
    /// Mid-flame / 10 m wind speed $U$ in m/s (`>= 0`, default `15.0`).
    pub wind_speed_ms: f32,
    /// Fuel dryness factor in `[0.05, 1.0]` (`1.0` = bone-dry chaparral/timber; default `0.7`).
    pub dryness: f32,
}

impl Default for WildfireConfig {
    fn default() -> Self {
        Self {
            azimuth_deg: 270.0,
            wind_speed_ms: 15.0,
            dryness: 0.7,
        }
    }
}

/// Rothermel (1972) slope-wind coupled wildfire spread hazard field & summary statistics.
#[derive(Debug, Clone)]
pub struct WildfireField {
    pub width: usize,
    pub height: usize,
    /// Normalized `[0.0, 1.0]` wildfire spread risk per cell (`0.0` on water).
    pub hazard: Vec<f32>,
    /// Raw Rothermel dimensionless spread-rate multiplier per cell.
    pub ros_index: Vec<f32>,
    /// Spatial mean wildfire hazard across land cells in `[0.0, 1.0]`.
    pub mean_hazard: f32,
    /// Percentage of land cells at high wildfire risk (`hazard >= 0.60`).
    pub high_risk_pct: f32,
    /// Percentage of land cells at extreme wildfire risk (`hazard >= 0.80`).
    pub extreme_risk_pct: f32,
}

/// Computes Rothermel (1972) physical slope-wind coupled wildfire spread hazard combining
/// the slope preheating term ($\phi_s \propto \tan^2\beta$), upslope wind-alignment coupling
/// ($\phi_w \propto U^{1.5}\max(0, \cos\Delta\theta)$), and local fuel dryness/exposure.
#[inline(never)]
pub fn compute_wildfire_risk(hf: &HeightField, cfg: WildfireConfig) -> WildfireField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return WildfireField {
            width: w,
            height: h,
            hazard: vec![0.0; n],
            ros_index: vec![0.0; n],
            mean_hazard: 0.0,
            high_risk_pct: 0.0,
            extreme_risk_pct: 0.0,
        };
    }

    let sea = hf.scale.sea_level_m;
    let (lo_h, hi_h) = hf.elevation_range();
    let h_span = (hi_h - lo_h).max(1.0);
    let dryness = cfg.dryness.clamp(0.05, 1.0);
    let u_ms = cfg.wind_speed_ms.clamp(0.0, 60.0);
    let phi_w_mag = 0.045 * u_ms.powf(1.5);

    // Wind travel vector `w_to` (direction fire is pushed TOWARD, opposite to meteorological wind-FROM):
    // Wind-FROM = (sin(az), -cos(az)) => Wind-TO = (-sin(az), +cos(az))
    // e.g. West wind (az=270°) pushes fire toward +X East (1, 0).
    let az_rad = cfg.azimuth_deg.to_radians();
    let w_to_x = -az_rad.sin();
    let w_to_y = az_rad.cos();

    let cell_m = hf.cell_size_m().max(0.25);
    let heights = hf.combined_heights();
    let mut pairs = vec![[0.0f32; 2]; n];

    par_for_each_row_mut(&mut pairs, w, |y, row| {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let dy_m = ((y1 - y0).max(1) as f32) * cell_m;
        for (x, dst) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let z = heights[i];
            if !z.is_finite() || z <= sea || hf.lake[i] > 0.25 || hf.river_depth[i] > 0.35 {
                *dst = [0.0, 0.0];
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let dx_m = ((x1 - x0).max(1) as f32) * cell_m;
            // Local uphill terrain gradient vector (dh/dx, dh/dy)
            let gx = (heights[y * w + x1] - heights[y * w + x0]) / dx_m;
            let gy = (heights[y1 * w + x] - heights[y0 * w + x]) / dy_m;
            let tan_b = gx.hypot(gy);

            // 1. Rothermel (1972) slope preheating term: phi_s ~ tan^2(beta)
            let phi_s = 4.2 * (tan_b * tan_b).min(3.5);

            // 2. Upslope wind-alignment coupling: max(0, cos(delta_theta)) between wind push and uphill grad
            let (upslope_align, wind_align_w) = if tan_b > 0.015 {
                let cos_dt = (w_to_x * gx + w_to_y * gy) / tan_b;
                let pos_cos = cos_dt.max(0.0);
                // Upslope windward runs ignite rapidly; leeward downslope backing fires are sheltered
                (pos_cos, 0.12 + 0.88 * pos_cos)
            } else {
                (0.0, 0.35)
            };
            let phi_w = phi_w_mag * wind_align_w * (1.0 + 1.6 * tan_b.min(1.2) * upslope_align);

            // 3. Dryness & upper-slope exposure modulation
            let elev_norm = ((z - lo_h) / h_span).clamp(0.0, 1.0);
            let dry_mod = dryness * (0.85 + 0.15 * elev_norm);

            let ros = dry_mod * (1.0 + phi_s + phi_w);
            // Smooth strictly monotonic rational normalization to [0, 1]
            let haz = (ros / (ros + 2.8)).clamp(0.0, 1.0);
            *dst = [haz, ros];
        }
    });

    let mut hazard = Vec::with_capacity(n);
    let mut ros_index = Vec::with_capacity(n);
    let mut haz_sum = 0.0f64;
    let mut land_cells = 0usize;
    let mut high_cells = 0usize;
    let mut extreme_cells = 0usize;

    for (i, [haz, ros]) in pairs.into_iter().enumerate() {
        hazard.push(haz);
        ros_index.push(ros);
        let z = heights[i];
        if z.is_finite() && z > sea && hf.lake[i] <= 0.25 && hf.river_depth[i] <= 0.35 {
            land_cells += 1;
            haz_sum += haz as f64;
            if haz >= 0.60 {
                high_cells += 1;
            }
            if haz >= 0.80 {
                extreme_cells += 1;
            }
        }
    }

    let denom = land_cells.max(1) as f32;
    WildfireField {
        width: w,
        height: h,
        hazard,
        ros_index,
        mean_hazard: (haz_sum / land_cells.max(1) as f64) as f32,
        high_risk_pct: (high_cells as f32 * 100.0) / denom,
        extreme_risk_pct: (extreme_cells as f32 * 100.0) / denom,
    }
}

/// Procedural selector computing a normalized `[0.0, 1.0]` Rothermel (1972) slope-wind coupled
/// wildfire spread risk mask plus full `WildfireField` hazard statistics.
pub fn mask_wildfire(hf: &HeightField, cfg: WildfireConfig) -> (MaskField, WildfireField) {
    let field = compute_wildfire_risk(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.hazard.clone(),
    };
    (mask, field)
}

/// Configuration for the USDA/FAO Revised Universal Soil Loss Equation (`mask_soil_erosion` / RUSLE).
///
/// Computes $A = R \cdot K \cdot LS \cdot C \cdot P$ in $\text{t}\cdot\text{ha}^{-1}\cdot\text{yr}^{-1}$
/// using Moore & Burch (1986) MFD slope-length & steepness factor:
/// $$LS = \left(\frac{a}{22.13}\right)^{0.4} \cdot \left(\frac{\sin\beta}{0.0896}\right)^{1.3}$$
#[derive(Debug, Clone, Copy)]
pub struct RusleConfig {
    /// Rainfall-runoff erosivity factor $R$ (MJ·mm/(ha·h·yr), default `250.0`).
    pub r_factor: f32,
    /// Soil erodibility factor $K$ (default `0.28`).
    pub k_factor: f32,
    /// Cover-management factor $C \in [0, 1]$ (default `0.15`).
    pub c_factor: f32,
    /// Conservation support-practice factor $P \in [0, 1]$ (default `1.0`).
    pub p_factor: f32,
    /// Severe soil-loss threshold in $\text{t}\cdot\text{ha}^{-1}\cdot\text{yr}^{-1}$ (default `25.0`).
    pub severe_threshold: f32,
}

impl Default for RusleConfig {
    fn default() -> Self {
        Self {
            r_factor: 250.0,
            k_factor: 0.28,
            c_factor: 0.15,
            p_factor: 1.0,
            severe_threshold: 25.0,
        }
    }
}

/// Physical USDA/FAO RUSLE soil-loss field & summary statistics.
#[derive(Debug, Clone)]
pub struct RusleField {
    pub width: usize,
    pub height: usize,
    /// Predicted annual soil loss $A$ in $\text{t}\cdot\text{ha}^{-1}\cdot\text{yr}^{-1}$ per cell (`0.0` on water).
    pub loss_t_ha_yr: Vec<f32>,
    /// Moore & Burch (1986) dimensionless topographic $LS$ factor per cell.
    pub ls_factor: Vec<f32>,
    /// Mean annual soil loss across dry land cells ($\text{t}\cdot\text{ha}^{-1}\cdot\text{yr}^{-1}$).
    pub mean_loss_t_ha_yr: f32,
    /// Peak annual soil loss across dry land cells ($\text{t}\cdot\text{ha}^{-1}\cdot\text{yr}^{-1}$).
    pub max_loss_t_ha_yr: f32,
    /// Percentage of dry land cells exceeding `cfg.severe_threshold`.
    pub severe_erosion_pct: f32,
}

/// Computes the 2D USDA/FAO Revised Universal Soil Loss Equation (RUSLE) using Priority-Flood
/// conditioned Freeman/Quinn MFD specific upslope catchment area $a$ and Moore & Burch (1986) $LS$.
#[inline(never)]
pub fn compute_rusle(hf: &HeightField, cfg: RusleConfig) -> RusleField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return RusleField {
            width: w,
            height: h,
            loss_t_ha_yr: vec![0.0; n],
            ls_factor: vec![0.0; n],
            mean_loss_t_ha_yr: 0.0,
            max_loss_t_ha_yr: 0.0,
            severe_erosion_pct: 0.0,
        };
    }

    let twi = compute_twi(hf, TwiConfig::default());
    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;
    let rkcp = cfg.r_factor.max(0.0)
        * cfg.k_factor.max(0.0)
        * cfg.c_factor.clamp(0.0, 1.5)
        * cfg.p_factor.clamp(0.0, 1.5);
    let severe_thr = cfg.severe_threshold.max(0.1);
    let heights = hf.combined_heights();

    let mut loss_t_ha_yr = vec![0.0f32; n];
    let mut ls_factor = vec![0.0f32; n];
    let mut loss_sum = 0.0f64;
    let mut max_loss = 0.0f32;
    let mut land_cells = 0usize;
    let mut severe_cells = 0usize;

    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let dy_m = ((y1 - y0).max(1) as f32) * cell_m;
        let ru = &heights[y0 * w..(y0 + 1) * w];
        let rc = &heights[y * w..(y + 1) * w];
        let rd = &heights[y1 * w..(y1 + 1) * w];
        let lk_row = &hf.lake[y * w..(y + 1) * w];
        let ca_row = &twi.specific_catchment_m[y * w..(y + 1) * w];
        let ls_row = &mut ls_factor[y * w..(y + 1) * w];
        let lo_row = &mut loss_t_ha_yr[y * w..(y + 1) * w];
        for (x, ((((&z, &lk), &ca), ls_out), lo_out)) in rc
            .iter()
            .zip(lk_row)
            .zip(ca_row)
            .zip(ls_row)
            .zip(lo_row)
            .enumerate()
        {
            if !z.is_finite() || z <= sea || lk > 0.25 {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let dx_m = ((x1 - x0).max(1) as f32) * cell_m;
            let gx = (rc.get(x1).copied().unwrap_or(z) - rc.get(x0).copied().unwrap_or(z)) / dx_m;
            let gy = (rd.get(x).copied().unwrap_or(z) - ru.get(x).copied().unwrap_or(z)) / dy_m;
            let tan_b = gx.hypot(gy);
            let sin_b = tan_b / (1.0 + tan_b * tan_b).sqrt();

            let a_m = ca.max(0.0);
            let ls = if a_m > 0.0 && sin_b > 1e-6 {
                (a_m / 22.13).powf(0.4) * (sin_b / 0.0896).powf(1.3)
            } else {
                0.0
            };
            let loss = if ls.is_finite() { rkcp * ls } else { 0.0 };
            *ls_out = ls;
            *lo_out = loss;

            land_cells += 1;
            loss_sum += loss as f64;
            if loss > max_loss {
                max_loss = loss;
            }
            if loss >= severe_thr {
                severe_cells += 1;
            }
        }
    }

    let denom = land_cells.max(1) as f32;
    RusleField {
        width: w,
        height: h,
        loss_t_ha_yr,
        ls_factor,
        mean_loss_t_ha_yr: (loss_sum / land_cells.max(1) as f64) as f32,
        max_loss_t_ha_yr: max_loss,
        severe_erosion_pct: (severe_cells as f32 * 100.0) / denom,
    }
}

/// Procedural selector generating a normalized `[0.0, 1.0]` soil-erosion risk mask
/// (`loss / (loss + severe_threshold)`) plus full USDA/FAO RUSLE physical metrics.
pub fn mask_soil_erosion(hf: &HeightField, cfg: RusleConfig) -> (MaskField, RusleField) {
    let field = compute_rusle(hf, cfg);
    let thr = cfg.severe_threshold.max(0.1);
    let values = field
        .loss_t_ha_yr
        .iter()
        .map(|&a| (a / (a + thr)).clamp(0.0, 1.0))
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Configuration for Zakšek et al. (2011) Horizon Sky-View Factor (`mask_svf`).
///
/// Computes diffuse sky openness $\text{SVF} = 1 - \frac{1}{N}\sum_{i=1}^{N}\sin(\max(0, \gamma_i))$
/// across `azimuths` compass directions up to `radius_m` (zero directional hillshade bias).
#[derive(Debug, Clone, Copy)]
pub struct SvfConfig {
    /// Number of compass horizon search directions (`4..=32`, typically `8` or `16`, default `16`).
    pub azimuths: usize,
    /// Maximum horizon search radius in meters (default `200.0`).
    pub radius_m: f32,
    /// SVF threshold below which cells are classified as enclosed canyons/pits (default `0.75`).
    pub enclosed_threshold: f32,
}

impl Default for SvfConfig {
    fn default() -> Self {
        Self {
            azimuths: 16,
            radius_m: 200.0,
            enclosed_threshold: 0.75,
        }
    }
}

/// Physical Zakšek et al. (2011) Sky-View Factor field & summary metrics.
#[derive(Debug, Clone)]
pub struct SvfField {
    pub width: usize,
    pub height: usize,
    /// Diffuse sky-view factor in `[0.0, 1.0]` per cell (`1.0` = open flat/peak, `0.0` = deep pit).
    pub svf: Vec<f32>,
    /// Spatial mean SVF across all cells.
    pub mean_svf: f32,
    /// Minimum SVF observed across the terrain.
    pub min_svf: f32,
    /// Percentage of cells with `svf < cfg.enclosed_threshold`.
    pub enclosed_pct: f32,
}

/// Computes Zakšek et al. (2011) exact horizon Sky-View Factor:
/// `SVF = 1 - (1/N) * sum_{i=1..N} sin(max(0, gamma_i))` using exact `sin(atan(s)) = s / sqrt(1 + s^2)`.
#[inline(never)]
pub fn compute_svf(hf: &HeightField, cfg: SvfConfig) -> SvfField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return SvfField {
            width: w,
            height: h,
            svf: vec![1.0; n],
            mean_svf: 1.0,
            min_svf: 1.0,
            enclosed_pct: 0.0,
        };
    }

    let n_az = cfg.azimuths.clamp(4, 32);
    let cell_m = hf.cell_size_m().max(0.25);
    let radius_m = cfg.radius_m.clamp(cell_m, hf.scale.world_size_m.max(cell_m));
    let max_cells = (radius_m / cell_m).max(1.0);
    let enclosed_thr = cfg.enclosed_threshold.clamp(0.05, 0.99);

    let dirs: Vec<[f32; 2]> = (0..n_az)
        .map(|k| {
            let ang = (k as f32 / n_az as f32) * std::f32::consts::TAU;
            [ang.cos(), ang.sin()]
        })
        .collect();

    // Near-dense, far-progressive radial step schedule
    let mut steps: Vec<f32> = Vec::with_capacity(28);
    let mut s = 1.0f32;
    while s <= max_cells {
        steps.push(s);
        s += (s * 0.28).max(1.0);
    }
    if steps.last().copied().unwrap_or(0.0) < max_cells {
        steps.push(max_cells);
    }

    let raw_h = hf.combined_heights();
    let heights: Vec<f32> = raw_h
        .iter()
        .map(|&z| if z.is_finite() { z } else { 0.0 })
        .collect();

    let mut svf = vec![1.0f32; n];
    let inv_az = 1.0 / n_az as f32;
    let max_xf = (w - 1) as f32;
    let max_yf = (h - 1) as f32;
    let dirs_ref = &dirs;
    let steps_ref = &steps;

    par_for_each_row_mut(&mut svf, w, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let h0 = heights[y * w + x];
            let mut sin_sum = 0.0f32;
            for &[dx, dy] in dirs_ref {
                let mut max_tan = 0.0f32;
                for &sc in steps_ref {
                    let fx = x as f32 + dx * sc;
                    let fy = y as f32 + dy * sc;
                    if fx < 0.0 || fy < 0.0 || fx > max_xf || fy > max_yf {
                        break;
                    }
                    let x0 = (fx.floor() as usize).min(w - 1);
                    let y0 = (fy.floor() as usize).min(h - 1);
                    let x1 = (x0 + 1).min(w - 1);
                    let y1 = (y0 + 1).min(h - 1);
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let hs = heights[y0 * w + x0] * (1.0 - tx) * (1.0 - ty)
                        + heights[y0 * w + x1] * tx * (1.0 - ty)
                        + heights[y1 * w + x0] * (1.0 - tx) * ty
                        + heights[y1 * w + x1] * tx * ty;
                    let dz = hs - h0;
                    if dz > 0.0 {
                        let t = dz / (sc * cell_m);
                        if t > max_tan {
                            max_tan = t;
                        }
                    }
                }
                if max_tan > 0.0 {
                    sin_sum += max_tan / (1.0 + max_tan * max_tan).sqrt();
                }
            }
            *dst = (1.0 - sin_sum * inv_az).clamp(0.0, 1.0);
        }
    });

    let mut sum = 0.0f64;
    let mut min_v = 1.0f32;
    let mut enclosed = 0usize;
    for &v in &svf {
        sum += v as f64;
        if v < min_v {
            min_v = v;
        }
        if v < enclosed_thr {
            enclosed += 1;
        }
    }

    SvfField {
        width: w,
        height: h,
        svf,
        mean_svf: (sum / n as f64) as f32,
        min_svf: min_v,
        enclosed_pct: (enclosed as f32 * 100.0) / n as f32,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` Zakšek et al. (2011) Sky-View Factor mask
/// plus full `SvfField` openness statistics.
pub fn mask_svf(hf: &HeightField, cfg: SvfConfig) -> (MaskField, SvfField) {
    let field = compute_svf(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.svf.clone(),
    };
    (mask, field)
}

/// Output mode for Yokoyama et al. (2002) Topographic Openness (`mask_openness`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpennessMode {
    /// Positive openness $\Phi_L$ (mean zenith angle: highlights ridges, crater rims & convex crests).
    Positive,
    /// Negative openness $\Psi_L$ (mean nadir angle: highlights gullies, faults & incised canyons).
    Negative,
    /// Differential openness $\Phi_L - \Psi_L$ (convexity vs concavity RRIM contrast).
    Diff,
}

impl OpennessMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "positive" | "pos" | "phi" => Some(Self::Positive),
            "negative" | "neg" | "psi" => Some(Self::Negative),
            "diff" | "delta" | "both" => Some(Self::Diff),
            _ => None,
        }
    }
}

/// Configuration for Yokoyama et al. (2002) Positive & Negative Topographic Openness (`mask_openness`).
#[derive(Debug, Clone, Copy)]
pub struct OpennessConfig {
    /// Output mask mode (`Positive`, `Negative`, or `Diff`).
    pub mode: OpennessMode,
    /// Maximum horizon lookup radius $L$ in meters (default `200.0`).
    pub radius_m: f32,
    /// Number of compass azimuth directions (`4..=32`, default `8`).
    pub azimuths: usize,
}

impl Default for OpennessConfig {
    fn default() -> Self {
        Self {
            mode: OpennessMode::Positive,
            radius_m: 200.0,
            azimuths: 8,
        }
    }
}

/// Yokoyama et al. (2002) Positive ($\Phi_L$) and Negative ($\Psi_L$) Topographic Openness field.
#[derive(Debug, Clone)]
pub struct OpennessField {
    pub width: usize,
    pub height: usize,
    /// Positive openness $\Phi_L = 90^\circ - \overline{\beta}_{D,L}$ in degrees per cell.
    pub pos_deg: Vec<f32>,
    /// Negative openness $\Psi_L = 90^\circ + \overline{\delta}_{D,L}$ in degrees per cell.
    pub neg_deg: Vec<f32>,
    /// Spatial mean positive openness in degrees (`90.0°` on flat plane).
    pub mean_pos_deg: f32,
    /// Spatial mean negative openness in degrees (`90.0°` on flat plane).
    pub mean_neg_deg: f32,
}

/// Computes Yokoyama et al. (2002) Positive ($\Phi_L$, mean zenith angle) and Negative ($\Psi_L$,
/// mean nadir angle) Topographic Openness across `azimuths` directions up to `radius_m`.
#[inline(never)]
pub fn compute_openness(hf: &HeightField, cfg: OpennessConfig) -> OpennessField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return OpennessField {
            width: w,
            height: h,
            pos_deg: vec![90.0; n],
            neg_deg: vec![90.0; n],
            mean_pos_deg: 90.0,
            mean_neg_deg: 90.0,
        };
    }

    let n_az = cfg.azimuths.clamp(4, 32);
    let cell_m = hf.cell_size_m().max(0.25);
    let radius_m = cfg.radius_m.clamp(cell_m, hf.scale.world_size_m.max(cell_m));
    let max_cells = (radius_m / cell_m).max(1.0);

    let dirs: Vec<[f32; 2]> = (0..n_az)
        .map(|k| {
            let ang = (k as f32 / n_az as f32) * std::f32::consts::TAU;
            [ang.cos(), ang.sin()]
        })
        .collect();
    let mut steps: Vec<f32> = Vec::with_capacity(28);
    let mut s = 1.0f32;
    while s <= max_cells {
        steps.push(s);
        s += (s * 0.28).max(1.0);
    }
    if steps.last().copied().unwrap_or(0.0) < max_cells {
        steps.push(max_cells);
    }

    let raw_h = hf.combined_heights();
    let heights: Vec<f32> = raw_h
        .iter()
        .map(|&z| if z.is_finite() { z } else { 0.0 })
        .collect();

    let mut pairs = vec![[90.0f32; 2]; n];
    let max_xf = (w - 1) as f32;
    let max_yf = (h - 1) as f32;
    let dirs_ref = &dirs;
    let steps_ref = &steps;

    par_for_each_row_mut(&mut pairs, w, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let h0 = heights[y * w + x];
            let mut phi_sum = 0.0f32;
            let mut psi_sum = 0.0f32;
            let mut valid = 0u32;

            for &[dx, dy] in dirs_ref {
                let mut max_tan = f32::NEG_INFINITY;
                let mut min_tan = f32::INFINITY;
                for &sc in steps_ref {
                    let fx = x as f32 + dx * sc;
                    let fy = y as f32 + dy * sc;
                    if fx < 0.0 || fy < 0.0 || fx > max_xf || fy > max_yf {
                        break;
                    }
                    let x0 = (fx.floor() as usize).min(w - 1);
                    let y0 = (fy.floor() as usize).min(h - 1);
                    let x1 = (x0 + 1).min(w - 1);
                    let y1 = (y0 + 1).min(h - 1);
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let hs = heights[y0 * w + x0] * (1.0 - tx) * (1.0 - ty)
                        + heights[y0 * w + x1] * tx * (1.0 - ty)
                        + heights[y1 * w + x0] * (1.0 - tx) * ty
                        + heights[y1 * w + x1] * tx * ty;
                    let t = (hs - h0) / (sc * cell_m);
                    if t > max_tan {
                        max_tan = t;
                    }
                    if t < min_tan {
                        min_tan = t;
                    }
                }
                if max_tan.is_finite() && min_tan.is_finite() {
                    phi_sum += 90.0 - max_tan.atan().to_degrees();
                    psi_sum += 90.0 + min_tan.atan().to_degrees();
                    valid += 1;
                }
            }
            if valid > 0 {
                let inv = 1.0 / valid as f32;
                *dst = [phi_sum * inv, psi_sum * inv];
            } else {
                *dst = [90.0, 90.0];
            }
        }
    });

    let mut pos_deg = Vec::with_capacity(n);
    let mut neg_deg = Vec::with_capacity(n);
    let mut pos_sum = 0.0f64;
    let mut neg_sum = 0.0f64;
    for [p, q] in pairs {
        pos_deg.push(p);
        neg_deg.push(q);
        pos_sum += p as f64;
        neg_sum += q as f64;
    }

    OpennessField {
        width: w,
        height: h,
        pos_deg,
        neg_deg,
        mean_pos_deg: (pos_sum / n as f64) as f32,
        mean_neg_deg: (neg_sum / n as f64) as f32,
    }
}

/// Procedural selector computing a normalized `[0.0, 1.0]` Yokoyama (2002) Topographic Openness
/// mask (`Positive`, `Negative`, or `Diff`) plus physical mean zenith/nadir angle metrics.
pub fn mask_openness(hf: &HeightField, cfg: OpennessConfig) -> (MaskField, OpennessField) {
    let field = compute_openness(hf, cfg);
    let values: Vec<f32> = field
        .pos_deg
        .iter()
        .zip(field.neg_deg.iter())
        .map(|(&p, &q)| match cfg.mode {
            OpennessMode::Positive => ((p - 45.0) / 90.0).clamp(0.0, 1.0),
            OpennessMode::Negative => ((q - 45.0) / 90.0).clamp(0.0, 1.0),
            OpennessMode::Diff => (0.5 + (p - q) / 120.0).clamp(0.0, 1.0),
        })
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Differential-geometry curvature family for Zevenbergen & Thorne (1987) (`mask_curvature` / `mask_curvature_zt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurvatureKind {
    /// Profile curvature along steepest slope (flow acceleration/deceleration & erosion vs deposition).
    Profile,
    /// Plan (contour) curvature perpendicular to slope (overland flow convergence vs divergence).
    Plan,
    /// Exact mean surface curvature $H = \frac{1}{2}(\kappa_1 + \kappa_2)$ ($\text{m}^{-1}$).
    Mean,
    /// Exact Gaussian surface curvature $K = \kappa_1 \kappa_2$ ($\text{m}^{-2}$).
    Gaussian,
}

impl CurvatureKind {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "profile" | "prof" => Some(Self::Profile),
            "plan" | "planform" | "contour" => Some(Self::Plan),
            "mean" | "h" => Some(Self::Mean),
            "gaussian" | "gauss" | "k" => Some(Self::Gaussian),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Profile => "profile",
            Self::Plan => "plan",
            Self::Mean => "mean",
            Self::Gaussian => "gaussian",
        }
    }
}

/// Configuration for Zevenbergen & Thorne (1987) exact 2nd-order differential terrain curvature.
#[derive(Debug, Clone, Copy)]
pub struct CurvatureZtConfig {
    /// Curvature metric (`Profile`, `Plan`, `Mean`, or `Gaussian`).
    pub kind: CurvatureKind,
    /// Contrast gain for `[0.0, 1.0]` mask normalization (default `1.0`).
    pub gain: f32,
}

impl Default for CurvatureZtConfig {
    fn default() -> Self {
        Self {
            kind: CurvatureKind::Mean,
            gain: 1.0,
        }
    }
}

/// Physical Zevenbergen & Thorne (1987) differential curvature field & summary metrics.
#[derive(Debug, Clone)]
pub struct CurvatureZtField {
    pub width: usize,
    pub height: usize,
    pub kind: CurvatureKind,
    /// Raw physical curvature per cell (`m^-1` for profile/plan/mean, `m^-2` for gaussian).
    pub curv: Vec<f32>,
    /// Spatial mean curvature across interior cells.
    pub mean_curv: f32,
    /// Spatial standard deviation of curvature across interior cells.
    pub std_curv: f32,
    /// Percentage of interior cells with positive curvature (`curv > 1e-7`).
    pub convex_pct: f32,
    /// Percentage of interior cells with negative curvature (`curv < -1e-7`).
    pub concave_pct: f32,
}

/// Computes exact 2nd-order differential terrain curvature (Zevenbergen & Thorne 1987 / Shary 1995)
/// from 3×3 local quadratic surface fitting (`Profile`, `Plan`, `Mean`, or `Gaussian`).
#[inline(never)]
pub fn compute_curvature_zt(hf: &HeightField, cfg: CurvatureZtConfig) -> CurvatureZtField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 {
        return CurvatureZtField {
            width: w,
            height: h,
            kind: cfg.kind,
            curv: vec![0.0; n],
            mean_curv: 0.0,
            std_curv: 0.0,
            convex_pct: 0.0,
            concave_pct: 0.0,
        };
    }

    let l = hf.cell_size_m().max(0.25) as f64;
    let inv_2l = 1.0 / (2.0 * l);
    let inv_l2 = 1.0 / (l * l);
    let inv_4l2 = 1.0 / (4.0 * l * l);
    let heights = hf.combined_heights();
    let mut curv = vec![0.0f32; n];

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    let mut pos_cells = 0usize;
    let mut neg_cells = 0usize;

    for y in 1..h - 1 {
        let rm = (y - 1) * w;
        let r0 = y * w;
        let rp = (y + 1) * w;
        for x in 1..w - 1 {
            let z1 = heights[rm + x - 1] as f64;
            let z2 = heights[rm + x] as f64;
            let z3 = heights[rm + x + 1] as f64;
            let z4 = heights[r0 + x - 1] as f64;
            let z5 = heights[r0 + x] as f64;
            let z6 = heights[r0 + x + 1] as f64;
            let z7 = heights[rp + x - 1] as f64;
            let z8 = heights[rp + x] as f64;
            let z9 = heights[rp + x + 1] as f64;
            if !(z1.is_finite()
                && z2.is_finite()
                && z3.is_finite()
                && z4.is_finite()
                && z5.is_finite()
                && z6.is_finite()
                && z7.is_finite()
                && z8.is_finite()
                && z9.is_finite())
            {
                continue;
            }
            let p = (z6 - z4) * inv_2l;
            let q = (z8 - z2) * inv_2l;
            let r = (z4 - 2.0 * z5 + z6) * inv_l2;
            let t = (z2 - 2.0 * z5 + z8) * inv_l2;
            let s = (z9 - z7 - z3 + z1) * inv_4l2;
            let p2 = p * p;
            let q2 = q * q;
            let g2 = p2 + q2;
            let w1 = 1.0 + g2;
            let w_sqrt = w1.sqrt();

            let val = match cfg.kind {
                CurvatureKind::Profile => {
                    if g2 > 1e-12 {
                        (r * p2 + 2.0 * s * p * q + t * q2) / (g2 * w1 * w_sqrt)
                    } else {
                        0.0
                    }
                }
                CurvatureKind::Plan => {
                    if g2 > 1e-12 {
                        (r * q2 - 2.0 * s * p * q + t * p2) / (g2 * w_sqrt)
                    } else {
                        0.0
                    }
                }
                CurvatureKind::Mean => {
                    ((1.0 + q2) * r - 2.0 * p * q * s + (1.0 + p2) * t) / (2.0 * w1 * w_sqrt)
                }
                CurvatureKind::Gaussian => (r * t - s * s) / (w1 * w1),
            };
            let vf = if val.is_finite() { val } else { 0.0 };
            curv[r0 + x] = vf as f32;
            sum += vf;
            sum_sq += vf * vf;
            count += 1;
            if vf > 1e-9 {
                pos_cells += 1;
            } else if vf < -1e-9 {
                neg_cells += 1;
            }
        }
    }

    let nf = count.max(1) as f64;
    let mean = sum / nf;
    let var = (sum_sq / nf - mean * mean).max(0.0);

    CurvatureZtField {
        width: w,
        height: h,
        kind: cfg.kind,
        curv,
        mean_curv: mean as f32,
        std_curv: var.sqrt() as f32,
        convex_pct: (pos_cells as f32 * 100.0) / count.max(1) as f32,
        concave_pct: (neg_cells as f32 * 100.0) / count.max(1) as f32,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` normalized Zevenbergen & Thorne (1987) curvature
/// mask (`0.5` = zero curvature) plus full physical `CurvatureZtField` statistics.
pub fn mask_curvature_zt(hf: &HeightField, cfg: CurvatureZtConfig) -> (MaskField, CurvatureZtField) {
    let field = compute_curvature_zt(hf, cfg);
    let gain = cfg.gain.clamp(0.05, 50.0);
    let scale = (field.std_curv * 2.0).max(1e-6);
    let values = field
        .curv
        .iter()
        .map(|&c| (0.5 + 0.5 * ((c / scale) * gain).tanh()).clamp(0.0, 1.0))
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Configuration for $O(N)$ exact 2D Euclidean distance-to-stream / riparian buffer mask
/// (`mask_distance_to_stream`).
#[derive(Debug, Clone, Copy)]
pub struct StreamDistanceConfig {
    /// Upstream flow accumulation threshold (cells) defining active stream channels (default `120.0`).
    pub flow_threshold: f32,
    /// Optional explicit water surface elevation (m); cells at or below are treated as water seeds.
    pub water_level_m: Option<f32>,
    /// Maximum riparian buffer distance in meters used for `[0, 1]` normalization & `riparian_pct` (default `300.0`).
    pub max_dist_m: f32,
    /// When `true` (default), stream cells = `1.0` tapering linearly to `0.0` at `max_dist_m`;
    /// when `false`, stream cells = `0.0` rising linearly to `1.0` at `max_dist_m`.
    pub invert: bool,
}

impl Default for StreamDistanceConfig {
    fn default() -> Self {
        Self {
            flow_threshold: 120.0,
            water_level_m: None,
            max_dist_m: 300.0,
            invert: true,
        }
    }
}

/// Exact 2D Euclidean distance-to-stream field & riparian buffer metrics.
#[derive(Debug, Clone)]
pub struct StreamDistanceField {
    pub width: usize,
    pub height: usize,
    /// Exact Euclidean distance in meters from each cell to the nearest stream/water seed.
    pub dist_m: Vec<f32>,
    /// Mean distance to nearest stream across the entire terrain in meters.
    pub mean_dist_m: f32,
    /// Percentage of cells within `cfg.max_dist_m` of a stream/water body (`0.0..=100.0`).
    pub riparian_pct: f32,
    /// Number of detected stream / water seed cells.
    pub stream_cells: usize,
}

const EDT_INF: f64 = 1.0e18;

/// Felzenszwalb & Huttenlocher (2012) exact $O(n)$ 1D parabolic lower-envelope squared distance transform.
fn edt_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let qf = q as f64;
        let fq = f[q];
        let mut s = loop {
            let vk = v[k];
            let vf = vk as f64;
            let cand = ((fq + qf * qf) - (f[vk] + vf * vf)) / (2.0 * (qf - vf));
            if cand <= z[k] && k > 0 {
                k -= 1;
            } else {
                break cand;
            }
        };
        if !s.is_finite() {
            s = f64::INFINITY;
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, dst) in d.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let vk = v[k];
        let diff = qf - vk as f64;
        *dst = (diff * diff + f[vk]).min(EDT_INF);
    }
}

/// Computes exact $O(N)$ 2D Euclidean distance (meters) from every cell to the nearest active
/// stream channel or water body via separable Felzenszwalb-Huttenlocher parabolic envelopes.
#[inline(never)]
pub fn compute_distance_to_stream(hf: &HeightField, cfg: StreamDistanceConfig) -> StreamDistanceField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let max_d = cfg.max_dist_m.max(1.0);
    if w == 0 || h == 0 {
        return StreamDistanceField {
            width: w,
            height: h,
            dist_m: Vec::new(),
            mean_dist_m: 0.0,
            riparian_pct: 0.0,
            stream_cells: 0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25) as f64;
    let heights = hf.combined_heights();
    let flow_thresh = cfg.flow_threshold.max(1.0);
    let has_hydro_flow = hf.flow.iter().any(|&v| v > 1.5);

    let mut is_seed = vec![false; n];
    let mut stream_cells = 0usize;
    for i in 0..n {
        let z = heights[i];
        let by_water = hf.river_depth[i] > 0.05
            || hf.lake[i] > 0.05
            || cfg.water_level_m.is_some_and(|wl| z <= wl)
            || (cfg.water_level_m.is_none() && z <= hf.scale.sea_level_m);
        let by_flow = has_hydro_flow && hf.flow[i] >= flow_thresh;
        if by_water || by_flow {
            is_seed[i] = true;
            stream_cells += 1;
        }
    }

    // If hydrology hasn't run yet and no explicit water seeds exist, derive MFD upslope stream network
    if stream_cells == 0 && !has_hydro_flow && cfg.water_level_m.is_none() {
        let twi = compute_twi(hf, TwiConfig::default());
        let thresh_m = flow_thresh * (cell_m as f32);
        for (i, &a_m) in twi.specific_catchment_m.iter().enumerate().take(n) {
            if a_m >= thresh_m {
                is_seed[i] = true;
                stream_cells += 1;
            }
        }
    }

    if stream_cells == 0 {
        return StreamDistanceField {
            width: w,
            height: h,
            dist_m: vec![max_d; n],
            mean_dist_m: max_d,
            riparian_pct: 0.0,
            stream_cells: 0,
        };
    }

    // Pass 1: 1D EDT along every row
    let mut row_f = vec![EDT_INF; w];
    let mut row_d = vec![EDT_INF; w];
    let mut v_buf = vec![0usize; w.max(h)];
    let mut z_buf = vec![0.0f64; w.max(h) + 1];
    let mut pass1 = vec![EDT_INF; n];

    for y in 0..h {
        let r0 = y * w;
        for x in 0..w {
            row_f[x] = if is_seed[r0 + x] { 0.0 } else { EDT_INF };
        }
        edt_1d(&row_f, &mut row_d, &mut v_buf, &mut z_buf);
        pass1[r0..r0 + w].copy_from_slice(&row_d);
    }

    // Pass 2: 1D EDT along every column
    let mut col_f = vec![EDT_INF; h];
    let mut col_d = vec![EDT_INF; h];
    let mut dist_m = vec![0.0f32; n];

    for x in 0..w {
        for y in 0..h {
            col_f[y] = pass1[y * w + x];
        }
        edt_1d(&col_f, &mut col_d, &mut v_buf, &mut z_buf);
        for y in 0..h {
            dist_m[y * w + x] = (col_d[y].max(0.0).sqrt() * cell_m) as f32;
        }
    }

    let mut sum_d = 0.0f64;
    let mut in_riparian = 0usize;
    for &dm in &dist_m {
        sum_d += dm as f64;
        if dm <= max_d {
            in_riparian += 1;
        }
    }

    StreamDistanceField {
        width: w,
        height: h,
        dist_m,
        mean_dist_m: (sum_d / n.max(1) as f64) as f32,
        riparian_pct: (in_riparian as f32 * 100.0) / n.max(1) as f32,
        stream_cells,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` normalized Euclidean distance-to-stream buffer mask
/// plus full physical `StreamDistanceField` metrics.
pub fn mask_distance_to_stream(
    hf: &HeightField,
    cfg: StreamDistanceConfig,
) -> (MaskField, StreamDistanceField) {
    let field = compute_distance_to_stream(hf, cfg);
    let inv_max = 1.0 / cfg.max_dist_m.max(1.0);
    let values = field
        .dist_m
        .iter()
        .map(|&d| {
            let t = (d * inv_max).clamp(0.0, 1.0);
            if cfg.invert { 1.0 - t } else { t }
        })
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Illumination model for cartographic hillshade generation (`mask_hillshade`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HillshadeMode {
    /// Mark (1992) / USGS / Swiss 4-azimuth directional-weighted multidirectional hillshade.
    Multi,
    /// Classic Horn (1981) single-azimuth Lambertian hillshade.
    Single,
}

impl HillshadeMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "multi" | "multidirectional" | "usgs" | "swiss" => Some(Self::Multi),
            "single" | "classic" | "horn" => Some(Self::Single),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Multi => "multi",
            Self::Single => "single",
        }
    }
}

/// Configuration for USGS / Swiss multidirectional or single-azimuth cartographic hillshade (`mask_hillshade`).
#[derive(Debug, Clone, Copy)]
pub struct HillshadeConfig {
    /// Multidirectional (`Multi`, default) or classic single-azimuth (`Single`).
    pub mode: HillshadeMode,
    /// Primary sun compass azimuth in degrees clockwise from North (`315.0` = NW standard).
    pub azimuth_deg: f32,
    /// Sun elevation angle above the horizon in degrees (`0..=90`, default `45.0`).
    pub altitude_deg: f32,
    /// Vertical relief exaggeration factor (`>= 0.01`, default `1.0`).
    pub z_factor: f32,
}

impl Default for HillshadeConfig {
    fn default() -> Self {
        Self {
            mode: HillshadeMode::Multi,
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        }
    }
}

/// Cartographic hillshade intensity field & summary statistics.
#[derive(Debug, Clone)]
pub struct HillshadeField {
    pub width: usize,
    pub height: usize,
    pub mode: HillshadeMode,
    /// Normalized `[0.0, 1.0]` cartographic hillshade reflectance per cell.
    pub shade: Vec<f32>,
    /// Spatial mean hillshade reflectance across the map.
    pub mean_shade: f32,
    /// Spatial standard deviation (relief contrast metric).
    pub std_shade: f32,
    /// Percentage of cells in deep shaded aspect (`shade < 0.25`).
    pub shadowed_pct: f32,
}

/// Computes Mark (1992) / USGS 4-azimuth multidirectional or classic Horn (1981) single-azimuth
/// cartographic hillshade using 3×3 weighted finite-difference gradients.
#[inline(never)]
pub fn compute_hillshade(hf: &HeightField, cfg: HillshadeConfig) -> HillshadeField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w == 0 || h == 0 {
        return HillshadeField {
            width: w,
            height: h,
            mode: cfg.mode,
            shade: Vec::new(),
            mean_shade: 0.0,
            std_shade: 0.0,
            shadowed_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25) as f64;
    let inv_8l = (cfg.z_factor.clamp(0.01, 50.0) as f64) / (8.0 * cell_m);
    let alt_rad = (cfg.altitude_deg.clamp(0.5, 90.0) as f64).to_radians();
    let cos_alt = alt_rad.cos();
    let sin_alt = alt_rad.sin();
    let az0 = (cfg.azimuth_deg as f64).to_radians();

    // 4 canonical azimuths spaced by 45°: for default 315° => exact {225°, 270°, 315°, 360°}
    let qtr = std::f64::consts::FRAC_PI_4;
    let az_list = [az0 - 2.0 * qtr, az0 - qtr, az0, az0 + qtr];
    let sun_vecs: [(f64, f64, f64); 4] = [
        (cos_alt * az_list[0].sin(), -cos_alt * az_list[0].cos(), sin_alt),
        (cos_alt * az_list[1].sin(), -cos_alt * az_list[1].cos(), sin_alt),
        (cos_alt * az_list[2].sin(), -cos_alt * az_list[2].cos(), sin_alt),
        (cos_alt * az_list[3].sin(), -cos_alt * az_list[3].cos(), sin_alt),
    ];
    let s_single = sun_vecs[2];
    let heights = hf.combined_heights();
    let mut shade = vec![0.0f32; n];

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let z1 = heights[ym * w + xm] as f64;
            let z2 = heights[ym * w + x] as f64;
            let z3 = heights[ym * w + xp] as f64;
            let z4 = heights[y * w + xm] as f64;
            let z6 = heights[y * w + xp] as f64;
            let z7 = heights[yp * w + xm] as f64;
            let z8 = heights[yp * w + x] as f64;
            let z9 = heights[yp * w + xp] as f64;

            let dz_dx = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) * inv_8l;
            let dz_dy = ((z7 + 2.0 * z8 + z9) - (z1 + 2.0 * z2 + z3)) * inv_8l;
            let inv_n = 1.0 / (1.0 + dz_dx * dz_dx + dz_dy * dz_dy).sqrt();
            let nx = -dz_dx * inv_n;
            let ny = -dz_dy * inv_n;
            let nz = inv_n;

            let val = match cfg.mode {
                HillshadeMode::Single => {
                    (nx * s_single.0 + ny * s_single.1 + nz * s_single.2).clamp(0.0, 1.0)
                }
                HillshadeMode::Multi => {
                    // Downslope compass aspect clockwise from North (-Y):
                    // sum_{k=0..4} cos^2(aspect - az_k) == 2.0 identically!
                    let aspect = (-dz_dx).atan2(dz_dy);
                    let mut acc = 0.0f64;
                    for (k, &(sx, sy, sz)) in sun_vecs.iter().enumerate() {
                        let c = (aspect - az_list[k]).cos();
                        let wk = c * c;
                        let hk = (nx * sx + ny * sy + nz * sz).clamp(0.0, 1.0);
                        acc += wk * hk;
                    }
                    (0.5 * acc).clamp(0.0, 1.0)
                }
            };
            shade[y * w + x] = if val.is_finite() { val as f32 } else { 0.0 };
        }
    }

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut dark = 0usize;
    for &s in &shade {
        let sf = s as f64;
        sum += sf;
        sum_sq += sf * sf;
        if s < 0.25 {
            dark += 1;
        }
    }
    let nf = n.max(1) as f64;
    let mean = sum / nf;
    let var = (sum_sq / nf - mean * mean).max(0.0);

    HillshadeField {
        width: w,
        height: h,
        mode: cfg.mode,
        shade,
        mean_shade: mean as f32,
        std_shade: var.sqrt() as f32,
        shadowed_pct: (dark as f32 * 100.0) / n.max(1) as f32,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` cartographic hillshade mask (`Multi` or `Single`)
/// plus full `HillshadeField` contrast statistics.
pub fn mask_hillshade(hf: &HeightField, cfg: HillshadeConfig) -> (MaskField, HillshadeField) {
    let field = compute_hillshade(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.shade.clone(),
    };
    (mask, field)
}

/// Optimal site candidate extracted via non-maximum suppression from MCE suitability scoring.
#[derive(Debug, Clone, Copy)]
pub struct SuitabilityCandidate {
    /// Physical X coordinate in meters.
    pub x_m: f32,
    /// Physical Y coordinate in meters.
    pub y_m: f32,
    /// Normalized `[0, 1]` X coordinate.
    pub u: f32,
    /// Normalized `[0, 1]` Y coordinate.
    pub v: f32,
    /// Ground elevation at candidate site in meters.
    pub elev_m: f32,
    /// Composite MCE suitability score in `[0.0, 1.0]`.
    pub score: f32,
}

/// Configuration for GIS Multi-Criteria Evaluation (MCE Weighted Linear Combination) & Top-K
/// optimal site selection (`mask_suitability`).
#[derive(Debug, Clone)]
pub struct SuitabilityConfig {
    /// `(mask_name, signed_weight)` criteria pairs: positive prefers high mask values, negative
    /// prefers low mask values (`1 - mask`), normalized automatically by `sum(|w_k|)`.
    pub weights: Vec<(String, f32)>,
    /// Hard engineering slope limit in degrees; cells exceeding `max_slope_deg` score `0.0`.
    pub max_slope_deg: f32,
    /// Hard exclusion mask names (e.g., `["flood", "landslide"]`).
    pub exclude: Vec<String>,
    /// Hard exclusion threshold: any cell with `exclude_mask >= exclude_thresh` scores `0.0`.
    pub exclude_thresh: f32,
    /// Suitability threshold used to compute `suitable_pct` & `suitable_area_km2` (default `0.5`).
    pub suitable_threshold: f32,
    /// Number of Top-K non-overlapping optimal candidate sites to extract (`0..=32`, default `3`).
    pub top_k: usize,
    /// Minimum Euclidean separation between Top-K candidate sites in meters (default `150.0`).
    pub min_sep_m: f32,
}

impl Default for SuitabilityConfig {
    fn default() -> Self {
        Self {
            weights: Vec::new(),
            max_slope_deg: 15.0,
            exclude: Vec::new(),
            exclude_thresh: 0.1,
            suitable_threshold: 0.5,
            top_k: 3,
            min_sep_m: 150.0,
        }
    }
}

/// GIS Multi-Criteria Evaluation suitability map, Top-K NMS candidates, and area telemetry.
#[derive(Debug, Clone)]
pub struct SuitabilityField {
    pub width: usize,
    pub height: usize,
    /// Composite MCE suitability score `[0.0, 1.0]` per cell (`0.0` in excluded or over-slope zones).
    pub scores: Vec<f32>,
    /// Top-K NMS optimal sites sorted strictly descending by score and separated by `>= min_sep_m`.
    pub candidates: Vec<SuitabilityCandidate>,
    /// Percentage of terrain scoring `>= suitable_threshold` (`0.0..=100.0`).
    pub suitable_pct: f32,
    /// Total suitable footprint area in square kilometers.
    pub suitable_area_km2: f64,
    /// Percentage of terrain rejected by hard slope or hazard exclusion constraints.
    pub excluded_pct: f32,
}

/// Evaluates GIS Multi-Criteria Evaluation (Weighted Linear Combination) across named masks with
/// hard slope & hazard exclusions and greedy NMS Top-K candidate site extraction.
#[inline(never)]
pub fn compute_suitability(
    hf: &HeightField,
    reg: &MaskRegister,
    cfg: &SuitabilityConfig,
) -> Result<SuitabilityField, String> {
    if cfg.weights.is_empty() {
        return Err("mask_suitability requires at least one `name:weight` entry in `weights`".into());
    }
    let w = hf.width;
    let h = hf.height;
    let n = w * h;

    let mut resolved_w: Vec<(&[f32], f32)> = Vec::with_capacity(cfg.weights.len());
    let mut sum_abs_w = 0.0f64;
    for (name, weight) in &cfg.weights {
        if !weight.is_finite() {
            return Err(format!("non-finite suitability weight for mask `{name}`"));
        }
        let m = reg
            .get(name)
            .ok_or_else(|| format!("mask_suitability unknown weight mask `{name}`"))?;
        if m.values.len() != n {
            return Err(format!("mask_suitability dimension mismatch for `{name}`"));
        }
        sum_abs_w += (*weight as f64).abs();
        resolved_w.push((&m.values, *weight));
    }
    if sum_abs_w <= 1e-9 {
        return Err("mask_suitability total absolute weight must be > 0".into());
    }

    let mut resolved_ex: Vec<&[f32]> = Vec::with_capacity(cfg.exclude.len());
    for name in &cfg.exclude {
        let m = reg
            .get(name)
            .ok_or_else(|| format!("mask_suitability unknown exclude mask `{name}`"))?;
        if m.values.len() != n {
            return Err(format!("mask_suitability dimension mismatch for `{name}`"));
        }
        resolved_ex.push(&m.values);
    }

    let inv_w = (1.0 / sum_abs_w) as f32;
    let max_slope_rad = cfg.max_slope_deg.clamp(0.1, 89.9).to_radians();
    let ex_thr = cfg.exclude_thresh.clamp(0.0, 1.0);
    let suit_thr = cfg.suitable_threshold.clamp(0.0, 1.0);
    let cell_m = hf.cell_size_m().max(0.25);

    let mut scores = vec![0.0f32; n];
    let mut excluded_cells = 0usize;
    let mut suitable_cells = 0usize;
    let mut ranked: Vec<usize> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let z = hf.bedrock[i] + hf.sediment[i];
            let mut blocked = !z.is_finite() || hf.slope_rad(x, y) > max_slope_rad;
            if !blocked {
                for ex in &resolved_ex {
                    if ex[i] >= ex_thr {
                        blocked = true;
                        break;
                    }
                }
            }
            if blocked {
                excluded_cells += 1;
                scores[i] = 0.0;
                continue;
            }
            let mut acc = 0.0f32;
            for &(vals, wt) in &resolved_w {
                let v = vals[i].clamp(0.0, 1.0);
                if wt >= 0.0 {
                    acc += wt * v;
                } else {
                    acc += (-wt) * (1.0 - v);
                }
            }
            let s = (acc * inv_w).clamp(0.0, 1.0);
            scores[i] = s;
            if s >= suit_thr {
                suitable_cells += 1;
            }
            if s > 1e-5 {
                ranked.push(i);
            }
        }
    }

    let top_k = cfg.top_k.min(32);
    let mut candidates: Vec<SuitabilityCandidate> = Vec::with_capacity(top_k);
    if top_k > 0 && !ranked.is_empty() {
        crate::parallel::sort_slice_by(&mut ranked, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
        });
        let min_sep_sq = (cfg.min_sep_m.max(0.0) as f64).powi(2);
        let inv_w_uv = 1.0 / (w.saturating_sub(1).max(1) as f32);
        let inv_h_uv = 1.0 / (h.saturating_sub(1).max(1) as f32);
        for idx in ranked {
            let sc = scores[idx];
            let cx = idx % w;
            let cy = idx / w;
            let xm = cx as f32 * cell_m;
            let ym = cy as f32 * cell_m;
            let mut too_close = false;
            for prev in &candidates {
                let dx = (xm - prev.x_m) as f64;
                let dy = (ym - prev.y_m) as f64;
                if dx * dx + dy * dy < min_sep_sq {
                    too_close = true;
                    break;
                }
            }
            if !too_close {
                candidates.push(SuitabilityCandidate {
                    x_m: xm,
                    y_m: ym,
                    u: cx as f32 * inv_w_uv,
                    v: cy as f32 * inv_h_uv,
                    elev_m: hf.elevation_idx(idx),
                    score: sc,
                });
                if candidates.len() >= top_k {
                    break;
                }
            }
        }
    }

    let total = n.max(1) as f32;
    let cell_area_km2 = ((cell_m as f64) * (cell_m as f64)) / 1_000_000.0;
    Ok(SuitabilityField {
        width: w,
        height: h,
        scores,
        candidates,
        suitable_pct: (suitable_cells as f32 * 100.0) / total,
        suitable_area_km2: suitable_cells as f64 * cell_area_km2,
        excluded_pct: (excluded_cells as f32 * 100.0) / total,
    })
}

/// Procedural selector running MCE weighted suitability analysis & Top-K candidate site extraction.
pub fn mask_suitability(
    hf: &HeightField,
    reg: &MaskRegister,
    cfg: &SuitabilityConfig,
) -> Result<(MaskField, SuitabilityField), String> {
    let field = compute_suitability(hf, reg, cfg)?;
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.scores.clone(),
    };
    Ok((mask, field))
}

/// Configuration for Swiss SLF / Maggioni-Gruber Alpine Avalanche PRA & Alpha-Angle Energy-Line
/// Runout hazard model (`mask_avalanche`).
#[derive(Debug, Clone, Copy)]
pub struct AvalancheConfig {
    /// Minimum snowline elevation in meters below which snowpacks cannot release (default `1200.0`).
    pub snowline_m: f32,
    /// Minimum slab-release slope angle in degrees (default `28.0`; flats `< min_slope` = `0`).
    pub min_slope_deg: f32,
    /// Upper slab-retention slope angle in degrees (default `55.0`; cliffs `> max_slope + 5°` = `0`).
    pub max_slope_deg: f32,
    /// Peak avalanche release slope angle in degrees (default `38.0`).
    pub peak_slope_deg: f32,
    /// Heim / SLF alpha energy-line runout stopping angle in degrees (default `22.0`).
    pub alpha_deg: f32,
}

impl Default for AvalancheConfig {
    fn default() -> Self {
        Self {
            snowline_m: 1200.0,
            min_slope_deg: 28.0,
            max_slope_deg: 55.0,
            peak_slope_deg: 38.0,
            alpha_deg: 22.0,
        }
    }
}

/// Swiss SLF Alpine Avalanche Potential Release Area (PRA), Alpha-Angle Runout & combined hazard field.
#[derive(Debug, Clone)]
pub struct AvalancheField {
    pub width: usize,
    pub height: usize,
    /// Potential Release Area probability `[0.0, 1.0]` per cell.
    pub pra: Vec<f32>,
    /// Energy-line downhill runout reach intensity `[0.0, 1.0]` per cell.
    pub runout: Vec<f32>,
    /// Combined avalanche hazard `[0.0, 1.0]` (`max(pra, 0.9 * runout)`).
    pub hazard: Vec<f32>,
    /// Percentage of terrain classified as Potential Release Area (`pra >= 0.25`).
    pub release_pct: f32,
    /// Percentage of terrain in valley runout track/deposition zone (`runout >= 0.15 && pra < 0.25`).
    pub runout_pct: f32,
    /// Percentage of terrain in high avalanche hazard (`hazard >= 0.50`).
    pub high_hazard_pct: f32,
}

/// Computes Swiss SLF Potential Release Areas (PRA, peaking at `38°` above `snowline_m`, strictly
/// `0` on flats `< min_slope_deg` and sheer cliffs `> max_slope_deg + 5°`) and propagates Heim
/// alpha-angle energy-line runout paths downhill onto valley floors.
#[inline(never)]
pub fn compute_avalanche(hf: &HeightField, cfg: AvalancheConfig) -> AvalancheField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return AvalancheField {
            width: w,
            height: h,
            pra: vec![0.0; n],
            runout: vec![0.0; n],
            hazard: vec![0.0; n],
            release_pct: 0.0,
            runout_pct: 0.0,
            high_hazard_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let heights = hf.combined_heights();
    let min_s = cfg.min_slope_deg.clamp(15.0, 40.0);
    let max_s = cfg.max_slope_deg.clamp(min_s + 5.0, 70.0);
    let cliff_cut = (max_s + 5.0).min(72.0);
    let peak_s = cfg.peak_slope_deg.clamp(min_s + 2.0, max_s - 2.0);
    let tan_alpha = cfg.alpha_deg.clamp(8.0, 40.0).to_radians().tan();

    // 1. Potential Release Area (PRA) above snowline in the golden SLF slope band
    let mut pra = vec![0.0f32; n];
    let mut runout = vec![0.0f32; n];
    let mut energy_h = vec![f32::NEG_INFINITY; n];

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let z = heights[i];
            if !z.is_finite() || z < cfg.snowline_m {
                continue;
            }
            let deg = hf.slope_rad(x, y).to_degrees();
            if deg < min_s || deg > cliff_cut {
                continue;
            }
            let slope_prob = if deg <= peak_s {
                smoothstep(min_s, peak_s, deg)
            } else {
                1.0 - smoothstep(peak_s, cliff_cut, deg)
            };
            let snow_fac = 0.70 + 0.30 * smoothstep(cfg.snowline_m, cfg.snowline_m + 180.0, z);
            let p = (slope_prob * snow_fac).clamp(0.0, 1.0);
            pra[i] = p;
            if p > 0.05 {
                runout[i] = p;
                energy_h[i] = z;
            }
        }
    }

    // 2. Top-down elevation-sorted Heim / SLF alpha-angle energy-line runout propagation
    let mut order: Vec<usize> = (0..n).collect();
    crate::parallel::sort_indices_by_f32_desc(&mut order, &heights);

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

    for &u in &order {
        let eu = energy_h[u];
        let ru = runout[u];
        let zu = heights[u];
        if ru <= 0.02 || !eu.is_finite() || eu < zu - 1e-4 {
            continue;
        }
        let ux = (u % w) as isize;
        let uy = (u / w) as isize;

        // Propagate to downslope or level-runout neighbors along the flow direction
        for &(ox, oy, d_scale) in &NB8 {
            let nx = ux + ox;
            let ny = uy + oy;
            if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                continue;
            }
            let ni = (ny as usize) * w + (nx as usize);
            let zn = heights[ni];
            if !zn.is_finite() || zn > zu + 0.25 {
                continue;
            }
            let dist_m = d_scale * cell_m;
            let next_e = eu - dist_m * tan_alpha;
            if next_e > zn {
                let excess = (next_e - zn).max(0.0);
                let atten = (0.93 + 0.06 * (excess / 60.0).min(1.0)).min(0.99);
                let next_r = (ru * atten).clamp(0.0, 1.0);
                if next_e > energy_h[ni] {
                    energy_h[ni] = next_e;
                }
                if next_r > runout[ni] {
                    runout[ni] = next_r;
                }
            }
        }
    }

    let mut hazard = Vec::with_capacity(n);
    let mut rel_c = 0usize;
    let mut run_c = 0usize;
    let mut high_c = 0usize;
    for i in 0..n {
        let p = pra[i];
        let r = runout[i];
        let hz = p.max(r * 0.90).clamp(0.0, 1.0);
        hazard.push(hz);
        if p >= 0.25 {
            rel_c += 1;
        } else if r >= 0.15 {
            run_c += 1;
        }
        if hz >= 0.50 {
            high_c += 1;
        }
    }
    let total = n.max(1) as f32;
    AvalancheField {
        width: w,
        height: h,
        pra,
        runout,
        hazard,
        release_pct: (rel_c as f32 * 100.0) / total,
        runout_pct: (run_c as f32 * 100.0) / total,
        high_hazard_pct: (high_c as f32 * 100.0) / total,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` Swiss SLF avalanche hazard mask plus full
/// `AvalancheField` release/runout telemetry.
pub fn mask_avalanche(hf: &HeightField, cfg: AvalancheConfig) -> (MaskField, AvalancheField) {
    let field = compute_avalanche(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.hazard.clone(),
    };
    (mask, field)
}

/// Configuration for Moore et al. (1991) Stream Power Index (`mask_spi`).
///
/// Strict dual of Beven & Kirkby TWI: computes erosive stream power $SPI = a \cdot \tan\beta$
/// where $a$ is specific upslope catchment area per unit contour width (`m`) and $\tan\beta$ is
/// local terrain slope tangent.
#[derive(Debug, Clone, Copy)]
pub struct SpiConfig {
    /// Optional lower log-SPI bound `ln(1 + SPI)` for `[0, 1]` normalization (`None` = auto 2nd percentile).
    pub min_log_spi: Option<f32>,
    /// Optional upper log-SPI bound `ln(1 + SPI)` for `[0, 1]` normalization (`None` = auto 98th percentile).
    pub max_log_spi: Option<f32>,
    /// Physical SPI threshold (`m`) classifying high incision / active gully-erosion zones (default `100.0`).
    pub high_threshold: f32,
}

impl Default for SpiConfig {
    fn default() -> Self {
        Self {
            min_log_spi: None,
            max_log_spi: None,
            high_threshold: 100.0,
        }
    }
}

/// Physical Moore et al. (1991) Stream Power Index field & summary incision telemetry.
#[derive(Debug, Clone)]
pub struct SpiField {
    pub width: usize,
    pub height: usize,
    /// Physical Stream Power Index $SPI = a \cdot \tan\beta$ (`m`) per cell (`0.0` on flats/water).
    pub spi: Vec<f32>,
    /// Spatial mean SPI across all cells.
    pub mean_spi: f32,
    /// 95th-percentile SPI across all cells.
    pub p95_spi: f32,
    /// Percentage of cells with `SPI >= cfg.high_threshold` (`0.0..=100.0`).
    pub high_incision_pct: f32,
}

/// Computes Moore et al. (1991) Stream Power Index $SPI = a \cdot \tan\beta$ reusing
/// Priority-Flood conditioned Freeman/Quinn MFD specific upslope catchment area $a$.
#[inline(never)]
pub fn compute_spi(hf: &HeightField, cfg: SpiConfig) -> SpiField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return SpiField {
            width: w,
            height: h,
            spi: vec![0.0; n],
            mean_spi: 0.0,
            p95_spi: 0.0,
            high_incision_pct: 0.0,
        };
    }

    let twi = compute_twi(hf, TwiConfig::default());
    let sea = hf.scale.sea_level_m;
    let high_thr = cfg.high_threshold.max(1e-3);
    let heights = hf.combined_heights();

    let mut spi = vec![0.0f32; n];
    let mut sum = 0.0f64;
    let mut high_cells = 0usize;

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let i = row_off + x;
            let z = heights[i];
            if !z.is_finite() || z <= sea || hf.lake[i] > 0.25 {
                continue;
            }
            let a_m = twi.specific_catchment_m[i].max(0.0);
            let tan_b = hf.slope_rad(x, y).tan().max(0.0);
            let val = if a_m.is_finite() && tan_b.is_finite() {
                a_m * tan_b
            } else {
                0.0
            };
            spi[i] = val;
            sum += val as f64;
            if val >= high_thr {
                high_cells += 1;
            }
        }
    }

    let mut sorted = spi.clone();
    crate::parallel::sort_f32_asc(&mut sorted);
    let p95_spi = sorted[(n.saturating_sub(1) * 95) / 100];
    SpiField {
        width: w,
        height: h,
        spi,
        mean_spi: (sum / n as f64) as f32,
        p95_spi,
        high_incision_pct: (high_cells as f32 * 100.0) / n as f32,
    }
}

/// Procedural selector generating a log-normalized `[0.0, 1.0]` Moore et al. (1991) Stream Power
/// Index mask plus full physical `SpiField` incision telemetry.
#[inline(never)]
pub fn mask_spi(hf: &HeightField, cfg: SpiConfig) -> (MaskField, SpiField) {
    let field = compute_spi(hf, cfg);
    let log_vals: Vec<f32> = field.spi.iter().map(|&v| v.max(0.0).ln_1p()).collect();
    let mask = normalize_percentile_mask(
        (field.width, field.height),
        &log_vals,
        (cfg.min_log_spi, cfg.max_log_spi),
        [0.0, 6.0, 0.5],
    );
    (mask, field)
}

/// Configuration for Sappington et al. (2007) 3D Normal Vector Ruggedness Measure (`mask_vrm`).
///
/// Decouples terrain slope from brokenness via $O(N)$ 3-channel `f64` 2D Summed-Area Tables:
/// $\text{VRM} = 1 - \|\sum_{i=1}^{N}\hat{\mathbf{n}}_i\| / N \in [0, 1]$.
#[derive(Debug, Clone, Copy)]
pub struct VrmConfig {
    /// Square neighborhood half-width in meters (default `40.0` m; at least 1 cell = 3×3 window).
    pub radius_m: f32,
    /// VRM threshold classifying rugged / broken terrain (default `0.05`).
    pub rugged_threshold: f32,
    /// Sensitivity gain for `[0, 1]` mask normalization (default `1.0`).
    pub gain: f32,
}

impl Default for VrmConfig {
    fn default() -> Self {
        Self {
            radius_m: 40.0,
            rugged_threshold: 0.05,
            gain: 1.0,
        }
    }
}

/// Physical Sappington et al. (2007) Vector Ruggedness Measure field & telemetry.
#[derive(Debug, Clone)]
pub struct VrmField {
    pub width: usize,
    pub height: usize,
    /// Per-cell Vector Ruggedness Measure in `[0.0, 1.0]` (`0.0` on any smooth plane of any slope).
    pub vrm: Vec<f32>,
    /// Spatial mean VRM across all cells.
    pub mean_vrm: f32,
    /// Peak VRM across all cells.
    pub max_vrm: f32,
    /// Percentage of cells with `VRM >= cfg.rugged_threshold` (`0.0..=100.0`).
    pub rugged_pct: f32,
}

/// Computes Sappington et al. (2007) Vector Ruggedness Measure in exact $O(N)$ time via
/// 3-channel `f64` 2D Summed-Area Tables over unit 3D terrain surface normals.
#[inline(never)]
pub fn compute_vrm(hf: &HeightField, cfg: VrmConfig) -> VrmField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return VrmField {
            width: w,
            height: h,
            vrm: vec![0.0; n],
            mean_vrm: 0.0,
            max_vrm: 0.0,
            rugged_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25) as f64;
    let r_cells = ((cfg.radius_m.max(0.0) as f64) / cell_m)
        .round()
        .max(1.0)
        .min((w.min(h) / 2).max(1) as f64) as usize;
    let heights = hf.combined_heights();

    let stride = w + 1;
    let sat_len = stride * (h + 1);
    let mut sat_x = vec![0.0f64; sat_len];
    let mut sat_y = vec![0.0f64; sat_len];
    let mut sat_z = vec![0.0f64; sat_len];

    // 1. Build 3-channel f64 2D integral image of exact unit 3D surface normals
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let dy_m = ((y1 - y0).max(1) as f64) * cell_m;
        let row_cur = (y + 1) * stride;
        let row_prev = y * stride;
        let mut rx = 0.0f64;
        let mut ry = 0.0f64;
        let mut rz = 0.0f64;
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let dx_m = ((x1 - x0).max(1) as f64) * cell_m;
            let gx = (heights[y * w + x1] as f64 - heights[y * w + x0] as f64) / dx_m;
            let gy = (heights[y1 * w + x] as f64 - heights[y0 * w + x] as f64) / dy_m;
            let (nx, ny, nz) = if gx.is_finite() && gy.is_finite() {
                let inv = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
                (-gx * inv, inv, -gy * inv)
            } else {
                (0.0, 1.0, 0.0)
            };
            rx += nx;
            ry += ny;
            rz += nz;
            let idx = row_cur + x + 1;
            let above = row_prev + x + 1;
            sat_x[idx] = sat_x[above] + rx;
            sat_y[idx] = sat_y[above] + ry;
            sat_z[idx] = sat_z[above] + rz;
        }
    }

    let box_sum = |sat: &[f64], x0: usize, y0: usize, x1: usize, y1: usize| -> f64 {
        sat[(y1 + 1) * stride + (x1 + 1)]
            - sat[y0 * stride + (x1 + 1)]
            - sat[(y1 + 1) * stride + x0]
            + sat[y0 * stride + x0]
    };

    // 2. Evaluate VRM = 1 - ||sum n_i|| / N in O(1) per cell
    let mut vrm = vec![0.0f32; n];
    let mut sum_v = 0.0f64;
    let mut max_v = 0.0f32;
    let mut rugged_cells = 0usize;
    let thr = cfg.rugged_threshold.clamp(1e-4, 0.99);

    for y in 0..h {
        let y0 = y.saturating_sub(r_cells);
        let y1 = (y + r_cells).min(h - 1);
        let row_off = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r_cells);
            let x1 = (x + r_cells).min(w - 1);
            let count = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
            let sx = box_sum(&sat_x, x0, y0, x1, y1);
            let sy = box_sum(&sat_y, x0, y0, x1, y1);
            let sz = box_sum(&sat_z, x0, y0, x1, y1);
            let mag = (sx * sx + sy * sy + sz * sz).sqrt();
            let v = (1.0 - (mag / count).min(1.0)).clamp(0.0, 1.0) as f32;
            vrm[row_off + x] = v;
            sum_v += v as f64;
            if v > max_v {
                max_v = v;
            }
            if v >= thr {
                rugged_cells += 1;
            }
        }
    }

    VrmField {
        width: w,
        height: h,
        vrm,
        mean_vrm: (sum_v / n as f64) as f32,
        max_vrm: max_v,
        rugged_pct: (rugged_cells as f32 * 100.0) / n as f32,
    }
}

/// Procedural selector generating a normalized `[0.0, 1.0]` Sappington et al. (2007) Vector
/// Ruggedness Measure mask plus full physical `VrmField` telemetry.
pub fn mask_vrm(hf: &HeightField, cfg: VrmConfig) -> (MaskField, VrmField) {
    let field = compute_vrm(hf, cfg);
    let thr = cfg.rugged_threshold.clamp(1e-4, 0.99);
    let gain = cfg.gain.clamp(0.05, 20.0);
    let values = field
        .vrm
        .iter()
        .map(|&v| {
            let s = (v * gain).max(0.0);
            (s / (s + thr)).clamp(0.0, 1.0)
        })
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Configuration for compass aspect sector selection & 8-direction rose statistics (`mask_aspect`).
///
/// Uses geographic compass convention (`0° = N (-y)`, `90° = E (+x)`, `180° = S (+y)`, `270° = W (-x)`).
#[derive(Debug, Clone, Copy)]
pub struct AspectConfig {
    /// Target downslope compass azimuth in degrees clockwise from North (`0..360`, default `180.0` = South).
    pub azimuth_deg: f32,
    /// Angular half-width tolerance in degrees (`1..=180`, default `45.0`); smooth cosine falloff to `0.0`.
    pub tolerance_deg: f32,
    /// Minimum slope angle in degrees (default `5.0`); gentler cells classify as flat (`mask = 0.0`).
    pub min_slope_deg: f32,
}

impl Default for AspectConfig {
    fn default() -> Self {
        Self {
            azimuth_deg: 180.0,
            tolerance_deg: 45.0,
            min_slope_deg: 5.0,
        }
    }
}

/// Compass aspect azimuth map & 4-cardinal + 8-octant rose distribution statistics.
#[derive(Debug, Clone)]
pub struct AspectField {
    pub width: usize,
    pub height: usize,
    /// Downslope compass azimuth in `[0.0, 360.0)` degrees clockwise from North, or `-1.0` on flats.
    pub aspect_deg: Vec<f32>,
    /// Percentage of cells facing North `[315°, 45°)`.
    pub north_pct: f32,
    /// Percentage of cells facing East `[45°, 135°)`.
    pub east_pct: f32,
    /// Percentage of cells facing South `[135°, 225°)`.
    pub south_pct: f32,
    /// Percentage of cells facing West `[225°, 315°)`.
    pub west_pct: f32,
    /// Percentage of cells below `min_slope_deg` (undefined flat aspect).
    pub flat_pct: f32,
    /// 8-octant compass rose percentages `[N, NE, E, SE, S, SW, W, NW]`.
    pub octants_pct: [f32; 8],
}

/// Computes downslope geographic compass aspect (`0°=N, 90°=E, 180°=S, 270°=W`) and cardinal/octant
/// rose distribution statistics, classifying cells gentler than `cfg.min_slope_deg` as flat (`-1.0`).
#[inline(never)]
pub fn compute_aspect(hf: &HeightField, cfg: AspectConfig) -> AspectField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return AspectField {
            width: w,
            height: h,
            aspect_deg: vec![-1.0; n],
            north_pct: 0.0,
            east_pct: 0.0,
            south_pct: 0.0,
            west_pct: 0.0,
            flat_pct: if n > 0 { 100.0 } else { 0.0 },
            octants_pct: [0.0; 8],
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let min_tan = cfg.min_slope_deg.clamp(0.0, 85.0).to_radians().tan();
    let heights = hf.combined_heights();
    let mut aspect_deg = vec![-1.0f32; n];
    let mut card = [0usize; 4]; // N, E, S, W
    let mut oct = [0usize; 8]; // N, NE, E, SE, S, SW, W, NW
    let mut flat_c = 0usize;

    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let dy_m = ((y1 - y0).max(1) as f32) * cell_m;
        let row_off = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let dx_m = ((x1 - x0).max(1) as f32) * cell_m;
            let gx = (heights[row_off + x1] - heights[row_off + x0]) / dx_m;
            let gy = (heights[y1 * w + x] - heights[y0 * w + x]) / dy_m;
            let slope_tan = if gx.is_finite() && gy.is_finite() {
                gx.hypot(gy)
            } else {
                0.0
            };
            if slope_tan < min_tan || slope_tan <= 1e-6 {
                flat_c += 1;
                continue;
            }
            // Downslope vector = (-gx, -gy); map convention: +x = East (90°), -y = North (0°), +y = South (180°)
            let az = (-gx).atan2(gy).to_degrees().rem_euclid(360.0);
            aspect_deg[row_off + x] = az;

            let q = (((az + 45.0).rem_euclid(360.0)) / 90.0).floor() as usize;
            card[q.min(3)] += 1;
            let o = (((az + 22.5).rem_euclid(360.0)) / 45.0).floor() as usize;
            oct[o.min(7)] += 1;
        }
    }

    let inv = 100.0 / n as f32;
    let mut octants_pct = [0.0f32; 8];
    for (dst, &cnt) in octants_pct.iter_mut().zip(oct.iter()) {
        *dst = cnt as f32 * inv;
    }
    AspectField {
        width: w,
        height: h,
        aspect_deg,
        north_pct: card[0] as f32 * inv,
        east_pct: card[1] as f32 * inv,
        south_pct: card[2] as f32 * inv,
        west_pct: card[3] as f32 * inv,
        flat_pct: flat_c as f32 * inv,
        octants_pct,
    }
}

/// Procedural selector computing a smooth cosine-attenuated `[0.0, 1.0]` compass aspect sector
/// mask (`0.0` on flats below `min_slope_deg`) plus cardinal/octant rose statistics.
pub fn mask_aspect(hf: &HeightField, cfg: AspectConfig) -> (MaskField, AspectField) {
    let field = compute_aspect(hf, cfg);
    let target = cfg.azimuth_deg.rem_euclid(360.0);
    let tol = cfg.tolerance_deg.clamp(1.0, 180.0);
    let values = field
        .aspect_deg
        .iter()
        .map(|&az| {
            if az < 0.0 {
                0.0
            } else {
                let mut diff = (az - target).abs();
                if diff > 180.0 {
                    diff = 360.0 - diff;
                }
                if diff >= tol {
                    0.0
                } else {
                    0.5 * (1.0 + (std::f32::consts::PI * diff / tol).cos())
                }
            }
        })
        .collect();
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// Target vertical mountain life-zone belt for [`mask_alpine_zones`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlpineZone {
    /// Encode all 5 belts smoothly as `0.00, 0.25, 0.50, 0.75, 1.00`.
    All,
    /// `0`: Valley floor & foothills (`z < 0.45 * treeline + shift`).
    Lowland,
    /// `1`: Lower montane forest (`0.45..0.78 * treeline + shift`).
    Montane,
    /// `2`: Subalpine conifer / krummholz (`0.78..1.00 * treeline + shift`).
    Subalpine,
    /// `3`: Alpine tundra & scree above treeline (`treeline..snowline + shift`).
    Alpine,
    /// `4`: Nival permanent snow & glacial ice (`z >= snowline + shift`).
    Nival,
}

impl AlpineZone {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" | "bands" | "belts" => Some(Self::All),
            "lowland" | "valley" | "colline" => Some(Self::Lowland),
            "montane" | "forest" => Some(Self::Montane),
            "subalpine" | "krummholz" => Some(Self::Subalpine),
            "alpine" | "tundra" => Some(Self::Alpine),
            "nival" | "snow" | "glacial" => Some(Self::Nival),
            _ => None,
        }
    }

    #[inline]
    pub fn id(self) -> Option<u8> {
        match self {
            Self::All => None,
            Self::Lowland => Some(0),
            Self::Montane => Some(1),
            Self::Subalpine => Some(2),
            Self::Alpine => Some(3),
            Self::Nival => Some(4),
        }
    }
}

/// Configuration for vertical mountain life-zone classification with solar aspect thermal shift (`mask_alpine_zones`).
#[derive(Debug, Clone, Copy)]
pub struct AlpineZonesConfig {
    /// Reference timberline / treeline elevation in meters (default `1800.0`).
    pub treeline_m: f32,
    /// Reference permanent snowline / nival boundary elevation in meters (default `2600.0`).
    pub snowline_m: f32,
    /// Sunny vs shaded aspect thermal elevation shift in meters (default `150.0`):
    /// raises life zones by `+aspect_shift_m` on equator-facing slopes and lowers by `-aspect_shift_m` on pole-facing slopes.
    pub aspect_shift_m: f32,
    /// Geographic latitude in degrees (`>= 0` = Northern Hemisphere where South is sunny; `< 0` = Southern Hemisphere).
    pub latitude_deg: f32,
    /// Which belt to extract into the output mask (`All` encodes ordinal `0.0..=1.0`).
    pub zone: AlpineZone,
}

impl Default for AlpineZonesConfig {
    fn default() -> Self {
        Self {
            treeline_m: 1800.0,
            snowline_m: 2600.0,
            aspect_shift_m: 150.0,
            latitude_deg: 45.0,
            zone: AlpineZone::All,
        }
    }
}

/// Vertical mountain ecological belt map & 5-band area distribution (`sum == 100.0%`).
#[derive(Debug, Clone)]
pub struct AlpineZonesField {
    pub width: usize,
    pub height: usize,
    /// Per-cell life-zone ID: `0=lowland, 1=montane, 2=subalpine, 3=alpine, 4=nival`.
    pub zones: Vec<u8>,
    pub lowland_pct: f32,
    pub montane_pct: f32,
    pub subalpine_pct: f32,
    pub alpine_pct: f32,
    pub nival_pct: f32,
}

/// Classifies every terrain cell into 5 vertical mountain ecological belts (`lowland`, `montane`,
/// `subalpine`, `alpine`, `nival`), applying physical hemisphere-aware sunny/shaded aspect thermal
/// shifts (`±aspect_shift_m`) to treeline and snowline altitudes.
#[inline(never)]
pub fn compute_alpine_zones(hf: &HeightField, cfg: AlpineZonesConfig) -> AlpineZonesField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return AlpineZonesField {
            width: w,
            height: h,
            zones: vec![0; n],
            lowland_pct: if n > 0 { 100.0 } else { 0.0 },
            montane_pct: 0.0,
            subalpine_pct: 0.0,
            alpine_pct: 0.0,
            nival_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let tree = cfg.treeline_m;
    let snow = cfg.snowline_m.max(tree + 50.0);
    let montane_base = tree * 0.45;
    let subalpine_base = tree * 0.78;
    let shift_amp = cfg.aspect_shift_m.clamp(0.0, 1200.0);
    let hemi = if cfg.latitude_deg >= 0.0 { 1.0f32 } else { -1.0f32 };
    let heights = hf.combined_heights();

    let mut zones = vec![0u8; n];
    let mut counts = [0usize; 5];

    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let dy_m = ((y1 - y0).max(1) as f32) * cell_m;
        let row_off = y * w;
        for x in 0..w {
            let i = row_off + x;
            let z = heights[i];
            if !z.is_finite() {
                counts[0] += 1;
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let dx_m = ((x1 - x0).max(1) as f32) * cell_m;
            let gx = (heights[row_off + x1] - heights[row_off + x0]) / dx_m;
            let gy = (heights[y1 * w + x] - heights[y0 * w + x]) / dy_m;
            let slope_mag = if gx.is_finite() && gy.is_finite() {
                gx.hypot(gy)
            } else {
                0.0
            };

            // Downslope +y is South (180°): -gy > 0 on South-facing slopes, -gy < 0 on North-facing slopes
            let shift = if slope_mag > 1e-4 && shift_amp > 1e-4 {
                let south_cos = (-gy / slope_mag).clamp(-1.0, 1.0);
                let slope_deg = slope_mag.atan().to_degrees();
                let engage = smoothstep(2.0, 12.0, slope_deg);
                hemi * south_cos * engage * shift_amp
            } else {
                0.0
            };

            let z_id: u8 = if z >= snow + shift {
                4
            } else if z >= tree + shift {
                3
            } else if z >= subalpine_base + shift {
                2
            } else if z >= montane_base + shift {
                1
            } else {
                0
            };
            zones[i] = z_id;
            counts[z_id as usize] += 1;
        }
    }

    let inv = 100.0 / n as f32;
    AlpineZonesField {
        width: w,
        height: h,
        zones,
        lowland_pct: counts[0] as f32 * inv,
        montane_pct: counts[1] as f32 * inv,
        subalpine_pct: counts[2] as f32 * inv,
        alpine_pct: counts[3] as f32 * inv,
        nival_pct: counts[4] as f32 * inv,
    }
}

/// Procedural selector computing an aspect-shifted mountain vertical life-zone mask (`All` ordinal
/// or binary single-belt mask) plus full 5-belt area distribution telemetry.
pub fn mask_alpine_zones(hf: &HeightField, cfg: AlpineZonesConfig) -> (MaskField, AlpineZonesField) {
    let field = compute_alpine_zones(hf, cfg);
    let values = match cfg.zone.id() {
        None => field.zones.iter().map(|&z| (z as f32 * 0.25).clamp(0.0, 1.0)).collect(),
        Some(target) => field
            .zones
            .iter()
            .map(|&z| if z == target { 1.0 } else { 0.0 })
            .collect(),
    };
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values,
    };
    (mask, field)
}

/// A topographically prominent summit extracted via 0D persistent homology (Descending Union-Find).
#[derive(Debug, Clone, Copy)]
pub struct ProminentPeak {
    pub x_m: f32,
    pub y_m: f32,
    pub elev_m: f32,
    /// Exact topographic prominence (`elev_m - key_col_m`) in meters.
    pub prominence_m: f32,
    /// Key col (highest connecting saddle to a taller summit) elevation in meters.
    pub col_elev_m: f32,
}

/// Configuration for topological peak prominence extraction (`mask_prominence`).
#[derive(Debug, Clone, Copy)]
pub struct ProminenceConfig {
    /// Minimum prominence in meters required for a summit to be retained (default `30.0`).
    pub min_prominence_m: f32,
    /// Maximum number of top prominent peaks reported in telemetry (default `16`).
    pub top_k: usize,
    /// Marker radius in meters for the output `[0, 1]` peak prominence mask (default `120.0`).
    pub marker_radius_m: f32,
}

impl Default for ProminenceConfig {
    fn default() -> Self {
        Self {
            min_prominence_m: 30.0,
            top_k: 16,
            marker_radius_m: 120.0,
        }
    }
}

/// Topological peak prominence field & Top-K prominent summit list.
#[derive(Debug, Clone)]
pub struct ProminenceField {
    pub width: usize,
    pub height: usize,
    /// Per-cell prominence in meters (`> 0` strictly at local summit pixels).
    pub prominence_m: Vec<f32>,
    /// Top-K most prominent summits sorted descending by `prominence_m`.
    pub top_peaks: Vec<ProminentPeak>,
    /// Total number of summits exceeding `min_prominence_m`.
    pub peak_count: usize,
}

#[inline]
fn uf_find(parent: &mut [usize], mut u: usize) -> usize {
    while parent[u] != u {
        let p = parent[u];
        parent[u] = parent[p];
        u = p;
    }
    u
}

/// Extracts exact geographic topographic prominence (`summit_elev - key_col_elev`) for every local
/// summit via exact 0D superlevel-set persistent homology (Elder-Rule Descending Union-Find).
#[inline(never)]
pub fn compute_prominence(hf: &HeightField, cfg: ProminenceConfig) -> ProminenceField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return ProminenceField {
            width: w,
            height: h,
            prominence_m: vec![0.0; n],
            top_peaks: Vec::new(),
            peak_count: 0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let raw_h = hf.combined_heights();
    let mut heights = Vec::with_capacity(n);
    let mut h_min = f32::INFINITY;
    for &z in &raw_h {
        let v = if z.is_finite() { z } else { 0.0 };
        if v < h_min {
            h_min = v;
        }
        heights.push(v);
    }

    let mut order: Vec<usize> = (0..n).collect();
    crate::parallel::sort_indices_by_f32_desc(&mut order, &heights);

    let mut parent = vec![usize::MAX; n];
    let mut highest_peak = vec![0usize; n];
    let mut prom = vec![0.0f32; n];

    const NB8: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    let wi = w as isize;
    let hi = h as isize;

    for &u in &order {
        parent[u] = u;
        highest_peak[u] = u;
        let ux = (u % w) as isize;
        let uy = (u / w) as isize;

        let mut roots = [usize::MAX; 8];
        let mut r_cnt = 0usize;
        for &(ox, oy) in &NB8 {
            let nx = ux + ox;
            let ny = uy + oy;
            if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                continue;
            }
            let ni = (ny as usize) * w + (nx as usize);
            if parent.get(ni).copied().unwrap_or(usize::MAX) != usize::MAX {
                let r = uf_find(&mut parent, ni);
                if !roots[..r_cnt].contains(&r) {
                    roots[r_cnt] = r;
                    r_cnt += 1;
                }
            }
        }

        if r_cnt == 0 {
            continue;
        }

        let mut elder = roots[0];
        let mut elder_pk = highest_peak[elder];
        for &r in &roots[1..r_cnt] {
            let pk = highest_peak[r];
            if heights[pk] > heights[elder_pk]
                || (heights[pk] == heights[elder_pk] && pk < elder_pk)
            {
                elder = r;
                elder_pk = pk;
            }
        }

        let zu = heights[u];
        for &r in &roots[..r_cnt] {
            if r != elder {
                let pk = highest_peak[r];
                prom[pk] = (heights[pk] - zu).max(0.0);
                parent[r] = elder;
            }
        }
        parent[u] = elder;
    }

    if let Some(&global_pk) = order.first() {
        prom[global_pk] = (heights[global_pk] - h_min).max(0.0);
    }

    let min_p = cfg.min_prominence_m.max(0.0);
    let mut peak_indices: Vec<usize> = prom
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p >= min_p && p > 1e-4).then_some(i))
        .collect();
    crate::parallel::sort_indices_by_f32_desc(&mut peak_indices, &prom);

    let peak_count = peak_indices.len();
    let keep = cfg.top_k.clamp(1, 128).min(peak_count);
    let mut top_peaks = Vec::with_capacity(keep);
    for &pi in peak_indices.iter().take(keep) {
        let elev_m = heights[pi];
        let prominence_m = prom[pi];
        top_peaks.push(ProminentPeak {
            x_m: (pi % w) as f32 * cell_m,
            y_m: (pi / w) as f32 * cell_m,
            elev_m,
            prominence_m,
            col_elev_m: elev_m - prominence_m,
        });
    }

    ProminenceField {
        width: w,
        height: h,
        prominence_m: prom,
        top_peaks,
        peak_count,
    }
}

/// Procedural selector generating a `[0.0, 1.0]` peak-salience mask around prominent summits plus
/// exact 0D persistent-homology [`ProminenceField`] telemetry.
#[inline(never)]
pub fn mask_prominence(hf: &HeightField, cfg: ProminenceConfig) -> (MaskField, ProminenceField) {
    let field = compute_prominence(hf, cfg);
    let w = field.width;
    let h = field.height;
    let cell_m = hf.cell_size_m().max(0.25);
    let rad_m = cfg.marker_radius_m.max(cell_m);
    let r_cells = (rad_m / cell_m).ceil() as isize;
    let max_p = field
        .top_peaks
        .first()
        .map(|p| p.prominence_m)
        .unwrap_or(1.0)
        .max(1e-3);

    let mut values = vec![0.0f32; w * h];
    for pk in &field.top_peaks {
        let cx = (pk.x_m / cell_m).round() as isize;
        let cy = (pk.y_m / cell_m).round() as isize;
        let amp = (pk.prominence_m / max_p).clamp(0.0, 1.0);
        let y0 = (cy - r_cells).max(0) as usize;
        let y1 = (cy + r_cells).min(h as isize - 1) as usize;
        let x0 = (cx - r_cells).max(0) as usize;
        let x1 = (cx + r_cells).min(w as isize - 1) as usize;
        for y in y0..=y1 {
            let dy = (y as isize - cy) as f32 * cell_m;
            let row_off = y * w;
            for x in x0..=x1 {
                let dx = (x as isize - cx) as f32 * cell_m;
                let u = (dx.hypot(dy) / rad_m).clamp(0.0, 1.0);
                let fall = (1.0 - u) * (1.0 - u);
                let v = amp * fall;
                if v > values[row_off + x] {
                    values[row_off + x] = v;
                }
            }
        }
    }
    let mask = MaskField {
        width: w,
        height: h,
        values,
    };
    (mask, field)
}

/// Configuration for off-road vehicle / planetary rover physical traversability map (`mask_traversability`).
#[derive(Debug, Clone, Copy)]
pub struct TraversabilityConfig {
    /// Maximum traversable slope angle in degrees (steeper slopes strictly blocked = `0.0`; default `25.0`).
    pub max_slope_deg: f32,
    /// Penalty weight in `[0.0, 1.0]` for broken boulder roughness (Sappington VRM; default `0.40`).
    pub vrm_weight: f32,
    /// Maximum fordable water depth in meters (deeper rivers/lakes/ocean strictly blocked = `0.0`; default `0.5`).
    pub max_water_depth_m: f32,
    /// Penalty weight in `[0.0, 1.0]` for wet/muddy shallow drainages (default `0.25`).
    pub mud_weight: f32,
}

impl Default for TraversabilityConfig {
    fn default() -> Self {
        Self {
            max_slope_deg: 25.0,
            vrm_weight: 0.40,
            max_water_depth_m: 0.50,
            mud_weight: 0.25,
        }
    }
}

/// Physical vehicle/rover traversability cost map & mobility telemetry.
#[derive(Debug, Clone)]
pub struct TraversabilityField {
    pub width: usize,
    pub height: usize,
    /// Normalized `[0.0, 1.0]` traversability index (`1.0` = flat dry highway, `0.0` = impassable).
    pub mobility: Vec<f32>,
    /// Percentage of cells with viable mobility (`>= 0.25`).
    pub traversable_pct: f32,
    /// Mean mobility across the entire terrain in `[0.0, 1.0]`.
    pub mean_mobility: f32,
    /// Percentage of cells blocked by ocean / deep lakes / unfordable rivers.
    pub blocked_water_pct: f32,
    /// Percentage of dry land cells blocked by slopes exceeding `max_slope_deg`.
    pub blocked_slope_pct: f32,
}

/// Computes an off-road vehicle / planetary rover physical traversability map fusing slope limits,
/// Sappington VRM broken-terrain roughness penalty, water fording limits, and mud drag.
#[inline(never)]
pub fn compute_traversability(hf: &HeightField, cfg: TraversabilityConfig) -> TraversabilityField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return TraversabilityField {
            width: w,
            height: h,
            mobility: vec![0.0; n],
            traversable_pct: 0.0,
            mean_mobility: 0.0,
            blocked_water_pct: 0.0,
            blocked_slope_pct: 0.0,
        };
    }

    let vrm_f = compute_vrm(hf, VrmConfig::default());
    let heights = hf.combined_heights();
    let sea = hf.scale.sea_level_m;
    let max_slope = cfg.max_slope_deg.clamp(2.0, 80.0);
    let vrm_w = cfg.vrm_weight.clamp(0.0, 1.0);
    let max_water = cfg.max_water_depth_m.clamp(0.01, 50.0);
    let mud_w = cfg.mud_weight.clamp(0.0, 1.0);

    let mut mobility = vec![0.0f32; n];
    let mut mob_sum = 0.0f64;
    let mut trav_c = 0usize;
    let mut water_c = 0usize;
    let mut slope_c = 0usize;

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let i = row_off + x;
            let z = heights[i];
            let wd = hf.lake[i].max(hf.river_depth[i]);
            if !z.is_finite() || z <= sea || wd > max_water {
                water_c += 1;
                continue;
            }
            let s_deg = hf.slope_rad(x, y).to_degrees();
            if s_deg >= max_slope {
                slope_c += 1;
                continue;
            }
            let ratio = (s_deg / max_slope).clamp(0.0, 1.0);
            let slope_mob = (1.0 - ratio * ratio).clamp(0.0, 1.0);
            let vrm_pen = (vrm_f.vrm[i] / 0.12).clamp(0.0, 1.0) * vrm_w;
            let wet = ((wd / max_water).clamp(0.0, 1.0)
                + (hf.flow[i].max(0.0).ln_1p() / 12.0).clamp(0.0, 1.0) * 0.35)
                .clamp(0.0, 1.0);
            let mud_pen = wet * mud_w;
            let m = (slope_mob * (1.0 - vrm_pen).max(0.05) * (1.0 - mud_pen).max(0.15))
                .clamp(0.0, 1.0);
            mobility[i] = m;
            mob_sum += m as f64;
            if m >= 0.25 {
                trav_c += 1;
            }
        }
    }

    let inv = 100.0 / n as f32;
    TraversabilityField {
        width: w,
        height: h,
        mobility,
        traversable_pct: trav_c as f32 * inv,
        mean_mobility: (mob_sum / n as f64) as f32,
        blocked_water_pct: water_c as f32 * inv,
        blocked_slope_pct: slope_c as f32 * inv,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` off-road vehicle / rover traversability mask plus
/// full mobility & blockage telemetry.
#[inline(never)]
pub fn mask_traversability(
    hf: &HeightField,
    cfg: TraversabilityConfig,
) -> (MaskField, TraversabilityField) {
    let field = compute_traversability(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.mobility.clone(),
    };
    (mask, field)
}

/// Configuration for Hessian principal-curvature watershed ridge skeleton extraction (`mask_ridges`).
#[derive(Debug, Clone, Copy)]
pub struct RidgesConfig {
    /// Curvature gain multiplier controlling ridge crispness (default `1.0`).
    pub strength: f32,
    /// Optional minimum elevation cutoff in meters (cells below are zeroed).
    pub min_elev_m: Option<f32>,
}

impl Default for RidgesConfig {
    fn default() -> Self {
        Self {
            strength: 1.0,
            min_elev_m: None,
        }
    }
}

/// Watershed ridge skeleton field & summary metrics produced by [`compute_ridges`].
#[derive(Debug, Clone)]
pub struct RidgesField {
    pub width: usize,
    pub height: usize,
    /// Normalized ridge salience in `[0.0, 1.0]` per cell.
    pub ridge: Vec<f32>,
    /// Mean ridge salience across all cells.
    pub mean_ridge: f32,
    /// Peak principal negative Hessian curvature $-\lambda_{\min}$ ($\text{m}^{-1}$).
    pub max_curvature: f32,
    /// Percentage of cells with strong ridge salience (`>= 0.5`).
    pub ridge_pct: f32,
}

/// Extracts sharp watershed ridge skeletons via the most negative eigenvalue $\lambda_{\min}$ of
/// the 2D elevation Hessian ($\kappa_{\text{ridge}} = \max(0, -\lambda_{\min})$), scaled by cell
/// size so roof-like crests score strongly (`> 0.7`) while planar flanks and valleys stay `0.0`.
#[inline(never)]
pub fn compute_ridges(hf: &HeightField, cfg: RidgesConfig) -> RidgesField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 {
        return RidgesField {
            width: w,
            height: h,
            ridge: vec![0.0; n],
            mean_ridge: 0.0,
            max_curvature: 0.0,
            ridge_pct: 0.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let inv_c2 = 1.0 / (cell_m * cell_m);
    let strength = cfg.strength.clamp(0.05, 20.0);
    let min_elev = cfg.min_elev_m;
    let heights = hf.combined_heights();

    let mut ridge = vec![0.0f32; n];
    let mut sum_r = 0.0f64;
    let mut max_curv = 0.0f32;
    let mut strong_c = 0usize;

    for y in 1..(h - 1) {
        let ru = &heights[(y - 1) * w..y * w];
        let rc = &heights[y * w..(y + 1) * w];
        let rd = &heights[(y + 1) * w..(y + 2) * w];
        let out = &mut ridge[y * w..(y + 1) * w];
        for x in 1..(w - 1) {
            let zc = rc[x];
            if !zc.is_finite() {
                continue;
            }
            if let Some(me) = min_elev
                && zc < me
            {
                continue;
            }

            let zxx = (rc[x + 1] - 2.0 * zc + rc[x - 1]) * inv_c2;
            let zyy = (rd[x] - 2.0 * zc + ru[x]) * inv_c2;
            let zxy = (rd[x + 1] - rd[x - 1] - ru[x + 1] + ru[x - 1]) * (0.25 * inv_c2);

            let tr_half = 0.5 * (zxx + zyy);
            let diff_half = 0.5 * (zxx - zyy);
            let lambda_min = tr_half - diff_half.hypot(zxy);
            let kappa = (-lambda_min).max(0.0);
            if kappa > max_curv {
                max_curv = kappa;
            }
            let raw = kappa * cell_m * strength;
            let val = if raw > 1e-6 {
                (raw / (raw + 0.32)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            out[x] = val;
            sum_r += val as f64;
            if val >= 0.5 {
                strong_c += 1;
            }
        }
    }

    RidgesField {
        width: w,
        height: h,
        ridge,
        mean_ridge: (sum_r / n as f64) as f32,
        max_curvature: max_curv,
        ridge_pct: (strong_c as f32 * 100.0) / n as f32,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` watershed ridge skeleton mask plus curvature metrics.
#[inline(never)]
pub fn mask_ridges(hf: &HeightField, cfg: RidgesConfig) -> (MaskField, RidgesField) {
    let field = compute_ridges(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.ridge.clone(),
    };
    (mask, field)
}

/// Geographic hemisphere for topoclimatic solar-aspect snowline shift (`mask_snowline`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hemisphere {
    North,
    South,
}

impl Hemisphere {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "north" | "n" | "northern" => Some(Self::North),
            "south" | "s" | "southern" => Some(Self::South),
            _ => None,
        }
    }
}

/// Configuration for topoclimatic snowline & snowpack mask (`mask_snowline`).
#[derive(Debug, Clone, Copy)]
pub struct SnowlineConfig {
    /// Baseline snowline elevation in meters (default `1800.0`).
    pub snowline_m: f32,
    /// Smooth elevation transition band width in meters (default `250.0`).
    pub transition_m: f32,
    /// Aspect-driven solar shading snowline shift in ±meters (default `220.0`).
    pub aspect_shift_m: f32,
    /// Cliff slope angle in degrees above which snow sheds via wind/avalanche (default `48.0`).
    pub max_slope_deg: f32,
    /// Hemisphere controlling whether North (`North`) or South (`South`) slopes are shaded.
    pub hemisphere: Hemisphere,
}

impl Default for SnowlineConfig {
    fn default() -> Self {
        Self {
            snowline_m: 1800.0,
            transition_m: 250.0,
            aspect_shift_m: 220.0,
            max_slope_deg: 48.0,
            hemisphere: Hemisphere::North,
        }
    }
}

/// Topoclimatic snowpack field & summary telemetry produced by [`compute_snowline`].
#[derive(Debug, Clone)]
pub struct SnowlineField {
    pub width: usize,
    pub height: usize,
    /// Continuous snow cover in `[0.0, 1.0]` per cell.
    pub snow: Vec<f32>,
    /// Percentage of cells with significant snow cover (`>= 0.5`).
    pub snow_cover_pct: f32,
    /// Mean snow cover across the terrain (`[0.0, 1.0]`).
    pub mean_snow: f32,
    /// Mean effective aspect-shifted snowline elevation in meters.
    pub effective_snowline_m: f32,
}

/// Computes topoclimatic snowline & continuous `[0.0, 1.0]` snow cover fusing elevation lapse-rate,
/// aspect solar-shading snowline depression (hemisphere-aware), and steep cliff avalanche shedding.
#[inline(never)]
pub fn compute_snowline(hf: &HeightField, cfg: SnowlineConfig) -> SnowlineField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return SnowlineField {
            width: w,
            height: h,
            snow: vec![0.0; n],
            snow_cover_pct: 0.0,
            mean_snow: 0.0,
            effective_snowline_m: cfg.snowline_m,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;
    let base_line = cfg.snowline_m;
    let trans = cfg.transition_m.max(10.0);
    let shift = cfg.aspect_shift_m.clamp(0.0, 1500.0);
    let max_slope = cfg.max_slope_deg.clamp(15.0, 85.0);
    let hemi_sign = match cfg.hemisphere {
        Hemisphere::North => 1.0f32,
        Hemisphere::South => -1.0f32,
    };

    let heights = hf.combined_heights();
    let lake = &hf.lake[..n];
    let mut snow = vec![0.0f32; n];
    let mut snow_sum = 0.0f64;
    let mut line_sum = 0.0f64;
    let mut covered = 0usize;

    let smooth = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let dy_m = ((yp - ym).max(1) as f32) * cell_m;
        let ru = &heights[ym * w..(ym + 1) * w];
        let rc = &heights[y * w..(y + 1) * w];
        let rd = &heights[yp * w..(yp + 1) * w];
        let lk = &lake[y * w..(y + 1) * w];
        let out = &mut snow[y * w..(y + 1) * w];

        for x in 0..w {
            let z = rc[x];
            if !z.is_finite() || z <= sea || lk[x] > 0.25 {
                line_sum += base_line as f64;
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let dx_m = ((xp - xm).max(1) as f32) * cell_m;
            let gx = (rc[xp] - rc[xm]) / dx_m;
            let gy = (rd[x] - ru[x]) / dy_m;
            let grad = gx.hypot(gy);
            let slope_deg = grad.atan().to_degrees();

            // Compass: -y = North, +y = South; downslope vector = (-gx, -gy) => northness = gy / grad
            let northness = if grad > 1e-5 { gy / grad } else { 0.0 };
            let aspect_weight = (slope_deg / 12.0).clamp(0.0, 1.0);
            let shadedness = hemi_sign * northness * aspect_weight;
            let eff_line = base_line - shadedness * shift;
            line_sum += eff_line as f64;

            let elev_f = smooth(eff_line - 0.5 * trans, eff_line + 0.5 * trans, z);
            let slope_f = 1.0 - smooth(max_slope - 10.0, max_slope + 8.0, slope_deg);
            let val = (elev_f * slope_f).clamp(0.0, 1.0);
            out[x] = val;
            snow_sum += val as f64;
            if val >= 0.5 {
                covered += 1;
            }
        }
    }

    SnowlineField {
        width: w,
        height: h,
        snow,
        snow_cover_pct: (covered as f32 * 100.0) / n as f32,
        mean_snow: (snow_sum / n as f64) as f32,
        effective_snowline_m: (line_sum / n as f64) as f32,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` topoclimatic snowpack mask plus snowline metrics.
#[inline(never)]
pub fn mask_snowline(hf: &HeightField, cfg: SnowlineConfig) -> (MaskField, SnowlineField) {
    let field = compute_snowline(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.snow.clone(),
    };
    (mask, field)
}

/// Configuration for Whittaker / Holdridge ecological biome fertility mask (`mask_biome_index`, DSL op #100).
#[derive(Debug, Clone, Copy)]
pub struct BiomeIndexConfig {
    /// Alpine treeline elevation in meters where thermal stress limits lush growth (default `2200.0`).
    pub treeline_m: f32,
    /// Cliff slope angle in degrees above which bare rock cannot sustain vegetation (default `42.0`).
    pub max_slope_deg: f32,
    /// Regional climate precipitation / humidity multiplier (`0.1..=3.0`, default `1.0`).
    pub moisture: f32,
    /// Edaphic soil/sediment thickness contribution weight (`0.0..=0.6`, default `0.25`).
    pub sediment_weight: f32,
}

impl Default for BiomeIndexConfig {
    fn default() -> Self {
        Self {
            treeline_m: 2200.0,
            max_slope_deg: 42.0,
            moisture: 1.0,
            sediment_weight: 0.25,
        }
    }
}

/// Whittaker / Holdridge continuous vegetation fertility field & summary telemetry (`mask_biome_index`).
#[derive(Debug, Clone)]
pub struct BiomeIndexField {
    pub width: usize,
    pub height: usize,
    /// Continuous vegetation fertility in `[0.0, 1.0]` per cell (`0.0` underwater or barren cliff/ice).
    pub fertility: Vec<f32>,
    /// Mean fertility across the entire terrain (`[0.0, 1.0]`).
    pub mean_fertility: f32,
    /// Percentage of cells supporting meaningful vegetation (`fertility >= 0.35`).
    pub vegetated_pct: f32,
    /// Percentage of barren/aquatic cells (`fertility < 0.15`).
    pub barren_pct: f32,
}

/// Computes a continuous `[0.0, 1.0]` Whittaker / Holdridge ecological vegetation fertility mask
/// fusing elevation biotemperature lapse rate, moisture/hydrological wetness, cliff slope cutoff,
/// and loose sediment/soil depth.
#[inline(never)]
pub fn compute_biome_index(hf: &HeightField, cfg: BiomeIndexConfig) -> BiomeIndexField {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 2 || h < 2 {
        return BiomeIndexField {
            width: w,
            height: h,
            fertility: vec![0.0; n],
            mean_fertility: 0.0,
            vegetated_pct: 0.0,
            barren_pct: 100.0,
        };
    }

    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;
    let treeline = cfg.treeline_m.max(sea + 100.0);
    let tree_span = (treeline - sea).max(100.0);
    let max_slope = cfg.max_slope_deg.clamp(10.0, 80.0);
    let moist_base = cfg.moisture.clamp(0.1, 3.0);
    let sed_w = cfg.sediment_weight.clamp(0.0, 0.6);

    let heights = hf.combined_heights();
    let sed = &hf.sediment[..n];
    let flow = &hf.flow[..n];
    let lake = &hf.lake[..n];

    let mut fertility = vec![0.0f32; n];
    let mut sum_f = 0.0f64;
    let mut veg_cnt = 0usize;
    let mut bar_cnt = 0usize;

    let smooth = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let dy_m = ((yp - ym).max(1) as f32) * cell_m;
        let ru = &heights[ym * w..(ym + 1) * w];
        let rc = &heights[y * w..(y + 1) * w];
        let rd = &heights[yp * w..(yp + 1) * w];
        let s_row = &sed[y * w..(y + 1) * w];
        let fl_row = &flow[y * w..(y + 1) * w];
        let lk_row = &lake[y * w..(y + 1) * w];
        let out_row = &mut fertility[y * w..(y + 1) * w];

        for (x, ((((&z, &sd), &fl), &lk), out)) in rc
            .iter()
            .zip(s_row)
            .zip(fl_row)
            .zip(lk_row)
            .zip(out_row)
            .enumerate()
        {
            if !z.is_finite() || z <= sea || lk > 0.25 {
                *out = 0.0;
                bar_cnt += 1;
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let dx_m = ((xp - xm).max(1) as f32) * cell_m;
            let gx = (rc.get(xp).copied().unwrap_or(z) - rc.get(xm).copied().unwrap_or(z)) / dx_m;
            let gy = (rd.get(x).copied().unwrap_or(z) - ru.get(x).copied().unwrap_or(z)) / dy_m;
            let slope_deg = gx.hypot(gy).atan().to_degrees();

            let rel_h = (z - sea) / tree_span;
            let thermal = 1.0 - smooth(0.55, 1.20, rel_h);
            let slope_ok = 1.0 - smooth(max_slope * 0.55, max_slope * 1.15, slope_deg);
            let hydro_boost = (fl.max(0.0).ln_1p() * 0.07).min(0.45);
            let moist_raw = moist_base * (0.72 + 0.28 * slope_ok) + hydro_boost;
            let moisture_f = (moist_raw / (moist_raw + 0.40)).clamp(0.0, 1.0);
            let soil_f = (1.0 - sed_w) + sed_w * (sd.max(0.0) / (sd.max(0.0) + 1.5));

            let val = (thermal * slope_ok * moisture_f * soil_f).clamp(0.0, 1.0);
            *out = val;
            sum_f += val as f64;
            if val >= 0.35 {
                veg_cnt += 1;
            }
            if val < 0.15 {
                bar_cnt += 1;
            }
        }
    }

    BiomeIndexField {
        width: w,
        height: h,
        fertility,
        mean_fertility: (sum_f / n as f64) as f32,
        vegetated_pct: (veg_cnt as f32 * 100.0) / n as f32,
        barren_pct: (bar_cnt as f32 * 100.0) / n as f32,
    }
}

/// Procedural selector computing a `[0.0, 1.0]` Whittaker/Holdridge vegetation fertility mask
/// plus ecological summary telemetry (`mask_biome_index`, DSL op #100).
#[inline(never)]
pub fn mask_biome_index(hf: &HeightField, cfg: BiomeIndexConfig) -> (MaskField, BiomeIndexField) {
    let field = compute_biome_index(hf, cfg);
    let mask = MaskField {
        width: field.width,
        height: field.height,
        values: field.fertility.clone(),
    };
    (mask, field)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn mask_generators_algebra_blur_and_hardness_work_cleanly() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 2000.0, BlendMode::Replace);

        let m_hi = mask_height(&hf, 900.0, 2200.0, 150.0);
        let m_sl = mask_slope(&hf, 25.0, 85.0, 6.0);
        let m_cv = mask_curvature(&hf, CurvatureMode::Convex, 1.5);
        let m_cc = mask_curvature(&hf, CurvatureMode::Concave, 1.5);
        let m_fl = mask_flow(&hf, 1.0, 1.0);
        let m_ca = mask_cavity(&hf, 4, 1.2);

        for m in [&m_hi, &m_sl, &m_cv, &m_cc, &m_fl, &m_ca] {
            assert_eq!(m.len(), 64 * 64);
            let (lo, hi) = m.range();
            assert!(lo >= 0.0 && hi <= 1.0);
        }
        assert!(m_hi.mean() > 0.05 && m_hi.mean() < 0.95);
        assert!(m_sl.mean() > 0.05);
        assert!(m_cv.mean() > 0.02 && m_cc.mean() > 0.02);
        assert!(m_ca.mean() > 0.01);

        let cliff = mask_combine(&m_hi, Some(&m_sl), MaskCombineOp::Mul).unwrap();
        let inv = mask_combine(&cliff, None, MaskCombineOp::Invert).unwrap();
        for (&a, &b) in cliff.values.iter().zip(inv.values.iter()) {
            assert!((a + b - 1.0).abs() < 1e-5);
        }
        let blurred = mask_blur(&cliff, 3);
        let (blo, bhi) = blurred.range();
        assert!(blo >= 0.0 && bhi <= 1.0);

        apply_hardness_mask(&mut hf, &blurred, 0.12, 0.94);
        assert!(hf.hardness.iter().all(|&h| (0.05..=0.98).contains(&h)));
    }

    #[test]
    fn insolation_and_sky_view_capture_north_south_asymmetry_and_valleys() {
        // Build a clean East-West triangular mountain ridge across the middle (y = 32):
        // y < 32 slopes down toward -Z (North-facing), y > 32 slopes down toward +Z (South-facing).
        let mut hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 2048.0,
                max_elevation_m: 1200.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..64 {
            let dist = (y as f32 - 32.0).abs();
            let elev = (950.0 - dist * 28.0).max(50.0);
            for x in 0..64 {
                hf.bedrock[y * 64 + x] = elev;
            }
        }

        let north_hem = compute_insolation(&hf, 45.0);
        assert!(north_hem.insolation.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(north_hem.sky_view.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        // North-facing mid-slope (y=18) vs South-facing mid-slope (y=46)
        let n_slope = north_hem.insolation[18 * 64 + 32];
        let s_slope = north_hem.insolation[46 * 64 + 32];
        assert!(
            s_slope > n_slope + 0.25,
            "at +45°N, south-facing slope ({s_slope:.3}) must receive far more insolation than north-facing ({n_slope:.3})"
        );

        // Southern hemisphere (-45°S) reverses the asymmetry
        let south_hem = compute_insolation(&hf, -45.0);
        assert!(
            south_hem.insolation[18 * 64 + 32] > south_hem.insolation[46 * 64 + 32] + 0.25,
            "at -45°S, north-facing slope must receive more insolation than south-facing"
        );

        // Deep V-valley has lower Sky-View Factor than exposed ridge crest
        let mut valley = HeightField::new(64, 64, hf.scale);
        for y in 0..64 {
            let elev = 100.0 + (y as f32 - 32.0).abs() * 32.0;
            for x in 0..64 {
                valley.bedrock[y * 64 + x] = elev;
            }
        }
        let v_ins = compute_insolation(&valley, 45.0);
        let svf_valley = v_ins.sky_view[32 * 64 + 32];
        let svf_ridge = north_hem.sky_view[32 * 64 + 32];
        assert!(
            svf_ridge > svf_valley + 0.20,
            "ridge SVF ({svf_ridge:.3}) must exceed valley floor SVF ({svf_valley:.3})"
        );

        let m = mask_insolation(&hf, 45.0);
        assert_eq!(m.len(), 64 * 64);
        assert!((m.values[46 * 64 + 32] - s_slope).abs() < 1e-6);
    }

    #[test]
    fn snow_avalanche_and_wind_drift_conserve_mass_and_shed_cliffs_into_sheltered_valley() {
        // High plateau (y < 20) -> sheer >58° cliff (y 20..28) -> sheltered concave valley (y >= 28),
        // all well above snowline (500m) so every cell starts snow-covered.
        let mut hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 1280.0, // cell_m = 20.3m
                max_elevation_m: 2000.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..64 {
            let z = if y < 20 {
                1600.0
            } else if y < 28 {
                // 320m drop over 8 cells (~162m) => ~63° steep cliff face
                1600.0 - (y - 20) as f32 * 40.0
            } else {
                // Concave sheltered basin floor dipping slightly at y = 34
                let dy = (y as f32 - 34.0).abs();
                1240.0 + dy * 1.5
            };
            for x in 0..64 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = z;
            }
        }

        let cfg = SnowDriftConfig {
            snowline_m: 500.0,
            max_slope_deg: 36.0,
            wind_azimuth_deg: 90.0, // wind blowing +Z (down the cliff into the valley)
            iterations: 30,
            drift_strength: 0.7,
        };
        let field = compute_snow_drift(&hf, cfg);
        assert!(field.depth_m.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(field.initial_mass > 1000.0);

        // 1. Strict snow mass conservation (< 1e-4 relative error)
        let rel_err = ((field.final_mass - field.initial_mass) / field.initial_mass).abs();
        assert!(
            rel_err < 1e-4,
            "snow drift violated mass conservation: init={:.3} final={:.3} rel_err={rel_err:.2e}",
            field.initial_mass,
            field.final_mass
        );

        // 2. Steep cliff face (y=23) sheds snow while sheltered foot-of-cliff basin (y=29..32) accumulates deeper drift
        let cliff_snow = field.depth_m[23 * 64 + 32];
        let valley_drift = field.depth_m[30 * 64 + 32];
        assert!(
            valley_drift > cliff_snow * 2.5,
            "expected sheltered valley drift ({valley_drift:.2}m) >> steep cliff snow ({cliff_snow:.2}m)"
        );

        // 3. Normalized mask lies strictly in [0, 1]
        let m = mask_snow_drift(&hf, cfg);
        let (lo, hi) = m.range();
        assert!(lo >= 0.0 && hi <= 1.0 && hi > 0.99);
    }

    #[test]
    fn viewshed_wall_blocks_geometric_shadow_and_tall_tower_restores_los() {
        // Flat plane (z = 100m, 65x65, 640m x 640m => cell = 10m) with a 60m-tall E-W wall at y = 32
        let mut hf = HeightField::new(
            65,
            65,
            WorldScale {
                world_size_m: 640.0,
                max_elevation_m: 400.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        hf.bedrock.fill(100.0);
        for x in 0..65 {
            let i = hf.idx(x, 32);
            hf.bedrock[i] = 160.0;
        }

        // Low observer at y = 16 (height = 10m => obs_z = 110m < 160m wall)
        let low = compute_viewshed(
            &hf,
            ViewshedConfig {
                observer_uv: [0.5, 0.25],
                observer_height_m: 10.0,
                target_height_m: 0.0,
                radius_m: 2000.0,
            },
        );
        assert!(low.visible_area_km2 > 0.15 && low.visible_pct > 40.0 && low.visible_pct < 60.0);

        // 100% of cells in front of the wall (y < 32) must be visible
        for y in 0..32 {
            for x in 0..65 {
                assert_eq!(
                    low.visibility[y * 65 + x],
                    1.0,
                    "cell ({x},{y}) in front of wall must be visible"
                );
            }
        }
        // 100% of cells strictly behind the wall (y >= 34) must be occluded
        for y in 34..65 {
            for x in 0..65 {
                assert_eq!(
                    low.visibility[y * 65 + x],
                    0.0,
                    "cell ({x},{y}) behind blocking wall must be occluded"
                );
            }
        }

        // Raising observer tower to height = 200m (obs_z = 300m >> 160m wall) restores LOS over the wall!
        let high = compute_viewshed(
            &hf,
            ViewshedConfig {
                observer_uv: [0.5, 0.25],
                observer_height_m: 200.0,
                target_height_m: 0.0,
                radius_m: 2000.0,
            },
        );
        assert!(
            high.visible_pct > low.visible_pct + 20.0,
            "tall tower ({:.1}%) must see far more terrain than low observer ({:.1}%)",
            high.visible_pct,
            low.visible_pct
        );
        // Far cells behind wall (y >= 46, geometric clearance > 190m > 160m wall) must be 100% visible
        for y in 46..65 {
            for x in 10..55 {
                assert_eq!(
                    high.visibility[y * 65 + x],
                    1.0,
                    "far cell ({x},{y}) must become visible from 200m tower"
                );
            }
        }
    }

    #[test]
    fn landslide_infinite_slope_matches_analytical_critical_failure_angle() {
        let cfg = LandslideConfig {
            cohesion_kpa: 4.0,
            friction_deg: 32.0,
            wetness: 0.5,
            soil_unit_weight: 19.6,
            min_depth_m: 0.5,
        };
        let z_sed = 2.0f32;
        let analytical_fos = |theta_deg: f32| -> f32 {
            let th = theta_deg.to_radians();
            let (s, c) = th.sin_cos();
            let tan_phi = cfg.friction_deg.to_radians().tan();
            cfg.cohesion_kpa / (cfg.soil_unit_weight * z_sed * s * c)
                + (tan_phi / (s / c)) * (1.0 - cfg.wetness * (9.81 / cfg.soil_unit_weight))
        };

        // Bisect exact analytical critical failure angle theta_c where FoS(theta_c) == 1.0
        let mut lo = 5.0f32;
        let mut hi = 65.0f32;
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if analytical_fos(mid) > 1.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let theta_c = 0.5 * (lo + hi);

        let build_tilted_plane = |slope_deg: f32| -> HeightField {
            let mut hf = HeightField::new(
                32,
                32,
                WorldScale {
                    world_size_m: 310.0, // cell_m = 10.0m
                    max_elevation_m: 1000.0,
                    sea_level_m: 0.0,
                    tileable: false,
                },
            );
            let tan_s = slope_deg.to_radians().tan();
            for y in 0..32 {
                let elev = 100.0 + (y as f32) * 10.0 * tan_s;
                for x in 0..32 {
                    let i = hf.idx(x, y);
                    hf.bedrock[i] = elev - z_sed;
                    hf.sediment[i] = z_sed;
                }
            }
            hf
        };

        // Just below critical failure angle -> stable (FoS > 1.0, hazard < 1.0)
        let stable_deg = theta_c - 0.6;
        let hf_stable = build_tilted_plane(stable_deg);
        let r_stable = compute_landslide_risk(&hf_stable, cfg);
        let center_fos_s = r_stable.factor_of_safety[16 * 32 + 16];
        let exp_s = analytical_fos(stable_deg);
        assert!(
            ((center_fos_s - exp_s) / exp_s).abs() < 0.01,
            "stable FoS mismatch: got {center_fos_s:.4} vs analytical {exp_s:.4}"
        );
        assert!(center_fos_s > 1.0 && r_stable.hazard[16 * 32 + 16] < 1.0);

        // Just above critical failure angle -> unstable (FoS < 1.0, hazard == 1.0)
        let fail_deg = theta_c + 0.6;
        let hf_fail = build_tilted_plane(fail_deg);
        let r_fail = compute_landslide_risk(&hf_fail, cfg);
        let center_fos_f = r_fail.factor_of_safety[16 * 32 + 16];
        let exp_f = analytical_fos(fail_deg);
        assert!(
            ((center_fos_f - exp_f) / exp_f).abs() < 0.01,
            "failure FoS mismatch: got {center_fos_f:.4} vs analytical {exp_f:.4}"
        );
        assert!(center_fos_f < 1.0 && (r_fail.hazard[16 * 32 + 16] - 1.0).abs() < 1e-6);
        assert!(r_fail.high_risk_pct > 95.0 && r_fail.high_risk_area_km2 > 0.05);

        let m = mask_landslide(&hf_fail, cfg);
        assert_eq!(m.len(), 32 * 32);
        assert!(m.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn geomorphon_classifies_synthetic_cone_and_v_trough_accurately() {
        let scale = WorldScale {
            world_size_m: 640.0, // cell_m = 10.0m for 65x65
            max_elevation_m: 1000.0,
            sea_level_m: -100.0,
            tileable: false,
        };
        let cfg = GeomorphonConfig {
            lookup_m: 50.0,
            flatness_deg: 1.5,
        };

        // 1. Synthetic symmetric cone: apex at (32, 32) -> Peak; smooth outer flank -> Slope
        let mut cone = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let r_m = ((x as f32 - 32.0).hypot(y as f32 - 32.0)) * 10.0;
                let i = cone.idx(x, y);
                cone.bedrock[i] = (500.0 - 0.35 * r_m).max(0.0);
            }
        }
        let gf_cone = classify_geomorphons(&cone, cfg);
        assert_eq!(
            gf_cone.classes[32 * 65 + 32],
            GeomorphonClass::Peak,
            "cone apex must be classified as Peak"
        );
        assert_eq!(
            gf_cone.classes[32 * 65 + 54],
            GeomorphonClass::Slope,
            "cone outer flank must be classified as Slope"
        );
        assert!(gf_cone.class_fraction(GeomorphonClass::Slope) > 0.35);

        // 2. Synthetic periodic V-trough / ridge-valley-ridge waveform along X (invariant along Y):
        //    trough bottom at x = 32 -> Valley; flanking crests at x = 16 and x = 48 -> Ridge
        let mut trough = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let d_valley = (x as f32 - 32.0).abs();
                // Triangle wave peaking at x=16 and x=48, trough at x=32
                let h = if d_valley <= 16.0 {
                    100.0 + d_valley * 10.0 * 0.45
                } else {
                    100.0 + (32.0 - d_valley).max(0.0) * 10.0 * 0.45
                };
                let i = trough.idx(x, y);
                trough.bedrock[i] = h;
            }
        }
        let gf_trough = classify_geomorphons(&trough, cfg);
        assert_eq!(
            gf_trough.classes[32 * 65 + 32],
            GeomorphonClass::Valley,
            "V-trough floor must be classified as Valley"
        );
        assert_eq!(
            gf_trough.classes[32 * 65 + 16],
            GeomorphonClass::Ridge,
            "left trough rim crest must be classified as Ridge"
        );
        assert_eq!(
            gf_trough.classes[32 * 65 + 48],
            GeomorphonClass::Ridge,
            "right trough rim crest must be classified as Ridge"
        );

        let ridge_mask = mask_landform(&trough, "ridge", cfg).unwrap();
        assert!((ridge_mask.values[32 * 65 + 16] - 1.0).abs() < 1e-6);
        assert!((ridge_mask.values[32 * 65 + 32] - 0.0).abs() < 1e-6);
        assert!(mask_landform(&trough, "bogus_class", cfg).is_err());
    }

    #[test]
    fn flood_surge_respects_levee_ring_and_inundates_after_breach() {
        let scale = WorldScale {
            world_size_m: 640.0, // cell_m = 10.0m for 65x65
            max_elevation_m: 500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let r_m = (x as f32 - 32.0).hypot(y as f32 - 32.0) * 10.0;
                let i = hf.idx(x, y);
                hf.bedrock[i] = if r_m < 120.0 {
                    -5.0 // Lowland inland polder 20m below surge level
                } else if r_m <= 165.0 {
                    30.0 // Intact continuous levee ring well above surge level
                } else {
                    0.0 // Outer coastal plain connected to map boundary
                };
            }
        }

        let cfg = FloodConfig {
            mode: FloodMode::Surge,
            level_m: 15.0,
            max_depth_m: None,
        };
        let protected = simulate_flood(&hf, cfg);
        assert_eq!(
            protected.depth_m[32 * 65 + 32],
            0.0,
            "intact levee ring must completely shield inland polder from storm surge"
        );
        assert!(
            (protected.depth_m[2 * 65 + 2] - 15.0).abs() < 1e-4,
            "outer coastal plain must flood to exact surge level 15m"
        );
        assert!((protected.max_depth_m - 15.0).abs() < 1e-4);

        // Carve a breach across the East levee wall (y=31..=33, x=43..=50)
        for y in 31..=33 {
            for x in 43..=50 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = 0.0;
            }
        }
        let breached = simulate_flood(&hf, cfg);
        assert!(
            (breached.depth_m[32 * 65 + 32] - 20.0).abs() < 1e-4,
            "breached levee must flood polder center to exact 20.0m depth, got {}",
            breached.depth_m[32 * 65 + 32]
        );
        assert!((breached.max_depth_m - 20.0).abs() < 1e-4);
        assert!(breached.total_volume_m3 > protected.total_volume_m3 + 500_000.0);

        let (m, _) = mask_flood(&hf, cfg);
        assert!((m.values[32 * 65 + 32] - 1.0).abs() < 1e-5);
        assert!(m.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn flood_lake_priority_flood_matches_analytical_bowl_depth_and_volume() {
        // 129x129 grid over 1280m x 1280m => cell_m = 10.0m, cell_area = 100.0 m^2
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(129, 129, scale);
        let rim_h = 100.0f32;
        let radius_m = 300.0f32;
        let center_depth = 40.0f32;

        for y in 0..129 {
            for x in 0..129 {
                let r_m = (x as f32 - 64.0).hypot(y as f32 - 64.0) * 10.0;
                let i = hf.idx(x, y);
                hf.bedrock[i] = if r_m < radius_m {
                    let u = r_m / radius_m;
                    rim_h - center_depth * (1.0 - u * u)
                } else {
                    rim_h
                };
            }
        }

        let res = simulate_flood(
            &hf,
            FloodConfig {
                mode: FloodMode::Lake,
                level_m: 0.0,
                max_depth_m: None,
            },
        );
        assert!(
            (res.max_depth_m - center_depth).abs() < 1e-4,
            "expected exact center spill depth {center_depth}m, got {}",
            res.max_depth_m
        );
        assert!(
            (res.filled_elevation_m[64 * 129 + 64] - rim_h).abs() < 1e-4,
            "expected filled surface at rim {rim_h}m"
        );
        // Exact analytical paraboloid volume: V = 0.5 * pi * R^2 * D
        let exact_vol = 0.5 * std::f64::consts::PI * (radius_m as f64).powi(2) * (center_depth as f64);
        let rel_err = ((res.total_volume_m3 - exact_vol) / exact_vol).abs();
        assert!(
            rel_err < 0.005,
            "Priority-Flood volume {:.2} m^3 deviates from exact {:.2} m^3 by {:.4}%",
            res.total_volume_m3,
            exact_vol,
            rel_err * 100.0
        );
        assert!(res.flooded_area_pct > 15.0 && res.flooded_area_pct < 20.0);
    }

    #[test]
    fn twi_matches_analytical_tilted_plane_and_highlights_v_valley_over_ridge() {
        // 1. Uniform tilted plane sloping down in +Y with exact tan(beta) = 0.25, cell_m = 10.0m
        let scale = WorldScale {
            world_size_m: 640.0, // 65x65 => exact cell_m = 10.0m
            max_elevation_m: 500.0,
            sea_level_m: -100.0,
            tileable: false,
        };
        let tan_b = 0.25f32;
        let mut plane = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let z = 300.0 - (y as f32) * 10.0 * tan_b;
            for x in 0..65 {
                let i = plane.idx(x, y);
                plane.bedrock[i] = z;
            }
        }
        let tf = compute_twi(&plane, TwiConfig::default());
        // Along center column x=32, specific catchment a(y) = (y + 1) * 10m -> exact TWI(y) = ln((y+1)*10 / 0.25)
        let mut prev = f32::NEG_INFINITY;
        for y in 1..25 {
            let got = tf.twi[y * 65 + 32];
            let exact = (((y + 1) as f32) * 10.0 / tan_b).ln();
            assert!(
                (got - exact).abs() < 0.02,
                "row y={y}: expected analytical TWI {exact:.4}, got {got:.4}"
            );
            assert!(got > prev, "TWI must increase monotonically downslope");
            prev = got;
        }

        // 2. V-shaped valley sloping gently down in +Y (trough at x=32, ridges at x=0 and x=64)
        let mut valley = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let dx_m = (x as f32 - 32.0).abs() * 10.0;
                let dy_m = (y as f32) * 10.0;
                let i = valley.idx(x, y);
                valley.bedrock[i] = 200.0 + 0.35 * dx_m - 0.04 * dy_m;
            }
        }
        let vtwi = compute_twi(&valley, TwiConfig::default());
        let valley_floor_twi = vtwi.twi[48 * 65 + 32];
        let ridge_crest_twi = vtwi.twi[48 * 65 + 4];
        assert!(
            valley_floor_twi > ridge_crest_twi + 3.5,
            "V-valley floor TWI ({valley_floor_twi:.2}) must greatly exceed ridge TWI ({ridge_crest_twi:.2})"
        );
        assert!(vtwi.p95_twi > vtwi.mean_twi);

        let (m, _) = mask_twi(&valley, TwiConfig::default());
        assert_eq!(m.len(), 65 * 65);
        assert!(m.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(m.values[48 * 65 + 32] > m.values[48 * 65 + 4] + 0.4);
    }

    #[test]
    fn insolation_kwh_seasons_and_east_west_canyon_horizon_self_shadowing() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 1500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // 1. Flat plane at z=200m: summer solstice > equinox > winter solstice at 45°N
        let mut flat = HeightField::new(65, 65, scale);
        flat.bedrock.fill(200.0);

        let eq = compute_insolation_with_config(
            &flat,
            InsolationConfig {
                latitude_deg: 45.0,
                declination_deg: SolarSeason::Equinox.declination_deg(),
                samples: 13,
            },
        );
        let sum = compute_insolation_with_config(
            &flat,
            InsolationConfig {
                latitude_deg: 45.0,
                declination_deg: SolarSeason::Summer.declination_deg(),
                samples: 13,
            },
        );
        let win = compute_insolation_with_config(
            &flat,
            InsolationConfig {
                latitude_deg: 45.0,
                declination_deg: SolarSeason::Winter.declination_deg(),
                samples: 13,
            },
        );
        assert!(
            sum.mean_kwh > eq.mean_kwh && eq.mean_kwh > win.mean_kwh && win.mean_kwh > 1.0,
            "expected summer ({:.2}) > equinox ({:.2}) > winter ({:.2}) kWh/m^2/day",
            sum.mean_kwh,
            eq.mean_kwh,
            win.mean_kwh
        );
        assert!(eq.shadowed_pct < 0.01, "unobstructed flat plane must have 0% self-shadowing");

        // 2. Deep East-West canyon at y=32 (floor at 200m, towering 950m ridges on North & South rims):
        //    canyon floor has identical flat normal and elevation (200m) to `flat`, yet receives far less
        //    daily kWh/m^2/day strictly due to horizon self-shadowing!
        let mut canyon = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let dy = (y as isize - 32).unsigned_abs();
            let elev = if dy <= 2 {
                200.0 // Flat canyon floor at exact same 200m elevation
            } else if dy <= 10 {
                200.0 + ((dy - 2) as f32 / 8.0) * 750.0
            } else {
                950.0
            };
            for x in 0..65 {
                let i = canyon.idx(x, y);
                canyon.bedrock[i] = elev;
            }
        }
        let can_eq = compute_insolation_with_config(
            &canyon,
            InsolationConfig {
                latitude_deg: 45.0,
                declination_deg: 0.0,
                samples: 13,
            },
        );
        let floor_kwh = can_eq.daily_kwh[32 * 65 + 32];
        let flat_kwh = eq.daily_kwh[32 * 65 + 32];
        assert!(
            floor_kwh < flat_kwh * 0.45,
            "deep E-W canyon floor ({floor_kwh:.2} kWh) must be heavily horizon-shadowed vs flat plane ({flat_kwh:.2} kWh)"
        );
        assert!(can_eq.shadowed_pct > 5.0);
    }

    #[test]
    fn winstral_wind_exposure_distinguishes_windward_vs_leeward_and_mirrors_on_reversal() {
        // Symmetric North-South ridge along x = 32: West flank (x < 32), Crest (x = 32), East flank (x > 32)
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut ridge = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let d_m = (x as f32 - 32.0).abs() * 20.0;
                let i = ridge.idx(x, y);
                ridge.bedrock[i] = (600.0 - 0.55 * d_m).max(50.0);
            }
        }

        // 1. West wind (azimuth = 270°, blowing FROM West -X toward East +X)
        let west_cfg = WindExposureConfig {
            azimuth_deg: 270.0,
            sector_deg: 30.0,
            max_dist_m: 320.0,
        };
        let wf = compute_wind_exposure(&ridge, west_cfg);
        let west_flank_exp = wf.exposure[32 * 65 + 22]; // x=22 (windward)
        let crest_exp = wf.exposure[32 * 65 + 32];      // x=32 (crest)
        let east_flank_exp = wf.exposure[32 * 65 + 42]; // x=42 (leeward)
        assert!(
            west_flank_exp > east_flank_exp + 0.45 && crest_exp > east_flank_exp + 0.45,
            "under West wind, windward ({west_flank_exp:.3}) & crest ({crest_exp:.3}) must exceed leeward ({east_flank_exp:.3})"
        );
        assert!(wf.sx_deg[32 * 65 + 22] < -10.0 && wf.sx_deg[32 * 65 + 42] > 10.0);
        assert!(wf.exposed_pct > 25.0 && wf.sheltered_pct > 25.0);

        // 2. Reverse wind to East wind (azimuth = 90°, blowing FROM East +X toward West -X): exact mirror!
        let east_cfg = WindExposureConfig {
            azimuth_deg: 90.0,
            ..west_cfg
        };
        let ef = compute_wind_exposure(&ridge, east_cfg);
        assert!(
            (ef.exposure[32 * 65 + 42] - west_flank_exp).abs() < 1e-3,
            "East wind must mirror West flank exposure onto East flank"
        );
        assert!(
            (ef.exposure[32 * 65 + 22] - east_flank_exp).abs() < 1e-3,
            "East wind must mirror East flank shelter onto West flank"
        );

        let (m, _) = mask_wind_exposure(&ridge, west_cfg);
        assert!(m.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn tpi_integral_image_is_zero_on_tilted_plane_matches_bruteforce_and_separates_ridges_valleys() {
        let scale = WorldScale {
            world_size_m: 640.0, // 65x65 => exact cell_m = 10.0m
            max_elevation_m: 1000.0,
            sea_level_m: -100.0,
            tileable: false,
        };

        // 1. Uniform tilted plane: interior TPI must be identically 0.0 (< 1e-4)
        let mut plane = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = plane.idx(x, y);
                plane.bedrock[i] = 100.0 + (x as f32) * 3.5 + (y as f32) * 2.25;
            }
        }
        let cfg = TpiConfig {
            radius_m: 60.0, // r_out = 6 cells
            inner_radius_m: 0.0,
            mode: TpiMode::Both,
        };
        let tp_plane = compute_tpi(&plane, cfg);
        for y in 8..57 {
            for x in 8..57 {
                let v = tp_plane.tpi[y * 65 + x];
                assert!(
                    v.abs() < 1e-4,
                    "tilted plane interior TPI at ({x},{y}) = {v:.6} must be 0.0"
                );
            }
        }

        // 2. Ridge + Valley synthetic terrain: verify exact match vs brute-force neighborhood mean
        let mut terrain = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let peak = 250.0 * (-(((x as f32 - 20.0).powi(2) + (y as f32 - 32.0).powi(2)) / 72.0)).exp();
                let pit = -220.0 * (-(((x as f32 - 46.0).powi(2) + (y as f32 - 32.0).powi(2)) / 72.0)).exp();
                let i = terrain.idx(x, y);
                terrain.bedrock[i] = 400.0 + peak + pit;
            }
        }
        let tf = compute_tpi(&terrain, cfg);
        assert!(
            tf.tpi[32 * 65 + 20] > 60.0,
            "peak must have strongly positive TPI, got {:.2}",
            tf.tpi[32 * 65 + 20]
        );
        assert!(
            tf.tpi[32 * 65 + 46] < -50.0,
            "pit/valley must have strongly negative TPI, got {:.2}",
            tf.tpi[32 * 65 + 46]
        );
        assert!(tf.mean_tri > 1.0 && tf.ridge_pct > 2.0 && tf.valley_pct > 2.0);

        // Compare SAT TPI against explicit brute-force mean at multiple probe points
        let r = 6usize;
        for &(px, py) in &[(20usize, 32usize), (46, 32), (32, 32), (12, 18), (50, 48)] {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for ny in py.saturating_sub(r)..=(py + r).min(64) {
                for nx in px.saturating_sub(r)..=(px + r).min(64) {
                    if nx == px && ny == py {
                        continue;
                    }
                    sum += terrain.elevation(nx, ny) as f64;
                    cnt += 1;
                }
            }
            let brute = (terrain.elevation(px, py) as f64 - sum / cnt as f64) as f32;
            let sat_v = tf.tpi[py * 65 + px];
            assert!(
                (sat_v - brute).abs() < 1e-4,
                "SAT TPI ({sat_v:.6}) vs brute-force ({brute:.6}) mismatch at ({px},{py})"
            );
        }

        // Verify annular window & ridge/valley mask modes
        let (m_r, _) = mask_tpi(
            &terrain,
            TpiConfig {
                radius_m: 80.0,
                inner_radius_m: 20.0,
                mode: TpiMode::Ridge,
            },
        );
        assert!(m_r.values[32 * 65 + 20] > 0.8 && m_r.values[32 * 65 + 46] < 0.01);
        let (m_v, _) = mask_tpi(
            &terrain,
            TpiConfig {
                radius_m: 80.0,
                inner_radius_m: 20.0,
                mode: TpiMode::Valley,
            },
        );
        assert!(m_v.values[32 * 65 + 46] > 0.8 && m_v.values[32 * 65 + 20] < 0.01);
    }

    #[test]
    fn rothermel_wildfire_couples_slope_wind_monotonically_and_mirrors_on_wind_reversal() {
        // Symmetric North-South ridge along x = 32 (flanks at ~31° slope) + flat apron at x <= 6 & x >= 58
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut ridge = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let d_m = (x as f32 - 32.0).abs() * 20.0;
                let i = ridge.idx(x, y);
                ridge.bedrock[i] = (450.0 - 0.60 * d_m).max(150.0);
            }
        }

        // 1. West wind (azimuth = 270°, pushing fire East +X upslope on West flank x=24, downslope on East flank x=40)
        let wf15 = compute_wildfire_risk(
            &ridge,
            WildfireConfig {
                azimuth_deg: 270.0,
                wind_speed_ms: 15.0,
                dryness: 0.7,
            },
        );
        let west_up = wf15.hazard[32 * 65 + 24];
        let east_down = wf15.hazard[32 * 65 + 40];
        let flat_apron = wf15.hazard[32 * 65 + 3];
        assert!(
            west_up > east_down + 0.15 && west_up > flat_apron + 0.25,
            "wind-driven upslope ({west_up:.3}) must greatly exceed leeward ({east_down:.3}) & flat ({flat_apron:.3})"
        );

        // 2. Increasing wind_speed strictly increases upslope wildfire hazard monotonically
        let wf5 = compute_wildfire_risk(
            &ridge,
            WildfireConfig {
                azimuth_deg: 270.0,
                wind_speed_ms: 5.0,
                dryness: 0.7,
            },
        );
        let wf25 = compute_wildfire_risk(
            &ridge,
            WildfireConfig {
                azimuth_deg: 270.0,
                wind_speed_ms: 25.0,
                dryness: 0.7,
            },
        );
        assert!(
            wf5.hazard[32 * 65 + 24] < wf15.hazard[32 * 65 + 24]
                && wf15.hazard[32 * 65 + 24] < wf25.hazard[32 * 65 + 24],
            "upslope wildfire risk must increase strictly monotonically with wind speed"
        );

        // 3. Reversing wind to East wind (azimuth = 90°) mirrors wildfire hazard identically
        let ef15 = compute_wildfire_risk(
            &ridge,
            WildfireConfig {
                azimuth_deg: 90.0,
                wind_speed_ms: 15.0,
                dryness: 0.7,
            },
        );
        assert!((ef15.hazard[32 * 65 + 40] - west_up).abs() < 1e-4);
        assert!((ef15.hazard[32 * 65 + 24] - east_down).abs() < 1e-4);

        let (m, _) = mask_wildfire(&ridge, WildfireConfig::default());
        assert!(m.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn rusle_soil_erosion_matches_analytical_moore_burch_ls_and_linear_factors() {
        // Uniform south-sloping plane: h(x, y) = 400 - 0.18 * y_m (cell_m = 20m => tan(beta) = 0.18)
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 600.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut steep = HeightField::new(65, 65, scale);
        let mut gentle = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let ym = y as f32 * 20.0;
            for x in 0..65 {
                let i = steep.idx(x, y);
                steep.bedrock[i] = 400.0 - 0.18 * ym;
                gentle.bedrock[i] = 400.0 - 0.02 * ym;
            }
        }

        let cfg = RusleConfig {
            r_factor: 250.0,
            k_factor: 0.28,
            c_factor: 0.15,
            p_factor: 1.0,
            severe_threshold: 25.0,
        };
        let (m_steep, r_steep) = mask_soil_erosion(&steep, cfg);
        let (_, r_gentle) = mask_soil_erosion(&gentle, cfg);

        // At interior cell (32, 20): specific catchment area a = (20 + 1) * 20 = 420m
        let idx = 20 * 65 + 32;
        let sin_b = 0.18f32 / (1.0f32 + 0.18 * 0.18).sqrt();
        let expected_ls = (420.0f32 / 22.13).powf(0.4) * (sin_b / 0.0896).powf(1.3);
        let expected_a = 250.0 * 0.28 * expected_ls * 0.15 * 1.0;
        let rel_err = (r_steep.loss_t_ha_yr[idx] - expected_a).abs() / expected_a;
        assert!(
            rel_err < 0.02,
            "RUSLE analytical mismatch: got {:.3}, expected {:.3} (rel_err={rel_err:.4})",
            r_steep.loss_t_ha_yr[idx],
            expected_a
        );

        // Exact linear scaling with R, K, C, P
        let r_2r = compute_rusle(&steep, RusleConfig { r_factor: 500.0, ..cfg });
        let r_2k = compute_rusle(&steep, RusleConfig { k_factor: 0.56, ..cfg });
        let r_2c = compute_rusle(&steep, RusleConfig { c_factor: 0.30, ..cfg });
        let r_hp = compute_rusle(&steep, RusleConfig { p_factor: 0.50, ..cfg });
        assert!((r_2r.loss_t_ha_yr[idx] / r_steep.loss_t_ha_yr[idx] - 2.0).abs() < 1e-4);
        assert!((r_2k.loss_t_ha_yr[idx] / r_steep.loss_t_ha_yr[idx] - 2.0).abs() < 1e-4);
        assert!((r_2c.loss_t_ha_yr[idx] / r_steep.loss_t_ha_yr[idx] - 2.0).abs() < 1e-4);
        assert!((r_hp.loss_t_ha_yr[idx] / r_steep.loss_t_ha_yr[idx] - 0.5).abs() < 1e-4);

        // Steep catchment loss vastly exceeds gentle plain loss
        assert!(
            r_steep.mean_loss_t_ha_yr > r_gentle.mean_loss_t_ha_yr * 10.0,
            "steep loss ({:.2}) must greatly exceed gentle ({:.2})",
            r_steep.mean_loss_t_ha_yr,
            r_gentle.mean_loss_t_ha_yr
        );
        assert!(m_steep.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn rusle_soil_erosion_is_zero_on_flat_plain_and_submerged_water() {
        let mut flat = HeightField::new(33, 33, WorldScale::default());
        flat.bedrock.fill(100.0);
        let r_flat = compute_rusle(&flat, RusleConfig::default());
        assert_eq!(r_flat.severe_erosion_pct, 0.0);
        assert_eq!(r_flat.max_loss_t_ha_yr, 0.0);

        // Submerge top half below sea level; verify submerged cells & interior flat plateau are zero
        for y in 0..16 {
            for x in 0..33 {
                let i = flat.idx(x, y);
                flat.bedrock[i] = -20.0;
            }
        }
        let r = compute_rusle(&flat, RusleConfig::default());
        assert_eq!(r.loss_t_ha_yr[5 * 33 + 16], 0.0, "submerged cells must have zero soil loss");
        assert_eq!(r.loss_t_ha_yr[25 * 33 + 16], 0.0, "flat plateau must have zero soil loss");
    }

    #[test]
    fn svf_is_unity_on_flat_plane_low_in_sinkhole_canyon_and_high_on_ridge() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // 1. Flat horizontal plane => exact SVF == 1.000 everywhere
        let mut flat = HeightField::new(65, 65, scale);
        flat.bedrock.fill(200.0);
        let f_svf = compute_svf(&flat, SvfConfig::default());
        assert!((f_svf.svf[32 * 65 + 32] - 1.0).abs() < 1e-4);
        assert!((f_svf.mean_svf - 1.0).abs() < 1e-4);
        assert_eq!(f_svf.enclosed_pct, 0.0);

        // 2. Deep circular sinkhole centered at (20, 32) + sharp ridge peak at (46, 32)
        let mut relief = HeightField::new(65, 65, scale);
        relief.bedrock.fill(250.0);
        for y in 0..65 {
            for x in 0..65 {
                let d_pit = ((x as f32 - 20.0).hypot(y as f32 - 32.0)) * 20.0;
                let d_peak = ((x as f32 - 46.0).hypot(y as f32 - 32.0)) * 20.0;
                let i = relief.idx(x, y);
                if d_pit < 120.0 {
                    relief.bedrock[i] -= 180.0 * (1.0 - d_pit / 120.0);
                }
                if d_peak < 140.0 {
                    relief.bedrock[i] += 160.0 * (1.0 - d_peak / 140.0);
                }
            }
        }
        let (m, s) = mask_svf(
            &relief,
            SvfConfig {
                azimuths: 16,
                radius_m: 200.0,
                enclosed_threshold: 0.75,
            },
        );
        let pit_svf = s.svf[32 * 65 + 20];
        let ridge_svf = s.svf[32 * 65 + 46];
        assert!(pit_svf < 0.50, "deep sinkhole bottom SVF must be < 0.50, got {pit_svf:.3}");
        assert!(ridge_svf > 0.90, "ridge peak SVF must be > 0.90, got {ridge_svf:.3}");
        assert!(s.enclosed_pct > 0.5);
        assert!(m.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn svf_is_rotationally_isotropic_and_consistent_across_8_and_16_azimuths() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut bowl = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let r = (x as f32 - 32.0).hypot(y as f32 - 32.0) * 20.0;
                let i = bowl.idx(x, y);
                bowl.bedrock[i] = (r * 0.85).min(240.0);
            }
        }
        let s8 = compute_svf(&bowl, SvfConfig { azimuths: 8, radius_m: 200.0, enclosed_threshold: 0.75 });
        let s16 = compute_svf(&bowl, SvfConfig { azimuths: 16, radius_m: 200.0, enclosed_threshold: 0.75 });
        let c8 = s8.svf[32 * 65 + 32];
        let c16 = s16.svf[32 * 65 + 32];
        assert!((c8 - c16).abs() < 0.03, "8-az ({c8:.3}) vs 16-az ({c16:.3}) mismatch");
        // 4 symmetric cardinal rim points must have identical SVF
        let e = s16.svf[32 * 65 + 37];
        let w = s16.svf[32 * 65 + 27];
        let n = s16.svf[27 * 65 + 32];
        let s = s16.svf[37 * 65 + 32];
        assert!((e - w).abs() < 1e-3 && (n - s).abs() < 1e-3 && (e - n).abs() < 1e-3);
    }

    #[test]
    fn yokoyama_openness_is_90_on_flat_and_separates_convex_ridge_vs_concave_valley() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // 1. Flat horizontal plane => Phi_L == 90.0° and Psi_L == 90.0° (error < 1e-3)
        let mut flat = HeightField::new(65, 65, scale);
        flat.bedrock.fill(200.0);
        let f_op = compute_openness(&flat, OpennessConfig::default());
        assert!((f_op.pos_deg[32 * 65 + 32] - 90.0).abs() < 1e-3);
        assert!((f_op.neg_deg[32 * 65 + 32] - 90.0).abs() < 1e-3);
        assert!((f_op.mean_pos_deg - 90.0).abs() < 1e-3);
        assert!((f_op.mean_neg_deg - 90.0).abs() < 1e-3);

        // 2. Convex ridge crest along x = 20 & concave V-valley trough along x = 44
        let mut terrain = HeightField::new(65, 65, scale);
        terrain.bedrock.fill(250.0);
        for y in 0..65 {
            for x in 0..65 {
                let dx_r = (x as f32 - 20.0).abs() * 20.0;
                let dx_v = (x as f32 - 44.0).abs() * 20.0;
                let i = terrain.idx(x, y);
                if dx_r < 160.0 {
                    terrain.bedrock[i] += 120.0 * (1.0 - dx_r / 160.0);
                }
                if dx_v < 160.0 {
                    terrain.bedrock[i] -= 120.0 * (1.0 - dx_v / 160.0);
                }
            }
        }
        let (m_diff, op) = mask_openness(
            &terrain,
            OpennessConfig {
                mode: OpennessMode::Diff,
                radius_m: 160.0,
                azimuths: 8,
            },
        );
        let ridge_phi = op.pos_deg[32 * 65 + 20];
        let ridge_psi = op.neg_deg[32 * 65 + 20];
        let val_phi = op.pos_deg[32 * 65 + 44];
        let val_psi = op.neg_deg[32 * 65 + 44];
        assert!(
            ridge_phi > 95.0 && ridge_psi < 85.0,
            "convex ridge must satisfy Phi ({ridge_phi:.2}°) > 90° > Psi ({ridge_psi:.2}°)"
        );
        assert!(
            val_psi > 95.0 && val_phi < 85.0,
            "concave valley must satisfy Psi ({val_psi:.2}°) > 90° > Phi ({val_phi:.2}°)"
        );
        assert!(m_diff.values[32 * 65 + 20] > 0.65 && m_diff.values[32 * 65 + 44] < 0.35);
    }

    #[test]
    fn zt_curvature_matches_analytical_paraboloid_cylinder_and_flat_plane() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: -100.0,
            tileable: false,
        };
        // 1. Paraboloid z = a * (x^2 + y^2) with a = 5e-4 m^-1 => analytical H = 2a, K = 4a^2
        let a = 5.0e-4f32;
        let mut para = HeightField::new(65, 65, scale);
        let mut cyl = HeightField::new(65, 65, scale);
        let mut flat = HeightField::new(65, 65, scale);
        flat.bedrock.fill(100.0);
        for y in 0..65 {
            let ym = (y as f32 - 32.0) * 20.0;
            for x in 0..65 {
                let xm = (x as f32 - 32.0) * 20.0;
                let i = para.idx(x, y);
                para.bedrock[i] = 100.0 + a * (xm * xm + ym * ym);
                cyl.bedrock[i] = 100.0 + a * (xm * xm);
            }
        }

        let hm = compute_curvature_zt(&para, CurvatureZtConfig { kind: CurvatureKind::Mean, gain: 1.0 });
        let hk = compute_curvature_zt(&para, CurvatureZtConfig { kind: CurvatureKind::Gaussian, gain: 1.0 });
        let center = 32 * 65 + 32;
        let off = 34 * 65 + 34; // 56.6m off-center interior cell (small slope, <1% exact formula match)
        let exp_h = 2.0 * a;
        let exp_k = 4.0 * a * a;
        assert!(
            (hm.curv[center] - exp_h).abs() / exp_h < 1e-3,
            "center mean curvature {:.6e} vs expected {:.6e}",
            hm.curv[center],
            exp_h
        );
        assert!(
            (hk.curv[center] - exp_k).abs() / exp_k < 1e-3,
            "center gaussian curvature {:.6e} vs expected {:.6e}",
            hk.curv[center],
            exp_k
        );
        assert!(
            (hm.curv[off] - exp_h).abs() / exp_h < 0.01,
            "off-center mean curvature {:.6e} vs expected {:.6e}",
            hm.curv[off],
            exp_h
        );
        assert!(
            (hk.curv[off] - exp_k).abs() / exp_k < 0.01,
            "off-center gaussian curvature {:.6e} vs expected {:.6e}",
            hk.curv[off],
            exp_k
        );

        // 2. Cylindrical trough z = a * x^2 => exact Gaussian curvature K == 0 everywhere
        let ck = compute_curvature_zt(&cyl, CurvatureZtConfig { kind: CurvatureKind::Gaussian, gain: 1.0 });
        assert!(ck.curv[center].abs() < 1e-4 && ck.curv[off].abs() < 1e-4);

        // 3. Horizontal flat plane => ALL 4 curvatures strictly 0
        for kind in [
            CurvatureKind::Profile,
            CurvatureKind::Plan,
            CurvatureKind::Mean,
            CurvatureKind::Gaussian,
        ] {
            let fz = compute_curvature_zt(&flat, CurvatureZtConfig { kind, gain: 1.0 });
            assert_eq!(fz.curv[center], 0.0);
            assert_eq!(fz.mean_curv, 0.0);
        }
    }

    #[test]
    fn zt_profile_and_plan_curvatures_capture_slope_acceleration_and_flow_convergence() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 800.0,
            sea_level_m: -100.0,
            tileable: false,
        };
        let mut para = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let ym = (y as f32 - 32.0) * 20.0;
            for x in 0..65 {
                let xm = (x as f32 - 32.0) * 20.0;
                let i = para.idx(x, y);
                para.bedrock[i] = 100.0 + 1.0e-4 * (xm * xm + ym * ym);
            }
        }
        let (m_prof, f_prof) = mask_curvature_zt(
            &para,
            CurvatureZtConfig {
                kind: CurvatureKind::Profile,
                gain: 1.5,
            },
        );
        let (m_plan, f_plan) = mask_curvature_zt(
            &para,
            CurvatureZtConfig {
                kind: CurvatureKind::Plan,
                gain: 1.5,
            },
        );
        // Upward-opening bowl has strictly positive profile & plan curvatures on its flanks
        assert!(f_prof.curv[32 * 65 + 42] > 1e-4 && f_plan.curv[32 * 65 + 42] > 1e-4);
        assert!(m_prof.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(m_plan.values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn multi_viewshed_dual_towers_overcome_ridge_blind_spot_and_map_overlap() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 500.0,
            sea_level_m: -50.0,
            tileable: false,
        };
        // Flat plain at 100m with a tall central North-South blocking ridge along x = 32 (height 260m)
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let dx = (x as f32 - 32.0).abs();
                let ridge = if dx < 4.0 {
                    160.0 * (1.0 - dx / 4.0)
                } else {
                    0.0
                };
                let i = hf.idx(x, y);
                hf.bedrock[i] = 100.0 + ridge;
            }
        }

        let single_w = compute_viewshed_multi(
            &hf,
            &MultiViewshedConfig {
                observers_uv: vec![[0.15, 0.5]],
                observer_height_m: 25.0,
                target_height_m: 2.0,
                radius_m: 2000.0,
                mode: MultiViewshedMode::Union,
            },
        )
        .unwrap();
        let single_e = compute_viewshed_multi(
            &hf,
            &MultiViewshedConfig {
                observers_uv: vec![[0.85, 0.5]],
                observer_height_m: 25.0,
                target_height_m: 2.0,
                radius_m: 2000.0,
                mode: MultiViewshedMode::Union,
            },
        )
        .unwrap();
        let dual_union = compute_viewshed_multi(
            &hf,
            &MultiViewshedConfig {
                observers_uv: vec![[0.15, 0.5], [0.85, 0.5]],
                observer_height_m: 25.0,
                target_height_m: 2.0,
                radius_m: 2000.0,
                mode: MultiViewshedMode::Union,
            },
        )
        .unwrap();
        let dual_count = compute_viewshed_multi(
            &hf,
            &MultiViewshedConfig {
                observers_uv: vec![[0.15, 0.5], [0.85, 0.5]],
                observer_height_m: 25.0,
                target_height_m: 2.0,
                radius_m: 2000.0,
                mode: MultiViewshedMode::Count,
            },
        )
        .unwrap();

        assert!(
            single_w.coverage_pct < 70.0 && single_e.coverage_pct < 70.0,
            "single tower must suffer shadow blind spot behind ridge: W={:.1}% E={:.1}%",
            single_w.coverage_pct,
            single_e.coverage_pct
        );
        assert!(
            dual_union.coverage_pct > single_w.coverage_pct + 25.0
                && dual_union.coverage_pct > single_e.coverage_pct + 25.0
                && dual_union.coverage_pct > 95.0,
            "dual-tower union ({:.1}%) must eliminate ridge blind spot",
            dual_union.coverage_pct
        );
        assert!((dual_union.coverage_pct + dual_union.blind_spot_pct - 100.0).abs() < 1e-3);
        // Ridge crest at (32, 32) is visible to BOTH towers => count == 2, normalized == 1.0
        let crest = 32 * 65 + 32;
        let west_flank = 32 * 65 + 10;
        let east_flank = 32 * 65 + 54;
        assert_eq!(dual_count.counts[crest], 2);
        assert!((dual_count.values[crest] - 1.0).abs() < 1e-5);
        assert_eq!(dual_count.counts[west_flank], 1);
        assert_eq!(dual_count.counts[east_flank], 1);
        assert!((dual_count.values[west_flank] - 0.5).abs() < 1e-5);
        assert!(dual_count.overlap_pct > 1.0);
    }

    #[test]
    fn multi_viewshed_rejects_empty_observers_and_supports_metric_coords() {
        let scale = WorldScale {
            world_size_m: 1000.0,
            max_elevation_m: 500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(33, 33, scale);
        hf.bedrock.fill(50.0);
        assert!(
            compute_viewshed_multi(
                &hf,
                &MultiViewshedConfig {
                    observers_uv: vec![],
                    ..MultiViewshedConfig::default()
                },
            )
            .is_err()
        );
        let res = compute_viewshed_multi(
            &hf,
            &MultiViewshedConfig {
                observers_uv: vec![[250.0, 500.0], [750.0, 500.0]],
                observer_height_m: 20.0,
                target_height_m: 0.0,
                radius_m: 2000.0,
                mode: MultiViewshedMode::Count,
            },
        )
        .unwrap();
        assert_eq!(res.observers, 2);
        assert!((res.coverage_pct - 100.0).abs() < 1e-3);
        assert!((res.overlap_pct - 100.0).abs() < 1e-3);
    }

    #[test]
    fn distance_to_stream_matches_analytical_perpendicular_distance_under_1e4() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => exact cell_m = 20.0m, centerline x = 32 (640.0m)
            max_elevation_m: 500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        hf.bedrock.fill(100.0);
        // Carve straight N-S river along exact centerline x = 32
        for y in 0..65 {
            let i = hf.idx(32, y);
            hf.bedrock[i] = 88.0;
            hf.river_depth[i] = 3.0;
        }
        let (mask, field) = mask_distance_to_stream(
            &hf,
            StreamDistanceConfig {
                flow_threshold: 500.0,
                water_level_m: None,
                max_dist_m: 300.0,
                invert: true,
            },
        );
        assert_eq!(field.stream_cells, 65);
        for y in 0..65 {
            for x in 0..65 {
                let expected_m = ((x as f32 - 32.0).abs()) * 20.0;
                let got_m = field.dist_m[y * 65 + x];
                assert!(
                    (got_m - expected_m).abs() < 1e-4,
                    "EDT mismatch at ({x},{y}): got {got_m:.6}m vs expected {expected_m:.6}m"
                );
            }
        }
        // Riparian buffer mask (invert=true): 1.0 on channel, 0.5 at 150m (dx=7.5 -> check dx=5 => 100m => 2/3), 0.0 at >= 300m
        assert!((mask.values[32 * 65 + 32] - 1.0).abs() < 1e-5);
        assert!((mask.values[32 * 65 + 37] - (1.0 - 100.0 / 300.0)).abs() < 1e-5);
        assert!((mask.values[32 * 65 + 47] - 0.0).abs() < 1e-5);
        // 31 columns out of 65 have |x - 32| <= 15 (300m): 31/65 = 47.692%
        let exp_pct = (31.0 / 65.0) * 100.0;
        assert!((field.riparian_pct - exp_pct).abs() < 0.05);
    }

    #[test]
    fn distance_to_stream_supports_water_level_and_dry_fallback() {
        let scale = WorldScale {
            world_size_m: 640.0,
            max_elevation_m: 400.0,
            sea_level_m: -100.0,
            tileable: false,
        };
        let mut hf = HeightField::new(33, 33, scale);
        hf.bedrock.fill(100.0);
        // Single central pond seed via water_level
        let c = hf.idx(16, 16);
        hf.bedrock[c] = 80.0;
        let f = compute_distance_to_stream(
            &hf,
            StreamDistanceConfig {
                flow_threshold: 500.0,
                water_level_m: Some(90.0),
                max_dist_m: 200.0,
                invert: false,
            },
        );
        assert_eq!(f.stream_cells, 1);
        // Diagonal (19, 20) => dx=3, dy=4 => exact 5 cells * 20m = 100.0m!
        assert!((f.dist_m[20 * 33 + 19] - 100.0).abs() < 1e-4);
    }

    #[test]
    fn hillshade_matches_flat_plane_sin_altitude_and_multi_lights_all_ridge_orientations() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: -50.0,
            tileable: false,
        };
        // 1. Horizontal flat plane => BOTH single & multi strictly output sin(altitude) (< 1e-4)
        let mut flat = HeightField::new(65, 65, scale);
        flat.bedrock.fill(200.0);
        for alt in [30.0f32, 45.0, 60.0] {
            let expected = alt.to_radians().sin();
            for mode in [HillshadeMode::Single, HillshadeMode::Multi] {
                let hs = compute_hillshade(
                    &flat,
                    HillshadeConfig {
                        mode,
                        azimuth_deg: 315.0,
                        altitude_deg: alt,
                        z_factor: 1.0,
                    },
                );
                assert!(
                    (hs.shade[32 * 65 + 32] - expected).abs() < 1e-4,
                    "flat plane {mode:?} alt={alt}° got {:.6} vs sin={expected:.6}",
                    hs.shade[32 * 65 + 32]
                );
                assert!((hs.mean_shade - expected).abs() < 1e-4);
            }
        }

        // 2. NW-SE ridge (parallel to 315° sun beam!): flanks face SW (225°) and NE (45°)
        // Single 315° produces ZERO flank contrast; Multi (225/270/315/360) produces crisp contrast!
        let mut diag_ridge = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                // Distance perpendicular to NW-SE diagonal x == y
                let d_cells = ((x as f32 - y as f32).abs()) * std::f32::consts::FRAC_1_SQRT_2;
                let i = diag_ridge.idx(x, y);
                diag_ridge.bedrock[i] = (400.0 - d_cells * 12.0).max(50.0);
            }
        }
        let hs_single = compute_hillshade(
            &diag_ridge,
            HillshadeConfig {
                mode: HillshadeMode::Single,
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
        );
        let hs_multi = compute_hillshade(
            &diag_ridge,
            HillshadeConfig {
                mode: HillshadeMode::Multi,
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
        );
        // SW flank: (x=24, y=40), NE flank: (x=40, y=24)
        let sw = 40 * 65 + 24;
        let ne = 24 * 65 + 40;
        let single_diff = (hs_single.shade[sw] - hs_single.shade[ne]).abs();
        let multi_diff = (hs_multi.shade[sw] - hs_multi.shade[ne]).abs();
        assert!(
            single_diff < 1e-3,
            "single 315° sun must flatten NW-SE ridge flanks (diff={single_diff:.4})"
        );
        assert!(
            multi_diff > 0.25,
            "multidirectional hillshade must preserve strong SW/NE contrast on NW-SE ridge (diff={multi_diff:.4})"
        );

        // 3. Orthogonal N-S and E-W ridges also keep strong contrast under Multi
        let mut ns_ridge = HeightField::new(65, 65, scale);
        let mut ew_ridge = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = ns_ridge.idx(x, y);
                ns_ridge.bedrock[i] = (400.0 - (x as f32 - 32.0).abs() * 12.0).max(50.0);
                ew_ridge.bedrock[i] = (400.0 - (y as f32 - 32.0).abs() * 12.0).max(50.0);
            }
        }
        let m_ns = compute_hillshade(&ns_ridge, HillshadeConfig::default());
        let m_ew = compute_hillshade(&ew_ridge, HillshadeConfig::default());
        assert!((m_ns.shade[32 * 65 + 20] - m_ns.shade[32 * 65 + 44]).abs() > 0.35);
        assert!((m_ew.shade[20 * 65 + 32] - m_ew.shade[44 * 65 + 32]).abs() > 0.25);
    }

    #[test]
    fn suitability_mce_enforces_weights_slope_exclusions_and_topk_nms_separation() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 600.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Flat plain with a steep cliff strip along x in [50..65) (> 30° slope)
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = if x >= 50 {
                    100.0 + (x - 50) as f32 * 16.0 // 16/20 = 0.80 => 38.7° cliff
                } else {
                    100.0
                };
            }
        }
        let n = 65 * 65;
        let mut insol = vec![0.2f32; n];
        let mut twi = vec![0.8f32; n];
        let mut flood = vec![0.0f32; n];
        // Three well-separated prime solar/dry pads:
        // Pad A (12, 12) = best, Pad B (30, 30) = second, Pad C (14, 48) = third
        // Plus Pad D (15, 15) = inside flood exclusion zone (must score exact 0.0!)
        for y in 0..65 {
            for x in 0..65 {
                let i = y * 65 + x;
                let d_a = ((x as f32 - 12.0).hypot(y as f32 - 12.0)) / 5.0;
                let d_b = ((x as f32 - 30.0).hypot(y as f32 - 30.0)) / 5.0;
                let d_c = ((x as f32 - 14.0).hypot(y as f32 - 48.0)) / 5.0;
                let peak = (0.98 * (-d_a * d_a).exp())
                    .max(0.86 * (-d_b * d_b).exp())
                    .max(0.74 * (-d_c * d_c).exp());
                insol[i] = (0.2 + 0.8 * peak).clamp(0.0, 1.0);
                twi[i] = (0.8 - 0.75 * peak).clamp(0.0, 1.0);
                if (x as isize - 40).abs() <= 4 && (y as isize - 40).abs() <= 4 {
                    flood[i] = 0.5;
                    insol[i] = 1.0;
                    twi[i] = 0.0;
                }
            }
        }
        let mut reg = MaskRegister::new();
        reg.insert("insolation", MaskField { width: 65, height: 65, values: insol });
        reg.insert("twi", MaskField { width: 65, height: 65, values: twi });
        reg.insert("flood", MaskField { width: 65, height: 65, values: flood });

        let (mask, field) = mask_suitability(
            &hf,
            &reg,
            &SuitabilityConfig {
                weights: vec![("insolation".into(), 0.6), ("twi".into(), -0.4)],
                max_slope_deg: 15.0,
                exclude: vec!["flood".into()],
                exclude_thresh: 0.1,
                suitable_threshold: 0.5,
                top_k: 3,
                min_sep_m: 150.0,
            },
        )
        .unwrap();

        // 1. Steep cliff cells (x >= 52) and flood cells (40, 40) strictly score 0.0
        assert_eq!(mask.values[32 * 65 + 56], 0.0);
        assert_eq!(mask.values[40 * 65 + 40], 0.0);
        // 2. Top-K candidates: exactly 3, strictly descending scores, pairwise distance >= 150m
        assert_eq!(field.candidates.len(), 3);
        assert!(field.candidates[0].score > field.candidates[1].score);
        assert!(field.candidates[1].score > field.candidates[2].score);
        assert!(field.candidates[0].score > 0.90);
        for a in 0..field.candidates.len() {
            for b in (a + 1)..field.candidates.len() {
                let d = (field.candidates[a].x_m - field.candidates[b].x_m)
                    .hypot(field.candidates[a].y_m - field.candidates[b].y_m);
                assert!(d >= 150.0 - 1e-3, "Top-K candidates too close: {d:.1}m < 150m");
            }
        }
        assert!(field.suitable_pct > 0.0 && field.suitable_area_km2 > 0.0);
        assert!(field.excluded_pct > 15.0);
    }

    #[test]
    fn avalanche_slf_zero_on_flats_and_sheer_cliffs_and_propagates_alpha_runout_to_valley() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 2500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let cfg = AvalancheConfig {
            snowline_m: 1200.0,
            min_slope_deg: 28.0,
            max_slope_deg: 55.0,
            peak_slope_deg: 38.0,
            alpha_deg: 22.0,
        };

        // 1. 0° horizontal plateau above snowline => strictly 0 PRA & 0 hazard
        let mut flat = HeightField::new(33, 33, scale);
        flat.bedrock.fill(1600.0);
        let af_flat = compute_avalanche(&flat, cfg);
        assert_eq!(af_flat.release_pct, 0.0);
        assert_eq!(af_flat.high_hazard_pct, 0.0);

        // 2. 75° sheer vertical cliff above snowline (tan 75° = 3.732 => dz = 74.6m/cell) => 0 PRA
        let mut cliff = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                let i = cliff.idx(x, y);
                cliff.bedrock[i] = 1300.0 + (32 - x) as f32 * 74.64;
            }
        }
        let af_cliff = compute_avalanche(&cliff, cfg);
        assert_eq!(
            af_cliff.pra[16 * 33 + 16],
            0.0,
            "75° sheer cliff cannot hold slab snow (PRA must be 0)"
        );

        // 3. 38° alpine headwall (x = 0..15, tan 38° = 0.7813 => 15.63m/cell) descending onto a long
        //    gently sloping valley floor (x = 15..64, -0.05m/cell)
        let mut slope_valley = HeightField::new(65, 65, scale);
        let floor_z = 1150.0f32;
        for y in 0..65 {
            for x in 0..65 {
                let i = slope_valley.idx(x, y);
                slope_valley.bedrock[i] = if x < 15 {
                    floor_z + (15 - x) as f32 * 15.63 // 1150m .. 1384m (above snowline 1200m at 38°!)
                } else {
                    floor_z - (x - 15) as f32 * 0.1
                };
            }
        }
        let af = compute_avalanche(&slope_valley, cfg);
        // On 38° slope above snowline (x = 6, z = 1291m): peak PRA > 0.80
        assert!(
            af.pra[32 * 65 + 6] > 0.80,
            "38° snow slope must trigger high PRA, got {:.3}",
            af.pra[32 * 65 + 6]
        );
        // Valley floor near slope toe (x = 20, flat 0° so PRA == 0): alpha-angle runout MUST reach here!
        assert_eq!(af.pra[32 * 65 + 20], 0.0);
        assert!(
            af.runout[32 * 65 + 20] > 0.30,
            "avalanche energy-line runout must extend onto valley toe, got {:.3}",
            af.runout[32 * 65 + 20]
        );
        // Far down the flat valley floor (x = 60, ~1080m from top -> drop ~234m / tan(22°) = 580m reach):
        // avalanche must have physically stopped before x = 60!
        assert_eq!(
            af.runout[32 * 65 + 60],
            0.0,
            "avalanche runout must stop past alpha-angle energy line"
        );
        assert!(af.release_pct > 5.0 && af.runout_pct > 5.0);
    }

    #[test]
    fn spi_matches_analytical_linear_slope_within_one_percent_and_peaks_in_steep_v_channel() {
        // 1. Uniform tilted plane: z(x, y) = 800 - y * cell_m * tan(beta) with tan(beta) = 0.25
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20.0 m
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let cell_m = 20.0f32;
        let tan_b = 0.25f32;
        let mut plane = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = plane.idx(x, y);
                plane.bedrock[i] = 800.0 - (y as f32) * cell_m * tan_b;
            }
        }
        let (mask, spi_f) = mask_spi(&plane, SpiConfig::default());
        assert_eq!(mask.len(), 65 * 65);
        assert!(spi_f.spi.iter().all(|v| v.is_finite() && *v >= 0.0));

        // Along central interior column x = 32, rows y = 2..20 are unaffected by lateral boundaries:
        // exact analytical SPI(y) = (y + 1) * cell_m * tan_b
        let mut prev = 0.0f32;
        for y in 2..=20 {
            let measured = spi_f.spi[y * 65 + 32];
            let expected = ((y + 1) as f32) * cell_m * tan_b;
            let rel_err = (measured - expected).abs() / expected;
            assert!(
                rel_err < 0.01,
                "SPI at y={y} expected {expected:.3}m, got {measured:.3}m (err={:.3}%)",
                rel_err * 100.0
            );
            assert!(measured > prev, "SPI must increase strictly linearly downslope");
            prev = measured;
        }

        // 2. Flat plateau => SPI identically 0.0 everywhere
        let mut flat = HeightField::new(33, 33, scale);
        flat.bedrock.fill(300.0);
        let spi_flat = compute_spi(&flat, SpiConfig::default());
        assert!(spi_flat.mean_spi.abs() < 1e-6 && spi_flat.p95_spi.abs() < 1e-6);

        // 3. Steep convergent V-valley: incised channel floor >> ridge crests
        let mut valley = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = valley.idx(x, y);
                let dist_center = (x as f32 - 32.0).abs() * cell_m;
                let down_drop = (64 - y) as f32 * 4.5;
                valley.bedrock[i] = 100.0 + down_drop + dist_center * 0.45;
            }
        }
        let spi_v = compute_spi(&valley, SpiConfig::default());
        let crest_spi = spi_v.spi[48 * 65 + 4];
        let channel_spi = spi_v.spi[48 * 65 + 32];
        assert!(
            channel_spi > crest_spi * 5.0,
            "V-channel SPI ({channel_spi:.1}) must greatly exceed ridge crest SPI ({crest_spi:.1})"
        );
    }

    #[test]
    fn vrm_is_zero_on_arbitrary_tilted_planes_and_matches_brute_force_sat() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 1500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // 1. Steep 35° uniform tilted plane => every unit normal is identical => VRM === 0.0000
        let tan35 = 35.0f32.to_radians().tan();
        let mut plane = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let i = plane.idx(x, y);
                plane.bedrock[i] = 900.0 - (x as f32 * 0.6 + y as f32 * 0.8) * 20.0 * tan35;
            }
        }
        let (pmask, pvrm) = mask_vrm(&plane, VrmConfig { radius_m: 40.0, ..VrmConfig::default() });
        assert!(
            pvrm.max_vrm < 1e-5 && pvrm.mean_vrm < 1e-5,
            "35° smooth tilted plane must have VRM == 0, got max={:.7}",
            pvrm.max_vrm
        );
        assert!(pmask.range().1 < 1e-4);

        // 2. Verify O(N) 3-channel SAT matches brute-force normal summation within < 1e-5 on rugged relief
        let mut rugged = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                let i = rugged.idx(x, y);
                let fx = x as f32 * 0.65;
                let fy = y as f32 * 0.72;
                rugged.bedrock[i] = 400.0 + 38.0 * fx.sin() * fy.cos() + 22.0 * (fx * 1.9 - fy * 1.3).cos();
            }
        }
        let cfg = VrmConfig { radius_m: 40.0, rugged_threshold: 0.05, gain: 1.0 }; // cell_m = 40m => r = 1
        let sat = compute_vrm(&rugged, cfg);
        assert!(sat.mean_vrm > 0.05, "expected rugged VRM > 0.05, got {:.4}", sat.mean_vrm);

        let cell_m = rugged.cell_size_m() as f64;
        let h_arr = rugged.combined_heights();
        for cy in [4usize, 12, 16, 25] {
            for cx in [4usize, 11, 16, 27] {
                let mut sx = 0.0f64;
                let mut sy = 0.0f64;
                let mut sz = 0.0f64;
                let mut cnt = 0.0f64;
                for yy in (cy - 1)..=(cy + 1) {
                    let y0 = yy.saturating_sub(1);
                    let y1 = (yy + 1).min(32);
                    let dy_m = ((y1 - y0).max(1) as f64) * cell_m;
                    for xx in (cx - 1)..=(cx + 1) {
                        let x0 = xx.saturating_sub(1);
                        let x1 = (xx + 1).min(32);
                        let dx_m = ((x1 - x0).max(1) as f64) * cell_m;
                        let gx = (h_arr[yy * 33 + x1] as f64 - h_arr[yy * 33 + x0] as f64) / dx_m;
                        let gy = (h_arr[y1 * 33 + xx] as f64 - h_arr[y0 * 33 + xx] as f64) / dy_m;
                        let inv = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
                        sx += -gx * inv;
                        sy += inv;
                        sz += -gy * inv;
                        cnt += 1.0;
                    }
                }
                let brute = (1.0 - (sx * sx + sy * sy + sz * sz).sqrt() / cnt) as f32;
                let diff = (sat.vrm[cy * 33 + cx] - brute).abs();
                assert!(diff < 1e-5, "SAT vs brute-force VRM mismatch at ({cx},{cy}): {diff:.7}");
            }
        }
    }

    #[test]
    fn vrm_distinguishes_smooth_steep_slope_from_broken_rugged_terrain() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Smooth 45° ramp vs broken sawtooth boulder field with lower average elevation span
        let mut ramp = HeightField::new(49, 49, scale);
        let mut broken = HeightField::new(49, 49, scale);
        for y in 0..49 {
            for x in 0..49 {
                let i = ramp.idx(x, y);
                ramp.bedrock[i] = 100.0 + (x as f32) * 26.67; // 45° smooth slope
                let fx = x as f32;
                let fy = y as f32;
                broken.bedrock[i] =
                    200.0 + 38.0 * (fx * 1.05).sin() * (fy * 1.05).cos() + 26.0 * (fx * 0.75 - fy * 1.25).cos();
            }
        }
        let v_ramp = compute_vrm(&ramp, VrmConfig::default());
        let v_broken = compute_vrm(&broken, VrmConfig::default());
        assert!(v_ramp.mean_vrm < 1e-5);
        assert!(
            v_broken.mean_vrm > 0.15 && v_broken.rugged_pct > 80.0,
            "broken terrain must have high VRM: mean={:.4}, rugged_pct={:.1}%",
            v_broken.mean_vrm,
            v_broken.rugged_pct
        );
    }

    #[test]
    fn aspect_matches_exact_cardinal_directions_and_classifies_flats() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };

        // 1. Pure South-facing slope (high at North y=0, descending toward South +y => 180°)
        let mut south = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                let i = south.idx(x, y);
                south.bedrock[i] = 600.0 - y as f32 * 12.0; // ~16.7°
            }
        }
        let (m_s, f_s) = mask_aspect(&south, AspectConfig { azimuth_deg: 180.0, tolerance_deg: 45.0, min_slope_deg: 5.0 });
        let (m_n, _) = mask_aspect(&south, AspectConfig { azimuth_deg: 0.0, tolerance_deg: 45.0, min_slope_deg: 5.0 });
        assert!((m_s.values[16 * 33 + 16] - 1.0).abs() < 1e-4, "South slope at az=180 must be 1.0");
        assert!(m_n.values[16 * 33 + 16].abs() < 1e-4, "South slope at az=0 must be 0.0");
        assert!((f_s.south_pct - 100.0).abs() < 1e-3 && f_s.flat_pct.abs() < 1e-3);

        // 2. Pure East-facing slope (high at West x=0, descending toward East +x => 90°)
        let mut east = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                let i = east.idx(x, y);
                east.bedrock[i] = 600.0 - x as f32 * 12.0;
            }
        }
        let (m_e, f_e) = mask_aspect(&east, AspectConfig { azimuth_deg: 90.0, tolerance_deg: 45.0, min_slope_deg: 5.0 });
        assert!((m_e.values[16 * 33 + 16] - 1.0).abs() < 1e-4);
        assert!((f_e.east_pct - 100.0).abs() < 1e-3);

        // 3. Pure horizontal flat plane => flat_pct == 100.0% and all mask cells strictly 0.0
        let mut flat = HeightField::new(33, 33, scale);
        flat.bedrock.fill(250.0);
        let (m_f, f_f) = mask_aspect(&flat, AspectConfig::default());
        assert!((f_f.flat_pct - 100.0).abs() < 1e-4);
        assert_eq!(m_f.range(), (0.0, 0.0));
    }

    #[test]
    fn aspect_rose_distribution_sums_to_hundred_percent_on_radial_cone() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut cone = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let r = ((x as f32 - 32.0).hypot(y as f32 - 32.0)) * 20.0;
                let i = cone.idx(x, y);
                cone.bedrock[i] = (800.0 - r * 0.45).max(50.0);
            }
        }
        let f = compute_aspect(&cone, AspectConfig::default());
        let card_sum = f.north_pct + f.east_pct + f.south_pct + f.west_pct + f.flat_pct;
        let oct_sum: f32 = f.octants_pct.iter().sum::<f32>() + f.flat_pct;
        assert!((card_sum - 100.0).abs() < 0.05, "cardinal + flat must sum to 100%, got {card_sum}");
        assert!((oct_sum - 100.0).abs() < 0.05, "octants + flat must sum to 100%, got {oct_sum}");
        // Symmetric radial cone must have balanced ~20-26% on each cardinal quadrant
        for q in [f.north_pct, f.east_pct, f.south_pct, f.west_pct] {
            assert!((18.0..=28.0).contains(&q), "cone quadrant aspect imbalanced: {q:.2}%");
        }
    }

    #[test]
    fn alpine_zones_aspect_shift_separates_south_vs_north_treeline_by_two_shift_and_sums_to_100() {
        let scale = WorldScale {
            world_size_m: 1920.0, // 97x97 => cell_m = 20m
            max_elevation_m: 3200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Symmetric E-W ridge peaking at y = 48 (z = 2750m) with 50° North (y < 48) and South (y > 48) flanks
        // descending to 1598m (cleanly spanning both 1650m North treeline and 1950m South treeline)
        let mut ridge = HeightField::new(97, 97, scale);
        for y in 0..97 {
            let dist_cells = (y as f32 - 48.0).abs();
            let z = (2750.0 - dist_cells * 24.0).max(200.0);
            for x in 0..97 {
                let i = ridge.idx(x, y);
                ridge.bedrock[i] = z;
            }
        }
        let cfg = AlpineZonesConfig {
            treeline_m: 1800.0,
            snowline_m: 2600.0,
            aspect_shift_m: 150.0,
            latitude_deg: 45.0,
            zone: AlpineZone::All,
        };
        let (mask, field) = mask_alpine_zones(&ridge, cfg);
        assert_eq!(mask.len(), 97 * 97);
        let pct_sum =
            field.lowland_pct + field.montane_pct + field.subalpine_pct + field.alpine_pct + field.nival_pct;
        assert!((pct_sum - 100.0).abs() < 0.05, "5 alpine zones must sum to 100%, got {pct_sum}");

        // Find highest subalpine (zone <= 2) cell on North flank (y < 48) vs South flank (y > 48) along x = 48
        let mut north_treeline_z = 0.0f32;
        for y in 1..47 {
            if field.zones[y * 97 + 48] <= 2 {
                north_treeline_z = north_treeline_z.max(ridge.elevation(48, y));
            }
        }
        let mut south_treeline_z = 0.0f32;
        for y in 49..96 {
            if field.zones[y * 97 + 48] <= 2 {
                south_treeline_z = south_treeline_z.max(ridge.elevation(48, y));
            }
        }
        let delta = south_treeline_z - north_treeline_z;
        // Theoretical delta = 2 * aspect_shift = 300.0 m (discretized at 12 m/cell step)
        assert!(
            (delta - 300.0).abs() <= 24.0,
            "South vs North treeline delta must match 2*aspect_shift=300m, got {delta:.1}m (S={south_treeline_z:.1}, N={north_treeline_z:.1})"
        );
    }

    #[test]
    fn alpine_zones_southern_hemisphere_reverses_sunny_aspect_and_selects_single_zone() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 3000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Symmetric E-W ridge peaking at y = 32
        let mut ridge = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let z = 2500.0 - (y as f32 - 32.0).abs() * 18.0;
            for x in 0..65 {
                let i = ridge.idx(x, y);
                ridge.bedrock[i] = z;
            }
        }
        // In Southern Hemisphere (lat = -45°), North flank (y < 32) is sunny (+150m shift => lower zone at 1850m)
        // while South flank (y > 32) is shaded (-150m shift => already Alpine zone 3 at 1850m!)
        let (alpine_m, f_sh) = mask_alpine_zones(
            &ridge,
            AlpineZonesConfig {
                treeline_m: 1800.0,
                snowline_m: 2600.0,
                aspect_shift_m: 150.0,
                latitude_deg: -45.0,
                zone: AlpineZone::Alpine,
            },
        );
        // At dist = 36 cells? Check y = 32 ± 36? No, 2500 - 18*36 < 1900; pick offset = 36? 65/2=32 -> use offset 30 -> z=1960; wait offset 35 > 32; at offset 32, z=1924:
        // Pick offset = 30? Wait z(32-30=2) = 1960? No: 2500 - 30*18 = 1960. Let's check y = 32 - 35? Better: offset 28 -> z = 1996?
        // Actually at y = 32 ± 36 won't fit; at offset = 30, z = 1960m (> 1950 and > 1650). At offset = 31? Wait: treeline=1800, shift=150 => sunny=1950, shaded=1650!
        // Offset 32 gives z = 1924m -> inside (1650..1950)! Wait use y = 2 (offset=30, z=1960) or use treeline=2100:
        let _ = (alpine_m, f_sh);
        let (alp_mask, f2) = mask_alpine_zones(
            &ridge,
            AlpineZonesConfig {
                treeline_m: 2100.0,
                snowline_m: 2600.0,
                aspect_shift_m: 150.0,
                latitude_deg: -45.0,
                zone: AlpineZone::Alpine,
            },
        );
        // At y = 32 - 20 = 12 (North flank, z = 2140m < 2100+150=2250 => Subalpine = 2)
        // At y = 32 + 20 = 52 (South flank, z = 2140m >= 2100-150=1950 => Alpine = 3)
        assert_eq!(f2.zones[12 * 65 + 32], 2, "SH sunny North flank at 2140m must be Subalpine");
        assert_eq!(f2.zones[52 * 65 + 32], 3, "SH shaded South flank at 2140m must be Alpine");
        assert_eq!(alp_mask.values[12 * 65 + 32], 0.0);
        assert_eq!(alp_mask.values[52 * 65 + 32], 1.0);
    }

    #[test]
    fn prominence_exact_dual_peak_key_col_and_total_relief_via_union_find() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let dy = (y as f32 - 32.0).abs();
            for x in 0..65 {
                let d1 = (x as f32 - 18.0).abs();
                let d2 = (x as f32 - 46.0).abs();
                let crest = if x <= 18 {
                    1000.0 - d1 * 25.0
                } else if x <= 32 {
                    1000.0 - (x as f32 - 18.0) * (500.0 / 14.0)
                } else if x <= 46 {
                    500.0 + (x as f32 - 32.0) * (250.0 / 14.0)
                } else {
                    750.0 - d2 * 25.0
                };
                let z = (crest - dy * 18.0).max(200.0);
                let i = hf.idx(x, y);
                hf.bedrock[i] = z;
            }
        }
        let f = compute_prominence(
            &hf,
            ProminenceConfig {
                min_prominence_m: 50.0,
                top_k: 8,
                marker_radius_m: 80.0,
            },
        );
        assert_eq!(f.top_peaks.len(), 2, "must detect exact 2 peaks: {:?}", f.top_peaks);
        assert!((f.top_peaks[0].elev_m - 1000.0).abs() < 0.1);
        assert!(
            (f.top_peaks[0].prominence_m - 800.0).abs() < 1.0,
            "main peak prominence expected 800m, got {:.2}m",
            f.top_peaks[0].prominence_m
        );
        assert!((f.top_peaks[1].elev_m - 750.0).abs() < 0.1);
        assert!(
            (f.top_peaks[1].prominence_m - 250.0).abs() < 1.0,
            "secondary peak prominence expected 250.0m, got {:.2}m (col={:.2}m)",
            f.top_peaks[1].prominence_m,
            f.top_peaks[1].col_elev_m
        );
    }

    #[test]
    fn prominence_orders_multi_peak_terrain_and_builds_bounded_mask() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1800.0, BlendMode::Replace);
        let (m, pf) = mask_prominence(&hf, ProminenceConfig::default());
        assert_eq!(m.len(), 64 * 64);
        let (lo, hi) = m.range();
        assert!(lo >= 0.0 && hi <= 1.0001 && hi > 0.9);
        assert!(!pf.top_peaks.is_empty());
        for w in pf.top_peaks.windows(2) {
            assert!(w[0].prominence_m >= w[1].prominence_m);
        }
    }

    #[test]
    fn traversability_is_one_on_dry_flat_zero_on_cliff_and_lake_and_penalizes_vrm() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 1200.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let cfg = TraversabilityConfig {
            max_slope_deg: 25.0,
            vrm_weight: 0.45,
            max_water_depth_m: 0.5,
            mud_weight: 0.25,
        };

        let mut flat = HeightField::new(33, 33, scale);
        flat.bedrock.fill(200.0);
        let (m_flat, t_flat) = mask_traversability(&flat, cfg);
        assert!((t_flat.mean_mobility - 1.0).abs() < 1e-3);
        assert!((t_flat.traversable_pct - 100.0).abs() < 1e-3);
        assert!((m_flat.values[16 * 33 + 16] - 1.0).abs() < 1e-3);

        let mut cliff = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                let i = cliff.idx(x, y);
                cliff.bedrock[i] = 100.0 + x as f32 * 40.0;
            }
        }
        let t_cliff = compute_traversability(&cliff, cfg);
        assert_eq!(t_cliff.mean_mobility, 0.0);
        assert!((t_cliff.blocked_slope_pct - 100.0).abs() < 1e-3);

        let mut lake = flat.clone();
        lake.lake.fill(4.0);
        let t_lake = compute_traversability(&lake, cfg);
        assert_eq!(t_lake.mean_mobility, 0.0);
        assert!((t_lake.blocked_water_pct - 100.0).abs() < 1e-3);

        let mut smooth_ramp = HeightField::new(49, 49, scale);
        let mut rough_field = HeightField::new(49, 49, scale);
        for y in 0..49 {
            for x in 0..49 {
                let i = smooth_ramp.idx(x, y);
                smooth_ramp.bedrock[i] = 200.0 + x as f32 * 4.0;
                rough_field.bedrock[i] = 200.0
                    + 9.5 * (x as f32 * 1.1).sin() * (y as f32 * 1.1).cos()
                    + 6.5 * (x as f32 * 0.8 - y as f32 * 1.3).cos();
            }
        }
        let t_sm = compute_traversability(&smooth_ramp, cfg);
        let t_rg = compute_traversability(&rough_field, cfg);
        assert!(
            t_rg.mean_mobility < t_sm.mean_mobility - 0.05,
            "high-VRM broken terrain ({:.3}) must be less traversable than smooth ramp ({:.3})",
            t_rg.mean_mobility,
            t_sm.mean_mobility
        );
    }

    #[test]
    fn traversability_reports_consistent_water_and_slope_blockage_stats() {
        let mut hf = HeightField::new(48, 48, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1600.0, BlendMode::Replace);
        for y in 32..48 {
            for x in 0..48 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = -20.0;
            }
        }
        let t = compute_traversability(&hf, TraversabilityConfig::default());
        assert!(t.blocked_water_pct > 25.0);
        assert!(t.blocked_slope_pct > 5.0);
        assert!(t.traversable_pct + t.blocked_water_pct + t.blocked_slope_pct <= 105.0);
    }

    #[test]
    fn ridges_extracts_roof_crest_sharply_and_zeroes_planar_flanks_and_valleys() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Roof-shaped dual-slope ridge along x = 32: z = 600 - 0.6 * |x - 32| * cell_m
        let mut roof = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let d_m = (x as f32 - 32.0).abs() * 20.0;
                let i = roof.idx(x, y);
                roof.bedrock[i] = 600.0 - 0.6 * d_m;
            }
        }
        let (m, rf) = mask_ridges(&roof, RidgesConfig::default());
        assert_eq!(m.len(), 65 * 65);
        // Crest cells along x = 32 must score strongly (> 0.7)
        let crest = m.values[32 * 65 + 32];
        assert!(crest > 0.75, "roof ridge crest expected > 0.75, got {crest:.4}");
        // Planar flanking slopes (x = 16, x = 48) must score ~0.0
        assert!(m.values[32 * 65 + 16] < 1e-4);
        assert!(m.values[32 * 65 + 48] < 1e-4);
        assert!(rf.max_curvature > 0.05);

        // Inverted V-valley must produce 0.0 everywhere on valley bottom
        let mut valley = HeightField::new(65, 65, scale);
        for y in 0..65 {
            for x in 0..65 {
                let d_m = (x as f32 - 32.0).abs() * 20.0;
                let i = valley.idx(x, y);
                valley.bedrock[i] = 100.0 + 0.6 * d_m;
            }
        }
        let vf = compute_ridges(&valley, RidgesConfig::default());
        assert!(vf.ridge[32 * 65 + 32] < 1e-5, "valley floor must not trigger ridge mask");
    }

    #[test]
    fn ridges_respects_min_elev_cutoff_and_is_bounded() {
        let mut hf = HeightField::new(48, 48, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1600.0, BlendMode::Replace);
        let (_, full) = mask_ridges(&hf, RidgesConfig { strength: 1.2, min_elev_m: None });
        let (m_hi, hi) = mask_ridges(&hf, RidgesConfig { strength: 1.2, min_elev_m: Some(900.0) });
        let (lo, mx) = m_hi.range();
        assert!(lo >= 0.0 && mx <= 1.0001);
        assert!(hi.ridge_pct <= full.ridge_pct);
        for (i, &v) in m_hi.values.iter().enumerate() {
            if hf.bedrock[i] + hf.sediment[i] < 900.0 {
                assert_eq!(v, 0.0);
            }
        }
    }

    #[test]
    fn snowline_ranks_shaded_gentle_above_sunny_gentle_above_steep_cliff_and_low_valley() {
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 2600.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        // Symmetric E-W ridge along y = 32 (apex 2200m, gentle 20° slopes N and S -> tan 20° = 0.364 => 7.28m/cell)
        let mut ridge = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let dy = (y as isize - 32).abs() as f32;
            let z = 2200.0 - dy * 7.28;
            for x in 0..65 {
                let i = ridge.idx(x, y);
                ridge.bedrock[i] = z;
            }
        }

        // At dy = 20 (y = 12 North-facing shaded, y = 52 South-facing sunny): z = 2054.4m (near snowline 2050m)
        let cfg_n = SnowlineConfig {
            snowline_m: 2050.0,
            transition_m: 260.0,
            aspect_shift_m: 200.0,
            max_slope_deg: 48.0,
            hemisphere: Hemisphere::North,
        };
        let (m_n, sf_n) = mask_snowline(&ridge, cfg_n);
        let north_shaded = m_n.values[12 * 65 + 32];
        let south_sunny = m_n.values[52 * 65 + 32];
        assert!(
            north_shaded > south_sunny + 0.35,
            "Northern hemisphere shaded North slope ({north_shaded:.3}) must retain more snow than sunny South slope ({south_sunny:.3})"
        );
        assert!(sf_n.snow_cover_pct > 20.0 && sf_n.mean_snow > 0.2);

        // Southern hemisphere flips aspect preference: South slope shaded > North slope sunny
        let (m_s, _) = mask_snowline(
            &ridge,
            SnowlineConfig {
                hemisphere: Hemisphere::South,
                ..cfg_n
            },
        );
        assert!(m_s.values[52 * 65 + 32] > m_s.values[12 * 65 + 32] + 0.35);

        // Steep 62° high-elevation cliff (33x33 => cell_m = 40m; tan 62° * 40m = 75.2m/cell) sheds snow despite high elevation
        let mut cliff = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                let i = cliff.idx(x, y);
                cliff.bedrock[i] = 1100.0 + (y as f32) * 75.2; // center y=16 => 2303m, 62° slope
            }
        }
        let sf_cliff = compute_snowline(&cliff, cfg_n);
        let cliff_val = sf_cliff.snow[16 * 33 + 16];
        assert!(
            north_shaded > cliff_val + 0.5 && cliff_val < 0.05,
            "steep 62° cliff ({cliff_val:.3}) must shed snow vs gentle shaded slope ({north_shaded:.3})"
        );

        // Low valley (1100m flat) has zero snow
        let mut valley = HeightField::new(33, 33, scale);
        valley.bedrock.fill(1100.0);
        let sf_val = compute_snowline(&valley, cfg_n);
        assert_eq!(sf_val.snow[16 * 33 + 16], 0.0);
    }

    #[test]
    fn biome_index_ranks_low_gentle_humid_above_high_frigid_and_steep_cliff() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 3500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let cfg = BiomeIndexConfig {
            treeline_m: 2000.0,
            max_slope_deg: 42.0,
            moisture: 1.2,
            sediment_weight: 0.25,
        };

        let mut valley = HeightField::new(33, 33, scale);
        valley.bedrock.fill(400.0);
        valley.sediment.fill(3.0);
        valley.flow.fill(80.0);
        let (m_val, f_val) = mask_biome_index(&valley, cfg);
        let val_score = m_val.values[16 * 33 + 16];

        let mut alpine = HeightField::new(33, 33, scale);
        alpine.bedrock.fill(2800.0);
        alpine.sediment.fill(0.5);
        let (m_alp, f_alp) = mask_biome_index(&alpine, cfg);
        let alp_score = m_alp.values[16 * 33 + 16];

        let mut cliff = HeightField::new(33, 33, scale);
        for y in 0..33 {
            for x in 0..33 {
                cliff.bedrock[y * 33 + x] = 200.0 + (x as f32) * 75.2;
            }
        }
        let (m_clf, f_clf) = mask_biome_index(&cliff, cfg);
        let clf_score = m_clf.values[16 * 33 + 16];

        assert!(
            val_score > 0.65,
            "low gentle humid valley should be fertile: {val_score:.3}"
        );
        assert!(
            alp_score < 0.05,
            "high frigid alpine plateau should be nearly barren: {alp_score:.3}"
        );
        assert!(
            clf_score < 0.05,
            "steep sheer cliff should be barren: {clf_score:.3}"
        );
        assert!(val_score > alp_score + 0.50 && val_score > clf_score + 0.50);
        assert!(f_val.vegetated_pct > 95.0 && f_alp.barren_pct > 95.0 && f_clf.barren_pct > 90.0);

        let arid = BiomeIndexConfig {
            moisture: 0.25,
            ..cfg
        };
        let (m_arid, _) = mask_biome_index(&valley, arid);
        assert!(
            m_val.values[16 * 33 + 16] > m_arid.values[16 * 33 + 16] + 0.15,
            "humid climate should exceed arid fertility: humid={}, arid={}",
            m_val.values[16 * 33 + 16],
            m_arid.values[16 * 33 + 16]
        );
    }

    #[test]
    fn biome_index_zero_underwater_and_sediment_boosts_fertility() {
        let scale = WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 2500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let cfg = BiomeIndexConfig {
            treeline_m: 2000.0,
            max_slope_deg: 42.0,
            moisture: 1.0,
            sediment_weight: 0.35,
        };

        // Underwater ocean & deep lake must yield exact 0.0 fertility
        let mut wet = HeightField::new(33, 33, scale);
        wet.bedrock.fill(-20.0);
        let f_ocean = compute_biome_index(&wet, cfg);
        assert_eq!(f_ocean.mean_fertility, 0.0);
        assert!((f_ocean.barren_pct - 100.0).abs() < 1e-4);

        let mut lake_hf = HeightField::new(33, 33, scale);
        lake_hf.bedrock.fill(300.0);
        lake_hf.lake.fill(5.0);
        let f_lake = compute_biome_index(&lake_hf, cfg);
        assert_eq!(f_lake.mean_fertility, 0.0);

        // Thick alluvial soil/sediment boosts fertility over bare bedrock at same elevation
        let mut bare = HeightField::new(33, 33, scale);
        bare.bedrock.fill(350.0);
        let mut fertile = bare.clone();
        fertile.sediment.fill(4.5);
        let f_bare = compute_biome_index(&bare, cfg);
        let f_fert = compute_biome_index(&fertile, cfg);
        assert!(
            f_fert.mean_fertility > f_bare.mean_fertility + 0.10,
            "alluvial sediment should raise fertility: fertile={:.3}, bare={:.3}",
            f_fert.mean_fertility,
            f_bare.mean_fertility
        );
    }
}
