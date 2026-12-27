//! First-class Named Mask Graph (Gaea 2 / Houdini HeightField workflow):
//! - Procedural selectors: height, slope, curvature, flow, cavity
//! - Mask algebra: multiply, add, subtract, min, max, invert, separable blur
//! - Mask-driven rock hardness painting & selective terrain/erosion/scatter modulation

use crate::field::HeightField;
use crate::parallel::par_for_each_row_mut;
use std::collections::BTreeMap;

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

/// Deterministic named mask register stored alongside a `TerrainPackage`.
#[derive(Debug, Clone, Default)]
pub struct MaskRegister {
    pub masks: BTreeMap<String, MaskField>,
}

impl MaskRegister {
    pub fn new() -> Self {
        Self {
            masks: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, name: impl Into<String>, mask: MaskField) {
        self.masks.insert(name.into(), mask);
    }

    pub fn get(&self, name: &str) -> Option<&MaskField> {
        self.masks.get(name)
    }

    pub fn len(&self) -> usize {
        self.masks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.masks.is_empty()
    }

    pub fn names(&self) -> Vec<&str> {
        self.masks.keys().map(String::as_str).collect()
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
}
