//! Deterministic analytical-derivative gradient noise, Musgrave ridged multifractal,
//! Swiss erosion-like turbulence, and domain warping.

use std::f32::consts::TAU;

/// Fast deterministic SplitMix64 PRNG.
#[derive(Debug, Clone, Copy)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    #[inline]
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

/// Shared fractal synthesis parameters.
#[derive(Debug, Clone, Copy)]
pub struct FractalParams {
    pub freq: f32,
    pub octaves: u32,
    pub lacunarity: f32,
    pub gain: f32,
    pub seed: u32,
    pub tileable: bool,
}

impl Default for FractalParams {
    fn default() -> Self {
        Self {
            freq: 2.0,
            octaves: 6,
            lacunarity: 2.1,
            gain: 0.5,
            seed: 42,
            tileable: false,
        }
    }
}

#[inline]
pub fn hash2i(x: i32, y: i32, seed: u32) -> u32 {
    let mut h = (x as u32)
        .wrapping_mul(0x27D4_EB2D)
        .wrapping_add((y as u32).wrapping_mul(0x1656_67B1))
        .wrapping_add(seed.wrapping_mul(0x85EB_CA6B));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h
}

#[inline]
pub fn hash2f(x: i32, y: i32, seed: u32) -> (f32, f32) {
    let h = hash2i(x, y, seed);
    let a = ((h & 0xFFFF) as f32) * (1.0 / 65536.0);
    let b = ((h >> 16) as f32) * (1.0 / 65536.0);
    (a, b)
}

#[inline]
fn grad2(ix: i32, iy: i32, seed: u32) -> (f32, f32) {
    let h = hash2i(ix, iy, seed);
    let angle = ((h & 0xFFFF) as f32) * (TAU / 65536.0);
    (angle.cos(), angle.sin())
}

/// 2D quintic gradient noise with exact analytical derivatives `(value, d/dx, d/dy)`.
/// `period > 0` enables exact periodic tiling at integer period `period`.
#[inline]
pub fn gradient_noise_2d_deriv(x: f32, y: f32, seed: u32, period: i32) -> (f32, f32, f32) {
    let ix0 = x.floor() as i32;
    let iy0 = y.floor() as i32;
    let fx = x - ix0 as f32;
    let fy = y - iy0 as f32;

    let (px0, px1, py0, py1) = if period > 0 {
        (
            ix0.rem_euclid(period),
            (ix0 + 1).rem_euclid(period),
            iy0.rem_euclid(period),
            (iy0 + 1).rem_euclid(period),
        )
    } else {
        (ix0, ix0 + 1, iy0, iy0 + 1)
    };

    let (g00x, g00y) = grad2(px0, py0, seed);
    let (g10x, g10y) = grad2(px1, py0, seed);
    let (g01x, g01y) = grad2(px0, py1, seed);
    let (g11x, g11y) = grad2(px1, py1, seed);

    let v00 = g00x * fx + g00y * fy;
    let v10 = g10x * (fx - 1.0) + g10y * fy;
    let v01 = g01x * fx + g01y * (fy - 1.0);
    let v11 = g11x * (fx - 1.0) + g11y * (fy - 1.0);

    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let dux = 30.0 * fx * fx * (fx * (fx - 2.0) + 1.0);
    let duy = 30.0 * fy * fy * (fy * (fy - 2.0) + 1.0);

    let k0 = v00;
    let k1 = v10 - v00;
    let k2 = v01 - v00;
    let k3 = v00 - v10 - v01 + v11;

    let val = k0 + k1 * ux + k2 * uy + k3 * ux * uy;

    let gx_interp = g00x
        + (g10x - g00x) * ux
        + (g01x - g00x) * uy
        + (g00x - g10x - g01x + g11x) * ux * uy;
    let gy_interp = g00y
        + (g10y - g00y) * ux
        + (g01y - g00y) * uy
        + (g00y - g10y - g01y + g11y) * ux * uy;

    let dx = gx_interp + dux * (k1 + k3 * uy);
    let dy = gy_interp + duy * (k2 + k3 * ux);
    (val, dx, dy)
}

#[inline]
pub fn gradient_noise_2d(x: f32, y: f32, seed: u32, period: i32) -> f32 {
    gradient_noise_2d_deriv(x, y, seed, period).0
}

/// Standard FBM in approximately `[-1, 1]` with octave rotation (or integer-period tiling).
pub fn fbm(u: f32, v: f32, p: FractalParams) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut f = p.freq.max(1e-4);
    let mut x = u;
    let mut y = v;
    for oct in 0..p.octaves.max(1) {
        let period = if p.tileable {
            (f.round().max(1.0)) as i32
        } else {
            0
        };
        let sx = if p.tileable { u * (period as f32) } else { x * f };
        let sy = if p.tileable { v * (period as f32) } else { y * f };
        let n = gradient_noise_2d(sx, sy, p.seed.wrapping_add(oct.wrapping_mul(1013)), period);
        sum += n * amp;
        norm += amp;
        amp *= p.gain;
        f *= p.lacunarity;
        if !p.tileable {
            let nx = 0.8 * x - 0.6 * y + 17.31;
            let ny = 0.6 * x + 0.8 * y + 29.17;
            x = nx;
            y = ny;
        }
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Musgrave Hybrid Ridged Multifractal: sharp alpine knife-edge arêtes with hierarchical ridge weight feedback.
/// Returns normalized value in `[0, 1]`.
pub fn ridged_multifractal(u: f32, v: f32, p: FractalParams, sharpness: f32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.55f32;
    let mut weight = 1.0f32;
    let mut norm = 0.0f32;
    let mut f = p.freq.max(1e-4);
    let mut x = u;
    let mut y = v;
    let power = sharpness.clamp(1.2, 4.0);

    for oct in 0..p.octaves.max(1) {
        let period = if p.tileable {
            (f.round().max(1.0)) as i32
        } else {
            0
        };
        let sx = if p.tileable { u * (period as f32) } else { x * f };
        let sy = if p.tileable { v * (period as f32) } else { y * f };
        let n = gradient_noise_2d(sx, sy, p.seed.wrapping_add(oct.wrapping_mul(1973)), period);
        let mut ridge = (1.0 - n.abs()).clamp(0.0, 1.0);
        ridge = ridge.powf(power);
        ridge *= weight;
        weight = (ridge * 1.85).clamp(0.15, 1.0);
        sum += ridge * amp;
        norm += amp;
        amp *= p.gain;
        f *= p.lacunarity;
        if !p.tileable {
            let nx = 0.8 * x - 0.6 * y + 11.7;
            let ny = 0.6 * x + 0.8 * y + 23.9;
            x = nx;
            y = ny;
        }
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Swiss Turbulence (analytical-derivative damped FBM): suppresses high frequencies on steep slopes
/// while preserving crisp ridges and eroded-looking valleys.
pub fn swiss_turbulence(u: f32, v: f32, p: FractalParams, warp: f32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.55f32;
    let mut norm = 0.0f32;
    let mut dsum_x = 0.0f32;
    let mut dsum_y = 0.0f32;
    let mut f = p.freq.max(1e-4);
    let mut x = u;
    let mut y = v;

    for oct in 0..p.octaves.max(1) {
        let period = if p.tileable {
            (f.round().max(1.0)) as i32
        } else {
            0
        };
        let wx = warp * dsum_x;
        let wy = warp * dsum_y;
        let sx = if p.tileable {
            (u + wx / (period as f32).max(1.0)) * (period as f32)
        } else {
            (x + wx) * f
        };
        let sy = if p.tileable {
            (v + wy / (period as f32).max(1.0)) * (period as f32)
        } else {
            (y + wy) * f
        };
        let (n, dx, dy) = gradient_noise_2d_deriv(
            sx,
            sy,
            p.seed.wrapping_add(oct.wrapping_mul(2687)),
            period,
        );
        let sig = 1.0 - n.abs();
        let slope_sq = dsum_x * dsum_x + dsum_y * dsum_y;
        let damped_amp = amp / (1.0 + 1.35 * slope_sq);
        sum += sig * damped_amp;
        norm += amp;
        let sign = if n >= 0.0 { -1.0 } else { 1.0 };
        dsum_x += amp * dx * sign;
        dsum_y += amp * dy * sign;
        amp *= p.gain;
        f *= p.lacunarity;
        if !p.tileable {
            let nx = 0.8 * x - 0.6 * y + 7.13;
            let ny = 0.6 * x + 0.8 * y + 19.47;
            x = nx;
            y = ny;
        }
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Multi-octave domain warp displacement `(du, dv)`.
pub fn domain_warp_offset(u: f32, v: f32, p: FractalParams, amp: f32) -> (f32, f32) {
    let p1 = FractalParams {
        seed: p.seed.wrapping_add(131),
        ..p
    };
    let p2 = FractalParams {
        seed: p.seed.wrapping_add(977),
        ..p
    };
    let dx = fbm(u, v, p1);
    let dy = fbm(u + 0.37, v + 0.71, p2);
    (dx * amp, dy * amp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_derivative_matches_finite_difference() {
        let eps = 1e-3_f32;
        for &(x, y) in &[(1.37f32, 2.81f32), (-4.2, 0.65), (7.05, -3.19)] {
            let (_, dx, dy) = gradient_noise_2d_deriv(x, y, 42, 0);
            let xp = x + eps;
            let xm = x - eps;
            let yp = y + eps;
            let ym = y - eps;
            let fdx =
                (gradient_noise_2d(xp, y, 42, 0) - gradient_noise_2d(xm, y, 42, 0)) / (xp - xm);
            let fdy =
                (gradient_noise_2d(x, yp, 42, 0) - gradient_noise_2d(x, ym, 42, 0)) / (yp - ym);
            assert!((dx - fdx).abs() < 2e-3, "dx={dx} fdx={fdx}");
            assert!((dy - fdy).abs() < 2e-3, "dy={dy} fdy={fdy}");
        }
    }

    #[test]
    fn tileable_noise_wraps_seamlessly() {
        let params = FractalParams {
            freq: 4.0,
            octaves: 5,
            lacunarity: 2.0,
            gain: 0.5,
            seed: 7,
            tileable: true,
        };
        for i in 0..16 {
            let v = i as f32 / 16.0;
            let a = ridged_multifractal(0.0, v, params, 2.0);
            let b = ridged_multifractal(1.0, v, params, 2.0);
            assert!((a - b).abs() < 1e-5, "seam mismatch a={a} b={b}");
        }
    }
}
