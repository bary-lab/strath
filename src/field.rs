//! Dual-layer geological heightfield (`bedrock + sediment`) with physical metric units
//! and auxiliary hydrological/erosion diagnostic channels.

/// World-scale physical metadata for a terrain heightfield.
#[derive(Debug, Clone, Copy)]
pub struct WorldScale {
    /// Horizontal world extent in meters (square domain `world_size_m × world_size_m`).
    pub world_size_m: f32,
    /// Characteristic vertical relief scale in meters.
    pub max_elevation_m: f32,
    /// Sea level in meters (used by coastal/island/lake hydrology and biome shading).
    pub sea_level_m: f32,
    /// Whether the terrain should wrap seamlessly across edges.
    pub tileable: bool,
}

impl Default for WorldScale {
    fn default() -> Self {
        Self {
            world_size_m: 4096.0,
            max_elevation_m: 2400.0,
            sea_level_m: 0.0,
            tileable: false,
        }
    }
}

/// Core multi-channel heightfield storing bedrock, loose sediment, rock hardness,
/// water depth, flow accumulation, lake surface, wear, deposition, and glacial wear.
#[derive(Debug, Clone)]
pub struct HeightField {
    pub width: usize,
    pub height: usize,
    pub scale: WorldScale,
    /// Hard bedrock elevation in meters.
    pub bedrock: Vec<f32>,
    /// Loose regolith / alluvial / talus sediment thickness in meters (`>= 0`).
    pub sediment: Vec<f32>,
    /// Rock resistance to erosion in `[0.05, 1.0]` (`1.0` = hard granite/caprock, `0.1` = soft shale).
    pub hardness: Vec<f32>,
    /// Transient shallow-water depth in meters.
    pub water: Vec<f32>,
    /// Hydrological flow accumulation (contributing drainage area in cells).
    pub flow: Vec<f32>,
    /// Filled depression / alpine lake water depth in meters (`>= 0`).
    pub lake: Vec<f32>,
    /// Coherent flowing river surface depth in meters (`>= 0`) for physical water refraction & reflections.
    pub river_depth: Vec<f32>,
    /// Cumulative eroded depth in meters (`>= 0`).
    pub wear: Vec<f32>,
    /// Cumulative deposited thickness in meters (`>= 0`).
    pub deposition: Vec<f32>,
    /// Cumulative glacial carving intensity (`>= 0`).
    pub glacial: Vec<f32>,
    /// Detected waterfall intensity (`>= 0`).
    pub waterfall: Vec<f32>,
}

impl HeightField {
    /// Allocates a flat heightfield at `0.0 m` with uniform default rock hardness.
    pub fn new(width: usize, height: usize, scale: WorldScale) -> Self {
        assert!(
            width >= 4 && height >= 4,
            "HeightField must be at least 4x4"
        );
        let n = width * height;
        Self {
            width,
            height,
            scale,
            bedrock: vec![0.0; n],
            sediment: vec![0.0; n],
            hardness: vec![0.5; n],
            water: vec![0.0; n],
            flow: vec![0.0; n],
            lake: vec![0.0; n],
            river_depth: vec![0.0; n],
            wear: vec![0.0; n],
            deposition: vec![0.0; n],
            glacial: vec![0.0; n],
            waterfall: vec![0.0; n],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.width * self.height
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bedrock.is_empty()
    }

    /// Horizontal spacing between adjacent grid samples in meters.
    #[inline]
    pub fn cell_size_m(&self) -> f32 {
        self.scale.world_size_m / (self.width.max(self.height).saturating_sub(1).max(1) as f32)
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    /// Clamps or wraps integer grid coordinates according to `scale.tileable`.
    #[inline]
    pub fn coord(&self, x: isize, y: isize) -> (usize, usize) {
        if self.scale.tileable {
            let wx = x.rem_euclid(self.width as isize) as usize;
            let wy = y.rem_euclid(self.height as isize) as usize;
            (wx, wy)
        } else {
            let cx = x.clamp(0, (self.width - 1) as isize) as usize;
            let cy = y.clamp(0, (self.height - 1) as isize) as usize;
            (cx, cy)
        }
    }

    /// Total solid surface elevation (`bedrock + sediment`) at `(x, y)` in meters.
    #[inline]
    pub fn elevation(&self, x: usize, y: usize) -> f32 {
        let i = self.idx(x, y);
        self.bedrock[i] + self.sediment[i]
    }

    /// Total solid surface elevation by flat index.
    #[inline]
    pub fn elevation_idx(&self, i: usize) -> f32 {
        self.bedrock[i] + self.sediment[i]
    }

    /// Computes a contiguous vector of total solid elevations (`bedrock + sediment`).
    pub fn combined_heights(&self) -> Vec<f32> {
        self.bedrock
            .iter()
            .zip(self.sediment.iter())
            .map(|(&b, &s)| b + s)
            .collect()
    }

    /// Computes `(min, max)` solid elevation across the field.
    pub fn elevation_range(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for (&b, &s) in self.bedrock.iter().zip(self.sediment.iter()) {
            let h = b + s;
            if h.is_finite() {
                if h < lo {
                    lo = h;
                }
                if h > hi {
                    hi = h;
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else {
            (lo, hi)
        }
    }

    /// Bilinear sample of solid surface elevation and metric gradient `(h, dh/dx, dh/dy)` in `m` and `m/m`.
    /// Coordinates `(fx, fy)` are in continuous grid space `[0, width-1] × [0, height-1]`.
    pub fn sample_height_and_grad(&self, fx: f32, fy: f32) -> (f32, f32, f32) {
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;
        let (x0, x1, tx) = if self.scale.tileable {
            let wf = self.width as f32;
            let wx = fx.rem_euclid(wf);
            let ix = wx.floor() as usize % self.width;
            let nx = (ix + 1) % self.width;
            (ix, nx, wx - wx.floor())
        } else {
            let cx = fx.clamp(0.0, max_x - 1e-4);
            let ix = cx.floor() as usize;
            let nx = (ix + 1).min(self.width - 1);
            (ix, nx, cx - ix as f32)
        };
        let (y0, y1, ty) = if self.scale.tileable {
            let hf = self.height as f32;
            let wy = fy.rem_euclid(hf);
            let iy = wy.floor() as usize % self.height;
            let ny = (iy + 1) % self.height;
            (iy, ny, wy - wy.floor())
        } else {
            let cy = fy.clamp(0.0, max_y - 1e-4);
            let iy = cy.floor() as usize;
            let ny = (iy + 1).min(self.height - 1);
            (iy, ny, cy - iy as f32)
        };

        let h00 = self.elevation(x0, y0);
        let h10 = self.elevation(x1, y0);
        let h01 = self.elevation(x0, y1);
        let h11 = self.elevation(x1, y1);

        let h = h00 * (1.0 - tx) * (1.0 - ty)
            + h10 * tx * (1.0 - ty)
            + h01 * (1.0 - tx) * ty
            + h11 * tx * ty;

        let inv_cell = 1.0 / self.cell_size_m().max(1e-4);
        let gx = ((h10 - h00) * (1.0 - ty) + (h11 - h01) * ty) * inv_cell;
        let gy = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) * inv_cell;
        (h, gx, gy)
    }

    /// Central-difference unit surface normal `(nx, ny, nz)` where `+y` is up (elevation).
    pub fn normal_at(&self, x: usize, y: usize) -> [f32; 3] {
        let (xm, ym) = self.coord(x as isize - 1, y as isize);
        let (xp, yp) = self.coord(x as isize + 1, y as isize);
        let (x2, ym2) = self.coord(x as isize, y as isize - 1);
        let (x3, yp2) = self.coord(x as isize, y as isize + 1);

        let dx_span = if !self.scale.tileable && (x == 0 || x == self.width - 1) {
            self.cell_size_m()
        } else {
            2.0 * self.cell_size_m()
        };
        let dy_span = if !self.scale.tileable && (y == 0 || y == self.height - 1) {
            self.cell_size_m()
        } else {
            2.0 * self.cell_size_m()
        };

        let dhdx = (self.elevation(xp, yp) - self.elevation(xm, ym)) / dx_span.max(1e-4);
        let dhdz = (self.elevation(x3, yp2) - self.elevation(x2, ym2)) / dy_span.max(1e-4);
        let nx = -dhdx;
        let ny = 1.0;
        let nz = -dhdz;
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8);
        [nx / len, ny / len, nz / len]
    }

    /// Slope angle in radians in `[0, PI/2]`.
    pub fn slope_rad(&self, x: usize, y: usize) -> f32 {
        let n = self.normal_at(x, y);
        n[1].clamp(0.0, 1.0).acos()
    }

    /// Total solid mass (volume integral in `m^3`) for physical mass-conservation verification.
    pub fn total_solid_volume_m3(&self) -> f64 {
        let cell_area = (self.cell_size_m() as f64).powi(2);
        let sum: f64 = self
            .bedrock
            .iter()
            .zip(self.sediment.iter())
            .map(|(&b, &s)| (b as f64) + (s as f64))
            .sum();
        sum * cell_area
    }

    /// Checks whether all field channels contain only finite values (no NaN / Inf).
    pub fn count_non_finite(&self) -> usize {
        let check = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
        check(&self.bedrock)
            + check(&self.sediment)
            + check(&self.hardness)
            + check(&self.water)
            + check(&self.flow)
            + check(&self.lake)
            + check(&self.river_depth)
            + check(&self.wear)
            + check(&self.deposition)
            + check(&self.glacial)
            + check(&self.waterfall)
    }

    /// Rescales solid elevation linearly into `[min_m, max_m]`, adjusting bedrock while preserving sediment ratios.
    pub fn normalize_to(&mut self, min_m: f32, max_m: f32) {
        let (lo, hi) = self.elevation_range();
        let span = (hi - lo).max(1e-6);
        let target_span = max_m - min_m;
        for i in 0..self.len() {
            let h = self.bedrock[i] + self.sediment[i];
            let t = (h - lo) / span;
            let new_h = min_m + t * target_span;
            let sed_scaled = self.sediment[i] * (target_span / span);
            self.sediment[i] = sed_scaled.max(0.0);
            self.bedrock[i] = new_h - self.sediment[i];
        }
    }

    /// Applies dual-layer erosion at cell `i`: erodes loose sediment first, then bedrock scaled by `1 - hardness`.
    /// Returns the actual eroded thickness in meters.
    #[inline]
    pub fn erode_cell(&mut self, i: usize, requested_m: f32) -> f32 {
        if requested_m <= 0.0 {
            return 0.0;
        }
        let from_sed = requested_m.min(self.sediment[i]);
        self.sediment[i] -= from_sed;
        let rem = requested_m - from_sed;
        let hard = self.hardness[i].clamp(0.05, 0.98);
        let from_rock = rem * (1.0 - 0.78 * hard);
        self.bedrock[i] -= from_rock;
        let actual = from_sed + from_rock;
        self.wear[i] += actual;
        actual
    }

    /// Deposits loose sediment thickness at cell `i`.
    #[inline]
    pub fn deposit_cell(&mut self, i: usize, amount_m: f32) {
        if amount_m <= 0.0 {
            return;
        }
        self.sediment[i] += amount_m;
        self.deposition[i] += amount_m;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_layer_erosion_respects_sediment_and_hardness() {
        let mut hf = HeightField::new(16, 16, WorldScale::default());
        hf.bedrock[0] = 100.0;
        hf.sediment[0] = 2.0;
        hf.hardness[0] = 0.9; // very hard granite

        let e1 = hf.erode_cell(0, 1.5);
        assert!((e1 - 1.5).abs() < 1e-6);
        assert!((hf.sediment[0] - 0.5).abs() < 1e-6);
        assert!((hf.bedrock[0] - 100.0).abs() < 1e-6);

        let e2 = hf.erode_cell(0, 1.5);
        assert!(hf.sediment[0].abs() < 1e-6);
        // 0.5 from sediment + 1.0 * (1 - 0.78*0.9) = 0.5 + 0.298 = 0.798
        assert!((e2 - 0.798).abs() < 1e-4);
        assert_eq!(hf.count_non_finite(), 0);
    }

    #[test]
    fn normal_of_tilted_plane_is_exact() {
        let scale = WorldScale {
            world_size_m: 15.0,
            max_elevation_m: 100.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(16, 16, scale);
        // cell_size_m = 1.0, plane h = x -> slope 45 degrees
        for y in 0..16 {
            for x in 0..16 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = x as f32;
            }
        }
        let slope_deg = hf.slope_rad(8, 8).to_degrees();
        assert!((slope_deg - 45.0).abs() < 1e-3, "got {slope_deg}");
    }
}
