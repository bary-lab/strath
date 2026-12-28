//! Multi-physics terrain erosion solvers (CPU multi-core exact reference):
//! 1. Isotropic 8-neighbor Pipe-Model Shallow Water Hydraulic Erosion (Mei-Decaudin-Hu 2007 enhanced)
//! 2. Lagrangian Raindrop Particle Hydraulic Erosion with precomputed circular brush kernel
//! 3. Mass-conserving 8-neighbor Thermal / Talus Angle-of-Repose Erosion (bedrock vs scree)
//! 4. Glacial Ice-Flow Abrasion & Moraine Deposition
//! 5. Coastal Wave Cliff Undercutting & Beach Shoal Deposition

use crate::field::HeightField;
use crate::noise::Rng;
use crate::parallel::par_for_each_row_mut;

/// Configuration for Pipe-Model Shallow Water Hydraulic Erosion.
#[derive(Debug, Clone, Copy)]
pub struct ShallowWaterConfig {
    /// Number of time-stepping iterations.
    pub iterations: u32,
    /// Time step `dt` in simulation units (e.g. `0.02..0.05`).
    pub dt: f32,
    /// Rainfall depth added per step (meters).
    pub rain_rate: f32,
    /// Water evaporation fraction per step in `[0, 1]`.
    pub evaporation: f32,
    /// Gravity constant (`9.81` m/s²).
    pub gravity: f32,
    /// Sediment carrying capacity coefficient `Kc`.
    pub capacity: f32,
    /// Erosion dissolution rate `Ks`.
    pub erosion_rate: f32,
    /// Sediment deposition rate `Kd`.
    pub deposition_rate: f32,
    /// Minimum slope sine clamp so flat alluvial valleys continue transporting silt.
    pub min_slope: f32,
    /// Whether elevated terrain receives orographic rain amplification.
    pub orographic_rain: bool,
}

impl Default for ShallowWaterConfig {
    fn default() -> Self {
        Self {
            iterations: 220,
            dt: 0.035,
            rain_rate: 0.018,
            evaporation: 0.016,
            gravity: 9.81,
            capacity: 3.8,
            erosion_rate: 0.34,
            deposition_rate: 0.30,
            min_slope: 0.025,
            orographic_rain: true,
        }
    }
}

use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

/// 8-neighbor offsets `(dx, dy, distance_factor, pipe_weight)` to eliminate 4-neighbor axial cross artifacts.
const OFFSETS_8: [(isize, isize, f32, f32); 8] = [
    (-1, 0, 1.0, 1.0),
    (1, 0, 1.0, 1.0),
    (0, -1, 1.0, 1.0),
    (0, 1, 1.0, 1.0),
    (-1, -1, SQRT_2, FRAC_1_SQRT_2),
    (1, -1, SQRT_2, FRAC_1_SQRT_2),
    (-1, 1, SQRT_2, FRAC_1_SQRT_2),
    (1, 1, SQRT_2, FRAC_1_SQRT_2),
];

/// Opposite direction index in `OFFSETS_8` (so neighbor `k`'s flux in `OPPOSITE_8[k]` flows into us).
const OPPOSITE_8: [usize; 8] = [1, 0, 3, 2, 7, 6, 5, 4];

/// Runs isotropic 8-neighbor Pipe-Model Shallow Water hydraulic erosion on CPU (multi-core).
pub fn erode_shallow_water_cpu(hf: &mut HeightField, cfg: ShallowWaterConfig) {
    if cfg.iterations == 0 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let tileable = hf.scale.tileable;
    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;
    let (elev_lo, elev_hi) = hf.elevation_range();
    let elev_span = (elev_hi - elev_lo).max(1.0);

    // State buffers
    let mut water = vec![0.0f32; n];
    let mut water_next = vec![0.0f32; n];
    let mut susp = vec![0.0f32; n];
    let mut susp_next = vec![0.0f32; n];
    let mut vel_x = vec![0.0f32; n];
    let mut vel_y = vec![0.0f32; n];
    // 8 virtual pipe fluxes per cell
    let mut flux = vec![[0.0f32; 8]; n];
    let mut total_h = vec![0.0f32; n];

    let dt = cfg.dt.clamp(0.005, 0.12);
    // Normalize pipe acceleration into grid-independent physical stability
    let pipe_accel = dt * cfg.gravity / cell_m.max(1.0);
    // Scale erosion depth gracefully relative to vertical relief so 512..4096 grids look physically consistent
    let max_step_cut = (cell_m * 0.12).max(0.25);

    for _iter in 0..cfg.iterations {
        // 1. Rainfall & total surface height (bedrock + sediment + water)
        let bed = &hf.bedrock;
        let sed = &hf.sediment;
        par_for_each_row_mut(&mut water, w, |y, row| {
            let base = y * w;
            for (x, d) in row.iter_mut().enumerate() {
                let i = base + x;
                let z = bed[i] + sed[i];
                if z > sea - 2.0 {
                    let oro = if cfg.orographic_rain {
                        0.65 + 0.70 * ((z - elev_lo) / elev_span).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    *d += cfg.rain_rate * dt * oro;
                } else {
                    // Open ocean absorbs incoming runoff instead of building infinite lakes
                    *d *= 0.85;
                }
            }
        });

        for i in 0..n {
            total_h[i] = hf.bedrock[i] + hf.sediment[i] + water[i];
        }

        // 2. Update 8 virtual pipe outflow fluxes with strict mass-conserving K scaling
        let th_ref = &total_h;
        let w_ref = &water;
        par_for_each_row_mut(&mut flux, w, |y, row| {
            for (x, f_cell) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let h_self = th_ref[i];
                let d_self = w_ref[i];
                if d_self <= 1e-7 {
                    *f_cell = [0.0; 8];
                    continue;
                }
                let mut sum_f = 0.0f32;
                for (k, &(ox, oy, dist, weight)) in OFFSETS_8.iter().enumerate() {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    let in_bounds = nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize;
                    if !tileable && !in_bounds {
                        // Free outflow across map boundaries prevents artificial border lakes
                        let edge_drop = (d_self * 0.5).max(0.0);
                        let fk = (f_cell[k] * 0.92 + pipe_accel * weight * edge_drop / dist).max(0.0);
                        f_cell[k] = fk;
                        sum_f += fk;
                        continue;
                    }
                    let (ux, uy) = if tileable {
                        (
                            nx.rem_euclid(w as isize) as usize,
                            ny.rem_euclid(h as isize) as usize,
                        )
                    } else {
                        (nx as usize, ny as usize)
                    };
                    let dh = h_self - th_ref[uy * w + ux];
                    let fk = (f_cell[k] * 0.92 + pipe_accel * weight * dh / dist).max(0.0);
                    f_cell[k] = fk;
                    sum_f += fk;
                }
                if sum_f > 1e-8 {
                    let k_scale = (d_self / (sum_f * dt)).min(1.0);
                    for v in f_cell.iter_mut() {
                        *v *= k_scale;
                    }
                }
            }
        });

        // 3. Water depth & velocity update from inflow - outflow
        let flux_ref = &flux;
        let w_old = &water;
        par_for_each_row_mut(&mut water_next, w, |y, row| {
            for (x, d_out) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let f_self = flux_ref[i];
                let out_sum: f32 = f_self.iter().sum();
                let mut in_sum = 0.0f32;
                for (k, &(ox, oy, _, _)) in OFFSETS_8.iter().enumerate() {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    if !tileable && (nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize) {
                        continue;
                    }
                    let (ux, uy) = if tileable {
                        (
                            nx.rem_euclid(w as isize) as usize,
                            ny.rem_euclid(h as isize) as usize,
                        )
                    } else {
                        (nx as usize, ny as usize)
                    };
                    in_sum += flux_ref[uy * w + ux][OPPOSITE_8[k]];
                }
                *d_out = (w_old[i] + dt * (in_sum - out_sum)).max(0.0);
            }
        });

        // Velocity field
        let w_new = &water_next;
        par_for_each_row_mut(&mut vel_x, w, |y, row| {
            for (x, vx) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let d_avg = (0.5 * (w_old[i] + w_new[i])).max(1e-4);
                let mut qx = 0.0f32;
                for (k, &(ox, oy, dist, _)) in OFFSETS_8.iter().enumerate() {
                    let dir_x = (ox as f32) / dist;
                    if dir_x.abs() < 1e-6 {
                        continue;
                    }
                    let f_out = flux_ref[i][k];
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    let f_in = if !tileable
                        && (nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize)
                    {
                        0.0
                    } else {
                        let (ux, uy) = if tileable {
                            (
                                nx.rem_euclid(w as isize) as usize,
                                ny.rem_euclid(h as isize) as usize,
                            )
                        } else {
                            (nx as usize, ny as usize)
                        };
                        flux_ref[uy * w + ux][OPPOSITE_8[k]]
                    };
                    qx += (f_out - f_in) * dir_x;
                }
                *vx = (0.5 * qx / d_avg).clamp(-4.0, 4.0);
            }
        });
        par_for_each_row_mut(&mut vel_y, w, |y, row| {
            for (x, vy) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let d_avg = (0.5 * (w_old[i] + w_new[i])).max(1e-4);
                let mut qy = 0.0f32;
                for (k, &(ox, oy, dist, _)) in OFFSETS_8.iter().enumerate() {
                    let dir_y = (oy as f32) / dist;
                    if dir_y.abs() < 1e-6 {
                        continue;
                    }
                    let f_out = flux_ref[i][k];
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    let f_in = if !tileable
                        && (nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize)
                    {
                        0.0
                    } else {
                        let (ux, uy) = if tileable {
                            (
                                nx.rem_euclid(w as isize) as usize,
                                ny.rem_euclid(h as isize) as usize,
                            )
                        } else {
                            (nx as usize, ny as usize)
                        };
                        flux_ref[uy * w + ux][OPPOSITE_8[k]]
                    };
                    qy += (f_out - f_in) * dir_y;
                }
                *vy = (0.5 * qy / d_avg).clamp(-4.0, 4.0);
            }
        });

        // 4. Dual-layer erosion & deposition (bedrock vs loose sediment + rock hardness)
        let solid_snapshot = hf.combined_heights();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let z = solid_snapshot[i];
                let d = water_next[i];
                if z < sea - 3.0 {
                    // Underwater rapid silt settling
                    let settle = susp[i] * 0.45;
                    susp[i] -= settle;
                    hf.deposit_cell(i, settle);
                    continue;
                }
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
                let dhdx = (solid_snapshot[y * w + xp] - solid_snapshot[y * w + xm])
                    / (2.0 * cell_m);
                let dhdy = (solid_snapshot[yp * w + x] - solid_snapshot[ym * w + x])
                    / (2.0 * cell_m);
                let grad_len = (dhdx * dhdx + dhdy * dhdy).sqrt();
                let sin_alpha = (grad_len / (1.0 + grad_len * grad_len).sqrt()).max(cfg.min_slope);
                let speed = (vel_x[i] * vel_x[i] + vel_y[i] * vel_y[i]).sqrt();
                // Shallow-water modulation: flowing shallow streams carve, deep standing pools deposit instead of drilling potholes
                let depth_factor = (d / (d + 0.05)).min(1.0) / (1.0 + (d * 0.72).powi(2));
                let cap = cfg.capacity * sin_alpha * speed * depth_factor;

                if cap > susp[i] {
                    let req = ((cap - susp[i]) * cfg.erosion_rate).min(max_step_cut);
                    let eroded = hf.erode_cell(i, req);
                    susp[i] += eroded;
                } else {
                    let dep = ((susp[i] - cap) * cfg.deposition_rate).min(susp[i]);
                    susp[i] -= dep;
                    hf.deposit_cell(i, dep);
                }
            }
        }

        // 5. Semi-Lagrangian sediment advection + evaporation
        let susp_old = &susp;
        let vx_ref = &vel_x;
        let vy_ref = &vel_y;
        par_for_each_row_mut(&mut susp_next, w, |y, row| {
            for (x, s_out) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let px = x as f32 - vx_ref[i] * dt * 2.5;
                let py = y as f32 - vy_ref[i] * dt * 2.5;
                let (x0, x1, tx) = if tileable {
                    let wx = px.rem_euclid(w as f32);
                    let ix = wx.floor() as usize % w;
                    (ix, (ix + 1) % w, wx - wx.floor())
                } else {
                    let cx = px.clamp(0.0, (w - 1) as f32 - 1e-4);
                    let ix = cx.floor() as usize;
                    (ix, (ix + 1).min(w - 1), cx - ix as f32)
                };
                let (y0, y1, ty) = if tileable {
                    let wy = py.rem_euclid(h as f32);
                    let iy = wy.floor() as usize % h;
                    (iy, (iy + 1) % h, wy - wy.floor())
                } else {
                    let cy = py.clamp(0.0, (h - 1) as f32 - 1e-4);
                    let iy = cy.floor() as usize;
                    (iy, (iy + 1).min(h - 1), cy - iy as f32)
                };
                let s00 = susp_old[y0 * w + x0];
                let s10 = susp_old[y0 * w + x1];
                let s01 = susp_old[y1 * w + x0];
                let s11 = susp_old[y1 * w + x1];
                *s_out = (s00 * (1.0 - tx) * (1.0 - ty)
                    + s10 * tx * (1.0 - ty)
                    + s01 * (1.0 - tx) * ty
                    + s11 * tx * ty)
                    .max(0.0);
            }
        });

        let evap_keep = (1.0 - cfg.evaporation * dt * 8.0).clamp(0.5, 0.999);
        for i in 0..n {
            water[i] = water_next[i] * evap_keep;
            susp[i] = susp_next[i];
            hf.water[i] = hf.water[i] * 0.96 + water[i] * 0.04;
        }
    }

    // Settle remaining suspended sediment back onto surface to maintain conservation
    for (i, &s) in susp.iter().enumerate() {
        if s > 1e-6 {
            hf.deposit_cell(i, s);
        }
    }
}

/// Configuration for Lagrangian particle raindrop hydraulic erosion (carves crisp branching hillside gullies).
#[derive(Debug, Clone, Copy)]
pub struct DropletConfig {
    /// Total number of simulated raindrops (e.g. `150_000..800_000`).
    pub droplets: u32,
    /// Maximum steps per droplet lifetime.
    pub max_lifetime: u32,
    /// Circular erosion brush radius in grid cells (`2..6`, prevents single-pixel spikes).
    pub radius: usize,
    /// Momentum inertia in `[0.0, 0.95]`.
    pub inertia: f32,
    /// Sediment carrying capacity factor.
    pub capacity: f32,
    /// Minimum slope factor.
    pub min_slope: f32,
    /// Erosion rate `[0, 1]`.
    pub erode_speed: f32,
    /// Deposition rate `[0, 1]`.
    pub deposit_speed: f32,
    /// Water evaporation per step `[0, 1]`.
    pub evaporate_speed: f32,
    /// Gravity acceleration.
    pub gravity: f32,
    pub seed: u64,
}

impl Default for DropletConfig {
    fn default() -> Self {
        Self {
            droplets: 220_000,
            max_lifetime: 72,
            radius: 3,
            inertia: 0.28,
            capacity: 6.5,
            min_slope: 0.015,
            erode_speed: 0.28,
            deposit_speed: 0.28,
            evaporate_speed: 0.018,
            gravity: 4.0,
            seed: 2026,
        }
    }
}

struct ErosionBrush {
    offsets: Vec<(isize, isize, f32)>,
}

impl ErosionBrush {
    fn new(radius: usize) -> Self {
        let r = radius.clamp(1, 8) as isize;
        let rf = r as f32;
        let mut offsets = Vec::new();
        let mut sum = 0.0f32;
        for dy in -r..=r {
            for dx in -r..=r {
                let d = ((dx * dx + dy * dy) as f32).sqrt();
                if d < rf {
                    let w = (1.0 - d / rf).max(0.0);
                    offsets.push((dx, dy, w));
                    sum += w;
                }
            }
        }
        if sum > 0.0 {
            for o in &mut offsets {
                o.2 /= sum;
            }
        }
        Self { offsets }
    }
}

/// Runs deterministic Lagrangian particle raindrop hydraulic erosion with circular brush kernel
/// and dual-layer bedrock/sediment rock-hardness resistance.
pub fn erode_droplets_cpu(hf: &mut HeightField, cfg: DropletConfig) {
    if cfg.droplets == 0 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let tileable = hf.scale.tileable;
    let sea = hf.scale.sea_level_m;
    let cell_m = hf.cell_size_m().max(0.25);
    let brush = ErosionBrush::new(cfg.radius);
    let mut rng = Rng::new(cfg.seed);

    let wf = (w - 1) as f32;
    let hf_f = (h - 1) as f32;

    for _ in 0..cfg.droplets {
        let mut px = rng.range_f32(1.0, wf - 1.001);
        let mut py = rng.range_f32(1.0, hf_f - 1.001);
        let mut dir_x = 0.0f32;
        let mut dir_y = 0.0f32;
        let mut speed = 1.0f32;
        let mut water = 1.0f32;
        let mut sed = 0.0f32;

        for _step in 0..cfg.max_lifetime {
            let (h_old, gx, gy) = hf.sample_height_and_grad(px, py);
            if h_old < sea - 2.0 {
                break;
            }

            // Update direction with inertia
            dir_x = dir_x * cfg.inertia - gx * (1.0 - cfg.inertia);
            dir_y = dir_y * cfg.inertia - gy * (1.0 - cfg.inertia);
            let len = (dir_x * dir_x + dir_y * dir_y).sqrt();
            if len > 1e-6 {
                dir_x /= len;
                dir_y /= len;
            } else {
                let ang = rng.next_f32() * std::f32::consts::TAU;
                dir_x = ang.cos();
                dir_y = ang.sin();
            }

            let nx = px + dir_x;
            let ny = py + dir_y;

            let (nx_clamped, ny_clamped) = if tileable {
                (nx.rem_euclid(w as f32), ny.rem_euclid(h as f32))
            } else {
                if nx < 1.0 || nx >= wf - 1.0 || ny < 1.0 || ny >= hf_f - 1.0 {
                    break;
                }
                (nx, ny)
            };

            let (h_new, _, _) = hf.sample_height_and_grad(nx_clamped, ny_clamped);
            let delta_h = h_new - h_old; // negative when flowing downhill

            // Carrying capacity in vertical meters scaled cleanly with cell_m
            let slope_drop = (-delta_h / cell_m).max(cfg.min_slope);
            let capacity = slope_drop * speed * water * cfg.capacity * cell_m * 0.28;

            let ix = px.floor() as usize % w;
            let iy = py.floor() as usize % h;
            let tx = px - px.floor();
            let ty = py - py.floor();

            if sed > capacity || delta_h > 0.0 {
                let to_deposit = if delta_h > 0.0 {
                    delta_h.min(sed)
                } else {
                    (sed - capacity) * cfg.deposit_speed
                };
                sed -= to_deposit;
                // Bilinear deposit onto 4 surrounding vertices
                let (x1, y1) = hf.coord(ix as isize + 1, iy as isize + 1);
                let i00 = hf.idx(ix, iy);
                let i10 = hf.idx(x1, iy);
                let i01 = hf.idx(ix, y1);
                let i11 = hf.idx(x1, y1);
                hf.deposit_cell(i00, to_deposit * (1.0 - tx) * (1.0 - ty));
                hf.deposit_cell(i10, to_deposit * tx * (1.0 - ty));
                hf.deposit_cell(i01, to_deposit * (1.0 - tx) * ty);
                hf.deposit_cell(i11, to_deposit * tx * ty);
            } else {
                let to_erode = ((capacity - sed) * cfg.erode_speed).min(-delta_h * 0.95);
                if to_erode > 1e-6 {
                    let mut actual_sum = 0.0f32;
                    for &(ox, oy, weight) in &brush.offsets {
                        let cx = ix as isize + ox;
                        let cy = iy as isize + oy;
                        if !tileable && (cx < 0 || cx >= w as isize || cy < 0 || cy >= h as isize) {
                            continue;
                        }
                        let (ux, uy) = hf.coord(cx, cy);
                        let ci = hf.idx(ux, uy);
                        actual_sum += hf.erode_cell(ci, to_erode * weight);
                    }
                    sed += actual_sum;
                }
            }

            // Record trace water activity for flow visualization
            let ci = hf.idx(ix, iy);
            hf.water[ci] += water * 0.0025;

            speed = (speed * speed + (-delta_h / cell_m) * cfg.gravity).max(0.05).sqrt().min(8.0);
            water *= 1.0 - cfg.evaporate_speed;
            if water < 0.015 {
                break;
            }
            px = nx_clamped;
            py = ny_clamped;
        }
    }
}

/// Configuration for mass-conserving 8-neighbor thermal / talus erosion.
#[derive(Debug, Clone, Copy)]
pub struct ThermalConfig {
    /// Number of relaxation iterations.
    pub iterations: u32,
    /// Angle of repose for loose talus/scree in degrees (typically `30..36`).
    pub talus_angle_deg: f32,
    /// Angle of repose for hard cliff bedrock in degrees (typically `44..56`).
    pub bedrock_angle_deg: f32,
    /// Slip transfer rate per iteration in `[0.05, 0.5]`.
    pub rate: f32,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            iterations: 80,
            talus_angle_deg: 33.0,
            bedrock_angle_deg: 48.0,
            rate: 0.35,
        }
    }
}

/// Runs strictly mass-conserving 8-neighbor thermal/talus erosion on CPU (multi-core).
/// Hard bedrock holds steeper dramatic cliffs, while weathered scree relaxes to the talus angle
/// forming sweeping fan aprons at cliff bases.
pub fn erode_thermal_cpu(hf: &mut HeightField, cfg: ThermalConfig) {
    if cfg.iterations == 0 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cell_m = hf.cell_size_m().max(0.25);
    let tileable = hf.scale.tileable;
    let tan_talus = cfg.talus_angle_deg.clamp(12.0, 75.0).to_radians().tan();
    let tan_rock = cfg.bedrock_angle_deg.clamp(20.0, 82.0).to_radians().tan();
    let rate = cfg.rate.clamp(0.02, 0.45);

    let mut transfer = vec![[0.0f32; 8]; n];

    for _iter in 0..cfg.iterations {
        let heights = hf.combined_heights();
        let sed_ref = &hf.sediment;
        let hard_ref = &hf.hardness;

        // Pass 1: compute strictly symmetric outflow budgets per cell
        par_for_each_row_mut(&mut transfer, w, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let h_self = heights[i];
                // Loose sediment slips at gentler talus angle; bare hard rock stands steeper
                let has_scree = (sed_ref[i] / (sed_ref[i] + 1.2)).clamp(0.0, 1.0);
                let rock_tan = tan_talus + (tan_rock - tan_talus) * hard_ref[i].clamp(0.0, 1.0);
                let eff_tan = rock_tan * (1.0 - has_scree) + tan_talus * has_scree;

                let mut excesses = [0.0f32; 8];
                let mut sum_excess = 0.0f32;
                let mut max_excess = 0.0f32;

                for (k, &(ox, oy, dist, _)) in OFFSETS_8.iter().enumerate() {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    if !tileable && (nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize) {
                        continue;
                    }
                    let (ux, uy) = if tileable {
                        (
                            nx.rem_euclid(w as isize) as usize,
                            ny.rem_euclid(h as isize) as usize,
                        )
                    } else {
                        (nx as usize, ny as usize)
                    };
                    let dh = h_self - heights[uy * w + ux];
                    let thresh = eff_tan * cell_m * dist;
                    if dh > thresh {
                        let ex = dh - thresh;
                        excesses[k] = ex;
                        sum_excess += ex;
                        if ex > max_excess {
                            max_excess = ex;
                        }
                    }
                }

                if sum_excess > 1e-6 {
                    let move_total = 0.5 * rate * max_excess;
                    for (dst, &ex) in out.iter_mut().zip(excesses.iter()) {
                        *dst = move_total * (ex / sum_excess);
                    }
                } else {
                    *out = [0.0; 8];
                }
            }
        });

        // Pass 2: apply outflows (erode bedrock/sediment) and inflows (deposit talus scree) — exact conservation!
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let out_sum: f32 = transfer[i].iter().sum();
                let mut in_sum = 0.0f32;
                for (k, &(ox, oy, _, _)) in OFFSETS_8.iter().enumerate() {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    if !tileable && (nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize) {
                        continue;
                    }
                    let (ux, uy) = if tileable {
                        (
                            nx.rem_euclid(w as isize) as usize,
                            ny.rem_euclid(h as isize) as usize,
                        )
                    } else {
                        (nx as usize, ny as usize)
                    };
                    in_sum += transfer[uy * w + ux][OPPOSITE_8[k]];
                }
                if out_sum > 0.0 {
                    // Exact mass removal: take from sediment first, then bedrock without hardness discount
                    // so total solid mass out == total talus mass in!
                    let from_sed = out_sum.min(hf.sediment[i]);
                    hf.sediment[i] -= from_sed;
                    hf.bedrock[i] -= out_sum - from_sed;
                    hf.wear[i] += out_sum;
                }
                if in_sum > 0.0 {
                    hf.deposit_cell(i, in_sum);
                }
            }
        }
    }
}

/// Configuration for Glacial Ice-Flow Abrasion & Moraine Deposition.
#[derive(Debug, Clone, Copy)]
pub struct GlacialConfig {
    /// Elevation threshold above which snow accumulates into glacial ice (meters).
    pub snowline_m: f32,
    /// Abrasion & plucking strength multiplier.
    pub strength: f32,
    /// Number of glacial creep & abrasion iterations.
    pub iterations: u32,
}

impl Default for GlacialConfig {
    fn default() -> Self {
        Self {
            snowline_m: 1500.0,
            strength: 0.78,
            iterations: 24,
        }
    }
}

/// Glacial abrasion & moraine deposition: carves wide parabolic U-shaped valleys above snowline
/// and deposits lateral/terminal moraines down-slope.
pub fn erode_glacial_cpu(hf: &mut HeightField, snowline_m: f32, strength: f32, iterations: u32) {
    if iterations == 0 || strength <= 0.0 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let cell_m = hf.cell_size_m().max(0.25);
    let tileable = hf.scale.tileable;
    let mut ice = vec![0.0f32; n];
    let mut ice_next = vec![0.0f32; n];
    let mut debris = vec![0.0f32; n];

    for _ in 0..iterations {
        let heights = hf.combined_heights();
        // Snow accumulation above snowline, ablation below
        for i in 0..n {
            let elev = heights[i];
            if elev > snowline_m {
                let acc = ((elev - snowline_m) / 600.0).clamp(0.0, 1.5) * 0.45;
                ice[i] = (ice[i] + acc).min(65.0);
            } else {
                let melt = ((snowline_m - elev) / 450.0).clamp(0.05, 1.8) * 0.55;
                let prev = ice[i];
                ice[i] = (ice[i] - melt).max(0.0);
                // Melting glacier drops moraine sediment
                if prev > 0.01 && debris[i] > 0.0 {
                    let drop = debris[i] * ((prev - ice[i]) / prev).clamp(0.0, 1.0);
                    debris[i] -= drop;
                    hf.deposit_cell(i, drop);
                }
            }
        }

        // Viscous ice creep downhill + abrasion proportional to ice thickness * slope^2
        ice_next.copy_from_slice(&ice);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if ice[i] < 0.05 {
                    continue;
                }
                let h_ice = heights[i] + ice[i];
                let mut best_k = None;
                let mut best_slope = 0.0f32;
                for (k, &(ox, oy, dist, _)) in OFFSETS_8.iter().enumerate() {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    if !tileable && (nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize) {
                        continue;
                    }
                    let (ux, uy) = hf.coord(nx, ny);
                    let ni = uy * w + ux;
                    let slope = (h_ice - (heights[ni] + ice[ni])) / (cell_m * dist);
                    if slope > best_slope {
                        best_slope = slope;
                        best_k = Some(k);
                    }
                }
                if let Some(k) = best_k {
                    let (ox, oy, _, _) = OFFSETS_8[k];
                    let (ux, uy) = hf.coord(x as isize + ox, y as isize + oy);
                    let ni = uy * w + ux;
                    let flow_frac = (best_slope * 0.35).clamp(0.0, 0.35);
                    let moved_ice = ice[i] * flow_frac;
                    ice_next[i] -= moved_ice;
                    ice_next[ni] += moved_ice;

                    let moved_deb = debris[i] * flow_frac;
                    debris[i] -= moved_deb;
                    debris[ni] += moved_deb;

                    // Glacial plucking & abrasion carves valley floors, spares razor arêtes
                    let abrade = (ice[i] * 0.008 * best_slope.min(1.2) * strength).min(1.2);
                    let cut = hf.erode_cell(i, abrade);
                    hf.glacial[i] += cut;
                    debris[ni] += cut * 0.85;
                }
            }
        }
        std::mem::swap(&mut ice, &mut ice_next);
    }

    for (i, &d) in debris.iter().enumerate() {
        if d > 1e-5 {
            hf.deposit_cell(i, d);
        }
    }
}

/// Configuration for Coastal Wave Cliff Undercutting & Beach Shoal Deposition.
#[derive(Debug, Clone, Copy)]
pub struct CoastalConfig {
    /// Vertical surf-zone band thickness above/below sea level in meters.
    pub wave_band_m: f32,
    /// Wave abrasion strength in `[0.05, 1.0]`.
    pub strength: f32,
    /// Number of shoreline abrasion passes.
    pub iterations: u32,
}

impl Default for CoastalConfig {
    fn default() -> Self {
        Self {
            wave_band_m: 26.0,
            strength: 0.72,
            iterations: 20,
        }
    }
}

/// Coastal wave abrasion: carves crisp sea cliffs along steep shorelines and redistributes
/// eroded beach sand across the shallow intertidal surf zone.
pub fn erode_coastal_cpu(hf: &mut HeightField, wave_band_m: f32, strength: f32, iterations: u32) {
    if iterations == 0 || strength <= 0.0 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let sea = hf.scale.sea_level_m;
    let band = wave_band_m.max(2.0);
    let str_c = strength.clamp(0.05, 1.0);

    for _ in 0..iterations {
        let heights = hf.combined_heights();
        let mut delta_sed = vec![0.0f32; w * h];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let z = heights[i];
                if z < sea - band * 1.2 || z > sea + band * 1.4 {
                    continue;
                }
                // Check proximity to open water
                let mut wet_neighbors = 0u32;
                let mut lowest_ni = i;
                let mut lowest_z = z;
                for &(ox, oy, _, _) in &OFFSETS_8 {
                    let ni = ((y as isize + oy) as usize) * w + ((x as isize + ox) as usize);
                    if heights[ni] < sea {
                        wet_neighbors += 1;
                    }
                    if heights[ni] < lowest_z {
                        lowest_z = heights[ni];
                        lowest_ni = ni;
                    }
                }
                if wet_neighbors == 0 {
                    continue;
                }
                let exposure = wet_neighbors as f32 / 8.0;
                if z > sea && z < sea + band {
                    // Wave notch erosion along shoreline; deposits beach sand just seaward
                    let cut = ((z - sea) * 0.14 * exposure * str_c).min(1.5);
                    let actual = hf.erode_cell(i, cut);
                    delta_sed[lowest_ni] += actual * 0.85;
                }
            }
        }
        for (i, &ds) in delta_sed.iter().enumerate() {
            if ds > 0.0 {
                hf.deposit_cell(i, ds);
            }
        }
    }
}

/// Configuration for Geomorphological Coastal Wave-Cut Cliff & Graded Beach Erosion (`coastal_erosion`).
#[derive(Debug, Clone, Copy)]
pub struct CoastalErosionConfig {
    /// Optional sea-level override in meters (`None` = use `hf.scale.sea_level_m`).
    pub sea_level: Option<f32>,
    /// Wave energy multiplier (`>= 0.05`, default `1.0`).
    pub wave_energy: f32,
    /// Characteristic beach & wave-cut surf-zone width in meters (default `80.0`).
    pub beach_width_m: f32,
    /// Cliff undercutting & steepening factor (`>= 0.3`, default `1.8`).
    pub cliff_steepness: f32,
    /// Number of coastal wave & longshore redistribution passes (default `8`).
    pub iterations: u32,
}

impl Default for CoastalErosionConfig {
    fn default() -> Self {
        Self {
            sea_level: None,
            wave_energy: 1.0,
            beach_width_m: 80.0,
            cliff_steepness: 1.8,
            iterations: 8,
        }
    }
}

/// Geomorphological coastal wave-cut cliff, platform & graded sandy beach solver:
/// - Steep headlands (`tan(beta) > 0.22`): wave abrasion carves a flat wave-cut platform near
///   `sea_level` and undercuts the cliff toe to steepen the sea-cliff face.
/// - Gentle embayments (`tan(beta) <= 0.22`): wave swash deposits mobilized sand toward a smooth
///   Bruun/Dean concave equilibrium sandy beach and shallow intertidal shoal.
#[inline(never)]
pub fn apply_coastal_erosion(hf: &mut HeightField, cfg: CoastalErosionConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 3 || h < 3 || cfg.iterations == 0 {
        return;
    }

    let sl = cfg.sea_level.unwrap_or(hf.scale.sea_level_m);
    let energy = cfg.wave_energy.clamp(0.05, 5.0);
    let beach_w = cfg.beach_width_m.clamp(5.0, 2000.0);
    let cliff_k = cfg.cliff_steepness.clamp(0.3, 6.0);
    let iters = cfg.iterations.min(64);
    let cell_m = hf.cell_size_m().max(0.25);
    let reach_m = (beach_w * 2.2).max(cell_m * 4.0);
    let diag_m = cell_m * std::f32::consts::SQRT_2;

    let mut sea_dist = vec![0.0f32; n];
    let mut land_dist = vec![0.0f32; n];
    let mut delta_cut = vec![0.0f32; n];
    let mut delta_dep = vec![0.0f32; n];

    let chamfer_dist = |dist: &mut [f32]| {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let mut d = dist[i];
                if x > 0 {
                    d = d.min(dist[i - 1] + cell_m);
                }
                if y > 0 {
                    d = d.min(dist[i - w] + cell_m);
                    if x > 0 {
                        d = d.min(dist[i - w - 1] + diag_m);
                    }
                    if x + 1 < w {
                        d = d.min(dist[i - w + 1] + diag_m);
                    }
                }
                dist[i] = d;
            }
        }
        for y in (0..h).rev() {
            for x in (0..w).rev() {
                let i = y * w + x;
                let mut d = dist[i];
                if x + 1 < w {
                    d = d.min(dist[i + 1] + cell_m);
                }
                if y + 1 < h {
                    d = d.min(dist[i + w] + cell_m);
                    if x > 0 {
                        d = d.min(dist[i + w - 1] + diag_m);
                    }
                    if x + 1 < w {
                        d = d.min(dist[i + w + 1] + diag_m);
                    }
                }
                dist[i] = d;
            }
        }
    };

    for _ in 0..iters {
        let heights = hf.combined_heights();
        for (i, &z) in heights.iter().enumerate() {
            let finite_z = if z.is_finite() { z } else { sl };
            if finite_z <= sl {
                sea_dist[i] = 0.0;
                land_dist[i] = reach_m * 2.0;
            } else {
                sea_dist[i] = reach_m * 2.0;
                land_dist[i] = 0.0;
            }
        }
        chamfer_dist(&mut sea_dist);
        chamfer_dist(&mut land_dist);

        delta_cut.fill(0.0);
        delta_dep.fill(0.0);

        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let z = heights[i];
                if !z.is_finite() {
                    continue;
                }
                let sd = sea_dist[i];
                let ld = land_dist[i];
                if sd > reach_m && ld > beach_w {
                    continue;
                }

                let gx = (heights[i + 1] - heights[i - 1]) / (2.0 * cell_m);
                let gy = (heights[i + w] - heights[i - w]) / (2.0 * cell_m);
                let tan_b = gx.hypot(gy);

                // Find steepest seaward neighbor for nearshore sand transport
                let mut sea_ni = i;
                let mut min_z = z;
                for &(ox, oy, _, _) in &OFFSETS_8 {
                    let ni = ((y as isize + oy) as usize) * w + ((x as isize + ox) as usize);
                    if heights[ni] < min_z {
                        min_z = heights[ni];
                        sea_ni = ni;
                    }
                }

                if z > sl && sd <= reach_m {
                    let elev_above = z - sl;
                    let platform_reach = (beach_w * 0.65).max(cell_m * 1.5);
                    let toe_max_h = (22.0 * energy * (0.6 + 0.4 * cliff_k)).max(6.0);

                    if tan_b > 0.22 {
                        // Steep rocky headland: carve wave-cut platform & undercut cliff toe
                        if sd <= platform_reach && elev_above < toe_max_h * 1.6 {
                            let target_platform = sl + 0.025 * sd;
                            let excess = (z - target_platform).max(0.0);
                            let prox = (1.0 - sd / platform_reach).clamp(0.0, 1.0);
                            let rate = (0.12 + 0.16 * prox) * energy.min(2.5) * (0.65 + 0.35 * cliff_k);
                            let cut = (excess * rate.min(0.45)).min(cell_m * 0.45 * energy);
                            delta_cut[i] += cut;
                            delta_dep[sea_ni] += cut * 0.45;
                        } else if sd > platform_reach * 0.8 && sd <= beach_w * 1.35 && elev_above < toe_max_h * 2.2 {
                            // Undercut lower cliff face to sharpen steepness without collapsing upper crest
                            let toe_w = (1.0 - (elev_above / (toe_max_h * 2.2))).clamp(0.0, 1.0);
                            let cut = (elev_above * 0.05 * toe_w * cliff_k * energy).min(cell_m * 0.25);
                            delta_cut[i] += cut;
                            delta_dep[sea_ni] += cut * 0.40;
                        }
                    } else if sd <= beach_w {
                        // Gentle embayment: Bruun/Dean concave sandy beach equilibrium grading
                        let u = (sd / beach_w).clamp(0.0, 1.0);
                        let eq_h = sl + 0.045 * beach_w * u.powf(0.85);
                        let diff = eq_h - z;
                        let swash_w = (1.0 - u).powf(0.6) * (0.14 * energy).clamp(0.04, 0.30);
                        if diff > 0.0 {
                            delta_dep[i] += (diff * swash_w).min(cell_m * 0.18);
                        } else {
                            let cut = ((-diff) * swash_w * 0.65).min(cell_m * 0.14);
                            delta_cut[i] += cut;
                            delta_dep[sea_ni] += cut * 0.80;
                        }
                    }
                } else if z <= sl && ld <= beach_w * 0.85 {
                    // Shallow intertidal shoal & submarine sandbar deposition
                    let u = (ld / (beach_w * 0.85)).clamp(0.0, 1.0);
                    let eq_sub = sl - 0.032 * beach_w * u.powf(0.85);
                    if z < eq_sub && z > sl - beach_w * 0.22 {
                        let dep = ((eq_sub - z) * (0.12 * energy).clamp(0.04, 0.28)).min(cell_m * 0.16);
                        delta_dep[i] += dep;
                    }
                }
            }
        }

        for i in 0..n {
            if delta_cut[i] > 0.0 {
                hf.erode_cell(i, delta_cut[i]);
            }
            if delta_dep[i] > 0.0 {
                hf.deposit_cell(i, delta_dep[i]);
            }
        }
    }
}

/// Configuration for Physical Glacial U-Shaped Valley, Cirque & Moraine Carving (`glacial_carve`).
#[derive(Debug, Clone, Copy)]
pub struct GlacialCarveConfig {
    /// Equilibrium snowline elevation in meters (`None` = auto `lo + 0.55 * relief`).
    pub snowline_m: Option<f32>,
    /// Ice accumulation & discharge multiplier (`>= 0.1`, default `1.0`).
    pub ice_depth: f32,
    /// Characteristic parabolic U-valley width in meters (default `140.0`).
    pub valley_width_m: f32,
    /// Strict maximum cumulative glacial incision depth in meters (default `100.0`).
    pub depth_m: f32,
    /// Lateral & terminal moraine deposition strength in `[0.0, 2.0]` (default `0.3`).
    pub moraine: f32,
    /// Number of glacial flow & parabolic widening passes (default `8`).
    pub iterations: u32,
}

impl Default for GlacialCarveConfig {
    fn default() -> Self {
        Self {
            snowline_m: None,
            ice_depth: 1.0,
            valley_width_m: 140.0,
            depth_m: 100.0,
            moraine: 0.3,
            iterations: 8,
        }
    }
}

/// Carves alpine V-shaped river valleys into classic Yosemite/fjord parabolic U-shaped glacial
/// troughs along ice-flow trunks originating above `snowline_m`, and deposits lateral/terminal
/// moraine ridges along the glacial margins & snout while strictly capping vertical incision at `depth_m`.
#[inline(never)]
pub fn apply_glacial_carve(hf: &mut HeightField, cfg: GlacialCarveConfig) {
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    if w < 4 || h < 4 || cfg.iterations == 0 || cfg.depth_m <= 0.0 {
        return;
    }

    let (lo_h, hi_h) = hf.elevation_range();
    let snowline = cfg
        .snowline_m
        .unwrap_or(lo_h + (hi_h - lo_h) * 0.55);
    let ice_mult = cfg.ice_depth.clamp(0.1, 5.0);
    let half_w_m = (cfg.valley_width_m * 0.5).clamp(8.0, 1500.0);
    let max_depth = cfg.depth_m.clamp(1.0, 1200.0);
    let moraine_k = cfg.moraine.clamp(0.0, 2.0);
    let iters = cfg.iterations.min(64);
    let cell_m = hf.cell_size_m().max(0.25);

    let r_cells = ((half_w_m / cell_m).ceil() as isize).clamp(1, 20);
    let moraine_r = ((half_w_m * 1.38 / cell_m).ceil() as isize).clamp(r_cells + 1, 26);

    // Precompute local kernel offsets for parabolic U-trough widening & lateral moraine ring
    let mut u_kernel: Vec<(isize, isize, f32)> = Vec::new();
    let mut m_kernel: Vec<(isize, isize, f32)> = Vec::new();
    for oy in -moraine_r..=moraine_r {
        for ox in -moraine_r..=moraine_r {
            let d_m = ((ox * ox + oy * oy) as f32).sqrt() * cell_m;
            let u = d_m / half_w_m;
            if u <= 1.0 {
                u_kernel.push((ox, oy, u));
            } else if u <= 1.38 {
                let w_m = 1.0 - ((u - 1.19).abs() / 0.19).clamp(0.0, 1.0);
                if w_m > 0.05 {
                    m_kernel.push((ox, oy, w_m));
                }
            }
        }
    }

    let mut total_cut = vec![0.0f32; n];
    let mut ice = vec![0.0f32; n];
    let mut order: Vec<usize> = (0..n).collect();
    let mut u_target = vec![f32::INFINITY; n];
    let mut moraine_dep = vec![0.0f32; n];
    let step_base = (max_depth / (iters as f32 * 1.25)).max(0.5);

    for _ in 0..iters {
        let heights = hf.combined_heights();
        // 1. Top-down elevation-sorted glacial ice accumulation & downhill valley concentration
        order.sort_unstable_by(|&a, &b| heights[b].total_cmp(&heights[a]));
        for (i, &z) in heights.iter().enumerate() {
            if z.is_finite() && z > snowline {
                ice[i] = ice_mult * (0.4 + ((z - snowline) / 220.0).min(2.5));
            } else {
                ice[i] = 0.0;
            }
        }
        for &i in &order {
            let ic = ice[i];
            if ic <= 0.02 {
                continue;
            }
            let x = i % w;
            let y = i / w;
            let z = heights[i];
            // Gradual ablation below snowline while keeping strong valley-tongue ice flux
            let retain = if z >= snowline {
                0.985
            } else {
                (0.965 - ((snowline - z) / 2200.0).clamp(0.0, 0.14)).max(0.80)
            };
            let flow_ice = ic * retain;
            let mut weights = [0.0f32; 8];
            let mut n_idx = [0usize; 8];
            let mut w_sum = 0.0f32;
            for (k, &(ox, oy, dist, _)) in OFFSETS_8.iter().enumerate() {
                let nx = x as isize + ox;
                let ny = y as isize + oy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                let dz = z - heights[ni];
                if dz > 1e-4 {
                    // Concentrated power-2 slope routing funnels ice cleanly into the valley trunk
                    let s = (dz / (dist * cell_m)).powi(2);
                    weights[k] = s;
                    n_idx[k] = ni;
                    w_sum += s;
                }
            }
            if w_sum > 0.0 {
                let inv = flow_ice / w_sum;
                for k in 0..8 {
                    if weights[k] > 0.0 {
                        ice[n_idx[k]] += weights[k] * inv;
                    }
                }
            }
        }

        // Compute characteristic trunk ice scale
        let max_ice = ice.iter().copied().fold(0.0f32, f32::max);
        if max_ice < 0.5 {
            break;
        }
        let trunk_thresh = (max_ice * 0.18).max(1.2);

        // 2. Carve parabolic U-shaped trough around active glacial trunk cells & deposit moraines
        u_target.fill(f32::INFINITY);
        moraine_dep.fill(0.0);

        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let ic = ice[i];
                if ic < trunk_thresh {
                    continue;
                }
                let z0 = heights[i];
                if !z0.is_finite() {
                    continue;
                }
                // Local steepest downhill unit direction `(fx, fy)` and longitudinal bed slope `s_long <= 0`
                let mut best_slope = 0.0f32;
                let mut fx = 0.0f32;
                let mut fy = 0.0f32;
                for &(ox, oy, dist, _) in &OFFSETS_8 {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                        continue;
                    }
                    let ni = (ny as usize) * w + (nx as usize);
                    let slp = (z0 - heights[ni]) / (dist * cell_m);
                    if slp > best_slope {
                        best_slope = slp;
                        fx = ox as f32 / dist;
                        fy = oy as f32 / dist;
                    }
                }
                let has_dir = best_slope > 1e-4;
                let s_long = -best_slope.min(0.6);

                let strength = ((ic / max_ice).sqrt() * ice_mult).clamp(0.25, 1.8);
                // Centerline deepens modestly while lower V-flanks are aggressively abraded to
                // the same broad parabolic U-floor (classic Yosemite/fjord V -> U widening).
                let base_drop = (step_base * 0.35 * strength).min(max_depth * 0.12);
                let wall_rise = (half_w_m * 0.22).max(base_drop * 1.2);
                for &(ox, oy, u_rad) in &u_kernel {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                        continue;
                    }
                    let (z_bed, u_perp) = if has_dir {
                        let along = ox as f32 * fx + oy as f32 * fy;
                        if along.abs() > 1.5 {
                            continue;
                        }
                        let across_m = (-ox as f32 * fy + oy as f32 * fx).abs() * cell_m;
                        let up = (across_m / half_w_m).min(1.0);
                        (z0 + along * cell_m * s_long, up)
                    } else {
                        (z0, u_rad)
                    };
                    let ni = (ny as usize) * w + (nx as usize);
                    let z_u = (z_bed - base_drop) + wall_rise * u_perp.powf(3.2);
                    if z_u < u_target[ni] {
                        u_target[ni] = z_u;
                    }
                }

                // Lateral & snout moraine deposition along the glacial rim
                if moraine_k > 0.0 {
                    let snout_boost = if z0 < snowline { 1.6 } else { 0.85 };
                    let dep_amt = (base_drop * 0.06 * moraine_k * snout_boost).min(cell_m * 0.18);
                    for &(ox, oy, wm) in &m_kernel {
                        let nx = x as isize + ox;
                        let ny = y as isize + oy;
                        if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                            continue;
                        }
                        let ni = (ny as usize) * w + (nx as usize);
                        let val = dep_amt * wm;
                        if val > moraine_dep[ni] {
                            moraine_dep[ni] = val;
                        }
                    }
                }
            }
        }

        // Apply strictly bounded U-trough incision & moraine ridge deposition
        for i in 0..n {
            if u_target[i].is_finite() && heights[i] > u_target[i] {
                let rem = (max_depth - total_cut[i]).max(0.0);
                if rem > 0.0 {
                    let cut = (heights[i] - u_target[i])
                        .min(step_base * 1.35)
                        .min(rem);
                    if cut > 0.0 {
                        let actual = hf.erode_cell(i, cut);
                        total_cut[i] += actual;
                        hf.glacial[i] += actual;
                    }
                }
            } else if moraine_dep[i] > 0.0 {
                hf.deposit_cell(i, moraine_dep[i]);
            }
        }
    }
}

/// Configuration for directional Aeolian (wind) erosion & leeward drift/dune deposition.
#[derive(Debug, Clone, Copy)]
pub struct WindConfig {
    /// Number of saltation & suspension passes.
    pub iterations: u32,
    /// Prevailing wind direction azimuth in degrees (`0` = +X east, `90` = +Y south).
    pub azimuth_deg: f32,
    /// Erosion/saltation strength in `[0.05, 1.0]`.
    pub strength: f32,
    /// Step transport distance in grid cells per iteration (e.g. `1.2..2.8`).
    pub carry_cells: f32,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self {
            iterations: 35,
            azimuth_deg: 315.0,
            strength: 0.35,
            carry_cells: 1.6,
        }
    }
}

/// Mass-conserving directional Aeolian (wind) erosion:
/// Scours exposed windward crests/canyon walls (yardangs & sharp arêtes) and deposits
/// streamlined saltation drifts/dunes/snow cornices in sheltered leeward wakes.
pub fn erode_wind_cpu(hf: &mut HeightField, cfg: WindConfig) {
    if cfg.iterations == 0 || cfg.strength <= 0.0 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let n = w * h;
    let sea = hf.scale.sea_level_m;
    let cell_m = hf.cell_size_m().max(0.25);
    let tileable = hf.scale.tileable;

    let rad = cfg.azimuth_deg.to_radians();
    let wx = rad.cos();
    let wy = rad.sin();
    let step_cells = cfg.carry_cells.clamp(0.8, 3.5);
    let str_c = cfg.strength.clamp(0.02, 1.0);
    let max_lift = (cell_m * 0.08 * str_c).max(0.05);

    let mut delta_out = vec![0.0f32; n];
    let mut delta_in = vec![0.0f32; n];

    for _ in 0..cfg.iterations {
        let heights = hf.combined_heights();
        delta_out.fill(0.0);
        delta_in.fill(0.0);

        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let z = heights[i];
                if z <= sea + 1.0 || hf.lake[i] > 0.3 {
                    continue;
                }
                let nrm = hf.normal_at(x, y);
                // Windward facing intensity (positive when surface faces INTO the incoming wind)
                let windward = -(nrm[0] * wx + nrm[2] * wy);
                if windward <= 0.04 {
                    continue;
                }
                // Upwind elevation check: exposed peaks experience stronger shear than sheltered valleys
                let ux = x as isize - (wx * 3.0).round() as isize;
                let uy = y as isize - (wy * 3.0).round() as isize;
                let (cux, cuy) = hf.coord(ux, uy);
                let shelter = ((heights[cuy * w + cux] - z) / (3.0 * cell_m)).clamp(0.0, 1.0);
                let exposure = (1.0 - shelter) * windward;
                if exposure <= 0.02 {
                    continue;
                }

                // Lift soft sediment easily, abrade rock slowly according to hardness
                let hard = hf.hardness[i].clamp(0.08, 0.98);
                let lift = (exposure * max_lift * (1.0 - 0.55 * hard)).min(max_lift);
                if lift <= 1e-5 {
                    continue;
                }

                // Deposit downwind into bilinearly distributed destination cells (strictly mass-conserving!)
                let dx_f = x as f32 + wx * step_cells;
                let dy_f = y as f32 + wy * step_cells;
                if !tileable
                    && (dx_f < 0.0 || dx_f >= (w - 1) as f32 || dy_f < 0.0 || dy_f >= (h - 1) as f32)
                {
                    continue;
                }
                let (x0, x1, tx) = if tileable {
                    let rx = dx_f.rem_euclid(w as f32);
                    let ix = rx.floor() as usize % w;
                    (ix, (ix + 1) % w, rx - rx.floor())
                } else {
                    let ix = dx_f.floor() as usize;
                    (ix, (ix + 1).min(w - 1), dx_f - ix as f32)
                };
                let (y0, y1, ty) = if tileable {
                    let ry = dy_f.rem_euclid(h as f32);
                    let iy = ry.floor() as usize % h;
                    (iy, (iy + 1) % h, ry - ry.floor())
                } else {
                    let iy = dy_f.floor() as usize;
                    (iy, (iy + 1).min(h - 1), dy_f - iy as f32)
                };

                delta_out[i] += lift;
                delta_in[y0 * w + x0] += lift * (1.0 - tx) * (1.0 - ty);
                delta_in[y0 * w + x1] += lift * tx * (1.0 - ty);
                delta_in[y1 * w + x0] += lift * (1.0 - tx) * ty;
                delta_in[y1 * w + x1] += lift * tx * ty;
            }
        }

        for i in 0..n {
            let out_m = delta_out[i];
            if out_m > 0.0 {
                let from_sed = out_m.min(hf.sediment[i]);
                hf.sediment[i] -= from_sed;
                hf.bedrock[i] -= out_m - from_sed;
                hf.wear[i] += out_m;
            }
            let in_m = delta_in[i];
            if in_m > 0.0 {
                hf.deposit_cell(i, in_m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn thermal_erosion_strictly_conserves_solid_mass() {
        let mut hf = HeightField::new(64, 64, WorldScale {
            world_size_m: 1024.0,
            max_elevation_m: 1200.0,
            sea_level_m: -100.0,
            tileable: true,
        });
        apply_ridged(&mut hf, FractalParams::default(), 2.4, 1100.0, BlendMode::Replace);
        let vol_before = hf.total_solid_volume_m3();
        erode_thermal_cpu(&mut hf, ThermalConfig {
            iterations: 40,
            talus_angle_deg: 30.0,
            bedrock_angle_deg: 36.0,
            rate: 0.35,
        });
        let vol_after = hf.total_solid_volume_m3();
        let rel_err = (vol_after - vol_before).abs() / vol_before.abs().max(1.0);
        assert!(rel_err < 1e-4, "mass drift too large: before={vol_before} after={vol_after} rel={rel_err}");
        assert_eq!(hf.count_non_finite(), 0);
        assert!(hf.deposition.iter().copied().sum::<f32>() > 1.0);
    }

    #[test]
    fn shallow_water_and_droplet_erosion_remain_finite_and_carve_relief() {
        let mut hf = HeightField::new(64, 64, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1800.0, BlendMode::Replace);
        erode_shallow_water_cpu(&mut hf, ShallowWaterConfig {
            iterations: 45,
            ..ShallowWaterConfig::default()
        });
        erode_droplets_cpu(&mut hf, DropletConfig {
            droplets: 8_000,
            ..DropletConfig::default()
        });
        assert_eq!(hf.count_non_finite(), 0);
        let total_wear: f32 = hf.wear.iter().copied().sum();
        let total_dep: f32 = hf.deposition.iter().copied().sum();
        assert!(total_wear > 10.0, "expected noticeable wear, got {total_wear}");
        assert!(total_dep > 5.0, "expected noticeable deposition, got {total_dep}");
    }

    #[test]
    fn glacial_and_coastal_erosion_modify_target_zones() {
        let mut hf = HeightField::new(48, 48, WorldScale {
            world_size_m: 2048.0,
            max_elevation_m: 2000.0,
            sea_level_m: 400.0,
            tileable: false,
        });
        apply_ridged(&mut hf, FractalParams::default(), 2.0, 1800.0, BlendMode::Replace);
        erode_glacial_cpu(&mut hf, 1100.0, 0.8, 25);
        erode_coastal_cpu(&mut hf, 45.0, 0.6, 15);
        assert_eq!(hf.count_non_finite(), 0);
        assert!(hf.glacial.iter().copied().sum::<f32>() > 0.1);
    }

    #[test]
    fn wind_erosion_conserves_mass_and_sculpts_leeward_drift() {
        let mut hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 1024.0,
                max_elevation_m: 1200.0,
                sea_level_m: -100.0,
                tileable: true,
            },
        );
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 900.0, BlendMode::Replace);
        let vol0 = hf.total_solid_volume_m3();
        erode_wind_cpu(
            &mut hf,
            WindConfig {
                iterations: 25,
                azimuth_deg: 315.0,
                strength: 0.65,
                carry_cells: 1.8,
            },
        );
        let vol1 = hf.total_solid_volume_m3();
        let rel = (vol1 - vol0).abs() / vol0.abs().max(1.0);
        assert!(rel < 1e-4, "wind erosion mass drift {rel}");
        assert_eq!(hf.count_non_finite(), 0);
        assert!(hf.deposition.iter().copied().sum::<f32>() > 1.0);
    }

    #[test]
    fn coastal_erosion_cuts_steep_cliff_platform_and_deposits_graded_beach() {
        // 65x65 coast: y < 22 open sea, y >= 22 rising shore:
        // Left half (x < 32): steep rocky headland (~32° slope); Right half (x >= 32): gentle embayment (~6° slope).
        let scale = WorldScale {
            world_size_m: 1280.0, // cell_m = 20m
            max_elevation_m: 500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let dy_m = (y as f32 - 22.0) * 20.0;
            for x in 0..65 {
                let i = hf.idx(x, y);
                if x < 32 {
                    // Steep headland: drops below sea for y < 22, rises sharply at 0.62 m/m for y >= 22
                    hf.bedrock[i] = if dy_m <= 0.0 { dy_m * 0.35 } else { dy_m * 0.62 };
                } else {
                    // Gentle sheltered embayment: shallow bay & low 0.025 m/m shoreline
                    hf.bedrock[i] = if dy_m <= 0.0 { dy_m * 0.12 - 2.0 } else { dy_m * 0.025 };
                }
            }
        }

        let cliff_toe_before = hf.elevation(14, 24);
        let max_cliff_slope_before = (22..34)
            .map(|y| hf.slope_rad(14, y).to_degrees())
            .fold(0.0f32, f32::max);
        let bay_sed_before: f32 = (20..28)
            .map(|y| hf.sediment[hf.idx(48, y)])
            .sum();

        apply_coastal_erosion(
            &mut hf,
            CoastalErosionConfig {
                sea_level: Some(0.0),
                wave_energy: 1.4,
                beach_width_m: 100.0,
                cliff_steepness: 2.0,
                iterations: 10,
            },
        );

        assert_eq!(hf.count_non_finite(), 0);
        let cliff_toe_after = hf.elevation(14, 24);
        let max_cliff_slope_after = (22..34)
            .map(|y| hf.slope_rad(14, y).to_degrees())
            .fold(0.0f32, f32::max);
        let bay_sed_after: f32 = (20..28)
            .map(|y| hf.sediment[hf.idx(48, y)])
            .sum();

        assert!(
            cliff_toe_after < cliff_toe_before - 2.0,
            "expected wave-cut platform lowering at headland toe: before={cliff_toe_before:.2} after={cliff_toe_after:.2}"
        );
        assert!(
            max_cliff_slope_after > max_cliff_slope_before + 1.0,
            "expected steepened sea cliff face: before={max_cliff_slope_before:.2}° after={max_cliff_slope_after:.2}°"
        );
        assert!(
            bay_sed_after > bay_sed_before + 1.0,
            "expected graded sandy beach sediment deposition in gentle bay: before={bay_sed_before:.2} after={bay_sed_after:.2}"
        );
    }

    #[test]
    fn glacial_carve_widens_v_valley_into_u_trough_caps_depth_and_deposits_moraine() {
        // Sharp V-shaped river valley descending from y=0 (snowfield) to y=64 (ablation zone)
        let scale = WorldScale {
            world_size_m: 1280.0, // 65x65 => cell_m = 20m
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut hf = HeightField::new(65, 65, scale);
        for y in 0..65 {
            let floor_z = 480.0 - (y as f32) * 3.5;
            for x in 0..65 {
                let dx_m = (x as f32 - 32.0).abs() * 20.0;
                let i = hf.idx(x, y);
                hf.bedrock[i] = floor_z + 0.55 * dx_m;
            }
        }
        let before = hf.combined_heights();

        // Count V-valley floor cells within +12m of centerline at mid-valley y=36
        let zc_before = hf.elevation(32, 36);
        let width_before = (0..65)
            .filter(|&x| hf.elevation(x, 36) <= zc_before + 12.0)
            .count();

        let max_depth = 60.0f32;
        apply_glacial_carve(
            &mut hf,
            GlacialCarveConfig {
                snowline_m: Some(360.0),
                ice_depth: 1.4,
                valley_width_m: 180.0,
                depth_m: max_depth,
                moraine: 0.35,
                iterations: 8,
            },
        );
        assert_eq!(hf.count_non_finite(), 0);

        let after = hf.combined_heights();
        let max_drop = before
            .iter()
            .zip(after.iter())
            .map(|(&b, &a)| (b - a).max(0.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_drop > 10.0 && max_drop <= max_depth + 1e-2,
            "glacial incision ({max_drop:.2}m) must carve noticeably and stay strictly <= {max_depth}m"
        );

        let zc_after = hf.elevation(32, 36);
        let width_after = (0..65)
            .filter(|&x| hf.elevation(x, 36) <= zc_after + 12.0)
            .count();
        assert!(
            width_after >= width_before + 3,
            "glacial_carve must widen V-valley ({width_before} cells) into broad U-trough ({width_after} cells)"
        );

        let total_moraine: f32 = hf.sediment.iter().copied().sum();
        assert!(total_moraine > 5.0, "expected lateral/terminal moraine deposition, got {total_moraine}");
    }
}
