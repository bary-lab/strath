//! Cross-platform `wgpu` Compute GPU erosion engine (Metal / Vulkan / DX12) with
//! automatic transparent fallback to the multi-core CPU reference solvers.

use crate::erosion::{
    CoastalConfig, DropletConfig, GlacialConfig, ShallowWaterConfig, ThermalConfig, WindConfig,
    erode_coastal_cpu, erode_droplets_cpu, erode_glacial_cpu, erode_shallow_water_cpu,
    erode_thermal_cpu, erode_wind_cpu,
};
use crate::field::HeightField;

/// Execution backend preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Auto,
    Gpu,
    Cpu,
}

/// Summary of the active compute device.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub is_gpu: bool,
    pub name: String,
    pub backend: String,
    pub max_storage_buffer_bytes: u64,
}

/// A sequence of consecutive GPU-accelerable erosion operations executed in a single
/// VRAM-resident session (1 upload + N chained WGSL passes + 1 readback, zero intermediate host copies).
/// Covers 100% of `strath`'s 6 multi-physics erosion kernels.
#[derive(Debug, Clone, Copy)]
pub enum GpuErosionOp {
    ShallowWater(ShallowWaterConfig),
    Droplets(DropletConfig),
    Thermal(ThermalConfig),
    Wind(WindConfig),
    Glacial(GlacialConfig),
    Coastal(CoastalConfig),
}

#[cfg(feature = "gpu")]
mod wgpu_impl {
    use super::*;
    use std::sync::OnceLock;
    use wgpu::util::DeviceExt;

    struct GpuContext {
        device: wgpu::Device,
        queue: wgpu::Queue,
        info: DeviceInfo,
        sw_bgl: wgpu::BindGroupLayout,
        sw_p_rain_flux: wgpu::ComputePipeline,
        sw_p_erode: wgpu::ComputePipeline,
        sw_p_advect: wgpu::ComputePipeline,
        sw_p_settle: wgpu::ComputePipeline,
        th_bgl: wgpu::BindGroupLayout,
        th_p_flux: wgpu::ComputePipeline,
        th_p_apply: wgpu::ComputePipeline,
        dr_bgl: wgpu::BindGroupLayout,
        dr_p_sim: wgpu::ComputePipeline,
        dr_p_resolve: wgpu::ComputePipeline,
        wi_bgl: wgpu::BindGroupLayout,
        wi_p_compute: wgpu::ComputePipeline,
        wi_p_apply: wgpu::ComputePipeline,
        gl_bgl: wgpu::BindGroupLayout,
        gl_p_init: wgpu::ComputePipeline,
        gl_p_accum: wgpu::ComputePipeline,
        gl_p_flow: wgpu::ComputePipeline,
        gl_p_resolve: wgpu::ComputePipeline,
        gl_p_settle: wgpu::ComputePipeline,
        co_bgl: wgpu::BindGroupLayout,
        co_p_erode: wgpu::ComputePipeline,
        co_p_apply: wgpu::ComputePipeline,
    }

    static GPU_CTX: OnceLock<Option<GpuContext>> = OnceLock::new();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SwUniforms {
        width: u32,
        height: u32,
        tileable: u32,
        orographic: u32,
        dt: f32,
        rain_rate: f32,
        evaporation: f32,
        pipe_accel: f32,
        cell_m: f32,
        sea_level: f32,
        elev_lo: f32,
        elev_span: f32,
        capacity: f32,
        erosion_rate: f32,
        deposition_rate: f32,
        min_slope: f32,
        max_step_cut: f32,
        _pad0: f32,
        _pad1: f32,
        _pad2: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ThermalUniforms {
        width: u32,
        height: u32,
        tileable: u32,
        _pad0: u32,
        cell_m: f32,
        tan_talus: f32,
        tan_rock: f32,
        rate: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DropletUniforms {
        width: u32,
        height: u32,
        tileable: u32,
        droplet_count: u32,
        max_lifetime: u32,
        radius: i32,
        seed_lo: u32,
        seed_hi: u32,
        cell_m: f32,
        sea_level: f32,
        inertia: f32,
        capacity: f32,
        min_slope: f32,
        erode_speed: f32,
        deposit_speed: f32,
        evaporate_speed: f32,
        gravity: f32,
        batch_offset: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WindUniforms {
        width: u32,
        height: u32,
        tileable: u32,
        _pad0: u32,
        wx: f32,
        wy: f32,
        step_cells: f32,
        max_lift: f32,
        cell_m: f32,
        sea_level: f32,
        upwind_dx: i32,
        upwind_dy: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GlacialUniforms {
        width: u32,
        height: u32,
        tileable: u32,
        _pad0: u32,
        cell_m: f32,
        snowline_m: f32,
        strength: f32,
        _pad1: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CoastalUniforms {
        width: u32,
        height: u32,
        _pad0: u32,
        _pad1: u32,
        sea_level: f32,
        wave_band_m: f32,
        strength: f32,
        _pad2: f32,
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    impl SwUniforms {
        fn to_bytes(self) -> Vec<u8> {
            words_to_bytes(&[
                self.width,
                self.height,
                self.tileable,
                self.orographic,
                self.dt.to_bits(),
                self.rain_rate.to_bits(),
                self.evaporation.to_bits(),
                self.pipe_accel.to_bits(),
                self.cell_m.to_bits(),
                self.sea_level.to_bits(),
                self.elev_lo.to_bits(),
                self.elev_span.to_bits(),
                self.capacity.to_bits(),
                self.erosion_rate.to_bits(),
                self.deposition_rate.to_bits(),
                self.min_slope.to_bits(),
                self.max_step_cut.to_bits(),
                self._pad0.to_bits(),
                self._pad1.to_bits(),
                self._pad2.to_bits(),
            ])
        }
    }

    impl ThermalUniforms {
        fn to_bytes(self) -> Vec<u8> {
            words_to_bytes(&[
                self.width,
                self.height,
                self.tileable,
                self._pad0,
                self.cell_m.to_bits(),
                self.tan_talus.to_bits(),
                self.tan_rock.to_bits(),
                self.rate.to_bits(),
            ])
        }
    }

    impl DropletUniforms {
        fn to_bytes(self) -> Vec<u8> {
            words_to_bytes(&[
                self.width,
                self.height,
                self.tileable,
                self.droplet_count,
                self.max_lifetime,
                self.radius as u32,
                self.seed_lo,
                self.seed_hi,
                self.cell_m.to_bits(),
                self.sea_level.to_bits(),
                self.inertia.to_bits(),
                self.capacity.to_bits(),
                self.min_slope.to_bits(),
                self.erode_speed.to_bits(),
                self.deposit_speed.to_bits(),
                self.evaporate_speed.to_bits(),
                self.gravity.to_bits(),
                self.batch_offset,
                self._pad0,
                self._pad1,
            ])
        }
    }

    impl WindUniforms {
        fn to_bytes(self) -> Vec<u8> {
            words_to_bytes(&[
                self.width,
                self.height,
                self.tileable,
                self._pad0,
                self.wx.to_bits(),
                self.wy.to_bits(),
                self.step_cells.to_bits(),
                self.max_lift.to_bits(),
                self.cell_m.to_bits(),
                self.sea_level.to_bits(),
                self.upwind_dx as u32,
                self.upwind_dy as u32,
            ])
        }
    }

    impl GlacialUniforms {
        fn to_bytes(self) -> Vec<u8> {
            words_to_bytes(&[
                self.width,
                self.height,
                self.tileable,
                self._pad0,
                self.cell_m.to_bits(),
                self.snowline_m.to_bits(),
                self.strength.to_bits(),
                self._pad1.to_bits(),
            ])
        }
    }

    impl CoastalUniforms {
        fn to_bytes(self) -> Vec<u8> {
            words_to_bytes(&[
                self.width,
                self.height,
                self._pad0,
                self._pad1,
                self.sea_level.to_bits(),
                self.wave_band_m.to_bits(),
                self.strength.to_bits(),
                self._pad2.to_bits(),
            ])
        }
    }

    fn vec4_slice_to_bytes(slice: &[[f32; 4]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(slice.len() * 16);
        for v in slice {
            for f in v {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out
    }

    const SHALLOW_WATER_WGSL: &str = r#"
struct SwParams {
    width: u32,
    height: u32,
    tileable: u32,
    orographic: u32,
    dt: f32,
    rain_rate: f32,
    evaporation: f32,
    pipe_accel: f32,
    cell_m: f32,
    sea_level: f32,
    elev_lo: f32,
    elev_span: f32,
    capacity: f32,
    erosion_rate: f32,
    deposition_rate: f32,
    min_slope: f32,
    max_step_cut: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> p: SwParams;
// state_a: (bedrock, sediment, water, susp_sed)
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
// state_b: (hardness, wear, deposition, avg_water)
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;
// flux_card: (L, R, U, D)
@group(0) @binding(3) var<storage, read_write> flux_card: array<vec4<f32>>;
// flux_diag: (UL, UR, DL, DR)
@group(0) @binding(4) var<storage, read_write> flux_diag: array<vec4<f32>>;
// vel_tmp: (vx, vy, next_water, next_susp)
@group(0) @binding(5) var<storage, read_write> vel_tmp: array<vec4<f32>>;

fn wrap_i(v: i32, n: u32) -> u32 {
    let ni = i32(n);
    var r = v % ni;
    if (r < 0) { r = r + ni; }
    return u32(r);
}

fn total_h_at(x: i32, y: i32, self_h: f32, self_d: f32) -> f32 {
    let w = i32(p.width);
    let h = i32(p.height);
    if (p.tileable == 0u && (x < 0 || x >= w || y < 0 || y >= h)) {
        return self_h - max(self_d * 0.5, 0.0);
    }
    let ux = wrap_i(x, p.width);
    let uy = wrap_i(y, p.height);
    let s = state_a[uy * p.width + ux];
    return s.x + s.y + s.z;
}

@compute @workgroup_size(16, 16, 1)
fn sw_rain_and_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    var s = state_a[idx];
    let z = s.x + s.y;
    if (z > p.sea_level - 2.0) {
        var oro = 1.0;
        if (p.orographic != 0u) {
            oro = 0.65 + 0.70 * clamp((z - p.elev_lo) / max(p.elev_span, 1.0), 0.0, 1.0);
        }
        s.z = s.z + p.rain_rate * p.dt * oro;
    } else {
        s.z = s.z * 0.85;
    }
    state_a[idx] = s;

    let d_self = s.z;
    if (d_self <= 1e-7) {
        flux_card[idx] = vec4<f32>(0.0);
        flux_diag[idx] = vec4<f32>(0.0);
        return;
    }
    let h_self = z + d_self;
    let xi = i32(gid.x);
    let yi = i32(gid.y);

    var fc = flux_card[idx];
    var fd = flux_diag[idx];
    let pa = p.pipe_accel;
    let diag_scale = 0.5; // weight (1/sqrt2) / dist (sqrt2) = 0.5

    fc.x = max(0.0, fc.x * 0.92 + pa * (h_self - total_h_at(xi - 1, yi, h_self, d_self)));
    fc.y = max(0.0, fc.y * 0.92 + pa * (h_self - total_h_at(xi + 1, yi, h_self, d_self)));
    fc.z = max(0.0, fc.z * 0.92 + pa * (h_self - total_h_at(xi, yi - 1, h_self, d_self)));
    fc.w = max(0.0, fc.w * 0.92 + pa * (h_self - total_h_at(xi, yi + 1, h_self, d_self)));

    fd.x = max(0.0, fd.x * 0.92 + pa * diag_scale * (h_self - total_h_at(xi - 1, yi - 1, h_self, d_self)));
    fd.y = max(0.0, fd.y * 0.92 + pa * diag_scale * (h_self - total_h_at(xi + 1, yi - 1, h_self, d_self)));
    fd.z = max(0.0, fd.z * 0.92 + pa * diag_scale * (h_self - total_h_at(xi - 1, yi + 1, h_self, d_self)));
    fd.w = max(0.0, fd.w * 0.92 + pa * diag_scale * (h_self - total_h_at(xi + 1, yi + 1, h_self, d_self)));

    let sum_f = fc.x + fc.y + fc.z + fc.w + fd.x + fd.y + fd.z + fd.w;
    if (sum_f > 1e-8) {
        let k = min(1.0, d_self / (sum_f * p.dt));
        fc = fc * k;
        fd = fd * k;
    }
    flux_card[idx] = fc;
    flux_diag[idx] = fd;
}

fn neighbor_flux_card(x: i32, y: i32) -> vec4<f32> {
    let w = i32(p.width);
    let h = i32(p.height);
    if (p.tileable == 0u && (x < 0 || x >= w || y < 0 || y >= h)) {
        return vec4<f32>(0.0);
    }
    return flux_card[wrap_i(y, p.height) * p.width + wrap_i(x, p.width)];
}

fn neighbor_flux_diag(x: i32, y: i32) -> vec4<f32> {
    let w = i32(p.width);
    let h = i32(p.height);
    if (p.tileable == 0u && (x < 0 || x >= w || y < 0 || y >= h)) {
        return vec4<f32>(0.0);
    }
    return flux_diag[wrap_i(y, p.height) * p.width + wrap_i(x, p.width)];
}

fn solid_h_at(x: i32, y: i32) -> f32 {
    let w = i32(p.width);
    let h = i32(p.height);
    var ux: u32;
    var uy: u32;
    if (p.tileable != 0u) {
        ux = wrap_i(x, p.width);
        uy = wrap_i(y, p.height);
    } else {
        ux = u32(clamp(x, 0, w - 1));
        uy = u32(clamp(y, 0, h - 1));
    }
    let s = state_a[uy * p.width + ux];
    return s.x + s.y;
}

@compute @workgroup_size(16, 16, 1)
fn sw_water_vel_erode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let xi = i32(gid.x);
    let yi = i32(gid.y);

    let fc = flux_card[idx];
    let fd = flux_diag[idx];
    let out_sum = fc.x + fc.y + fc.z + fc.w + fd.x + fd.y + fd.z + fd.w;

    // Inflows from 8 neighbors' opposite pipes
    let in_l = neighbor_flux_card(xi - 1, yi).y;
    let in_r = neighbor_flux_card(xi + 1, yi).x;
    let in_u = neighbor_flux_card(xi, yi - 1).w;
    let in_d = neighbor_flux_card(xi, yi + 1).z;

    let in_ul = neighbor_flux_diag(xi - 1, yi - 1).w;
    let in_ur = neighbor_flux_diag(xi + 1, yi - 1).z;
    let in_dl = neighbor_flux_diag(xi - 1, yi + 1).y;
    let in_dr = neighbor_flux_diag(xi + 1, yi + 1).x;

    let in_sum = in_l + in_r + in_u + in_d + in_ul + in_ur + in_dl + in_dr;
    var s = state_a[idx];
    var b = state_b[idx];
    let d_old = s.z;
    let d_new = max(0.0, d_old + p.dt * (in_sum - out_sum));
    let d_avg = max(0.5 * (d_old + d_new), 1e-4);

    let inv_s2 = 0.70710678;
    let qx = (fc.y - in_r) - (fc.x - in_l)
        + inv_s2 * ((fd.y - in_ur) + (fd.w - in_dr) - (fd.x - in_ul) - (fd.z - in_dl));
    let qy = (fc.w - in_d) - (fc.z - in_u)
        + inv_s2 * ((fd.z - in_dl) + (fd.w - in_dr) - (fd.x - in_ul) - (fd.y - in_ur));
    let vx = clamp(0.5 * qx / d_avg, -4.0, 4.0);
    let vy = clamp(0.5 * qy / d_avg, -4.0, 4.0);

    var susp = s.w;
    let z = s.x + s.y;
    if (z < p.sea_level - 3.0) {
        let settle = susp * 0.45;
        susp = susp - settle;
        s.y = s.y + settle;
        b.z = b.z + settle;
    } else {
        let dhdx = (solid_h_at(xi + 1, yi) - solid_h_at(xi - 1, yi)) / (2.0 * p.cell_m);
        let dhdy = (solid_h_at(xi, yi + 1) - solid_h_at(xi, yi - 1)) / (2.0 * p.cell_m);
        let gl = sqrt(dhdx * dhdx + dhdy * dhdy);
        let sin_a = max(gl / sqrt(1.0 + gl * gl), p.min_slope);
        let speed = sqrt(vx * vx + vy * vy);
        let depth_factor = min(d_new / (d_new + 0.05), 1.0) / (1.0 + pow(d_new * 0.72, 2.0));
        let cap = p.capacity * sin_a * speed * depth_factor;

        if (cap > susp) {
            let req = min((cap - susp) * p.erosion_rate, p.max_step_cut);
            let from_sed = min(req, s.y);
            s.y = s.y - from_sed;
            let rem = req - from_sed;
            let hard = clamp(b.x, 0.05, 0.98);
            let from_rock = rem * (1.0 - 0.78 * hard);
            s.x = s.x - from_rock;
            let actual = from_sed + from_rock;
            b.y = b.y + actual;
            susp = susp + actual;
        } else {
            let dep = min((susp - cap) * p.deposition_rate, susp);
            susp = susp - dep;
            s.y = s.y + dep;
            b.z = b.z + dep;
        }
    }

    state_a[idx] = vec4<f32>(s.x, s.y, s.z, s.w);
    state_b[idx] = b;
    vel_tmp[idx] = vec4<f32>(vx, vy, d_new, susp);
}

@compute @workgroup_size(16, 16, 1)
fn sw_advect_evap(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let vt = vel_tmp[idx];
    let px = f32(gid.x) - vt.x * p.dt * 2.5;
    let py = f32(gid.y) - vt.y * p.dt * 2.5;

    let wf = f32(p.width);
    let hf = f32(p.height);
    var x0: u32; var x1: u32; var tx: f32;
    var y0: u32; var y1: u32; var ty: f32;

    if (p.tileable != 0u) {
        let wx = px - floor(px / wf) * wf;
        x0 = u32(floor(wx)) % p.width;
        x1 = (x0 + 1u) % p.width;
        tx = wx - floor(wx);
        let wy = py - floor(py / hf) * hf;
        y0 = u32(floor(wy)) % p.height;
        y1 = (y0 + 1u) % p.height;
        ty = wy - floor(wy);
    } else {
        let cx = clamp(px, 0.0, wf - 1.0001);
        x0 = u32(floor(cx));
        x1 = min(x0 + 1u, p.width - 1u);
        tx = cx - floor(cx);
        let cy = clamp(py, 0.0, hf - 1.0001);
        y0 = u32(floor(cy));
        y1 = min(y0 + 1u, p.height - 1u);
        ty = cy - floor(cy);
    }

    let s00 = vel_tmp[y0 * p.width + x0].w;
    let s10 = vel_tmp[y0 * p.width + x1].w;
    let s01 = vel_tmp[y1 * p.width + x0].w;
    let s11 = vel_tmp[y1 * p.width + x1].w;
    let adv_s = max(0.0, s00 * (1.0 - tx) * (1.0 - ty)
        + s10 * tx * (1.0 - ty)
        + s01 * (1.0 - tx) * ty
        + s11 * tx * ty);

    let evap_keep = clamp(1.0 - p.evaporation * p.dt * 8.0, 0.5, 0.999);
    let w_next = vt.z * evap_keep;

    var s = state_a[idx];
    s.z = w_next;
    s.w = adv_s;
    state_a[idx] = s;

    var b = state_b[idx];
    b.w = b.w * 0.96 + w_next * 0.04;
    state_b[idx] = b;
}

@compute @workgroup_size(16, 16, 1)
fn sw_settle(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    var s = state_a[idx];
    var b = state_b[idx];
    if (s.w > 1e-6) {
        s.y = s.y + s.w;
        b.z = b.z + s.w;
        s.w = 0.0;
        state_a[idx] = s;
        state_b[idx] = b;
    }
}
"#;

    const THERMAL_WGSL: &str = r#"
struct ThParams {
    width: u32,
    height: u32,
    tileable: u32,
    _pad0: u32,
    cell_m: f32,
    tan_talus: f32,
    tan_rock: f32,
    rate: f32,
};

@group(0) @binding(0) var<uniform> p: ThParams;
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> flux_card: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> flux_diag: array<vec4<f32>>;

fn wrap_i(v: i32, n: u32) -> u32 {
    let ni = i32(n);
    var r = v % ni;
    if (r < 0) { r = r + ni; }
    return u32(r);
}

fn excess_to(x: i32, y: i32, h_self: f32, eff_tan: f32, dist: f32) -> f32 {
    let w = i32(p.width);
    let h = i32(p.height);
    if (p.tileable == 0u && (x < 0 || x >= w || y < 0 || y >= h)) {
        return 0.0;
    }
    let s = state_a[wrap_i(y, p.height) * p.width + wrap_i(x, p.width)];
    let dh = h_self - (s.x + s.y);
    let thresh = eff_tan * p.cell_m * dist;
    return max(0.0, dh - thresh);
}

@compute @workgroup_size(16, 16, 1)
fn thermal_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let s = state_a[idx];
    let b = state_b[idx];
    let h_self = s.x + s.y;
    let has_scree = clamp(s.y / (s.y + 1.2), 0.0, 1.0);
    let rock_tan = p.tan_talus + (p.tan_rock - p.tan_talus) * clamp(b.x, 0.0, 1.0);
    let eff_tan = rock_tan * (1.0 - has_scree) + p.tan_talus * has_scree;

    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let s2 = 1.41421356;

    let el = excess_to(xi - 1, yi, h_self, eff_tan, 1.0);
    let er = excess_to(xi + 1, yi, h_self, eff_tan, 1.0);
    let eu = excess_to(xi, yi - 1, h_self, eff_tan, 1.0);
    let ed = excess_to(xi, yi + 1, h_self, eff_tan, 1.0);

    let eul = excess_to(xi - 1, yi - 1, h_self, eff_tan, s2);
    let eur = excess_to(xi + 1, yi - 1, h_self, eff_tan, s2);
    let edl = excess_to(xi - 1, yi + 1, h_self, eff_tan, s2);
    let edr = excess_to(xi + 1, yi + 1, h_self, eff_tan, s2);

    let sum_e = el + er + eu + ed + eul + eur + edl + edr;
    let max_e = max(max(max(el, er), max(eu, ed)), max(max(eul, eur), max(edl, edr)));
    if (sum_e > 1e-6) {
        let scale = 0.5 * p.rate * max_e / sum_e;
        flux_card[idx] = vec4<f32>(el, er, eu, ed) * scale;
        flux_diag[idx] = vec4<f32>(eul, eur, edl, edr) * scale;
    } else {
        flux_card[idx] = vec4<f32>(0.0);
        flux_diag[idx] = vec4<f32>(0.0);
    }
}

fn nf_card(x: i32, y: i32) -> vec4<f32> {
    let w = i32(p.width);
    let h = i32(p.height);
    if (p.tileable == 0u && (x < 0 || x >= w || y < 0 || y >= h)) {
        return vec4<f32>(0.0);
    }
    return flux_card[wrap_i(y, p.height) * p.width + wrap_i(x, p.width)];
}

fn nf_diag(x: i32, y: i32) -> vec4<f32> {
    let w = i32(p.width);
    let h = i32(p.height);
    if (p.tileable == 0u && (x < 0 || x >= w || y < 0 || y >= h)) {
        return vec4<f32>(0.0);
    }
    return flux_diag[wrap_i(y, p.height) * p.width + wrap_i(x, p.width)];
}

@compute @workgroup_size(16, 16, 1)
fn thermal_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let fc = flux_card[idx];
    let fd = flux_diag[idx];
    let out_sum = fc.x + fc.y + fc.z + fc.w + fd.x + fd.y + fd.z + fd.w;
    let in_sum = nf_card(xi - 1, yi).y + nf_card(xi + 1, yi).x
        + nf_card(xi, yi - 1).w + nf_card(xi, yi + 1).z
        + nf_diag(xi - 1, yi - 1).w + nf_diag(xi + 1, yi - 1).z
        + nf_diag(xi - 1, yi + 1).y + nf_diag(xi + 1, yi + 1).x;

    var s = state_a[idx];
    var b = state_b[idx];
    if (out_sum > 0.0) {
        let from_sed = min(out_sum, s.y);
        s.y = s.y - from_sed;
        s.x = s.x - (out_sum - from_sed);
        b.y = b.y + out_sum;
    }
    if (in_sum > 0.0) {
        s.y = s.y + in_sum;
        b.z = b.z + in_sum;
    }
    state_a[idx] = s;
    state_b[idx] = b;
}
"#;

    const DROPLET_WGSL: &str = r#"
struct DrParams {
    width: u32,
    height: u32,
    tileable: u32,
    droplet_count: u32,
    max_lifetime: u32,
    radius: i32,
    seed_lo: u32,
    seed_hi: u32,
    cell_m: f32,
    sea_level: f32,
    inertia: f32,
    capacity: f32,
    min_slope: f32,
    erode_speed: f32,
    deposit_speed: f32,
    evaporate_speed: f32,
    gravity: f32,
    batch_offset: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> p: DrParams;
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;
// Fixed-point atomic deltas (SCALE = 8192.0 per meter):
// delta_bed: signed bedrock/sediment net elevation delta
// delta_wear: accumulated erosion wear
// delta_dep: accumulated deposition
@group(0) @binding(3) var<storage, read_write> delta_h: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> delta_wear: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> delta_dep: array<atomic<i32>>;

const FP_SCALE: f32 = 8192.0;
const INV_FP_SCALE: f32 = 0.0001220703125;

fn pcg_hash(v_in: u32) -> u32 {
    var s = v_in * 747796405u + 2891336453u;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    *state = pcg_hash(*state);
    return f32(*state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn wrap_u(v: i32, n: u32) -> u32 {
    let ni = i32(n);
    var r = v % ni;
    if (r < 0) { r = r + ni; }
    return u32(r);
}

fn height_at_idx(ux: u32, uy: u32) -> f32 {
    let i = uy * p.width + ux;
    let s = state_a[i];
    let dh = f32(atomicLoad(&delta_h[i])) * INV_FP_SCALE;
    return s.x + s.y + dh;
}

fn sample_hg(fx: f32, fy: f32) -> vec3<f32> {
    let wf = f32(p.width);
    let hf = f32(p.height);
    var x0: u32; var x1: u32; var tx: f32;
    var y0: u32; var y1: u32; var ty: f32;
    if (p.tileable != 0u) {
        let wx = fx - floor(fx / wf) * wf;
        x0 = u32(floor(wx)) % p.width;
        x1 = (x0 + 1u) % p.width;
        tx = wx - floor(wx);
        let wy = fy - floor(fy / hf) * hf;
        y0 = u32(floor(wy)) % p.height;
        y1 = (y0 + 1u) % p.height;
        ty = wy - floor(wy);
    } else {
        let cx = clamp(fx, 0.0, wf - 1.0001);
        x0 = u32(floor(cx));
        x1 = min(x0 + 1u, p.width - 1u);
        tx = cx - floor(cx);
        let cy = clamp(fy, 0.0, hf - 1.0001);
        y0 = u32(floor(cy));
        y1 = min(y0 + 1u, p.height - 1u);
        ty = cy - floor(cy);
    }
    let h00 = height_at_idx(x0, y0);
    let h10 = height_at_idx(x1, y0);
    let h01 = height_at_idx(x0, y1);
    let h11 = height_at_idx(x1, y1);
    let h = h00 * (1.0 - tx) * (1.0 - ty)
        + h10 * tx * (1.0 - ty)
        + h01 * (1.0 - tx) * ty
        + h11 * tx * ty;
    let inv_c = 1.0 / max(p.cell_m, 0.01);
    let gx = ((h10 - h00) * (1.0 - ty) + (h11 - h01) * ty) * inv_c;
    let gy = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) * inv_c;
    return vec3<f32>(h, gx, gy);
}

@compute @workgroup_size(256, 1, 1)
fn droplet_sim(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= p.droplet_count) { return; }
    var rng = pcg_hash((tid + p.batch_offset) ^ p.seed_lo ^ (p.seed_hi * 2654435761u));

    let wf = f32(p.width - 1u);
    let hf = f32(p.height - 1u);
    var px = 1.0 + rand01(&rng) * (wf - 2.001);
    var py = 1.0 + rand01(&rng) * (hf - 2.001);
    var dir_x = 0.0;
    var dir_y = 0.0;
    var speed = 1.0;
    var water = 1.0;
    var sed = 0.0;

    let rad = clamp(p.radius, 1, 6);
    let rad_f = f32(rad);
    var brush_norm = 0.0;
    for (var dy = -rad; dy <= rad; dy = dy + 1) {
        for (var dx = -rad; dx <= rad; dx = dx + 1) {
            let d = sqrt(f32(dx * dx + dy * dy));
            if (d < rad_f) {
                brush_norm = brush_norm + (1.0 - d / rad_f);
            }
        }
    }
    let inv_bnorm = 1.0 / max(brush_norm, 1e-4);

    for (var step = 0u; step < p.max_lifetime; step = step + 1u) {
        let hg = sample_hg(px, py);
        let h_old = hg.x;
        if (h_old < p.sea_level - 2.0) { break; }

        dir_x = dir_x * p.inertia - hg.y * (1.0 - p.inertia);
        dir_y = dir_y * p.inertia - hg.z * (1.0 - p.inertia);
        let dlen = sqrt(dir_x * dir_x + dir_y * dir_y);
        if (dlen > 1e-6) {
            dir_x = dir_x / dlen;
            dir_y = dir_y / dlen;
        } else {
            let ang = rand01(&rng) * 6.2831853;
            dir_x = cos(ang);
            dir_y = sin(ang);
        }

        var nx = px + dir_x;
        var ny = py + dir_y;
        if (p.tileable != 0u) {
            nx = nx - floor(nx / f32(p.width)) * f32(p.width);
            ny = ny - floor(ny / f32(p.height)) * f32(p.height);
        } else {
            if (nx < 1.0 || nx >= wf - 1.0 || ny < 1.0 || ny >= hf - 1.0) {
                break;
            }
        }

        let h_new = sample_hg(nx, ny).x;
        let delta_elev = h_new - h_old;
        let slope_drop = max(-delta_elev / max(p.cell_m, 0.01), p.min_slope);
        let cap = slope_drop * speed * water * p.capacity * p.cell_m * 0.28;

        let ix = u32(floor(px)) % p.width;
        let iy = u32(floor(py)) % p.height;
        let tx = px - floor(px);
        let ty = py - floor(py);

        if (sed > cap || delta_elev > 0.0) {
            var to_dep = 0.0;
            if (delta_elev > 0.0) {
                to_dep = min(delta_elev, sed);
            } else {
                to_dep = (sed - cap) * p.deposit_speed;
            }
            sed = sed - to_dep;
            let x1 = select(min(ix + 1u, p.width - 1u), (ix + 1u) % p.width, p.tileable != 0u);
            let y1 = select(min(iy + 1u, p.height - 1u), (iy + 1u) % p.height, p.tileable != 0u);
            let d00 = i32(round(to_dep * (1.0 - tx) * (1.0 - ty) * FP_SCALE));
            let d10 = i32(round(to_dep * tx * (1.0 - ty) * FP_SCALE));
            let d01 = i32(round(to_dep * (1.0 - tx) * ty * FP_SCALE));
            let d11 = i32(round(to_dep * tx * ty * FP_SCALE));
            let i00 = iy * p.width + ix;
            let i10 = iy * p.width + x1;
            let i01 = y1 * p.width + ix;
            let i11 = y1 * p.width + x1;
            if (d00 != 0) { atomicAdd(&delta_h[i00], d00); atomicAdd(&delta_dep[i00], d00); }
            if (d10 != 0) { atomicAdd(&delta_h[i10], d10); atomicAdd(&delta_dep[i10], d10); }
            if (d01 != 0) { atomicAdd(&delta_h[i01], d01); atomicAdd(&delta_dep[i01], d01); }
            if (d11 != 0) { atomicAdd(&delta_h[i11], d11); atomicAdd(&delta_dep[i11], d11); }
        } else {
            let to_erode = min((cap - sed) * p.erode_speed, max(-delta_elev * 0.95, 0.0));
            if (to_erode > 1e-5) {
                var actual = 0.0;
                for (var dy = -rad; dy <= rad; dy = dy + 1) {
                    for (var dx = -rad; dx <= rad; dx = dx + 1) {
                        let d = sqrt(f32(dx * dx + dy * dy));
                        if (d >= rad_f) { continue; }
                        let cx = i32(ix) + dx;
                        let cy = i32(iy) + dy;
                        if (p.tileable == 0u && (cx < 0 || cx >= i32(p.width) || cy < 0 || cy >= i32(p.height))) {
                            continue;
                        }
                        let ux = wrap_u(cx, p.width);
                        let uy = wrap_u(cy, p.height);
                        let ci = uy * p.width + ux;
                        let hard = clamp(state_b[ci].x, 0.05, 0.98);
                        let w_brush = (1.0 - d / rad_f) * inv_bnorm;
                        let cut = to_erode * w_brush * (1.0 - 0.65 * hard);
                        let fp_cut = i32(round(cut * FP_SCALE));
                        if (fp_cut > 0) {
                            atomicAdd(&delta_h[ci], -fp_cut);
                            atomicAdd(&delta_wear[ci], fp_cut);
                            actual = actual + f32(fp_cut) * INV_FP_SCALE;
                        }
                    }
                }
                sed = sed + actual;
            }
        }

        speed = min(8.0, sqrt(max(0.05, speed * speed + (-delta_elev / max(p.cell_m, 0.01)) * p.gravity)));
        water = water * (1.0 - p.evaporate_speed);
        if (water < 0.015) { break; }
        px = nx;
        py = ny;
    }
}

@compute @workgroup_size(16, 16, 1)
fn droplet_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let i = gid.y * p.width + gid.x;
    let dh = f32(atomicLoad(&delta_h[i])) * INV_FP_SCALE;
    let dw = f32(atomicLoad(&delta_wear[i])) * INV_FP_SCALE;
    let dd = f32(atomicLoad(&delta_dep[i])) * INV_FP_SCALE;
    var s = state_a[i];
    var b = state_b[i];
    if (dh >= 0.0) {
        s.y = s.y + dh;
    } else {
        let cut = -dh;
        let from_sed = min(cut, s.y);
        s.y = s.y - from_sed;
        s.x = s.x - (cut - from_sed);
    }
    b.y = b.y + max(0.0, dw);
    b.z = b.z + max(0.0, dd);
    state_a[i] = s;
    state_b[i] = b;
    atomicStore(&delta_h[i], 0);
    atomicStore(&delta_wear[i], 0);
    atomicStore(&delta_dep[i], 0);
}
"#;

    const WIND_WGSL: &str = r#"
struct WindParams {
    width: u32,
    height: u32,
    tileable: u32,
    _pad0: u32,
    wx: f32,
    wy: f32,
    step_cells: f32,
    max_lift: f32,
    cell_m: f32,
    sea_level: f32,
    upwind_dx: i32,
    upwind_dy: i32,
};

@group(0) @binding(0) var<uniform> p: WindParams;
// state_a: (bedrock, sediment, water, susp)
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
// state_b: (hardness, wear, deposition, avg_water)
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;
// state_c: (glacial, lake, ice, debris)
@group(0) @binding(3) var<storage, read_write> state_c: array<vec4<f32>>;
// Strictly mass-conserving fixed-point deltas (65536 = 1 meter, ~0.015 mm precision)
@group(0) @binding(4) var<storage, read_write> delta_out: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> delta_in: array<atomic<i32>>;

const WIND_FP_SCALE: f32 = 65536.0;
const WIND_INV_FP_SCALE: f32 = 0.0000152587890625;

fn coord_u(v: i32, n: u32) -> u32 {
    if (p.tileable != 0u) {
        let ni = i32(n);
        var r = v % ni;
        if (r < 0) { r = r + ni; }
        return u32(r);
    }
    return u32(clamp(v, 0, i32(n) - 1));
}

fn elev_at(x: i32, y: i32) -> f32 {
    let ux = coord_u(x, p.width);
    let uy = coord_u(y, p.height);
    let s = state_a[uy * p.width + ux];
    return s.x + s.y;
}

@compute @workgroup_size(16, 16, 1)
fn wind_compute(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let s = state_a[idx];
    let z = s.x + s.y;
    let lake = state_c[idx].y;
    if (z <= p.sea_level + 1.0 || lake > 0.3) { return; }

    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let dx_span = select(2.0 * p.cell_m, p.cell_m, p.tileable == 0u && (gid.x == 0u || gid.x == p.width - 1u));
    let dy_span = select(2.0 * p.cell_m, p.cell_m, p.tileable == 0u && (gid.y == 0u || gid.y == p.height - 1u));
    let dhdx = (elev_at(xi + 1, yi) - elev_at(xi - 1, yi)) / max(dx_span, 1e-4);
    let dhdz = (elev_at(xi, yi + 1) - elev_at(xi, yi - 1)) / max(dy_span, 1e-4);
    let n_len = max(sqrt(dhdx * dhdx + 1.0 + dhdz * dhdz), 1e-8);
    let nx = -dhdx / n_len;
    let nz = -dhdz / n_len;

    let windward = -(nx * p.wx + nz * p.wy);
    if (windward <= 0.04) { return; }

    let h_up = elev_at(xi + p.upwind_dx, yi + p.upwind_dy);
    let shelter = clamp((h_up - z) / (3.0 * p.cell_m), 0.0, 1.0);
    let exposure = (1.0 - shelter) * windward;
    if (exposure <= 0.02) { return; }

    let hard = clamp(state_b[idx].x, 0.08, 0.98);
    let lift = min(exposure * p.max_lift * (1.0 - 0.55 * hard), p.max_lift);
    if (lift <= 1e-5) { return; }

    let dx_f = f32(gid.x) + p.wx * p.step_cells;
    let dy_f = f32(gid.y) + p.wy * p.step_cells;
    let wf = f32(p.width);
    let hf = f32(p.height);
    if (p.tileable == 0u && (dx_f < 0.0 || dx_f >= wf - 1.0 || dy_f < 0.0 || dy_f >= hf - 1.0)) {
        return;
    }

    var x0: u32; var x1: u32; var tx: f32;
    var y0: u32; var y1: u32; var ty: f32;
    if (p.tileable != 0u) {
        let rx = dx_f - floor(dx_f / wf) * wf;
        x0 = u32(floor(rx)) % p.width;
        x1 = (x0 + 1u) % p.width;
        tx = rx - floor(rx);
        let ry = dy_f - floor(dy_f / hf) * hf;
        y0 = u32(floor(ry)) % p.height;
        y1 = (y0 + 1u) % p.height;
        ty = ry - floor(ry);
    } else {
        x0 = u32(floor(dx_f));
        x1 = min(x0 + 1u, p.width - 1u);
        tx = dx_f - floor(dx_f);
        y0 = u32(floor(dy_f));
        y1 = min(y0 + 1u, p.height - 1u);
        ty = dy_f - floor(dy_f);
    }

    let q00 = i32(round(lift * (1.0 - tx) * (1.0 - ty) * WIND_FP_SCALE));
    let q10 = i32(round(lift * tx * (1.0 - ty) * WIND_FP_SCALE));
    let q01 = i32(round(lift * (1.0 - tx) * ty * WIND_FP_SCALE));
    let q11 = i32(round(lift * tx * ty * WIND_FP_SCALE));
    let q_tot = q00 + q10 + q01 + q11;
    if (q_tot > 0) {
        atomicAdd(&delta_out[idx], q_tot);
        if (q00 != 0) { atomicAdd(&delta_in[y0 * p.width + x0], q00); }
        if (q10 != 0) { atomicAdd(&delta_in[y0 * p.width + x1], q10); }
        if (q01 != 0) { atomicAdd(&delta_in[y1 * p.width + x0], q01); }
        if (q11 != 0) { atomicAdd(&delta_in[y1 * p.width + x1], q11); }
    }
}

@compute @workgroup_size(16, 16, 1)
fn wind_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let out_q = atomicLoad(&delta_out[idx]);
    let in_q = atomicLoad(&delta_in[idx]);
    atomicStore(&delta_out[idx], 0);
    atomicStore(&delta_in[idx], 0);

    if (out_q == 0 && in_q == 0) { return; }
    var s = state_a[idx];
    var b = state_b[idx];
    let out_m = f32(out_q) * WIND_INV_FP_SCALE;
    if (out_m > 0.0) {
        let from_sed = min(out_m, s.y);
        s.y = s.y - from_sed;
        s.x = s.x - (out_m - from_sed);
        b.y = b.y + out_m;
    }
    let in_m = f32(in_q) * WIND_INV_FP_SCALE;
    if (in_m > 0.0) {
        s.y = s.y + in_m;
        b.z = b.z + in_m;
    }
    state_a[idx] = s;
    state_b[idx] = b;
}
"#;

    const GLACIAL_WGSL: &str = r#"
struct GlacialParams {
    width: u32,
    height: u32,
    tileable: u32,
    _pad0: u32,
    cell_m: f32,
    snowline_m: f32,
    strength: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> p: GlacialParams;
// state_a: (bedrock, sediment, water, susp)
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
// state_b: (hardness, wear, deposition, avg_water)
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;
// state_c: (glacial, lake, ice, debris)
@group(0) @binding(3) var<storage, read_write> state_c: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> delta_ice: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> delta_deb: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> delta_cut: array<atomic<i32>>;

const GL_FP_SCALE: f32 = 8192.0;
const GL_INV_FP_SCALE: f32 = 0.0001220703125;

fn wrap_u(v: i32, n: u32) -> u32 {
    let ni = i32(n);
    var r = v % ni;
    if (r < 0) { r = r + ni; }
    return u32(r);
}

@compute @workgroup_size(16, 16, 1)
fn glacial_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    var c = state_c[idx];
    c.z = 0.0;
    c.w = 0.0;
    state_c[idx] = c;
    atomicStore(&delta_ice[idx], 0);
    atomicStore(&delta_deb[idx], 0);
    atomicStore(&delta_cut[idx], 0);
}

@compute @workgroup_size(16, 16, 1)
fn glacial_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    var s = state_a[idx];
    var b = state_b[idx];
    var c = state_c[idx];
    let elev = s.x + s.y;

    if (elev > p.snowline_m) {
        let acc = clamp((elev - p.snowline_m) / 600.0, 0.0, 1.5) * 0.45;
        c.z = min(c.z + acc, 65.0);
    } else {
        let melt = clamp((p.snowline_m - elev) / 450.0, 0.05, 1.8) * 0.55;
        let prev = c.z;
        c.z = max(c.z - melt, 0.0);
        if (prev > 0.01 && c.w > 0.0) {
            let drop = c.w * clamp((prev - c.z) / prev, 0.0, 1.0);
            c.w = c.w - drop;
            s.y = s.y + drop;
            b.z = b.z + drop;
            state_a[idx] = s;
            state_b[idx] = b;
        }
    }
    state_c[idx] = c;
}

@compute @workgroup_size(16, 16, 1)
fn glacial_flow(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let c = state_c[idx];
    let ice = c.z;
    if (ice < 0.05) { return; }

    let s = state_a[idx];
    let h_ice = s.x + s.y + ice;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let w_i = i32(p.width);
    let h_i = i32(p.height);

    let oxs = array<i32, 8>(-1, 1, 0, 0, -1, 1, -1, 1);
    let oys = array<i32, 8>(0, 0, -1, 1, -1, -1, 1, 1);
    let dists = array<f32, 8>(1.0, 1.0, 1.0, 1.0, 1.41421356, 1.41421356, 1.41421356, 1.41421356);

    var best_ni: u32 = idx;
    var best_slope: f32 = 0.0;
    var found: bool = false;

    for (var k = 0u; k < 8u; k = k + 1u) {
        let nx = xi + oxs[k];
        let ny = yi + oys[k];
        if (p.tileable == 0u && (nx < 0 || nx >= w_i || ny < 0 || ny >= h_i)) {
            continue;
        }
        let ux = select(u32(nx), wrap_u(nx, p.width), p.tileable != 0u);
        let uy = select(u32(ny), wrap_u(ny, p.height), p.tileable != 0u);
        let ni = uy * p.width + ux;
        let ns = state_a[ni];
        let nc = state_c[ni];
        let slope = (h_ice - (ns.x + ns.y + nc.z)) / (p.cell_m * dists[k]);
        if (slope > best_slope) {
            best_slope = slope;
            best_ni = ni;
            found = true;
        }
    }

    if (!found) { return; }

    let flow_frac = clamp(best_slope * 0.35, 0.0, 0.35);
    let q_ice = i32(round(ice * flow_frac * GL_FP_SCALE));
    let q_deb = i32(round(c.w * flow_frac * GL_FP_SCALE));

    let abrade = min(ice * 0.008 * min(best_slope, 1.2) * p.strength, 1.2);
    let from_sed = min(abrade, s.y);
    let hard = clamp(state_b[idx].x, 0.05, 0.98);
    let from_rock = (abrade - from_sed) * (1.0 - 0.78 * hard);
    let cut = from_sed + from_rock;
    let q_cut = i32(round(abrade * GL_FP_SCALE));
    let q_deb_cut = i32(round(cut * 0.85 * GL_FP_SCALE));

    if (q_ice != 0) {
        atomicAdd(&delta_ice[idx], -q_ice);
        atomicAdd(&delta_ice[best_ni], q_ice);
    }
    if (q_deb != 0) {
        atomicAdd(&delta_deb[idx], -q_deb);
        atomicAdd(&delta_deb[best_ni], q_deb);
    }
    if (q_deb_cut != 0) {
        atomicAdd(&delta_deb[best_ni], q_deb_cut);
    }
    if (q_cut > 0) {
        atomicStore(&delta_cut[idx], q_cut);
    }
}

@compute @workgroup_size(16, 16, 1)
fn glacial_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let d_ice = f32(atomicLoad(&delta_ice[idx])) * GL_INV_FP_SCALE;
    let d_deb = f32(atomicLoad(&delta_deb[idx])) * GL_INV_FP_SCALE;
    let abrade = f32(atomicLoad(&delta_cut[idx])) * GL_INV_FP_SCALE;
    atomicStore(&delta_ice[idx], 0);
    atomicStore(&delta_deb[idx], 0);
    atomicStore(&delta_cut[idx], 0);

    var c = state_c[idx];
    c.z = max(0.0, c.z + d_ice);
    c.w = max(0.0, c.w + d_deb);

    if (abrade > 0.0) {
        var s = state_a[idx];
        var b = state_b[idx];
        let from_sed = min(abrade, s.y);
        s.y = s.y - from_sed;
        let hard = clamp(b.x, 0.05, 0.98);
        let from_rock = (abrade - from_sed) * (1.0 - 0.78 * hard);
        s.x = s.x - from_rock;
        let actual = from_sed + from_rock;
        b.y = b.y + actual;
        c.x = c.x + actual;
        state_a[idx] = s;
        state_b[idx] = b;
    }
    state_c[idx] = c;
}

@compute @workgroup_size(16, 16, 1)
fn glacial_settle(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    var c = state_c[idx];
    if (c.w > 1e-5) {
        var s = state_a[idx];
        var b = state_b[idx];
        s.y = s.y + c.w;
        b.z = b.z + c.w;
        state_a[idx] = s;
        state_b[idx] = b;
    }
    c.z = 0.0;
    c.w = 0.0;
    state_c[idx] = c;
}
"#;

    const COASTAL_WGSL: &str = r#"
struct CoastalParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    sea_level: f32,
    wave_band_m: f32,
    strength: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> p: CoastalParams;
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> delta_cut: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> delta_dep: array<atomic<i32>>;

const CO_FP_SCALE: f32 = 32768.0;
const CO_INV_FP_SCALE: f32 = 0.000030517578125;

@compute @workgroup_size(16, 16, 1)
fn coastal_erode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u || gid.x >= p.width - 1u || gid.y == 0u || gid.y >= p.height - 1u) {
        return;
    }
    let idx = gid.y * p.width + gid.x;
    let s = state_a[idx];
    let z = s.x + s.y;
    if (z < p.sea_level - p.wave_band_m * 1.2 || z > p.sea_level + p.wave_band_m * 1.4) {
        return;
    }

    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let oxs = array<i32, 8>(-1, 1, 0, 0, -1, 1, -1, 1);
    let oys = array<i32, 8>(0, 0, -1, 1, -1, -1, 1, 1);

    var wet_neighbors: u32 = 0u;
    var lowest_ni: u32 = idx;
    var lowest_z: f32 = z;

    for (var k = 0u; k < 8u; k = k + 1u) {
        let ni = u32(yi + oys[k]) * p.width + u32(xi + oxs[k]);
        let ns = state_a[ni];
        let nz = ns.x + ns.y;
        if (nz < p.sea_level) {
            wet_neighbors = wet_neighbors + 1u;
        }
        if (nz < lowest_z) {
            lowest_z = nz;
            lowest_ni = ni;
        }
    }

    if (wet_neighbors == 0u) { return; }
    if (z > p.sea_level && z < p.sea_level + p.wave_band_m) {
        let exposure = f32(wet_neighbors) / 8.0;
        let cut = min((z - p.sea_level) * 0.14 * exposure * p.strength, 1.5);
        let from_sed = min(cut, s.y);
        let hard = clamp(state_b[idx].x, 0.05, 0.98);
        let from_rock = (cut - from_sed) * (1.0 - 0.78 * hard);
        let actual = from_sed + from_rock;
        let q_cut = i32(round(cut * CO_FP_SCALE));
        let q_dep = i32(round(actual * 0.85 * CO_FP_SCALE));
        if (q_cut > 0) {
            atomicStore(&delta_cut[idx], q_cut);
        }
        if (q_dep > 0) {
            atomicAdd(&delta_dep[lowest_ni], q_dep);
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn coastal_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) { return; }
    let idx = gid.y * p.width + gid.x;
    let q_cut = atomicLoad(&delta_cut[idx]);
    let q_dep = atomicLoad(&delta_dep[idx]);
    atomicStore(&delta_cut[idx], 0);
    atomicStore(&delta_dep[idx], 0);

    if (q_cut == 0 && q_dep == 0) { return; }
    var s = state_a[idx];
    var b = state_b[idx];
    let cut = f32(q_cut) * CO_INV_FP_SCALE;
    if (cut > 0.0) {
        let from_sed = min(cut, s.y);
        s.y = s.y - from_sed;
        let hard = clamp(b.x, 0.05, 0.98);
        let from_rock = (cut - from_sed) * (1.0 - 0.78 * hard);
        s.x = s.x - from_rock;
        b.y = b.y + from_sed + from_rock;
    }
    let dep = f32(q_dep) * CO_INV_FP_SCALE;
    if (dep > 0.0) {
        s.y = s.y + dep;
        b.z = b.z + dep;
    }
    state_a[idx] = s;
    state_b[idx] = b;
}
"#;

    fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn init_context() -> Option<GpuContext> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;

        let a_info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("strath-gpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .ok()?;

        let sw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strath-sw-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHALLOW_WATER_WGSL.into()),
        });
        let sw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sw-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
            ],
        });
        let sw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sw-pl"),
            bind_group_layouts: &[Some(&sw_bgl)],
            immediate_size: 0,
        });
        let make_cp = |pl: &wgpu::PipelineLayout, m: &wgpu::ShaderModule, ep: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(pl),
                module: m,
                entry_point: Some(ep),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let sw_p_rain_flux = make_cp(&sw_pl, &sw_mod, "sw_rain_and_flux");
        let sw_p_erode = make_cp(&sw_pl, &sw_mod, "sw_water_vel_erode");
        let sw_p_advect = make_cp(&sw_pl, &sw_mod, "sw_advect_evap");
        let sw_p_settle = make_cp(&sw_pl, &sw_mod, "sw_settle");

        let th_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strath-th-wgsl"),
            source: wgpu::ShaderSource::Wgsl(THERMAL_WGSL.into()),
        });
        let th_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("th-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
            ],
        });
        let th_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("th-pl"),
            bind_group_layouts: &[Some(&th_bgl)],
            immediate_size: 0,
        });
        let th_p_flux = make_cp(&th_pl, &th_mod, "thermal_flux");
        let th_p_apply = make_cp(&th_pl, &th_mod, "thermal_apply");

        let dr_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strath-dr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(DROPLET_WGSL.into()),
        });
        let dr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dr-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
            ],
        });
        let dr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dr-pl"),
            bind_group_layouts: &[Some(&dr_bgl)],
            immediate_size: 0,
        });
        let dr_p_sim = make_cp(&dr_pl, &dr_mod, "droplet_sim");
        let dr_p_resolve = make_cp(&dr_pl, &dr_mod, "droplet_resolve");

        let wi_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strath-wi-wgsl"),
            source: wgpu::ShaderSource::Wgsl(WIND_WGSL.into()),
        });
        let wi_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wi-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
            ],
        });
        let wi_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wi-pl"),
            bind_group_layouts: &[Some(&wi_bgl)],
            immediate_size: 0,
        });
        let wi_p_compute = make_cp(&wi_pl, &wi_mod, "wind_compute");
        let wi_p_apply = make_cp(&wi_pl, &wi_mod, "wind_apply");

        let gl_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strath-gl-wgsl"),
            source: wgpu::ShaderSource::Wgsl(GLACIAL_WGSL.into()),
        });
        let gl_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gl-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
                storage_entry(6),
            ],
        });
        let gl_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gl-pl"),
            bind_group_layouts: &[Some(&gl_bgl)],
            immediate_size: 0,
        });
        let gl_p_init = make_cp(&gl_pl, &gl_mod, "glacial_init");
        let gl_p_accum = make_cp(&gl_pl, &gl_mod, "glacial_accum");
        let gl_p_flow = make_cp(&gl_pl, &gl_mod, "glacial_flow");
        let gl_p_resolve = make_cp(&gl_pl, &gl_mod, "glacial_resolve");
        let gl_p_settle = make_cp(&gl_pl, &gl_mod, "glacial_settle");

        let co_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strath-co-wgsl"),
            source: wgpu::ShaderSource::Wgsl(COASTAL_WGSL.into()),
        });
        let co_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("co-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
            ],
        });
        let co_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("co-pl"),
            bind_group_layouts: &[Some(&co_bgl)],
            immediate_size: 0,
        });
        let co_p_erode = make_cp(&co_pl, &co_mod, "coastal_erode");
        let co_p_apply = make_cp(&co_pl, &co_mod, "coastal_apply");

        let info = DeviceInfo {
            is_gpu: true,
            name: a_info.name,
            backend: format!("{:?}", a_info.backend),
            max_storage_buffer_bytes: limits.max_storage_buffer_binding_size as u64,
        };

        Some(GpuContext {
            device,
            queue,
            info,
            sw_bgl,
            sw_p_rain_flux,
            sw_p_erode,
            sw_p_advect,
            sw_p_settle,
            th_bgl,
            th_p_flux,
            th_p_apply,
            dr_bgl,
            dr_p_sim,
            dr_p_resolve,
            wi_bgl,
            wi_p_compute,
            wi_p_apply,
            gl_bgl,
            gl_p_init,
            gl_p_accum,
            gl_p_flow,
            gl_p_resolve,
            gl_p_settle,
            co_bgl,
            co_p_erode,
            co_p_apply,
        })
    }

    fn get_ctx() -> Option<&'static GpuContext> {
        GPU_CTX.get_or_init(init_context).as_ref()
    }

    pub fn probe_device() -> Option<DeviceInfo> {
        get_ctx().map(|c| c.info.clone())
    }

    fn pack_state(hf: &HeightField) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let n = hf.len();
        let mut sa = Vec::with_capacity(n);
        let mut sb = Vec::with_capacity(n);
        for i in 0..n {
            sa.push([hf.bedrock[i], hf.sediment[i], 0.0, 0.0]);
            sb.push([hf.hardness[i], hf.wear[i], hf.deposition[i], hf.water[i]]);
        }
        (sa, sb)
    }

    fn pack_state_c(hf: &HeightField) -> Vec<[f32; 4]> {
        let n = hf.len();
        let mut sc = Vec::with_capacity(n);
        for i in 0..n {
            sc.push([hf.glacial[i], hf.lake[i], 0.0, 0.0]);
        }
        sc
    }

    fn unpack_state(hf: &mut HeightField, sa: &[[f32; 4]], sb: &[[f32; 4]]) {
        for (((((bv, sv), wv), dv), wtv), (a, b)) in hf
            .bedrock
            .iter_mut()
            .zip(&mut hf.sediment)
            .zip(&mut hf.wear)
            .zip(&mut hf.deposition)
            .zip(&mut hf.water)
            .zip(sa.iter().zip(sb.iter()))
        {
            *bv = a[0];
            *sv = a[1].max(0.0);
            *wv = b[1].max(0.0);
            *dv = b[2].max(0.0);
            *wtv = b[3].max(0.0);
        }
    }

    fn unpack_glacial(hf: &mut HeightField, sc: &[[f32; 4]]) {
        for (dst, src) in hf.glacial.iter_mut().zip(sc.iter()) {
            *dst = src[0].max(0.0);
        }
    }

    fn readback_vec4(
        ctx: &GpuContext,
        src: &wgpu::Buffer,
        count: usize,
    ) -> Option<Vec<[f32; 4]>> {
        let byte_len = (count * 16) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-enc"),
            });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        ctx.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let mut out = Vec::with_capacity(count);
        for chunk in data.chunks_exact(16).take(count) {
            out.push([
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
            ]);
        }
        drop(data);
        staging.unmap();
        Some(out)
    }

    pub fn try_erode_shallow_water_gpu(hf: &mut HeightField, cfg: ShallowWaterConfig) -> bool {
        try_erode_fused_gpu(hf, &[GpuErosionOp::ShallowWater(cfg)])
    }

    pub fn try_erode_thermal_gpu(hf: &mut HeightField, cfg: ThermalConfig) -> bool {
        try_erode_fused_gpu(hf, &[GpuErosionOp::Thermal(cfg)])
    }

    pub fn try_erode_droplets_gpu(hf: &mut HeightField, cfg: DropletConfig) -> bool {
        try_erode_fused_gpu(hf, &[GpuErosionOp::Droplets(cfg)])
    }

    pub fn try_erode_wind_gpu(hf: &mut HeightField, cfg: WindConfig) -> bool {
        try_erode_fused_gpu(hf, &[GpuErosionOp::Wind(cfg)])
    }

    pub fn try_erode_glacial_gpu(hf: &mut HeightField, cfg: GlacialConfig) -> bool {
        try_erode_fused_gpu(hf, &[GpuErosionOp::Glacial(cfg)])
    }

    pub fn try_erode_coastal_gpu(hf: &mut HeightField, cfg: CoastalConfig) -> bool {
        try_erode_fused_gpu(hf, &[GpuErosionOp::Coastal(cfg)])
    }

    fn op_is_active(op: GpuErosionOp) -> bool {
        match op {
            GpuErosionOp::ShallowWater(c) => c.iterations > 0,
            GpuErosionOp::Droplets(c) => c.droplets > 0,
            GpuErosionOp::Thermal(c) => c.iterations > 0,
            GpuErosionOp::Wind(c) => c.iterations > 0 && c.strength > 0.0,
            GpuErosionOp::Glacial(c) => c.iterations > 0 && c.strength > 0.0,
            GpuErosionOp::Coastal(c) => c.iterations > 0 && c.strength > 0.0,
        }
    }

    /// Executes an arbitrary sequence of all 6 erosion physics ops while keeping terrain buffers
    /// strictly resident in GPU VRAM (single upload, shared scratch buffers, single readback).
    pub fn try_erode_fused_gpu(hf: &mut HeightField, ops: &[GpuErosionOp]) -> bool {
        let Some(ctx) = get_ctx() else { return false };
        if !ops.iter().copied().any(op_is_active) {
            return true;
        }
        let n = hf.len();
        let vec4_bytes = (n * 16) as u64;
        let i32_bytes = (n * 4) as u64;
        if vec4_bytes > ctx.info.max_storage_buffer_bytes {
            return false;
        }

        let (sa, sb) = pack_state(hf);
        let sa_bytes = vec4_slice_to_bytes(&sa);
        let sb_bytes = vec4_slice_to_bytes(&sb);
        let sa_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused-sa"),
            contents: &sa_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let sb_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused-sb"),
            contents: &sb_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let needs_flux = ops
            .iter()
            .any(|o| matches!(o, GpuErosionOp::ShallowWater(_) | GpuErosionOp::Thermal(_)));
        let needs_sw = ops.iter().any(|o| matches!(o, GpuErosionOp::ShallowWater(_)));
        let needs_atomic2 = ops.iter().any(|o| {
            matches!(
                o,
                GpuErosionOp::Droplets(_)
                    | GpuErosionOp::Wind(_)
                    | GpuErosionOp::Glacial(_)
                    | GpuErosionOp::Coastal(_)
            )
        });
        let needs_atomic3 = ops
            .iter()
            .any(|o| matches!(o, GpuErosionOp::Droplets(_) | GpuErosionOp::Glacial(_)));
        let needs_sc = ops
            .iter()
            .any(|o| matches!(o, GpuErosionOp::Wind(_) | GpuErosionOp::Glacial(_)));
        let writes_glacial = ops.iter().any(|o| matches!(o, GpuErosionOp::Glacial(_)));

        let sc_buf = needs_sc.then(|| {
            let sc = pack_state_c(hf);
            let sc_bytes = vec4_slice_to_bytes(&sc);
            ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fused-sc"),
                contents: &sc_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        });

        let mk_buf = |label: &str, size: u64| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let fc_buf = needs_flux.then(|| mk_buf("fused-fc", vec4_bytes));
        let fd_buf = needs_flux.then(|| mk_buf("fused-fd", vec4_bytes));
        let vt_buf = needs_sw.then(|| mk_buf("fused-vt", vec4_bytes));
        let a0_buf = needs_atomic2.then(|| mk_buf("fused-a0", i32_bytes));
        let a1_buf = needs_atomic2.then(|| mk_buf("fused-a1", i32_bytes));
        let a2_buf = needs_atomic3.then(|| mk_buf("fused-a2", i32_bytes));

        let cell_m = hf.cell_size_m().max(0.25);
        let (elev_lo, elev_hi) = hf.elevation_range();
        let gx = (hf.width as u32).div_ceil(16);
        let gy = (hf.height as u32).div_ceil(16);

        for &op in ops {
            match op {
                GpuErosionOp::ShallowWater(cfg) => {
                    if cfg.iterations == 0 {
                        continue;
                    }
                    let (Some(fc), Some(fd), Some(vt)) = (&fc_buf, &fd_buf, &vt_buf) else {
                        return false;
                    };
                    let mut z_enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fused-sw-zero"),
                    });
                    z_enc.clear_buffer(fc, 0, None);
                    z_enc.clear_buffer(fd, 0, None);
                    z_enc.clear_buffer(vt, 0, None);
                    ctx.queue.submit(Some(z_enc.finish()));

                    let dt = cfg.dt.clamp(0.005, 0.12);
                    let uniforms = SwUniforms {
                        width: hf.width as u32,
                        height: hf.height as u32,
                        tileable: u32::from(hf.scale.tileable),
                        orographic: u32::from(cfg.orographic_rain),
                        dt,
                        rain_rate: cfg.rain_rate,
                        evaporation: cfg.evaporation,
                        pipe_accel: dt * cfg.gravity / cell_m.max(1.0),
                        cell_m,
                        sea_level: hf.scale.sea_level_m,
                        elev_lo,
                        elev_span: (elev_hi - elev_lo).max(1.0),
                        capacity: cfg.capacity,
                        erosion_rate: cfg.erosion_rate,
                        deposition_rate: cfg.deposition_rate,
                        min_slope: cfg.min_slope,
                        max_step_cut: (cell_m * 0.12).max(0.25),
                        _pad0: 0.0,
                        _pad1: 0.0,
                        _pad2: 0.0,
                    };
                    let u_bytes = uniforms.to_bytes();
                    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fused-sw-u"),
                        contents: &u_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fused-sw-bg"),
                        layout: &ctx.sw_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: fc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: fd.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: vt.as_entire_binding() },
                        ],
                    });
                    let batch = 64u32;
                    let mut done = 0u32;
                    while done < cfg.iterations {
                        let chunk = (cfg.iterations - done).min(batch);
                        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fused-sw-batch"),
                        });
                        for _ in 0..chunk {
                            for pipe in [&ctx.sw_p_rain_flux, &ctx.sw_p_erode, &ctx.sw_p_advect] {
                                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: None,
                                    timestamp_writes: None,
                                });
                                pass.set_pipeline(pipe);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(gx, gy, 1);
                            }
                        }
                        if done + chunk >= cfg.iterations {
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("fused-sw-settle"),
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&ctx.sw_p_settle);
                            pass.set_bind_group(0, &bg, &[]);
                            pass.dispatch_workgroups(gx, gy, 1);
                        }
                        ctx.queue.submit(Some(enc.finish()));
                        done += chunk;
                    }
                }
                GpuErosionOp::Droplets(cfg) => {
                    if cfg.droplets == 0 {
                        continue;
                    }
                    let (Some(dh), Some(dw), Some(dd)) = (&a0_buf, &a1_buf, &a2_buf) else {
                        return false;
                    };
                    let mut z_enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fused-dr-zero"),
                    });
                    z_enc.clear_buffer(dh, 0, None);
                    z_enc.clear_buffer(dw, 0, None);
                    z_enc.clear_buffer(dd, 0, None);
                    ctx.queue.submit(Some(z_enc.finish()));

                    let wave_size = 65_536u32;
                    let mut launched = 0u32;
                    while launched < cfg.droplets {
                        let count = (cfg.droplets - launched).min(wave_size);
                        let uniforms = DropletUniforms {
                            width: hf.width as u32,
                            height: hf.height as u32,
                            tileable: u32::from(hf.scale.tileable),
                            droplet_count: count,
                            max_lifetime: cfg.max_lifetime,
                            radius: cfg.radius.clamp(1, 6) as i32,
                            seed_lo: cfg.seed as u32,
                            seed_hi: (cfg.seed >> 32) as u32,
                            cell_m,
                            sea_level: hf.scale.sea_level_m,
                            inertia: cfg.inertia,
                            capacity: cfg.capacity,
                            min_slope: cfg.min_slope,
                            erode_speed: cfg.erode_speed,
                            deposit_speed: cfg.deposit_speed,
                            evaporate_speed: cfg.evaporate_speed,
                            gravity: cfg.gravity,
                            batch_offset: launched,
                            _pad0: 0,
                            _pad1: 0,
                        };
                        let u_bytes = uniforms.to_bytes();
                        let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("fused-dr-u"),
                            contents: &u_bytes,
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("fused-dr-bg"),
                            layout: &ctx.dr_bgl,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: dh.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: dw.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: dd.as_entire_binding() },
                            ],
                        });
                        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fused-dr-wave"),
                        });
                        {
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: None,
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&ctx.dr_p_sim);
                            pass.set_bind_group(0, &bg, &[]);
                            pass.dispatch_workgroups(count.div_ceil(256), 1, 1);
                        }
                        {
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: None,
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&ctx.dr_p_resolve);
                            pass.set_bind_group(0, &bg, &[]);
                            pass.dispatch_workgroups(gx, gy, 1);
                        }
                        ctx.queue.submit(Some(enc.finish()));
                        launched += count;
                    }
                }
                GpuErosionOp::Thermal(cfg) => {
                    if cfg.iterations == 0 {
                        continue;
                    }
                    let (Some(fc), Some(fd)) = (&fc_buf, &fd_buf) else {
                        return false;
                    };
                    let uniforms = ThermalUniforms {
                        width: hf.width as u32,
                        height: hf.height as u32,
                        tileable: u32::from(hf.scale.tileable),
                        _pad0: 0,
                        cell_m,
                        tan_talus: cfg.talus_angle_deg.clamp(12.0, 75.0).to_radians().tan(),
                        tan_rock: cfg.bedrock_angle_deg.clamp(20.0, 82.0).to_radians().tan(),
                        rate: cfg.rate.clamp(0.02, 0.45),
                    };
                    let u_bytes = uniforms.to_bytes();
                    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fused-th-u"),
                        contents: &u_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fused-th-bg"),
                        layout: &ctx.th_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: fc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: fd.as_entire_binding() },
                        ],
                    });
                    let batch = 64u32;
                    let mut done = 0u32;
                    while done < cfg.iterations {
                        let chunk = (cfg.iterations - done).min(batch);
                        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fused-th-batch"),
                        });
                        for _ in 0..chunk {
                            for pipe in [&ctx.th_p_flux, &ctx.th_p_apply] {
                                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: None,
                                    timestamp_writes: None,
                                });
                                pass.set_pipeline(pipe);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(gx, gy, 1);
                            }
                        }
                        ctx.queue.submit(Some(enc.finish()));
                        done += chunk;
                    }
                }
                GpuErosionOp::Wind(cfg) => {
                    if cfg.iterations == 0 || cfg.strength <= 0.0 {
                        continue;
                    }
                    let (Some(sc), Some(d_out), Some(d_in)) = (&sc_buf, &a0_buf, &a1_buf) else {
                        return false;
                    };
                    let mut z_enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fused-wi-zero"),
                    });
                    z_enc.clear_buffer(d_out, 0, None);
                    z_enc.clear_buffer(d_in, 0, None);
                    ctx.queue.submit(Some(z_enc.finish()));

                    let rad = cfg.azimuth_deg.to_radians();
                    let wx = rad.cos();
                    let wy = rad.sin();
                    let str_c = cfg.strength.clamp(0.02, 1.0);
                    let uniforms = WindUniforms {
                        width: hf.width as u32,
                        height: hf.height as u32,
                        tileable: u32::from(hf.scale.tileable),
                        _pad0: 0,
                        wx,
                        wy,
                        step_cells: cfg.carry_cells.clamp(0.8, 3.5),
                        max_lift: (cell_m * 0.08 * str_c).max(0.05),
                        cell_m,
                        sea_level: hf.scale.sea_level_m,
                        upwind_dx: -(wx * 3.0).round() as i32,
                        upwind_dy: -(wy * 3.0).round() as i32,
                    };
                    let u_bytes = uniforms.to_bytes();
                    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fused-wi-u"),
                        contents: &u_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fused-wi-bg"),
                        layout: &ctx.wi_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: sc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: d_out.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: d_in.as_entire_binding() },
                        ],
                    });
                    let batch = 64u32;
                    let mut done = 0u32;
                    while done < cfg.iterations {
                        let chunk = (cfg.iterations - done).min(batch);
                        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fused-wi-batch"),
                        });
                        for _ in 0..chunk {
                            for pipe in [&ctx.wi_p_compute, &ctx.wi_p_apply] {
                                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: None,
                                    timestamp_writes: None,
                                });
                                pass.set_pipeline(pipe);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(gx, gy, 1);
                            }
                        }
                        ctx.queue.submit(Some(enc.finish()));
                        done += chunk;
                    }
                }
                GpuErosionOp::Glacial(cfg) => {
                    if cfg.iterations == 0 || cfg.strength <= 0.0 {
                        continue;
                    }
                    let (Some(sc), Some(d_ice), Some(d_deb), Some(d_cut)) =
                        (&sc_buf, &a0_buf, &a1_buf, &a2_buf)
                    else {
                        return false;
                    };
                    let uniforms = GlacialUniforms {
                        width: hf.width as u32,
                        height: hf.height as u32,
                        tileable: u32::from(hf.scale.tileable),
                        _pad0: 0,
                        cell_m,
                        snowline_m: cfg.snowline_m,
                        strength: cfg.strength,
                        _pad1: 0.0,
                    };
                    let u_bytes = uniforms.to_bytes();
                    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fused-gl-u"),
                        contents: &u_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fused-gl-bg"),
                        layout: &ctx.gl_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: sc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: d_ice.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: d_deb.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: d_cut.as_entire_binding() },
                        ],
                    });
                    let batch = 64u32;
                    let mut done = 0u32;
                    while done < cfg.iterations {
                        let chunk = (cfg.iterations - done).min(batch);
                        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fused-gl-batch"),
                        });
                        if done == 0 {
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("fused-gl-init"),
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&ctx.gl_p_init);
                            pass.set_bind_group(0, &bg, &[]);
                            pass.dispatch_workgroups(gx, gy, 1);
                        }
                        for _ in 0..chunk {
                            for pipe in [&ctx.gl_p_accum, &ctx.gl_p_flow, &ctx.gl_p_resolve] {
                                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: None,
                                    timestamp_writes: None,
                                });
                                pass.set_pipeline(pipe);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(gx, gy, 1);
                            }
                        }
                        if done + chunk >= cfg.iterations {
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("fused-gl-settle"),
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&ctx.gl_p_settle);
                            pass.set_bind_group(0, &bg, &[]);
                            pass.dispatch_workgroups(gx, gy, 1);
                        }
                        ctx.queue.submit(Some(enc.finish()));
                        done += chunk;
                    }
                }
                GpuErosionOp::Coastal(cfg) => {
                    if cfg.iterations == 0 || cfg.strength <= 0.0 {
                        continue;
                    }
                    let (Some(d_cut), Some(d_dep)) = (&a0_buf, &a1_buf) else {
                        return false;
                    };
                    let mut z_enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fused-co-zero"),
                    });
                    z_enc.clear_buffer(d_cut, 0, None);
                    z_enc.clear_buffer(d_dep, 0, None);
                    ctx.queue.submit(Some(z_enc.finish()));

                    let uniforms = CoastalUniforms {
                        width: hf.width as u32,
                        height: hf.height as u32,
                        _pad0: 0,
                        _pad1: 0,
                        sea_level: hf.scale.sea_level_m,
                        wave_band_m: cfg.wave_band_m.max(2.0),
                        strength: cfg.strength.clamp(0.05, 1.0),
                        _pad2: 0.0,
                    };
                    let u_bytes = uniforms.to_bytes();
                    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fused-co-u"),
                        contents: &u_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fused-co-bg"),
                        layout: &ctx.co_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: d_cut.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: d_dep.as_entire_binding() },
                        ],
                    });
                    let batch = 64u32;
                    let mut done = 0u32;
                    while done < cfg.iterations {
                        let chunk = (cfg.iterations - done).min(batch);
                        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fused-co-batch"),
                        });
                        for _ in 0..chunk {
                            for pipe in [&ctx.co_p_erode, &ctx.co_p_apply] {
                                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: None,
                                    timestamp_writes: None,
                                });
                                pass.set_pipeline(pipe);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(gx, gy, 1);
                            }
                        }
                        ctx.queue.submit(Some(enc.finish()));
                        done += chunk;
                    }
                }
            }
        }

        let (Some(out_a), Some(out_b)) = (readback_vec4(ctx, &sa_buf, n), readback_vec4(ctx, &sb_buf, n)) else {
            return false;
        };
        unpack_state(hf, &out_a, &out_b);
        if writes_glacial && let Some(sc) = &sc_buf {
            let Some(out_c) = readback_vec4(ctx, sc, n) else {
                return false;
            };
            unpack_glacial(hf, &out_c);
        }
        true
    }
}

/// Probes the active compute device (GPU via `wgpu` if enabled and available, else CPU).
pub fn active_device_info(pref: ComputeBackend) -> DeviceInfo {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu
        && let Some(info) = wgpu_impl::probe_device()
    {
        return info;
    }
    let _ = pref;
    DeviceInfo {
        is_gpu: false,
        name: format!("CPU ({} threads)", crate::parallel::worker_count()),
        backend: "CPU".to_string(),
        max_storage_buffer_bytes: u64::MAX,
    }
}

/// Executes Pipe-Model Shallow Water erosion using GPU when available & permitted, falling back to CPU.
/// Returns `true` if executed on GPU, `false` if executed on CPU.
pub fn erode_shallow_water(
    hf: &mut HeightField,
    cfg: ShallowWaterConfig,
    pref: ComputeBackend,
) -> bool {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu && wgpu_impl::try_erode_shallow_water_gpu(hf, cfg) {
        return true;
    }
    let _ = pref;
    erode_shallow_water_cpu(hf, cfg);
    false
}

/// Executes Thermal / Talus erosion using GPU when available & permitted, falling back to CPU.
pub fn erode_thermal(hf: &mut HeightField, cfg: ThermalConfig, pref: ComputeBackend) -> bool {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu && wgpu_impl::try_erode_thermal_gpu(hf, cfg) {
        return true;
    }
    let _ = pref;
    erode_thermal_cpu(hf, cfg);
    false
}

/// Executes Lagrangian Raindrop particle erosion using GPU when available & permitted, falling back to CPU.
pub fn erode_droplets(hf: &mut HeightField, cfg: DropletConfig, pref: ComputeBackend) -> bool {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu && wgpu_impl::try_erode_droplets_gpu(hf, cfg) {
        return true;
    }
    let _ = pref;
    erode_droplets_cpu(hf, cfg);
    false
}

/// Executes directional Aeolian (wind) erosion using GPU when available & permitted, falling back to CPU.
pub fn erode_wind(hf: &mut HeightField, cfg: WindConfig, pref: ComputeBackend) -> bool {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu && wgpu_impl::try_erode_wind_gpu(hf, cfg) {
        return true;
    }
    let _ = pref;
    erode_wind_cpu(hf, cfg);
    false
}

/// Executes Glacial U-valley abrasion & moraine deposition using GPU when available & permitted, falling back to CPU.
pub fn erode_glacial(hf: &mut HeightField, cfg: GlacialConfig, pref: ComputeBackend) -> bool {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu && wgpu_impl::try_erode_glacial_gpu(hf, cfg) {
        return true;
    }
    let _ = pref;
    erode_glacial_cpu(hf, cfg.snowline_m, cfg.strength, cfg.iterations);
    false
}

/// Executes Coastal wave cliff undercutting & beach deposition using GPU when available & permitted, falling back to CPU.
pub fn erode_coastal(hf: &mut HeightField, cfg: CoastalConfig, pref: ComputeBackend) -> bool {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu && wgpu_impl::try_erode_coastal_gpu(hf, cfg) {
        return true;
    }
    let _ = pref;
    erode_coastal_cpu(hf, cfg.wave_band_m, cfg.strength, cfg.iterations);
    false
}

/// Executes a fused chain of consecutive GPU erosion ops in a single VRAM-resident session
/// (eliminating redundant host-device uploads/readbacks between stages), with CPU fallback.
pub fn erode_fused_sequence(
    hf: &mut HeightField,
    ops: &[GpuErosionOp],
    pref: ComputeBackend,
) -> bool {
    #[cfg(feature = "gpu")]
    if pref != ComputeBackend::Cpu && wgpu_impl::try_erode_fused_gpu(hf, ops) {
        return true;
    }
    let _ = pref;
    for &op in ops {
        match op {
            GpuErosionOp::ShallowWater(c) => erode_shallow_water_cpu(hf, c),
            GpuErosionOp::Droplets(c) => erode_droplets_cpu(hf, c),
            GpuErosionOp::Thermal(c) => erode_thermal_cpu(hf, c),
            GpuErosionOp::Wind(c) => erode_wind_cpu(hf, c),
            GpuErosionOp::Glacial(c) => erode_glacial_cpu(hf, c.snowline_m, c.strength, c.iterations),
            GpuErosionOp::Coastal(c) => erode_coastal_cpu(hf, c.wave_band_m, c.strength, c.iterations),
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn gpu_and_cpu_thermal_both_conserve_mass() {
        let scale = WorldScale {
            world_size_m: 1024.0,
            max_elevation_m: 1200.0,
            sea_level_m: -100.0,
            tileable: true,
        };
        let mut hf_cpu = HeightField::new(64, 64, scale);
        apply_ridged(&mut hf_cpu, FractalParams::default(), 2.3, 1000.0, BlendMode::Replace);
        let mut hf_gpu = hf_cpu.clone();
        let vol_before = hf_cpu.total_solid_volume_m3();

        let th = ThermalConfig {
            iterations: 30,
            talus_angle_deg: 31.0,
            bedrock_angle_deg: 38.0,
            rate: 0.35,
        };
        erode_thermal(&mut hf_cpu, th, ComputeBackend::Cpu);
        let used_gpu = erode_thermal(&mut hf_gpu, th, ComputeBackend::Auto);

        let vol_gpu = hf_gpu.total_solid_volume_m3();
        let rel_err = (vol_gpu - vol_before).abs() / vol_before.abs().max(1.0);
        assert!(rel_err < 1e-4, "GPU thermal mass drift {rel_err}");
        assert_eq!(hf_gpu.count_non_finite(), 0);

        if used_gpu {
            let max_diff = hf_cpu
                .combined_heights()
                .iter()
                .zip(hf_gpu.combined_heights().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-2, "GPU vs CPU thermal max diff too large: {max_diff}");
        }
    }

    #[test]
    fn gpu_and_cpu_wind_parity_determinism_and_mass_conservation() {
        let scale = WorldScale {
            world_size_m: 1024.0,
            max_elevation_m: 1200.0,
            sea_level_m: -100.0,
            tileable: true,
        };
        let mut base = HeightField::new(64, 64, scale);
        apply_ridged(&mut base, FractalParams::default(), 2.2, 950.0, BlendMode::Replace);
        let vol0 = base.total_solid_volume_m3();

        let cfg = WindConfig {
            iterations: 24,
            azimuth_deg: 305.0,
            strength: 0.55,
            carry_cells: 1.7,
        };
        let mut hf_cpu = base.clone();
        let mut hf_gpu1 = base.clone();
        let mut hf_gpu2 = base;

        erode_wind(&mut hf_cpu, cfg, ComputeBackend::Cpu);
        let used1 = erode_wind(&mut hf_gpu1, cfg, ComputeBackend::Auto);
        let used2 = erode_wind(&mut hf_gpu2, cfg, ComputeBackend::Auto);
        assert_eq!(used1, used2);
        assert_eq!(hf_gpu1.count_non_finite(), 0);

        let vol_gpu = hf_gpu1.total_solid_volume_m3();
        let rel = (vol_gpu - vol0).abs() / vol0.abs().max(1.0);
        assert!(rel < 1e-5, "GPU wind mass drift too large: {rel}");
        assert!(hf_gpu1.deposition.iter().copied().sum::<f32>() > 1.0);

        // Determinism check: identical runs produce bit-identical results
        assert_eq!(hf_gpu1.combined_heights(), hf_gpu2.combined_heights());

        if used1 {
            let max_diff = hf_cpu
                .combined_heights()
                .iter()
                .zip(hf_gpu1.combined_heights().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 5e-2, "GPU vs CPU wind max diff too large: {max_diff}");
        }
    }

    #[test]
    fn gpu_and_cpu_glacial_parity_and_determinism() {
        let scale = WorldScale {
            world_size_m: 2048.0,
            max_elevation_m: 2400.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut base = HeightField::new(64, 64, scale);
        apply_ridged(&mut base, FractalParams::default(), 2.1, 2200.0, BlendMode::Replace);

        let cfg = GlacialConfig {
            snowline_m: 1200.0,
            strength: 0.8,
            iterations: 22,
        };
        let mut hf_cpu = base.clone();
        let mut hf_gpu1 = base.clone();
        let mut hf_gpu2 = base;

        erode_glacial(&mut hf_cpu, cfg, ComputeBackend::Cpu);
        let used1 = erode_glacial(&mut hf_gpu1, cfg, ComputeBackend::Auto);
        let used2 = erode_glacial(&mut hf_gpu2, cfg, ComputeBackend::Auto);
        assert_eq!(used1, used2);
        assert_eq!(hf_gpu1.count_non_finite(), 0);
        assert!(hf_gpu1.glacial.iter().copied().sum::<f32>() > 1.0);
        assert_eq!(hf_gpu1.combined_heights(), hf_gpu2.combined_heights());
        assert_eq!(hf_gpu1.glacial, hf_gpu2.glacial);

        if used1 {
            let mean_abs_diff = hf_cpu
                .combined_heights()
                .iter()
                .zip(hf_gpu1.combined_heights().iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / hf_cpu.len() as f32;
            assert!(
                mean_abs_diff < 0.25,
                "GPU vs CPU glacial mean diff too large: {mean_abs_diff}"
            );
            let cpu_gl_sum: f32 = hf_cpu.glacial.iter().copied().sum();
            let gpu_gl_sum: f32 = hf_gpu1.glacial.iter().copied().sum();
            let rel_gl = (cpu_gl_sum - gpu_gl_sum).abs() / cpu_gl_sum.max(1.0);
            assert!(
                rel_gl < 0.15,
                "GPU vs CPU total glacial wear diverged: cpu={cpu_gl_sum} gpu={gpu_gl_sum}"
            );
        }
    }

    #[test]
    fn gpu_and_cpu_coastal_parity_and_determinism() {
        let scale = WorldScale {
            world_size_m: 2048.0,
            max_elevation_m: 1200.0,
            sea_level_m: 380.0,
            tileable: false,
        };
        let mut base = HeightField::new(64, 64, scale);
        apply_ridged(&mut base, FractalParams::default(), 2.0, 1000.0, BlendMode::Replace);

        let cfg = CoastalConfig {
            wave_band_m: 45.0,
            strength: 0.72,
            iterations: 18,
        };
        let mut hf_cpu = base.clone();
        let mut hf_gpu1 = base.clone();
        let mut hf_gpu2 = base;

        erode_coastal(&mut hf_cpu, cfg, ComputeBackend::Cpu);
        let used1 = erode_coastal(&mut hf_gpu1, cfg, ComputeBackend::Auto);
        let used2 = erode_coastal(&mut hf_gpu2, cfg, ComputeBackend::Auto);
        assert_eq!(used1, used2);
        assert_eq!(hf_gpu1.count_non_finite(), 0);
        assert!(hf_gpu1.wear.iter().copied().sum::<f32>() > 1.0);
        assert!(hf_gpu1.deposition.iter().copied().sum::<f32>() > 0.5);
        assert_eq!(hf_gpu1.combined_heights(), hf_gpu2.combined_heights());

        if used1 {
            let max_diff = hf_cpu
                .combined_heights()
                .iter()
                .zip(hf_gpu1.combined_heights().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 5e-2, "GPU vs CPU coastal max diff too large: {max_diff}");
        }
    }

    #[test]
    fn gpu_shallow_water_and_droplets_run_cleanly() {
        let mut hf = HeightField::new(128, 128, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1800.0, BlendMode::Replace);
        let sw_gpu = erode_shallow_water(
            &mut hf,
            ShallowWaterConfig {
                iterations: 50,
                ..ShallowWaterConfig::default()
            },
            ComputeBackend::Auto,
        );
        let dr_gpu = erode_droplets(
            &mut hf,
            DropletConfig {
                droplets: 32_768,
                ..DropletConfig::default()
            },
            ComputeBackend::Auto,
        );
        assert_eq!(hf.count_non_finite(), 0);
        assert!(hf.wear.iter().copied().sum::<f32>() > 1.0);
        #[cfg(feature = "gpu")]
        {
            let info = active_device_info(ComputeBackend::Auto);
            if info.is_gpu {
                assert!(sw_gpu && dr_gpu, "expected GPU execution on {}", info.name);
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            assert!(!sw_gpu && !dr_gpu);
        }
    }

    #[test]
    fn fused_gpu_session_runs_all_six_physics_ops_without_roundtrips() {
        let mut hf = HeightField::new(
            96,
            96,
            WorldScale {
                world_size_m: 2048.0,
                max_elevation_m: 2200.0,
                sea_level_m: 350.0,
                tileable: false,
            },
        );
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 2000.0, BlendMode::Replace);
        let ops = [
            GpuErosionOp::Glacial(GlacialConfig {
                snowline_m: 1200.0,
                strength: 0.75,
                iterations: 16,
            }),
            GpuErosionOp::ShallowWater(ShallowWaterConfig {
                iterations: 35,
                ..ShallowWaterConfig::default()
            }),
            GpuErosionOp::Droplets(DropletConfig {
                droplets: 24_576,
                ..DropletConfig::default()
            }),
            GpuErosionOp::Coastal(CoastalConfig {
                wave_band_m: 40.0,
                strength: 0.65,
                iterations: 12,
            }),
            GpuErosionOp::Wind(WindConfig {
                iterations: 16,
                azimuth_deg: 310.0,
                strength: 0.45,
                carry_cells: 1.6,
            }),
            GpuErosionOp::Thermal(ThermalConfig {
                iterations: 20,
                ..ThermalConfig::default()
            }),
        ];
        let used = erode_fused_sequence(&mut hf, &ops, ComputeBackend::Auto);
        assert_eq!(hf.count_non_finite(), 0);
        assert!(hf.wear.iter().copied().sum::<f32>() > 5.0);
        assert!(hf.glacial.iter().copied().sum::<f32>() > 0.5);
        assert!(hf.deposition.iter().copied().sum::<f32>() > 1.0);
        #[cfg(feature = "gpu")]
        if active_device_info(ComputeBackend::Auto).is_gpu {
            assert!(used);
        }
        #[cfg(not(feature = "gpu"))]
        assert!(!used);
    }
}
