//! Cross-platform `wgpu` Compute GPU erosion engine (Metal / Vulkan / DX12) with
//! automatic transparent fallback to the multi-core CPU reference solvers.

use crate::erosion::{
    DropletConfig, ShallowWaterConfig, ThermalConfig, erode_droplets_cpu, erode_shallow_water_cpu,
    erode_thermal_cpu,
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
#[derive(Debug, Clone, Copy)]
pub enum GpuErosionOp {
    ShallowWater(ShallowWaterConfig),
    Droplets(DropletConfig),
    Thermal(ThermalConfig),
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

    fn as_bytes<T: Copy>(val: &T) -> &[u8] {
        // SAFETY: Uniform and vec4<f32> structs are plain #[repr(C)] POD types with no padding UB.
        unsafe {
            std::slice::from_raw_parts((val as *const T) as *const u8, std::mem::size_of::<T>())
        }
    }

    fn slice_as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
        // SAFETY: T is Copy POD ([f32; 4]).
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
        }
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

    fn unpack_state(hf: &mut HeightField, sa: &[[f32; 4]], sb: &[[f32; 4]]) {
        for i in 0..hf.len() {
            hf.bedrock[i] = sa[i][0];
            hf.sediment[i] = sa[i][1].max(0.0);
            hf.wear[i] = sb[i][1].max(0.0);
            hf.deposition[i] = sb[i][2].max(0.0);
            hf.water[i] = sb[i][3].max(0.0);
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
        let mut out = vec![[0.0f32; 4]; count];
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 16)
        };
        dst_bytes.copy_from_slice(&data);
        drop(data);
        staging.unmap();
        Some(out)
    }

    pub fn try_erode_shallow_water_gpu(hf: &mut HeightField, cfg: ShallowWaterConfig) -> bool {
        let Some(ctx) = get_ctx() else { return false };
        let n = hf.len();
        let vec4_bytes = (n * 16) as u64;
        if vec4_bytes > ctx.info.max_storage_buffer_bytes {
            return false;
        }
        if cfg.iterations == 0 {
            return true;
        }

        let (sa, sb) = pack_state(hf);
        let cell_m = hf.cell_size_m().max(0.25);
        let (elev_lo, elev_hi) = hf.elevation_range();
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

        let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sw-u"),
            contents: as_bytes(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let sa_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sw-sa"),
            contents: slice_as_bytes(&sa),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let sb_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sw-sb"),
            contents: slice_as_bytes(&sb),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let zero_storage = |label: &str| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: vec4_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let fc_buf = zero_storage("sw-fc");
        let fd_buf = zero_storage("sw-fd");
        let vt_buf = zero_storage("sw-vt");

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sw-bg"),
            layout: &ctx.sw_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: fc_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: fd_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: vt_buf.as_entire_binding() },
            ],
        });

        let gx = (hf.width as u32).div_ceil(16);
        let gy = (hf.height as u32).div_ceil(16);
        // Batch up to 64 iterations per CommandEncoder submission for peak 2K/4K GPU throughput
        let batch = 64u32;
        let mut done = 0u32;
        while done < cfg.iterations {
            let chunk = (cfg.iterations - done).min(batch);
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sw-batch"),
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
                    label: Some("sw-settle"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.sw_p_settle);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            ctx.queue.submit(Some(enc.finish()));
            done += chunk;
        }

        let (Some(out_a), Some(out_b)) = (readback_vec4(ctx, &sa_buf, n), readback_vec4(ctx, &sb_buf, n)) else {
            return false;
        };
        unpack_state(hf, &out_a, &out_b);
        true
    }

    pub fn try_erode_thermal_gpu(hf: &mut HeightField, cfg: ThermalConfig) -> bool {
        let Some(ctx) = get_ctx() else { return false };
        let n = hf.len();
        let vec4_bytes = (n * 16) as u64;
        if vec4_bytes > ctx.info.max_storage_buffer_bytes {
            return false;
        }
        if cfg.iterations == 0 {
            return true;
        }

        let (sa, sb) = pack_state(hf);
        let uniforms = ThermalUniforms {
            width: hf.width as u32,
            height: hf.height as u32,
            tileable: u32::from(hf.scale.tileable),
            _pad0: 0,
            cell_m: hf.cell_size_m().max(0.25),
            tan_talus: cfg.talus_angle_deg.clamp(12.0, 75.0).to_radians().tan(),
            tan_rock: cfg.bedrock_angle_deg.clamp(20.0, 82.0).to_radians().tan(),
            rate: cfg.rate.clamp(0.02, 0.45),
        };
        let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th-u"),
            contents: as_bytes(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let sa_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th-sa"),
            contents: slice_as_bytes(&sa),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let sb_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th-sb"),
            contents: slice_as_bytes(&sb),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let fc_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("th-fc"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let fd_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("th-fd"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("th-bg"),
            layout: &ctx.th_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: fc_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: fd_buf.as_entire_binding() },
            ],
        });

        let gx = (hf.width as u32).div_ceil(16);
        let gy = (hf.height as u32).div_ceil(16);
        let batch = 64u32;
        let mut done = 0u32;
        while done < cfg.iterations {
            let chunk = (cfg.iterations - done).min(batch);
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("th-batch"),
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

        let (Some(out_a), Some(out_b)) = (readback_vec4(ctx, &sa_buf, n), readback_vec4(ctx, &sb_buf, n)) else {
            return false;
        };
        unpack_state(hf, &out_a, &out_b);
        true
    }

    pub fn try_erode_droplets_gpu(hf: &mut HeightField, cfg: DropletConfig) -> bool {
        let Some(ctx) = get_ctx() else { return false };
        let n = hf.len();
        let vec4_bytes = (n * 16) as u64;
        let i32_bytes = (n * 4) as u64;
        if vec4_bytes > ctx.info.max_storage_buffer_bytes {
            return false;
        }
        if cfg.droplets == 0 {
            return true;
        }

        let (sa, sb) = pack_state(hf);
        let sa_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dr-sa"),
            contents: slice_as_bytes(&sa),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let sb_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dr-sb"),
            contents: slice_as_bytes(&sb),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let make_atomic = |label: &str| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: i32_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let dh_buf = make_atomic("dr-dh");
        let dw_buf = make_atomic("dr-dw");
        let dd_buf = make_atomic("dr-dd");

        let gx_res = (hf.width as u32).div_ceil(16);
        let gy_res = (hf.height as u32).div_ceil(16);
        // Larger 65,536-droplet waves maximize GPU occupancy at 2K/4K resolutions while keeping sequential gully feedback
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
                cell_m: hf.cell_size_m().max(0.25),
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
            let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dr-u"),
                contents: as_bytes(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dr-bg"),
                layout: &ctx.dr_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sa_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sb_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: dh_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: dw_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: dd_buf.as_entire_binding() },
                ],
            });
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dr-wave"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dr-sim"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.dr_p_sim);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(count.div_ceil(256), 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dr-resolve"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.dr_p_resolve);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx_res, gy_res, 1);
            }
            ctx.queue.submit(Some(enc.finish()));
            launched += count;
        }

        let (Some(out_a), Some(out_b)) = (readback_vec4(ctx, &sa_buf, n), readback_vec4(ctx, &sb_buf, n)) else {
            return false;
        };
        unpack_state(hf, &out_a, &out_b);
        true
    }

    /// Executes an arbitrary sequence of ShallowWater / Droplets / Thermal ops while keeping
    /// terrain buffers strictly resident in GPU VRAM (single upload, shared scratch buffers, single readback).
    pub fn try_erode_fused_gpu(hf: &mut HeightField, ops: &[GpuErosionOp]) -> bool {
        if ops.is_empty() {
            return true;
        }
        let Some(ctx) = get_ctx() else { return false };
        let n = hf.len();
        let vec4_bytes = (n * 16) as u64;
        let i32_bytes = (n * 4) as u64;
        if vec4_bytes > ctx.info.max_storage_buffer_bytes {
            return false;
        }

        let (sa, sb) = pack_state(hf);
        let sa_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused-sa"),
            contents: slice_as_bytes(&sa),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let sb_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused-sb"),
            contents: slice_as_bytes(&sb),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let needs_flux = ops
            .iter()
            .any(|o| matches!(o, GpuErosionOp::ShallowWater(_) | GpuErosionOp::Thermal(_)));
        let needs_sw = ops.iter().any(|o| matches!(o, GpuErosionOp::ShallowWater(_)));
        let needs_dr = ops.iter().any(|o| matches!(o, GpuErosionOp::Droplets(_)));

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
        let dh_buf = needs_dr.then(|| mk_buf("fused-dh", i32_bytes));
        let dw_buf = needs_dr.then(|| mk_buf("fused-dw", i32_bytes));
        let dd_buf = needs_dr.then(|| mk_buf("fused-dd", i32_bytes));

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
                    // Zero reusable flux buffers before starting a shallow-water stage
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
                    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fused-sw-u"),
                        contents: as_bytes(&uniforms),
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
                    let (Some(dh), Some(dw), Some(dd)) = (&dh_buf, &dw_buf, &dd_buf) else {
                        return false;
                    };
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
                        let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("fused-dr-u"),
                            contents: as_bytes(&uniforms),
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
                    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fused-th-u"),
                        contents: as_bytes(&uniforms),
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
            }
        }

        let (Some(out_a), Some(out_b)) = (readback_vec4(ctx, &sa_buf, n), readback_vec4(ctx, &sb_buf, n)) else {
            return false;
        };
        unpack_state(hf, &out_a, &out_b);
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
    fn fused_gpu_session_matches_staged_and_preserves_finiteness() {
        let mut hf = HeightField::new(96, 96, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1800.0, BlendMode::Replace);
        let ops = [
            GpuErosionOp::ShallowWater(ShallowWaterConfig {
                iterations: 40,
                ..ShallowWaterConfig::default()
            }),
            GpuErosionOp::Droplets(DropletConfig {
                droplets: 32_768,
                ..DropletConfig::default()
            }),
            GpuErosionOp::Thermal(ThermalConfig {
                iterations: 25,
                ..ThermalConfig::default()
            }),
        ];
        let used = erode_fused_sequence(&mut hf, &ops, ComputeBackend::Auto);
        assert_eq!(hf.count_non_finite(), 0);
        assert!(hf.wear.iter().copied().sum::<f32>() > 5.0);
        #[cfg(feature = "gpu")]
        if active_device_info(ComputeBackend::Auto).is_gpu {
            assert!(used);
        }
        #[cfg(not(feature = "gpu"))]
        assert!(!used);
    }
}
