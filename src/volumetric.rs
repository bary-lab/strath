//! True 3D Volumetric Terrain SDF Layer & Watertight Marching Tetrahedra Mesh Extractor.
//!
//! Breaks the 2.5D heightfield ceiling of traditional terrain generators by combining the base
//! terrain heightfield `sdf(x, y, z) = y - height(x, z)` with 3D volumetric CSG features:
//! - [`OverhangCliffConfig`] (`overhang_cliff`): deep sea-cliff / canyon-wall undercuts with jutting rock roofs
//! - [`ArchConfig`] (`carve_arch`): natural sandstone bridges & sea arches with open air both above and below
//! - [`CaveConfig`] (`carve_cave`): meandering subterranean cavern tunnels with 3D wall roughness
//!
//! Surface extraction uses a 6-tetrahedra Kuhn decomposition (Marching Tetrahedra), which has zero
//! face-splitting ambiguity and guarantees a 100% closed, manifold, outward-oriented watertight 3D mesh
//! exportable directly to `.glb` (glTF 2.0), `.obj`, and `.usda`.

use crate::field::HeightField;
use crate::io::mesh::{TerrainMesh, write_glb, write_obj};
use crate::noise::{FractalParams, fbm};
use std::io;
use std::path::Path;

/// Compact zero-dependency open-addressed `u64 -> u32` hash map (eliminates `hashbrown<(u32,u32),u32>` bloat).
struct EdgeVertexTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    len: usize,
}

impl EdgeVertexTable {
    fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.max(64).next_power_of_two();
        Self {
            keys: vec![u64::MAX; cap],
            vals: vec![0; cap],
            len: 0,
        }
    }

    #[inline]
    fn hash(k: u64) -> usize {
        let mut x = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (x ^ (x >> 27)) as usize
    }

    fn get(&self, key: u64) -> Option<u32> {
        let mask = self.keys.len() - 1;
        let mut idx = Self::hash(key) & mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return Some(self.vals[idx]);
            }
            if k == u64::MAX {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn insert(&mut self, key: u64, val: u32) {
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            let new_cap = self.keys.len() * 2;
            let mut next = Self::new(new_cap);
            for (&k, &v) in self.keys.iter().zip(self.vals.iter()) {
                if k != u64::MAX {
                    next.insert(k, v);
                }
            }
            *self = next;
        }
        let mask = self.keys.len() - 1;
        let mut idx = Self::hash(key) & mask;
        loop {
            let k = self.keys[idx];
            if k == u64::MAX {
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.len += 1;
                return;
            }
            if k == key {
                self.vals[idx] = val;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Overhanging cliff undercut notch configuration (`overhang_cliff`).
#[derive(Debug, Clone, Copy)]
pub struct OverhangCliffConfig {
    /// Center X in normalized `[0, 1]` UV coordinates.
    pub cx: f32,
    /// Center Z in normalized `[0, 1]` UV coordinates.
    pub cz: f32,
    /// Horizontal radius of the undercut alcove along the cliff face in meters.
    pub radius_m: f32,
    /// Horizontal penetration depth carved beneath the overhanging roof in meters.
    pub depth_m: f32,
    /// Direction azimuth into the cliff wall in degrees (`0` = +X, `90` = +Z).
    pub azimuth_deg: f32,
    /// Optional vertical center elevation of the undercut notch in meters (`None` = auto below rim).
    pub elev_m: Option<f32>,
    /// Vertical height of the undercut opening in meters.
    pub notch_height_m: f32,
    /// Organic rock-wall roughness amplitude in `[0, 1]`.
    pub roughness: f32,
    pub seed: u32,
}

impl Default for OverhangCliffConfig {
    fn default() -> Self {
        Self {
            cx: 0.5,
            cz: 0.5,
            radius_m: 140.0,
            depth_m: 95.0,
            azimuth_deg: 0.0,
            elev_m: None,
            notch_height_m: 90.0,
            roughness: 0.25,
            seed: 901,
        }
    }
}

/// Natural stone arch / sea bridge configuration (`carve_arch`).
#[derive(Debug, Clone, Copy)]
pub struct ArchConfig {
    /// Arch center X in normalized `[0, 1]` UV coordinates.
    pub cx: f32,
    /// Arch center Z in normalized `[0, 1]` UV coordinates.
    pub cz: f32,
    /// Tunnel axis azimuth in degrees (`0` = tunnel runs along +X, span crosses Z).
    pub azimuth_deg: f32,
    /// Horizontal width of the open arch span in meters.
    pub span_m: f32,
    /// Vertical clearance height of the arch opening in meters.
    pub height_m: f32,
    /// Arch bridge thickness along the tunnel axis in meters.
    pub length_m: f32,
    /// Thickness of the stone lintel roof above the arch opening in meters.
    pub roof_thickness_m: f32,
    /// Optional base floor elevation of the arch opening (`None` = anchored to terrain at center).
    pub base_elev_m: Option<f32>,
    /// When `true`, adds a sculpted stone arch rib over the opening via smooth CSG union before
    /// punching the tunnel through, guaranteeing a dramatic freestanding 3D arch even on flat ground.
    pub build_bridge: bool,
    pub roughness: f32,
    pub seed: u32,
}

impl Default for ArchConfig {
    fn default() -> Self {
        Self {
            cx: 0.5,
            cz: 0.5,
            azimuth_deg: 0.0,
            span_m: 150.0,
            height_m: 110.0,
            length_m: 130.0,
            roof_thickness_m: 55.0,
            base_elev_m: None,
            build_bridge: true,
            roughness: 0.22,
            seed: 907,
        }
    }
}

/// Subterranean winding cave tunnel & chamber configuration (`carve_cave`).
#[derive(Debug, Clone, Copy)]
pub struct CaveConfig {
    /// Entry mouth X in normalized `[0, 1]` UV coordinates.
    pub cx: f32,
    /// Entry mouth Z in normalized `[0, 1]` UV coordinates.
    pub cz: f32,
    /// Heading azimuth in degrees into the massif.
    pub azimuth_deg: f32,
    /// Total tunnel length in meters.
    pub length_m: f32,
    /// Nominal cavern radius in meters.
    pub radius_m: f32,
    /// Optional cave elevation in meters (`None` = anchored below local terrain surface).
    pub elev_m: Option<f32>,
    /// Lateral meander bend amplitude in meters.
    pub bend_m: f32,
    /// Wall roughness amplitude in `[0, 1]`.
    pub roughness: f32,
    pub seed: u32,
}

impl Default for CaveConfig {
    fn default() -> Self {
        Self {
            cx: 0.45,
            cz: 0.50,
            azimuth_deg: 25.0,
            length_m: 320.0,
            radius_m: 48.0,
            elev_m: None,
            bend_m: 65.0,
            roughness: 0.30,
            seed: 919,
        }
    }
}

/// A 3D volumetric geological feature attached to a terrain.
#[derive(Debug, Clone, Copy)]
pub enum VolumetricFeature {
    OverhangCliff(OverhangCliffConfig),
    Arch(ArchConfig),
    Cave(CaveConfig),
}

/// Extraction settings for Marching Tetrahedra 3D volumetric meshing.
#[derive(Debug, Clone, Copy)]
pub struct VolumetricMeshConfig {
    /// Horizontal voxel resolution along X and Z (e.g. `48..128`).
    pub grid_xz: usize,
    /// Vertical voxel resolution along Y (e.g. `32..96`).
    pub grid_y: usize,
    /// Extra solid bedrock skirt depth below minimum terrain elevation (meters).
    pub base_depth_m: f32,
}

impl Default for VolumetricMeshConfig {
    fn default() -> Self {
        Self {
            grid_xz: 72,
            grid_y: 44,
            base_depth_m: 120.0,
        }
    }
}

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

#[inline]
fn sample_hf_exact(hf: &HeightField, wx: f32, wz: f32) -> f32 {
    let world = hf.scale.world_size_m.max(1.0);
    let u = (wx / world + 0.5).clamp(0.0, 1.0);
    let v = (wz / world + 0.5).clamp(0.0, 1.0);
    let fx = u * (hf.width - 1) as f32;
    let fy = v * (hf.height - 1) as f32;
    let x0 = (fx.floor() as usize).min(hf.width - 1);
    let y0 = (fy.floor() as usize).min(hf.height - 1);
    let x1 = (x0 + 1).min(hf.width - 1);
    let y1 = (y0 + 1).min(hf.height - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let h00 = hf.elevation(x0, y0);
    let h10 = hf.elevation(x1, y0);
    let h01 = hf.elevation(x0, y1);
    let h11 = hf.elevation(x1, y1);
    h00 * (1.0 - tx) * (1.0 - ty)
        + h10 * tx * (1.0 - ty)
        + h01 * (1.0 - tx) * ty
        + h11 * tx * ty
}

#[inline]
fn dist_segment_3d(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if len2 > 1e-8 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = p[0] - (a[0] + ab[0] * t);
    let dy = p[1] - (a[1] + ab[1] * t);
    let dz = p[2] - (a[2] + ab[2] * t);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Pre-resolved feature anchors in metric world space (`x, y, z` where `+y` is up).
enum ResolvedFeature {
    Overhang {
        cx: f32,
        cz: f32,
        cy: f32,
        dir_x: f32,
        dir_z: f32,
        rad: f32,
        depth: f32,
        half_h: f32,
        rough: f32,
        noise_p: FractalParams,
    },
    Arch {
        cx: f32,
        cz: f32,
        base_y: f32,
        ax_x: f32,
        ax_z: f32,
        span_r: f32,
        arch_h: f32,
        half_len: f32,
        roof_thick: f32,
        build_bridge: bool,
        rough: f32,
        noise_p: FractalParams,
    },
    Cave {
        nodes: Vec<[f32; 3]>,
        radius: f32,
        rough: f32,
        noise_p: FractalParams,
    },
}

fn resolve_features(hf: &HeightField, features: &[VolumetricFeature]) -> Vec<ResolvedFeature> {
    let world = hf.scale.world_size_m.max(1.0);
    let mut out = Vec::with_capacity(features.len());

    for &f in features {
        match f {
            VolumetricFeature::OverhangCliff(c) => {
                let cx = (c.cx.clamp(0.0, 1.0) - 0.5) * world;
                let cz = (c.cz.clamp(0.0, 1.0) - 0.5) * world;
                let ground = sample_hf_exact(hf, cx, cz);
                let half_h = (c.notch_height_m.max(8.0)) * 0.5;
                let cy = c.elev_m.unwrap_or(ground - half_h * 1.45);
                let rad_a = c.azimuth_deg.to_radians();
                out.push(ResolvedFeature::Overhang {
                    cx,
                    cz,
                    cy,
                    dir_x: rad_a.cos(),
                    dir_z: rad_a.sin(),
                    rad: c.radius_m.max(12.0),
                    depth: c.depth_m.max(12.0),
                    half_h,
                    rough: c.roughness.clamp(0.0, 1.0),
                    noise_p: FractalParams {
                        freq: 0.012,
                        octaves: 3,
                        lacunarity: 2.0,
                        gain: 0.5,
                        seed: c.seed,
                        tileable: false,
                    },
                });
            }
            VolumetricFeature::Arch(c) => {
                let cx = (c.cx.clamp(0.0, 1.0) - 0.5) * world;
                let cz = (c.cz.clamp(0.0, 1.0) - 0.5) * world;
                let ground = sample_hf_exact(hf, cx, cz);
                let base_y = c.base_elev_m.unwrap_or(ground - 6.0);
                let rad_a = c.azimuth_deg.to_radians();
                out.push(ResolvedFeature::Arch {
                    cx,
                    cz,
                    base_y,
                    ax_x: rad_a.cos(),
                    ax_z: rad_a.sin(),
                    span_r: (c.span_m.max(16.0)) * 0.5,
                    arch_h: c.height_m.max(16.0),
                    half_len: (c.length_m.max(16.0)) * 0.5,
                    roof_thick: c.roof_thickness_m.max(12.0),
                    build_bridge: c.build_bridge,
                    rough: c.roughness.clamp(0.0, 1.0),
                    noise_p: FractalParams {
                        freq: 0.015,
                        octaves: 3,
                        lacunarity: 2.0,
                        gain: 0.5,
                        seed: c.seed,
                        tileable: false,
                    },
                });
            }
            VolumetricFeature::Cave(c) => {
                let cx = (c.cx.clamp(0.0, 1.0) - 0.5) * world;
                let cz = (c.cz.clamp(0.0, 1.0) - 0.5) * world;
                let rad_a = c.azimuth_deg.to_radians();
                let dx = rad_a.cos();
                let dz = rad_a.sin();
                let px = -dz;
                let pz = dx;
                let ground = sample_hf_exact(hf, cx, cz);
                let r = c.radius_m.max(10.0);
                let base_y = c.elev_m.unwrap_or(ground - r * 1.85);
                let len = c.length_m.max(r * 2.0);
                let segs = 10usize;
                let mut nodes = Vec::with_capacity(segs + 1);
                for k in 0..=segs {
                    let t = k as f32 / segs as f32;
                    let s = t * len;
                    let sway = (t * std::f32::consts::TAU * 0.85).sin() * c.bend_m;
                    let rise = (t * std::f32::consts::PI).sin() * r * 0.35;
                    nodes.push([cx + dx * s + px * sway, base_y + rise, cz + dz * s + pz * sway]);
                }
                out.push(ResolvedFeature::Cave {
                    nodes,
                    radius: r,
                    rough: c.roughness.clamp(0.0, 1.0),
                    noise_p: FractalParams {
                        freq: 0.018,
                        octaves: 3,
                        lacunarity: 2.0,
                        gain: 0.5,
                        seed: c.seed,
                        tileable: false,
                    },
                });
            }
        }
    }
    out
}

/// Evaluates the combined 3D signed distance field (`< 0` = solid rock, `> 0` = open air).
fn eval_volumetric_sdf(
    wx: f32,
    wy: f32,
    wz: f32,
    surface_y: f32,
    features: &[ResolvedFeature],
) -> f32 {
    let mut d = wy - surface_y;

    for feat in features {
        match feat {
            ResolvedFeature::Overhang {
                cx,
                cz,
                cy,
                dir_x,
                dir_z,
                rad,
                depth,
                half_h,
                rough,
                noise_p,
            } => {
                // Local frame: `along` points into the cliff wall, `across` runs along the cliff face
                let rx = wx - cx;
                let rz = wz - cz;
                let along = rx * dir_x + rz * dir_z;
                let across = -rx * dir_z + rz * dir_x;
                let dy = wy - cy;
                // Ellipsoidal undercut alcove whose center sits at `along = depth * 0.45` so it
                // opens on the cliff front and cuts deep underneath the overhanging rock roof!
                let n = if *rough > 1e-4 {
                    fbm(wx + wy * 0.35, wz - wy * 0.35, *noise_p) * (*rough) * (*half_h) * 0.35
                } else {
                    0.0
                };
                let ex = (along - depth * 0.35) / depth.max(1.0);
                let ez = across / rad.max(1.0);
                let ey = dy / half_h.max(1.0);
                let ellip = ((ex * ex + ey * ey + ez * ez).sqrt() - 1.0) * half_h.min(*depth) + n;
                // Smooth CSG subtraction: carve undercut cavity out of solid terrain
                d = smax(d, -ellip, (*half_h * 0.22).max(4.0));
            }
            ResolvedFeature::Arch {
                cx,
                cz,
                base_y,
                ax_x,
                ax_z,
                span_r,
                arch_h,
                half_len,
                roof_thick,
                build_bridge,
                rough,
                noise_p,
            } => {
                let rx = wx - cx;
                let rz = wz - cz;
                let along = rx * ax_x + rz * ax_z; // along tunnel axis
                let across = -rx * ax_z + rz * ax_x; // across bridge span
                let dy = wy - *base_y;
                let n = if *rough > 1e-4 {
                    fbm(wx + wy * 0.4, wz + wy * 0.4, *noise_p) * (*rough) * (*roof_thick) * 0.30
                } else {
                    0.0
                };

                if *build_bridge {
                    // Sculpted sandstone arch rib (half-torus / parabolic stone bridge anchored into ground)
                    let outer_r = span_r + roof_thick * 1.15;
                    let outer_h = arch_h + roof_thick;
                    let ax_ell = across / outer_r.max(1.0);
                    let ay_ell = (dy.max(0.0)) / outer_h.max(1.0);
                    let ring_d =
                        ((ax_ell * ax_ell + ay_ell * ay_ell).sqrt() - 1.0) * outer_h.min(outer_r);
                    let len_d = along.abs() - *half_len;
                    let floor_d = -dy - roof_thick * 0.6;
                    let bridge_sdf = ring_d.max(len_d).max(floor_d) + n;
                    d = smin(d, bridge_sdf, (*roof_thick * 0.35).max(6.0));
                }

                // Tunnel opening: arched vault punched completely through the bridge / ridge!
                let in_x = across / span_r.max(1.0);
                let in_y = (dy - arch_h * 0.25) / (arch_h * 0.75).max(1.0);
                let vault_d =
                    ((in_x * in_x + in_y * in_y).sqrt() - 1.0) * span_r.min(*arch_h * 0.75);
                let floor_cut = -dy;
                let len_cut = along.abs() - (*half_len * 1.45);
                let tunnel_sdf = vault_d.max(floor_cut).max(len_cut) + n * 0.6;
                d = smax(d, -tunnel_sdf, (*roof_thick * 0.16).max(3.0));
            }
            ResolvedFeature::Cave {
                nodes,
                radius,
                rough,
                noise_p,
            } => {
                let p = [wx, wy, wz];
                let mut min_seg = f32::INFINITY;
                for seg in nodes.windows(2) {
                    let sd = dist_segment_3d(p, seg[0], seg[1]);
                    if sd < min_seg {
                        min_seg = sd;
                    }
                }
                let n = if *rough > 1e-4 {
                    fbm(wx + wy * 0.5, wz - wy * 0.5, *noise_p) * (*rough) * (*radius) * 0.35
                } else {
                    0.0
                };
                let cave_sdf = min_seg - *radius + n;
                d = smax(d, -cave_sdf, (*radius * 0.25).max(3.0));
            }
        }
    }
    d
}

/// Compiled 3D volumetric signed-distance field evaluator supporting sphere-tracing,
/// analytical gradient normals, 3D soft shadows, and 3D volumetric ambient occlusion.
pub struct VolumetricSdf<'a> {
    hf: &'a HeightField,
    features: Vec<ResolvedFeature>,
    pub world_m: f32,
    pub min_y: f32,
    pub max_y: f32,
}

impl<'a> VolumetricSdf<'a> {
    /// Compiles `hf` + 3D volumetric CSG features into a fast sphere-traceable 3D SDF.
    pub fn new(hf: &'a HeightField, features: &[VolumetricFeature]) -> Self {
        let world_m = hf.scale.world_size_m.max(1.0);
        let resolved = resolve_features(hf, features);
        let (mut min_y, mut max_y) = hf.elevation_range();
        for feat in &resolved {
            match feat {
                ResolvedFeature::Arch {
                    base_y,
                    arch_h,
                    roof_thick,
                    ..
                } => {
                    max_y = max_y.max(base_y + arch_h + roof_thick * 1.45);
                    min_y = min_y.min(base_y - roof_thick);
                }
                ResolvedFeature::Cave { nodes, radius, .. } => {
                    for p in nodes {
                        min_y = min_y.min(p[1] - radius * 1.5);
                    }
                }
                ResolvedFeature::Overhang { cy, half_h, .. } => {
                    min_y = min_y.min(cy - half_h * 1.5);
                }
            }
        }
        Self {
            hf,
            features: resolved,
            world_m,
            min_y: min_y - 80.0,
            max_y: max_y + 60.0,
        }
    }

    /// Signed distance at world position `(wx, wy, wz)` (`< 0` solid rock, `> 0` open air).
    #[inline]
    pub fn eval(&self, wx: f32, wy: f32, wz: f32) -> f32 {
        let sy = sample_hf_exact(self.hf, wx, wz);
        eval_volumetric_sdf(wx, wy, wz, sy, &self.features)
    }

    /// Outward-pointing unit 3D surface normal via central finite differences (supports downward
    /// overhang & arch-ceiling normals `ny < 0`).
    #[inline]
    pub fn normal(&self, wx: f32, wy: f32, wz: f32) -> [f32; 3] {
        let eps = (self.hf.cell_size_m() * 0.25).clamp(0.4, 3.0);
        let gx = self.eval(wx + eps, wy, wz) - self.eval(wx - eps, wy, wz);
        let gy = self.eval(wx, wy + eps, wz) - self.eval(wx, wy - eps, wz);
        let gz = self.eval(wx, wy, wz + eps) - self.eval(wx, wy, wz - eps);
        let len = (gx * gx + gy * gy + gz * gz).sqrt();
        if len > 1e-6 {
            [gx / len, gy / len, gz / len]
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// Conservative 3D SDF sphere-tracing along `origin + t * dir` over `[t_min, t_max]`.
    /// Returns `Some(t_hit)` on rock intersection or `None` when the ray escapes cleanly into open sky
    /// (for example, passing straight through a carved natural stone arch).
    pub fn sphere_trace(&self, origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> Option<f32> {
        let mut t = t_min.max(0.0);
        let hit_eps = (self.hf.cell_size_m() * 0.03).clamp(0.12, 0.75);
        let min_step = (self.hf.cell_size_m() * 0.06).clamp(0.25, 1.25);
        let mut prev_t = t;
        let prev_d = self.eval(
            origin[0] + dir[0] * t,
            origin[1] + dir[1] * t,
            origin[2] + dir[2] * t,
        );
        if prev_d <= hit_eps {
            return Some(t);
        }

        for _ in 0..240 {
            if t > t_max {
                break;
            }
            let px = origin[0] + dir[0] * t;
            let py = origin[1] + dir[1] * t;
            let pz = origin[2] + dir[2] * t;
            let d = self.eval(px, py, pz);
            if d <= hit_eps {
                // Bisect sign crossing for crisp sub-meter arch & cliff silhouettes
                let mut lo = prev_t;
                let mut hi = t;
                for _ in 0..7 {
                    let mid = 0.5 * (lo + hi);
                    let md = self.eval(
                        origin[0] + dir[0] * mid,
                        origin[1] + dir[1] * mid,
                        origin[2] + dir[2] * mid,
                    );
                    if md <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(hi);
            }
            prev_t = t;
            // Conservative Lipschitz factor 0.52 prevents over-stepping distorted CSG/noise fields
            let step = (d * 0.52).max(min_step + t * 0.0012);
            t += step;
        }
        None
    }

    /// True 3D SDF soft shadow marching toward `sun_dir` (casts authentic dark shadows under
    /// overhanging cliffs, stone arch lintels, and inside cave entrances).
    pub fn soft_shadow(&self, origin: [f32; 3], sun_dir: [f32; 3], t_max: f32) -> f32 {
        let mut t = (self.hf.cell_size_m() * 0.35).clamp(1.2, 4.5);
        let mut shade = 1.0f32;
        for _ in 0..72 {
            if t > t_max {
                break;
            }
            let d = self.eval(
                origin[0] + sun_dir[0] * t,
                origin[1] + sun_dir[1] * t,
                origin[2] + sun_dir[2] * t,
            );
            if d <= 0.05 {
                return 0.0;
            }
            shade = shade.min((8.0 * d / t).clamp(0.0, 1.0));
            t += (d * 0.55).clamp(1.2, 45.0);
        }
        shade.clamp(0.0, 1.0)
    }

    /// 5-step 3D SDF ambient occlusion along outward surface normal `nrm`.
    pub fn ambient_occlusion(&self, pos: [f32; 3], nrm: [f32; 3]) -> f32 {
        let base_step = (self.hf.cell_size_m() * 0.75).clamp(2.5, 16.0);
        let mut occ = 0.0f32;
        let mut weight = 0.5f32;
        for k in 1..=5 {
            let dist = base_step * (k as f32) * 1.15;
            let d = self.eval(
                pos[0] + nrm[0] * dist,
                pos[1] + nrm[1] * dist,
                pos[2] + nrm[2] * dist,
            );
            occ += weight * ((dist - d).max(0.0) / dist).clamp(0.0, 1.0);
            weight *= 0.58;
        }
        (1.0 - occ * 1.25).clamp(0.10, 1.0)
    }
}

/// 6 Kuhn tetrahedra decomposing a unit cube with strictly positive volume (`det = +1`)
/// and translationally identical shared diagonals across all 6 faces (zero face ambiguity!).
const KUHN_TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 6, 4, 7],
    [0, 4, 5, 7],
    [0, 5, 1, 7],
];

const CUBE_OFFSETS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Extracts a 100% closed, manifold, outward-oriented watertight 3D mesh from `hf` + 3D volumetric
/// SDF features via Kuhn 6-tetrahedra Marching Tetrahedra.
pub fn extract_volumetric_mesh(
    hf: &HeightField,
    features: &[VolumetricFeature],
    cfg: VolumetricMeshConfig,
) -> TerrainMesh {
    let nx = cfg.grid_xz.clamp(16, 160);
    let nz = cfg.grid_xz.clamp(16, 160);
    let ny = cfg.grid_y.clamp(12, 128);
    let world = hf.scale.world_size_m.max(1.0);
    let resolved = resolve_features(hf, features);

    let (mut min_h, mut max_h) = hf.elevation_range();
    for feat in &resolved {
        match feat {
            ResolvedFeature::Arch {
                base_y,
                arch_h,
                roof_thick,
                ..
            } => {
                max_h = max_h.max(base_y + arch_h + roof_thick * 1.4);
                min_h = min_h.min(base_y - roof_thick);
            }
            ResolvedFeature::Cave { nodes, radius, .. } => {
                for p in nodes {
                    min_h = min_h.min(p[1] - radius * 1.5);
                }
            }
            ResolvedFeature::Overhang { cy, half_h, .. } => {
                min_h = min_h.min(cy - half_h * 1.5);
            }
        }
    }

    let y_min = min_h - cfg.base_depth_m.max(40.0);
    let y_max = max_h + 60.0;
    let dx = world / (nx - 3).max(1) as f32;
    let dz = world / (nz - 3).max(1) as f32;
    let dy = (y_max - y_min).max(20.0) / (ny - 3).max(1) as f32;

    // Precompute heightfield surface over (nx, nz)
    let mut surf = vec![0.0f32; nx * nz];
    for iz in 0..nz {
        let wz = ((iz as f32 - 1.0) / (nz - 3).max(1) as f32 - 0.5) * world;
        for ix in 0..nx {
            let wx = ((ix as f32 - 1.0) / (nx - 3).max(1) as f32 - 0.5) * world;
            surf[iz * nx + ix] = sample_hf_exact(hf, wx, wz);
        }
    }

    // Evaluate 3D scalar field with 1-voxel positive air shell on all 6 faces so the extracted
    // mesh is guaranteed to be a completely closed, watertight 3D solid (every edge shared by 2 tris).
    let mut sdf = vec![1.0f32; nx * ny * nz];
    let gidx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;

    for iz in 1..nz - 1 {
        let wz = ((iz as f32 - 1.0) / (nz - 3).max(1) as f32 - 0.5) * world;
        for iy in 1..ny - 1 {
            let wy = y_min + (iy as f32 - 1.0) * dy;
            for ix in 1..nx - 1 {
                let wx = ((ix as f32 - 1.0) / (nx - 3).max(1) as f32 - 0.5) * world;
                let s = surf[iz * nx + ix];
                sdf[gidx(ix, iy, iz)] = eval_volumetric_sdf(wx, wy, wz, s, &resolved);
            }
        }
    }

    let pos_of = |ix: usize, iy: usize, iz: usize| -> [f32; 3] {
        let wx = ((ix as f32 - 1.0) / (nx - 3).max(1) as f32 - 0.5) * world;
        let wy = y_min + (iy as f32 - 1.0) * dy;
        let wz = ((iz as f32 - 1.0) / (nz - 3).max(1) as f32 - 0.5) * world;
        [wx, wy, wz]
    };

    let grad_at = |ix: usize, iy: usize, iz: usize| -> [f32; 3] {
        let xm = ix.saturating_sub(1);
        let xp = (ix + 1).min(nx - 1);
        let ym = iy.saturating_sub(1);
        let yp = (iy + 1).min(ny - 1);
        let zm = iz.saturating_sub(1);
        let zp = (iz + 1).min(nz - 1);
        let gx = (sdf[gidx(xp, iy, iz)] - sdf[gidx(xm, iy, iz)]) / ((xp - xm).max(1) as f32 * dx);
        let gy = (sdf[gidx(ix, yp, iz)] - sdf[gidx(ix, ym, iz)]) / ((yp - ym).max(1) as f32 * dy);
        let gz = (sdf[gidx(ix, iy, zp)] - sdf[gidx(ix, iy, zm)]) / ((zp - zm).max(1) as f32 * dz);
        [gx, gy, gz]
    };

    let mut edge_map = EdgeVertexTable::new(4096);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let mut interp_edge = |a: [usize; 3], b: [usize; 3], fa: f32, fb: f32| -> (u32, [f32; 3]) {
        let ia = gidx(a[0], a[1], a[2]) as u32;
        let ib = gidx(b[0], b[1], b[2]) as u32;
        let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
        let key = ((lo as u64) << 32) | (hi as u64);
        if let Some(vid) = edge_map.get(key) {
            return (vid, positions[vid as usize]);
        }
        let denom = fb - fa;
        let t = if denom.abs() > 1e-8 {
            (-fa / denom).clamp(0.01, 0.99)
        } else {
            0.5
        };
        let pa = pos_of(a[0], a[1], a[2]);
        let pb = pos_of(b[0], b[1], b[2]);
        let p = [
            pa[0] + (pb[0] - pa[0]) * t,
            pa[1] + (pb[1] - pa[1]) * t,
            pa[2] + (pb[2] - pa[2]) * t,
        ];
        let ga = grad_at(a[0], a[1], a[2]);
        let gb = grad_at(b[0], b[1], b[2]);
        let nx_v = ga[0] + (gb[0] - ga[0]) * t;
        let ny_v = ga[1] + (gb[1] - ga[1]) * t;
        let nz_v = ga[2] + (gb[2] - ga[2]) * t;
        let nlen = (nx_v * nx_v + ny_v * ny_v + nz_v * nz_v).sqrt().max(1e-8);
        let nrm = [nx_v / nlen, ny_v / nlen, nz_v / nlen];
        let uv = [
            (p[0] / world + 0.5).clamp(0.0, 1.0),
            (p[2] / world + 0.5).clamp(0.0, 1.0),
        ];
        let vid = positions.len() as u32;
        positions.push(p);
        normals.push(nrm);
        uvs.push(uv);
        edge_map.insert(key, vid);
        (vid, p)
    };

    let emit_oriented = |indices: &mut Vec<u32>,
                         v0: (u32, [f32; 3]),
                         v1: (u32, [f32; 3]),
                         v2: (u32, [f32; 3]),
                         outward_ref: [f32; 3]| {
        let (p0, p1, p2) = (v0.1, v1.1, v2.1);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let dot = cr[0] * outward_ref[0] + cr[1] * outward_ref[1] + cr[2] * outward_ref[2];
        if dot >= 0.0 {
            indices.extend_from_slice(&[v0.0, v1.0, v2.0]);
        } else {
            indices.extend_from_slice(&[v0.0, v2.0, v1.0]);
        }
    };

    for iz in 0..nz - 1 {
        for iy in 0..ny - 1 {
            for ix in 0..nx - 1 {
                let mut c_val = [0.0f32; 8];
                let mut any_in = false;
                let mut any_out = false;
                for (c, off) in CUBE_OFFSETS.iter().enumerate() {
                    let v = sdf[gidx(ix + off[0], iy + off[1], iz + off[2])];
                    c_val[c] = v;
                    if v < 0.0 {
                        any_in = true;
                    } else {
                        any_out = true;
                    }
                }
                if !any_in || !any_out {
                    continue;
                }

                for tet in &KUHN_TETS {
                    let mut inside = [0usize; 4];
                    let mut outside = [0usize; 4];
                    let mut n_in = 0usize;
                    let mut n_out = 0usize;
                    for &c in tet {
                        if c_val[c] < 0.0 {
                            inside[n_in] = c;
                            n_in += 1;
                        } else {
                            outside[n_out] = c;
                            n_out += 1;
                        }
                    }
                    if n_in == 0 || n_out == 0 {
                        continue;
                    }

                    let coord = |c: usize| -> [usize; 3] {
                        let o = CUBE_OFFSETS[c];
                        [ix + o[0], iy + o[1], iz + o[2]]
                    };

                    if n_in == 1 {
                        let a = inside[0];
                        let (b, c, d) = (outside[0], outside[1], outside[2]);
                        let v0 = interp_edge(coord(a), coord(b), c_val[a], c_val[b]);
                        let v1 = interp_edge(coord(a), coord(c), c_val[a], c_val[c]);
                        let v2 = interp_edge(coord(a), coord(d), c_val[a], c_val[d]);
                        let pa = pos_of(coord(a)[0], coord(a)[1], coord(a)[2]);
                        let pb = pos_of(coord(b)[0], coord(b)[1], coord(b)[2]);
                        let pc = pos_of(coord(c)[0], coord(c)[1], coord(c)[2]);
                        let pd = pos_of(coord(d)[0], coord(d)[1], coord(d)[2]);
                        let out_dir = [
                            (pb[0] + pc[0] + pd[0]) / 3.0 - pa[0],
                            (pb[1] + pc[1] + pd[1]) / 3.0 - pa[1],
                            (pb[2] + pc[2] + pd[2]) / 3.0 - pa[2],
                        ];
                        emit_oriented(&mut indices, v0, v1, v2, out_dir);
                    } else if n_in == 3 {
                        let a = outside[0];
                        let (b, c, d) = (inside[0], inside[1], inside[2]);
                        let v0 = interp_edge(coord(b), coord(a), c_val[b], c_val[a]);
                        let v1 = interp_edge(coord(c), coord(a), c_val[c], c_val[a]);
                        let v2 = interp_edge(coord(d), coord(a), c_val[d], c_val[a]);
                        let pa = pos_of(coord(a)[0], coord(a)[1], coord(a)[2]);
                        let pb = pos_of(coord(b)[0], coord(b)[1], coord(b)[2]);
                        let pc = pos_of(coord(c)[0], coord(c)[1], coord(c)[2]);
                        let pd = pos_of(coord(d)[0], coord(d)[1], coord(d)[2]);
                        let out_dir = [
                            pa[0] - (pb[0] + pc[0] + pd[0]) / 3.0,
                            pa[1] - (pb[1] + pc[1] + pd[1]) / 3.0,
                            pa[2] - (pb[2] + pc[2] + pd[2]) / 3.0,
                        ];
                        emit_oriented(&mut indices, v0, v1, v2, out_dir);
                    } else {
                        // n_in == 2, n_out == 2 -> quad split cleanly along diagonal (v_ac, v_bd)
                        let (a, b) = (inside[0], inside[1]);
                        let (c, d) = (outside[0], outside[1]);
                        let v_ac = interp_edge(coord(a), coord(c), c_val[a], c_val[c]);
                        let v_ad = interp_edge(coord(a), coord(d), c_val[a], c_val[d]);
                        let v_bc = interp_edge(coord(b), coord(c), c_val[b], c_val[c]);
                        let v_bd = interp_edge(coord(b), coord(d), c_val[b], c_val[d]);
                        let pa = pos_of(coord(a)[0], coord(a)[1], coord(a)[2]);
                        let pb = pos_of(coord(b)[0], coord(b)[1], coord(b)[2]);
                        let pc = pos_of(coord(c)[0], coord(c)[1], coord(c)[2]);
                        let pd = pos_of(coord(d)[0], coord(d)[1], coord(d)[2]);
                        let out_dir = [
                            0.5 * (pc[0] + pd[0] - pa[0] - pb[0]),
                            0.5 * (pc[1] + pd[1] - pa[1] - pb[1]),
                            0.5 * (pc[2] + pd[2] - pa[2] - pb[2]),
                        ];
                        emit_oriented(&mut indices, v_ac, v_ad, v_bd, out_dir);
                        emit_oriented(&mut indices, v_ac, v_bd, v_bc, out_dir);
                    }
                }
            }
        }
    }

    TerrainMesh {
        positions,
        normals,
        uvs,
        indices,
        grid_size: nx,
        max_error_m: dx.max(dy),
    }
}

/// Strictly verifies that a 3D volumetric mesh is a **100% closed, watertight, manifold 3D solid**:
/// every undirected edge is shared by **exactly 2 triangles** (zero open holes, zero T-junctions,
/// zero non-manifold edges, zero degenerate triangles).
pub fn verify_closed_manifold(mesh: &TerrainMesh) -> Result<(), String> {
    if mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
        return Err("empty or invalid volumetric mesh index buffer".into());
    }
    let mut edges: Vec<u64> = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        if a == b || b == c || c == a {
            return Err(format!("degenerate volumetric triangle ({a}, {b}, {c})"));
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            edges.push(((lo as u64) << 32) | (hi as u64));
        }
    }
    let mut order: Vec<usize> = (0..edges.len()).collect();
    crate::parallel::sort_slice_by(&mut order, |&i, &j| edges[i].cmp(&edges[j]));
    let mut pos = 0usize;
    while pos < order.len() {
        let key = edges[order[pos]];
        let mut end = pos + 1;
        while end < order.len() && edges[order[end]] == key {
            end += 1;
        }
        let cnt = end - pos;
        pos = end;
        if cnt != 2 {
            let u = (key >> 32) as u32;
            let v = (key & 0xFFFF_FFFF) as u32;
            return Err(format!(
                "volumetric mesh edge ({u}, {v}) shared by {cnt} triangles (expected 2 for closed manifold)"
            ));
        }
    }
    Ok(())
}

/// Casts vertical rays at `(wx, wz)` across a `probe_grid × probe_grid` sampling pattern and
/// returns the maximum number of distinct surface Y-intersections found in a single `(x, z)` column.
///
/// For any closed 2.5D heightfield block, a vertical ray intersects at most **2** surfaces (bottom
/// slab + top surface). A count of **`>= 4`** (or **`>= 3`** above the bottom slab) mathematically
/// proves true 3D overhanging geometry (e.g. arch ceiling + arch roof, cave ceiling + top terrain,
/// or overhanging cliff lip)!
pub fn count_max_column_intersections(mesh: &TerrainMesh, probe_grid: usize) -> usize {
    if mesh.positions.is_empty() {
        return 0;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for p in &mesh.positions {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_z = min_z.min(p[2]);
        max_z = max_z.max(p[2]);
    }
    let g = probe_grid.clamp(8, 64);
    let mut max_hits = 0usize;
    let mut hits: Vec<f32> = Vec::new();

    for pz in 1..g {
        let wz = min_z + (pz as f32 / g as f32) * (max_z - min_z);
        for px in 1..g {
            let wx = min_x + (px as f32 / g as f32) * (max_x - min_x);
            hits.clear();
            for tri in mesh.indices.chunks_exact(3) {
                let a = mesh.positions[tri[0] as usize];
                let b = mesh.positions[tri[1] as usize];
                let c = mesh.positions[tri[2] as usize];
                let tx_min = a[0].min(b[0]).min(c[0]);
                let tx_max = a[0].max(b[0]).max(c[0]);
                if wx < tx_min || wx > tx_max {
                    continue;
                }
                let tz_min = a[2].min(b[2]).min(c[2]);
                let tz_max = a[2].max(b[2]).max(c[2]);
                if wz < tz_min || wz > tz_max {
                    continue;
                }
                // 2D barycentric test in XZ plane
                let v0x = c[0] - a[0];
                let v0z = c[2] - a[2];
                let v1x = b[0] - a[0];
                let v1z = b[2] - a[2];
                let v2x = wx - a[0];
                let v2z = wz - a[2];
                let den = v0x * v1z - v1x * v0z;
                if den.abs() < 1e-8 {
                    continue;
                }
                let u = (v2x * v1z - v1x * v2z) / den;
                let v = (v0x * v2z - v2x * v0z) / den;
                if u >= -1e-5 && v >= -1e-5 && u + v <= 1.0 + 1e-5 {
                    let y = a[1] + u * (c[1] - a[1]) + v * (b[1] - a[1]);
                    hits.push(y);
                }
            }
            crate::parallel::sort_f32_asc(&mut hits);
            // Deduplicate hits within 1.5m (shared triangle edge crossings)
            let mut distinct = 0usize;
            let mut last_y = f32::NEG_INFINITY;
            for &y in &hits {
                if y - last_y > 1.5 {
                    distinct += 1;
                    last_y = y;
                }
            }
            if distinct > max_hits {
                max_hits = distinct;
            }
        }
    }
    max_hits
}

/// Extracts and writes a watertight 3D volumetric `.glb` mesh directly to `path`.
pub fn export_volumetric_glb(
    path: &Path,
    hf: &HeightField,
    features: &[VolumetricFeature],
    cfg: VolumetricMeshConfig,
) -> io::Result<TerrainMesh> {
    let mesh = extract_volumetric_mesh(hf, features, cfg);
    write_glb(path, &mesh)?;
    Ok(mesh)
}

/// Extracts and writes a watertight 3D volumetric `.obj` mesh directly to `path`.
pub fn export_volumetric_obj(
    path: &Path,
    hf: &HeightField,
    features: &[VolumetricFeature],
    cfg: VolumetricMeshConfig,
) -> io::Result<TerrainMesh> {
    let mesh = extract_volumetric_mesh(hf, features, cfg);
    write_obj(path, &mesh)?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_fbm};

    #[test]
    fn volumetric_arch_cave_and_overhang_produce_closed_manifold_3d_geometry() {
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
        apply_fbm(&mut hf, FractalParams::default(), 220.0, BlendMode::Replace);

        let features = [
            VolumetricFeature::Arch(ArchConfig {
                cx: 0.50,
                cz: 0.50,
                azimuth_deg: 0.0,
                span_m: 180.0,
                height_m: 130.0,
                length_m: 140.0,
                roof_thickness_m: 60.0,
                base_elev_m: None,
                build_bridge: true,
                roughness: 0.15,
                seed: 7,
            }),
            VolumetricFeature::Cave(CaveConfig {
                cx: 0.28,
                cz: 0.30,
                azimuth_deg: 35.0,
                length_m: 240.0,
                radius_m: 45.0,
                elev_m: None,
                bend_m: 40.0,
                roughness: 0.2,
                seed: 13,
            }),
            VolumetricFeature::OverhangCliff(OverhangCliffConfig {
                cx: 0.72,
                cz: 0.68,
                radius_m: 110.0,
                depth_m: 85.0,
                azimuth_deg: 180.0,
                elev_m: None,
                notch_height_m: 75.0,
                roughness: 0.2,
                seed: 29,
            }),
        ];

        let mesh = extract_volumetric_mesh(
            &hf,
            &features,
            VolumetricMeshConfig {
                grid_xz: 40,
                grid_y: 28,
                base_depth_m: 160.0,
            },
        );

        assert!(mesh.triangle_count() > 2000, "too few triangles: {}", mesh.triangle_count());
        verify_closed_manifold(&mesh).expect("volumetric mesh must be 100% closed manifold");

        // Closed 2.5D slab has max 2 intersections per (x,z) column; arch/cave/overhang MUST produce >= 4!
        let max_z_hits = count_max_column_intersections(&mesh, 24);
        assert!(
            max_z_hits >= 4,
            "expected >= 4 vertical intersections proving true 3D overhang/arch/cave topology, got {max_z_hits}"
        );
    }

    #[test]
    fn volumetric_sdf_rays_pass_through_arch_to_sky_and_hit_lintel_and_floor() {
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
        hf.bedrock.fill(120.0);
        let arch = VolumetricFeature::Arch(ArchConfig {
            cx: 0.50,
            cz: 0.50,
            azimuth_deg: 0.0, // tunnel axis runs along +X
            span_m: 180.0,
            height_m: 130.0,
            length_m: 140.0,
            roof_thickness_m: 60.0,
            base_elev_m: Some(120.0),
            build_bridge: true,
            roughness: 0.05,
            seed: 11,
        });
        let sdf = VolumetricSdf::new(&hf, &[arch]);

        // Horizontal ray along +X straight through the open arch vault (y = 120 + 55 = 175) -> MUST see open sky!
        let ray_through = sdf.sphere_trace([-300.0, 175.0, 0.0], [1.0, 0.0, 0.0], 1.0, 700.0);
        assert!(
            ray_through.is_none(),
            "ray passing through carved arch opening must hit open sky, got {ray_through:?}"
        );

        // Horizontal ray aimed at the solid sandstone bridge lintel above (y = 120 + 130 + 25 = 275) -> MUST hit rock!
        let ray_roof = sdf.sphere_trace([-300.0, 275.0, 0.0], [1.0, 0.0, 0.0], 1.0, 700.0);
        assert!(
            ray_roof.is_some(),
            "ray aimed at arch stone roof lintel must hit rock"
        );

        // Horizontal ray aimed into the ground below the arch floor (y = 100) -> MUST hit rock!
        let ray_floor = sdf.sphere_trace([-300.0, 100.0, 0.0], [1.0, 0.0, 0.0], 1.0, 700.0);
        assert!(
            ray_floor.is_some(),
            "ray aimed at terrain floor beneath arch must hit rock"
        );
    }
}
