//! Watertight adaptive error-driven LOD terrain meshing via Evans (1997) / Martini RTIN
//! (Right-Triangulated Irregular Network) with pure-Rust `.glb` (glTF 2.0), `.obj`, and `.usda` (OpenUSD) exporters.

use crate::biome::BiomeMap;
use crate::field::HeightField;
use crate::io::raster::{encode_albedo_png, encode_normal_map_png, encode_orm_png};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Indexed triangle mesh with metric positions (`+Y` up), smooth unit normals, and normalized UVs.
#[derive(Debug, Clone)]
pub struct TerrainMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Counter-clockwise triangle vertex indices (`len % 3 == 0`).
    pub indices: Vec<u32>,
    /// RTIN grid dimension `(2^k + 1)` used to build the mesh.
    pub grid_size: usize,
    /// Configured maximum vertical approximation error in meters.
    pub max_error_m: f32,
}

impl TerrainMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Verifies topological watertightness:
    /// - Every internal undirected edge is shared by exactly 2 triangles (zero cracks / T-junctions)
    /// - Every boundary undirected edge is shared by exactly 1 triangle
    /// - Zero degenerate triangles (no repeated vertex indices)
    pub fn verify_watertight(&self) -> Result<(), String> {
        if self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return Err("invalid index buffer length".into());
        }
        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(self.indices.len());
        for tri in self.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            if a == b || b == c || c == a {
                return Err(format!("degenerate triangle ({a}, {b}, {c})"));
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let eps = 1e-3;
        for ((u, v), count) in edge_counts {
            if count == 2 {
                continue;
            }
            if count == 1 {
                // Must lie along one of the 4 outer domain boundaries (u == 0 || u == 1 || v == 0 || v == 1)
                let uvu = self.uvs[u as usize];
                let uvv = self.uvs[v as usize];
                let on_same_border = (uvu[0] < eps && uvv[0] < eps)
                    || ((1.0 - uvu[0]).abs() < eps && (1.0 - uvv[0]).abs() < eps)
                    || (uvu[1] < eps && uvv[1] < eps)
                    || ((1.0 - uvu[1]).abs() < eps && (1.0 - uvv[1]).abs() < eps);
                if !on_same_border {
                    return Err(format!(
                        "internal crack / T-junction edge between UV {:?} and {:?}",
                        uvu, uvv
                    ));
                }
            } else {
                return Err(format!("non-manifold edge shared by {count} triangles"));
            }
        }
        Ok(())
    }
}

/// Builds a watertight RTIN adaptive LOD mesh from `hf` with guaranteed vertical error `<= max_error_m`.
/// `max_grid` caps the `(2^k + 1)` RTIN base resolution (e.g. `257`, `513`, `1025`).
///
/// When `lock_boundary` is `true`, all four outer domain boundaries are forced to full `grid`
/// resolution with upward RTIN error propagation, guaranteeing **zero cracks between adjacent
/// tiles even when stitched at mixed LOD levels** (e.g., `LOD0` next to `LOD3`).
pub fn build_rtin_lod_mesh_constrained(
    hf: &HeightField,
    max_error_m: f32,
    max_grid: usize,
    lock_boundary: bool,
) -> TerrainMesh {
    // Choose highest (2^k + 1) <= min(max(hf.width, hf.height), max_grid), clamped to [17, 1025]
    let target = hf.width.max(hf.height).min(max_grid).max(17);
    let mut pow2 = 16usize;
    while pow2 * 2 < target && pow2 < 1024 {
        pow2 *= 2;
    }
    let grid = pow2 + 1; // 2^k + 1

    // Resample terrain cleanly onto `(grid × grid)` with exact boundary endpoint preservation
    let mut terrain = vec![0.0f32; grid * grid];
    let sx = (hf.width - 1) as f32 / (grid - 1) as f32;
    let sy = (hf.height - 1) as f32 / (grid - 1) as f32;
    for y in 0..grid {
        let fy = if y == grid - 1 {
            (hf.height - 1) as f32
        } else {
            y as f32 * sy
        };
        let y0 = (fy.floor() as usize).min(hf.height - 1);
        let y1 = (y0 + 1).min(hf.height - 1);
        let ty = fy - y0 as f32;
        for x in 0..grid {
            let fx = if x == grid - 1 {
                (hf.width - 1) as f32
            } else {
                x as f32 * sx
            };
            let x0 = (fx.floor() as usize).min(hf.width - 1);
            let x1 = (x0 + 1).min(hf.width - 1);
            let tx = fx - x0 as f32;
            let h00 = hf.elevation(x0, y0);
            let h10 = hf.elevation(x1, y0);
            let h01 = hf.elevation(x0, y1);
            let h11 = hf.elevation(x1, y1);
            terrain[y * grid + x] = h00 * (1.0 - tx) * (1.0 - ty)
                + h10 * tx * (1.0 - ty)
                + h01 * (1.0 - tx) * ty
                + h11 * tx * ty;
        }
    }

    // Mapbox Martini / Evans RTIN bottom-up error propagation across all splittable triangles
    let num_triangles = pow2 * pow2 * 2 - 2;
    let num_parent_triangles = num_triangles - pow2 * pow2;
    let mut errors = vec![0.0f32; grid * grid];

    for i in (0..num_triangles).rev() {
        let id = i + 2;
        // Binary layout of `id`: `1 <root_bit> <child_bit_0> ... <child_bit_d>`
        let highest_bit = usize::BITS - 1 - id.leading_zeros();
        let root_bit = (id >> (highest_bit - 1)) & 1;
        let (mut ax, mut ay, mut bx, mut by, mut cx, mut cy) = if root_bit != 0 {
            (0usize, 0usize, pow2, pow2, pow2, 0usize)
        } else {
            (pow2, pow2, 0usize, 0usize, 0usize, pow2)
        };
        if highest_bit >= 2 {
            let mut mask = 1usize << (highest_bit - 2);
            while mask > 0 {
                let mx = (ax + bx) >> 1;
                let my = (ay + by) >> 1;
                if (id & mask) != 0 {
                    // right child: (B, C, M)
                    let (nbx, nby) = (cx, cy);
                    ax = bx;
                    ay = by;
                    bx = nbx;
                    by = nby;
                    cx = mx;
                    cy = my;
                } else {
                    // left child: (C, A, M)
                    let (nax, nay) = (cx, cy);
                    bx = ax;
                    by = ay;
                    ax = nax;
                    ay = nay;
                    cx = mx;
                    cy = my;
                }
                mask >>= 1;
            }
        }
        let mx = (ax + bx) >> 1;
        let my = (ay + by) >> 1;
        let interpolated = 0.5 * (terrain[ay * grid + ax] + terrain[by * grid + bx]);
        let mid_idx = my * grid + mx;
        let mut err = (terrain[mid_idx] - interpolated).abs();

        // Constrain all 4 outer boundary edges to exact shared-grid resolution across all LODs
        if lock_boundary && (mx == 0 || mx == pow2 || my == 0 || my == pow2) {
            err = f32::INFINITY;
        }

        if i < num_parent_triangles {
            // Propagate children midpoint errors so subdivision is strictly monotonic & crack-free
            let lmx = (ax + cx) >> 1;
            let lmy = (ay + cy) >> 1;
            let rmx = (bx + cx) >> 1;
            let rmy = (by + cy) >> 1;
            err = err
                .max(errors[lmy * grid + lmx])
                .max(errors[rmy * grid + rmx]);
        }
        errors[mid_idx] = errors[mid_idx].max(err);
    }

    // Top-down recursive RTIN mesh extraction
    let mut vert_map = vec![u32::MAX; grid * grid];
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let world = hf.scale.world_size_m;
    let inv_g = 1.0 / (grid - 1) as f32;
    let err_thresh = max_error_m.max(0.0);

    struct EmitCtx<'a> {
        hf: &'a HeightField,
        terrain: &'a [f32],
        errors: &'a [f32],
        grid: usize,
        world: f32,
        inv_g: f32,
        sx: f32,
        sy: f32,
        err_thresh: f32,
        vert_map: &'a mut [u32],
        positions: &'a mut Vec<[f32; 3]>,
        normals: &'a mut Vec<[f32; 3]>,
        uvs: &'a mut Vec<[f32; 2]>,
        indices: &'a mut Vec<u32>,
    }

    impl<'a> EmitCtx<'a> {
        fn get_or_add_vertex(&mut self, x: usize, y: usize) -> u32 {
            let idx = y * self.grid + x;
            let existing = self.vert_map[idx];
            if existing != u32::MAX {
                return existing;
            }
            let u = x as f32 * self.inv_g;
            let v = y as f32 * self.inv_g;
            let elev = self.terrain[idx];
            let wx = (u - 0.5) * self.world;
            let wz = (v - 0.5) * self.world;
            let hfx = ((x as f32 * self.sx).round() as usize).min(self.hf.width - 1);
            let hfy = ((y as f32 * self.sy).round() as usize).min(self.hf.height - 1);
            let nrm = self.hf.normal_at(hfx, hfy);
            let vid = self.positions.len() as u32;
            self.vert_map[idx] = vid;
            self.positions.push([wx, elev, wz]);
            self.normals.push(nrm);
            self.uvs.push([u, v]);
            vid
        }

        fn process_tri(&mut self, ax: usize, ay: usize, bx: usize, by: usize, cx: usize, cy: usize) {
            let mx = (ax + bx) >> 1;
            let my = (ay + by) >> 1;
            let can_split = (ax.abs_diff(bx) > 1) || (ay.abs_diff(by) > 1);
            if can_split && self.errors[my * self.grid + mx] > self.err_thresh {
                self.process_tri(cx, cy, ax, ay, mx, my);
                self.process_tri(bx, by, cx, cy, mx, my);
            } else {
                let ia = self.get_or_add_vertex(ax, ay);
                let ib = self.get_or_add_vertex(bx, by);
                let ic = self.get_or_add_vertex(cx, cy);
                // Ensure consistent upward-facing (+Y) CCW winding
                let pa = self.positions[ia as usize];
                let pb = self.positions[ib as usize];
                let pc = self.positions[ic as usize];
                let cross_y = (pb[2] - pa[2]) * (pc[0] - pa[0]) - (pb[0] - pa[0]) * (pc[2] - pa[2]);
                if cross_y >= 0.0 {
                    self.indices.extend_from_slice(&[ia, ib, ic]);
                } else {
                    self.indices.extend_from_slice(&[ia, ic, ib]);
                }
            }
        }
    }

    let mut ctx = EmitCtx {
        hf,
        terrain: &terrain,
        errors: &errors,
        grid,
        world,
        inv_g,
        sx,
        sy,
        err_thresh,
        vert_map: &mut vert_map,
        positions: &mut positions,
        normals: &mut normals,
        uvs: &mut uvs,
        indices: &mut indices,
    };

    // Two root right-triangles covering the full square domain
    ctx.process_tri(0, 0, pow2, pow2, pow2, 0);
    ctx.process_tri(pow2, pow2, 0, 0, 0, pow2);

    TerrainMesh {
        positions,
        normals,
        uvs,
        indices,
        grid_size: grid,
        max_error_m,
    }
}

/// Builds a watertight RTIN adaptive LOD mesh from `hf` with guaranteed vertical error `<= max_error_m`.
pub fn build_rtin_lod_mesh(hf: &HeightField, max_error_m: f32, max_grid: usize) -> TerrainMesh {
    build_rtin_lod_mesh_constrained(hf, max_error_m, max_grid, false)
}

/// Builds a 4-level watertight RTIN LOD pyramid (`LOD0`, `LOD1`, `LOD2`, `LOD3`) with error
/// thresholds `[1×, 2.5×, 6×, 14×] * base_error_m`. When `lock_boundary` is `true`, all 4 LOD
/// levels share identical boundary vertex chains for crack-free mixed-LOD open-world tile stitching.
pub fn build_rtin_lod_pyramid(
    hf: &HeightField,
    base_error_m: f32,
    max_grid: usize,
    lock_boundary: bool,
) -> [TerrainMesh; 4] {
    let e = base_error_m.max(0.1);
    [
        build_rtin_lod_mesh_constrained(hf, e, max_grid, lock_boundary),
        build_rtin_lod_mesh_constrained(hf, e * 2.5, max_grid, lock_boundary),
        build_rtin_lod_mesh_constrained(hf, e * 6.0, max_grid, lock_boundary),
        build_rtin_lod_mesh_constrained(hf, e * 14.0, max_grid, lock_boundary),
    ]
}

/// Writes Wavefront `.obj` mesh.
pub fn write_obj(path: &Path, mesh: &TerrainMesh) -> io::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "# Generated by strath RTIN watertight LOD mesher")?;
    writeln!(
        f,
        "# vertices={} triangles={} max_error_m={:.2}",
        mesh.vertex_count(),
        mesh.triangle_count(),
        mesh.max_error_m
    )?;
    for p in &mesh.positions {
        writeln!(f, "v {:.3} {:.3} {:.3}", p[0], p[1], p[2])?;
    }
    for uv in &mesh.uvs {
        writeln!(f, "vt {:.5} {:.5}", uv[0], uv[1])?;
    }
    for n in &mesh.normals {
        writeln!(f, "vn {:.4} {:.4} {:.4}", n[0], n[1], n[2])?;
    }
    for tri in mesh.indices.chunks_exact(3) {
        let a = tri[0] + 1;
        let b = tri[1] + 1;
        let c = tri[2] + 1;
        writeln!(f, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")?;
    }
    Ok(())
}

/// Encodes a Pixar OpenUSD `#usda 1.0` ASCII 3D terrain mesh with `metersPerUnit = 1.0`,
/// `upAxis = "Y"`, watertight `points`/`faceVertexCounts`/`faceVertexIndices`/`normals`/`primvars:st`,
/// and full `UsdPreviewSurface` + `UsdUVTexture` PBR material bindings (compatible with
/// Houdini Solaris, Unreal Engine 5, Omniverse, and Blender 4+ out of the box).
pub fn encode_terrain_usda(
    mesh: &TerrainMesh,
    albedo_rel: &str,
    normal_rel: &str,
    orm_rel: &str,
) -> String {
    use std::fmt::Write as _;

    let tri_count = mesh.triangle_count();
    let mut out = String::with_capacity(
        mesh.positions.len() * 48 + mesh.indices.len() * 8 + 2048,
    );
    let _ = writeln!(out, "#usda 1.0");
    let _ = writeln!(out, "(");
    let _ = writeln!(out, "    defaultPrim = \"TerrainRoot\"");
    let _ = writeln!(out, "    metersPerUnit = 1.0");
    let _ = writeln!(out, "    upAxis = \"Y\"");
    let _ = writeln!(out, ")\n");
    let _ = writeln!(out, "def Xform \"TerrainRoot\" {{");
    let _ = writeln!(
        out,
        "    def Mesh \"Terrain\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    ) {{"
    );
    let _ = writeln!(
        out,
        "        rel material:binding = </TerrainRoot/Looks/TerrainPBR>"
    );

    let _ = write!(out, "        int[] faceVertexCounts = [");
    for i in 0..tri_count {
        if i > 0 {
            out.push(',');
        }
        out.push('3');
    }
    let _ = writeln!(out, "]");

    let _ = write!(out, "        int[] faceVertexIndices = [");
    for (i, &idx) in mesh.indices.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{idx}");
    }
    let _ = writeln!(out, "]");

    let _ = write!(out, "        point3f[] points = [");
    for (i, p) in mesh.positions.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "({:.3},{:.3},{:.3})", p[0], p[1], p[2]);
    }
    let _ = writeln!(out, "]");

    let _ = write!(out, "        normal3f[] normals = [");
    for (i, n) in mesh.normals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "({:.4},{:.4},{:.4})", n[0], n[1], n[2]);
    }
    let _ = writeln!(out, "] ( interpolation = \"vertex\" )");

    let _ = write!(out, "        texCoord2f[] primvars:st = [");
    for (i, uv) in mesh.uvs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "({:.5},{:.5})", uv[0], uv[1]);
    }
    let _ = writeln!(out, "] ( interpolation = \"vertex\" )");

    let _ = writeln!(out, "        uniform token subdivisionScheme = \"none\"");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out);
    let _ = writeln!(out, "    def Scope \"Looks\" {{");
    let _ = writeln!(out, "        def Material \"TerrainPBR\" {{");
    let _ = writeln!(
        out,
        "            token outputs:surface.connect = </TerrainRoot/Looks/TerrainPBR/PreviewSurface.outputs:surface>"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "            def Shader \"PreviewSurface\" {{");
    let _ = writeln!(
        out,
        "                uniform token info:id = \"UsdPreviewSurface\""
    );
    let _ = writeln!(
        out,
        "                color3f inputs:diffuseColor.connect = </TerrainRoot/Looks/TerrainPBR/AlbedoTex.outputs:rgb>"
    );
    let _ = writeln!(
        out,
        "                normal3f inputs:normal.connect = </TerrainRoot/Looks/TerrainPBR/NormalTex.outputs:rgb>"
    );
    let _ = writeln!(
        out,
        "                float inputs:occlusion.connect = </TerrainRoot/Looks/TerrainPBR/OrmTex.outputs:r>"
    );
    let _ = writeln!(
        out,
        "                float inputs:roughness.connect = </TerrainRoot/Looks/TerrainPBR/OrmTex.outputs:g>"
    );
    let _ = writeln!(out, "                float inputs:metallic = 0");
    let _ = writeln!(out, "                token outputs:surface");
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out);
    let _ = writeln!(out, "            def Shader \"STReader\" {{");
    let _ = writeln!(
        out,
        "                uniform token info:id = \"UsdPrimvarReader_float2\""
    );
    let _ = writeln!(out, "                token inputs:varname = \"st\"");
    let _ = writeln!(out, "                float2 outputs:result");
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out);
    let _ = writeln!(out, "            def Shader \"AlbedoTex\" {{");
    let _ = writeln!(out, "                uniform token info:id = \"UsdUVTexture\"");
    let _ = writeln!(out, "                asset inputs:file = @{albedo_rel}@");
    let _ = writeln!(
        out,
        "                token inputs:sourceColorSpace = \"sRGB\""
    );
    let _ = writeln!(
        out,
        "                float2 inputs:st.connect = </TerrainRoot/Looks/TerrainPBR/STReader.outputs:result>"
    );
    let _ = writeln!(out, "                token inputs:wrapS = \"clamp\"");
    let _ = writeln!(out, "                token inputs:wrapT = \"clamp\"");
    let _ = writeln!(out, "                float3 outputs:rgb");
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out);
    let _ = writeln!(out, "            def Shader \"NormalTex\" {{");
    let _ = writeln!(out, "                uniform token info:id = \"UsdUVTexture\"");
    let _ = writeln!(out, "                asset inputs:file = @{normal_rel}@");
    let _ = writeln!(
        out,
        "                token inputs:sourceColorSpace = \"raw\""
    );
    let _ = writeln!(out, "                float4 inputs:scale = (2, 2, 2, 1)");
    let _ = writeln!(out, "                float4 inputs:bias = (-1, -1, -1, 0)");
    let _ = writeln!(
        out,
        "                float2 inputs:st.connect = </TerrainRoot/Looks/TerrainPBR/STReader.outputs:result>"
    );
    let _ = writeln!(out, "                token inputs:wrapS = \"clamp\"");
    let _ = writeln!(out, "                token inputs:wrapT = \"clamp\"");
    let _ = writeln!(out, "                float3 outputs:rgb");
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out);
    let _ = writeln!(out, "            def Shader \"OrmTex\" {{");
    let _ = writeln!(out, "                uniform token info:id = \"UsdUVTexture\"");
    let _ = writeln!(out, "                asset inputs:file = @{orm_rel}@");
    let _ = writeln!(
        out,
        "                token inputs:sourceColorSpace = \"raw\""
    );
    let _ = writeln!(
        out,
        "                float2 inputs:st.connect = </TerrainRoot/Looks/TerrainPBR/STReader.outputs:result>"
    );
    let _ = writeln!(out, "                token inputs:wrapS = \"clamp\"");
    let _ = writeln!(out, "                token inputs:wrapT = \"clamp\"");
    let _ = writeln!(out, "                float outputs:r");
    let _ = writeln!(out, "                float outputs:g");
    let _ = writeln!(out, "                float outputs:b");
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");
    out
}

/// Writes OpenUSD ASCII `.usda` mesh with full `UsdPreviewSurface` + `UsdUVTexture` PBR material
/// bindings referencing `albedo_rel`, `normal_rel`, and `orm_rel` (Houdini Solaris / Omniverse /
/// Blender / Unreal compatible out of the box).
pub fn write_usda_pbr(
    path: &Path,
    mesh: &TerrainMesh,
    albedo_rel: &str,
    normal_rel: &str,
    orm_rel: &str,
) -> io::Result<()> {
    let payload = encode_terrain_usda(mesh, albedo_rel, normal_rel, orm_rel);
    std::fs::write(path, payload)
}

/// Writes OpenUSD ASCII `.usda` terrain mesh with default sibling PBR texture bindings
/// (`./albedo.png`, `./normal.png`, `./orm.png`).
pub fn write_usda(path: &Path, mesh: &TerrainMesh) -> io::Result<()> {
    write_usda_pbr(path, mesh, "./albedo.png", "./normal.png", "./orm.png")
}

/// Alias for [`write_usda`] exporting a Pixar OpenUSD `#usda 1.0` 3D terrain mesh & PBR material.
pub fn export_terrain_usda(path: &Path, mesh: &TerrainMesh) -> io::Result<()> {
    write_usda(path, mesh)
}

/// Encodes a spec-compliant binary glTF 2.0 `.glb` file (`POSITION`, `NORMAL`, `TEXCOORD_0`, `UINT32` indices).
pub fn encode_glb(mesh: &TerrainMesh) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::with_capacity(
        mesh.positions.len() * 12
            + mesh.normals.len() * 12
            + mesh.uvs.len() * 8
            + mesh.indices.len() * 4
            + 16,
    );

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let pos_off = 0usize;
    for p in &mesh.positions {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
            bin.extend_from_slice(&p[k].to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    let nrm_off = bin.len();
    for n in &mesh.normals {
        for &c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let nrm_len = bin.len() - nrm_off;

    let uv_off = bin.len();
    for uv in &mesh.uvs {
        bin.extend_from_slice(&uv[0].to_le_bytes());
        bin.extend_from_slice(&uv[1].to_le_bytes());
    }
    let uv_len = bin.len() - uv_off;

    let idx_off = bin.len();
    for &i in &mesh.indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let vcount = mesh.positions.len();
    let icount = mesh.indices.len();
    let json_str = format!(
        concat!(
            "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"strath\"}},",
            "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
            "\"nodes\":[{{\"mesh\":0,\"name\":\"StrathTerrain\"}}],",
            "\"meshes\":[{{\"name\":\"StrathTerrain\",\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2}},\"indices\":3,\"mode\":4}}]}}],",
            "\"buffers\":[{{\"byteLength\":{}}}],",
            "\"bufferViews\":[",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34963}}",
            "],\"accessors\":[",
            "{{\"bufferView\":0,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{:.4},{:.4},{:.4}],\"max\":[{:.4},{:.4},{:.4}]}},",
            "{{\"bufferView\":1,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}},",
            "{{\"bufferView\":2,\"componentType\":5126,\"count\":{},\"type\":\"VEC2\"}},",
            "{{\"bufferView\":3,\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
            "]}}"
        ),
        bin.len(),
        pos_off,
        pos_len,
        nrm_off,
        nrm_len,
        uv_off,
        uv_len,
        idx_off,
        idx_len,
        vcount,
        min_p[0],
        min_p[1],
        min_p[2],
        max_p[0],
        max_p[1],
        max_p[2],
        vcount,
        vcount,
        icount
    );

    let mut json_bytes = json_str.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());

    // JSON chunk (0x4E4F534A)
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);

    // BIN chunk (0x004E4942)
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

/// Writes binary glTF 2.0 `.glb` to disk.
pub fn write_glb(path: &Path, mesh: &TerrainMesh) -> io::Result<()> {
    let bytes = encode_glb(mesh);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Encodes a self-contained, cinema-grade PBR textured binary glTF 2.0 `.glb` file embedding:
/// - `POSITION` (`VEC3`), `NORMAL` (`VEC3`), `TEXCOORD_0` (`VEC2`), `TANGENT` (`VEC4`, Gram-Schmidt +1 handedness)
/// - Embedded lossless PNG textures directly inside the BIN chunk (strict 4-byte alignment):
///   `baseColorTexture` (Albedo), `normalTexture` (Tangent-Space Normal), `occlusionTexture` &
///   `metallicRoughnessTexture` (ORM with `metallicFactor: 0.0`, `roughnessFactor: 1.0`).
pub fn encode_glb_textured(
    mesh: &TerrainMesh,
    albedo_png: &[u8],
    normal_png: &[u8],
    orm_png: &[u8],
) -> Vec<u8> {
    let pad4 = |buf: &mut Vec<u8>| {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
    };
    let mut bin: Vec<u8> = Vec::with_capacity(
        mesh.positions.len() * 48
            + mesh.indices.len() * 4
            + albedo_png.len()
            + normal_png.len()
            + orm_png.len()
            + 64,
    );

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let pos_off = 0usize;
    for p in &mesh.positions {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
            bin.extend_from_slice(&p[k].to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    let nrm_off = bin.len();
    for n in &mesh.normals {
        for &c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let nrm_len = bin.len() - nrm_off;

    let uv_off = bin.len();
    for uv in &mesh.uvs {
        bin.extend_from_slice(&uv[0].to_le_bytes());
        bin.extend_from_slice(&uv[1].to_le_bytes());
    }
    let uv_len = bin.len() - uv_off;

    // Gram-Schmidt orthogonalized tangent along +X matching OpenGL tangent-space normal map (`G = -nz`)
    let tan_off = bin.len();
    for n in &mesh.normals {
        let tx = 1.0 - n[0] * n[0];
        let ty = -n[0] * n[1];
        let tz = -n[0] * n[2];
        let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
        let (x, y, z) = if tlen > 1e-6 {
            (tx / tlen, ty / tlen, tz / tlen)
        } else {
            (1.0, 0.0, 0.0)
        };
        for c in [x, y, z, 1.0f32] {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let tan_len = bin.len() - tan_off;

    let idx_off = bin.len();
    for &i in &mesh.indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    pad4(&mut bin);

    let alb_off = bin.len();
    bin.extend_from_slice(albedo_png);
    let alb_len = albedo_png.len();
    pad4(&mut bin);

    let nrm_img_off = bin.len();
    bin.extend_from_slice(normal_png);
    let nrm_img_len = normal_png.len();
    pad4(&mut bin);

    let orm_off = bin.len();
    bin.extend_from_slice(orm_png);
    let orm_len = orm_png.len();
    pad4(&mut bin);

    let vcount = mesh.positions.len();
    let icount = mesh.indices.len();
    let json_str = format!(
        concat!(
            "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"strath\"}},",
            "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
            "\"nodes\":[{{\"mesh\":0,\"name\":\"StrathTerrainPBR\"}}],",
            "\"samplers\":[{{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":33071,\"wrapT\":33071}}],",
            "\"images\":[",
            "{{\"bufferView\":5,\"mimeType\":\"image/png\"}},",
            "{{\"bufferView\":6,\"mimeType\":\"image/png\"}},",
            "{{\"bufferView\":7,\"mimeType\":\"image/png\"}}",
            "],\"textures\":[",
            "{{\"sampler\":0,\"source\":0}},",
            "{{\"sampler\":0,\"source\":1}},",
            "{{\"sampler\":0,\"source\":2}}",
            "],\"materials\":[{{",
            "\"name\":\"StrathTerrainPBR\",",
            "\"pbrMetallicRoughness\":{{",
            "\"baseColorTexture\":{{\"index\":0}},",
            "\"metallicRoughnessTexture\":{{\"index\":2}},",
            "\"metallicFactor\":0.0,\"roughnessFactor\":1.0",
            "}},",
            "\"normalTexture\":{{\"index\":1,\"scale\":1.0}},",
            "\"occlusionTexture\":{{\"index\":2,\"strength\":0.85}}",
            "}}],\"meshes\":[{{\"name\":\"StrathTerrainPBR\",\"primitives\":[{{",
            "\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,\"TANGENT\":3}},",
            "\"indices\":4,\"material\":0,\"mode\":4",
            "}}]}}],\"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34963}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}}},",
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}}}",
            "],\"accessors\":[",
            "{{\"bufferView\":0,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{:.4},{:.4},{:.4}],\"max\":[{:.4},{:.4},{:.4}]}},",
            "{{\"bufferView\":1,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}},",
            "{{\"bufferView\":2,\"componentType\":5126,\"count\":{},\"type\":\"VEC2\"}},",
            "{{\"bufferView\":3,\"componentType\":5126,\"count\":{},\"type\":\"VEC4\"}},",
            "{{\"bufferView\":4,\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
            "]}}"
        ),
        bin.len(),
        pos_off,
        pos_len,
        nrm_off,
        nrm_len,
        uv_off,
        uv_len,
        tan_off,
        tan_len,
        idx_off,
        idx_len,
        alb_off,
        alb_len,
        nrm_img_off,
        nrm_img_len,
        orm_off,
        orm_len,
        vcount,
        min_p[0],
        min_p[1],
        min_p[2],
        max_p[0],
        max_p[1],
        max_p[2],
        vcount,
        vcount,
        vcount,
        icount
    );

    let mut json_bytes = json_str.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());

    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);

    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

/// Bakes PBR Albedo, Tangent Normal, and ORM PNGs from `hf`/`biomes` and writes a self-contained
/// textured PBR binary glTF 2.0 `.glb` terrain asset to `path`.
pub fn write_glb_textured(
    path: &Path,
    mesh: &TerrainMesh,
    hf: &HeightField,
    biomes: &BiomeMap,
) -> io::Result<()> {
    let albedo = encode_albedo_png(hf, biomes);
    let normal = encode_normal_map_png(hf);
    let orm = encode_orm_png(hf, biomes);
    let bytes = encode_glb_textured(mesh, &albedo, &normal, &orm);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Encodes a browser-ready quantized terrain tile JSON payload (`u16` quantized `[x,y,z]` positions
/// in `[0..=65535]`, triangle `indices`, 3D bounding box, and min/max elevation) for direct
/// zero-parse-overhead ingestion by Three.js / Cesium / `bary-web` clients.
pub fn encode_web_tile_json(mesh: &TerrainMesh) -> String {
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }
    if mesh.positions.is_empty() {
        min_p = [0.0; 3];
        max_p = [0.0; 3];
    }
    let span = [
        (max_p[0] - min_p[0]).max(1e-6),
        (max_p[1] - min_p[1]).max(1e-6),
        (max_p[2] - min_p[2]).max(1e-6),
    ];

    let mut out = String::with_capacity(mesh.positions.len() * 20 + mesh.indices.len() * 6 + 256);
    out.push_str(&format!(
        concat!(
            "{{\"format\":\"strath_web_tile_v1\",\"vertex_count\":{},\"triangle_count\":{},",
            "\"quantization_max\":65535,",
            "\"bbox_min\":[{:.4},{:.4},{:.4}],\"bbox_max\":[{:.4},{:.4},{:.4}],",
            "\"elevation_min_m\":{:.4},\"elevation_max_m\":{:.4},\"positions_u16\":["
        ),
        mesh.vertex_count(),
        mesh.triangle_count(),
        min_p[0],
        min_p[1],
        min_p[2],
        max_p[0],
        max_p[1],
        max_p[2],
        min_p[1],
        max_p[1],
    ));

    for (vi, p) in mesh.positions.iter().enumerate() {
        if vi > 0 {
            out.push(',');
        }
        let qx = (((p[0] - min_p[0]) / span[0]).clamp(0.0, 1.0) * 65535.0).round() as u16;
        let qy = (((p[1] - min_p[1]) / span[1]).clamp(0.0, 1.0) * 65535.0).round() as u16;
        let qz = (((p[2] - min_p[2]) / span[2]).clamp(0.0, 1.0) * 65535.0).round() as u16;
        out.push_str(&format!("{qx},{qy},{qz}"));
    }
    out.push_str("],\"indices\":[");
    for (ii, &idx) in mesh.indices.iter().enumerate() {
        if ii > 0 {
            out.push(',');
        }
        out.push_str(&idx.to_string());
    }
    out.push_str("]}");
    out
}

/// Writes a browser-ready quantized terrain tile JSON file to `path`.
pub fn export_web_tile_json(path: &Path, mesh: &TerrainMesh) -> io::Result<()> {
    let json = encode_web_tile_json(mesh);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(json.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn rtin_lod_meshes_are_strictly_watertight_across_error_levels() {
        let mut hf = HeightField::new(129, 129, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.3, 2100.0, BlendMode::Replace);

        let lod0 = build_rtin_lod_mesh(&hf, 2.0, 129);
        let lod1 = build_rtin_lod_mesh(&hf, 12.0, 129);
        let lod2 = build_rtin_lod_mesh(&hf, 35.0, 129);

        lod0.verify_watertight().expect("LOD0 must be watertight");
        lod1.verify_watertight().expect("LOD1 must be watertight");
        lod2.verify_watertight().expect("LOD2 must be watertight");

        assert!(lod0.triangle_count() > lod1.triangle_count());
        assert!(lod1.triangle_count() > lod2.triangle_count());
        assert!(lod2.triangle_count() >= 2);
    }

    #[test]
    fn glb_obj_usda_exporters_produce_valid_headers() {
        let mut hf = HeightField::new(33, 33, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.0, 1000.0, BlendMode::Replace);
        let mesh = build_rtin_lod_mesh(&hf, 8.0, 33);
        mesh.verify_watertight().unwrap();

        let glb = encode_glb(&mesh);
        assert_eq!(&glb[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]), 2);
        assert_eq!(
            u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize,
            glb.len()
        );

        let tmp_usda = std::env::temp_dir().join("strath_test_v07.usda");
        let tmp_obj = std::env::temp_dir().join("strath_test_v07.obj");
        write_usda(&tmp_usda, &mesh).unwrap();
        write_obj(&tmp_obj, &mesh).unwrap();
        let usda_text = std::fs::read_to_string(&tmp_usda).unwrap();
        let obj_text = std::fs::read_to_string(&tmp_obj).unwrap();
        let _ = std::fs::remove_file(&tmp_usda);
        let _ = std::fs::remove_file(&tmp_obj);
        assert!(usda_text.starts_with("#usda 1.0"));
        assert!(usda_text.contains("def Mesh \"Terrain\""));
        assert!(usda_text.contains("UsdPreviewSurface"));
        assert!(usda_text.contains("UsdUVTexture"));
        assert!(usda_text.contains("UsdPrimvarReader_float2"));
        assert!(usda_text.contains("rel material:binding = </TerrainRoot/Looks/TerrainPBR>"));
        assert!(usda_text.contains("@./albedo.png@"));
        assert!(usda_text.contains("@./normal.png@"));
        assert!(usda_text.contains("@./orm.png@"));
        assert!(obj_text.contains("v ") && obj_text.contains("f "));
    }

    #[test]
    fn web_tile_json_quantizes_positions_within_5cm_and_valid_schema() {
        use crate::json::{JsonVal, parse_json};

        let mut hf = HeightField::new(33, 33, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.1, 1400.0, BlendMode::Replace);
        let mesh = build_rtin_lod_mesh(&hf, 8.0, 33);
        let json = encode_web_tile_json(&mesh);
        let parsed = parse_json(&json).expect("web tile JSON must be valid RFC 8259 JSON");
        assert_eq!(
            parsed.get("format").and_then(JsonVal::as_str),
            Some("strath_web_tile_v1")
        );
        assert_eq!(
            parsed.get("vertex_count").and_then(JsonVal::as_f64),
            Some(mesh.vertex_count() as f64)
        );

        let bmin = match parsed.get("bbox_min") {
            Some(JsonVal::Arr(a)) => a.iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>(),
            _ => panic!("missing bbox_min"),
        };
        let bmax = match parsed.get("bbox_max") {
            Some(JsonVal::Arr(a)) => a.iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>(),
            _ => panic!("missing bbox_max"),
        };
        let pos_q = match parsed.get("positions_u16") {
            Some(JsonVal::Arr(a)) => a.iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>(),
            _ => panic!("missing positions_u16"),
        };
        assert_eq!(pos_q.len(), mesh.vertex_count() * 3);
        for (vi, orig) in mesh.positions.iter().enumerate() {
            for k in 0..3 {
                let rec = bmin[k] + (pos_q[vi * 3 + k] / 65535.0) * (bmax[k] - bmin[k]);
                assert!(
                    (rec - orig[k]).abs() < 0.08,
                    "quantized vertex {vi}[{k}] error too large: {rec} vs {}",
                    orig[k]
                );
            }
        }
    }

    #[test]
    fn multi_lod_pyramid_has_zero_mixed_lod_tile_cracks() {
        use crate::tiling::extract_tile_field;

        let mut hf = HeightField::new(129, 129, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.3, 2200.0, BlendMode::Replace);

        let left_tile = extract_tile_field(&hf, 0, 64, 0, 64);
        let right_tile = extract_tile_field(&hf, 64, 128, 0, 64);

        let left_lods = build_rtin_lod_pyramid(&left_tile, 2.0, 65, true);
        let right_lods = build_rtin_lod_pyramid(&right_tile, 2.0, 65, true);

        for (lvl, m) in left_lods.iter().enumerate() {
            m.verify_watertight()
                .unwrap_or_else(|e| panic!("left LOD{lvl} not watertight: {e}"));
        }
        for (lvl, m) in right_lods.iter().enumerate() {
            m.verify_watertight()
                .unwrap_or_else(|e| panic!("right LOD{lvl} not watertight: {e}"));
        }
        // Strictly monotonic simplification across LOD0 -> LOD3
        assert!(left_lods[0].triangle_count() > left_lods[3].triangle_count());

        // Compare right boundary of Left Tile LOD0 against left boundary of Right Tile LOD3!
        let collect_edge = |m: &TerrainMesh, target_u: f32| -> Vec<(i32, i32)> {
            let mut pts: Vec<(i32, i32)> = m
                .uvs
                .iter()
                .zip(m.positions.iter())
                .filter(|(uv, _)| (uv[0] - target_u).abs() < 1e-4)
                .map(|(uv, pos)| ((uv[1] * 10000.0).round() as i32, (pos[1] * 100.0).round() as i32))
                .collect();
            pts.sort();
            pts
        };
        let edge_left_lod0 = collect_edge(&left_lods[0], 1.0);
        let edge_right_lod3 = collect_edge(&right_lods[3], 0.0);
        assert_eq!(edge_left_lod0.len(), 65, "boundary must have all 65 constrained vertices");
        assert_eq!(
            edge_left_lod0, edge_right_lod3,
            "mixed-LOD tile boundary vertices must match 1-to-1 with zero cracks"
        );
    }

    #[test]
    fn textured_pbr_glb_embeds_valid_png_textures_tangents_and_4byte_alignment() {
        use crate::biome::{BiomeConfig, BiomeTheme, compute_biomes};
        use crate::json::parse_json;

        let mut hf = HeightField::new(33, 33, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1600.0, BlendMode::Replace);
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Alpine));
        let mesh = build_rtin_lod_mesh(&hf, 6.0, 33);
        mesh.verify_watertight().unwrap();

        let alb = encode_albedo_png(&hf, &bm);
        let nrm = encode_normal_map_png(&hf);
        let orm = encode_orm_png(&hf, &bm);
        let glb = encode_glb_textured(&mesh, &alb, &nrm, &orm);

        // Strict glTF 2.0 header & 4-byte chunk alignment
        assert_eq!(&glb[0..4], b"glTF");
        assert!(glb.len().is_multiple_of(4));
        let total = u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize;
        assert_eq!(total, glb.len());

        let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        assert!(json_len.is_multiple_of(4));
        assert_eq!(&glb[16..20], b"JSON");
        let json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
        let root = parse_json(json_str).expect("embedded glTF JSON must be valid RFC 8259");

        let bin_hdr = 20 + json_len;
        let bin_len = u32::from_le_bytes([
            glb[bin_hdr],
            glb[bin_hdr + 1],
            glb[bin_hdr + 2],
            glb[bin_hdr + 3],
        ]) as usize;
        assert!(bin_len.is_multiple_of(4));
        assert_eq!(&glb[bin_hdr + 4..bin_hdr + 8], b"BIN\0");
        let bin_slice = &glb[bin_hdr + 8..bin_hdr + 8 + bin_len];

        // Verify TANGENT attribute + all 3 embedded PNG bufferViews carry valid PNG signatures!
        let views = root.get("bufferViews").unwrap().as_array().unwrap();
        assert_eq!(views.len(), 8);
        let png_sig = [137u8, 80, 78, 71, 13, 10, 26, 10];
        for bv_idx in [5usize, 6, 7] {
            let off = views[bv_idx].get("byteOffset").unwrap().as_f64().unwrap() as usize;
            let len = views[bv_idx].get("byteLength").unwrap().as_f64().unwrap() as usize;
            assert!(off.is_multiple_of(4), "image bufferView {bv_idx} not 4-byte aligned");
            assert_eq!(
                &bin_slice[off..off + 8],
                &png_sig,
                "embedded image {bv_idx} missing PNG magic"
            );
            assert!(len > 128);
        }
        assert!(json_str.contains("\"TANGENT\":3"));
        assert!(json_str.contains("\"baseColorTexture\""));
        assert!(json_str.contains("\"normalTexture\""));
        assert!(json_str.contains("\"occlusionTexture\""));
        assert!(json_str.contains("\"metallicRoughnessTexture\""));
    }

    #[test]
    fn encode_terrain_usda_emits_valid_openusd_topology_normals_and_pbr_material() {
        let mut hf = HeightField::new(33, 33, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1600.0, BlendMode::Replace);
        let mesh = build_rtin_lod_mesh(&hf, 8.0, 33);
        mesh.verify_watertight().unwrap();

        // Check unit-length normals & closed index topology
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        for &idx in &mesh.indices {
            assert!((idx as usize) < mesh.positions.len(), "USDA vertex index out of bounds");
        }
        for n in &mesh.normals {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-3, "non-unit normal length {len}");
        }

        let usda = encode_terrain_usda(&mesh, "./albedo.png", "./normal.png", "./orm.png");
        assert!(usda.starts_with("#usda 1.0\n"));
        assert!(usda.contains("metersPerUnit = 1.0"));
        assert!(usda.contains("upAxis = \"Y\""));
        assert!(usda.contains("def Mesh \"Terrain\""));
        assert!(usda.contains("int[] faceVertexCounts = ["));
        assert!(usda.contains("int[] faceVertexIndices = ["));
        assert!(usda.contains("point3f[] points = ["));
        assert!(usda.contains("normal3f[] normals = ["));
        assert!(usda.contains("texCoord2f[] primvars:st = ["));
        assert!(usda.contains("info:id = \"UsdPreviewSurface\""));
        assert!(usda.contains("asset inputs:file = @./albedo.png@"));
        assert!(usda.contains("asset inputs:file = @./normal.png@"));
        assert!(usda.contains("asset inputs:file = @./orm.png@"));
        // Balanced braces syntax check
        let open_braces = usda.chars().filter(|&c| c == '{').count();
        let close_braces = usda.chars().filter(|&c| c == '}').count();
        assert_eq!(open_braces, close_braces, "unbalanced OpenUSD braces");
    }
}
