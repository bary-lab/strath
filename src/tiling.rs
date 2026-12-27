//! Seamless open-world terrain tiling & UE5 World Partition / Unity Terrain Tile exporter.
//!
//! Splits any `HeightField` (+ optional `BiomeMap`) into an `M × N` grid of tiles with:
//! - **Exact 1-pixel shared border rows/columns** between adjacent tiles (`0.000 m` seam error);
//! - **Unified global 16-bit normalization `[global_min_h, global_max_h]`** so `.r16` / `.png`
//!   heightmaps import across tile boundaries with zero vertical step artifacts;
//! - **Per-tile watertight RTIN LOD `.glb` meshes** + UE5 Landscape Z-scale metadata in `manifest.json`.

use crate::biome::BiomeMap;
use crate::field::{HeightField, WorldScale};
use crate::io::mesh::{build_rtin_lod_mesh_constrained, write_glb};
use crate::io::raster::{
    write_heightmap_png_with_range, write_r16_with_range, write_splatmaps,
};
use std::io;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct TileExportConfig {
    pub grid_x: usize,
    pub grid_y: usize,
    pub lod_error_m: f32,
    /// Number of watertight boundary-locked LOD levels exported per tile (`1..=4`, default `4` = `LOD0..LOD3`).
    pub lod_levels: usize,
    pub export_r16: bool,
    pub export_png: bool,
    pub export_glb: bool,
    pub export_splat: bool,
}

impl Default for TileExportConfig {
    fn default() -> Self {
        Self {
            grid_x: 4,
            grid_y: 4,
            lod_error_m: 4.5,
            lod_levels: 4,
            export_r16: true,
            export_png: true,
            export_glb: true,
            export_splat: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TileEntry {
    pub tx: usize,
    pub ty: usize,
    pub width: usize,
    pub height: usize,
    pub src_x0: usize,
    pub src_y0: usize,
    pub world_origin_m: [f32; 2],
    pub world_size_m: [f32; 2],
    pub min_elev_m: f32,
    pub max_elev_m: f32,
    pub lod_triangles: usize,
    pub lod_triangles_per_level: Vec<usize>,
    pub r16_file: Option<String>,
    pub png_file: Option<String>,
    pub glb_file: Option<String>,
    pub lod_glb_files: Vec<String>,
    pub splat0_file: Option<String>,
    pub splat1_file: Option<String>,
}

#[derive(Clone, Debug)]
pub struct TileManifest {
    pub source_width: usize,
    pub source_height: usize,
    pub world_size_m: f32,
    pub grid_x: usize,
    pub grid_y: usize,
    pub global_min_elev_m: f32,
    pub global_max_elev_m: f32,
    /// Official Unreal Engine 5 Landscape Z-scale (%) for exact 1:1 metric import:
    /// `UE5_Z_Scale = (max_m - min_m) * 100.0 / 512.0`.
    pub ue5_landscape_z_scale: f32,
    pub total_lod_triangles: usize,
    pub tiles: Vec<TileEntry>,
}

impl TileManifest {
    pub fn to_json(&self) -> String {
        let mut s = format!(
            concat!(
                "{{\n",
                "  \"format\": \"strath-world-tiles-v1\",\n",
                "  \"source_resolution\": [{}, {}],\n",
                "  \"world_size_m\": {:.2},\n",
                "  \"grid\": [{}, {}],\n",
                "  \"shared_border_pixels\": 1,\n",
                "  \"global_elevation_m\": [{:.4}, {:.4}],\n",
                "  \"ue5_landscape_z_scale\": {:.4},\n",
                "  \"total_lod_triangles\": {},\n",
                "  \"tiles\": [\n"
            ),
            self.source_width,
            self.source_height,
            self.world_size_m,
            self.grid_x,
            self.grid_y,
            self.global_min_elev_m,
            self.global_max_elev_m,
            self.ue5_landscape_z_scale,
            self.total_lod_triangles
        );

        let opt_str = |v: &Option<String>| -> String {
            match v {
                Some(name) => format!("\"{name}\""),
                None => "null".to_string(),
            }
        };

        for (idx, t) in self.tiles.iter().enumerate() {
            let comma = if idx + 1 < self.tiles.len() { "," } else { "" };
            let lod_files_json: Vec<String> = t
                .lod_glb_files
                .iter()
                .map(|f| format!("\"{f}\""))
                .collect();
            let lod_tris_json: Vec<String> = t
                .lod_triangles_per_level
                .iter()
                .map(|n| n.to_string())
                .collect();
            s.push_str(&format!(
                concat!(
                    "    {{\"tile\":[{},{}],\"res\":[{},{}],\"src_offset\":[{},{}],",
                    "\"world_origin_m\":[{:.2},{:.2}],\"world_size_m\":[{:.2},{:.2}],",
                    "\"elev_m\":[{:.2},{:.2}],\"lod_triangles\":{},\"lod_triangles_levels\":[{}],",
                    "\"r16\":{},\"png\":{},\"glb\":{},\"lods\":[{}],\"splat0\":{},\"splat1\":{}}}{}\n"
                ),
                t.tx,
                t.ty,
                t.width,
                t.height,
                t.src_x0,
                t.src_y0,
                t.world_origin_m[0],
                t.world_origin_m[1],
                t.world_size_m[0],
                t.world_size_m[1],
                t.min_elev_m,
                t.max_elev_m,
                t.lod_triangles,
                lod_tris_json.join(","),
                opt_str(&t.r16_file),
                opt_str(&t.png_file),
                opt_str(&t.glb_file),
                lod_files_json.join(","),
                opt_str(&t.splat0_file),
                opt_str(&t.splat1_file),
                comma
            ));
        }
        s.push_str("  ]\n}\n");
        s
    }
}

/// Computes inclusive source pixel range `[a, b]` for tile index `t` out of `grid` partitions
/// over dimension `dim`, guaranteeing exact 1-pixel shared seams between adjacent tiles.
#[inline]
pub fn tile_span(dim: usize, grid: usize, t: usize) -> (usize, usize) {
    let g = grid.max(1);
    let last = dim.saturating_sub(1);
    let start = (t * last) / g;
    let end = ((t + 1) * last) / g;
    (start, end.max(start + 1).min(last))
}

/// Extracts a sub-region `[x0..=x1] × [y0..=y1]` as an independent `HeightField` preserving
/// identical metric cell spacing and all physical layers.
pub fn extract_tile_field(hf: &HeightField, x0: usize, x1: usize, y0: usize, y1: usize) -> HeightField {
    let tw = x1 - x0 + 1;
    let th = y1 - y0 + 1;
    let cell = hf.cell_size_m();
    let tile_world = (tw.max(th).saturating_sub(1).max(1) as f32) * cell;
    let mut sub = HeightField::new(
        tw,
        th,
        WorldScale {
            world_size_m: tile_world,
            max_elevation_m: hf.scale.max_elevation_m,
            sea_level_m: hf.scale.sea_level_m,
            tileable: false,
        },
    );
    for ly in 0..th {
        let sy = y0 + ly;
        let dst_row = ly * tw;
        let src_row = sy * hf.width + x0;
        sub.bedrock[dst_row..dst_row + tw].copy_from_slice(&hf.bedrock[src_row..src_row + tw]);
        sub.sediment[dst_row..dst_row + tw].copy_from_slice(&hf.sediment[src_row..src_row + tw]);
        sub.hardness[dst_row..dst_row + tw].copy_from_slice(&hf.hardness[src_row..src_row + tw]);
        sub.water[dst_row..dst_row + tw].copy_from_slice(&hf.water[src_row..src_row + tw]);
        sub.flow[dst_row..dst_row + tw].copy_from_slice(&hf.flow[src_row..src_row + tw]);
        sub.lake[dst_row..dst_row + tw].copy_from_slice(&hf.lake[src_row..src_row + tw]);
        sub.river_depth[dst_row..dst_row + tw]
            .copy_from_slice(&hf.river_depth[src_row..src_row + tw]);
        sub.wear[dst_row..dst_row + tw].copy_from_slice(&hf.wear[src_row..src_row + tw]);
        sub.deposition[dst_row..dst_row + tw]
            .copy_from_slice(&hf.deposition[src_row..src_row + tw]);
        sub.glacial[dst_row..dst_row + tw].copy_from_slice(&hf.glacial[src_row..src_row + tw]);
        sub.waterfall[dst_row..dst_row + tw].copy_from_slice(&hf.waterfall[src_row..src_row + tw]);
    }
    sub
}

/// Extracts the matching `[x0..=x1] × [y0..=y1]` slice from a `BiomeMap`.
pub fn extract_tile_biomes(bm: &BiomeMap, x0: usize, x1: usize, y0: usize, y1: usize) -> BiomeMap {
    let tw = x1 - x0 + 1;
    let th = y1 - y0 + 1;
    let mut weights = vec![[0.0f32; 8]; tw * th];
    let mut curvature = vec![0.0f32; tw * th];
    let mut wetness = vec![0.0f32; tw * th];
    let mut insolation = vec![0.5f32; tw * th];
    let mut sky_view = vec![1.0f32; tw * th];
    for ly in 0..th {
        let sy = y0 + ly;
        let dst = ly * tw;
        let src = sy * bm.width + x0;
        weights[dst..dst + tw].copy_from_slice(&bm.weights[src..src + tw]);
        curvature[dst..dst + tw].copy_from_slice(&bm.curvature[src..src + tw]);
        wetness[dst..dst + tw].copy_from_slice(&bm.wetness[src..src + tw]);
        if bm.insolation.len() == bm.width * bm.height {
            insolation[dst..dst + tw].copy_from_slice(&bm.insolation[src..src + tw]);
        }
        if bm.sky_view.len() == bm.width * bm.height {
            sky_view[dst..dst + tw].copy_from_slice(&bm.sky_view[src..src + tw]);
        }
    }
    BiomeMap {
        width: tw,
        height: th,
        theme: bm.theme,
        weights,
        curvature,
        wetness,
        insolation,
        sky_view,
    }
}

/// Exports a full open-world terrain as an `M × N` seamless tile set with unified global 16-bit
/// quantization, per-tile watertight RTIN LOD meshes, biome splatmaps, and `manifest.json`.
pub fn export_tiles(
    out_dir: &Path,
    hf: &HeightField,
    biomes: Option<&BiomeMap>,
    cfg: TileExportConfig,
) -> io::Result<TileManifest> {
    std::fs::create_dir_all(out_dir)?;
    let gx = cfg.grid_x.clamp(1, 32);
    let gy = cfg.grid_y.clamp(1, 32);
    let (global_min, global_max) = hf.elevation_range();
    let cell = hf.cell_size_m();
    let half_w = hf.scale.world_size_m * 0.5;
    let ue5_z = ((global_max - global_min).max(1.0) * 100.0) / 512.0;

    let mut tiles = Vec::with_capacity(gx * gy);
    let mut total_tris = 0usize;

    for ty in 0..gy {
        let (y0, y1) = tile_span(hf.height, gy, ty);
        for tx in 0..gx {
            let (x0, x1) = tile_span(hf.width, gx, tx);
            let sub_hf = extract_tile_field(hf, x0, x1, y0, y1);
            let (t_min, t_max) = sub_hf.elevation_range();
            let prefix = format!("tile_x{tx}_y{ty}");

            let r16_file = if cfg.export_r16 {
                let name = format!("{prefix}_height16.r16");
                write_r16_with_range(&out_dir.join(&name), &sub_hf, global_min, global_max)?;
                Some(name)
            } else {
                None
            };

            let png_file = if cfg.export_png {
                let name = format!("{prefix}_height16.png");
                write_heightmap_png_with_range(
                    &out_dir.join(&name),
                    &sub_hf,
                    global_min,
                    global_max,
                )?;
                Some(name)
            } else {
                None
            };

            let (glb_file, lod_tris, lod_glb_files, lod_triangles_per_level) = if cfg.export_glb {
                let levels = cfg.lod_levels.clamp(1, 4);
                let err_muls = [1.0f32, 2.5, 6.0, 14.0];
                let mut files = Vec::with_capacity(levels);
                let mut tris_lvls = Vec::with_capacity(levels);
                for (lvl, &mul) in err_muls.iter().take(levels).enumerate() {
                    let mesh = build_rtin_lod_mesh_constrained(
                        &sub_hf,
                        cfg.lod_error_m * mul,
                        257,
                        true,
                    );
                    mesh.verify_watertight().map_err(|e| {
                        io::Error::other(format!(
                            "tile ({tx},{ty}) LOD{lvl} watertight check failed: {e}"
                        ))
                    })?;
                    let tris = mesh.triangle_count();
                    let name = format!("{prefix}_lod{lvl}.glb");
                    write_glb(&out_dir.join(&name), &mesh)?;
                    files.push(name);
                    tris_lvls.push(tris);
                }
                let lod0_tris = tris_lvls[0];
                total_tris += lod0_tris;
                let lod0_name = files[0].clone();
                (Some(lod0_name), lod0_tris, files, tris_lvls)
            } else {
                (None, 0, Vec::new(), Vec::new())
            };

            let (splat0_file, splat1_file) = if cfg.export_splat
                && let Some(bm) = biomes
            {
                let sub_bm = extract_tile_biomes(bm, x0, x1, y0, y1);
                let n0 = format!("{prefix}_splat0.png");
                let n1 = format!("{prefix}_splat1.png");
                write_splatmaps(&out_dir.join(&n0), &out_dir.join(&n1), &sub_bm)?;
                (Some(n0), Some(n1))
            } else {
                (None, None)
            };

            tiles.push(TileEntry {
                tx,
                ty,
                width: sub_hf.width,
                height: sub_hf.height,
                src_x0: x0,
                src_y0: y0,
                world_origin_m: [-half_w + x0 as f32 * cell, -half_w + y0 as f32 * cell],
                world_size_m: [(x1 - x0) as f32 * cell, (y1 - y0) as f32 * cell],
                min_elev_m: t_min,
                max_elev_m: t_max,
                lod_triangles: lod_tris,
                lod_triangles_per_level,
                r16_file,
                png_file,
                glb_file,
                lod_glb_files,
                splat0_file,
                splat1_file,
            });
        }
    }

    let manifest = TileManifest {
        source_width: hf.width,
        source_height: hf.height,
        world_size_m: hf.scale.world_size_m,
        grid_x: gx,
        grid_y: gy,
        global_min_elev_m: global_min,
        global_max_elev_m: global_max,
        ue5_landscape_z_scale: ue5_z,
        total_lod_triangles: total_tris,
        tiles,
    };
    std::fs::write(out_dir.join("manifest.json"), manifest.to_json())?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biome::{BiomeConfig, BiomeTheme, compute_biomes};
    use crate::mcp::parse_json;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn tiled_export_has_exact_zero_seam_error_watertight_meshes_and_valid_manifest() {
        let mut hf = HeightField::new(129, 129, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.3, 2100.0, BlendMode::Replace);
        let bm = compute_biomes(&hf, BiomeConfig::for_theme(BiomeTheme::Alpine));

        let out = std::env::temp_dir().join("strath_tiling_test_out");
        let _ = std::fs::remove_dir_all(&out);
        let cfg = TileExportConfig {
            grid_x: 2,
            grid_y: 2,
            lod_error_m: 6.0,
            lod_levels: 4,
            export_r16: true,
            export_png: true,
            export_glb: true,
            export_splat: true,
        };
        let manifest = export_tiles(&out, &hf, Some(&bm), cfg).expect("export_tiles failed");
        assert_eq!(manifest.tiles.len(), 4);
        assert!(manifest.total_lod_triangles > 100);

        // Verify exact 0.000m shared-edge match between tile (0,0) right edge and tile (1,0) left edge
        // directly from the exported 16-bit .r16 binary files (proves unified global normalization!)
        let r00 = std::fs::read(out.join("tile_x0_y0_height16.r16")).unwrap();
        let r10 = std::fs::read(out.join("tile_x1_y0_height16.r16")).unwrap();
        let r01 = std::fs::read(out.join("tile_x0_y1_height16.r16")).unwrap();
        let tw = manifest.tiles[0].width;
        let th = manifest.tiles[0].height;
        assert_eq!(tw, 65);
        assert_eq!(th, 65);
        assert_eq!(r00.len(), tw * th * 2);

        for y in 0..th {
            let right_idx = (y * tw + (tw - 1)) * 2;
            let left_idx = (y * tw) * 2;
            assert_eq!(
                &r00[right_idx..right_idx + 2],
                &r10[left_idx..left_idx + 2],
                "vertical seam mismatch at row {y}"
            );
        }
        for x in 0..tw {
            let bot_idx = ((th - 1) * tw + x) * 2;
            let top_idx = x * 2;
            assert_eq!(
                &r00[bot_idx..bot_idx + 2],
                &r01[top_idx..top_idx + 2],
                "horizontal seam mismatch at col {x}"
            );
        }

        // Verify manifest.json parses cleanly as strict JSON
        let m_str = std::fs::read_to_string(out.join("manifest.json")).unwrap();
        let parsed = parse_json(&m_str).expect("manifest.json is not valid JSON");
        assert!(parsed.get("ue5_landscape_z_scale").is_some());
        assert!(out.join("tile_x1_y1_lod0.glb").exists());
        assert!(out.join("tile_x1_y1_lod3.glb").exists());
        assert!(out.join("tile_x1_y1_splat0.png").exists());
        let _ = std::fs::remove_dir_all(&out);
    }
}
