//! Seamless open-world heightmap tile splitter for Unreal Engine 5 World Partition,
//! Unity Terrain Streaming, and Godot Terrain3D (`--tiles NxN`).
//!
//! Guarantees exact **1-pixel shared boundary vertices** (`(res/N + 1) × (res/N + 1)` per tile)
//! and unified global 16-bit normalization so adjacent tiles stitch with **0-bit seam error**.

use crate::field::HeightField;
use std::fmt::Write as _;
use std::io;
use std::path::Path;

/// Configuration for splitting a terrain heightfield into an `M × N` seamless tile grid.
#[derive(Debug, Clone, Copy)]
pub struct TileGridConfig {
    pub grid_x: usize,
    pub grid_y: usize,
}

impl Default for TileGridConfig {
    fn default() -> Self {
        Self {
            grid_x: 2,
            grid_y: 2,
        }
    }
}

impl TileGridConfig {
    /// Parses `"2x2"`, `"4x4"`, `"2X4"`, or `"4"` into a validated `TileGridConfig` (`1..=32`).
    pub fn parse_spec(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let (gx, gy) = if let Some((a, b)) = s.split_once('x').or_else(|| s.split_once('X')) {
            let x = a
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid tile grid X `{a}` in `{s}`"))?;
            let y = b
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid tile grid Y `{b}` in `{s}`"))?;
            (x, y)
        } else {
            let n = s
                .parse::<usize>()
                .map_err(|_| format!("invalid tile grid `{s}` (expected NxN, e.g. 2x2 or 4x4)"))?;
            (n, n)
        };
        if !(1..=32).contains(&gx) || !(1..=32).contains(&gy) {
            return Err(format!("tile grid `{gx}x{gy}` out of range [1..=32]"));
        }
        Ok(Self {
            grid_x: gx,
            grid_y: gy,
        })
    }
}

/// A single seamless 16-bit heightmap tile with 1-pixel shared borders.
#[derive(Debug, Clone)]
pub struct HeightmapTile {
    pub tx: usize,
    pub ty: usize,
    pub width: usize,
    pub height: usize,
    pub origin_m: [f32; 2],
    pub size_m: [f32; 2],
    pub min_h_m: f32,
    pub max_h_m: f32,
    /// Little-endian unsigned 16-bit raw heightmap bytes (`width * height * 2` bytes).
    pub r16_bytes: Vec<u8>,
}

/// Complete `M × N` seamless world tile set sharing unified global elevation normalization.
#[derive(Debug, Clone)]
pub struct WorldTileGrid {
    pub source_width: usize,
    pub source_height: usize,
    pub grid_x: usize,
    pub grid_y: usize,
    pub world_size_m: f32,
    pub global_min_h: f32,
    pub global_max_h: f32,
    pub ue5_landscape_z_scale: f32,
    pub tiles: Vec<HeightmapTile>,
}

impl WorldTileGrid {
    /// Serializes `tiles_manifest.json` describing global extent, unified 16-bit normalization
    /// scale, and per-tile offsets, dimensions, filenames, and elevation ranges.
    pub fn manifest_json(&self) -> String {
        let mut s = String::with_capacity(512 + self.tiles.len() * 180);
        let _ = write!(
            s,
            concat!(
                "{{\n",
                "  \"format\": \"strath-tiles-v1\",\n",
                "  \"source_resolution\": [{}, {}],\n",
                "  \"grid\": [{}, {}],\n",
                "  \"shared_border_pixels\": 1,\n",
                "  \"world_size_m\": {:.2},\n",
                "  \"min_h\": {:.4},\n",
                "  \"max_h\": {:.4},\n",
                "  \"ue5_landscape_z_scale\": {:.4},\n",
                "  \"tiles\": [\n"
            ),
            self.source_width,
            self.source_height,
            self.grid_x,
            self.grid_y,
            self.world_size_m,
            self.global_min_h,
            self.global_max_h,
            self.ue5_landscape_z_scale
        );
        for (idx, t) in self.tiles.iter().enumerate() {
            let comma = if idx + 1 < self.tiles.len() { "," } else { "" };
            let _ = writeln!(
                s,
                "    {{\"tile\":[{},{}],\"file\":\"tile_{}_{}.r16\",\"width\":{},\"height\":{},\"origin_x\":{:.3},\"origin_y\":{:.3},\"size_x\":{:.3},\"size_y\":{:.3},\"min_h\":{:.4},\"max_h\":{:.4}}}{}",
                t.tx,
                t.ty,
                t.tx,
                t.ty,
                t.width,
                t.height,
                t.origin_m[0],
                t.origin_m[1],
                t.size_m[0],
                t.size_m[1],
                t.min_h_m,
                t.max_h_m,
                comma
            );
        }
        s.push_str("  ]\n}\n");
        s
    }
}

/// Splits `hf` into an `M × N` seamless 16-bit tile grid with exact 1-pixel shared borders
/// (`(res/N + 1) × (res/N + 1)` per tile) and unified global `[min_h, max_h]` normalization.
pub fn split_heightmap_tiles(
    hf: &HeightField,
    cfg: TileGridConfig,
) -> Result<WorldTileGrid, String> {
    if hf.width < 2 || hf.height < 2 {
        return Err("heightfield must be at least 2x2 to split into tiles".into());
    }
    let gx = cfg.grid_x.clamp(1, 32);
    let gy = cfg.grid_y.clamp(1, 32);

    // Step size per tile: for `res = k*N + 1` (e.g. 257/4 -> 64) OR `res = k*N` (e.g. 256/4 -> 64),
    // every tile has exact dimensions `(step_x + 1) x (step_y + 1)` = `(res/N + 1) x (res/N + 1)`.
    let step_x = if (hf.width - 1).is_multiple_of(gx) {
        ((hf.width - 1) / gx).max(1)
    } else {
        (hf.width / gx).max(1)
    };
    let step_y = if (hf.height - 1).is_multiple_of(gy) {
        ((hf.height - 1) / gy).max(1)
    } else {
        (hf.height / gy).max(1)
    };
    let total_x = gx * step_x + 1;
    let total_y = gy * step_y + 1;
    let tw = step_x + 1;
    let th = step_y + 1;
    let exact_grid = total_x == hf.width && total_y == hf.height;

    let (global_min_h, global_max_h) = hf.elevation_range();
    let inv_span = 1.0 / (global_max_h - global_min_h).max(1e-5);
    let world = hf.scale.world_size_m.max(1.0);
    let tile_size_x = world / gx as f32;
    let tile_size_y = world / gy as f32;
    let sx = (hf.width - 1) as f32 / (total_x - 1).max(1) as f32;
    let sy = (hf.height - 1) as f32 / (total_y - 1).max(1) as f32;

    let mut tiles = Vec::with_capacity(gx * gy);
    for ty in 0..gy {
        let base_y = ty * step_y;
        for tx in 0..gx {
            let base_x = tx * step_x;
            let mut r16 = Vec::with_capacity(tw * th * 2);
            let mut t_min = f32::INFINITY;
            let mut t_max = f32::NEG_INFINITY;

            for ly in 0..th {
                let uy = base_y + ly;
                let fy = (uy as f32) * sy;
                for lx in 0..tw {
                    let ux = base_x + lx;
                    let z = if exact_grid {
                        hf.elevation(ux, uy)
                    } else {
                        hf.sample_height_and_grad((ux as f32) * sx, fy).0
                    };
                    let zf = if z.is_finite() { z } else { global_min_h };
                    t_min = t_min.min(zf);
                    t_max = t_max.max(zf);
                    let u = ((zf - global_min_h) * inv_span).clamp(0.0, 1.0);
                    let code = (u * 65535.0).round() as u16;
                    r16.extend_from_slice(&code.to_le_bytes());
                }
            }

            tiles.push(HeightmapTile {
                tx,
                ty,
                width: tw,
                height: th,
                origin_m: [tx as f32 * tile_size_x, ty as f32 * tile_size_y],
                size_m: [tile_size_x, tile_size_y],
                min_h_m: t_min,
                max_h_m: t_max,
                r16_bytes: r16,
            });
        }
    }

    Ok(WorldTileGrid {
        source_width: hf.width,
        source_height: hf.height,
        grid_x: gx,
        grid_y: gy,
        world_size_m: world,
        global_min_h,
        global_max_h,
        ue5_landscape_z_scale: ((global_max_h - global_min_h).max(1.0) * 100.0) / 512.0,
        tiles,
    })
}

/// Splits `hf` into seamless tiles and writes `tile_{x}_{y}.r16` + `tiles_manifest.json`
/// into `out_dir`.
pub fn export_world_tiles(
    out_dir: &Path,
    hf: &HeightField,
    cfg: TileGridConfig,
) -> io::Result<WorldTileGrid> {
    let grid = split_heightmap_tiles(hf, cfg).map_err(io::Error::other)?;
    std::fs::create_dir_all(out_dir)?;
    for t in &grid.tiles {
        std::fs::write(out_dir.join(format!("tile_{}_{}.r16", t.tx, t.ty)), &t.r16_bytes)?;
    }
    std::fs::write(out_dir.join("tiles_manifest.json"), grid.manifest_json())?;
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    fn read_u16_pixel(bytes: &[u8], w: usize, x: usize, y: usize) -> u16 {
        let off = (y * w + x) * 2;
        u16::from_le_bytes([bytes[off], bytes[off + 1]])
    }

    #[test]
    fn split_heightmap_tiles_2x2_shares_bit_identical_1px_borders_on_pow2_and_pow2_plus_1() {
        for res in [64usize, 65usize] {
            let mut hf = HeightField::new(res, res, WorldScale::default());
            apply_ridged(&mut hf, FractalParams::default(), 2.2, 1800.0, BlendMode::Replace);

            let grid = split_heightmap_tiles(&hf, TileGridConfig { grid_x: 2, grid_y: 2 }).unwrap();
            assert_eq!(grid.tiles.len(), 4);
            // Both 64 (64/2+1=33) and 65 ((65-1)/2+1=33) yield exact 33x33 tiles!
            for t in &grid.tiles {
                assert_eq!((t.width, t.height), (33, 33));
                assert_eq!(t.r16_bytes.len(), 33 * 33 * 2);
            }

            let t00 = &grid.tiles[0]; // (0,0)
            let t10 = &grid.tiles[1]; // (1,0)
            let t01 = &grid.tiles[2]; // (0,1)
            let t11 = &grid.tiles[3]; // (1,1)

            // Horizontal shared border columns: right edge of left tile == left edge of right tile (0-bit diff!)
            for y in 0..33 {
                assert_eq!(
                    read_u16_pixel(&t00.r16_bytes, 33, 32, y),
                    read_u16_pixel(&t10.r16_bytes, 33, 0, y),
                    "res={res} horizontal seam mismatch at y={y} (top row)"
                );
                assert_eq!(
                    read_u16_pixel(&t01.r16_bytes, 33, 32, y),
                    read_u16_pixel(&t11.r16_bytes, 33, 0, y),
                    "res={res} horizontal seam mismatch at y={y} (bottom row)"
                );
            }

            // Vertical shared border rows: bottom edge of top tile == top edge of bottom tile (0-bit diff!)
            for x in 0..33 {
                assert_eq!(
                    read_u16_pixel(&t00.r16_bytes, 33, x, 32),
                    read_u16_pixel(&t01.r16_bytes, 33, x, 0),
                    "res={res} vertical seam mismatch at x={x} (left col)"
                );
                assert_eq!(
                    read_u16_pixel(&t10.r16_bytes, 33, x, 32),
                    read_u16_pixel(&t11.r16_bytes, 33, x, 0),
                    "res={res} vertical seam mismatch at x={x} (right col)"
                );
            }

            // Center 4-way corner vertex must be identical across all 4 tiles!
            let c00 = read_u16_pixel(&t00.r16_bytes, 33, 32, 32);
            assert_eq!(c00, read_u16_pixel(&t10.r16_bytes, 33, 0, 32));
            assert_eq!(c00, read_u16_pixel(&t01.r16_bytes, 33, 32, 0));
            assert_eq!(c00, read_u16_pixel(&t11.r16_bytes, 33, 0, 0));

            let manifest = grid.manifest_json();
            assert!(manifest.contains("\"shared_border_pixels\": 1"));
            assert!(manifest.contains("\"tile_0_0.r16\""));
            assert!(manifest.contains("\"tile_1_1.r16\""));
        }
    }
}
