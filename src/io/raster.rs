//! Pure-Rust zero-bloat industrial raster & vector exporters:
//! - 16-bit RAW `.r16` (Unreal Engine / Unity standard)
//! - 32-bit Float OpenEXR 2.0 `.exr` (lossless absolute metric elevation)
//! - Tangent-space normal map PNG & Biome Splatmap PNGs
//! - Vegetation scatter JSON/CSV & River GeoJSON

use crate::biome::{BiomeMap, ScatterInstance};
use crate::field::HeightField;
use crate::hydrology::RiverPolyline;
use crate::io::png::{write_heightmap_png16, write_rgb8_png, write_rgba8_png};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Writes a 16-bit little-endian RAW `.r16` heightmap using an explicit global elevation range
/// `[lo, hi]` (essential for seamless multi-tile UE5 World Partition / Unity streaming imports).
pub fn write_r16_with_range(path: &Path, hf: &HeightField, lo: f32, hi: f32) -> io::Result<()> {
    let heights = hf.combined_heights();
    let span = (hi - lo).max(1e-6);
    let mut f = BufWriter::new(File::create(path)?);
    let mut buf = Vec::with_capacity(heights.len() * 2);
    for &h in &heights {
        let t = ((h - lo) / span).clamp(0.0, 1.0);
        let q = (t * 65535.0).round() as u16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    f.write_all(&buf)
}

/// Writes a 16-bit little-endian RAW `.r16` heightmap (Unreal Engine / Unity native import).
pub fn write_r16(path: &Path, hf: &HeightField) -> io::Result<()> {
    let (lo, hi) = hf.elevation_range();
    write_r16_with_range(path, hf, lo, hi)
}

/// Writes a 16-bit lossless grayscale heightmap PNG using an explicit global elevation range.
pub fn write_heightmap_png_with_range(
    path: &Path,
    hf: &HeightField,
    lo: f32,
    hi: f32,
) -> io::Result<()> {
    let heights = hf.combined_heights();
    write_heightmap_png16(path, hf.width, hf.height, &heights, lo, hi)
}

/// Writes a 16-bit lossless grayscale heightmap PNG.
pub fn write_heightmap_png(path: &Path, hf: &HeightField) -> io::Result<()> {
    let (lo, hi) = hf.elevation_range();
    write_heightmap_png_with_range(path, hf, lo, hi)
}

/// Encodes a spec-compliant single-channel (`Y` = FLOAT) uncompressed OpenEXR 2.0 file
/// preserving exact metric `f32` elevations with zero quantization loss.
pub fn encode_exr_f32(width: usize, height: usize, data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len(), width * height);
    let mut out = Vec::with_capacity(width * height * 4 + height * 16 + 512);

    // Magic number (0x76, 0x2f, 0x31, 0x01) + version 2 (single-part scanline)
    out.extend_from_slice(&[0x76, 0x2f, 0x31, 0x01]);
    out.extend_from_slice(&2u32.to_le_bytes());

    let write_attr = |buf: &mut Vec<u8>, name: &str, ty: &str, val: &[u8]| {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(ty.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(val.len() as u32).to_le_bytes());
        buf.extend_from_slice(val);
    };

    // channels attribute: channel "Y", pixel_type = 2 (FLOAT), pLinear = 1, reserved = 0, xSampling = 1, ySampling = 1
    let mut ch = Vec::new();
    ch.extend_from_slice(b"Y\0");
    ch.extend_from_slice(&2i32.to_le_bytes()); // FLOAT
    ch.push(1); // pLinear
    ch.extend_from_slice(&[0, 0, 0]);
    ch.extend_from_slice(&1i32.to_le_bytes());
    ch.extend_from_slice(&1i32.to_le_bytes());
    ch.push(0); // end of chlist
    write_attr(&mut out, "channels", "chlist", &ch);

    // compression = 0 (NO_COMPRESSION)
    write_attr(&mut out, "compression", "compression", &[0u8]);

    // dataWindow & displayWindow: Box2i (xMin, yMin, xMax, yMax) inclusive
    let mut box2i = [0u8; 16];
    box2i[0..4].copy_from_slice(&0i32.to_le_bytes());
    box2i[4..8].copy_from_slice(&0i32.to_le_bytes());
    box2i[8..12].copy_from_slice(&((width as i32) - 1).to_le_bytes());
    box2i[12..16].copy_from_slice(&((height as i32) - 1).to_le_bytes());
    write_attr(&mut out, "dataWindow", "box2i", &box2i);
    write_attr(&mut out, "displayWindow", "box2i", &box2i);

    // lineOrder = 0 (INCREASING_Y)
    write_attr(&mut out, "lineOrder", "lineOrder", &[0u8]);
    // pixelAspectRatio = 1.0
    write_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    // screenWindowCenter = (0.0, 0.0)
    let mut swc = [0u8; 8];
    swc[0..4].copy_from_slice(&0.0f32.to_le_bytes());
    swc[4..8].copy_from_slice(&0.0f32.to_le_bytes());
    write_attr(&mut out, "screenWindowCenter", "v2f", &swc);
    // screenWindowWidth = 1.0
    write_attr(&mut out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());
    // End of header
    out.push(0);

    // Scanline offset table: height entries of u64
    let table_start = out.len();
    let first_scanline_offset = (table_start + height * 8) as u64;
    let scanline_block_bytes = (8 + width * 4) as u64;
    for y in 0..height {
        let off = first_scanline_offset + (y as u64) * scanline_block_bytes;
        out.extend_from_slice(&off.to_le_bytes());
    }

    // Scanline blocks: (y: i32, pixel_data_size: i32, raw f32 row)
    let row_bytes = (width * 4) as i32;
    for y in 0..height {
        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&row_bytes.to_le_bytes());
        let row = &data[y * width..(y + 1) * width];
        for &v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Writes a 32-bit float OpenEXR heightmap.
pub fn write_exr(path: &Path, hf: &HeightField) -> io::Result<()> {
    let heights = hf.combined_heights();
    let bytes = encode_exr_f32(hf.width, hf.height, &heights);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Writes an 8-bit RGB tangent-space normal map PNG (`R=nx, G=nz, B=ny` mapped to `[0, 255]`).
pub fn write_normal_map_png(path: &Path, hf: &HeightField) -> io::Result<()> {
    let mut rgb = Vec::with_capacity(hf.len() * 3);
    for y in 0..hf.height {
        for x in 0..hf.width {
            let n = hf.normal_at(x, y);
            // Map OpenGL-style tangent normal: X right, Y up-in-map (-Z), Z out-of-surface (+Y)
            let r = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (((-n[2]) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    write_rgb8_png(path, hf.width, hf.height, &rgb)
}

/// Writes both 4-channel RGBA Biome Splatmap PNGs (`splat0` & `splat1`).
pub fn write_splatmaps(
    path0: &Path,
    path1: &Path,
    biomes: &BiomeMap,
) -> io::Result<()> {
    write_rgba8_png(path0, biomes.width, biomes.height, &biomes.splat0_rgba8())?;
    write_rgba8_png(path1, biomes.width, biomes.height, &biomes.splat1_rgba8())
}

/// Writes Poisson-disk vegetation scatter point cloud to CSV.
pub fn write_scatter_csv(path: &Path, instances: &[ScatterInstance]) -> io::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "x_m,y_m,elevation_m,scale,yaw_rad,species")?;
    for inst in instances {
        writeln!(
            f,
            "{:.3},{:.3},{:.3},{:.3},{:.4},{}",
            inst.x_m, inst.y_m, inst.elevation_m, inst.scale, inst.yaw_rad, inst.species
        )?;
    }
    Ok(())
}

/// Writes vectorized river centerlines to GeoJSON (`FeatureCollection` of `LineString`).
pub fn write_rivers_geojson(
    path: &Path,
    rivers: &[RiverPolyline],
    hf: &HeightField,
) -> io::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    let sx = hf.scale.world_size_m / (hf.width - 1).max(1) as f32;
    let sy = hf.scale.world_size_m / (hf.height - 1).max(1) as f32;
    writeln!(f, "{{\"type\":\"FeatureCollection\",\"features\":[")?;
    for (ri, r) in rivers.iter().enumerate() {
        if ri > 0 {
            writeln!(f, ",")?;
        }
        write!(
            f,
            "  {{\"type\":\"Feature\",\"properties\":{{\"id\":{},\"max_flow\":{:.1}}},\"geometry\":{{\"type\":\"LineString\",\"coordinates\":[",
            ri, r.max_flow
        )?;
        for (pi, pt) in r.points.iter().enumerate() {
            if pi > 0 {
                write!(f, ",")?;
            }
            write!(f, "[{:.2},{:.2},{:.2}]", pt[0] * sx, pt[1] * sy, pt[2])?;
        }
        write!(f, "]}}}}")?;
    }
    writeln!(f, "\n]}}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;

    #[test]
    fn exr_encoder_writes_valid_magic_and_exact_float_payload() {
        let data = vec![12.5f32, -3.25, 1840.75, 0.0, 42.125, 999.5, 1.0, 2.0, 3.0];
        let bytes = encode_exr_f32(3, 3, &data);
        assert_eq!(&bytes[0..4], &[0x76, 0x2f, 0x31, 0x01]);
        assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]), 2);
        // Last scanline (y=2) holds [1.0, 2.0, 3.0]
        let tail = &bytes[bytes.len() - 12..];
        let v0 = f32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        let v1 = f32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
        let v2 = f32::from_le_bytes([tail[8], tail[9], tail[10], tail[11]]);
        assert_eq!([v0, v1, v2], [1.0, 2.0, 3.0]);
    }

    #[test]
    fn r16_roundtrip_has_16bit_precision() {
        let mut hf = HeightField::new(16, 16, WorldScale::default());
        for i in 0..hf.len() {
            hf.bedrock[i] = i as f32 * 5.0;
        }
        let tmp = std::env::temp_dir().join("strath_test_v07.r16");
        write_r16(&tmp, &hf).unwrap();
        let raw = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(raw.len(), 16 * 16 * 2);
        let first = u16::from_le_bytes([raw[0], raw[1]]);
        let last = u16::from_le_bytes([raw[raw.len() - 2], raw[raw.len() - 1]]);
        assert_eq!(first, 0);
        assert_eq!(last, 65535);
    }
}
