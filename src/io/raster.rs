//! Pure-Rust zero-bloat industrial raster & vector exporters:
//! - 16-bit RAW `.r16` (Unreal Engine / Unity standard)
//! - 32-bit Float OpenEXR 2.0 `.exr` (lossless absolute metric elevation)
//! - Tangent-space normal map PNG & Biome Splatmap PNGs
//! - Vegetation scatter JSON/CSV & River GeoJSON

use crate::biome::{BiomeMap, BiomeTheme, ScatterInstance};
use crate::field::HeightField;
use crate::hydrology::RiverPolyline;
use crate::io::png::{
    encode_rgb8_png, write_gray8_png, write_heightmap_png16, write_rgba8_png,
};
use crate::mask::MaskField;
use crate::noise::gradient_noise_2d_deriv;
use crate::parallel::par_for_each_row_mut;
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

/// Writes a Unity Terrain 16-bit little-endian `.raw` heightmap using an explicit global elevation
/// range `[lo, hi]`. Rows are written bottom-to-top to match Unity's default bottom-left terrain
/// origin without needing "Flip Vertically" checked in the Unity Terrain importer.
pub fn write_unity_raw_with_range(
    path: &Path,
    hf: &HeightField,
    lo: f32,
    hi: f32,
) -> io::Result<()> {
    let heights = hf.combined_heights();
    let span = (hi - lo).max(1e-6);
    let mut f = BufWriter::new(File::create(path)?);
    let mut buf = Vec::with_capacity(heights.len() * 2);
    for y in (0..hf.height).rev() {
        let row = &heights[y * hf.width..(y + 1) * hf.width];
        for &h in row {
            let t = ((h - lo) / span).clamp(0.0, 1.0);
            let q = (t * 65535.0).round() as u16;
            buf.extend_from_slice(&q.to_le_bytes());
        }
    }
    f.write_all(&buf)
}

/// Writes a Unity Terrain 16-bit little-endian `.raw` heightmap.
pub fn write_unity_raw(path: &Path, hf: &HeightField) -> io::Result<()> {
    let (lo, hi) = hf.elevation_range();
    write_unity_raw_with_range(path, hf, lo, hi)
}

/// Encodes a spec-compliant little-endian Baseline Float32 GeoTIFF 1.1 (`.tif`) with EPSG:3857
/// projected metric georeferencing (`ModelPixelScaleTag`, `ModelTiepointTag`, `GeoKeyDirectoryTag`).
pub fn encode_geotiff_f32(width: usize, height: usize, data: &[f32], cell_size_m: f32) -> Vec<u8> {
    assert_eq!(data.len(), width * height);
    let num_entries: u16 = 13;
    // Layout:
    //   [0..8]                       TIFF header (II, 42, ifd_offset=8)
    //   [8 .. 8+2+13*12+4]           IFD0 (162 bytes -> ends at 170, padded to 176 for 8-byte alignment)
    //   [176..200]                   ModelPixelScaleTag (3 x f64 = 24 bytes)
    //   [200..248]                   ModelTiepointTag   (6 x f64 = 48 bytes)
    //   [248..280]                   GeoKeyDirectoryTag (16 x u16 = 32 bytes)
    //   [280..]                      Uncompressed Float32 pixel strip (width * height * 4 bytes)
    let ifd_offset: u32 = 8;
    let ifd_size = 2 + (num_entries as usize) * 12 + 4;
    let scale_off = (ifd_offset as usize + ifd_size + 7) & !7;
    let tie_off = scale_off + 24;
    let gkd_off = tie_off + 48;
    let pixel_off = gkd_off + 32;
    let pixel_bytes = width * height * 4;

    let mut out = Vec::with_capacity(pixel_off + pixel_bytes);
    // TIFF Little-Endian Header
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());

    let push_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val_or_off: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val_or_off.to_le_bytes());
    };

    const TYPE_SHORT: u16 = 3;
    const TYPE_LONG: u16 = 4;
    const TYPE_DOUBLE: u16 = 12;

    out.extend_from_slice(&num_entries.to_le_bytes());
    // Strictly ascending tag IDs per TIFF 6.0 specification
    push_entry(&mut out, 256, TYPE_LONG, 1, width as u32); // ImageWidth
    push_entry(&mut out, 257, TYPE_LONG, 1, height as u32); // ImageLength
    push_entry(&mut out, 258, TYPE_SHORT, 1, 32); // BitsPerSample = 32
    push_entry(&mut out, 259, TYPE_SHORT, 1, 1); // Compression = None
    push_entry(&mut out, 262, TYPE_SHORT, 1, 1); // PhotometricInterpretation = MinIsBlack
    push_entry(&mut out, 273, TYPE_LONG, 1, pixel_off as u32); // StripOffsets
    push_entry(&mut out, 277, TYPE_SHORT, 1, 1); // SamplesPerPixel = 1
    push_entry(&mut out, 278, TYPE_LONG, 1, height as u32); // RowsPerStrip
    push_entry(&mut out, 279, TYPE_LONG, 1, pixel_bytes as u32); // StripByteCounts
    push_entry(&mut out, 339, TYPE_SHORT, 1, 3); // SampleFormat = 3 (IEEE Float)
    push_entry(&mut out, 33550, TYPE_DOUBLE, 3, scale_off as u32); // ModelPixelScaleTag
    push_entry(&mut out, 33922, TYPE_DOUBLE, 6, tie_off as u32); // ModelTiepointTag
    push_entry(&mut out, 34735, TYPE_SHORT, 16, gkd_off as u32); // GeoKeyDirectoryTag
    out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD = 0

    while out.len() < scale_off {
        out.push(0);
    }

    let cell = (cell_size_m as f64).max(1e-3);
    // ModelPixelScaleTag: [ScaleX, ScaleY, ScaleZ]
    for v in [cell, cell, 0.0f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    // ModelTiepointTag: raster (0,0,0) -> world top-left (-W/2, +H/2, 0) north-up
    let origin_x = -0.5 * (width.saturating_sub(1) as f64) * cell;
    let origin_y = 0.5 * (height.saturating_sub(1) as f64) * cell;
    for v in [0.0f64, 0.0, 0.0, origin_x, origin_y, 0.0] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    // GeoKeyDirectoryTag: GeoTIFF 1.1, 3 keys (Projected, PixelIsArea, EPSG:3857)
    let geokeys: [u16; 16] = [
        1, 1, 0, 3, // KeyDirectoryVersion=1, KeyRevision=1, MinorRevision=0, NumberOfKeys=3
        1024, 0, 1, 1, // GTModelTypeGeoKey = ModelTypeProjected
        1025, 0, 1, 1, // GTRasterTypeGeoKey = RasterPixelIsArea
        3072, 0, 1, 3857, // ProjectedCSTypeGeoKey = WGS 84 / Pseudo-Mercator (metric meters)
    ];
    for k in geokeys {
        out.extend_from_slice(&k.to_le_bytes());
    }
    debug_assert_eq!(out.len(), pixel_off);

    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Writes a lossless 32-bit float GeoTIFF (`.tif`) heightmap with metric georeferencing tags.
pub fn write_geotiff(path: &Path, hf: &HeightField) -> io::Result<()> {
    let heights = hf.combined_heights();
    let bytes = encode_geotiff_f32(hf.width, hf.height, &heights, hf.cell_size_m());
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Writes a `[0, 1]` named mask as an 8-bit grayscale PNG.
pub fn write_mask_png8(path: &Path, mask: &MaskField) -> io::Result<()> {
    let samples: Vec<u8> = mask
        .values
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    write_gray8_png(path, mask.width, mask.height, &samples)
}

/// Writes a `[0, 1]` named mask as a lossless 16-bit grayscale PNG.
pub fn write_mask_png16(path: &Path, mask: &MaskField) -> io::Result<()> {
    write_heightmap_png16(path, mask.width, mask.height, &mask.values, 0.0, 1.0)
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

/// Encodes an 8-bit RGB tangent-space normal map PNG (`R=nx, G=-nz, B=ny` mapped to `[0, 255]`).
pub fn encode_normal_map_png(hf: &HeightField) -> Vec<u8> {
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
    encode_rgb8_png(hf.width, hf.height, &rgb)
}

/// Writes an 8-bit RGB tangent-space normal map PNG (`R=nx, G=nz, B=ny` mapped to `[0, 255]`).
pub fn write_normal_map_png(path: &Path, hf: &HeightField) -> io::Result<()> {
    let bytes = encode_normal_map_png(hf);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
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

/// Normalizes 4 non-negative weight channels into an 8-bit RGBA splatmap buffer using exact
/// integer Largest Remainder apportionment so EVERY pixel strictly satisfies `R + G + B + A == 255`
/// (zero black seams in Unreal Engine, Unity, and Godot terrain shaders).
/// `sharpness` (`>= 0.25`, default `1.0`) applies contrast sharpening (`w^sharpness`) before normalizing.
pub fn pack_splatmap_rgba8(
    channels: [&[f32]; 4],
    sharpness: f32,
) -> Result<Vec<u8>, String> {
    let [ch_r, ch_g, ch_b, ch_a] = channels;
    let n = ch_r.len();
    if ch_g.len() != n || ch_b.len() != n || ch_a.len() != n {
        return Err(format!(
            "splatmap channel length mismatch: R={n}, G={}, B={}, A={}",
            ch_g.len(),
            ch_b.len(),
            ch_a.len()
        ));
    }
    if !sharpness.is_finite() || sharpness < 0.25 {
        return Err("splatmap `sharpness` must be finite and >= 0.25".into());
    }

    let mut rgba = vec![0u8; n * 4];
    for i in 0..n {
        let mut w = [
            if ch_r[i].is_finite() { ch_r[i].max(0.0) } else { 0.0 },
            if ch_g[i].is_finite() { ch_g[i].max(0.0) } else { 0.0 },
            if ch_b[i].is_finite() { ch_b[i].max(0.0) } else { 0.0 },
            if ch_a[i].is_finite() { ch_a[i].max(0.0) } else { 0.0 },
        ];
        if (sharpness - 1.0).abs() > 1e-4 {
            for slot in &mut w {
                *slot = slot.powf(sharpness);
            }
        }
        let sum = w[0] + w[1] + w[2] + w[3];
        let base_off = i * 4;
        if !sum.is_finite() || sum <= 1e-9 {
            rgba[base_off] = 255;
            rgba[base_off + 1] = 0;
            rgba[base_off + 2] = 0;
            rgba[base_off + 3] = 0;
            continue;
        }
        let scale = 255.0 / sum;
        let mut floors = [0u8; 4];
        let mut rems = [0.0f32; 4];
        let mut floor_sum = 0u16;
        for c in 0..4 {
            let exact = (w[c] * scale).clamp(0.0, 255.0);
            let f = exact.floor() as u8;
            floors[c] = f;
            rems[c] = exact - f as f32;
            floor_sum += f as u16;
        }
        let deficit = 255u16.saturating_sub(floor_sum) as usize;
        if deficit > 0 {
            let mut order = [0usize, 1, 2, 3];
            crate::parallel::sort_slice_by(&mut order, |&a, &b| {
                rems[b].total_cmp(&rems[a]).then_with(|| a.cmp(&b))
            });
            for &c in order.iter().take(deficit.min(4)) {
                floors[c] = floors[c].saturating_add(1);
            }
        }
        rgba[base_off..base_off + 4].copy_from_slice(&floors);
    }
    Ok(rgba)
}

/// Synthesizes a default 4-layer engine-ready RGBA splatmap (`R=Rock/Cliff, G=Meadow/Forest,
/// B=Alluvial/Wet/Sand, A=Snow/Ice`) strictly normalized so every pixel sums to `255`.
pub fn build_default_splatmap_rgba8(hf: &HeightField, biomes: &BiomeMap, sharpness: f32) -> Vec<u8> {
    let n = hf.len();
    let mut ch_r = Vec::with_capacity(n);
    let mut ch_g = Vec::with_capacity(n);
    let mut ch_b = Vec::with_capacity(n);
    let mut ch_a = Vec::with_capacity(n);
    for (i, bw) in biomes.weights.iter().enumerate().take(n) {
        let sed_boost = (hf.sediment[i] / (hf.sediment[i] + 4.0)).clamp(0.0, 0.35);
        ch_r.push((bw[1] + bw[6]).max(0.0)); // Cliff + Strata/Basalt
        ch_g.push((bw[2] + bw[3]).max(0.0)); // Meadow + Forest
        ch_b.push((bw[4] + bw[5] + bw[7] + sed_boost * 0.25).max(0.0)); // Sand/Talus + Wetland + Water
        ch_a.push(bw[0].max(0.0)); // Alpine Snow/Ice
    }
    let sharp = if sharpness.is_finite() && sharpness >= 0.25 {
        sharpness
    } else {
        1.0
    };
    pack_splatmap_rgba8([&ch_r, &ch_g, &ch_b, &ch_a], sharp).unwrap_or_else(|_| vec![0u8; n * 4])
}

/// Encodes a strictly unit-partitioned (`R + G + B + A == 255`) 8-bit RGBA splatmap PNG in memory.
pub fn encode_splatmap_png(
    width: usize,
    height: usize,
    channels: [&[f32]; 4],
    sharpness: f32,
) -> Result<Vec<u8>, String> {
    if channels[0].len() != width * height {
        return Err(format!(
            "splatmap dimensions {width}x{height} do not match channel length {}",
            channels[0].len()
        ));
    }
    let rgba = pack_splatmap_rgba8(channels, sharpness)?;
    Ok(crate::io::png::encode_rgba8_png(width, height, &rgba))
}

/// Exports a strictly unit-partitioned (`R + G + B + A == 255`) 4-channel RGBA splatmap PNG to disk.
pub fn export_splatmap(
    path: &Path,
    width: usize,
    height: usize,
    channels: [&[f32]; 4],
    sharpness: f32,
) -> Result<(), String> {
    let bytes = encode_splatmap_png(width, height, channels, sharpness)?;
    std::fs::write(path, bytes)
        .map_err(|e| format!("failed to write splatmap `{}`: {e}", path.display()))
}

/// Exports the default 4-layer engine-ready RGBA splatmap PNG (`R+G+B+A == 255`) to disk.
pub fn export_default_splatmap(
    path: &Path,
    hf: &HeightField,
    biomes: &BiomeMap,
    sharpness: f32,
) -> io::Result<()> {
    let rgba = build_default_splatmap_rgba8(hf, biomes, sharpness);
    write_rgba8_png(path, hf.width, hf.height, &rgba)
}

#[inline]
fn lin_to_srgb_u8(u: f32) -> u8 {
    let c = u.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let tc = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * tc,
        a[1] + (b[1] - a[1]) * tc,
        a[2] + (b[2] - a[2]) * tc,
    ]
}

/// Encodes a shadow-free, engine-ready PBR BaseColor (Albedo) sRGB 8-bit PNG into memory.
pub fn encode_albedo_png(hf: &HeightField, biomes: &BiomeMap) -> Vec<u8> {
    let w = hf.width;
    let h = hf.height;
    let heights = hf.combined_heights();
    let max_wear = hf.wear.iter().copied().fold(1.0f32, f32::max);
    let sea = hf.scale.sea_level_m;
    let theme = biomes.theme;
    let mut rgb = vec![0u8; w * h * 3];

    par_for_each_row_mut(&mut rgb, w * 3, |y, row| {
        let v = y as f32 / (h - 1).max(1) as f32;
        for x in 0..w {
            let u = x as f32 / (w - 1).max(1) as f32;
            let idx = y * w + x;
            let z = heights[idx];
            let bw = biomes.weights[idx];
            let wear_n = (hf.wear[idx] / (max_wear * 0.25 + 1.0)).clamp(0.0, 1.0);
            let dep_n = (hf.deposition[idx] / (hf.deposition[idx] + 8.0)).clamp(0.0, 1.0);
            let (m1, _, _) = gradient_noise_2d_deriv(u * 46.0, v * 46.0, 991, 0);
            let (m2, _, _) = gradient_noise_2d_deriv(u * 140.0, v * 140.0, 1483, 0);
            let micro = m1 * 0.65 + m2 * 0.35;
            let strata_phase = z * 0.048 + m1 * 1.35 + (u - 0.5) * 3.8 - (v - 0.5) * 2.4;
            let strata_band = ((strata_phase.sin() * 0.5 + 0.5) * 0.58
                + ((strata_phase * 2.45 + 0.7).cos() * 0.5 + 0.5) * 0.28
                + ((strata_phase * 5.3 - 0.4).sin() * 0.5 + 0.5) * 0.14)
                .clamp(0.0, 1.0);
            let granite = (((u * 28.0 + v * 16.0 + m1 * 2.4).sin() * 0.5 + 0.5) * 0.55
                + ((u * 65.0 - v * 48.0 + m2 * 1.8).cos() * 0.5 + 0.5) * 0.45)
                .clamp(0.0, 1.0);

            let (c_snow, c_cliff, c_meadow, c_forest, c_sand, c_wet, c_strata, c_water) =
                match theme {
                    BiomeTheme::Alpine => (
                        [0.84, 0.89, 0.96],
                        [
                            0.095 * (0.76 + 0.44 * granite),
                            0.108 * (0.76 + 0.44 * granite),
                            0.132 * (0.76 + 0.44 * granite),
                        ],
                        [
                            0.12 * (0.82 + 0.34 * micro),
                            0.24 * (0.82 + 0.34 * micro),
                            0.068 * (0.82 + 0.34 * micro),
                        ],
                        [
                            0.024 * (0.78 + 0.42 * micro),
                            0.078 * (0.78 + 0.42 * micro),
                            0.032 * (0.78 + 0.42 * micro),
                        ],
                        [0.22, 0.215, 0.205],
                        [0.07, 0.175, 0.060],
                        [0.14, 0.155, 0.18],
                        [0.024, 0.14, 0.24],
                    ),
                    BiomeTheme::Canyon => {
                        let deep = [0.36, 0.085, 0.045];
                        let terra = [0.56, 0.19, 0.075];
                        let ochre = [0.68, 0.36, 0.15];
                        let cream = [0.72, 0.56, 0.36];
                        let rock = if strata_band < 0.34 {
                            lerp3(deep, terra, strata_band / 0.34)
                        } else if strata_band < 0.72 {
                            lerp3(terra, ochre, (strata_band - 0.34) / 0.38)
                        } else {
                            lerp3(ochre, cream, (strata_band - 0.72) / 0.28)
                        };
                        (
                            cream,
                            [rock[0] * 0.86, rock[1] * 0.86, rock[2] * 0.86],
                            [0.34, 0.27, 0.14],
                            [0.11, 0.16, 0.07],
                            [0.64, 0.44, 0.26],
                            [0.14, 0.24, 0.11],
                            rock,
                            [0.025, 0.19, 0.16],
                        )
                    }
                    BiomeTheme::Volcanic => (
                        [0.72, 0.72, 0.74],
                        [
                            0.045 * (0.75 + 0.45 * granite),
                            0.044 * (0.75 + 0.45 * granite),
                            0.050 * (0.75 + 0.45 * granite),
                        ],
                        [0.085, 0.23, 0.045],
                        [0.022, 0.105, 0.026],
                        [0.74, 0.67, 0.52],
                        [0.04, 0.16, 0.045],
                        [0.068, 0.062, 0.066],
                        [0.025, 0.24, 0.30],
                    ),
                    BiomeTheme::Highland => (
                        [0.78, 0.82, 0.86],
                        [
                            0.092 * (0.80 + 0.38 * granite),
                            0.098 * (0.80 + 0.38 * granite),
                            0.108 * (0.80 + 0.38 * granite),
                        ],
                        lerp3([0.16, 0.145, 0.055], [0.22, 0.115, 0.145], (m1 * 0.5 + 0.5).clamp(0.0, 1.0)),
                        [0.032, 0.088, 0.036],
                        [0.24, 0.21, 0.17],
                        [0.095, 0.185, 0.055],
                        [0.115, 0.120, 0.130],
                        [0.022, 0.085, 0.115],
                    ),
                };

            let cols = [c_snow, c_cliff, c_meadow, c_forest, c_sand, c_wet, c_strata, c_water];
            let mut acc = [0.0f32; 3];
            for (col, &w_ch) in cols.iter().zip(bw.iter()) {
                acc[0] += col[0] * w_ch;
                acc[1] += col[1] * w_ch;
                acc[2] += col[2] * w_ch;
            }
            let wear_mul = 1.0 - wear_n * 0.22 * (1.0 - bw[0]);
            acc = [acc[0] * wear_mul, acc[1] * wear_mul, acc[2] * wear_mul];
            acc = lerp3(acc, c_sand, dep_n * 0.15 * (1.0 - bw[0]) * (1.0 - bw[7]));

            let is_water = z < sea || hf.lake[idx] > 0.25 || hf.river_depth[idx] > 0.12;
            if is_water {
                acc = lerp3(acc, c_water, 0.78);
            } else if z < sea + 5.0 {
                let wet = (1.0 - (z - sea) / 5.0) * 0.32;
                acc = [acc[0] * (1.0 - wet), acc[1] * (1.0 - wet), acc[2] * (1.0 - wet)];
            }

            row[x * 3] = lin_to_srgb_u8(acc[0]);
            row[x * 3 + 1] = lin_to_srgb_u8(acc[1]);
            row[x * 3 + 2] = lin_to_srgb_u8(acc[2]);
        }
    });
    encode_rgb8_png(w, h, &rgb)
}

/// Bakes a shadow-free, engine-ready PBR BaseColor (Albedo) sRGB 8-bit PNG directly from the
/// 8-channel biome map, erosion wear/deposition, geological strata, and rock fractures.
pub fn write_albedo_png(path: &Path, hf: &HeightField, biomes: &BiomeMap) -> io::Result<()> {
    let bytes = encode_albedo_png(hf, biomes);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Encodes a glTF / UE5 / Unity-standard linear ORM PBR map PNG (`R=AO, G=Roughness, B=Wetness`).
pub fn encode_orm_png(hf: &HeightField, biomes: &BiomeMap) -> Vec<u8> {
    let w = hf.width;
    let h = hf.height;
    let heights = hf.combined_heights();
    let cell_m = hf.cell_size_m().max(0.25);
    let sea = hf.scale.sea_level_m;
    let mut rgb = vec![0u8; w * h * 3];

    let h_ref = &heights;
    par_for_each_row_mut(&mut rgb, w * 3, |y, row| {
        let dirs: [(isize, isize); 8] = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (-1, 1), (1, -1), (-1, -1),
        ];
        for x in 0..w {
            let idx = y * w + x;
            let hc = h_ref[idx];
            let mut occ = 0.0f32;
            for &(dx, dy) in &dirs {
                let mut max_ang = 0.0f32;
                for &step in &[2isize, 6, 14] {
                    let nx = (x as isize + dx * step).clamp(0, (w - 1) as isize) as usize;
                    let ny = (y as isize + dy * step).clamp(0, (h - 1) as isize) as usize;
                    let dist = ((dx * dx + dy * dy) as f32).sqrt() * (step as f32) * cell_m;
                    let dh = h_ref[ny * w + nx] - hc;
                    if dh > 0.0 {
                        let s = dh / dist.max(1e-3);
                        let ang = s / (1.0 + s * s).sqrt();
                        if ang > max_ang {
                            max_ang = ang;
                        }
                    }
                }
                occ += max_ang;
            }
            let ao = (1.0 - (occ / 8.0) * 1.12).clamp(0.14, 1.0);

            let bw = biomes.weights[idx];
            // Per-biome physical roughness: [snow, cliff, meadow, forest, sand, wetland, strata, water]
            let rough_ch = [0.46f32, 0.78, 0.88, 0.92, 0.84, 0.56, 0.74, 0.08];
            let mut rough = 0.0f32;
            for (&w_ch, &r_ch) in bw.iter().zip(rough_ch.iter()) {
                rough += w_ch * r_ch;
            }
            let water_cov = if hc < sea || hf.lake[idx] > 0.25 || hf.river_depth[idx] > 0.12 {
                1.0f32
            } else {
                bw[7]
            };
            let shore_wet = if hc >= sea && hc < sea + 6.0 {
                1.0 - (hc - sea) / 6.0
            } else {
                0.0
            };
            let wetness = (water_cov.max(biomes.wetness[idx] * 0.75).max(shore_wet * 0.85)
                + bw[5] * 0.45)
                .clamp(0.0, 1.0);
            // Wet rock/sand gets visibly glossier (lower roughness)
            rough = (rough * (1.0 - wetness * 0.55) + 0.07 * water_cov).clamp(0.05, 0.98);

            row[x * 3] = (ao * 255.0).round() as u8;
            row[x * 3 + 1] = (rough * 255.0).round() as u8;
            row[x * 3 + 2] = (wetness * 255.0).round() as u8;
        }
    });
    encode_rgb8_png(w, h, &rgb)
}

/// Bakes a glTF / UE5 / Unity-standard linear ORM PBR map PNG:
/// - `R` = Multi-scale 8-compass Horizon Ambient Occlusion `[0..255]`
/// - `G` = Physically based surface Roughness `[0..255]` (water ~0.08, snow ~0.46, rock ~0.78, foliage ~0.90)
/// - `B` = Surface Wetness / Specular Mask `[0..255]` (water/river/shoreline/wetlands)
pub fn write_orm_png(path: &Path, hf: &HeightField, biomes: &BiomeMap) -> io::Result<()> {
    let bytes = encode_orm_png(hf, biomes);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Bakes industrial geological masks into a single RGBA8 PNG for procedural material graphs
/// (Unreal Material Layer Blend / Houdini / Blender Shader Nodes):
/// - `R` = Hydraulic Wear (carved gully intensity)
/// - `G` = Sediment Deposition (alluvial fans & scree thickness)
/// - `B` = Hydrology Flow (log-normalized drainage network)
/// - `A` = Exposed Convexity & Cliff Mask (ridge edge wear & cliff selector)
pub fn write_erosion_masks_png(
    path: &Path,
    hf: &HeightField,
    biomes: &BiomeMap,
) -> io::Result<()> {
    let w = hf.width;
    let h = hf.height;
    let max_wear = hf.wear.iter().copied().fold(1e-3f32, f32::max);
    let max_dep = hf.deposition.iter().copied().fold(1e-3f32, f32::max);
    let max_flow = hf.flow.iter().copied().fold(1.0f32, f32::max);
    let flow_log_max = max_flow.ln_1p().max(1.0);
    let mut rgba = vec![0u8; w * h * 4];

    par_for_each_row_mut(&mut rgba, w * 4, |y, row| {
        for x in 0..w {
            let idx = y * w + x;
            let wear = (hf.wear[idx] / (max_wear * 0.30 + 1e-4)).clamp(0.0, 1.0);
            let dep = (hf.deposition[idx] / (max_dep * 0.30 + 1e-4)).clamp(0.0, 1.0);
            let flow = (hf.flow[idx].ln_1p() / flow_log_max).clamp(0.0, 1.0);
            let nrm = hf.normal_at(x, y);
            let steep = (1.0 - nrm[1].clamp(0.0, 1.0)) * 2.4;
            let convex = (biomes.curvature[idx] * 2.5 + 0.5).clamp(0.0, 1.0);
            let ridge_cliff = (steep * 0.65 + convex * 0.35).clamp(0.0, 1.0);

            row[x * 4] = (wear * 255.0).round() as u8;
            row[x * 4 + 1] = (dep * 255.0).round() as u8;
            row[x * 4 + 2] = (flow * 255.0).round() as u8;
            row[x * 4 + 3] = (ridge_cliff * 255.0).round() as u8;
        }
    });
    write_rgba8_png(path, w, h, &rgba)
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

/// Writes a lossless metric ESRI ASCII Grid (`.asc`) elevation raster symmetrical with
/// `crate::io::dem::import_dem_file` (`ncols`, `nrows`, `xllcorner`, `yllcorner`, `cellsize`, `NODATA_value`).
pub fn write_esri_asc(path: &Path, hf: &HeightField) -> io::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    let heights = hf.combined_heights();
    writeln!(f, "ncols {}", hf.width)?;
    writeln!(f, "nrows {}", hf.height)?;
    writeln!(f, "xllcorner 0.0")?;
    writeln!(f, "yllcorner 0.0")?;
    writeln!(f, "cellsize {:.6}", hf.cell_size_m())?;
    writeln!(f, "NODATA_value -9999")?;
    for y in 0..hf.height {
        let row = &heights[y * hf.width..(y + 1) * hf.width];
        for (x, &v) in row.iter().enumerate() {
            if x > 0 {
                write!(f, " ")?;
            }
            if v.is_finite() {
                write!(f, "{v:.4}")?;
            } else {
                write!(f, "-9999")?;
            }
        }
        writeln!(f)?;
    }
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
        for (i, b) in hf.bedrock.iter_mut().enumerate() {
            *b = i as f32 * 5.0;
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

    #[test]
    fn pbr_albedo_orm_and_erosion_masks_bake_valid_pngs() {
        use crate::biome::{BiomeConfig, compute_biomes};
        use crate::noise::FractalParams;
        use crate::tectonics::{BlendMode, apply_ridged};

        let mut hf = HeightField::new(48, 48, WorldScale::default());
        apply_ridged(&mut hf, FractalParams::default(), 2.2, 1800.0, BlendMode::Replace);
        for i in 0..hf.len() {
            hf.wear[i] = (i % 17) as f32 * 0.4;
            hf.deposition[i] = ((i * 3) % 11) as f32 * 0.3;
            hf.flow[i] = 1.0 + (i % 50) as f32 * 4.0;
        }
        let dir = std::env::temp_dir().join("strath_pbr_bake_test");
        std::fs::create_dir_all(&dir).unwrap();
        for theme in [
            BiomeTheme::Alpine,
            BiomeTheme::Canyon,
            BiomeTheme::Volcanic,
            BiomeTheme::Highland,
        ] {
            let bm = compute_biomes(&hf, BiomeConfig::for_theme(theme));
            let p_alb = dir.join(format!("{}_albedo.png", theme.name()));
            let p_orm = dir.join(format!("{}_orm.png", theme.name()));
            let p_msk = dir.join(format!("{}_masks.png", theme.name()));
            write_albedo_png(&p_alb, &hf, &bm).unwrap();
            write_orm_png(&p_orm, &hf, &bm).unwrap();
            write_erosion_masks_png(&p_msk, &hf, &bm).unwrap();
            for p in [&p_alb, &p_orm, &p_msk] {
                let bytes = std::fs::read(p).unwrap();
                assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
                assert!(bytes.len() > 256);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn geotiff_and_unity_raw_exporters_write_spec_compliant_payloads() {
        let mut hf = HeightField::new(16, 16, WorldScale::default());
        for y in 0..16 {
            for x in 0..16 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = 100.0 + x as f32 * 10.0 + y as f32 * 50.0;
            }
        }
        let tif = encode_geotiff_f32(16, 16, &hf.combined_heights(), hf.cell_size_m());
        assert_eq!(&tif[0..4], b"II\x2a\x00");
        // Verify bit-exact last f32 pixel
        let tail = &tif[tif.len() - 4..];
        let last_f32 = f32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        assert_eq!(last_f32.to_bits(), hf.elevation(15, 15).to_bits());

        let tmp = std::env::temp_dir().join("strath_unity_raw_test.raw");
        write_unity_raw(&tmp, &hf).unwrap();
        let raw = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(raw.len(), 16 * 16 * 2);
        // Unity raw flips Y: row 0 in file corresponds to bottom row y=15, x=0..15
        let top_left_file = u16::from_le_bytes([raw[0], raw[1]]);
        let bottom_right_file = u16::from_le_bytes([raw[raw.len() - 2], raw[raw.len() - 1]]);
        assert!(top_left_file > bottom_right_file);
    }

    #[test]
    fn esri_asc_exporter_roundtrips_with_import_dem_within_1mm() {
        use crate::io::dem::{DemFormat, DemImportConfig, import_dem_file};

        let mut hf = HeightField::new(
            32,
            32,
            WorldScale {
                world_size_m: 1550.0,
                max_elevation_m: 1500.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..32 {
            for x in 0..32 {
                let i = hf.idx(x, y);
                hf.bedrock[i] = 123.4567 + (x as f32) * 14.25 - (y as f32) * 6.125;
                hf.sediment[i] = ((x + y) % 5) as f32 * 0.375;
            }
        }

        let tmp = std::env::temp_dir().join("strath_esri_asc_roundtrip_v352.asc");
        write_esri_asc(&tmp, &hf).unwrap();

        let mut reimported = HeightField::new(32, 32, hf.scale);
        let cfg = DemImportConfig {
            format: DemFormat::EsriAscii,
            ..DemImportConfig::default()
        };
        import_dem_file(&mut reimported, &tmp, &cfg).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let mut max_err = 0.0f32;
        for i in 0..hf.len() {
            let err = (hf.elevation_idx(i) - reimported.elevation_idx(i)).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-3,
            "ESRI ASCII .asc roundtrip max error too large: {max_err:.6}m"
        );
    }

    #[test]
    fn splatmap_largest_remainder_guarantees_exact_255_unit_partition_on_every_pixel() {
        use crate::io::png::decode_rgba8_png;

        let w = 16;
        let h = 16;
        let n = w * h;
        let mut ch_r = Vec::with_capacity(n);
        let mut ch_g = Vec::with_capacity(n);
        let mut ch_b = Vec::with_capacity(n);
        let mut ch_a = Vec::with_capacity(n);
        for i in 0..n {
            if i == 0 {
                // Degenerate all-zero pixel must still sum strictly to 255
                ch_r.push(0.0);
                ch_g.push(0.0);
                ch_b.push(0.0);
                ch_a.push(0.0);
            } else if i == 1 {
                // Equal 4-way split: 255 / 4 = 63.75 -> Largest Remainder gives 64+64+64+63 = 255
                ch_r.push(1.0);
                ch_g.push(1.0);
                ch_b.push(1.0);
                ch_a.push(1.0);
            } else if i < 64 {
                // Dominated by R
                ch_r.push(0.95);
                ch_g.push(0.02);
                ch_b.push(0.02);
                ch_a.push(0.01);
            } else {
                // Varied arbitrary weights including fractional remainders
                let t = i as f32 / n as f32;
                ch_r.push(t * 0.7);
                ch_g.push((1.0 - t) * 0.8);
                ch_b.push((t * std::f32::consts::PI).sin().abs());
                ch_a.push((t * 5.71).cos().abs());
            }
        }

        let png = encode_splatmap_png(w, h, [&ch_r, &ch_g, &ch_b, &ch_a], 1.5).unwrap();
        let (dw, dh, rgba) = decode_rgba8_png(&png).unwrap();
        assert_eq!((dw, dh), (w, h));
        for px in rgba.chunks_exact(4) {
            let sum = px[0] as u16 + px[1] as u16 + px[2] as u16 + px[3] as u16;
            assert_eq!(sum, 255, "splatmap pixel {:?} does not sum to 255", px);
        }
        // Pixel 2 is strongly dominated by R channel (even stronger after sharpness=1.5)
        assert!(rgba[8] > 240 && rgba[9] < 10);
        // Reject invalid sharpness or mismatched channel lengths cleanly
        assert!(pack_splatmap_rgba8([&ch_r, &ch_g, &ch_b, &ch_a], 0.0).is_err());
        assert!(pack_splatmap_rgba8([&ch_r[..4], &ch_g, &ch_b, &ch_a], 1.0).is_err());
    }
}
