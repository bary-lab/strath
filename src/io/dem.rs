//! Pure-Rust Real-World GIS DEM Importer with automatic bilinear resampling & elevation scaling.
//!
//! Supported formats:
//! - 16-bit (and 8-bit fallback) grayscale PNG heightmaps (`.png`)
//! - 16-bit RAW heightmaps (`.r16`, `.raw`, little-endian UE5/Unity standard or big-endian)
//! - ESRI ASCII Grid GIS DEM files (`.asc`) with metric elevations and `NODATA_value` hole repair
//! - Baseline GeoTIFF / TIFF DEM files (`.tif`, `.tiff`, Float32/Float64/UInt16/Int16/UInt8, uncompressed or Deflate)

use crate::field::HeightField;
use crate::io::png::decode_png_heightmap;
use crate::parallel::par_for_each_row_mut;
use crate::tectonics::BlendMode;
use std::path::Path;

/// Input DEM file format selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemFormat {
    Auto,
    Png,
    Raw16,
    EsriAscii,
    GeoTiff,
}

/// Configuration for loading and mapping a real-world DEM into a `HeightField`.
#[derive(Debug, Clone, Copy)]
pub struct DemImportConfig {
    /// Format override (`DemFormat::Auto` detects by file extension or PNG magic bytes).
    pub format: DemFormat,
    /// Optional target minimum elevation in meters.
    /// - For normalized formats (PNG, `.r16`), defaults to `0.0`.
    /// - For metric formats (`.asc`), only remaps if both `min_elevation_m` and `max_elevation_m` are set.
    pub min_elevation_m: Option<f32>,
    /// Optional target maximum elevation in meters.
    /// - For normalized formats (PNG, `.r16`), defaults to `hf.scale.max_elevation_m`.
    /// - For metric formats (`.asc`), only remaps if both `min_elevation_m` and `max_elevation_m` are set.
    pub max_elevation_m: Option<f32>,
    /// Elevation vertical multiplier applied after decoding/remapping (default `1.0`).
    pub z_scale: f32,
    /// Vertical elevation offset in meters added after scaling (default `0.0`).
    pub z_offset_m: f32,
    /// Optional explicit source width for non-square `.r16` files.
    pub src_width: Option<usize>,
    /// Optional explicit source height for non-square `.r16` files.
    pub src_height: Option<usize>,
    /// Byte order for `.r16` files (`false` = little-endian UE5/Unity standard).
    pub big_endian: bool,
    /// How the imported DEM blends onto `hf.bedrock`.
    pub blend: BlendMode,
}

impl Default for DemImportConfig {
    fn default() -> Self {
        Self {
            format: DemFormat::Auto,
            min_elevation_m: None,
            max_elevation_m: None,
            z_scale: 1.0,
            z_offset_m: 0.0,
            src_width: None,
            src_height: None,
            big_endian: false,
            blend: BlendMode::Replace,
        }
    }
}

/// Decoded source DEM grid prior to resampling into a `HeightField`.
#[derive(Debug, Clone)]
pub struct DemGrid {
    pub width: usize,
    pub height: usize,
    /// Row-major samples: either metric meters (`is_metric == true`) or normalized `[0, 1]`.
    pub samples: Vec<f32>,
    /// `true` for metric GIS grids (ESRI ASCII `.asc`), `false` for normalized `[0, 1]` rasters.
    pub is_metric: bool,
    /// Optional GIS cell spacing in meters parsed from `.asc` `cellsize`.
    pub cell_size_m: Option<f32>,
    /// Optional lower-left X coordinate parsed from `.asc` `xllcorner` / `xllcenter`.
    pub xll: Option<f64>,
    /// Optional lower-left Y coordinate parsed from `.asc` `yllcorner` / `yllcenter`.
    pub yll: Option<f64>,
    /// Count of `NODATA_value` or non-finite pixels safely repaired via neighbor interpolation.
    pub nodata_repaired: usize,
}

/// Parses an ESRI ASCII Grid (`.asc`) GIS DEM file, repairing any `NODATA_value` cells via
/// neighbor interpolation so imported satellite topography is guaranteed finite and spike-free.
pub fn parse_esri_ascii_grid(text: &str) -> Result<DemGrid, String> {
    let mut ncols: Option<usize> = None;
    let mut nrows: Option<usize> = None;
    let mut xll: Option<f64> = None;
    let mut yll: Option<f64> = None;
    let mut cellsize: Option<f32> = None;
    let mut nodata: f32 = -9999.0;

    let mut tokens = text.split_whitespace().peekable();
    // Parse standard 5-or-6 line key-value header (case-insensitive)
    while let Some(&tok) = tokens.peek() {
        let lower = tok.to_ascii_lowercase();
        match lower.as_str() {
            "ncols" => {
                tokens.next();
                let v = tokens
                    .next()
                    .ok_or_else(|| "missing value after `ncols`".to_string())?;
                ncols = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid `ncols` `{v}`: {e}"))?,
                );
            }
            "nrows" => {
                tokens.next();
                let v = tokens
                    .next()
                    .ok_or_else(|| "missing value after `nrows`".to_string())?;
                nrows = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("invalid `nrows` `{v}`: {e}"))?,
                );
            }
            "xllcorner" | "xllcenter" => {
                tokens.next();
                let v = tokens
                    .next()
                    .ok_or_else(|| format!("missing value after `{lower}`"))?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid `{lower}` `{v}`: {e}"))?;
                if !parsed.is_finite() {
                    return Err(format!("non-finite `{lower}` value"));
                }
                xll = Some(parsed);
            }
            "yllcorner" | "yllcenter" => {
                tokens.next();
                let v = tokens
                    .next()
                    .ok_or_else(|| format!("missing value after `{lower}`"))?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid `{lower}` `{v}`: {e}"))?;
                if !parsed.is_finite() {
                    return Err(format!("non-finite `{lower}` value"));
                }
                yll = Some(parsed);
            }
            "cellsize" => {
                tokens.next();
                let v = tokens
                    .next()
                    .ok_or_else(|| "missing value after `cellsize`".to_string())?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid `cellsize` `{v}`: {e}"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(format!("`cellsize` must be finite and > 0, got `{v}`"));
                }
                cellsize = Some(parsed);
            }
            "nodata_value" => {
                tokens.next();
                let v = tokens
                    .next()
                    .ok_or_else(|| "missing value after `NODATA_value`".to_string())?;
                nodata = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid `NODATA_value` `{v}`: {e}"))?;
            }
            _ => break,
        }
    }

    let w = ncols.ok_or_else(|| "ESRI ASCII `.asc` missing `ncols` header".to_string())?;
    let h = nrows.ok_or_else(|| "ESRI ASCII `.asc` missing `nrows` header".to_string())?;
    if w < 2 || h < 2 || w > 16384 || h > 16384 {
        return Err(format!("unsupported ESRI ASCII dimensions {w}x{h}"));
    }

    let n = w * h;
    let mut samples = Vec::with_capacity(n);
    let mut valid_mask = Vec::with_capacity(n);
    let mut min_valid = f32::INFINITY;
    let mut nodata_repaired = 0usize;

    for tok in tokens.take(n) {
        let v = tok
            .parse::<f32>()
            .map_err(|e| format!("invalid elevation value `{tok}` in `.asc`: {e}"))?;
        let is_nodata = !v.is_finite() || (v - nodata).abs() <= 1e-4 * nodata.abs().max(1.0);
        if is_nodata {
            samples.push(0.0);
            valid_mask.push(false);
            nodata_repaired += 1;
        } else {
            samples.push(v);
            valid_mask.push(true);
            if v < min_valid {
                min_valid = v;
            }
        }
    }

    if samples.len() < n {
        return Err(format!(
            "ESRI ASCII `.asc` truncated: got {} cells, expected {n} ({w}x{h})",
            samples.len()
        ));
    }

    // Iteratively fill any NODATA holes from valid 4-neighbors
    if nodata_repaired > 0 {
        fill_nodata_holes(&mut samples, &mut valid_mask, w, h, min_valid);
    }

    Ok(DemGrid {
        width: w,
        height: h,
        samples,
        is_metric: true,
        cell_size_m: cellsize,
        xll,
        yll,
        nodata_repaired,
    })
}

fn fill_nodata_holes(
    samples: &mut [f32],
    valid_mask: &mut [bool],
    w: usize,
    h: usize,
    min_valid: f32,
) {
    let fallback = if min_valid.is_finite() { min_valid } else { 0.0 };
    let mut next_samples = samples.to_vec();
    let mut next_valid = valid_mask.to_vec();
    let max_passes = w.max(h).clamp(32, 512);
    for _pass in 0..max_passes {
        let mut remaining = 0usize;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if valid_mask[i] {
                    continue;
                }
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                let nbrs = [
                    (x.wrapping_sub(1), y, x > 0),
                    (x + 1, y, x + 1 < w),
                    (x, y.wrapping_sub(1), y > 0),
                    (x, y + 1, y + 1 < h),
                ];
                for (nx, ny, ok) in nbrs {
                    if ok && valid_mask[ny * w + nx] {
                        sum += samples[ny * w + nx];
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    next_samples[i] = sum / cnt;
                    next_valid[i] = true;
                } else {
                    remaining += 1;
                }
            }
        }
        samples.copy_from_slice(&next_samples);
        valid_mask.copy_from_slice(&next_valid);
        if remaining == 0 {
            break;
        }
    }
    for (s, &ok) in samples.iter_mut().zip(valid_mask.iter()) {
        if !ok {
            *s = fallback;
        }
    }
}

/// Parses a Baseline GeoTIFF / TIFF heightfield (`.tif` / `.tiff`).
/// Supports little-endian (`II`) and big-endian (`MM`), uncompressed (`1`) or Deflate/ZIP (`8`/`32946`),
/// Float32 / Float64 / UInt16 / Int16 / UInt8 samples, `ModelPixelScaleTag`, and `GDAL_NODATA` repair.
pub fn parse_geotiff_bytes(bytes: &[u8]) -> Result<DemGrid, String> {
    if bytes.len() < 16 {
        return Err("truncated TIFF file".into());
    }
    let le = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err("invalid TIFF byte order header".into()),
    };
    let rd_u16 = |off: usize| -> Result<u16, String> {
        let s = bytes
            .get(off..off + 2)
            .ok_or_else(|| "TIFF u16 out of bounds".to_string())?;
        Ok(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let rd_u32 = |off: usize| -> Result<u32, String> {
        let s = bytes
            .get(off..off + 4)
            .ok_or_else(|| "TIFF u32 out of bounds".to_string())?;
        Ok(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };
    let rd_f64 = |off: usize| -> Result<f64, String> {
        let s = bytes
            .get(off..off + 8)
            .ok_or_else(|| "TIFF f64 out of bounds".to_string())?;
        let arr: [u8; 8] = s.try_into().map_err(|_| "TIFF f64 slice error")?;
        Ok(if le {
            f64::from_le_bytes(arr)
        } else {
            f64::from_be_bytes(arr)
        })
    };

    if rd_u16(2)? != 42 {
        return Err("unsupported TIFF magic (expected classic TIFF 42)".into());
    }
    let ifd_off = rd_u32(4)? as usize;
    let entry_count = rd_u16(ifd_off)? as usize;
    if entry_count == 0 || entry_count > 4096 {
        return Err(format!("invalid TIFF IFD entry count {entry_count}"));
    }

    let mut width = 0usize;
    let mut height = 0usize;
    let mut bits_per_sample = 0u16;
    let mut compression = 1u16;
    let mut samples_per_pixel = 1u16;
    let mut sample_format = 1u16;
    let mut strip_offsets: Vec<usize> = Vec::new();
    let mut strip_byte_counts: Vec<usize> = Vec::new();
    let mut cell_size_m: Option<f32> = None;
    let mut gdal_nodata: Option<f32> = None;

    let rd_int_array = |ty: u16, count: usize, val_off: usize| -> Result<Vec<usize>, String> {
        let elem_sz = match ty {
            3 => 2usize, // SHORT
            4 => 4usize, // LONG
            _ => return Err(format!("unexpected TIFF integer tag type {ty}")),
        };
        let total = elem_sz * count;
        let base = if total <= 4 { val_off } else { rd_u32(val_off)? as usize };
        let mut out = Vec::with_capacity(count);
        for k in 0..count {
            let v = if elem_sz == 2 {
                rd_u16(base + k * 2)? as usize
            } else {
                rd_u32(base + k * 4)? as usize
            };
            out.push(v);
        }
        Ok(out)
    };

    for e in 0..entry_count {
        let base = ifd_off + 2 + e * 12;
        let tag = rd_u16(base)?;
        let ty = rd_u16(base + 2)?;
        let count = rd_u32(base + 4)? as usize;
        let val_off = base + 8;

        match tag {
            256 => width = rd_int_array(ty, 1, val_off)?[0],
            257 => height = rd_int_array(ty, 1, val_off)?[0],
            258 => bits_per_sample = rd_int_array(ty, 1, val_off)?[0] as u16,
            259 => compression = rd_int_array(ty, 1, val_off)?[0] as u16,
            273 => strip_offsets = rd_int_array(ty, count, val_off)?,
            277 => samples_per_pixel = rd_int_array(ty, 1, val_off)?[0] as u16,
            279 => strip_byte_counts = rd_int_array(ty, count, val_off)?,
            339 => sample_format = rd_int_array(ty, 1, val_off)?[0] as u16,
            33550 if ty == 12 && count >= 1 => {
                let off = rd_u32(val_off)? as usize;
                let sx = rd_f64(off)? as f32;
                if sx.is_finite() && sx > 0.0 {
                    cell_size_m = Some(sx);
                }
            }
            42113 if ty == 2 && count > 0 => {
                let base_s = if count <= 4 {
                    val_off
                } else {
                    rd_u32(val_off)? as usize
                };
                if let Some(raw_s) = bytes.get(base_s..base_s + count)
                    && let Ok(txt) = std::str::from_utf8(raw_s)
                {
                    let trimmed = txt.trim_matches(['\0', ' ', '\t', '\r', '\n']);
                    if let Ok(v) = trimmed.parse::<f32>() {
                        gdal_nodata = Some(v);
                    }
                }
            }
            _ => {}
        }
    }

    if width < 2 || height < 2 || width > 16384 || height > 16384 {
        return Err(format!("unsupported GeoTIFF dimensions {width}x{height}"));
    }
    if strip_offsets.is_empty() || strip_offsets.len() != strip_byte_counts.len() {
        return Err("missing or mismatched TIFF strip offsets/byte counts".into());
    }
    let spp = samples_per_pixel.max(1) as usize;
    let bps_bytes = match bits_per_sample {
        8 => 1usize,
        16 => 2,
        32 => 4,
        64 => 8,
        other => return Err(format!("unsupported TIFF BitsPerSample={other}")),
    };

    let mut raw_pixels = Vec::with_capacity(width * height * spp * bps_bytes);
    for (&off, &cnt) in strip_offsets.iter().zip(strip_byte_counts.iter()) {
        let strip = bytes
            .get(off..off + cnt)
            .ok_or_else(|| "TIFF strip out of bounds".to_string())?;
        match compression {
            1 => raw_pixels.extend_from_slice(strip),
            8 | 32946 => {
                let dec = miniz_oxide::inflate::decompress_to_vec_zlib(strip)
                    .map_err(|e| format!("TIFF deflate inflate failed: {e:?}"))?;
                raw_pixels.extend_from_slice(&dec);
            }
            other => return Err(format!("unsupported TIFF compression={other}")),
        }
    }

    let n = width * height;
    let stride = spp * bps_bytes;
    if raw_pixels.len() < n * stride {
        return Err(format!(
            "GeoTIFF pixel data truncated: got {} bytes, expected {}",
            raw_pixels.len(),
            n * stride
        ));
    }

    let is_metric = sample_format == 3 || sample_format == 2;
    let mut samples = Vec::with_capacity(n);
    let mut valid_mask = Vec::with_capacity(n);
    let mut min_valid = f32::INFINITY;
    let mut nodata_repaired = 0usize;

    for i in 0..n {
        let p = &raw_pixels[i * stride..i * stride + bps_bytes];
        let val = match (sample_format, bits_per_sample) {
            (3, 32) => {
                let a = [p[0], p[1], p[2], p[3]];
                if le {
                    f32::from_le_bytes(a)
                } else {
                    f32::from_be_bytes(a)
                }
            }
            (3, 64) => {
                let a = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]];
                (if le {
                    f64::from_le_bytes(a)
                } else {
                    f64::from_be_bytes(a)
                }) as f32
            }
            (2, 16) => {
                let a = [p[0], p[1]];
                (if le {
                    i16::from_le_bytes(a)
                } else {
                    i16::from_be_bytes(a)
                }) as f32
            }
            (1, 16) => {
                let a = [p[0], p[1]];
                (if le {
                    u16::from_le_bytes(a)
                } else {
                    u16::from_be_bytes(a)
                }) as f32
                    / 65535.0
            }
            (1, 8) => p[0] as f32 / 255.0,
            _ => {
                return Err(format!(
                    "unsupported GeoTIFF sample format={sample_format} bits={bits_per_sample}"
                ));
            }
        };

        let is_nd = !val.is_finite()
            || gdal_nodata
                .map(|nd| {
                    let cmp = if sample_format == 1 && bits_per_sample == 16 && nd > 1.0 {
                        nd / 65535.0
                    } else if sample_format == 1 && bits_per_sample == 8 && nd > 1.0 {
                        nd / 255.0
                    } else {
                        nd
                    };
                    (val - cmp).abs() <= 1e-4 * cmp.abs().max(1.0)
                })
                .unwrap_or(false);
        if is_nd {
            samples.push(0.0);
            valid_mask.push(false);
            nodata_repaired += 1;
        } else {
            samples.push(val);
            valid_mask.push(true);
            if val < min_valid {
                min_valid = val;
            }
        }
    }

    if nodata_repaired > 0 {
        fill_nodata_holes(&mut samples, &mut valid_mask, width, height, min_valid);
    }

    Ok(DemGrid {
        width,
        height,
        samples,
        is_metric,
        cell_size_m,
        xll: None,
        yll: None,
        nodata_repaired,
    })
}

/// Parses a 16-bit raw heightmap buffer (`.r16`/`.raw`) into normalized `[0, 1]` samples.
pub fn parse_r16_bytes(
    bytes: &[u8],
    width: Option<usize>,
    height: Option<usize>,
    big_endian: bool,
) -> Result<DemGrid, String> {
    if bytes.len() < 8 || !bytes.len().is_multiple_of(2) {
        return Err(format!(
            "invalid .r16 byte length {} (must be even and >= 8)",
            bytes.len()
        ));
    }
    let count = bytes.len() / 2;
    let (w, h) = match (width, height) {
        (Some(w), Some(h)) => {
            if w * h != count {
                return Err(format!(
                    ".r16 size mismatch: {w}x{h}={} samples, file has {count}",
                    w * h
                ));
            }
            (w, h)
        }
        (Some(w), None) if w > 0 && count.is_multiple_of(w) => (w, count / w),
        (None, Some(h)) if h > 0 && count.is_multiple_of(h) => (count / h, h),
        (None, None) => {
            let side = (count as f64).sqrt().round() as usize;
            if side * side != count || side < 2 {
                return Err(format!(
                    "non-square .r16 ({count} samples): specify `src_w` and `src_h` explicitly"
                ));
            }
            (side, side)
        }
        _ => return Err("invalid .r16 dimensions".into()),
    };

    let mut samples = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(2) {
        let q = if big_endian {
            u16::from_be_bytes([chunk[0], chunk[1]])
        } else {
            u16::from_le_bytes([chunk[0], chunk[1]])
        };
        samples.push(q as f32 / 65535.0);
    }

    Ok(DemGrid {
        width: w,
        height: h,
        samples,
        is_metric: false,
        cell_size_m: None,
        xll: None,
        yll: None,
        nodata_repaired: 0,
    })
}

/// Detects DEM format and loads a real-world DEM file (`.png`, `.r16`/`.raw`, or `.asc`) from disk.
pub fn load_dem_file(path: &Path, cfg: &DemImportConfig) -> Result<DemGrid, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read DEM `{}`: {e}", path.display()))?;

    let fmt = if cfg.format != DemFormat::Auto {
        cfg.format
    } else if bytes.len() >= 8 && bytes[0..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
        DemFormat::Png
    } else if bytes.len() >= 4 && (&bytes[0..4] == b"II\x2a\x00" || &bytes[0..4] == b"MM\x00\x2a") {
        DemFormat::GeoTiff
    } else {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("png") => DemFormat::Png,
            Some("tif") | Some("tiff") => DemFormat::GeoTiff,
            Some("r16") | Some("raw") | Some("hgt") => DemFormat::Raw16,
            Some("asc") | Some("grd") | Some("txt") => DemFormat::EsriAscii,
            other => {
                return Err(format!(
                    "cannot infer DEM format from extension `{other:?}` (supported: .png, .tif, .r16, .asc)"
                ));
            }
        }
    };

    match fmt {
        DemFormat::Png => {
            let img = decode_png_heightmap(&bytes)?;
            Ok(DemGrid {
                width: img.width,
                height: img.height,
                samples: img.values,
                is_metric: false,
                cell_size_m: None,
                xll: None,
                yll: None,
                nodata_repaired: 0,
            })
        }
        DemFormat::Raw16 => parse_r16_bytes(&bytes, cfg.src_width, cfg.src_height, cfg.big_endian),
        DemFormat::EsriAscii => {
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| "ESRI ASCII `.asc` file is not valid UTF-8".to_string())?;
            parse_esri_ascii_grid(text)
        }
        DemFormat::GeoTiff => parse_geotiff_bytes(&bytes),
        DemFormat::Auto => unreachable!(),
    }
}

/// Bilinearly resamples a decoded [`DemGrid`] into `hf` with elevation scaling and blend mode.
#[inline(never)]
pub fn apply_dem_to_heightfield(hf: &mut HeightField, grid: &DemGrid, cfg: &DemImportConfig) {
    let sw = grid.width;
    let sh = grid.height;
    let tw = hf.width;
    let th = hf.height;
    let src = &grid.samples;

    // Determine linear mapping for source samples -> meters
    let (src_lo, src_span, dst_lo, dst_span) = if grid.is_metric {
        if let (Some(min_m), Some(max_m)) = (cfg.min_elevation_m, cfg.max_elevation_m) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &v in src {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            (lo, (hi - lo).max(1e-6), min_m, max_m - min_m)
        } else {
            // Preserve true real-world metric elevations
            (0.0, 1.0, 0.0, 1.0)
        }
    } else {
        let min_m = cfg.min_elevation_m.unwrap_or(0.0);
        let max_m = cfg.max_elevation_m.unwrap_or(hf.scale.max_elevation_m);
        (0.0, 1.0, min_m, max_m - min_m)
    };

    let z_scale = cfg.z_scale;
    let z_offset = cfg.z_offset_m;
    let blend = cfg.blend;

    par_for_each_row_mut(&mut hf.bedrock, tw, |y, row| {
        let v = if th > 1 {
            y as f32 / (th - 1) as f32
        } else {
            0.0
        };
        let fy = (v * (sh - 1) as f32).clamp(0.0, (sh - 1) as f32);
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;

        for (x, dst) in row.iter_mut().enumerate() {
            let u = if tw > 1 {
                x as f32 / (tw - 1) as f32
            } else {
                0.0
            };
            let fx = (u * (sw - 1) as f32).clamp(0.0, (sw - 1) as f32);
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;

            let s00 = src[y0 * sw + x0];
            let s10 = src[y0 * sw + x1];
            let s01 = src[y1 * sw + x0];
            let s11 = src[y1 * sw + x1];
            let interp = s00 * (1.0 - tx) * (1.0 - ty)
                + s10 * tx * (1.0 - ty)
                + s01 * (1.0 - tx) * ty
                + s11 * tx * ty;

            let mapped = (dst_lo + ((interp - src_lo) / src_span) * dst_span) * z_scale + z_offset;
            match blend {
                BlendMode::Replace => *dst = mapped,
                BlendMode::Add => *dst += mapped,
                BlendMode::Multiply => *dst *= mapped,
                BlendMode::Max => *dst = dst.max(mapped),
            }
        }
    });

    if blend == BlendMode::Replace {
        hf.sediment.fill(0.0);
    }
}

#[inline(never)]
fn read_dem_bytes(kind: &str, path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("failed to read {kind} `{}`: {e}", path.display()))
}

/// Loads a real-world DEM file (`.png`, `.r16`, `.asc`) and resamples it directly into `hf`.
pub fn import_dem_file(
    hf: &mut HeightField,
    path: &Path,
    cfg: &DemImportConfig,
) -> Result<(), String> {
    let grid = load_dem_file(path, cfg)?;
    apply_dem_to_heightfield(hf, &grid, cfg);
    Ok(())
}

/// Parses an in-memory ESRI ASCII Grid (`.asc`) string, optionally synchronizes `hf.scale.world_size_m`
/// from `cellsize`, and bilinearly resamples it into `hf`. Zero file I/O (WASM-compatible).
pub fn import_esri_asc_str(
    hf: &mut HeightField,
    asc_text: &str,
    cfg: &DemImportConfig,
    sync_world_scale: bool,
) -> Result<DemGrid, String> {
    let grid = parse_esri_ascii_grid(asc_text)?;
    if sync_world_scale && let Some(cs) = grid.cell_size_m {
        let span = cs * (grid.width.max(grid.height).saturating_sub(1)).max(1) as f32;
        if span.is_finite() && span >= 16.0 {
            hf.scale.world_size_m = span;
        }
    }
    apply_dem_to_heightfield(hf, &grid, cfg);
    Ok(grid)
}

/// Loads an ESRI ASCII Grid (`.asc`) DEM file from disk, repairs `NODATA_value` voids,
/// optionally synchronizes world scale from `cellsize`, and resamples directly into `hf`.
pub fn import_esri_asc_file(
    hf: &mut HeightField,
    path: &Path,
    cfg: &DemImportConfig,
    sync_world_scale: bool,
) -> Result<DemGrid, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read ESRI `.asc` `{}`: {e}", path.display()))?;
    import_esri_asc_str(hf, &text, cfg, sync_world_scale)
}

/// Decodes an in-memory 16-bit raw unsigned integer heightmap (`.r16` / `.raw`, Unreal / Unity /
/// Gaea / World Machine standard) and resamples it directly into `hf`. Zero file I/O (WASM-safe).
pub fn import_r16_bytes(
    hf: &mut HeightField,
    bytes: &[u8],
    cfg: &DemImportConfig,
) -> Result<DemGrid, String> {
    let grid = parse_r16_bytes(bytes, cfg.src_width, cfg.src_height, cfg.big_endian)?;
    apply_dem_to_heightfield(hf, &grid, cfg);
    Ok(grid)
}

/// Loads a 16-bit raw `.r16` / `.raw` heightmap file from disk and resamples it into `hf`.
pub fn import_r16_file(
    hf: &mut HeightField,
    path: &Path,
    cfg: &DemImportConfig,
) -> Result<DemGrid, String> {
    let bytes = read_dem_bytes("`.r16`", path)?;
    import_r16_bytes(hf, &bytes, cfg)
}

/// Decodes an in-memory 8-bit or 16-bit grayscale PNG heightmap and resamples it into `hf`.
/// Zero file I/O (WASM-safe).
pub fn import_png_bytes(
    hf: &mut HeightField,
    bytes: &[u8],
    cfg: &DemImportConfig,
) -> Result<DemGrid, String> {
    let img = decode_png_heightmap(bytes)?;
    let grid = DemGrid {
        width: img.width,
        height: img.height,
        samples: img.values,
        is_metric: false,
        cell_size_m: None,
        xll: None,
        yll: None,
        nodata_repaired: 0,
    };
    apply_dem_to_heightfield(hf, &grid, cfg);
    Ok(grid)
}

/// Loads an 8-bit or 16-bit grayscale PNG heightmap file from disk and resamples it into `hf`.
pub fn import_png_file(
    hf: &mut HeightField,
    path: &Path,
    cfg: &DemImportConfig,
) -> Result<DemGrid, String> {
    let bytes = read_dem_bytes("PNG", path)?;
    import_png_bytes(hf, &bytes, cfg)
}

/// Decodes an in-memory Baseline GeoTIFF (`Float32` / `Float64` / `UInt16` / `Int16` / `UInt8`,
/// Little-Endian `II` or Big-Endian `MM`), repairs `GDAL_NODATA` holes, optionally restores
/// `hf.scale.world_size_m` from `ModelPixelScaleTag (33550)`, and resamples into `hf`.
/// Zero file I/O (WASM-safe).
pub fn import_geotiff_bytes(
    hf: &mut HeightField,
    bytes: &[u8],
    cfg: &DemImportConfig,
    sync_world_scale: bool,
) -> Result<DemGrid, String> {
    let grid = parse_geotiff_bytes(bytes)?;
    if sync_world_scale && let Some(cs) = grid.cell_size_m {
        let span = cs * (grid.width.max(grid.height).saturating_sub(1)).max(1) as f32;
        if span.is_finite() && span >= 16.0 {
            hf.scale.world_size_m = span;
        }
    }
    apply_dem_to_heightfield(hf, &grid, cfg);
    Ok(grid)
}

/// Loads a Baseline GeoTIFF (`.tif` / `.tiff`) file from disk, repairs `GDAL_NODATA` holes,
/// optionally restores physical scale from `ModelPixelScaleTag (33550)`, and resamples into `hf`.
pub fn import_geotiff_file(
    hf: &mut HeightField,
    path: &Path,
    cfg: &DemImportConfig,
    sync_world_scale: bool,
) -> Result<DemGrid, String> {
    let bytes = read_dem_bytes("GeoTIFF", path)?;
    import_geotiff_bytes(hf, &bytes, cfg, sync_world_scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::io::raster::{write_heightmap_png_with_range, write_r16_with_range};

    #[test]
    fn dem_png16_and_r16_roundtrip_and_bilinear_resample() {
        let mut src_hf = HeightField::new(32, 32, WorldScale::default());
        for y in 0..32 {
            for x in 0..32 {
                let u = x as f32 / 31.0;
                let v = y as f32 / 31.0;
                let i = src_hf.idx(x, y);
                src_hf.bedrock[i] = 100.0 + u * 1200.0 + v * 600.0;
            }
        }

        let dir = std::env::temp_dir().join("strath_dem_import_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p_png = dir.join("dem16.png");
        let p_r16 = dir.join("dem16.r16");
        write_heightmap_png_with_range(&p_png, &src_hf, 100.0, 1900.0).unwrap();
        write_r16_with_range(&p_r16, &src_hf, 100.0, 1900.0).unwrap();

        let cfg = DemImportConfig {
            min_elevation_m: Some(100.0),
            max_elevation_m: Some(1900.0),
            ..DemImportConfig::default()
        };

        // Resample 32x32 -> 64x64 from PNG16 and verify exact linear plane reconstruction
        let mut dst_png = HeightField::new(64, 64, WorldScale::default());
        import_dem_file(&mut dst_png, &p_png, &cfg).unwrap();
        assert_eq!(dst_png.count_non_finite(), 0);

        let mut dst_r16 = HeightField::new(64, 64, WorldScale::default());
        import_dem_file(&mut dst_r16, &p_r16, &cfg).unwrap();
        assert_eq!(dst_r16.count_non_finite(), 0);

        for y in 0..64 {
            for x in 0..64 {
                let u = x as f32 / 63.0;
                let v = y as f32 / 63.0;
                let expected = 100.0 + u * 1200.0 + v * 600.0;
                assert!(
                    (dst_png.elevation(x, y) - expected).abs() < 0.15,
                    "PNG16 resample mismatch at ({x},{y})"
                );
                assert!(
                    (dst_r16.elevation(x, y) - expected).abs() < 0.15,
                    "R16 resample mismatch at ({x},{y})"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn esri_ascii_grid_imports_metric_elevations_and_repairs_nodata() {
        let asc = "\
ncols         4
nrows         4
xllcorner     500000.0
yllcorner     4500000.0
cellsize      30.0
NODATA_value  -9999
100.0 200.0 300.0 400.0
150.0 -9999 350.0 450.0
200.0 300.0 400.0 500.0
250.0 350.0 450.0 550.0
";
        let grid = parse_esri_ascii_grid(asc).unwrap();
        assert_eq!(grid.width, 4);
        assert_eq!(grid.height, 4);
        assert!(grid.is_metric);
        assert_eq!(grid.cell_size_m, Some(30.0));
        // NODATA at (1,1) surrounded by 200, 150, 350, 300 -> exact mean 250.0!
        assert!((grid.samples[5] - 250.0).abs() < 1e-4, "got {}", grid.samples[5]);

        let mut hf = HeightField::new(16, 16, WorldScale::default());
        apply_dem_to_heightfield(&mut hf, &grid, &DemImportConfig::default());
        assert_eq!(hf.count_non_finite(), 0);
        let (lo, hi) = hf.elevation_range();
        assert!((lo - 100.0).abs() < 1e-3 && (hi - 550.0).abs() < 1e-3);
    }

    #[test]
    fn geotiff_f32_roundtrips_metric_elevations_and_pixel_scale() {
        use crate::io::raster::write_geotiff;

        let mut src_hf = HeightField::new(32, 32, WorldScale::default());
        for y in 0..32 {
            for x in 0..32 {
                let i = src_hf.idx(x, y);
                src_hf.bedrock[i] = -50.0 + x as f32 * 25.5 + y as f32 * 40.25;
            }
        }
        let dir = std::env::temp_dir().join("strath_geotiff_roundtrip_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p_tif = dir.join("dem.tif");
        write_geotiff(&p_tif, &src_hf).unwrap();

        let grid = load_dem_file(&p_tif, &DemImportConfig::default()).unwrap();
        assert_eq!(grid.width, 32);
        assert_eq!(grid.height, 32);
        assert!(grid.is_metric);
        assert!((grid.cell_size_m.unwrap() - src_hf.cell_size_m()).abs() < 1e-3);

        let mut dst_hf = HeightField::new(32, 32, WorldScale::default());
        import_dem_file(&mut dst_hf, &p_tif, &DemImportConfig::default()).unwrap();
        for (&a, &b) in src_hf.bedrock.iter().zip(dst_hf.bedrock.iter()) {
            assert!((a - b).abs() < 1e-5, "GeoTIFF f32 mismatch: {a} vs {b}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn esri_asc_roundtrip_via_write_and_import_asc_preserves_elevations_and_repairs_nodata() {
        use crate::io::raster::write_esri_asc;

        let mut src_hf = HeightField::new(
            33,
            33,
            WorldScale {
                world_size_m: 960.0, // cell_m = 30.0m
                max_elevation_m: 1500.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..33 {
            for x in 0..33 {
                let i = src_hf.idx(x, y);
                src_hf.bedrock[i] = 120.5 + (x as f32) * 18.25 + (y as f32) * 11.75;
            }
        }
        let dir = std::env::temp_dir().join("strath_asc_closed_loop_v359");
        std::fs::create_dir_all(&dir).unwrap();
        let p_asc = dir.join("terrain.asc");
        write_esri_asc(&p_asc, &src_hf).unwrap();

        let mut dst_hf = HeightField::new(33, 33, WorldScale::default());
        let grid = import_esri_asc_file(&mut dst_hf, &p_asc, &DemImportConfig::default(), true)
            .expect("import_esri_asc_file must succeed");
        assert_eq!(grid.width, 33);
        assert_eq!(grid.height, 33);
        assert_eq!(grid.nodata_repaired, 0);
        assert!((dst_hf.scale.world_size_m - 960.0).abs() < 1e-3);
        for (&a, &b) in src_hf.bedrock.iter().zip(dst_hf.bedrock.iter()) {
            assert!((a - b).abs() < 1e-3, "ASC roundtrip mismatch: {a} vs {b}");
        }

        // Verify xllcenter/yllcenter, NODATA void repair, and malformed-header zero-panic errors
        let asc_void = "\
ncols 5
nrows 5
xllcenter 100.0
yllcenter 200.0
cellsize 25.0
NODATA_value -9999
100 100 100 100 100
100 -9999 -9999 100 100
100 -9999 -9999 100 100
100 100 100 100 100
100 100 100 100 100
";
        let mut void_hf = HeightField::new(16, 16, WorldScale::default());
        let vgrid = import_esri_asc_str(&mut void_hf, asc_void, &DemImportConfig::default(), true)
            .unwrap();
        assert_eq!(vgrid.nodata_repaired, 4);
        assert_eq!(vgrid.xll, Some(100.0));
        assert_eq!(vgrid.yll, Some(200.0));
        assert!((void_hf.scale.world_size_m - 100.0).abs() < 1e-3);
        assert_eq!(void_hf.count_non_finite(), 0);
        for &z in &void_hf.bedrock {
            assert!((z - 100.0).abs() < 1e-3, "repaired void must stay at 100m, got {z}");
        }

        assert!(parse_esri_ascii_grid("ncols 4\nnrows 4\ncellsize -5\n").is_err());
        assert!(parse_esri_ascii_grid("ncols 4\nnrows 4\n1 2 3").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn r16_and_png16_dedicated_importers_roundtrip_within_5cm_and_reject_corrupt_inputs() {
        let mut src_hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 2048.0,
                max_elevation_m: 1000.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..64 {
            for x in 0..64 {
                let u = x as f32 / 63.0;
                let v = y as f32 / 63.0;
                let i = src_hf.idx(x, y);
                src_hf.bedrock[i] = 1000.0 * (0.5 * u + 0.35 * v + 0.15 * (u * 6.0).sin().abs());
            }
        }
        let dir = std::env::temp_dir().join("strath_r16_png16_v3511");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p_r16 = dir.join("world.r16");
        let p_png = dir.join("world16.png");
        write_r16_with_range(&p_r16, &src_hf, 0.0, 1000.0).unwrap();
        write_heightmap_png_with_range(&p_png, &src_hf, 0.0, 1000.0).unwrap();

        let cfg = DemImportConfig {
            min_elevation_m: Some(0.0),
            max_elevation_m: Some(1000.0),
            ..DemImportConfig::default()
        };
        let mut dst_r16 = HeightField::new(64, 64, src_hf.scale);
        let gr = import_r16_file(&mut dst_r16, &p_r16, &cfg).unwrap();
        assert_eq!((gr.width, gr.height), (64, 64));

        let mut dst_png = HeightField::new(64, 64, src_hf.scale);
        let gp = import_png_file(&mut dst_png, &p_png, &cfg).unwrap();
        assert_eq!((gp.width, gp.height), (64, 64));

        let mut max_err_r16 = 0.0f32;
        let mut max_err_png = 0.0f32;
        for ((&sb, &rb), &pb) in src_hf
            .bedrock
            .iter()
            .zip(&dst_r16.bedrock)
            .zip(&dst_png.bedrock)
        {
            max_err_r16 = max_err_r16.max((sb - rb).abs());
            max_err_png = max_err_png.max((sb - pb).abs());
        }
        assert!(
            max_err_r16 < 0.05,
            "1000m .r16 roundtrip max error {max_err_r16:.5}m exceeds 0.05m"
        );
        assert!(
            max_err_png < 0.05,
            "1000m PNG16 roundtrip max error {max_err_png:.5}m exceeds 0.05m"
        );

        // Big-endian explicit non-square buffer test
        let be_bytes: Vec<u8> = [0u16, 32768u16, 65535u16, 16384u16, 49152u16, 65535u16]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        let be_cfg = DemImportConfig {
            src_width: Some(3),
            src_height: Some(2),
            big_endian: true,
            min_elevation_m: Some(0.0),
            max_elevation_m: Some(1000.0),
            ..DemImportConfig::default()
        };
        let mut dst_be = HeightField::new(16, 16, src_hf.scale);
        let gbe = import_r16_bytes(&mut dst_be, &be_bytes, &be_cfg).unwrap();
        assert_eq!((gbe.width, gbe.height), (3, 2));

        // Corrupt / truncated / odd-length files return clean Err without panicking
        assert!(import_r16_bytes(&mut dst_be, &[1, 2, 3], &cfg).is_err());
        assert!(import_r16_bytes(&mut dst_be, &[0u8; 20], &cfg).is_err()); // 10 samples not square
        assert!(import_png_bytes(&mut dst_be, b"NOT_A_PNG_FILE", &cfg).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn geotiff_f32_and_be_u16_import_closed_loop_within_1e4_syncs_scale_and_repairs_nodata() {
        use crate::io::raster::write_geotiff;

        // 1. Float32 GeoTIFF roundtrip via write_geotiff -> import_geotiff_file with sync_scale=true
        let scale = WorldScale {
            world_size_m: 1890.0, // 64x64 => cell_m = 30.0m exact
            max_elevation_m: 1500.0,
            sea_level_m: 0.0,
            tileable: false,
        };
        let mut src = HeightField::new(64, 64, scale);
        for y in 0..64 {
            for x in 0..64 {
                let u = x as f32 / 63.0;
                let v = y as f32 / 63.0;
                let i = src.idx(x, y);
                src.bedrock[i] = -25.5 + 840.25 * u + 412.75 * v + 60.0 * (u * 5.0).sin() * (v * 4.0).cos();
            }
        }
        let dir = std::env::temp_dir().join("strath_geotiff_v3523_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tif_path = dir.join("world_f32.tif");
        write_geotiff(&tif_path, &src).unwrap();

        let mut dst = HeightField::new(64, 64, WorldScale::default());
        let grid = import_geotiff_file(&mut dst, &tif_path, &DemImportConfig::default(), true).unwrap();
        assert_eq!((grid.width, grid.height), (64, 64));
        assert!(grid.is_metric);
        assert!(
            (dst.scale.world_size_m - 1890.0).abs() < 1e-3,
            "sync_scale must restore 1890.0m world size, got {}",
            dst.scale.world_size_m
        );
        let mut max_err = 0.0f32;
        for (&sb, &db) in src.bedrock.iter().zip(&dst.bedrock) {
            max_err = max_err.max((sb - db).abs());
        }
        assert!(
            max_err < 1e-4,
            "Float32 GeoTIFF roundtrip max error {max_err:.6}m exceeds 1e-4m"
        );

        // 2. Synthesize a Big-Endian (`MM`) UInt16 GeoTIFF with GDAL_NODATA (65535) & ModelPixelScaleTag (25m)
        let w = 4usize;
        let h = 4usize;
        let mut be = Vec::new();
        be.extend_from_slice(b"MM");
        be.extend_from_slice(&42u16.to_be_bytes());
        be.extend_from_slice(&8u32.to_be_bytes()); // IFD at offset 8
        let entries: u16 = 9;
        be.extend_from_slice(&entries.to_be_bytes());
        let extra_off = 8 + 2 + (entries as usize) * 12 + 4; // 122
        let scale_off = extra_off as u32; // 24 bytes (3 f64)
        let nodata_str = b"65535\0"; // 6 bytes
        let nodata_off = scale_off + 24;
        let pixel_off = nodata_off + nodata_str.len() as u32;
        let push_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
            buf.extend_from_slice(&tag.to_be_bytes());
            buf.extend_from_slice(&ty.to_be_bytes());
            buf.extend_from_slice(&count.to_be_bytes());
            if ty == 3 && count == 1 {
                buf.extend_from_slice(&(val as u16).to_be_bytes());
                buf.extend_from_slice(&0u16.to_be_bytes());
            } else {
                buf.extend_from_slice(&val.to_be_bytes());
            }
        };
        push_entry(&mut be, 256, 4, 1, w as u32);
        push_entry(&mut be, 257, 4, 1, h as u32);
        push_entry(&mut be, 258, 3, 1, 16);
        push_entry(&mut be, 259, 3, 1, 1);
        push_entry(&mut be, 273, 4, 1, pixel_off);
        push_entry(&mut be, 277, 3, 1, 1);
        push_entry(&mut be, 279, 4, 1, (w * h * 2) as u32);
        push_entry(&mut be, 33550, 12, 3, scale_off);
        push_entry(&mut be, 42113, 2, nodata_str.len() as u32, nodata_off);
        be.extend_from_slice(&0u32.to_be_bytes()); // next IFD
        for v in [25.0f64, 25.0, 0.0] {
            be.extend_from_slice(&v.to_be_bytes());
        }
        be.extend_from_slice(nodata_str);
        for y in 0..h {
            for x in 0..w {
                let q: u16 = if x == 1 && y == 1 { 65535 } else { 32768 };
                be.extend_from_slice(&q.to_be_bytes());
            }
        }
        let mut dst_be = HeightField::new(8, 8, WorldScale::default());
        let cfg_u16 = DemImportConfig {
            min_elevation_m: Some(0.0),
            max_elevation_m: Some(1000.0),
            ..DemImportConfig::default()
        };
        let gbe = import_geotiff_bytes(&mut dst_be, &be, &cfg_u16, true).unwrap();
        assert_eq!(gbe.nodata_repaired, 1);
        assert!((dst_be.scale.world_size_m - 75.0).abs() < 1e-3);
        assert_eq!(dst_be.count_non_finite(), 0);
        for &z in &dst_be.bedrock {
            assert!((z - 500.0).abs() < 0.05, "repaired UInt16 void must stay ~500m, got {z}");
        }

        // 3. Corrupt / truncated / non-TIFF inputs return clean Err with zero panics
        assert!(import_geotiff_bytes(&mut dst_be, b"NOT_A_TIFF", &cfg_u16, false).is_err());
        assert!(import_geotiff_bytes(&mut dst_be, b"II\x2a\x00\x08\x00\x00\x00\x00\x00", &cfg_u16, false).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
