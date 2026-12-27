//! Pure-Rust Real-World GIS DEM Importer with automatic bilinear resampling & elevation scaling.
//!
//! Supported formats:
//! - 16-bit (and 8-bit fallback) grayscale PNG heightmaps (`.png`)
//! - 16-bit RAW heightmaps (`.r16`, `.raw`, little-endian UE5/Unity standard or big-endian)
//! - ESRI ASCII Grid GIS DEM files (`.asc`) with metric elevations and `NODATA_value` hole repair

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
}

/// Parses an ESRI ASCII Grid (`.asc`) GIS DEM file, repairing any `NODATA_value` cells via
/// neighbor interpolation so imported satellite topography is guaranteed finite and spike-free.
pub fn parse_esri_ascii_grid(text: &str) -> Result<DemGrid, String> {
    let mut ncols: Option<usize> = None;
    let mut nrows: Option<usize> = None;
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
            "xllcorner" | "xllcenter" | "yllcorner" | "yllcenter" => {
                tokens.next();
                let _ = tokens.next();
            }
            "cellsize" => {
                tokens.next();
                let v = tokens
                    .next()
                    .ok_or_else(|| "missing value after `cellsize`".to_string())?;
                cellsize = Some(
                    v.parse::<f32>()
                        .map_err(|e| format!("invalid `cellsize` `{v}`: {e}"))?,
                );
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
    let mut any_invalid = false;

    for tok in tokens.take(n) {
        let v = tok
            .parse::<f32>()
            .map_err(|e| format!("invalid elevation value `{tok}` in `.asc`: {e}"))?;
        let is_nodata = !v.is_finite() || (v - nodata).abs() <= 1e-4 * nodata.abs().max(1.0);
        if is_nodata {
            samples.push(0.0);
            valid_mask.push(false);
            any_invalid = true;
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
    if any_invalid {
        let fallback = if min_valid.is_finite() { min_valid } else { 0.0 };
        let mut next_samples = samples.clone();
        let mut next_valid = valid_mask.clone();
        for _pass in 0..32 {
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

    Ok(DemGrid {
        width: w,
        height: h,
        samples,
        is_metric: true,
        cell_size_m: cellsize,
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
    } else {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("png") => DemFormat::Png,
            Some("r16") | Some("raw") | Some("hgt") => DemFormat::Raw16,
            Some("asc") | Some("grd") | Some("txt") => DemFormat::EsriAscii,
            other => {
                return Err(format!(
                    "cannot infer DEM format from extension `{other:?}` (supported: .png, .r16, .asc)"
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
            })
        }
        DemFormat::Raw16 => parse_r16_bytes(&bytes, cfg.src_width, cfg.src_height, cfg.big_endian),
        DemFormat::EsriAscii => {
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| "ESRI ASCII `.asc` file is not valid UTF-8".to_string())?;
            parse_esri_ascii_grid(text)
        }
        DemFormat::Auto => unreachable!(),
    }
}

/// Bilinearly resamples a decoded [`DemGrid`] into `hf` with elevation scaling and blend mode.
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
}
