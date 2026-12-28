//! Pure-Rust lossless 16-bit grayscale, 8-bit RGB, and 8-bit RGBA PNG encoder using `miniz_oxide`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn write_chunk<W: Write>(w: &mut W, chunk_type: &[u8; 4], payload: &[u8]) -> io::Result<()> {
    w.write_all(&(payload.len() as u32).to_be_bytes())?;
    w.write_all(chunk_type)?;
    w.write_all(payload)?;
    let mut crc_buf = Vec::with_capacity(4 + payload.len());
    crc_buf.extend_from_slice(chunk_type);
    crc_buf.extend_from_slice(payload);
    w.write_all(&crc32(&crc_buf).to_be_bytes())?;
    Ok(())
}

fn encode_png_bytes(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    raw_scanlines: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw_scanlines.len() / 2 + 128);
    out.extend_from_slice(&PNG_SIG);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    ihdr[10] = 0; // compression: deflate
    ihdr[11] = 0; // filter: adaptive
    ihdr[12] = 0; // interlace: none
    let _ = write_chunk(&mut out, b"IHDR", &ihdr);

    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(raw_scanlines, 6);
    let _ = write_chunk(&mut out, b"IDAT", &compressed);
    let _ = write_chunk(&mut out, b"IEND", &[]);
    out
}

/// Encodes an 8-bit grayscale PNG (`color_type = 0`, `bit_depth = 8`).
pub fn encode_gray8_png(width: usize, height: usize, samples: &[u8]) -> Vec<u8> {
    assert_eq!(samples.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width));
    let mut prev_row = vec![0u8; width];
    for y in 0..height {
        let row = &samples[y * width..(y + 1) * width];
        raw.push(2); // Filter Up
        for (&cur, &prev) in row.iter().zip(prev_row.iter()) {
            raw.push(cur.wrapping_sub(prev));
        }
        prev_row.copy_from_slice(row);
    }
    encode_png_bytes(width as u32, height as u32, 8, 0, &raw)
}

/// Writes an 8-bit grayscale PNG to `path`.
pub fn write_gray8_png(path: &Path, width: usize, height: usize, samples: &[u8]) -> io::Result<()> {
    let bytes = encode_gray8_png(width, height, samples);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Encodes a 16-bit big-endian grayscale PNG (`color_type = 0`, `bit_depth = 16`).
pub fn encode_gray16_png(width: usize, height: usize, samples: &[u16]) -> Vec<u8> {
    assert_eq!(samples.len(), width * height);
    let stride = width * 2;
    let mut raw = Vec::with_capacity(height * (1 + stride));
    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];
    for y in 0..height {
        for x in 0..width {
            let be = samples[y * width + x].to_be_bytes();
            cur_row[x * 2] = be[0];
            cur_row[x * 2 + 1] = be[1];
        }
        // Filter type 2 (Up) works exceptionally well on smooth 16-bit heightfields
        raw.push(2);
        for (&cur, &prev) in cur_row.iter().zip(prev_row.iter()) {
            raw.push(cur.wrapping_sub(prev));
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }
    encode_png_bytes(width as u32, height as u32, 16, 0, &raw)
}

/// Writes a 16-bit grayscale heightmap PNG directly from floating-point elevations.
pub fn write_heightmap_png16(
    path: &Path,
    width: usize,
    height: usize,
    elevations: &[f32],
    min_h: f32,
    max_h: f32,
) -> io::Result<()> {
    let span = (max_h - min_h).max(1e-6);
    let samples: Vec<u16> = elevations
        .iter()
        .map(|&h| {
            let t = ((h - min_h) / span).clamp(0.0, 1.0);
            (t * 65535.0).round() as u16
        })
        .collect();
    let bytes = encode_gray16_png(width, height, &samples);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Encodes an 8-bit RGB PNG (`color_type = 2`, `bit_depth = 8`).
pub fn encode_rgb8_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    let stride = width * 3;
    let mut raw = Vec::with_capacity(height * (1 + stride));
    for y in 0..height {
        let row = &rgb[y * stride..(y + 1) * stride];
        // Filter type 1 (Sub) for 3-byte RGB pixels
        raw.push(1);
        for i in 0..stride {
            let left = if i >= 3 { row[i - 3] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }
    encode_png_bytes(width as u32, height as u32, 8, 2, &raw)
}

/// Writes an 8-bit RGB PNG to `path`.
pub fn write_rgb8_png(path: &Path, width: usize, height: usize, rgb: &[u8]) -> io::Result<()> {
    let bytes = encode_rgb8_png(width, height, rgb);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Encodes an 8-bit RGBA PNG (`color_type = 6`, `bit_depth = 8`).
pub fn encode_rgba8_png(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(rgba.len(), width * height * 4);
    let stride = width * 4;
    let mut raw = Vec::with_capacity(height * (1 + stride));
    for y in 0..height {
        let row = &rgba[y * stride..(y + 1) * stride];
        raw.push(1);
        for i in 0..stride {
            let left = if i >= 4 { row[i - 4] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }
    encode_png_bytes(width as u32, height as u32, 8, 6, &raw)
}

/// Writes an 8-bit RGBA PNG to `path`.
pub fn write_rgba8_png(path: &Path, width: usize, height: usize, rgba: &[u8]) -> io::Result<()> {
    let bytes = encode_rgba8_png(width, height, rgba);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)
}

/// Decoded heightmap image normalized to `[0.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct DecodedGrayImage {
    pub width: usize,
    pub height: usize,
    /// Row-major normalized elevation samples in `[0.0, 1.0]`.
    pub values: Vec<f32>,
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Decodes a standard non-interlaced PNG into normalized `[0.0, 1.0]` height values.
/// Native lossless support for 16-bit grayscale (`color_type=0, bit_depth=16`), plus fallback
/// support for 8-bit grayscale, 8/16-bit RGB, and 8/16-bit RGBA PNGs.
pub fn decode_png_heightmap(bytes: &[u8]) -> Result<DecodedGrayImage, String> {
    if bytes.len() < 33 || bytes[0..8] != PNG_SIG {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut saw_ihdr = false;
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflow".to_string())?;
        if data_end + 4 > bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let payload = &bytes[data_start..data_end];
        pos = data_end + 4; // skip 4-byte CRC

        match ctype {
            b"IHDR" => {
                if payload.len() != 13 {
                    return Err("invalid PNG IHDR length".into());
                }
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                bit_depth = payload[8];
                color_type = payload[9];
                let compression = payload[10];
                let filter = payload[11];
                let interlace = payload[12];
                if width == 0 || height == 0 || width > 16384 || height > 16384 {
                    return Err(format!("unsupported PNG dimensions {width}x{height}"));
                }
                if compression != 0 || filter != 0 {
                    return Err("unsupported PNG compression or filter method".into());
                }
                if interlace != 0 {
                    return Err("interlaced PNG heightmaps are not supported".into());
                }
                saw_ihdr = true;
            }
            b"IDAT" => {
                idat.extend_from_slice(payload);
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if !saw_ihdr || idat.is_empty() {
        return Err("missing IHDR or IDAT chunk in PNG".into());
    }

    let channels: usize = match color_type {
        0 => 1, // Grayscale
        2 => 3, // RGB
        4 => 2, // Grayscale + Alpha
        6 => 4, // RGBA
        _ => return Err(format!("unsupported PNG color_type={color_type} for heightmap")),
    };
    let bytes_per_sample: usize = match bit_depth {
        8 => 1,
        16 => 2,
        _ => return Err(format!("unsupported PNG bit_depth={bit_depth} (expected 8 or 16)")),
    };
    let bpp = channels * bytes_per_sample;
    let stride = width * bpp;

    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&idat)
        .map_err(|e| format!("PNG zlib inflate failed: {e:?}"))?;
    let expected = height * (1 + stride);
    if raw.len() < expected {
        return Err(format!(
            "decompressed PNG payload too short: got {} bytes, expected {}",
            raw.len(),
            expected
        ));
    }

    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut values = Vec::with_capacity(width * height);

    for y in 0..height {
        let row_off = y * (1 + stride);
        let filter_type = raw[row_off];
        let src = &raw[row_off + 1..row_off + 1 + stride];

        for i in 0..stride {
            let x = src[i];
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match filter_type {
                0 => x,
                1 => x.wrapping_add(a),
                2 => x.wrapping_add(b),
                3 => x.wrapping_add((((a as u16) + (b as u16)) >> 1) as u8),
                4 => x.wrapping_add(paeth_predictor(a, b, c)),
                other => return Err(format!("unknown PNG scanline filter type {other}")),
            };
        }

        for px in 0..width {
            let off = px * bpp;
            let norm = match (color_type, bit_depth) {
                (0 | 4, 16) => {
                    u16::from_be_bytes([cur[off], cur[off + 1]]) as f32 / 65535.0
                }
                (0 | 4, 8) => cur[off] as f32 / 255.0,
                (2 | 6, 16) => {
                    let r = u16::from_be_bytes([cur[off], cur[off + 1]]) as f32 / 65535.0;
                    let g = u16::from_be_bytes([cur[off + 2], cur[off + 3]]) as f32 / 65535.0;
                    let b = u16::from_be_bytes([cur[off + 4], cur[off + 5]]) as f32 / 65535.0;
                    0.2126 * r + 0.7152 * g + 0.0722 * b
                }
                (2 | 6, 8) => {
                    let r = cur[off] as f32 / 255.0;
                    let g = cur[off + 1] as f32 / 255.0;
                    let b = cur[off + 2] as f32 / 255.0;
                    0.2126 * r + 0.7152 * g + 0.0722 * b
                }
                _ => unreachable!(),
            };
            values.push(norm);
        }

        std::mem::swap(&mut prev, &mut cur);
    }

    Ok(DecodedGrayImage {
        width,
        height,
        values,
    })
}

/// Reads a PNG heightmap file from disk and decodes normalized `[0.0, 1.0]` samples.
pub fn read_heightmap_png(path: &Path) -> Result<DecodedGrayImage, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read PNG `{}`: {e}", path.display()))?;
    decode_png_heightmap(&bytes)
}

/// Decodes a standard 8-bit RGBA PNG (`color_type = 6, bit_depth = 8`) into `(width, height, rgba_bytes)`.
pub fn decode_rgba8_png(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 33 || bytes[0..8] != PNG_SIG {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut saw_ihdr = false;
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflow".to_string())?;
        if data_end + 4 > bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let payload = &bytes[data_start..data_end];
        pos = data_end + 4;

        match ctype {
            b"IHDR" => {
                if payload.len() != 13 {
                    return Err("invalid PNG IHDR length".into());
                }
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                if payload[8] != 8 || payload[9] != 6 || payload[10] != 0 || payload[11] != 0 || payload[12] != 0 {
                    return Err("expected non-interlaced 8-bit RGBA PNG".into());
                }
                saw_ihdr = true;
            }
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
    }
    if !saw_ihdr || width == 0 || height == 0 {
        return Err("PNG missing valid IHDR".into());
    }

    let inflated = miniz_oxide::inflate::decompress_to_vec_zlib(&idat)
        .map_err(|e| format!("PNG zlib inflate failed: {e:?}"))?;
    let bpp = 4usize;
    let row_bytes = width * bpp;
    let expected = height * (1 + row_bytes);
    if inflated.len() < expected {
        return Err("PNG IDAT truncated".into());
    }

    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];
    let mut out = Vec::with_capacity(height * row_bytes);
    for y in 0..height {
        let base = y * (1 + row_bytes);
        let filter = inflated[base];
        let src = &inflated[base + 1..base + 1 + row_bytes];
        match filter {
            0 => cur.copy_from_slice(src),
            1 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { cur[i - bpp] } else { 0 };
                    cur[i] = src[i].wrapping_add(left);
                }
            }
            2 => {
                for i in 0..row_bytes {
                    cur[i] = src[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { cur[i - bpp] as u16 } else { 0 };
                    let up = prev[i] as u16;
                    cur[i] = src[i].wrapping_add(((left + up) / 2) as u8);
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { cur[i - bpp] } else { 0 };
                    let up = prev[i];
                    let ul = if i >= bpp { prev[i - bpp] } else { 0 };
                    cur[i] = src[i].wrapping_add(paeth_predictor(left, up, ul));
                }
            }
            other => return Err(format!("unsupported PNG filter type {other}")),
        }
        out.extend_from_slice(&cur);
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok((width, height, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray16_png_has_valid_header_and_no_quantization_banding() {
        let w = 256;
        let h = 16;
        let mut ramp = Vec::with_capacity(w * h);
        for _ in 0..h {
            for x in 0..w {
                ramp.push((x as u16) * 256 + (x as u16));
            }
        }
        let png = encode_gray16_png(w, h, &ramp);
        assert_eq!(&png[0..8], &PNG_SIG);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(png[24], 16); // bit depth = 16
        assert_eq!(png[25], 0);  // grayscale
        // Decompress IDAT and verify lossless round-trip of first row
        let idat_len = u32::from_be_bytes([png[33], png[34], png[35], png[36]]) as usize;
        assert_eq!(&png[37..41], b"IDAT");
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&png[41..41 + idat_len]).unwrap();
        assert_eq!(raw.len(), h * (1 + w * 2));
        // Row 0 has prev_row = 0, so Filter Up directly equals raw BE bytes
        for (x, &expected) in ramp.iter().take(w).enumerate() {
            let hi = raw[1 + x * 2];
            let lo = raw[1 + x * 2 + 1];
            let v = u16::from_be_bytes([hi, lo]);
            assert_eq!(v, expected);
        }

        // Full decoder roundtrip must match every 16-bit sample accurately
        let dec = decode_png_heightmap(&png).unwrap();
        assert_eq!(dec.width, w);
        assert_eq!(dec.height, h);
        for (&got, &orig) in dec.values.iter().zip(ramp.iter()) {
            let err = (got * 65535.0 - orig as f32).abs();
            assert!(err < 1e-3, "16-bit PNG decode mismatch: got={got} orig={orig}");
        }
    }
}
