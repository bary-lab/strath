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
        for i in 0..stride {
            raw.push(cur_row[i].wrapping_sub(prev_row[i]));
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
        for x in 0..w {
            let hi = raw[1 + x * 2];
            let lo = raw[1 + x * 2 + 1];
            let v = u16::from_be_bytes([hi, lo]);
            assert_eq!(v, ramp[x]);
        }
    }
}
