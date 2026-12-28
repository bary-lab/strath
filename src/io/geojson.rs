//! Zero-dependency Real-World Vector GeoJSON River, Road & Plateau Network Importer.
//!
//! Uses `strath`'s built-in RFC 8259 JSON parser (`crate::json`) to ingest standard GeoJSON
//! `FeatureCollection`, `Feature`, `LineString`, `MultiLineString`, `Polygon`, and `MultiPolygon`
//! geometries, automatically projecting normalized UV `[0..1]`, metric `[0..world_size_m]`, or
//! geographic lon/lat bounding-box coordinates onto the terrain grid.

use crate::biome::PcgPointInstance;
use crate::field::HeightField;
use crate::json::{JsonVal, escape_json_str, parse_json};
use crate::level::{
    PlateauConfig, RoutedRoad, SplineFlattenConfig, apply_flatten_spline, apply_stamp_plateau,
};
use crate::mask::FloodField;
use crate::parallel::par_for_each_row_mut;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// How imported GeoJSON vector features modify the terrain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeoJsonMode {
    /// Grades smooth road/rail corridors using `flatten_spline` with max-grade & cut/fill slopes.
    Road,
    /// Carves realistic hydrographic river channels with beveled banks and populates `river_depth`.
    River,
    /// Grades polygon footprints or polyline centroids into flat architectural/urban plateaus.
    Plateau,
}

impl GeoJsonMode {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "road" | "path" | "highway" | "rail" => Some(Self::Road),
            "river" | "stream" | "canal" | "waterway" => Some(Self::River),
            "plateau" | "pad" | "footprint" | "city" | "lake" => Some(Self::Plateau),
            _ => None,
        }
    }
}

/// Coordinate projection mode for incoming GeoJSON positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeoCoordSpace {
    /// Automatically detects normalized UV `[0..1]`, metric `[0..world_size_m]`, or lon/lat bbox.
    Auto,
    /// Coordinates are already normalized UV `[0..1]`.
    Uv,
    /// Coordinates are world meters `[0..world_size_m]` (matches `write_rivers_geojson`).
    Metric,
    /// Fit geometry bounding box cleanly into `[0.06..0.94]` preserving aspect ratio (lon/lat).
    BboxFit,
}

impl GeoCoordSpace {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "uv" | "norm" | "normalized" => Some(Self::Uv),
            "metric" | "meters" | "m" => Some(Self::Metric),
            "bbox" | "lonlat" | "wgs84" | "fit" => Some(Self::BboxFit),
            _ => None,
        }
    }
}

/// Configuration for `import_geojson`.
#[derive(Debug, Clone, Copy)]
pub struct GeoJsonImportConfig {
    pub mode: GeoJsonMode,
    pub coords: GeoCoordSpace,
    /// Corridor / river channel width in meters.
    pub width_m: f32,
    /// River channel carving depth in meters (`GeoJsonMode::River`).
    pub depth_m: f32,
    /// Embankment / cut-bank transition width in meters.
    pub falloff_m: f32,
    /// Optional fixed elevation in meters (otherwise follows smoothed local terrain).
    pub elevation_m: Option<f32>,
    /// Maximum road longitudinal grade (`dh/ds`, default `0.14`).
    pub max_grade: f32,
    /// Rock cut-bank slope ratio.
    pub cut_slope: f32,
    /// Fill embankment slope ratio.
    pub fill_slope: f32,
}

impl Default for GeoJsonImportConfig {
    fn default() -> Self {
        Self {
            mode: GeoJsonMode::Road,
            coords: GeoCoordSpace::Auto,
            width_m: 32.0,
            depth_m: 12.0,
            falloff_m: 72.0,
            elevation_m: None,
            max_grade: 0.14,
            cut_slope: 0.85,
            fill_slope: 0.55,
        }
    }
}

/// Extracted raw GeoJSON vector primitives prior to coordinate projection.
#[derive(Debug, Clone, Default)]
pub struct ParsedGeoJson {
    pub lines: Vec<Vec<[f64; 2]>>,
    pub polygons: Vec<Vec<[f64; 2]>>,
}

fn parse_pos(val: &JsonVal) -> Result<[f64; 2], String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "GeoJSON position must be a JSON array".to_string())?;
    if arr.len() < 2 {
        return Err("GeoJSON position must contain at least [x, y]".into());
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| "GeoJSON X coordinate must be numeric".to_string())?;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| "GeoJSON Y coordinate must be numeric".to_string())?;
    if !x.is_finite() || !y.is_finite() {
        return Err("GeoJSON coordinate is non-finite".into());
    }
    Ok([x, y])
}

fn parse_line_coords(val: &JsonVal) -> Result<Vec<[f64; 2]>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "GeoJSON coordinates must be an array".to_string())?;
    let mut pts = Vec::with_capacity(arr.len());
    for p in arr {
        pts.push(parse_pos(p)?);
    }
    if pts.len() < 2 {
        return Err("GeoJSON LineString must have at least 2 positions".into());
    }
    Ok(pts)
}

fn collect_geometry(val: &JsonVal, out: &mut ParsedGeoJson) -> Result<(), String> {
    let gtype = val
        .get("type")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "GeoJSON object missing string `type`".to_string())?;

    match gtype {
        "FeatureCollection" => {
            let feats = val
                .get("features")
                .and_then(JsonVal::as_array)
                .ok_or_else(|| "GeoJSON FeatureCollection missing `features` array".to_string())?;
            for f in feats {
                collect_geometry(f, out)?;
            }
        }
        "Feature" => {
            if let Some(geom) = val.get("geometry")
                && !matches!(geom, JsonVal::Null)
            {
                collect_geometry(geom, out)?;
            }
        }
        "GeometryCollection" => {
            let geoms = val
                .get("geometries")
                .and_then(JsonVal::as_array)
                .ok_or_else(|| "GeoJSON GeometryCollection missing `geometries`".to_string())?;
            for g in geoms {
                collect_geometry(g, out)?;
            }
        }
        "LineString" => {
            let coords = val
                .get("coordinates")
                .ok_or_else(|| "LineString missing `coordinates`".to_string())?;
            out.lines.push(parse_line_coords(coords)?);
        }
        "MultiLineString" => {
            let lines = val
                .get("coordinates")
                .and_then(JsonVal::as_array)
                .ok_or_else(|| "MultiLineString missing `coordinates` array".to_string())?;
            for line in lines {
                out.lines.push(parse_line_coords(line)?);
            }
        }
        "Polygon" => {
            let rings = val
                .get("coordinates")
                .and_then(JsonVal::as_array)
                .ok_or_else(|| "Polygon missing `coordinates` rings".to_string())?;
            if let Some(ext) = rings.first() {
                let ring = parse_line_coords(ext)?;
                if ring.len() >= 3 {
                    out.polygons.push(ring);
                }
            }
        }
        "MultiPolygon" => {
            let polys = val
                .get("coordinates")
                .and_then(JsonVal::as_array)
                .ok_or_else(|| "MultiPolygon missing `coordinates` array".to_string())?;
            for poly in polys {
                let rings = poly
                    .as_array()
                    .ok_or_else(|| "MultiPolygon item must be array of rings".to_string())?;
                if let Some(ext) = rings.first() {
                    let ring = parse_line_coords(ext)?;
                    if ring.len() >= 3 {
                        out.polygons.push(ring);
                    }
                }
            }
        }
        "Point" | "MultiPoint" => {}
        other => return Err(format!("unsupported GeoJSON type `{other}`")),
    }
    Ok(())
}

/// Parses a GeoJSON document into raw `LineString` and `Polygon` coordinate rings.
pub fn parse_geojson(src: &str) -> Result<ParsedGeoJson, String> {
    let root = parse_json(src).map_err(|e| format!("GeoJSON parse error: {e}"))?;
    let mut out = ParsedGeoJson::default();
    collect_geometry(&root, &mut out)?;
    if out.lines.is_empty() && out.polygons.is_empty() {
        return Err("GeoJSON contains no LineString or Polygon geometries".into());
    }
    Ok(out)
}

type PolylineUv = Vec<[f32; 2]>;

fn project_all_to_uv(
    parsed: &ParsedGeoJson,
    world_size_m: f32,
    coord_mode: GeoCoordSpace,
) -> (Vec<PolylineUv>, Vec<PolylineUv>) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for seq in parsed.lines.iter().chain(parsed.polygons.iter()) {
        for &[x, y] in seq {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }

    let wm = world_size_m.max(1.0) as f64;
    let span_x = (max_x - min_x).abs();
    let span_y = (max_y - min_y).abs();

    let resolved = match coord_mode {
        GeoCoordSpace::Auto => {
            if min_x >= -0.05 && max_x <= 1.05 && min_y >= -0.05 && max_y <= 1.05 {
                GeoCoordSpace::Uv
            } else if min_x < -1.0
                || min_y < -1.0
                || max_x > wm * 1.05
                || max_y > wm * 1.05
                || (span_x < 10.0 && span_y < 10.0 && (min_x.abs() > 1.0 || min_y.abs() > 1.0))
            {
                GeoCoordSpace::BboxFit
            } else {
                GeoCoordSpace::Metric
            }
        }
        other => other,
    };

    let map_pt = |[x, y]: [f64; 2]| -> [f32; 2] {
        match resolved {
            GeoCoordSpace::Uv => [(x as f32).clamp(0.0, 1.0), (y as f32).clamp(0.0, 1.0)],
            GeoCoordSpace::Metric => [
                ((x / wm) as f32).clamp(0.0, 1.0),
                ((y / wm) as f32).clamp(0.0, 1.0),
            ],
            GeoCoordSpace::BboxFit | GeoCoordSpace::Auto => {
                let scale = span_x.max(span_y).max(1e-9);
                let cx = 0.5 * (min_x + max_x);
                let cy = 0.5 * (min_y + max_y);
                let u = 0.5 + ((x - cx) / scale) * 0.88;
                // Geographic north-up: larger Y/lat maps toward top (smaller V)
                let v = 0.5 - ((y - cy) / scale) * 0.88;
                [(u as f32).clamp(0.0, 1.0), (v as f32).clamp(0.0, 1.0)]
            }
        }
    };

    let lines = parsed
        .lines
        .iter()
        .map(|l| l.iter().copied().map(map_pt).collect())
        .collect();
    let polygons = parsed
        .polygons
        .iter()
        .map(|p| p.iter().copied().map(map_pt).collect())
        .collect();
    (lines, polygons)
}

fn decimate_polyline(pts: &[[f32; 2]], max_pts: usize) -> Vec<[f32; 2]> {
    if pts.len() <= max_pts {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(max_pts);
    for k in 0..max_pts {
        let idx = (k * (pts.len() - 1)) / (max_pts - 1);
        out.push(pts[idx]);
    }
    out
}

#[inline]
fn smootherstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

fn carve_geojson_river(hf: &mut HeightField, pts_uv: &[[f32; 2]], cfg: &GeoJsonImportConfig) {
    if pts_uv.len() < 2 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let world_m = hf.scale.world_size_m.max(1.0);
    let cell_m = hf.cell_size_m().max(0.25);
    let half_w = (cfg.width_m.max(cell_m * 1.5)) * 0.5;
    let bank_outer = half_w + cfg.falloff_m.max(half_w * 1.2);
    let depth_m = cfg.depth_m.max(1.5);

    // Densify segments in meters & sample local elevation
    let mut dense: Vec<[f32; 3]> = Vec::new();
    for (seg_idx, ab) in pts_uv.windows(2).enumerate() {
        let ax = ab[0][0] * world_m;
        let ay = ab[0][1] * world_m;
        let bx = ab[1][0] * world_m;
        let by = ab[1][1] * world_m;
        let len = (bx - ax).hypot(by - ay).max(cell_m);
        let steps = ((len / (cell_m * 0.75)).ceil() as usize).clamp(2, 256);
        let k0 = if seg_idx == 0 { 0 } else { 1 };
        for k in k0..=steps {
            let t = k as f32 / steps as f32;
            let xm = ax + (bx - ax) * t;
            let ym = ay + (by - ay) * t;
            let fx = (xm / world_m).clamp(0.0, 1.0) * (w - 1) as f32;
            let fy = (ym / world_m).clamp(0.0, 1.0) * (h - 1) as f32;
            let z = hf.sample_height_and_grad(fx, fy).0;
            dense.push([xm, ym, z]);
        }
    }
    if dense.len() < 2 {
        return;
    }

    // Orient downstream (higher start -> lower end) and enforce monotonic water surface
    if let (Some(first), Some(last)) = (dense.first(), dense.last())
        && first[2] < last[2]
    {
        dense.reverse();
    }
    let mut water_z: Vec<f32> = dense.iter().map(|p| p[2]).collect();
    for i in 1..water_z.len() {
        water_z[i] = water_z[i].min(water_z[i - 1] - 0.02);
    }
    for (p, &wz) in dense.iter_mut().zip(water_z.iter()) {
        p[2] = wz;
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &dense {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let bb_x0 = min_x - bank_outer;
    let bb_x1 = max_x + bank_outer;
    let bb_y0 = min_y - bank_outer;
    let bb_y1 = max_y + bank_outer;

    let inv_wm1 = world_m / (w - 1).max(1) as f32;
    let inv_hm1 = world_m / (h - 1).max(1) as f32;
    let orig = hf.combined_heights();
    let mut target_h = orig.clone();
    let mut rdepth_add = vec![0.0f32; w * h];
    let segs = &dense;

    par_for_each_row_mut(&mut target_h, w, |y, row| {
        let wy = y as f32 * inv_hm1;
        if wy < bb_y0 || wy > bb_y1 {
            return;
        }
        for (x, dst_h) in row.iter_mut().enumerate() {
            let wx = x as f32 * inv_wm1;
            if wx < bb_x0 || wx > bb_x1 {
                continue;
            }
            let mut best_d2 = bank_outer * bank_outer;
            let mut best_wz = 0.0f32;
            let mut hit = false;
            for ab in segs.windows(2) {
                let dx = ab[1][0] - ab[0][0];
                let dy = ab[1][1] - ab[0][1];
                let len2 = dx * dx + dy * dy;
                let t = if len2 > 1e-8 {
                    (((wx - ab[0][0]) * dx + (wy - ab[0][1]) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = ab[0][0] + dx * t;
                let py = ab[0][1] + dy * t;
                let d2 = (wx - px) * (wx - px) + (wy - py) * (wy - py);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_wz = ab[0][2] + (ab[1][2] - ab[0][2]) * t;
                    hit = true;
                }
            }
            if !hit {
                continue;
            }
            let d = best_d2.sqrt();
            let cur = *dst_h;
            if d < half_w {
                let u = (d / half_w).clamp(0.0, 1.0);
                let u_prof = (1.0 - u * u).powf(1.2);
                let bed = best_wz - depth_m * u_prof;
                *dst_h = cur.min(bed);
            } else {
                let t = smootherstep((d - half_w) / (bank_outer - half_w).max(1e-3));
                let bank_floor = best_wz + 0.5 + (d - half_w) * cfg.cut_slope;
                let carved_bank = cur.min(bank_floor);
                *dst_h = carved_bank * (1.0 - t) + cur * t;
            }
        }
    });

    // Populate `river_depth` along the carved channel interior
    for y in 0..h {
        let wy = y as f32 * inv_hm1;
        if wy < bb_y0 || wy > bb_y1 {
            continue;
        }
        for x in 0..w {
            let wx = x as f32 * inv_wm1;
            if wx < bb_x0 || wx > bb_x1 {
                continue;
            }
            let i = y * w + x;
            let drop = orig[i] - target_h[i];
            if drop > 1e-4 {
                let from_sed = drop.min(hf.sediment[i]);
                hf.sediment[i] -= from_sed;
                hf.bedrock[i] -= drop - from_sed;
                hf.wear[i] += drop;
                let water_fill = (drop * 0.72).min(depth_m * 0.85);
                if water_fill > 0.25 {
                    rdepth_add[i] = water_fill;
                }
            }
        }
    }
    for (i, &rd) in rdepth_add.iter().enumerate() {
        if rd > 0.0 {
            hf.river_depth[i] = hf.river_depth[i].max(rd);
            hf.flow[i] = hf.flow[i].max(400.0);
        }
    }
}

fn point_in_polygon(px: f32, py: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for (i, &[xi, yi]) in poly.iter().enumerate() {
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersects = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi).copysign((yj - yi).abs().max(1e-9)) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn grade_geojson_polygon(hf: &mut HeightField, ring_uv: &[[f32; 2]], cfg: &GeoJsonImportConfig) {
    if ring_uv.len() < 3 {
        return;
    }
    let w = hf.width;
    let h = hf.height;
    let world_m = hf.scale.world_size_m.max(1.0);
    let falloff = cfg.falloff_m.max(hf.cell_size_m());
    let poly_m: Vec<[f32; 2]> = ring_uv
        .iter()
        .map(|&[u, v]| [u * world_m, v * world_m])
        .collect();

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &[x, y] in &poly_m {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let orig = hf.combined_heights();
    let inv_wm1 = world_m / (w - 1).max(1) as f32;
    let inv_hm1 = world_m / (h - 1).max(1) as f32;

    let target_z = match cfg.elevation_m {
        Some(z) => z,
        None => {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for y in 0..h {
                let wy = y as f32 * inv_hm1;
                if wy < min_y || wy > max_y {
                    continue;
                }
                for x in 0..w {
                    let wx = x as f32 * inv_wm1;
                    if wx >= min_x && wx <= max_x && point_in_polygon(wx, wy, &poly_m) {
                        sum += orig[y * w + x] as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                (sum / cnt as f64) as f32
            } else {
                let cx = 0.5 * (min_x + max_x) / world_m;
                let cy = 0.5 * (min_y + max_y) / world_m;
                hf.sample_height_and_grad(cx * (w - 1) as f32, cy * (h - 1) as f32)
                    .0
            }
        }
    };

    let bb_x0 = min_x - falloff;
    let bb_x1 = max_x + falloff;
    let bb_y0 = min_y - falloff;
    let bb_y1 = max_y + falloff;
    let cut_slope = cfg.cut_slope.clamp(0.1, 4.0);
    let fill_slope = cfg.fill_slope.clamp(0.1, 4.0);

    let mut updated = orig.clone();
    par_for_each_row_mut(&mut updated, w, |y, row| {
        let wy = y as f32 * inv_hm1;
        if wy < bb_y0 || wy > bb_y1 {
            return;
        }
        for (x, dst) in row.iter_mut().enumerate() {
            let wx = x as f32 * inv_wm1;
            if wx < bb_x0 || wx > bb_x1 {
                continue;
            }
            if point_in_polygon(wx, wy, &poly_m) {
                *dst = target_z;
                continue;
            }
            let mut best_d2 = falloff * falloff;
            let n = poly_m.len();
            for (i, &a) in poly_m.iter().enumerate() {
                let b = poly_m[(i + 1) % n];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len2 = dx * dx + dy * dy;
                let t = if len2 > 1e-8 {
                    (((wx - a[0]) * dx + (wy - a[1]) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = a[0] + dx * t;
                let py = a[1] + dy * t;
                let d2 = (wx - px) * (wx - px) + (wy - py) * (wy - py);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
            if best_d2 < falloff * falloff {
                let d = best_d2.sqrt();
                let t = smootherstep(d / falloff);
                let cur = *dst;
                let shaped = if cur > target_z {
                    cur.min(target_z + d * cut_slope)
                } else {
                    cur.max(target_z - d * fill_slope)
                };
                *dst = shaped * (1.0 - t) + cur * t;
            }
        }
    });

    for ((i, &old_h), &new_h) in orig.iter().enumerate().zip(updated.iter()) {
        let delta = new_h - old_h;
        if delta.abs() <= 1e-6 {
            continue;
        }
        if delta < 0.0 {
            let cut = -delta;
            let from_sed = cut.min(hf.sediment[i]);
            hf.sediment[i] -= from_sed;
            hf.bedrock[i] -= cut - from_sed;
        } else {
            hf.bedrock[i] += delta;
        }
    }
}

/// Applies parsed GeoJSON vector features onto `hf` according to `cfg`.
pub fn apply_geojson_to_heightfield(
    hf: &mut HeightField,
    parsed: &ParsedGeoJson,
    cfg: &GeoJsonImportConfig,
) -> Result<usize, String> {
    let (lines, polygons) = project_all_to_uv(parsed, hf.scale.world_size_m, cfg.coords);
    let mut applied = 0usize;

    match cfg.mode {
        GeoJsonMode::Road => {
            for line in lines.iter().chain(polygons.iter()) {
                let pts = decimate_polyline(line, 96);
                if pts.len() < 2 {
                    continue;
                }
                apply_flatten_spline(
                    hf,
                    &SplineFlattenConfig {
                        points: pts,
                        width_m: cfg.width_m,
                        falloff_m: cfg.falloff_m,
                        elevation_m: cfg.elevation_m,
                        max_grade: cfg.max_grade,
                        cut_slope: cfg.cut_slope,
                        fill_slope: cfg.fill_slope,
                    },
                )?;
                applied += 1;
            }
        }
        GeoJsonMode::River => {
            for line in lines.iter().chain(polygons.iter()) {
                carve_geojson_river(hf, line, cfg);
                applied += 1;
            }
        }
        GeoJsonMode::Plateau => {
            for poly in &polygons {
                grade_geojson_polygon(hf, poly, cfg);
                applied += 1;
            }
            for line in &lines {
                if line.is_empty() {
                    continue;
                }
                let cx = line.iter().map(|p| p[0]).sum::<f32>() / line.len() as f32;
                let cy = line.iter().map(|p| p[1]).sum::<f32>() / line.len() as f32;
                let max_r_uv = line
                    .iter()
                    .map(|p| (p[0] - cx).hypot(p[1] - cy))
                    .fold(0.02f32, f32::max);
                apply_stamp_plateau(
                    hf,
                    &PlateauConfig {
                        cx,
                        cy,
                        radius_m: (max_r_uv * hf.scale.world_size_m).max(cfg.width_m * 0.5),
                        falloff_m: cfg.falloff_m,
                        elevation_m: cfg.elevation_m,
                        cut_slope: cfg.cut_slope,
                        fill_slope: cfg.fill_slope,
                        irregularity: 0.0,
                        seed: 707,
                    },
                );
                applied += 1;
            }
        }
    }
    Ok(applied)
}

/// Loads a GeoJSON file from `path` and applies its river/road/plateau features to `hf`.
pub fn import_geojson_file(
    hf: &mut HeightField,
    path: &Path,
    cfg: &GeoJsonImportConfig,
) -> Result<usize, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read GeoJSON `{}`: {e}", path.display()))?;
    let parsed = parse_geojson(&text)?;
    apply_geojson_to_heightfield(hf, &parsed, cfg)
}

/// A connected topographic iso-elevation contour polyline extracted via Marching Squares.
#[derive(Debug, Clone)]
pub struct ContourPolyline {
    /// Iso-elevation level in meters.
    pub elevation_m: f32,
    /// `true` for major index contours (every 5th interval, e.g. 250 m / 500 m).
    pub is_index: bool,
    /// Ordered metric `[x_m, y_m]` coordinates in `[0..world_size_m]`.
    pub points_m: Vec<[f32; 2]>,
}

#[inline]
fn quantize_pt(pt: [f32; 2]) -> (i64, i64) {
    (
        (pt[0] as f64 * 1000.0).round() as i64,
        (pt[1] as f64 * 1000.0).round() as i64,
    )
}

#[inline]
fn interp_iso(a: [f32; 2], b: [f32; 2], va: f32, vb: f32, level: f32) -> [f32; 2] {
    let denom = vb - va;
    let t = if denom.abs() > 1e-6 {
        ((level - va) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn stitch_segments(segments: &[([f32; 2], [f32; 2])]) -> Vec<Vec<[f32; 2]>> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut keys: Vec<(i64, i64)> = Vec::with_capacity(segments.len() * 2);
    let mut seg_ids: Vec<usize> = Vec::with_capacity(segments.len() * 2);
    for (idx, &(a, b)) in segments.iter().enumerate() {
        let ka = quantize_pt(a);
        let kb = quantize_pt(b);
        if ka == kb {
            continue;
        }
        keys.push(ka);
        seg_ids.push(idx);
        keys.push(kb);
        seg_ids.push(idx);
    }
    let mut order: Vec<usize> = (0..keys.len()).collect();
    crate::parallel::sort_slice_by(&mut order, |&i, &j| {
        keys[i].cmp(&keys[j]).then_with(|| seg_ids[i].cmp(&seg_ids[j]))
    });

    let find_next = |key: (i64, i64), used: &[bool]| -> Option<usize> {
        let pos = order.partition_point(|&i| keys[i] < key);
        let mut p = pos;
        while p < order.len() && keys[order[p]] == key {
            let si = seg_ids[order[p]];
            if !used[si] {
                return Some(si);
            }
            p += 1;
        }
        None
    };

    let mut used = vec![false; segments.len()];
    let mut polylines = Vec::new();

    for (start_idx, &(sa, sb)) in segments.iter().enumerate() {
        if used[start_idx] {
            continue;
        }
        if quantize_pt(sa) == quantize_pt(sb) {
            used[start_idx] = true;
            continue;
        }
        used[start_idx] = true;

        // Extend forward from `sb`
        let mut forward = vec![sa, sb];
        while let Some(&last_pt) = forward.last() {
            let key = quantize_pt(last_pt);
            let Some(si) = find_next(key, &used) else {
                break;
            };
            used[si] = true;
            let (p0, p1) = segments[si];
            let next_pt = if quantize_pt(p0) == key { p1 } else { p0 };
            forward.push(next_pt);
        }

        // Extend backward from `sa`
        let mut backward = Vec::new();
        let mut cur_pt = sa;
        loop {
            let key = quantize_pt(cur_pt);
            let Some(si) = find_next(key, &used) else {
                break;
            };
            used[si] = true;
            let (p0, p1) = segments[si];
            let prev_pt = if quantize_pt(p0) == key { p1 } else { p0 };
            backward.push(prev_pt);
            cur_pt = prev_pt;
        }

        let mut chain = Vec::with_capacity(backward.len() + forward.len());
        chain.extend(backward.into_iter().rev());
        chain.extend(forward);
        if chain.len() >= 2 {
            polylines.push(chain);
        }
    }

    polylines
}

fn extract_iso_segments(
    values: &[f32],
    w: usize,
    h: usize,
    world_m: f32,
    stride: usize,
    level: f32,
    segs: &mut Vec<([f32; 2], [f32; 2])>,
) {
    segs.clear();
    let sx = world_m / (w - 1).max(1) as f32;
    let sy = world_m / (h - 1).max(1) as f32;

    let mut y = 0usize;
    while y + 1 < h {
        let y1 = (y + stride).min(h - 1);
        let ym0 = y as f32 * sy;
        let ym1 = y1 as f32 * sy;
        let mut x = 0usize;
        while x + 1 < w {
            let x1 = (x + stride).min(w - 1);
            let v00 = values[y * w + x];
            let v10 = values[y * w + x1];
            let v11 = values[y1 * w + x1];
            let v01 = values[y1 * w + x];

            let mask = (usize::from(v00 >= level))
                | (usize::from(v10 >= level) << 1)
                | (usize::from(v11 >= level) << 2)
                | (usize::from(v01 >= level) << 3);
            if mask == 0 || mask == 15 {
                x = x1;
                continue;
            }

            let xm0 = x as f32 * sx;
            let xm1 = x1 as f32 * sx;
            let p00 = [xm0, ym0];
            let p10 = [xm1, ym0];
            let p11 = [xm1, ym1];
            let p01 = [xm0, ym1];

            let e_top = || interp_iso(p00, p10, v00, v10, level);
            let e_right = || interp_iso(p10, p11, v10, v11, level);
            let e_bottom = || interp_iso(p01, p11, v01, v11, level);
            let e_left = || interp_iso(p00, p01, v00, v01, level);

            match mask {
                1 | 14 => segs.push((e_left(), e_top())),
                2 | 13 => segs.push((e_top(), e_right())),
                3 | 12 => segs.push((e_left(), e_right())),
                4 | 11 => segs.push((e_right(), e_bottom())),
                6 | 9 => segs.push((e_top(), e_bottom())),
                7 | 8 => segs.push((e_left(), e_bottom())),
                5 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center >= level {
                        segs.push((e_left(), e_bottom()));
                        segs.push((e_top(), e_right()));
                    } else {
                        segs.push((e_left(), e_top()));
                        segs.push((e_right(), e_bottom()));
                    }
                }
                10 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center >= level {
                        segs.push((e_left(), e_top()));
                        segs.push((e_right(), e_bottom()));
                    } else {
                        segs.push((e_left(), e_bottom()));
                        segs.push((e_top(), e_right()));
                    }
                }
                _ => {}
            }
            x = x1;
        }
        y = y1;
    }
}

/// Extracts connected topographic iso-elevation contour polylines from `hf` at `interval_m` meters
/// using pure-Rust Marching Squares with asymptotic saddle disambiguation and endpoint stitching.
/// Every 5th contour level (`k % 5 == 0`) is flagged with `is_index = true`.
pub fn extract_contours(hf: &HeightField, interval_m: f32) -> Vec<ContourPolyline> {
    let w = hf.width;
    let h = hf.height;
    if w < 2 || h < 2 || !interval_m.is_finite() {
        return Vec::new();
    }
    let step_m = interval_m.max(1.0);
    let heights = hf.combined_heights();
    let (lo, hi) = hf.elevation_range();
    if !lo.is_finite() || !hi.is_finite() || hi - lo < 1e-3 {
        return Vec::new();
    }

    // Keep 2K/4K contour exports fast & lean while preserving cell-exact contours at <= 512
    let stride = if w.max(h) > 512 {
        (w.max(h) / 512).max(1)
    } else {
        1
    };
    let world_m = hf.scale.world_size_m.max(1.0);

    let k_min = (lo / step_m).ceil() as i32;
    let k_max = (hi / step_m).floor() as i32;
    if k_max < k_min {
        return Vec::new();
    }
    // Cap total iso-levels at 200 to prevent excessive output on huge relief / tiny interval
    let level_count = (k_max - k_min + 1) as usize;
    let level_stride = (level_count / 200).max(1) as i32;

    let mut out = Vec::new();
    let mut segs: Vec<([f32; 2], [f32; 2])> = Vec::new();

    let mut k = k_min;
    while k <= k_max {
        let level = k as f32 * step_m;
        let is_index = k.rem_euclid(5) == 0;
        extract_iso_segments(&heights, w, h, world_m, stride, level, &mut segs);

        for pts in stitch_segments(&segs) {
            out.push(ContourPolyline {
                elevation_m: level,
                is_index,
                points_m: pts,
            });
        }
        k += level_stride;
    }

    out
}

/// Encodes flood inundation boundary contours (`flood_zones.geojson`) via Marching Squares
/// as a standards-compliant GeoJSON `FeatureCollection` of `LineString` features with
/// depth thresholds, flood mode, total storage volume (`m^3`), and flooded area telemetry.
pub fn encode_flood_zones_geojson(flood: &FloodField, world_size_m: f32) -> (String, usize) {
    let w = flood.width;
    let h = flood.height;
    let mut levels = Vec::new();
    if flood.max_depth_m > 0.05 && w >= 2 && h >= 2 {
        levels.push(0.05f32);
        if flood.max_depth_m > 2.0 {
            levels.push(1.0);
        }
        if flood.max_depth_m > 8.0 {
            levels.push(5.0);
        }
    }

    let stride = if w.max(h) > 512 {
        (w.max(h) / 512).max(1)
    } else {
        1
    };
    let world_m = world_size_m.max(1.0);
    let mut segs = Vec::new();
    let mut features: Vec<(f32, Vec<[f32; 2]>)> = Vec::new();
    for lvl in levels {
        extract_iso_segments(&flood.depth_m, w, h, world_m, stride, lvl, &mut segs);
        for pts in stitch_segments(&segs) {
            features.push((lvl, pts));
        }
    }

    let mut out = String::with_capacity(features.len() * 128 + 256);
    out.push_str("{\n  \"type\": \"FeatureCollection\",\n");
    out.push_str(&format!(
        "  \"properties\": {{\"mode\":\"{}\",\"total_volume_m3\":{:.2},\"flooded_area_km2\":{:.6},\"flooded_area_pct\":{:.2},\"max_depth_m\":{:.2}}},\n",
        flood.mode.name(),
        flood.total_volume_m3,
        flood.flooded_area_km2,
        flood.flooded_area_pct,
        flood.max_depth_m
    ));
    out.push_str("  \"features\": [\n");
    for (fi, (lvl, pts)) in features.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"type\":\"Feature\",\"properties\":{{\"mode\":\"{}\",\"depth_m\":{:.2}}},\"geometry\":{{\"type\":\"LineString\",\"coordinates\":[",
            flood.mode.name(),
            lvl
        ));
        for (pi, &[xm, ym]) in pts.iter().enumerate() {
            if pi > 0 {
                out.push(',');
            }
            out.push_str(&format!("[{xm:.2},{ym:.2}]"));
        }
        let comma = if fi + 1 < features.len() { "," } else { "" };
        out.push_str(&format!("]}}}}{comma}\n"));
    }
    out.push_str("  ]\n}\n");
    (out, features.len())
}

/// Writes flood inundation boundary contours (`flood_zones.geojson`) to disk.
pub fn export_flood_zones_geojson(
    path: &Path,
    flood: &FloodField,
    world_size_m: f32,
) -> io::Result<usize> {
    let (text, count) = encode_flood_zones_geojson(flood, world_size_m);
    std::fs::write(path, text)?;
    Ok(count)
}

/// Encodes PCG blue-noise scattered instances (`scatter_points`) as a standards-compliant
/// GeoJSON `FeatureCollection` of 3D `Point` features (`[x_m, y_m, z_m]`, `tag`, `nx`, `ny`,
/// `nz`, `slope_deg`, `scale`, `yaw_deg`) directly importable by Unreal / Unity / Blender / QGIS.
pub fn encode_scatter_geojson(points: &[PcgPointInstance], world_size_m: f32) -> String {
    let area_km2 = ((world_size_m.max(1.0) as f64) * (world_size_m.max(1.0) as f64)) / 1_000_000.0;
    let density = points.len() as f64 / area_km2;
    let mut out = String::with_capacity(points.len() * 140 + 200);
    out.push_str("{\n  \"type\": \"FeatureCollection\",\n");
    out.push_str(&format!(
        "  \"properties\": {{\"count\":{},\"density_per_km2\":{:.2}}},\n",
        points.len(),
        density
    ));
    out.push_str("  \"features\": [\n");
    for (i, p) in points.iter().enumerate() {
        let comma = if i + 1 < points.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\"type\":\"Feature\",\"properties\":{{\"tag\":\"{}\",\"nx\":{:.4},\"ny\":{:.4},\"nz\":{:.4},\"slope_deg\":{:.2},\"scale\":{:.3},\"yaw_deg\":{:.2}}},\"geometry\":{{\"type\":\"Point\",\"coordinates\":[{:.2},{:.2},{:.2}]}}}}{comma}\n",
            escape_json_str(&p.tag),
            p.normal[0],
            p.normal[1],
            p.normal[2],
            p.slope_deg,
            p.scale,
            p.yaw_deg,
            p.x_m,
            p.y_m,
            p.z_m
        ));
    }
    out.push_str("  ]\n}\n");
    out
}

/// Writes PCG blue-noise scattered instances to `scatter.geojson`.
pub fn export_scatter_geojson(
    path: &Path,
    points: &[PcgPointInstance],
    world_size_m: f32,
) -> io::Result<usize> {
    let text = encode_scatter_geojson(points, world_size_m);
    std::fs::write(path, text)?;
    Ok(points.len())
}

/// Exports topographic iso-elevation contour lines as a standards-compliant GeoJSON
/// `FeatureCollection` of `LineString` features (`elevation_m`, `is_index`, `interval_m`).
pub fn export_contours_geojson(
    path: &Path,
    hf: &HeightField,
    interval_m: f32,
) -> io::Result<usize> {
    let step_m = interval_m.max(1.0);
    let contours = extract_contours(hf, step_m);
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "{{")?;
    writeln!(f, "  \"type\": \"FeatureCollection\",")?;
    writeln!(f, "  \"features\": [")?;
    for (ci, c) in contours.iter().enumerate() {
        write!(
            f,
            "    {{\"type\":\"Feature\",\"properties\":{{\"elevation_m\":{:.2},\"is_index\":{},\"interval_m\":{:.2}}},\"geometry\":{{\"type\":\"LineString\",\"coordinates\":[",
            c.elevation_m, c.is_index, step_m
        )?;
        for (pi, &[xm, ym]) in c.points_m.iter().enumerate() {
            if pi > 0 {
                write!(f, ",")?;
            }
            write!(f, "[{xm:.2},{ym:.2}]")?;
        }
        let comma = if ci + 1 < contours.len() { "," } else { "" };
        writeln!(f, "]}}}}{comma}")?;
    }
    writeln!(f, "  ]")?;
    writeln!(f, "}}")?;
    Ok(contours.len())
}

/// Exports routed terrain roads (`auto_road`) as a standards-compliant GeoJSON
/// `FeatureCollection` of `LineString` features (`length_m`, `max_grade`, `width_m`).
pub fn export_roads_geojson(path: &Path, roads: &[RoutedRoad]) -> io::Result<usize> {
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "{{")?;
    writeln!(f, "  \"type\": \"FeatureCollection\",")?;
    writeln!(f, "  \"features\": [")?;
    for (ri, r) in roads.iter().enumerate() {
        write!(
            f,
            "    {{\"type\":\"Feature\",\"properties\":{{\"id\":{},\"length_m\":{:.2},\"max_grade\":{:.4},\"width_m\":{:.2}}},\"geometry\":{{\"type\":\"LineString\",\"coordinates\":[",
            ri, r.length_m, r.max_grade, r.width_m
        )?;
        for (pi, &[xm, ym, zm]) in r.points_m.iter().enumerate() {
            if pi > 0 {
                write!(f, ",")?;
            }
            write!(f, "[{xm:.2},{ym:.2},{zm:.2}]")?;
        }
        let comma = if ri + 1 < roads.len() { "," } else { "" };
        writeln!(f, "]}}}}{comma}")?;
    }
    writeln!(f, "  ]")?;
    writeln!(f, "}}")?;
    Ok(roads.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::WorldScale;
    use crate::noise::FractalParams;
    use crate::tectonics::{BlendMode, apply_ridged};

    #[test]
    fn geojson_road_river_and_polygon_plateau_work_across_coord_spaces() {
        let mut hf = HeightField::new(
            64,
            64,
            WorldScale {
                world_size_m: 2048.0,
                max_elevation_m: 1200.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        apply_ridged(&mut hf, FractalParams::default(), 2.0, 900.0, BlendMode::Replace);

        // 1. Lon/Lat geographic road MultiLineString (auto bbox fit)
        let road_geo = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"highway": "primary"},
                "geometry": {
                    "type": "MultiLineString",
                    "coordinates": [[[-112.15, 36.10], [-112.10, 36.10], [-112.05, 36.10]]]
                }
            }]
        }"#;
        let p_road = parse_geojson(road_geo).unwrap();
        let n = apply_geojson_to_heightfield(
            &mut hf,
            &p_road,
            &GeoJsonImportConfig {
                mode: GeoJsonMode::Road,
                width_m: 48.0,
                falloff_m: 80.0,
                elevation_m: Some(500.0),
                ..GeoJsonImportConfig::default()
            },
        )
        .unwrap();
        assert_eq!(n, 1);
        assert!((hf.elevation(32, 32) - 500.0).abs() < 2.0);

        // 2. Metric river LineString carving + river_depth fill
        let river_geo = r#"{
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [[400.0, 200.0], [1024.0, 1024.0], [1600.0, 1800.0]]
            }
        }"#;
        let p_riv = parse_geojson(river_geo).unwrap();
        apply_geojson_to_heightfield(
            &mut hf,
            &p_riv,
            &GeoJsonImportConfig {
                mode: GeoJsonMode::River,
                width_m: 64.0,
                depth_m: 24.0,
                falloff_m: 60.0,
                ..GeoJsonImportConfig::default()
            },
        )
        .unwrap();
        assert!(hf.river_depth.iter().copied().sum::<f32>() > 20.0);

        // 3. Normalized UV Polygon plateau grading
        let poly_geo = r#"{
            "type": "Polygon",
            "coordinates": [[[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4], [0.2, 0.2]]]
        }"#;
        let p_poly = parse_geojson(poly_geo).unwrap();
        apply_geojson_to_heightfield(
            &mut hf,
            &p_poly,
            &GeoJsonImportConfig {
                mode: GeoJsonMode::Plateau,
                elevation_m: Some(650.0),
                falloff_m: 60.0,
                ..GeoJsonImportConfig::default()
            },
        )
        .unwrap();
        assert!((hf.elevation(19, 19) - 650.0).abs() < 1e-2);
        assert_eq!(hf.count_non_finite(), 0);
    }

    #[test]
    fn malformed_geojson_returns_clean_error_without_panicking() {
        for bad in [
            "{broken",
            "{}",
            r#"{"type":"UnknownGeom"}"#,
            r#"{"type":"FeatureCollection","features":[]}"#,
            r#"{"type":"LineString","coordinates":[[1.0,2.0]]}"#,
            r#"{"type":"LineString","coordinates":[["x",2.0],[3.0,4.0]]}"#,
            r#"{"type":"Polygon","coordinates":[]}"#,
        ] {
            assert!(
                parse_geojson(bad).is_err(),
                "expected malformed GeoJSON to error cleanly: {bad}"
            );
        }
    }

    #[test]
    fn marching_squares_contours_match_analytical_cone_radii_and_geojson_schema() {
        // Analytical circular cone: z(r) = max(0, 500 - 0.5 * r) centered at (512m, 512m)
        let mut hf = HeightField::new(
            65,
            65,
            WorldScale {
                world_size_m: 1024.0,
                max_elevation_m: 600.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        let cell = hf.cell_size_m();
        for y in 0..65 {
            for x in 0..65 {
                let xm = x as f32 * cell;
                let ym = y as f32 * cell;
                let r = (xm - 512.0).hypot(ym - 512.0);
                let i = hf.idx(x, y);
                hf.bedrock[i] = (500.0 - 0.5 * r).max(0.0);
            }
        }

        let contours = extract_contours(&hf, 50.0);
        assert!(
            contours.len() >= 6,
            "expected >= 6 contour rings on 500m cone at 50m interval, got {}",
            contours.len()
        );

        let mut checked_300 = false;
        let mut checked_400 = false;
        let mut checked_index_250 = false;
        for c in &contours {
            assert!(c.points_m.len() >= 4);
            if (c.elevation_m - 250.0).abs() < 0.1 {
                assert!(c.is_index, "250m (5x50m) must be flagged as index contour");
                checked_index_250 = true;
            }
            if (c.elevation_m - 300.0).abs() < 0.1 {
                assert!(!c.is_index, "300m (6x50m) must not be index contour");
                // Analytical radius for z = 300 is r = (500 - 300) / 0.5 = 400m
                for &[xm, ym] in &c.points_m {
                    let r = (xm - 512.0).hypot(ym - 512.0);
                    assert!(
                        (r - 400.0).abs() < 4.5,
                        "300m contour vertex radius {r:.2}m deviates from exact 400m"
                    );
                }
                checked_300 = true;
            }
            if (c.elevation_m - 400.0).abs() < 0.1 {
                // Analytical radius for z = 400 is r = (500 - 400) / 0.5 = 200m
                for &[xm, ym] in &c.points_m {
                    let r = (xm - 512.0).hypot(ym - 512.0);
                    assert!(
                        (r - 200.0).abs() < 4.5,
                        "400m contour vertex radius {r:.2}m deviates from exact 200m"
                    );
                }
                checked_400 = true;
            }
        }
        assert!(checked_index_250 && checked_300 && checked_400);

        // Export to GeoJSON and validate RFC 8259 JSON + GeoJSON schema
        let tmp = std::env::temp_dir().join("strath_test_contours_v351.geojson");
        let count = export_contours_geojson(&tmp, &hf, 50.0).unwrap();
        assert_eq!(count, contours.len());
        let text = std::fs::read_to_string(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let parsed = parse_json(&text).expect("contours.geojson must be valid JSON");
        assert_eq!(
            parsed.get("type").and_then(JsonVal::as_str),
            Some("FeatureCollection")
        );
        let features = match parsed.get("features") {
            Some(JsonVal::Arr(arr)) => arr,
            _ => panic!("missing features array"),
        };
        assert_eq!(features.len(), count);
        assert!(features[0].get("properties").and_then(|p| p.get("elevation_m")).is_some());
        assert!(features[0].get("properties").and_then(|p| p.get("is_index")).is_some());
    }

    #[test]
    fn flood_zones_geojson_extracts_valid_boundary_polylines() {
        use crate::mask::{FloodConfig, FloodMode, simulate_flood};

        let mut hf = HeightField::new(
            65,
            65,
            WorldScale {
                world_size_m: 640.0,
                max_elevation_m: 300.0,
                sea_level_m: 0.0,
                tileable: false,
            },
        );
        for y in 0..65 {
            for x in 0..65 {
                let r_m = (x as f32 - 32.0).hypot(y as f32 - 32.0) * 10.0;
                let i = hf.idx(x, y);
                hf.bedrock[i] = if r_m < 180.0 {
                    let u = r_m / 180.0;
                    80.0 - 25.0 * (1.0 - u * u)
                } else {
                    80.0
                };
            }
        }
        let flood = simulate_flood(
            &hf,
            FloodConfig {
                mode: FloodMode::Lake,
                level_m: 0.0,
                max_depth_m: None,
            },
        );
        let (geojson, count) = encode_flood_zones_geojson(&flood, hf.scale.world_size_m);
        assert!(count >= 3, "expected shoreline + depth contour rings, got {count}");
        let parsed = parse_json(&geojson).expect("flood_zones.geojson must be valid JSON");
        assert_eq!(
            parsed.get("type").and_then(JsonVal::as_str),
            Some("FeatureCollection")
        );
        let props = parsed.get("properties").unwrap();
        assert_eq!(props.get("mode").and_then(JsonVal::as_str), Some("lake"));
        assert!(props.get("total_volume_m3").and_then(JsonVal::as_f64).unwrap_or(0.0) > 500_000.0);
        let feats = parsed.get("features").and_then(JsonVal::as_array).unwrap();
        assert_eq!(feats.len(), count);
    }

    #[test]
    fn scatter_geojson_encodes_valid_3d_points_and_pcg_properties() {
        let pts = vec![
            PcgPointInstance {
                x_m: 120.5,
                y_m: 340.25,
                z_m: 412.75,
                normal: [0.0, 1.0, 0.0],
                slope_deg: 0.0,
                scale: 1.12,
                yaw_deg: 135.5,
                tag: "trees".into(),
            },
            PcgPointInstance {
                x_m: 260.0,
                y_m: 510.0,
                z_m: 388.5,
                normal: [0.1, 0.99, 0.1],
                slope_deg: 8.1,
                scale: 0.88,
                yaw_deg: 42.0,
                tag: "boulders".into(),
            },
        ];
        let text = encode_scatter_geojson(&pts, 1000.0);
        let parsed = parse_json(&text).expect("scatter.geojson must parse as valid RFC 8259 JSON");
        assert_eq!(
            parsed.get("type").and_then(JsonVal::as_str),
            Some("FeatureCollection")
        );
        let feats = parsed.get("features").and_then(JsonVal::as_array).unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(
            feats[0].get("properties").and_then(|p| p.get("tag")).and_then(JsonVal::as_str),
            Some("trees")
        );
    }
}
