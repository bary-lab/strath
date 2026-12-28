//! Pure-Rust zero-bloat industrial asset, DEM, and image importers & exporters.

pub mod dem;
pub mod geojson;
pub mod html;
pub mod mesh;
pub mod png;
pub mod raster;
pub mod tiles;

use crate::dsl::TerrainPackage;
use crate::hydrology::compute_watersheds;
use std::path::Path;

/// Shared full asset-bundle exporter used by both CLI (`strath build --export-all`) and MCP (`strath_export`).
/// Writes 16-bit PNG, `.r16`, Unity `.raw`, Float32 `.exr`, GeoTIFF `.tif`, ESRI `.asc`, PBR maps,
/// biome splatmaps, scatter CSV, river & contour GeoJSON, `watersheds.json`, watertight LOD0–LOD3
/// `.glb`, embedded-PBR `terrain_pbr_lod0.glb`, `.obj`, and `.usda`.
/// Returns `[lod0_verts, lod0_tris, lod1_tris, lod2_tris, lod3_tris]`.
#[inline(never)]
pub fn export_full_bundle(
    dir: &Path,
    pkg: &TerrainPackage,
    lod_err: f32,
    contour_interval_opt: Option<f32>,
    include_height16_png: bool,
    verify_lod: bool,
) -> Result<[usize; 5], String> {
    #[inline(never)]
    fn wr(dir: &Path, name: &str, r: std::io::Result<()>) -> Result<(), String> {
        r.map_err(|e| format!("failed to write `{}`: {e}", dir.join(name).display()))
    }

    if include_height16_png {
        wr(dir, "height16.png", raster::write_heightmap_png(&dir.join("height16.png"), &pkg.field))?;
    }
    wr(dir, "height16.r16", raster::write_r16(&dir.join("height16.r16"), &pkg.field))?;
    wr(dir, "height16_unity.raw", raster::write_unity_raw(&dir.join("height16_unity.raw"), &pkg.field))?;
    wr(dir, "height32.exr", raster::write_exr(&dir.join("height32.exr"), &pkg.field))?;
    wr(dir, "height32.tif", raster::write_geotiff(&dir.join("height32.tif"), &pkg.field))?;
    wr(dir, "height32.asc", raster::write_esri_asc(&dir.join("height32.asc"), &pkg.field))?;
    wr(dir, "normal.png", raster::write_normal_map_png(&dir.join("normal.png"), &pkg.field))?;
    wr(dir, "albedo.png", raster::write_albedo_png(&dir.join("albedo.png"), &pkg.field, &pkg.biomes))?;
    wr(dir, "orm.png", raster::write_orm_png(&dir.join("orm.png"), &pkg.field, &pkg.biomes))?;
    wr(dir, "erosion_masks.png", raster::write_erosion_masks_png(&dir.join("erosion_masks.png"), &pkg.field, &pkg.biomes))?;
    wr(dir, "splat0.png", raster::write_splatmaps(&dir.join("splat0.png"), &dir.join("splat1.png"), &pkg.biomes))?;
    wr(dir, "scatter.csv", raster::write_scatter_csv(&dir.join("scatter.csv"), &pkg.scatter))?;
    wr(dir, "rivers.geojson", raster::write_rivers_geojson(&dir.join("rivers.geojson"), &pkg.hydrology.rivers, &pkg.field))?;

    let (lo_e, hi_e) = pkg.field.elevation_range();
    let default_ci = if (hi_e - lo_e) > 1600.0 { 100.0 } else { 50.0 };
    let ci = contour_interval_opt.unwrap_or(default_ci).max(1.0);
    wr(
        dir,
        "contours.geojson",
        geojson::export_contours_geojson(&dir.join("contours.geojson"), &pkg.field, ci).map(|_| ()),
    )?;
    wr(
        dir,
        "watersheds.json",
        std::fs::write(dir.join("watersheds.json"), compute_watersheds(&pkg.field, 16).to_json()),
    )?;

    let [mesh0, mesh1, mesh2, mesh3] = mesh::build_rtin_lod_pyramid(&pkg.field, lod_err, 513, true);
    for (lvl, m) in [&mesh0, &mesh1, &mesh2, &mesh3].iter().enumerate() {
        if verify_lod {
            m.verify_watertight()
                .map_err(|e| format!("LOD{lvl} watertight check failed: {e}"))?;
        }
        let fname = format!("terrain_lod{lvl}.glb");
        wr(dir, &fname, mesh::write_glb(&dir.join(&fname), m))?;
    }
    wr(
        dir,
        "terrain_pbr_lod0.glb",
        mesh::write_glb_textured(&dir.join("terrain_pbr_lod0.glb"), &mesh0, &pkg.field, &pkg.biomes),
    )?;
    wr(dir, "terrain_lod0.obj", mesh::write_obj(&dir.join("terrain_lod0.obj"), &mesh0))?;
    wr(dir, "terrain_lod0.usda", mesh::write_usda(&dir.join("terrain_lod0.usda"), &mesh0))?;

    Ok([
        mesh0.vertex_count(),
        mesh0.triangle_count(),
        mesh1.triangle_count(),
        mesh2.triangle_count(),
        mesh3.triangle_count(),
    ])
}
