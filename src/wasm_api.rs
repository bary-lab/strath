//! Zero-file-I/O pure in-memory public API designed for browser `wasm32-unknown-unknown`,
//! embedded sandboxes, and headless Rust host integrations.
//!
//! Every function operates strictly on `&str` / `&[u8]` -> `Result<String | Vec<u8>, String>`
//! with zero filesystem calls, zero `unsafe`, and zero panics on malformed user input.

use crate::dsl::{
    benchmark_pipeline, execute_pipeline, format_pipeline_dsl, inspect_pipeline,
    ir_json_to_pipeline, parse_dsl, pipeline_to_ir_json, preset_dsl,
};
use crate::eval::{
    LosLinkConfig, analyze_los_link, compute_terrain_diff, evaluate_terrain, extract_profile,
};
use crate::gpu::ComputeBackend;
use crate::io::mesh::{
    build_rtin_lod_mesh, encode_glb_textured, encode_terrain_usda, encode_web_tile_json,
};
use crate::io::png::encode_rgb8_png;
use crate::io::raster::{encode_albedo_png, encode_normal_map_png, encode_orm_png};
use crate::io::tiles::{TileGridConfig, split_heightmap_tiles};
use crate::json::escape_json_str;
use crate::render::{AerialConfig, LightingPreset, render_aerial, render_volumetric};

fn resolve_dsl_source(dsl_or_preset: &str, resolution: usize, seed: Option<u32>) -> Result<String, String> {
    let trimmed = dsl_or_preset.trim();
    if trimmed.is_empty() {
        return Err("empty DSL or preset name".into());
    }
    if let Some(p) = preset_dsl(trimmed, resolution.clamp(32, 4096), seed) {
        return Ok(p);
    }
    Ok(trimmed.to_string())
}

/// Generates a terrain world purely in memory from a preset name or pipeline DSL, evaluates
/// geomorphology & open-world playability, and returns a structured JSON report.
pub fn generate_and_eval_json(
    dsl_or_preset: &str,
    resolution: usize,
    seed: Option<u32>,
) -> Result<String, String> {
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, seed)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;
    let eval = evaluate_terrain(&pkg.field);
    let (lo, hi) = pkg.field.elevation_range();
    let flood_json = match &pkg.flood {
        Some(fl) => format!(
            "{{\"mode\":\"{}\",\"total_volume_m3\":{:.2},\"flooded_area_pct\":{:.2},\"max_depth_m\":{:.2}}}",
            fl.mode.name(),
            fl.total_volume_m3,
            fl.flooded_area_pct,
            fl.max_depth_m
        ),
        None => "null".to_string(),
    };
    let twi_json = match &pkg.twi {
        Some(t) => format!(
            "{{\"mean_twi\":{:.3},\"p95_twi\":{:.3},\"wetland_area_pct\":{:.2}}}",
            t.mean_twi, t.p95_twi, t.wetland_area_pct
        ),
        None => "null".to_string(),
    };
    let insol_json = match &pkg.insolation {
        Some(ins) => format!(
            "{{\"mean_kwh\":{:.3},\"max_kwh\":{:.3},\"shadowed_pct\":{:.2}}}",
            ins.mean_kwh, ins.max_kwh, ins.shadowed_pct
        ),
        None => "null".to_string(),
    };
    let wind_json = match &pkg.wind_exposure {
        Some(we) => format!(
            "{{\"mean_sx_deg\":{:.3},\"exposed_pct\":{:.2},\"sheltered_pct\":{:.2}}}",
            we.mean_sx_deg, we.exposed_pct, we.sheltered_pct
        ),
        None => "null".to_string(),
    };
    let tpi_json = match &pkg.tpi {
        Some(t) => format!(
            "{{\"mean_tri\":{:.3},\"tpi_std\":{:.3},\"ridge_pct\":{:.2},\"valley_pct\":{:.2}}}",
            t.mean_tri, t.tpi_std, t.ridge_pct, t.valley_pct
        ),
        None => "null".to_string(),
    };
    let wildfire_json = match &pkg.wildfire {
        Some(wf) => format!(
            "{{\"mean_hazard\":{:.3},\"high_risk_pct\":{:.2},\"extreme_risk_pct\":{:.2}}}",
            wf.mean_hazard, wf.high_risk_pct, wf.extreme_risk_pct
        ),
        None => "null".to_string(),
    };
    let rusle_json = match &pkg.rusle {
        Some(r) => format!(
            "{{\"mean_loss_t_ha_yr\":{:.3},\"max_loss_t_ha_yr\":{:.3},\"severe_erosion_pct\":{:.2}}}",
            r.mean_loss_t_ha_yr, r.max_loss_t_ha_yr, r.severe_erosion_pct
        ),
        None => "null".to_string(),
    };
    let svf_json = match &pkg.svf {
        Some(s) => format!(
            "{{\"mean_svf\":{:.4},\"min_svf\":{:.4},\"enclosed_pct\":{:.2}}}",
            s.mean_svf, s.min_svf, s.enclosed_pct
        ),
        None => "null".to_string(),
    };
    let openness_json = match &pkg.openness {
        Some(o) => format!(
            "{{\"mean_pos_deg\":{:.3},\"mean_neg_deg\":{:.3}}}",
            o.mean_pos_deg, o.mean_neg_deg
        ),
        None => "null".to_string(),
    };
    let curv_zt_json = match &pkg.curvature_zt {
        Some(c) => format!(
            "{{\"kind\":\"{}\",\"mean_curv\":{:.6},\"std_curv\":{:.6},\"convex_pct\":{:.2},\"concave_pct\":{:.2}}}",
            c.kind.name(),
            c.mean_curv,
            c.std_curv,
            c.convex_pct,
            c.concave_pct
        ),
        None => "null".to_string(),
    };
    let mv_json = match &pkg.multi_viewshed {
        Some(mv) => format!(
            "{{\"observers\":{},\"coverage_pct\":{:.2},\"blind_spot_pct\":{:.2},\"overlap_pct\":{:.2}}}",
            mv.observers, mv.coverage_pct, mv.blind_spot_pct, mv.overlap_pct
        ),
        None => "null".to_string(),
    };
    let sd_json = match &pkg.stream_distance {
        Some(sd) => format!(
            "{{\"mean_dist_m\":{:.2},\"riparian_pct\":{:.2},\"stream_cells\":{}}}",
            sd.mean_dist_m, sd.riparian_pct, sd.stream_cells
        ),
        None => "null".to_string(),
    };
    let hs_json = match &pkg.hillshade {
        Some(hs) => format!(
            "{{\"mode\":\"{}\",\"mean_shade\":{:.4},\"std_shade\":{:.4},\"shadowed_pct\":{:.2}}}",
            hs.mode.name(),
            hs.mean_shade,
            hs.std_shade,
            hs.shadowed_pct
        ),
        None => "null".to_string(),
    };
    let suit_json = match &pkg.suitability {
        Some(su) => {
            let cands: Vec<String> = su
                .candidates
                .iter()
                .map(|c| {
                    format!(
                        "{{\"x_m\":{:.1},\"y_m\":{:.1},\"elev_m\":{:.2},\"score\":{:.4}}}",
                        c.x_m, c.y_m, c.elev_m, c.score
                    )
                })
                .collect();
            format!(
                "{{\"suitable_pct\":{:.2},\"suitable_area_km2\":{:.4},\"excluded_pct\":{:.2},\"candidates\":[{}]}}",
                su.suitable_pct,
                su.suitable_area_km2,
                su.excluded_pct,
                cands.join(",")
            )
        }
        None => "null".to_string(),
    };
    let av_json = match &pkg.avalanche {
        Some(av) => format!(
            "{{\"release_pct\":{:.2},\"runout_pct\":{:.2},\"high_hazard_pct\":{:.2}}}",
            av.release_pct, av.runout_pct, av.high_hazard_pct
        ),
        None => "null".to_string(),
    };
    let spi_json = match &pkg.spi {
        Some(sp) => format!(
            "{{\"mean_spi\":{:.2},\"p95_spi\":{:.2},\"high_incision_pct\":{:.2}}}",
            sp.mean_spi, sp.p95_spi, sp.high_incision_pct
        ),
        None => "null".to_string(),
    };
    let vrm_json = match &pkg.vrm {
        Some(v) => format!(
            "{{\"mean_vrm\":{:.5},\"max_vrm\":{:.5},\"rugged_pct\":{:.2}}}",
            v.mean_vrm, v.max_vrm, v.rugged_pct
        ),
        None => "null".to_string(),
    };
    let aspect_json = match &pkg.aspect {
        Some(a) => format!(
            "{{\"north_pct\":{:.2},\"east_pct\":{:.2},\"south_pct\":{:.2},\"west_pct\":{:.2},\"flat_pct\":{:.2}}}",
            a.north_pct, a.east_pct, a.south_pct, a.west_pct, a.flat_pct
        ),
        None => "null".to_string(),
    };
    let alpine_json = match &pkg.alpine_zones {
        Some(z) => format!(
            "{{\"lowland_pct\":{:.2},\"montane_pct\":{:.2},\"subalpine_pct\":{:.2},\"alpine_pct\":{:.2},\"nival_pct\":{:.2}}}",
            z.lowland_pct, z.montane_pct, z.subalpine_pct, z.alpine_pct, z.nival_pct
        ),
        None => "null".to_string(),
    };
    let prom_json = match &pkg.prominence {
        Some(p) => {
            let pks: Vec<String> = p
                .top_peaks
                .iter()
                .map(|pk| {
                    format!(
                        "{{\"x_m\":{:.1},\"y_m\":{:.1},\"elev_m\":{:.2},\"prominence_m\":{:.2}}}",
                        pk.x_m, pk.y_m, pk.elev_m, pk.prominence_m
                    )
                })
                .collect();
            format!(
                "{{\"peak_count\":{},\"top_peaks\":[{}]}}",
                p.peak_count,
                pks.join(",")
            )
        }
        None => "null".to_string(),
    };
    let trav_json = match &pkg.traversability {
        Some(t) => format!(
            "{{\"traversable_pct\":{:.2},\"mean_mobility\":{:.4},\"blocked_water_pct\":{:.2},\"blocked_slope_pct\":{:.2}}}",
            t.traversable_pct, t.mean_mobility, t.blocked_water_pct, t.blocked_slope_pct
        ),
        None => "null".to_string(),
    };
    let ridges_json = match &pkg.ridges {
        Some(r) => format!(
            "{{\"mean_ridge\":{:.4},\"max_curvature\":{:.5},\"ridge_pct\":{:.2}}}",
            r.mean_ridge, r.max_curvature, r.ridge_pct
        ),
        None => "null".to_string(),
    };
    let snowline_json = match &pkg.snowline {
        Some(sl) => format!(
            "{{\"snow_cover_pct\":{:.2},\"mean_snow\":{:.4},\"effective_snowline_m\":{:.2}}}",
            sl.snow_cover_pct, sl.mean_snow, sl.effective_snowline_m
        ),
        None => "null".to_string(),
    };
    let biome_idx_json = match &pkg.biome_index {
        Some(bi) => format!(
            "{{\"mean_fertility\":{:.4},\"vegetated_pct\":{:.2},\"barren_pct\":{:.2}}}",
            bi.mean_fertility, bi.vegetated_pct, bi.barren_pct
        ),
        None => "null".to_string(),
    };
    let lava_json: Vec<String> = pkg
        .lava_flows
        .iter()
        .map(|l| {
            format!(
                "{{\"vent_m\":[{:.1},{:.1}],\"added_volume_m3\":{:.1},\"max_thickness_m\":{:.2},\"covered_area_km2\":{:.4},\"runout_m\":{:.1},\"covered_cells\":{}}}",
                l.vent_m[0],
                l.vent_m[1],
                l.added_volume_m3,
                l.max_thickness_m,
                l.covered_area_km2,
                l.runout_m,
                l.covered_cells
            )
        })
        .collect();
    let pads_json: Vec<String> = pkg
        .graded_pads
        .iter()
        .map(|p| {
            format!(
                "{{\"center_m\":[{:.1},{:.1}],\"elevation_m\":{:.3},\"balanced\":{},\"cut_m3\":{:.2},\"fill_m3\":{:.2},\"net_m3\":{:.2},\"graded_cells\":{}}}",
                p.center_m[0],
                p.center_m[1],
                p.elevation_m,
                p.balanced,
                p.cut_m3,
                p.fill_m3,
                p.net_m3,
                p.graded_cells
            )
        })
        .collect();
    let corr_json: Vec<String> = pkg
        .corridors
        .iter()
        .map(|c| {
            format!(
                "{{\"mode\":\"{}\",\"length_m\":{:.2},\"cut_m3\":{:.2},\"fill_m3\":{:.2},\"net_m3\":{:.2},\"modified_cells\":{}}}",
                c.mode.name(),
                c.length_m,
                c.cut_m3,
                c.fill_m3,
                c.net_m3,
                c.modified_cells
            )
        })
        .collect();
    let area_km2 = ((pkg.field.scale.world_size_m.max(1.0) as f64)
        * (pkg.field.scale.world_size_m.max(1.0) as f64))
        / 1_000_000.0;
    let pcg_scatter_json = format!(
        "{{\"count\":{},\"density_per_km2\":{:.2}}}",
        pkg.pcg_points.len(),
        pkg.pcg_points.len() as f64 / area_km2
    );
    Ok(format!(
        concat!(
            "{{\n",
            "  \"status\": \"ok\",\n",
            "  \"resolution\": [{}, {}],\n",
            "  \"theme\": \"{}\",\n",
            "  \"backend\": \"{}\",\n",
            "  \"used_gpu\": {},\n",
            "  \"elevation_m\": [{:.2}, {:.2}],\n",
            "  \"rivers\": {},\n",
            "  \"waterfalls\": {},\n",
            "  \"roads\": {},\n",
            "  \"graded_pads\": [{}],\n",
            "  \"corridors\": [{}],\n",
            "  \"pcg_scatter\": {},\n",
            "  \"masks\": {},\n",
            "  \"volumetric_features\": {},\n",
            "  \"flood\": {},\n",
            "  \"twi\": {},\n",
            "  \"insolation\": {},\n",
            "  \"wind_exposure\": {},\n",
            "  \"tpi\": {},\n",
            "  \"wildfire\": {},\n",
            "  \"rusle\": {},\n",
            "  \"svf\": {},\n",
            "  \"openness\": {},\n",
            "  \"curvature_zt\": {},\n",
            "  \"multi_viewshed\": {},\n",
            "  \"stream_distance\": {},\n",
            "  \"hillshade\": {},\n",
            "  \"suitability\": {},\n",
            "  \"avalanche\": {},\n",
            "  \"spi\": {},\n",
            "  \"vrm\": {},\n",
            "  \"aspect\": {},\n",
            "  \"alpine_zones\": {},\n",
            "  \"prominence\": {},\n",
            "  \"traversability\": {},\n",
            "  \"ridges\": {},\n",
            "  \"snowline\": {},\n",
            "  \"biome\": {},\n",
            "  \"lava_flows\": [{}],\n",
            "  \"eval\": {}\n",
            "}}"
        ),
        pkg.field.width,
        pkg.field.height,
        pkg.theme.name(),
        escape_json_str(&pkg.backend_name),
        pkg.used_gpu,
        lo,
        hi,
        pkg.hydrology.rivers.len(),
        pkg.hydrology.waterfalls.len(),
        pkg.roads.len(),
        pads_json.join(","),
        corr_json.join(","),
        pcg_scatter_json,
        pkg.masks.len(),
        pkg.volumetric_features.len(),
        flood_json,
        twi_json,
        insol_json,
        wind_json,
        tpi_json,
        wildfire_json,
        rusle_json,
        svf_json,
        openness_json,
        curv_zt_json,
        mv_json,
        sd_json,
        hs_json,
        suit_json,
        av_json,
        spi_json,
        vrm_json,
        aspect_json,
        alpine_json,
        prom_json,
        trav_json,
        ridges_json,
        snowline_json,
        biome_idx_json,
        lava_json.join(","),
        eval.to_json()
    ))
}

/// Instantly inspects a preset name or pipeline DSL without running simulation, returning JSON
/// diagnostics (GPU fusion batches, mask graph dependencies, token count, estimated RAM/VRAM).
pub fn inspect_dsl_json(dsl_or_preset: &str, resolution: Option<usize>) -> Result<String, String> {
    let base_res = resolution.unwrap_or(512).clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, base_res, None)?;
    let pipe = parse_dsl(&src)?;
    Ok(inspect_pipeline(&pipe, resolution).to_json())
}

/// Formats a `.strath` pipeline DSL string purely in memory (WASM-safe, zero file I/O) and
/// returns an RFC 8259 JSON envelope containing `changed`, `stage_count`, and canonical `formatted`.
pub fn strath_format_dsl_json(dsl: &str) -> Result<String, String> {
    let formatted = format_pipeline_dsl(dsl)?;
    let pipe = parse_dsl(&formatted)?;
    let changed = formatted != dsl;
    Ok(format!(
        "{{\"status\":\"ok\",\"changed\":{},\"stage_count\":{},\"formatted\":\"{}\"}}",
        changed,
        pipe.stages.len(),
        escape_json_str(&formatted)
    ))
}

/// Converts a `.strath` pipeline DSL string (or built-in preset name) into lossless JSON Pipeline
/// IR purely in memory (WASM-safe, zero file I/O).
pub fn strath_dsl_to_ir_json(dsl_or_preset: &str) -> Result<String, String> {
    let src = resolve_dsl_source(dsl_or_preset, 512, None)?;
    pipeline_to_ir_json(&src)
}

/// Converts a lossless JSON Pipeline IR string back into canonical formatted `.strath` DSL purely
/// in memory, returning an RFC 8259 JSON envelope `{status, stage_count, dsl}`.
pub fn strath_ir_to_dsl_json(ir_json: &str) -> Result<String, String> {
    let dsl = ir_json_to_pipeline(ir_json)?;
    let pipe = parse_dsl(&dsl)?;
    Ok(format!(
        "{{\"status\":\"ok\",\"stage_count\":{},\"dsl\":\"{}\"}}",
        pipe.stages.len(),
        escape_json_str(&dsl)
    ))
}

/// Runs two terrain DSL pipelines purely in memory and computes exact civil-engineering Cut/Fill
/// earthwork volumes (m³), elevation deltas, walkability delta, and score delta as JSON.
pub fn diff_dsl_json(before_dsl: &str, after_dsl: &str, resolution: usize) -> Result<String, String> {
    let res = resolution.clamp(32, 4096);
    let src_a = resolve_dsl_source(before_dsl, res, None)?;
    let src_b = resolve_dsl_source(after_dsl, res, None)?;
    let pipe_a = parse_dsl(&src_a)?;
    let pipe_b = parse_dsl(&src_b)?;
    let pkg_a = execute_pipeline(&pipe_a, ComputeBackend::Auto, Some(res))?;
    let pkg_b = execute_pipeline(&pipe_b, ComputeBackend::Auto, Some(res))?;
    let diff = compute_terrain_diff(&pkg_a.field, &pkg_b.field)?;
    Ok(diff.to_json())
}

/// Generates a terrain world in memory and renders a 3D aerial preview (automatically using
/// 3D volumetric SDF sphere-tracing when overhangs/arches/caves are present), returning raw PNG bytes.
pub fn render_aerial_png_bytes(
    dsl_or_preset: &str,
    resolution: usize,
    width: usize,
    height: usize,
    lighting: Option<&str>,
) -> Result<Vec<u8>, String> {
    let res = resolution.clamp(32, 4096);
    let rw = width.clamp(64, 2560);
    let rh = height.clamp(64, 1440);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;

    let mut acfg = AerialConfig::for_theme(pkg.theme, rw, rh);
    if let Some(raw_l) = lighting {
        let preset = LightingPreset::from_name(raw_l).ok_or_else(|| {
            format!(
                "unknown lighting preset `{raw_l}` (expected: golden_hour, noon, alpenglow, overcast)"
            )
        })?;
        acfg.apply_lighting_preset(preset);
    }

    let rgb = if !pkg.volumetric_features.is_empty() {
        render_volumetric(&pkg.field, &pkg.biomes, &pkg.volumetric_features, acfg)
    } else {
        render_aerial(&pkg.field, &pkg.biomes, acfg)
    };
    Ok(encode_rgb8_png(rw, rh, &rgb))
}

/// Generates a terrain world in memory, builds a watertight RTIN LOD0 mesh, bakes PBR Albedo,
/// Tangent-Space Normal, and ORM PNGs, and returns a self-contained binary glTF 2.0 `.glb` buffer.
pub fn export_textured_glb_bytes(
    dsl_or_preset: &str,
    resolution: usize,
    lod_error_m: f32,
) -> Result<Vec<u8>, String> {
    if !lod_error_m.is_finite() || lod_error_m <= 0.0 {
        return Err("`lod_error_m` must be finite and > 0".into());
    }
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;

    let mesh = build_rtin_lod_mesh(&pkg.field, lod_error_m, 513);
    mesh.verify_watertight()?;
    let albedo = encode_albedo_png(&pkg.field, &pkg.biomes);
    let normal = encode_normal_map_png(&pkg.field);
    let orm = encode_orm_png(&pkg.field, &pkg.biomes);
    Ok(encode_glb_textured(&mesh, &albedo, &normal, &orm))
}

/// Generates a terrain world in memory, builds a watertight RTIN LOD0 mesh, and returns a compact
/// browser-ready quantized terrain tile JSON string (`u16` positions + indices + bbox + elevation).
pub fn export_web_tile_json_str(
    dsl_or_preset: &str,
    resolution: usize,
    lod_error_m: f32,
) -> Result<String, String> {
    if !lod_error_m.is_finite() || lod_error_m <= 0.0 {
        return Err("`lod_error_m` must be finite and > 0".into());
    }
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;
    let mesh = build_rtin_lod_mesh(&pkg.field, lod_error_m, 513);
    mesh.verify_watertight()?;
    Ok(encode_web_tile_json(&mesh))
}

/// Generates a terrain world in memory, builds a watertight RTIN LOD0 mesh, and encodes a
/// Pixar OpenUSD `#usda 1.0` ASCII 3D scene (`metersPerUnit = 1.0`, `upAxis = "Y"`,
/// `UsdPreviewSurface` PBR material bindings) with zero file I/O.
pub fn export_terrain_usda_str(
    dsl_or_preset: &str,
    resolution: usize,
    lod_error_m: f32,
) -> Result<String, String> {
    if !lod_error_m.is_finite() || lod_error_m <= 0.0 {
        return Err("`lod_error_m` must be finite and > 0".into());
    }
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;
    let mesh = build_rtin_lod_mesh(&pkg.field, lod_error_m, 513);
    mesh.verify_watertight()?;
    Ok(encode_terrain_usda(
        &mesh,
        "./albedo.png",
        "./normal.png",
        "./orm.png",
    ))
}

/// Generates a terrain world in memory and extracts a longitudinal engineering elevation profile
/// between `from_xy` and `to_xy`, returning RFC 8259 JSON with stations, ascent/descent & max grade.
pub fn extract_profile_json(
    dsl_or_preset: &str,
    resolution: usize,
    from_xy: [f32; 2],
    to_xy: [f32; 2],
    samples: usize,
) -> Result<String, String> {
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;
    let prof = extract_profile(&pkg.field, from_xy, to_xy, samples)?;
    Ok(prof.to_json())
}

/// Generates a terrain world in memory and runs ITU-R First Fresnel Zone RF/drone Line-of-Sight
/// link analysis between `from_xy` and `to_xy`, returning RFC 8259 JSON.
pub fn analyze_los_link_json(
    dsl_or_preset: &str,
    resolution: usize,
    from_xy: [f32; 2],
    to_xy: [f32; 2],
    cfg: LosLinkConfig,
) -> Result<String, String> {
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;
    let rep = analyze_los_link(&pkg.field, from_xy, to_xy, cfg)?;
    Ok(rep.to_json())
}

/// Executes a terrain DSL pipeline or preset in memory and returns a per-operator timing
/// benchmark profile (`ms`, `%` share, and `throughput_mpix_s`) as RFC 8259 JSON.
pub fn bench_dsl_json(dsl_or_preset: &str, resolution: usize) -> Result<String, String> {
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let rep = benchmark_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;
    Ok(rep.to_json())
}

/// Generates a terrain world in memory and splits it into a seamless `grid_x × grid_y` 16-bit
/// world tile set with 1-pixel shared borders, returning `tiles_manifest.json`.
pub fn export_world_tiles_manifest_json(
    dsl_or_preset: &str,
    resolution: usize,
    grid_x: usize,
    grid_y: usize,
) -> Result<String, String> {
    if !(1..=32).contains(&grid_x) || !(1..=32).contains(&grid_y) {
        return Err(format!("tile grid `{grid_x}x{grid_y}` out of range [1..=32]"));
    }
    let res = resolution.clamp(32, 4096);
    let src = resolve_dsl_source(dsl_or_preset, res, None)?;
    let pipe = parse_dsl(&src)?;
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(res))?;
    let grid = split_heightmap_tiles(&pkg.field, TileGridConfig { grid_x, grid_y })?;
    Ok(grid.manifest_json())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{JsonVal, parse_json};

    #[test]
    fn wasm_in_memory_apis_generate_inspect_diff_render_and_export_glb() {
        let insp = inspect_dsl_json("alpine", Some(256)).unwrap();
        let ip = parse_json(&insp).unwrap();
        assert_eq!(ip.get("gpu_erosion_ops").and_then(JsonVal::as_f64), Some(5.0));

        let generated = generate_and_eval_json("alpine", 64, Some(42)).unwrap();
        let gp = parse_json(&generated).unwrap();
        assert_eq!(gp.get("status").and_then(JsonVal::as_str), Some("ok"));
        let ev = gp.get("eval").unwrap();
        assert!(ev.get("score").is_some());
        let hi = ev.get("hypsometric_integral").and_then(JsonVal::as_f64).unwrap_or(-1.0);
        assert!((0.0..=1.0).contains(&hi), "expected HI in [0, 1], got {hi}");
        assert!(matches!(
            ev.get("geological_stage").and_then(JsonVal::as_str),
            Some("youthful" | "mature" | "old")
        ));
        assert!(ev.get("hypsometric_curve").is_some());

        let dsl_a = "world res=64 size=1024 max_h=800 sea=0 | ridged freq=1.6 oct=4 amp=500 mode=replace | hydro fill_lakes=false";
        let dsl_b = "world res=64 size=1024 max_h=800 sea=0 | ridged freq=1.6 oct=4 amp=500 mode=replace | stamp_plateau cx=0.5 cy=0.5 radius=160 falloff=60 elev=350 | hydro fill_lakes=false";
        let diff = diff_dsl_json(dsl_a, dsl_b, 64).unwrap();
        let dp = parse_json(&diff).unwrap();
        let total_work = dp.get("cut_volume_m3").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + dp.get("fill_volume_m3").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(total_work > 1000.0);

        let png = render_aerial_png_bytes(dsl_a, 64, 128, 72, Some("alpenglow")).unwrap();
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 256);

        let glb = export_textured_glb_bytes(dsl_a, 64, 8.0).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        assert!(glb.len() > 1024);

        let web_tile = export_web_tile_json_str(dsl_a, 64, 8.0).unwrap();
        let wp = parse_json(&web_tile).unwrap();
        assert_eq!(wp.get("format").and_then(JsonVal::as_str), Some("strath_web_tile_v1"));
        assert!(wp.get("triangle_count").and_then(JsonVal::as_f64).unwrap_or(0.0) >= 8.0);
    }

    #[test]
    fn wasm_apis_reject_malformed_inputs_without_panicking() {
        assert!(generate_and_eval_json("", 64, None).is_err());
        assert!(generate_and_eval_json("world res=64 | unknown_op foo=1", 64, None).is_err());
        assert!(inspect_dsl_json("   ", None).is_err());
        assert!(diff_dsl_json("world res=64 | bad_op", "alpine", 64).is_err());
        assert!(render_aerial_png_bytes("alpine", 64, 96, 64, Some("neon_disco")).is_err());
        assert!(export_textured_glb_bytes("alpine", 64, 0.0).is_err());
        assert!(export_textured_glb_bytes("alpine", 64, f32::NAN).is_err());
        assert!(export_web_tile_json_str("alpine", 64, -1.0).is_err());
    }

    #[test]
    fn wasm_api_supports_mask_flood_and_returns_valid_eval() {
        let dsl = "\
world res=64 size=1280 max_h=900 sea=0 seed=59
| volcano cx=0.5 cy=0.5 radius=0.35 height=700 crater=0.30 depth=0.45
| mask_flood mode=lake out=caldera_flood
| hydro fill_lakes=false
| biome theme=volcanic
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        assert_eq!(parsed.get("status").and_then(JsonVal::as_str), Some("ok"));
        let fl = parsed.get("flood").expect("flood telemetry must be present");
        assert_eq!(fl.get("mode").and_then(JsonVal::as_str), Some("lake"));
        assert!(fl.get("total_volume_m3").and_then(JsonVal::as_f64).unwrap_or(0.0) > 10_000.0);
        assert!(fl.get("max_depth_m").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
    }

    #[test]
    fn wasm_api_supports_mask_twi_and_returns_wetland_metrics() {
        let dsl = "\
world res=64 size=2048 max_h=1200 sea=0 seed=60
| ridged freq=1.6 oct=5 sharp=2.1 amp=1000 mode=replace
| mask_twi min_slope=0.01 wetland=7.5 out=twi_mask
| hydro fill_lakes=false
| biome theme=highland
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let twi = parsed.get("twi").expect("twi telemetry must be present");
        let mean = twi.get("mean_twi").and_then(JsonVal::as_f64).unwrap_or(0.0);
        let p95 = twi.get("p95_twi").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(mean > 1.0 && p95 > mean, "unexpected TWI stats: mean={mean} p95={p95}");
    }

    #[test]
    fn wasm_api_supports_clear_sky_insolation_kwh_and_seasons() {
        let dsl = "\
world res=64 size=2048 max_h=1400 sea=0 seed=61
| ridged freq=1.5 oct=5 sharp=2.1 amp=1200 mode=replace
| mask_insolation latitude=45 season=summer samples=13 out=insolation_mask
| hydro fill_lakes=false
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let ins = parsed.get("insolation").expect("insolation telemetry must be present");
        let mean_kwh = ins.get("mean_kwh").and_then(JsonVal::as_f64).unwrap_or(0.0);
        let max_kwh = ins.get("max_kwh").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(
            mean_kwh > 2.0 && max_kwh >= mean_kwh,
            "expected physical kWh/m^2/day stats, got mean={mean_kwh} max={max_kwh}"
        );
    }

    #[test]
    fn wasm_api_supports_grade_pad_balanced_and_wind_exposure() {
        let dsl = "\
world res=64 size=1280 max_h=1200 sea=0 seed=62
| ridged freq=1.4 oct=5 sharp=2.0 amp=900 mode=replace
| grade_pad x=0.5 y=0.5 width=200 length=160 angle=15 elev=balanced cut_slope=1.5 fill_slope=2.0 blend=15
| mask_wind_exposure azimuth=270 sector=30 max_dist=300 out=wind_mask
| hydro fill_lakes=false
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let pads = parsed
            .get("graded_pads")
            .and_then(JsonVal::as_array)
            .expect("graded_pads must be an array");
        assert_eq!(pads.len(), 1);
        let cut = pads[0].get("cut_m3").and_then(JsonVal::as_f64).unwrap_or(0.0);
        let fill = pads[0].get("fill_m3").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(cut > 1000.0 && fill > 1000.0);
        assert!((cut - fill).abs() / (cut + fill) < 0.02);

        let wind = parsed
            .get("wind_exposure")
            .expect("wind_exposure telemetry must be present");
        assert!(wind.get("mean_sx_deg").and_then(JsonVal::as_f64).is_some());
        assert!(wind.get("exposed_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1.0);
    }

    #[test]
    fn wasm_api_supports_tpi_tri_and_carve_corridor() {
        let dsl = "\
world res=64 size=1600 max_h=1000 sea=0 seed=63
| ridged freq=1.4 oct=5 sharp=2.0 amp=800 mode=replace
| carve_corridor points=[[0.1,0.5],[0.5,0.5],[0.9,0.5]] width=40 depth=15 bank_slope=1.5 mode=carve
| mask_tpi radius=140 mode=both out=tpi_mask
| hydro fill_lakes=false
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let corrs = parsed
            .get("corridors")
            .and_then(JsonVal::as_array)
            .expect("corridors array must exist");
        assert_eq!(corrs.len(), 1);
        assert!(corrs[0].get("cut_m3").and_then(JsonVal::as_f64).unwrap_or(0.0) > 100_000.0);

        let tpi = parsed.get("tpi").expect("tpi telemetry must exist");
        assert!(tpi.get("mean_tri").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1.0);
        assert!(tpi.get("tpi_std").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1.0);
    }

    #[test]
    fn wasm_api_supports_karst_dissolve_and_pcg_scatter_points() {
        let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=64
| fbm freq=1.1 oct=3 amp=120 mode=replace
| normalize min=200 max=320
| karst_dissolve count=16 radius=75 depth=35 steepness=2.5 fissures=0.35 seed=64
| mask_twi min_slope=0.01 out=twi_wet
| scatter_points mask=twi_wet min_dist=28 threshold=0.25 max_slope=35 max_count=400 tag=trees seed=64
| hydro fill_lakes=false
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let pcg = parsed
            .get("pcg_scatter")
            .expect("pcg_scatter telemetry must exist");
        assert!(pcg.get("count").and_then(JsonVal::as_f64).unwrap_or(0.0) >= 20.0);
        assert!(pcg.get("density_per_km2").and_then(JsonVal::as_f64).unwrap_or(0.0) > 10.0);
    }

    #[test]
    fn wasm_api_supports_stratovolcano_and_rothermel_wildfire() {
        let dsl = "\
world res=64 size=3200 max_h=2000 sea=0 seed=65
| volcano x=0.5 y=0.5 radius=1200 height=1600 caldera_ratio=0.22 caldera_depth=350 gullies=16 seed=65
| mask_flood mode=lake out=crater_lake
| mask_wildfire azimuth=270 wind_speed=15 dryness=0.75 out=fire_mask
| hydro fill_lakes=false
| biome theme=volcanic
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let fl = parsed.get("flood").expect("crater lake flood telemetry must exist");
        assert!(fl.get("total_volume_m3").and_then(JsonVal::as_f64).unwrap_or(0.0) > 2_000_000.0);

        let wf = parsed.get("wildfire").expect("wildfire telemetry must exist");
        let mh = wf.get("mean_hazard").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(mh > 0.15 && mh < 0.99, "unexpected mean wildfire hazard {mh}");
        assert!(wf.get("high_risk_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
    }

    #[test]
    fn wasm_api_exports_openusd_usda_and_extracts_longitudinal_profile() {
        let dsl = "\
world res=64 size=1600 max_h=1200 sea=250 seed=66
| ridged freq=1.4 oct=4 sharp=2.0 amp=900 mode=replace
| coastal_erosion sea_level=250 wave_energy=1.2 beach_width=80 cliff_steepness=1.8 iterations=6
| hydro fill_lakes=false
| biome theme=volcanic
";
        let usda = export_terrain_usda_str(dsl, 64, 8.0).unwrap();
        assert!(usda.starts_with("#usda 1.0"));
        assert!(usda.contains("metersPerUnit = 1.0"));
        assert!(usda.contains("UsdPreviewSurface"));

        let prof_json = extract_profile_json(dsl, 64, [0.1, 0.5], [0.9, 0.5], 64).unwrap();
        let parsed = parse_json(&prof_json).unwrap();
        assert_eq!(parsed.get("samples").and_then(JsonVal::as_f64), Some(64.0));
        let hlen = parsed
            .get("horizontal_length_m")
            .and_then(JsonVal::as_f64)
            .unwrap_or(0.0);
        assert!((hlen - 1280.0).abs() < 1.0, "unexpected profile length {hlen}");
        let slen = parsed
            .get("surface_length_3d_m")
            .and_then(JsonVal::as_f64)
            .unwrap_or(0.0);
        assert!(slen >= hlen, "3D surface length must be >= horizontal length");
    }

    #[test]
    fn wasm_api_exports_seamless_world_tiles_manifest_and_runs_river_meander() {
        let dsl = "\
world res=64 size=1600 max_h=800 sea=0 seed=67
| fbm freq=1.0 oct=3 amp=140 mode=replace
| normalize min=160 max=280
| river_meander wavelength=600 amplitude=180 width=55 depth=18 floodplain=180 angle=0 seed=67
| hydro fill_lakes=false
| biome theme=alpine
";
        let manifest = export_world_tiles_manifest_json(dsl, 64, 2, 2).unwrap();
        let parsed = parse_json(&manifest).unwrap();
        assert_eq!(
            parsed.get("shared_border_pixels").and_then(JsonVal::as_f64),
            Some(1.0)
        );
        let tiles = parsed
            .get("tiles")
            .and_then(JsonVal::as_array)
            .expect("tiles array must exist");
        assert_eq!(tiles.len(), 4);
        assert_eq!(tiles[0].get("width").and_then(JsonVal::as_f64), Some(33.0));
        assert_eq!(tiles[0].get("height").and_then(JsonVal::as_f64), Some(33.0));
    }

    #[test]
    fn wasm_api_supports_rusle_soil_erosion_and_sand_dunes() {
        let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=68
| fbm freq=1.0 oct=3 amp=180 mode=replace
| normalize min=60 max=240
| mask_height min=60 max=180 falloff=25 out=basin_floor
| sand_dunes azimuth=270 wavelength=180 height=28 asymmetry=0.72 barchan=0.45 seed=68 mask=basin_floor
| mask_soil_erosion r=250 k=0.28 c=0.15 p=1.0 severe=25 out=rusle_mask
| hydro fill_lakes=false
| biome theme=canyon
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let rusle = parsed.get("rusle").expect("rusle telemetry must exist");
        assert!(
            rusle
                .get("mean_loss_t_ha_yr")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.0)
                > 1.0
        );
        assert!(
            rusle
                .get("max_loss_t_ha_yr")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.0)
                > 25.0
        );
    }

    #[test]
    fn wasm_api_runs_glacial_carve_and_fresnel_los_link_analysis() {
        let dsl = "\
world res=64 size=10000 max_h=1200 sea=0 seed=69
| ridged freq=1.3 oct=4 sharp=2.0 amp=900 mode=replace
| glacial_carve snowline=500 ice_depth=1.2 valley_width=240 depth=80 moraine=0.3 iterations=6
| hydro fill_lakes=false
| biome theme=alpine
";
        let out = analyze_los_link_json(
            dsl,
            64,
            [0.0, 0.5],
            [1.0, 0.5],
            LosLinkConfig {
                tx_height_m: 30.0,
                rx_height_m: 20.0,
                freq_ghz: 2.4,
                earth_curvature: true,
                samples: 257,
            },
        )
        .unwrap();
        let parsed = parse_json(&out).unwrap();
        let f1 = parsed
            .get("max_fresnel_radius_m")
            .and_then(JsonVal::as_f64)
            .unwrap_or(0.0);
        assert!(
            (f1 - 17.666).abs() / 17.666 < 0.001,
            "10 km 2.4 GHz midpoint Fresnel F1 mismatch: {f1}"
        );
        assert!(parsed.get("optical_clear").and_then(JsonVal::as_bool).is_some());
        assert!(parsed.get("fresnel_60_clear").and_then(JsonVal::as_bool).is_some());
    }

    #[test]
    fn wasm_api_supports_zaksek_svf_and_pipeline_benchmark_json() {
        let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=70
| ridged freq=1.4 oct=4 amp=700 mode=replace
| mask_svf azimuths=8 radius=160 out=svf_mask
| hydro fill_lakes=false
| biome theme=alpine
";
        let ev = generate_and_eval_json(dsl, 64, None).unwrap();
        let ev_p = parse_json(&ev).unwrap();
        let svf = ev_p.get("svf").expect("svf telemetry must exist");
        let mean_svf = svf.get("mean_svf").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(mean_svf > 0.3 && mean_svf <= 1.0, "unexpected mean_svf {mean_svf}");

        let bj = bench_dsl_json(dsl, 64).unwrap();
        let bp = parse_json(&bj).unwrap();
        assert!(bp.get("throughput_mpix_s").and_then(JsonVal::as_f64).unwrap_or(0.0) > 0.0);
        let stages = bp
            .get("stages")
            .and_then(JsonVal::as_array)
            .expect("stages array must exist");
        assert!(stages.len() >= 3);
    }

    #[test]
    fn wasm_api_supports_yokoyama_openness_and_mesa_strata() {
        let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=71
| ridged freq=1.4 oct=4 amp=700 mode=replace
| mesa_strata layers=5 caprock=0.75 sharpness=4.0 dip_x=0.04 dip_y=0.0 seed=71
| mask_openness mode=diff radius=180 azimuths=8 out=openness_mask
| hydro fill_lakes=false
| biome theme=canyon
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let op = parsed.get("openness").expect("openness telemetry must exist");
        let mp = op.get("mean_pos_deg").and_then(JsonVal::as_f64).unwrap_or(0.0);
        let mn = op.get("mean_neg_deg").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(mp > 45.0 && mp < 135.0 && mn > 45.0 && mn < 135.0);
    }

    #[test]
    fn wasm_api_supports_zt_curvature_and_impact_crater() {
        let dsl = "\
world res=64 size=2560 max_h=1000 sea=0 seed=72
| fbm freq=0.8 oct=2 amp=20 mode=replace
| normalize min=280 max=300
| impact_crater x=0.5 y=0.5 radius=600 depth=180 rim_height=65 central_peak=0.35 ejecta=0.4 seed=72
| mask_curvature kind=mean gain=1.2 out=curv_mask
| hydro fill_lakes=false
| biome theme=volcanic
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let c = parsed
            .get("curvature_zt")
            .expect("curvature_zt telemetry must exist");
        assert_eq!(c.get("kind").and_then(JsonVal::as_str), Some("mean"));
        assert!(c.get("std_curv").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1e-5);
        assert!(c.get("convex_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
        assert!(c.get("concave_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
    }

    #[test]
    fn wasm_api_supports_multi_viewshed_coverage_and_overlap() {
        let dsl = "\
world res=64 size=2000 max_h=800 sea=0 seed=73
| ridged freq=1.4 oct=4 amp=550 mode=replace
| mask_viewshed_multi points=[[0.2,0.2],[0.8,0.8],[0.5,0.5]] height=35 target_height=2 radius=2500 mode=count out=cov_mask
| hydro fill_lakes=false
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let mv = parsed
            .get("multi_viewshed")
            .expect("multi_viewshed telemetry must exist");
        assert_eq!(mv.get("observers").and_then(JsonVal::as_f64), Some(3.0));
        let cov = mv.get("coverage_pct").and_then(JsonVal::as_f64).unwrap_or(0.0);
        let blind = mv.get("blind_spot_pct").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(cov > 20.0 && cov <= 100.0);
        assert!((cov + blind - 100.0).abs() < 0.05);
    }

    #[test]
    fn wasm_api_supports_distance_to_stream_and_multidirectional_hillshade() {
        let dsl = "\
world res=64 size=1600 max_h=900 sea=0 seed=74
| ridged freq=1.5 oct=4 amp=700 mode=replace
| hydro fill_lakes=false min_flow=40 carve=8
| mask_distance_to_stream flow_threshold=40 max_dist=250 invert=true out=riparian_mask
| mask_hillshade mode=multi azimuth=315 altitude=45 z_factor=1.2 out=shade_mask
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let sd = parsed
            .get("stream_distance")
            .expect("stream_distance telemetry must exist");
        assert!(sd.get("stream_cells").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
        assert!(sd.get("riparian_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
        let hs = parsed
            .get("hillshade")
            .expect("hillshade telemetry must exist");
        assert_eq!(hs.get("mode").and_then(JsonVal::as_str), Some("multi"));
        let ms = hs.get("mean_shade").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(ms > 0.2 && ms < 0.95);
    }

    #[test]
    fn wasm_api_supports_mce_suitability_topk_and_river_delta() {
        let dsl = "\
world res=64 size=1600 max_h=600 sea=0 seed=75
| fbm freq=1.0 oct=3 amp=30 mode=replace
| normalize min=-8 max=12
| river_delta x=0.5 y=0.15 angle=90 spread=65 branches=5 length=850 depth=10 lobe_height=14 sea_level=0 seed=75
| mask_insolation lat=45 samples=5 out=insol
| mask_twi out=twi
| mask_flood mode=surge level=0 out=flood
| mask_suitability weights=\"insol:0.6,twi:-0.4\" max_slope=18 exclude=\"flood\" exclude_thresh=0.1 top_k=3 min_sep=120 out=site_mask
| hydro fill_lakes=false carve=0
| biome theme=highland
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let su = parsed
            .get("suitability")
            .expect("suitability telemetry must exist");
        let cands = su
            .get("candidates")
            .and_then(JsonVal::as_array)
            .expect("candidates array must exist");
        assert!(!cands.is_empty() && cands.len() <= 3);
        let top_score = cands[0].get("score").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!(top_score > 0.2);
    }

    #[test]
    fn wasm_api_supports_slf_avalanche_and_badlands() {
        let dsl = "\
world res=64 size=1600 max_h=2200 sea=0 seed=76
| ridged freq=1.4 oct=4 amp=1800 mode=replace
| normalize min=800 max=2100
| badlands scale=120 depth=40 sharpness=3.0 rills=0.65 seed=76
| mask_avalanche snowline=1200 min_slope=28 max_slope=55 alpha=22 out=av_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let av = parsed
            .get("avalanche")
            .expect("avalanche telemetry must exist");
        assert!(av.get("release_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1.0);
        assert!(av.get("high_hazard_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1.0);
    }

    #[test]
    fn wasm_api_supports_moore_spi_and_viscous_lava_flow() {
        let dsl = "\
world res=64 size=2048 max_h=1800 sea=0 seed=80
| stratovolcano x=0.5 y=0.5 radius=900 height=1400 caldera_ratio=0.18 caldera_depth=220 gullies=12 seed=80
| lava_flow x=0.56 y=0.52 volume=3000000 thickness=18 viscosity=0.55 steps=65 out=lava_mask seed=80
| mask_spi high_thresh=80 out=spi_mask
| hydro fill_lakes=false carve=0
| biome theme=volcanic
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let sp = parsed.get("spi").expect("spi telemetry must exist");
        assert!(sp.get("mean_spi").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1.0);
        assert!(sp.get("p95_spi").and_then(JsonVal::as_f64).unwrap_or(0.0) > 10.0);
        let flows = parsed
            .get("lava_flows")
            .and_then(JsonVal::as_array)
            .expect("lava_flows array must exist");
        assert_eq!(flows.len(), 1);
        assert!(flows[0].get("added_volume_m3").and_then(JsonVal::as_f64).unwrap_or(0.0) > 2_500_000.0);
        assert!(flows[0].get("runout_m").and_then(JsonVal::as_f64).unwrap_or(0.0) > 150.0);
    }

    #[test]
    fn wasm_api_supports_sappington_vrm_and_fault_scarp() {
        let dsl = "\
world res=64 size=1600 max_h=1200 sea=0 seed=82
| ridged freq=1.6 oct=4 amp=900 mode=replace
| fault_scarp x0=0.1 y0=0.5 x1=0.9 y1=0.5 throw=90 strike_slip=100 width=40 seed=82
| mask_vrm radius=40 threshold=0.04 out=vrm_mask
| hydro fill_lakes=false carve=0
| biome theme=canyon
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let v = parsed.get("vrm").expect("vrm telemetry must exist");
        assert!(v.get("mean_vrm").and_then(JsonVal::as_f64).unwrap_or(0.0) > 0.005);
        assert!(v.get("max_vrm").and_then(JsonVal::as_f64).unwrap_or(0.0) > 0.04);
    }

    #[test]
    fn wasm_api_supports_compass_aspect_and_contour_terraces() {
        let dsl = "\
world res=64 size=1600 max_h=900 sea=0 seed=84
| ridged freq=1.4 oct=4 amp=700 mode=replace
| contour_terraces step=25 flatness=0.82 berm=1.5 min_slope=4 max_slope=38
| mask_aspect azimuth=180 tolerance=45 min_slope=5 out=south_aspect
| hydro fill_lakes=false carve=0
| biome theme=highland
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let asp = parsed.get("aspect").expect("aspect telemetry must exist");
        let sum = asp.get("north_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + asp.get("east_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + asp.get("south_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + asp.get("west_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + asp.get("flat_pct").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!((sum - 100.0).abs() < 0.2, "aspect pct sum must be ~100%, got {sum}");
    }

    #[test]
    fn wasm_api_supports_alpine_zones_alluvial_fan_and_fjord_carve() {
        let dsl = "\
world res=64 size=2048 max_h=2800 sea=0 seed=87
| ridged freq=1.3 oct=4 amp=2600 mode=replace
| normalize min=200 max=2800
| fjord_carve x0=0.5 y0=0.0 x1=0.5 y1=0.65 width=240 depth=320 wall_steepness=2.8 meanders=0.12 seed=87
| alluvial_fan x=0.25 y=0.25 angle=75 radius=650 spread=85 height=60 channels=7 seed=87
| mask_alpine_zones treeline=1600 snowline=2300 aspect_shift=150 latitude=45 zone=all out=zone_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let az = parsed
            .get("alpine_zones")
            .expect("alpine_zones telemetry must exist");
        let sum = az.get("lowland_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + az.get("montane_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + az.get("subalpine_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + az.get("alpine_pct").and_then(JsonVal::as_f64).unwrap_or(0.0)
            + az.get("nival_pct").and_then(JsonVal::as_f64).unwrap_or(0.0);
        assert!((sum - 100.0).abs() < 0.2, "alpine_zones pct sum must be ~100%, got {sum}");
        let elev = parsed
            .get("elevation_m")
            .and_then(JsonVal::as_array)
            .expect("elevation_m array");
        assert!(elev[0].as_f64().unwrap_or(0.0) < -20.0, "fjord must carve below sea level");
    }

    #[test]
    fn wasm_api_supports_prominence_braided_river_and_traversability() {
        let dsl = "\
world res=64 size=1920 max_h=1600 sea=0 seed=90
| ridged freq=1.4 oct=4 amp=450 mode=replace
| normalize min=40 max=480
| braided_river x0=0.0 y0=0.5 x1=1.0 y1=0.5 width=320 strands=5 depth=10 bar_height=4 seed=90
| mask_prominence min_prominence=30 top_k=6 radius=100 out=peaks_mask
| mask_traversability max_slope=25 vrm_weight=0.4 max_water=0.5 out=trav_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let pr = parsed.get("prominence").expect("prominence telemetry must exist");
        let pks = pr.get("top_peaks").and_then(JsonVal::as_array).expect("top_peaks array");
        assert!(!pks.is_empty());
        assert!(pks[0].get("prominence_m").and_then(JsonVal::as_f64).unwrap_or(0.0) > 100.0);
        let tr = parsed.get("traversability").expect("traversability telemetry must exist");
        assert!(tr.get("traversable_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
        assert!(tr.get("blocked_water_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 1.0);
    }

    #[test]
    fn wasm_api_supports_mask_ridges_cirque_and_atoll() {
        let dsl = "\
world res=64 size=2560 max_h=1200 sea=0 seed=93
| ridged freq=1.4 oct=4 amp=900 mode=replace
| cirque x=0.30 y=0.35 azimuth=0 radius=320 depth=150 headwall=2.3
| atoll x=0.72 y=0.72 radius=520 rim_width=100 rim_height=14 lagoon_depth=35 pass_angle=90 seed=93
| mask_ridges strength=1.2 min_elev=80 out=ridge_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let rd = parsed.get("ridges").expect("ridges telemetry must exist");
        assert!(rd.get("mean_ridge").and_then(JsonVal::as_f64).unwrap_or(0.0) > 0.01);
        assert!(rd.get("max_curvature").and_then(JsonVal::as_f64).unwrap_or(0.0) > 0.001);
    }

    #[test]
    fn wasm_api_supports_moraine_salt_flat_scree_and_snowline() {
        let dsl = "\
world res=64 size=2048 max_h=2400 sea=0 seed=97
| ridged freq=1.4 oct=4 amp=2000 mode=replace
| normalize min=200 max=2400
| moraine x=0.5 y=0.5 azimuth=0 radius=320 width=70 height=55 asymmetry=0.7 lateral=0.5 seed=97
| salt_flat level=420 flatness=0.96 polygon_scale=50 ridge_height=0.35 blend=25 seed=97
| scree cliff_deg=38 talus_deg=33 amount=1.1 iterations=12
| mask_snowline snowline=1500 transition=240 aspect_shift=200 max_slope=50 hemisphere=north out=snow_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let sl = parsed.get("snowline").expect("snowline telemetry must exist");
        assert!(sl.get("snow_cover_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
        assert!(sl.get("mean_snow").and_then(JsonVal::as_f64).unwrap_or(0.0) > 0.05);
    }

    #[test]
    fn wasm_api_format_dsl_json_is_idempotent_and_handles_crlf_and_errors() {
        let raw = "# test\r\nWORLD  seed=7  res=64\r\n| RIDGED  amp=500  freq=1.2\r\n";
        let j1 = strath_format_dsl_json(raw).unwrap();
        let p1 = parse_json(&j1).unwrap();
        assert_eq!(p1.get("changed").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(p1.get("stage_count").and_then(JsonVal::as_f64), Some(2.0));
        let formatted = p1.get("formatted").and_then(JsonVal::as_str).unwrap();
        assert!(!formatted.contains('\r'));

        let j2 = strath_format_dsl_json(formatted).unwrap();
        let p2 = parse_json(&j2).unwrap();
        assert_eq!(p2.get("changed").and_then(JsonVal::as_bool), Some(false));
        assert_eq!(p2.get("formatted").and_then(JsonVal::as_str), Some(formatted));

        assert!(strath_format_dsl_json("").is_err());
        assert!(strath_format_dsl_json("world res=64 | ridged broken").is_err());
    }

    #[test]
    fn wasm_api_supports_100th_op_biome_index_canyon_slot_estuary_and_ir_roundtrip() {
        let dsl = "\
world res=64 size=2048 max_h=2400 sea=0 seed=100
| fbm freq=1.2 oct=4 amp=900 mode=replace
| normalize min=40 max=1200
| canyon_slot x=0.35 y=0.5 azimuth=0 length=1200 width=95 depth=240 meander=55 freq=1.5 strata=5 seed=100
| estuary x=0.75 y=0.5 azimuth=90 length=950 head_width=70 mouth_width=460 depth=22 tidal_flat=3.5 sea_level=0 seed=100
| mask_biome_index treeline=1600 max_slope=42 moisture=1.15 sediment_weight=0.25 out=biome_mask
| hydro fill_lakes=false carve=0
| biome theme=canyon
";
        let out = generate_and_eval_json(dsl, 64, None).unwrap();
        let parsed = parse_json(&out).unwrap();
        let bi = parsed.get("biome").expect("biome telemetry must exist");
        assert!(bi.get("mean_fertility").and_then(JsonVal::as_f64).unwrap_or(0.0) > 0.05);
        assert!(bi.get("vegetated_pct").and_then(JsonVal::as_f64).unwrap_or(0.0) > 5.0);
        assert!(bi.get("barren_pct").and_then(JsonVal::as_f64).is_some());

        let ir = strath_dsl_to_ir_json(dsl).unwrap();
        let back_env = strath_ir_to_dsl_json(&ir).unwrap();
        let back_parsed = parse_json(&back_env).unwrap();
        assert_eq!(back_parsed.get("status").and_then(JsonVal::as_str), Some("ok"));
        assert_eq!(back_parsed.get("stage_count").and_then(JsonVal::as_f64), Some(8.0));
        let back_dsl = back_parsed.get("dsl").and_then(JsonVal::as_str).unwrap();
        let out2 = generate_and_eval_json(back_dsl, 64, None).unwrap();
        assert_eq!(out, out2, "WASM IR roundtrip must produce identical JSON output");
    }

    #[test]
    fn wasm_api_ir_roundtrips_all_builtin_presets_and_rejects_bad_inputs() {
        for preset in ["alpine", "canyon", "volcanic", "highland"] {
            let ir = strath_dsl_to_ir_json(preset).unwrap();
            let env = strath_ir_to_dsl_json(&ir).unwrap();
            let parsed = parse_json(&env).unwrap();
            let dsl = parsed.get("dsl").and_then(JsonVal::as_str).unwrap();
            let insp1 = inspect_dsl_json(preset, Some(256)).unwrap();
            let insp2 = inspect_dsl_json(dsl, Some(256)).unwrap();
            assert_eq!(insp1, insp2, "WASM IR roundtrip inspect mismatch for `{preset}`");
        }
        assert!(strath_dsl_to_ir_json("").is_err());
        assert!(strath_ir_to_dsl_json("").is_err());
        assert!(strath_ir_to_dsl_json("{\"ir_version\":1,\"stages\":[]}").is_err());
    }
}
