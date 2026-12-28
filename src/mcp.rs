//! Zero-dependency Slim 5-tool Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.
//! Exposes exactly 5 high-cohesion AI tools:
//! 1. `strath_list`     — list built-in presets, DSL operators, and active GPU/CPU backend
//! 2. `strath_generate` — synthesize a terrain world from preset or concise pipeline DSL
//! 3. `strath_eval`     — audit geomorphology & open-world playability (optional `autofix`)
//! 4. `strath_render`   — render 3D aerial, satellite orthographic, and 4-quadrant diagnostic PNGs
//! 5. `strath_export`   — export 16-bit PNG, `.r16`, Float32 `.exr`, normals, splatmaps, scatter, rivers & watertight LOD meshes (`.glb`/`.obj`/`.usda`)

use crate::dsl::{TerrainPackage, execute_pipeline, parse_dsl, preset_dsl, preset_names};
use crate::eval::{evaluate_and_autofix, evaluate_terrain};
use crate::gpu::{ComputeBackend, active_device_info};
use crate::hydrology::compute_watersheds;
use crate::io::geojson::{
    export_contours_geojson, export_flood_zones_geojson, export_roads_geojson,
    export_scatter_geojson,
};
use crate::io::html::write_html_inspector;
use crate::io::mesh::{
    build_rtin_lod_pyramid, write_glb, write_glb_textured, write_obj, write_usda,
};
use crate::io::png::write_rgb8_png;
use crate::io::raster::{
    export_default_splatmap, write_albedo_png, write_erosion_masks_png, write_esri_asc, write_exr,
    write_geotiff, write_heightmap_png, write_mask_png16, write_normal_map_png, write_orm_png,
    write_r16, write_rivers_geojson, write_scatter_csv, write_splatmaps, write_unity_raw,
};
pub use crate::json::{JsonVal, escape_json_str, parse_json};
use crate::render::{
    AerialConfig, LightingPreset, render_aerial, render_diagnostic, render_satellite,
    render_volumetric,
};
use crate::volumetric::{VolumetricMeshConfig, export_volumetric_glb, export_volumetric_obj};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// Stateful MCP server keeping the latest generated world in memory for rapid iterative eval/render/export.
pub struct McpServer {
    pub current: Option<TerrainPackage>,
}

impl Default for McpServer {
    fn default() -> Self {
        Self::new()
    }
}

impl McpServer {
    pub fn new() -> Self {
        Self { current: None }
    }

    /// Processes one JSON-RPC 2.0 request string and returns an optional response JSON string.
    pub fn handle_message(&mut self, msg: &str) -> Option<String> {
        let req = match parse_json(msg) {
            Ok(v) => v,
            Err(e) => {
                return Some(format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32700,\"message\":\"{}\"}}}}",
                    escape_json_str(&e)
                ));
            }
        };

        let id_raw = req.get("id").map(JsonVal::to_raw_json);
        let method = req.get("method").and_then(JsonVal::as_str).unwrap_or("");
        let params = req.get("params");

        // Notifications without `id` do not receive responses
        let id = id_raw?;

        match method {
            "initialize" => Some(format!(
                concat!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{",
                    "\"protocolVersion\":\"2024-11-05\",",
                    "\"capabilities\":{{\"tools\":{{}}}},",
                    "\"serverInfo\":{{\"name\":\"strath\",\"version\":\"{}\"}}",
                    "}}}}"
                ),
                id,
                env!("CARGO_PKG_VERSION")
            )),
            "ping" => Some(format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{}}}}", id)),
            "tools/list" => Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":{}}}}}",
                id,
                TOOLS_SCHEMA_JSON
            )),
            "tools/call" => {
                let tool_name = params
                    .and_then(|p| p.get("name"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let args = params.and_then(|p| p.get("arguments"));
                match self.dispatch_tool(tool_name, args) {
                    Ok(text) => Some(format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"isError\":false}}}}",
                        id,
                        escape_json_str(&text)
                    )),
                    Err(err) => Some(format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"isError\":true}}}}",
                        id,
                        escape_json_str(&err)
                    )),
                }
            }
            _ => Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"method not found: {}\"}}}}",
                id,
                escape_json_str(method)
            )),
        }
    }

    fn dispatch_tool(&mut self, name: &str, args: Option<&JsonVal>) -> Result<String, String> {
        match name {
            "strath_list" => {
                let dev = active_device_info(ComputeBackend::Auto);
                Ok(format!(
                    concat!(
                        "{{\"engine\":\"strath {}\",\"device\":\"{} ({})\",\"gpu\":{},",
                        "\"presets\":[\"alpine\",\"canyon\",\"volcanic\",\"highland\"],",
                        "\"dsl_ops\":[\"world\",\"import_dem\",\"import_asc\",\"import_r16\",\"import_png\",\"import_geojson\",\"ridged\",\"swiss\",\"fbm\",\"warp\",\"tectonic\",\"strata\",",
                        "\"volcano\",\"stratovolcano\",\"canyon\",\"canyon_river\",\"glacial_valley\",\"island\",\"highland\",\"karst_dissolve\",\"sand_dunes\",\"loch\",\"normalize\",",
                        "\"flatten_spline\",\"stamp_plateau\",\"grade_pad\",\"carve_corridor\",\"auto_road\",\"overhang_cliff\",\"carve_arch\",\"carve_cave\",",
                        "\"mask_height\",\"mask_slope\",\"mask_curvature\",\"mask_flow\",\"mask_cavity\",\"mask_insolation\",\"mask_watershed\",\"mask_snow_drift\",\"mask_viewshed\",\"mask_landslide\",\"mask_landform\",\"mask_flood\",\"mask_twi\",\"mask_wind_exposure\",\"mask_tpi\",\"mask_wildfire\",\"mask_soil_erosion\",\"mask_combine\",\"mask_blur\",\"apply_hardness\",",
                        "\"erode_sw\",\"erode_drop\",\"thermal\",\"erode_glacial\",\"glacial_carve\",\"erode_coastal\",\"coastal_erosion\",\"erode_wind\",\"hydro\",\"plunge_pools\",\"river_meander\",\"biome\",\"scatter\",\"scatter_points\"]}}"
                    ),
                    env!("CARGO_PKG_VERSION"),
                    escape_json_str(&dev.name),
                    escape_json_str(&dev.backend),
                    dev.is_gpu
                ))
            }
            "strath_generate" => {
                let res = args
                    .and_then(|a| a.get("resolution"))
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as usize).clamp(64, 4096))
                    .unwrap_or(512);
                let seed = args
                    .and_then(|a| a.get("seed"))
                    .and_then(JsonVal::as_f64)
                    .map(|v| v as u32);
                let use_cpu = args
                    .and_then(|a| a.get("cpu"))
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
                let dsl_src = if let Some(d) = args.and_then(|a| a.get("dsl")).and_then(JsonVal::as_str) {
                    d.to_string()
                } else {
                    let preset = args
                        .and_then(|a| a.get("preset"))
                        .and_then(JsonVal::as_str)
                        .unwrap_or("alpine");
                    preset_dsl(preset, res, seed).ok_or_else(|| {
                        format!(
                            "unknown preset `{preset}` (available: {})",
                            preset_names().join(", ")
                        )
                    })?
                };
                let pipe = parse_dsl(&dsl_src)?;
                let pref = if use_cpu { ComputeBackend::Cpu } else { ComputeBackend::Auto };
                let pkg = execute_pipeline(&pipe, pref, Some(res))?;
                let (lo, hi) = pkg.field.elevation_range();
                let summary = format!(
                    concat!(
                        "{{\"status\":\"ok\",\"resolution\":[{},{}],\"theme\":\"{}\",\"backend\":\"{}\",\"used_gpu\":{},",
                        "\"total_ms\":{:.1},\"elevation_m\":[{:.1},{:.1}],\"rivers\":{},\"waterfalls\":{},\"lakes_cells\":{},\"scatter_count\":{}}}"
                    ),
                    pkg.field.width,
                    pkg.field.height,
                    pkg.theme.name(),
                    escape_json_str(&pkg.backend_name),
                    pkg.used_gpu,
                    pkg.total_ms,
                    lo,
                    hi,
                    pkg.hydrology.rivers.len(),
                    pkg.hydrology.waterfalls.len(),
                    pkg.hydrology.lake_cell_count,
                    pkg.scatter.len()
                );
                self.current = Some(pkg);
                Ok(summary)
            }
            "strath_eval" => {
                let pkg = self
                    .current
                    .as_mut()
                    .ok_or_else(|| "no active terrain; call `strath_generate` first".to_string())?;
                let autofix = args
                    .and_then(|a| a.get("autofix"))
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
                let rep = if autofix {
                    evaluate_and_autofix(&mut pkg.field)
                } else {
                    evaluate_terrain(&pkg.field)
                };
                Ok(rep.to_json())
            }
            "strath_render" => {
                let pkg = self
                    .current
                    .as_ref()
                    .ok_or_else(|| "no active terrain; call `strath_generate` first".to_string())?;
                let out_dir = args
                    .and_then(|a| a.get("out_dir"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("out");
                let rw = args
                    .and_then(|a| a.get("width"))
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as usize).clamp(160, 2560))
                    .unwrap_or(960);
                let rh = args
                    .and_then(|a| a.get("height"))
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as usize).clamp(90, 1440))
                    .unwrap_or(540);
                let aa = args
                    .and_then(|a| a.get("aa"))
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as usize).clamp(1, 2))
                    .unwrap_or(1);
                let dir = Path::new(out_dir);
                std::fs::create_dir_all(dir).map_err(|e| format!("mkdir failed: {e}"))?;

                let aerial_path = dir.join("aerial.png");
                let sat_path = dir.join("satellite.png");
                let diag_path = dir.join("diagnostic.png");

                let mut acfg = AerialConfig::for_theme(pkg.theme, rw, rh);
                if let Some(l_name) = args.and_then(|a| a.get("lighting")).and_then(JsonVal::as_str) {
                    let preset = LightingPreset::from_name(l_name).ok_or_else(|| {
                        format!(
                            "unknown lighting preset `{l_name}` (expected: golden_hour, noon, alpenglow, overcast)"
                        )
                    })?;
                    acfg.apply_lighting_preset(preset);
                }
                if let Some(az) = args.and_then(|a| a.get("sun_az")).and_then(JsonVal::as_f64) {
                    acfg.sun_azimuth_deg = az as f32;
                }
                if let Some(el) = args.and_then(|a| a.get("sun_el")).and_then(JsonVal::as_f64) {
                    acfg.sun_elev_deg = (el as f32).clamp(4.0, 85.0);
                }
                if let Some(fog) = args.and_then(|a| a.get("fog")).and_then(JsonVal::as_f64) {
                    let f = (fog as f32).clamp(0.0, 2.0);
                    acfg.haze_density = f;
                    acfg.valley_mist = (f * 0.65).clamp(0.0, 1.0);
                }
                if let Some(cl) = args.and_then(|a| a.get("clouds")).and_then(JsonVal::as_f64) {
                    acfg.cloud_coverage = (cl as f32).clamp(0.0, 1.0);
                }
                acfg.aa_samples = aa;
                let force_vol = args
                    .and_then(|a| a.get("volumetric"))
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
                let aerial = if force_vol || !pkg.volumetric_features.is_empty() {
                    render_volumetric(&pkg.field, &pkg.biomes, &pkg.volumetric_features, acfg)
                } else {
                    render_aerial(&pkg.field, &pkg.biomes, acfg)
                };
                write_rgb8_png(&aerial_path, rw, rh, &aerial).map_err(|e| e.to_string())?;

                let sat_sz = rh.min(1024);
                let sat = render_satellite(
                    &pkg.field,
                    &pkg.biomes,
                    sat_sz,
                    sat_sz,
                    acfg.sun_elev_deg + 10.0,
                    acfg.sun_azimuth_deg,
                );
                write_rgb8_png(&sat_path, sat_sz, sat_sz, &sat).map_err(|e| e.to_string())?;

                let diag = render_diagnostic(&pkg.field, sat_sz, sat_sz);
                let dw = (sat_sz / 2) * 2;
                write_rgb8_png(&diag_path, dw, dw, &diag).map_err(|e| e.to_string())?;

                Ok(format!(
                    "{{\"aerial\":\"{}\",\"satellite\":\"{}\",\"diagnostic\":\"{}\"}}",
                    escape_json_str(&aerial_path.display().to_string()),
                    escape_json_str(&sat_path.display().to_string()),
                    escape_json_str(&diag_path.display().to_string())
                ))
            }
            "strath_export" => {
                let pkg = self
                    .current
                    .as_ref()
                    .ok_or_else(|| "no active terrain; call `strath_generate` first".to_string())?;
                let out_dir = args
                    .and_then(|a| a.get("out_dir"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("out");
                let lod_err = args
                    .and_then(|a| a.get("lod_error_m"))
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(5.0) as f32;
                let dir = Path::new(out_dir);
                std::fs::create_dir_all(dir).map_err(|e| format!("mkdir failed: {e}"))?;

                let p_png = dir.join("height16.png");
                let p_r16 = dir.join("height16.r16");
                let p_raw = dir.join("height16_unity.raw");
                let p_exr = dir.join("height32.exr");
                let p_tif = dir.join("height32.tif");
                let p_asc = dir.join("height32.asc");
                let p_nrm = dir.join("normal.png");
                let p_alb = dir.join("albedo.png");
                let p_orm = dir.join("orm.png");
                let p_msk = dir.join("erosion_masks.png");
                let p_sp0 = dir.join("splat0.png");
                let p_sp1 = dir.join("splat1.png");
                let p_scat = dir.join("scatter.csv");
                let p_riv = dir.join("rivers.geojson");
                let p_cnt = dir.join("contours.geojson");
                let p_obj = dir.join("terrain_lod0.obj");
                let p_usd = dir.join("terrain_lod0.usda");

                write_heightmap_png(&p_png, &pkg.field).map_err(|e| e.to_string())?;
                write_r16(&p_r16, &pkg.field).map_err(|e| e.to_string())?;
                write_unity_raw(&p_raw, &pkg.field).map_err(|e| e.to_string())?;
                write_exr(&p_exr, &pkg.field).map_err(|e| e.to_string())?;
                write_geotiff(&p_tif, &pkg.field).map_err(|e| e.to_string())?;
                write_esri_asc(&p_asc, &pkg.field).map_err(|e| e.to_string())?;
                write_normal_map_png(&p_nrm, &pkg.field).map_err(|e| e.to_string())?;
                write_albedo_png(&p_alb, &pkg.field, &pkg.biomes).map_err(|e| e.to_string())?;
                write_orm_png(&p_orm, &pkg.field, &pkg.biomes).map_err(|e| e.to_string())?;
                write_erosion_masks_png(&p_msk, &pkg.field, &pkg.biomes)
                    .map_err(|e| e.to_string())?;
                write_splatmaps(&p_sp0, &p_sp1, &pkg.biomes).map_err(|e| e.to_string())?;
                write_scatter_csv(&p_scat, &pkg.scatter).map_err(|e| e.to_string())?;
                write_rivers_geojson(&p_riv, &pkg.hydrology.rivers, &pkg.field)
                    .map_err(|e| e.to_string())?;
                let (lo_e, hi_e) = pkg.field.elevation_range();
                let default_ci = if (hi_e - lo_e) > 1600.0 { 100.0 } else { 50.0 };
                let contour_ci = args
                    .and_then(|a| a.get("contour_interval_m"))
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as f32).max(1.0))
                    .unwrap_or(default_ci);
                export_contours_geojson(&p_cnt, &pkg.field, contour_ci)
                    .map_err(|e| e.to_string())?;
                std::fs::write(
                    dir.join("watersheds.json"),
                    compute_watersheds(&pkg.field, 16).to_json(),
                )
                .map_err(|e| e.to_string())?;
                if !pkg.roads.is_empty() {
                    export_roads_geojson(&dir.join("roads.geojson"), &pkg.roads)
                        .map_err(|e| e.to_string())?;
                }
                if let Some(ref ffield) = pkg.flood {
                    export_flood_zones_geojson(
                        &dir.join("flood_zones.geojson"),
                        ffield,
                        pkg.field.scale.world_size_m,
                    )
                    .map_err(|e| e.to_string())?;
                }
                export_default_splatmap(&dir.join("splatmap.png"), &pkg.field, &pkg.biomes, 1.0)
                    .map_err(|e| e.to_string())?;
                export_scatter_geojson(
                    &dir.join("scatter.geojson"),
                    &pkg.pcg_points,
                    pkg.field.scale.world_size_m,
                )
                .map_err(|e| e.to_string())?;

                let [mesh0, mesh1, mesh2, mesh3] =
                    build_rtin_lod_pyramid(&pkg.field, lod_err, 513, true);
                for (lvl, m) in [&mesh0, &mesh1, &mesh2, &mesh3].iter().enumerate() {
                    write_glb(&dir.join(format!("terrain_lod{lvl}.glb")), m)
                        .map_err(|e| e.to_string())?;
                }
                write_glb_textured(
                    &dir.join("terrain_pbr_lod0.glb"),
                    &mesh0,
                    &pkg.field,
                    &pkg.biomes,
                )
                .map_err(|e| e.to_string())?;
                write_obj(&p_obj, &mesh0).map_err(|e| e.to_string())?;
                write_usda(&p_usd, &mesh0).map_err(|e| e.to_string())?;

                if !pkg.masks.is_empty() {
                    let mdir = dir.join("masks");
                    std::fs::create_dir_all(&mdir).map_err(|e| e.to_string())?;
                    for (name, mf) in &pkg.masks.masks {
                        write_mask_png16(&mdir.join(format!("{name}.png")), mf)
                            .map_err(|e| e.to_string())?;
                    }
                }
                if args
                    .and_then(|a| a.get("html"))
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false)
                {
                    let rep = evaluate_terrain(&pkg.field);
                    write_html_inspector(&dir.join("inspector.html"), pkg, &rep)
                        .map_err(|e| e.to_string())?;
                }

                let mut vol_tris = 0usize;
                if !pkg.volumetric_features.is_empty()
                    || args
                        .and_then(|a| a.get("volumetric_mesh"))
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false)
                {
                    let vcfg = VolumetricMeshConfig::default();
                    let vmesh = export_volumetric_glb(
                        &dir.join("terrain_volumetric.glb"),
                        &pkg.field,
                        &pkg.volumetric_features,
                        vcfg,
                    )
                    .map_err(|e| e.to_string())?;
                    export_volumetric_obj(
                        &dir.join("terrain_volumetric.obj"),
                        &pkg.field,
                        &pkg.volumetric_features,
                        vcfg,
                    )
                    .map_err(|e| e.to_string())?;
                    vol_tris = vmesh.triangle_count();
                }

                Ok(format!(
                    concat!(
                        "{{\"out_dir\":\"{}\",\"lod_vertices\":{},\"lod_triangles\":{},",
                        "\"lod_pyramid_triangles\":[{},{},{},{}],\"named_masks\":{},\"volumetric_triangles\":{},",
                        "\"files\":[\"height16.png\",\"height16.r16\",\"height16_unity.raw\",\"height32.exr\",\"height32.tif\",\"height32.asc\",\"normal.png\",",
                        "\"albedo.png\",\"orm.png\",\"erosion_masks.png\",",
                        "\"splat0.png\",\"splat1.png\",\"splatmap.png\",\"scatter.csv\",\"scatter.geojson\",\"rivers.geojson\",\"contours.geojson\",\"watersheds.json\",",
                        "\"terrain_lod0.glb\",\"terrain_lod1.glb\",\"terrain_lod2.glb\",\"terrain_lod3.glb\",\"terrain_pbr_lod0.glb\",\"terrain_lod0.obj\",\"terrain_lod0.usda\"]}}"
                    ),
                    escape_json_str(out_dir),
                    mesh0.vertex_count(),
                    mesh0.triangle_count(),
                    mesh0.triangle_count(),
                    mesh1.triangle_count(),
                    mesh2.triangle_count(),
                    mesh3.triangle_count(),
                    pkg.masks.len(),
                    vol_tris
                ))
            }
            other => Err(format!("unknown tool `{other}`")),
        }
    }

    /// Runs the blocking MCP JSON-RPC 2.0 stdio loop (newline-delimited JSON).
    pub fn run_stdio(&mut self) -> std::io::Result<()> {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let reader = BufReader::new(stdin.lock());
        let mut out = stdout.lock();

        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_message(trimmed) {
                writeln!(out, "{resp}")?;
                out.flush()?;
            }
        }
        Ok(())
    }
}

const TOOLS_SCHEMA_JSON: &str = concat!(
    "[",
    "{\"name\":\"strath_list\",\"description\":\"List built-in terrain presets, concise DSL operators, and GPU/CPU compute device.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},",
    "{\"name\":\"strath_generate\",\"description\":\"Generate a physically eroded open-world terrain from a preset name or concise pipeline DSL (<1,000 tokens).\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"preset\":{\"type\":\"string\",\"enum\":[\"alpine\",\"canyon\",\"volcanic\",\"highland\"]},\"dsl\":{\"type\":\"string\"},\"resolution\":{\"type\":\"integer\",\"default\":512},\"seed\":{\"type\":\"integer\"},\"cpu\":{\"type\":\"boolean\",\"default\":false}}}},",
    "{\"name\":\"strath_eval\",\"description\":\"Audit slope distribution, spikes, NaNs, tileable seams, open-world walkability & hydrology connectivity; optionally autofix defects.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"autofix\":{\"type\":\"boolean\",\"default\":false}}}},",
    "{\"name\":\"strath_render\",\"description\":\"Render cinematic 3D aerial view (automatic 3D SDF sphere-tracing when volumetric features exist, time-of-day lighting, sun angles, fog, 2-layer volumetric clouds & optional 4x RGSS SSAA), satellite orthographic map, and 4-quadrant diagnostic PNGs.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"out_dir\":{\"type\":\"string\",\"default\":\"out\"},\"width\":{\"type\":\"integer\",\"default\":960},\"height\":{\"type\":\"integer\",\"default\":540},\"aa\":{\"type\":\"integer\",\"default\":1},\"lighting\":{\"type\":\"string\",\"enum\":[\"golden_hour\",\"noon\",\"alpenglow\",\"overcast\"]},\"sun_az\":{\"type\":\"number\"},\"sun_el\":{\"type\":\"number\"},\"fog\":{\"type\":\"number\"},\"clouds\":{\"type\":\"number\"},\"volumetric\":{\"type\":\"boolean\",\"default\":false}}}},",
    "{\"name\":\"strath_export\",\"description\":\"Export 16-bit PNG, RAW .r16, Unity .raw, Float32 EXR & GeoTIFF .tif, normals, PBR albedo/ORM/masks, 8-channel biome splatmaps, named masks, scatter CSV, river & contour GeoJSON, watertight LOD0-LOD3 .glb + embedded-PBR terrain_pbr_lod0.glb/.obj/.usda, optional 3D volumetric overhang/arch/cave .glb/.obj, and optional zero-CDN HTML5 inspector.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"out_dir\":{\"type\":\"string\",\"default\":\"out\"},\"lod_error_m\":{\"type\":\"number\",\"default\":5.0},\"contour_interval_m\":{\"type\":\"number\",\"default\":50.0},\"volumetric_mesh\":{\"type\":\"boolean\",\"default\":false},\"html\":{\"type\":\"boolean\",\"default\":false}}}}",
    "]"
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_slim5_lifecycle_works_end_to_end() {
        let mut srv = McpServer::new();
        let init = srv
            .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .unwrap();
        assert!(init.contains("\"strath\""));

        let list_tools = srv
            .handle_message(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .unwrap();
        let parsed = parse_json(&list_tools).unwrap();
        let tools = match parsed.get("result").and_then(|r| r.get("tools")) {
            Some(JsonVal::Arr(a)) => a,
            _ => panic!("missing tools array"),
        };
        assert_eq!(tools.len(), 5, "MCP must expose strictly Slim 5 tools");

        let gen_resp = srv
            .handle_message(
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"strath_generate","arguments":{"preset":"alpine","resolution":64,"seed":42}}}"#,
            )
            .unwrap();
        assert!(gen_resp.contains("\"isError\":false"), "gen={gen_resp}");

        let eval = srv
            .handle_message(
                r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"strath_eval","arguments":{"autofix":true}}}"#,
            )
            .unwrap();
        assert!(eval.contains("\"isError\":false"), "eval={eval}");

        let tmp = std::env::temp_dir().join("strath_mcp_test_out");
        let render_req = format!(
            r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"strath_render","arguments":{{"out_dir":"{}","width":160,"height":90}}}}}}"#,
            escape_json_str(&tmp.display().to_string())
        );
        let ren = srv.handle_message(&render_req).unwrap();
        assert!(ren.contains("\"isError\":false"), "ren={ren}");
        assert!(tmp.join("aerial.png").exists());

        let exp_req = format!(
            r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"strath_export","arguments":{{"out_dir":"{}","lod_error_m":10.0}}}}}}"#,
            escape_json_str(&tmp.display().to_string())
        );
        let exp = srv.handle_message(&exp_req).unwrap();
        assert!(exp.contains("\"isError\":false"), "exp={exp}");
        assert!(tmp.join("terrain_lod0.glb").exists());
        assert!(tmp.join("terrain_lod3.glb").exists());
        assert!(tmp.join("terrain_pbr_lod0.glb").exists());
        assert!(tmp.join("terrain_lod0.usda").exists());
        assert!(tmp.join("height32.exr").exists());
        assert!(tmp.join("height32.tif").exists());
        assert!(tmp.join("height32.asc").exists());
        assert!(tmp.join("height16_unity.raw").exists());
        assert!(tmp.join("albedo.png").exists());
        assert!(tmp.join("orm.png").exists());
        assert!(tmp.join("erosion_masks.png").exists());
        assert!(tmp.join("contours.geojson").exists());
        assert!(tmp.join("watersheds.json").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
