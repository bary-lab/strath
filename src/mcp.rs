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
use crate::io::export_full_bundle;
use crate::io::geojson::{
    export_flood_zones_geojson, export_roads_geojson, export_scatter_geojson,
};
use crate::io::html::write_html_inspector;
use crate::io::raster::{export_default_splatmap, write_mask_png16};
pub use crate::json::{JsonVal, escape_json_str, parse_json};
use crate::render::{AerialConfig, LightingPreset, render_preview_bundle};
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
                        "\"dsl_ops\":[\"world\",\"import_dem\",\"import_asc\",\"import_r16\",\"import_png\",\"import_geotiff\",\"import_geojson\",\"ridged\",\"swiss\",\"fbm\",\"warp\",\"tectonic\",\"fault_scarp\",\"strata\",\"mesa_strata\",\"contour_terraces\",",
                        "\"volcano\",\"stratovolcano\",\"lava_flow\",\"impact_crater\",\"canyon\",\"canyon_river\",\"canyon_slot\",\"glacial_valley\",\"fjord_carve\",\"cirque\",\"moraine\",\"island\",\"atoll\",\"salt_flat\",\"highland\",\"karst_dissolve\",\"badlands\",\"sand_dunes\",\"loch\",\"normalize\",",
                        "\"flatten_spline\",\"stamp_plateau\",\"grade_pad\",\"carve_corridor\",\"auto_road\",\"overhang_cliff\",\"carve_arch\",\"carve_cave\",",
                        "\"mask_height\",\"mask_slope\",\"mask_aspect\",\"mask_alpine_zones\",\"mask_prominence\",\"mask_traversability\",\"mask_ridges\",\"mask_snowline\",\"mask_biome_index\",\"mask_curvature\",\"mask_curvature_zt\",\"mask_flow\",\"mask_cavity\",\"mask_insolation\",\"mask_watershed\",\"mask_snow_drift\",\"mask_viewshed\",\"mask_viewshed_multi\",\"mask_landslide\",\"mask_landform\",\"mask_flood\",\"mask_twi\",\"mask_spi\",\"mask_vrm\",\"mask_wind_exposure\",\"mask_tpi\",\"mask_wildfire\",\"mask_soil_erosion\",\"mask_svf\",\"mask_openness\",\"mask_distance_to_stream\",\"mask_hillshade\",\"mask_suitability\",\"mask_avalanche\",\"mask_combine\",\"mask_blur\",\"apply_hardness\",",
                        "\"erode_sw\",\"erode_drop\",\"thermal\",\"scree\",\"erode_glacial\",\"glacial_carve\",\"erode_coastal\",\"coastal_erosion\",\"erode_wind\",\"hydro\",\"plunge_pools\",\"river_meander\",\"river_delta\",\"alluvial_fan\",\"braided_river\",\"estuary\",\"biome\",\"scatter\",\"scatter_points\"]}}"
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
                render_preview_bundle(
                    dir,
                    &pkg.field,
                    &pkg.biomes,
                    &pkg.volumetric_features,
                    acfg,
                    force_vol,
                )?;

                Ok(format!(
                    "{{\"aerial\":\"{}\",\"satellite\":\"{}\",\"diagnostic\":\"{}\"}}",
                    escape_json_str(&aerial_path.display().to_string()),
                    escape_json_str(&sat_path.display().to_string()),
                    escape_json_str(&diag_path.display().to_string())
                ))
            }
            "strath_export" => {
                #[inline(never)]
                fn io_str<T>(r: std::io::Result<T>) -> Result<T, String> {
                    r.map_err(|e| e.to_string())
                }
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
                io_str(std::fs::create_dir_all(dir))?;

                let contour_ci = args
                    .and_then(|a| a.get("contour_interval_m"))
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as f32).max(1.0));
                let [v0, t0, t1, t2, t3] =
                    export_full_bundle(dir, pkg, lod_err, contour_ci, true, false)?;
                if !pkg.roads.is_empty() {
                    io_str(export_roads_geojson(&dir.join("roads.geojson"), &pkg.roads))?;
                }
                if let Some(ref ffield) = pkg.flood {
                    io_str(export_flood_zones_geojson(
                        &dir.join("flood_zones.geojson"),
                        ffield,
                        pkg.field.scale.world_size_m,
                    ))?;
                }
                io_str(export_default_splatmap(&dir.join("splatmap.png"), &pkg.field, &pkg.biomes, 1.0))?;
                io_str(export_scatter_geojson(
                    &dir.join("scatter.geojson"),
                    &pkg.pcg_points,
                    pkg.field.scale.world_size_m,
                ))?;

                if !pkg.masks.is_empty() {
                    let mdir = dir.join("masks");
                    io_str(std::fs::create_dir_all(&mdir))?;
                    for (name, mf) in &pkg.masks.masks {
                        io_str(write_mask_png16(&mdir.join(format!("{name}.png")), mf))?;
                    }
                }
                if args
                    .and_then(|a| a.get("html"))
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false)
                {
                    let rep = evaluate_terrain(&pkg.field);
                    io_str(write_html_inspector(&dir.join("inspector.html"), pkg, &rep))?;
                }

                let mut vol_tris = 0usize;
                if !pkg.volumetric_features.is_empty()
                    || args
                        .and_then(|a| a.get("volumetric_mesh"))
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false)
                {
                    let vcfg = VolumetricMeshConfig::default();
                    let vmesh = io_str(export_volumetric_glb(
                        &dir.join("terrain_volumetric.glb"),
                        &pkg.field,
                        &pkg.volumetric_features,
                        vcfg,
                    ))?;
                    io_str(export_volumetric_obj(
                        &dir.join("terrain_volumetric.obj"),
                        &pkg.field,
                        &pkg.volumetric_features,
                        vcfg,
                    ))?;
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
                    v0,
                    t0,
                    t0,
                    t1,
                    t2,
                    t3,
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
    "{\"name\":\"strath_list\",\"description\":\"List presets, DSL operators, and compute device.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},",
    "{\"name\":\"strath_generate\",\"description\":\"Generate terrain from preset or pipeline DSL.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"preset\":{\"type\":\"string\",\"enum\":[\"alpine\",\"canyon\",\"volcanic\",\"highland\"]},\"dsl\":{\"type\":\"string\"},\"resolution\":{\"type\":\"integer\",\"default\":512},\"seed\":{\"type\":\"integer\"},\"cpu\":{\"type\":\"boolean\",\"default\":false}}}},",
    "{\"name\":\"strath_eval\",\"description\":\"Audit terrain geomorphology and walkability; optional autofix.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"autofix\":{\"type\":\"boolean\",\"default\":false}}}},",
    "{\"name\":\"strath_render\",\"description\":\"Render 3D aerial (or 3D SDF volumetric), satellite, and 4-quad diagnostic PNGs.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"out_dir\":{\"type\":\"string\",\"default\":\"out\"},\"width\":{\"type\":\"integer\",\"default\":960},\"height\":{\"type\":\"integer\",\"default\":540},\"aa\":{\"type\":\"integer\",\"default\":1},\"lighting\":{\"type\":\"string\",\"enum\":[\"golden_hour\",\"noon\",\"alpenglow\",\"overcast\"]},\"sun_az\":{\"type\":\"number\"},\"sun_el\":{\"type\":\"number\"},\"fog\":{\"type\":\"number\"},\"clouds\":{\"type\":\"number\"},\"volumetric\":{\"type\":\"boolean\",\"default\":false}}}},",
    "{\"name\":\"strath_export\",\"description\":\"Export heightmaps, PBR maps, splatmaps, GeoJSON, LOD0-3 GLB/OBJ/USDA, volumetric mesh, and HTML5 inspector.\",",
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
