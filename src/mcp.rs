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
use crate::io::mesh::{build_rtin_lod_mesh, write_glb, write_obj, write_usda};
use crate::io::png::write_rgb8_png;
use crate::io::raster::{
    write_albedo_png, write_erosion_masks_png, write_exr, write_heightmap_png,
    write_normal_map_png, write_orm_png, write_r16, write_rivers_geojson, write_scatter_csv,
    write_splatmaps,
};
use crate::render::{AerialConfig, render_aerial, render_diagnostic, render_satellite};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// Minimal zero-dependency JSON value representation for MCP JSON-RPC 2.0 requests.
#[derive(Debug, Clone)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let Self::Num(n) = self { Some(*n) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        if let Self::Obj(m) = self { m.get(key) } else { None }
    }
    pub fn to_raw_json(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Bool(b) => if *b { "true".into() } else { "false".into() },
            Self::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Self::Str(s) => format!("\"{}\"", escape_json_str(s)),
            Self::Arr(a) => {
                let items: Vec<String> = a.iter().map(Self::to_raw_json).collect();
                format!("[{}]", items.join(","))
            }
            Self::Obj(m) => {
                let items: Vec<String> = m
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", escape_json_str(k), v.to_raw_json()))
                    .collect();
                format!("{{{}}}", items.join(","))
            }
        }
    }
}

pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true").map(|_| JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false").map(|_| JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null").map(|_| JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_num(),
            other => Err(format!("unexpected JSON token: {other:?}")),
        }
    }
    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err("invalid JSON literal".into())
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected `\"`".into());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if self.pos + 4 <= self.bytes.len() => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .unwrap_or("0020");
                        self.pos += 4;
                        if let Ok(code) = u32::from_str_radix(hex, 16)
                            && let Some(c) = char::from_u32(code)
                        {
                            out.push(c);
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                // Handle UTF-8 multibyte cleanly
                let start = self.pos - 1;
                let rest = std::str::from_utf8(&self.bytes[start..])
                    .map_err(|_| "invalid utf8 in JSON string".to_string())?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "bad utf8")?;
        let n = s.parse::<f64>().map_err(|e| format!("bad number `{s}`: {e}"))?;
        Ok(JsonVal::Num(n))
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(out));
        }
        loop {
            out.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(out));
                }
                _ => return Err("expected `,` or `]` in array".into()),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("expected `:` in object".into());
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected `,` or `}` in object".into()),
            }
        }
    }
}

pub fn parse_json(s: &str) -> Result<JsonVal, String> {
    JsonParser::new(s).parse_val()
}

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
                        "\"dsl_ops\":[\"world\",\"ridged\",\"swiss\",\"fbm\",\"warp\",\"tectonic\",\"strata\",",
                        "\"volcano\",\"canyon\",\"canyon_river\",\"glacial_valley\",\"island\",\"highland\",\"loch\",\"normalize\",",
                        "\"erode_sw\",\"erode_drop\",\"thermal\",\"erode_glacial\",\"erode_coastal\",\"erode_wind\",\"hydro\",\"biome\",\"scatter\"]}}"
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
                acfg.aa_samples = aa;
                let aerial = render_aerial(&pkg.field, &pkg.biomes, acfg);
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
                let p_exr = dir.join("height32.exr");
                let p_nrm = dir.join("normal.png");
                let p_alb = dir.join("albedo.png");
                let p_orm = dir.join("orm.png");
                let p_msk = dir.join("erosion_masks.png");
                let p_sp0 = dir.join("splat0.png");
                let p_sp1 = dir.join("splat1.png");
                let p_scat = dir.join("scatter.csv");
                let p_riv = dir.join("rivers.geojson");
                let p_glb = dir.join("terrain_lod0.glb");
                let p_obj = dir.join("terrain_lod0.obj");
                let p_usd = dir.join("terrain_lod0.usda");

                write_heightmap_png(&p_png, &pkg.field).map_err(|e| e.to_string())?;
                write_r16(&p_r16, &pkg.field).map_err(|e| e.to_string())?;
                write_exr(&p_exr, &pkg.field).map_err(|e| e.to_string())?;
                write_normal_map_png(&p_nrm, &pkg.field).map_err(|e| e.to_string())?;
                write_albedo_png(&p_alb, &pkg.field, &pkg.biomes).map_err(|e| e.to_string())?;
                write_orm_png(&p_orm, &pkg.field, &pkg.biomes).map_err(|e| e.to_string())?;
                write_erosion_masks_png(&p_msk, &pkg.field, &pkg.biomes)
                    .map_err(|e| e.to_string())?;
                write_splatmaps(&p_sp0, &p_sp1, &pkg.biomes).map_err(|e| e.to_string())?;
                write_scatter_csv(&p_scat, &pkg.scatter).map_err(|e| e.to_string())?;
                write_rivers_geojson(&p_riv, &pkg.hydrology.rivers, &pkg.field)
                    .map_err(|e| e.to_string())?;

                let mesh = build_rtin_lod_mesh(&pkg.field, lod_err, 513);
                write_glb(&p_glb, &mesh).map_err(|e| e.to_string())?;
                write_obj(&p_obj, &mesh).map_err(|e| e.to_string())?;
                write_usda(&p_usd, &mesh).map_err(|e| e.to_string())?;

                Ok(format!(
                    concat!(
                        "{{\"out_dir\":\"{}\",\"lod_vertices\":{},\"lod_triangles\":{},",
                        "\"files\":[\"height16.png\",\"height16.r16\",\"height32.exr\",\"normal.png\",",
                        "\"albedo.png\",\"orm.png\",\"erosion_masks.png\",",
                        "\"splat0.png\",\"splat1.png\",\"scatter.csv\",\"rivers.geojson\",",
                        "\"terrain_lod0.glb\",\"terrain_lod0.obj\",\"terrain_lod0.usda\"]}}"
                    ),
                    escape_json_str(out_dir),
                    mesh.vertex_count(),
                    mesh.triangle_count()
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
    "{\"name\":\"strath_render\",\"description\":\"Render cinematic 3D aerial view, satellite orthographic map, and 4-quadrant hydrology/erosion diagnostic PNGs.\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"out_dir\":{\"type\":\"string\",\"default\":\"out\"},\"width\":{\"type\":\"integer\",\"default\":960},\"height\":{\"type\":\"integer\",\"default\":540},\"aa\":{\"type\":\"integer\",\"default\":1}}}},",
    "{\"name\":\"strath_export\",\"description\":\"Export 16-bit PNG, RAW .r16, Float32 EXR, normals, 8-channel biome splatmaps, Poisson scatter CSV, river GeoJSON, and watertight RTIN LOD meshes (.glb/.obj/.usda).\",",
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"out_dir\":{\"type\":\"string\",\"default\":\"out\"},\"lod_error_m\":{\"type\":\"number\",\"default\":5.0}}}}",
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
        assert!(tmp.join("terrain_lod0.usda").exists());
        assert!(tmp.join("height32.exr").exists());
        assert!(tmp.join("albedo.png").exists());
        assert!(tmp.join("orm.png").exists());
        assert!(tmp.join("erosion_masks.png").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
