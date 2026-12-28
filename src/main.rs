#![forbid(unsafe_code)]

use std::path::Path;
use std::time::Instant;
use strath::dsl::{
    benchmark_pipeline, execute_pipeline, inspect_pipeline, parse_dsl, preset_dsl, preset_names,
};
use strath::erosion::{DropletConfig, ShallowWaterConfig, ThermalConfig};
use strath::eval::{
    LosLinkConfig, analyze_los_link, compute_terrain_diff, evaluate_and_autofix, evaluate_terrain,
    extract_profile, render_diff_heatmap_rgb,
};
use strath::field::{HeightField, WorldScale};
use strath::gpu::{
    ComputeBackend, GpuErosionOp, active_device_info, erode_droplets, erode_fused_sequence,
    erode_shallow_water, erode_thermal,
};
use strath::hydrology::compute_watersheds;
use strath::io::geojson::{
    export_contours_geojson, export_flood_zones_geojson, export_roads_geojson,
    export_scatter_geojson,
};
use strath::io::html::write_html_inspector;
use strath::io::mesh::{
    build_rtin_lod_mesh, build_rtin_lod_pyramid, export_terrain_usda, write_glb,
    write_glb_textured, write_obj, write_usda,
};
use strath::io::png::write_rgb8_png;
use strath::io::raster::{
    export_default_splatmap, export_splatmap, write_albedo_png, write_erosion_masks_png,
    write_esri_asc, write_exr, write_geotiff, write_heightmap_png, write_mask_png16,
    write_normal_map_png, write_orm_png, write_r16, write_rivers_geojson, write_scatter_csv,
    write_splatmaps, write_unity_raw,
};
use strath::io::tiles::{TileGridConfig, export_world_tiles};
use strath::mcp::McpServer;
use strath::noise::FractalParams;
use strath::render::{
    AerialConfig, LightingPreset, render_aerial, render_diagnostic, render_satellite,
    render_volumetric,
};
use strath::tectonics::{BlendMode, apply_ridged};
use strath::tiling::{TileExportConfig, export_tiles};
use strath::volumetric::{
    VolumetricMeshConfig, export_volumetric_glb, export_volumetric_obj, verify_closed_manifold,
};

fn print_usage() {
    println!(
        concat!(
            "strath {} — AI-native pure Rust GPU hydraulic erosion terrain & open-world generator\n\n",
            "USAGE:\n",
            "  strath info\n",
            "  strath presets [--show <alpine|canyon|volcanic|highland>]\n",
            "  strath build [--preset <name> | --dsl <file>] [--res <N>] [--seed <S>] [--cpu]\n",
            "               [--autofix] [--out <dir>] [--render] [--render-size <WxH>] [--aa <1|2>]\n",
            "               [--lighting <golden_hour|noon|alpenglow|overcast>] [--sun-az <deg>] [--sun-el <deg>]\n",
            "               [--fog <0..2>] [--clouds <0..1>] [--export-all] [--export-masks] [--textured-glb]\n",
            "               [--usda] [--volumetric-mesh] [--volumetric-render] [--contours <m>] [--export-roads]\n",
            "               [--export-asc] [--splatmap <auto|r,g,b,a>] [--tiles <NxN>] [--variants <1..32>] [--html] [--lod-error <m>]\n",
            "  strath tile  [--preset <name> | --dsl <file>] [--res <N>] [--seed <S>] [--cpu]\n",
            "               [--grid <GxG>] [--lods <1..4>] [--out <dir>] [--lod-error <m>] [--no-glb]\n",
            "  strath eval    [--preset <name> | --dsl <file>] [--res <N>] [--seed <S>] [--cpu] [--autofix]\n",
            "  strath diff    <before.strath> <after.strath> [--res <N>] [--cpu] [--json] [--out-png <file>]\n",
            "  strath profile [<file.strath> | --dsl <file> | --preset <name>] --from x0,y0 --to x1,y1\n",
            "                 [--res <N>] [--seed <S>] [--cpu] [--samples 128] [--format json|csv|svg] [--out <file>]\n",
            "  strath los     [<file.strath> | --dsl <file> | --preset <name>] --from x0,y0 --to x1,y1\n",
            "                 [--res <N>] [--seed <S>] [--cpu] [--tx-height 30] [--rx-height 20]\n",
            "                 [--freq-ghz 2.4] [--samples 257] [--earth-curvature] [--json]\n",
            "  strath inspect [<file.strath> | --dsl <file> | --preset <name>] [--res <N>] [--json]\n",
            "  strath bench   [<file.strath> | --dsl <file> | --preset <name>] [--res 256] [--cpu] [--json]\n",
            "                 [--sizes 1024,2048,4096] [--iters 200] [--droplets 250000] [--cpu-compare]\n",
            "  strath mcp\n"
        ),
        env!("CARGO_PKG_VERSION")
    );
}

/// Strictly parses CLI flags for a subcommand, catching unknown flags and missing values
/// without ever panicking.
struct ParsedArgs<'a> {
    values: Vec<(&'a str, &'a str)>,
    flags: Vec<&'a str>,
}

impl<'a> ParsedArgs<'a> {
    fn parse(
        subcmd: &str,
        args: &'a [String],
        value_flags: &[&str],
        bool_flags: &[&str],
    ) -> Result<Self, String> {
        let mut values = Vec::new();
        let mut flags = Vec::new();
        let mut i = 0usize;
        while i < args.len() {
            let tok = args[i].as_str();
            if bool_flags.contains(&tok) {
                flags.push(tok);
                i += 1;
            } else if value_flags.contains(&tok) {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for `{tok}` in `strath {subcmd}`"))?;
                if val.starts_with("--") {
                    return Err(format!(
                        "missing value for `{tok}` in `strath {subcmd}` (found flag `{val}`)"
                    ));
                }
                values.push((tok, val.as_str()));
                i += 2;
            } else {
                return Err(format!(
                    "unknown argument `{tok}` for `strath {subcmd}` (run `strath --help` for usage)"
                ));
            }
        }
        Ok(Self { values, flags })
    }

    fn has(&self, flag: &str) -> bool {
        self.flags.contains(&flag)
    }

    fn str_opt(&self, flag: &str) -> Option<&'a str> {
        self.values
            .iter()
            .rev()
            .find(|(k, _)| *k == flag)
            .map(|(_, v)| *v)
    }

    #[inline(never)]
    fn parse_usize(&self, flag: &str, default: usize, min: usize, max: usize) -> Result<usize, String> {
        match self.str_opt(flag) {
            None => Ok(default),
            Some(raw) => {
                let v = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer `{raw}` for `{flag}`"))?;
                if v < min || v > max {
                    return Err(format!(
                        "value `{v}` for `{flag}` out of range [{min}..={max}]"
                    ));
                }
                Ok(v)
            }
        }
    }

    #[inline(never)]
    fn parse_u32_opt(&self, flag: &str) -> Result<Option<u32>, String> {
        match self.str_opt(flag) {
            None => Ok(None),
            Some(raw) => raw
                .parse::<u32>()
                .map(Some)
                .map_err(|_| format!("invalid unsigned integer `{raw}` for `{flag}`")),
        }
    }

    #[inline(never)]
    fn parse_u32(&self, flag: &str, default: u32) -> Result<u32, String> {
        match self.str_opt(flag) {
            None => Ok(default),
            Some(raw) => raw
                .parse::<u32>()
                .map_err(|_| format!("invalid unsigned integer `{raw}` for `{flag}`")),
        }
    }

    #[inline(never)]
    fn parse_f32(&self, flag: &str, default: f32) -> Result<f32, String> {
        match self.str_opt(flag) {
            None => Ok(default),
            Some(raw) => {
                let v = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid number `{raw}` for `{flag}`"))?;
                if !v.is_finite() {
                    return Err(format!("non-finite number `{raw}` for `{flag}`"));
                }
                Ok(v)
            }
        }
    }

    #[inline(never)]
    fn parse_f32_opt(&self, flag: &str) -> Result<Option<f32>, String> {
        match self.str_opt(flag) {
            None => Ok(None),
            Some(raw) => {
                let v = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid number `{raw}` for `{flag}`"))?;
                if !v.is_finite() {
                    return Err(format!("non-finite number `{raw}` for `{flag}`"));
                }
                Ok(Some(v))
            }
        }
    }
}

fn parse_render_size(raw: Option<&str>) -> Result<(usize, usize), String> {
    let Some(s) = raw else {
        return Ok((1280, 720));
    };
    let (ws, hs) = s
        .split_once('x')
        .or_else(|| s.split_once('X'))
        .ok_or_else(|| format!("invalid `--render-size` `{s}` (expected WxH, e.g. 1280x720)"))?;
    let w = ws
        .parse::<usize>()
        .map_err(|_| format!("invalid width `{ws}` in `--render-size` `{s}`"))?;
    let h = hs
        .parse::<usize>()
        .map_err(|_| format!("invalid height `{hs}` in `--render-size` `{s}`"))?;
    if !(64..=4096).contains(&w) || !(64..=4096).contains(&h) {
        return Err(format!(
            "`--render-size` `{w}x{h}` out of supported range [64..=4096]"
        ));
    }
    Ok((w, h))
}

fn parse_grid(raw: Option<&str>) -> Result<(usize, usize), String> {
    let Some(s) = raw else {
        return Ok((4, 4));
    };
    let (gx, gy) = if let Some((a, b)) = s.split_once('x').or_else(|| s.split_once('X')) {
        let x = a
            .parse::<usize>()
            .map_err(|_| format!("invalid grid X `{a}` in `--grid` `{s}`"))?;
        let y = b
            .parse::<usize>()
            .map_err(|_| format!("invalid grid Y `{b}` in `--grid` `{s}`"))?;
        (x, y)
    } else {
        let n = s
            .parse::<usize>()
            .map_err(|_| format!("invalid `--grid` `{s}` (expected N or GxG, e.g. 4x4)"))?;
        (n, n)
    };
    if !(1..=32).contains(&gx) || !(1..=32).contains(&gy) {
        return Err(format!("`--grid` `{gx}x{gy}` out of range [1..=32]"));
    }
    Ok((gx, gy))
}

fn load_dsl(parsed: &ParsedArgs<'_>, res: usize) -> Result<String, String> {
    if let Some(path) = parsed.str_opt("--dsl") {
        std::fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))
    } else {
        let preset = parsed.str_opt("--preset").unwrap_or("alpine");
        let seed = parsed.parse_u32_opt("--seed")?;
        preset_dsl(preset, res, seed).ok_or_else(|| {
            format!(
                "unknown preset `{preset}` (available: {})",
                preset_names().join(", ")
            )
        })
    }
}

#[inline(never)]
fn cmd_info(args: &[String]) -> Result<(), String> {
    let _ = ParsedArgs::parse("info", args, &[], &[])?;
    let dev = active_device_info(ComputeBackend::Auto);
    let tier = if cfg!(feature = "gpu") {
        "full (wgpu GPU + CPU fallback)"
    } else {
        "lite (CPU multi-core, zero GPU)"
    };
    println!(
        "strath {} | tier={} | device={} | backend={} | gpu={} | max_storage_buf={} MiB",
        env!("CARGO_PKG_VERSION"),
        tier,
        dev.name,
        dev.backend,
        dev.is_gpu,
        dev.max_storage_buffer_bytes / (1024 * 1024)
    );
    Ok(())
}

#[inline(never)]
fn cmd_presets(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse("presets", args, &["--show"], &[])?;
    if let Some(name) = parsed.str_opt("--show") {
        let dsl = preset_dsl(name, 1024, None).ok_or_else(|| {
            format!(
                "unknown preset `{name}` (available: {})",
                preset_names().join(", ")
            )
        })?;
        println!("{dsl}");
    } else {
        println!("Built-in cinematic presets: {}", preset_names().join(", "));
        println!("Use `strath presets --show <name>` to inspect the compact pipeline DSL.");
    }
    Ok(())
}

#[inline(never)]
fn io_err(action: &str, path: &Path, err: std::io::Error) -> String {
    format!("failed to {action} `{}`: {err}", path.display())
}

#[inline(never)]
fn cmd_build(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(
        "build",
        args,
        &[
            "--preset",
            "--dsl",
            "--res",
            "--seed",
            "--out",
            "--render-size",
            "--aa",
            "--lod-error",
            "--lighting",
            "--sun-az",
            "--sun-el",
            "--fog",
            "--clouds",
            "--contours",
            "--variants",
            "--tiles",
            "--splatmap",
            "--splatmap-sharpness",
        ],
        &[
            "--cpu",
            "--autofix",
            "--render",
            "--export-all",
            "--export-masks",
            "--export-roads",
            "--export-asc",
            "--textured-glb",
            "--usda",
            "--volumetric-mesh",
            "--volumetric-render",
            "--html",
        ],
    )?;

    let res = parsed.parse_usize("--res", 512, 32, 4096)?;
    let out_dir = parsed.str_opt("--out").unwrap_or("out");
    let use_cpu = parsed.has("--cpu");
    let do_autofix = parsed.has("--autofix");
    let do_export_all = parsed.has("--export-all");
    let do_volumetric_render = parsed.has("--volumetric-render");
    let do_render = parsed.has("--render") || do_export_all || do_volumetric_render;
    let do_export_masks = parsed.has("--export-masks") || do_export_all;
    let do_export_roads = parsed.has("--export-roads");
    let do_export_asc = parsed.has("--export-asc");
    let do_textured_glb = parsed.has("--textured-glb");
    let do_usda = parsed.has("--usda");
    let do_volumetric = parsed.has("--volumetric-mesh");
    let do_html = parsed.has("--html");
    let lod_err = parsed.parse_f32("--lod-error", 4.5)?;
    if lod_err <= 0.0 {
        return Err("`--lod-error` must be > 0".into());
    }
    let aa_samples = parsed.parse_usize("--aa", 1, 1, 2)?;
    let (rw, rh) = parse_render_size(parsed.str_opt("--render-size"))?;

    let lighting_override = match parsed.str_opt("--lighting") {
        None => None,
        Some(raw) => Some(LightingPreset::from_name(raw).ok_or_else(|| {
            format!(
                "unknown `--lighting` preset `{raw}` (expected: golden_hour, noon, alpenglow, overcast)"
            )
        })?),
    };
    let sun_az_override = parsed.parse_f32_opt("--sun-az")?;
    let sun_el_override = parsed.parse_f32_opt("--sun-el")?;
    let fog_override = parsed.parse_f32_opt("--fog")?;
    let clouds_override = parsed.parse_f32_opt("--clouds")?;
    let contour_interval_opt = parsed.parse_f32_opt("--contours")?;
    if let Some(ci) = contour_interval_opt
        && ci <= 0.0
    {
        return Err("`--contours` interval must be > 0".into());
    }
    let variants = parsed.parse_usize("--variants", 1, 1, 32)?;
    let tiles_cfg = match parsed.str_opt("--tiles") {
        None => None,
        Some(spec) => Some(TileGridConfig::parse_spec(spec)?),
    };
    let splatmap_spec = parsed.str_opt("--splatmap").map(String::from);
    let splatmap_sharpness = parsed.parse_f32("--splatmap-sharpness", 1.0)?;
    if splatmap_sharpness < 0.25 {
        return Err("`--splatmap-sharpness` must be >= 0.25".into());
    }

    let base_dsl_src = load_dsl(&parsed, res)?;
    let base_pipe = parse_dsl(&base_dsl_src).map_err(|e| format!("DSL parse error: {e}"))?;
    let base_seed = match parsed.parse_u32_opt("--seed")? {
        Some(s) => s,
        None => base_pipe
            .stages
            .first()
            .filter(|s| s.op == "world")
            .and_then(|s| s.args.get("seed"))
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(42),
    };

    let pref = if use_cpu {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };

    let mut manifest_entries: Vec<String> = Vec::with_capacity(variants);
    for vi in 0..variants {
    let cur_seed = base_seed.wrapping_add(vi as u32);
    let (dsl_src, pipe) = if variants == 1 {
        (base_dsl_src.clone(), base_pipe.clone())
    } else if parsed.str_opt("--dsl").is_none() {
        let preset = parsed.str_opt("--preset").unwrap_or("alpine");
        let s = preset_dsl(preset, res, Some(cur_seed))
            .ok_or_else(|| format!("unknown preset `{preset}`"))?;
        let p = parse_dsl(&s).map_err(|e| format!("DSL parse error: {e}"))?;
        (s, p)
    } else {
        let mut p = base_pipe.clone();
        if let Some(first) = p.stages.first_mut()
            && first.op == "world"
        {
            first.args.insert("seed".into(), cur_seed.to_string());
        }
        (base_dsl_src.clone(), p)
    };
    let mut pkg = execute_pipeline(&pipe, pref, Some(res))
        .map_err(|e| format!("pipeline execution error: {e}"))?;

    let report = if do_autofix {
        evaluate_and_autofix(&mut pkg.field)
    } else {
        evaluate_terrain(&pkg.field)
    };

    let variant_dir = if variants == 1 {
        std::path::PathBuf::from(out_dir)
    } else {
        Path::new(out_dir).join(format!("variant_{vi}"))
    };
    let dir = variant_dir.as_path();
    std::fs::create_dir_all(dir).map_err(|e| io_err("create directory", dir, e))?;

    let p_h16 = dir.join("height16.png");
    write_heightmap_png(&p_h16, &pkg.field).map_err(|e| io_err("write", &p_h16, e))?;
    let p_rep = dir.join("eval_report.json");
    std::fs::write(&p_rep, report.to_json()).map_err(|e| io_err("write", &p_rep, e))?;
    let p_pipe = dir.join("pipeline.strath");
    std::fs::write(&p_pipe, &dsl_src).map_err(|e| io_err("write", &p_pipe, e))?;

    let mut mesh_summary = String::new();
    if do_export_all {
        let t_exp = Instant::now();
        let writes: [(&str, std::io::Result<()>); 11] = [
            ("height16.r16", write_r16(&dir.join("height16.r16"), &pkg.field)),
            (
                "height16_unity.raw",
                write_unity_raw(&dir.join("height16_unity.raw"), &pkg.field),
            ),
            ("height32.exr", write_exr(&dir.join("height32.exr"), &pkg.field)),
            (
                "height32.tif",
                write_geotiff(&dir.join("height32.tif"), &pkg.field),
            ),
            (
                "normal.png",
                write_normal_map_png(&dir.join("normal.png"), &pkg.field),
            ),
            (
                "albedo.png",
                write_albedo_png(&dir.join("albedo.png"), &pkg.field, &pkg.biomes),
            ),
            (
                "orm.png",
                write_orm_png(&dir.join("orm.png"), &pkg.field, &pkg.biomes),
            ),
            (
                "erosion_masks.png",
                write_erosion_masks_png(&dir.join("erosion_masks.png"), &pkg.field, &pkg.biomes),
            ),
            (
                "splatmaps",
                write_splatmaps(
                    &dir.join("splat0.png"),
                    &dir.join("splat1.png"),
                    &pkg.biomes,
                ),
            ),
            (
                "scatter.csv",
                write_scatter_csv(&dir.join("scatter.csv"), &pkg.scatter),
            ),
            (
                "rivers.geojson",
                write_rivers_geojson(
                    &dir.join("rivers.geojson"),
                    &pkg.hydrology.rivers,
                    &pkg.field,
                ),
            ),
        ];
        for (label, res_io) in writes {
            res_io.map_err(|e| format!("failed to write {label}: {e}"))?;
        }

        let [mesh0, mesh1, mesh2, mesh3] = build_rtin_lod_pyramid(&pkg.field, lod_err, 513, true);
        for (lvl, m) in [&mesh0, &mesh1, &mesh2, &mesh3].iter().enumerate() {
            m.verify_watertight()
                .map_err(|e| format!("LOD{lvl} watertight check failed: {e}"))?;
            let p_glb = dir.join(format!("terrain_lod{lvl}.glb"));
            write_glb(&p_glb, m).map_err(|e| io_err("write", &p_glb, e))?;
        }
        let p_pbr = dir.join("terrain_pbr_lod0.glb");
        write_glb_textured(&p_pbr, &mesh0, &pkg.field, &pkg.biomes)
            .map_err(|e| io_err("write", &p_pbr, e))?;
        let p_obj = dir.join("terrain_lod0.obj");
        write_obj(&p_obj, &mesh0).map_err(|e| io_err("write", &p_obj, e))?;
        let p_usd = dir.join("terrain_lod0.usda");
        write_usda(&p_usd, &mesh0).map_err(|e| io_err("write", &p_usd, e))?;
        let (lo_e, hi_e) = pkg.field.elevation_range();
        let default_ci = if (hi_e - lo_e) > 1600.0 { 100.0 } else { 50.0 };
        let ci = contour_interval_opt.unwrap_or(default_ci);
        let p_cnt = dir.join("contours.geojson");
        export_contours_geojson(&p_cnt, &pkg.field, ci).map_err(|e| io_err("write", &p_cnt, e))?;
        let p_asc = dir.join("height32.asc");
        write_esri_asc(&p_asc, &pkg.field).map_err(|e| io_err("write", &p_asc, e))?;
        let p_ws = dir.join("watersheds.json");
        let ws_json = compute_watersheds(&pkg.field, 16).to_json();
        std::fs::write(&p_ws, ws_json).map_err(|e| io_err("write", &p_ws, e))?;

        mesh_summary = format!(
            " | export={:.1}ms LOD0={}tris LOD1={}tris LOD2={}tris LOD3={}tris (watertight+PBR)",
            t_exp.elapsed().as_secs_f64() * 1000.0,
            mesh0.triangle_count(),
            mesh1.triangle_count(),
            mesh2.triangle_count(),
            mesh3.triangle_count()
        );
    } else if do_textured_glb {
        let t_exp = Instant::now();
        let mesh0 = build_rtin_lod_mesh(&pkg.field, lod_err, 513);
        mesh0
            .verify_watertight()
            .map_err(|e| format!("LOD0 watertight check failed: {e}"))?;
        let p_pbr = dir.join("terrain_pbr_lod0.glb");
        write_glb_textured(&p_pbr, &mesh0, &pkg.field, &pkg.biomes)
            .map_err(|e| io_err("write", &p_pbr, e))?;
        mesh_summary = format!(
            " | textured_glb={:.1}ms LOD0={}tris (watertight+PBR)",
            t_exp.elapsed().as_secs_f64() * 1000.0,
            mesh0.triangle_count()
        );
    }

    if !do_export_all && do_usda {
        let t_usd = Instant::now();
        let mesh0 = build_rtin_lod_mesh(&pkg.field, lod_err, 513);
        mesh0
            .verify_watertight()
            .map_err(|e| format!("LOD0 watertight check failed: {e}"))?;
        let p_alb = dir.join("albedo.png");
        let p_nrm = dir.join("normal.png");
        let p_orm = dir.join("orm.png");
        write_albedo_png(&p_alb, &pkg.field, &pkg.biomes).map_err(|e| io_err("write", &p_alb, e))?;
        write_normal_map_png(&p_nrm, &pkg.field).map_err(|e| io_err("write", &p_nrm, e))?;
        write_orm_png(&p_orm, &pkg.field, &pkg.biomes).map_err(|e| io_err("write", &p_orm, e))?;
        let p_usd = dir.join("terrain_lod0.usda");
        export_terrain_usda(&p_usd, &mesh0).map_err(|e| io_err("write", &p_usd, e))?;
        mesh_summary.push_str(&format!(
            " | usda={:.1}ms LOD0={}tris (OpenUSD PBR)",
            t_usd.elapsed().as_secs_f64() * 1000.0,
            mesh0.triangle_count()
        ));
    }

    if let Some(tcfg) = tiles_cfg {
        let t_dir = dir.join("tiles");
        let wgrid = export_world_tiles(&t_dir, &pkg.field, tcfg)
            .map_err(|e| io_err("export tiles", &t_dir, e))?;
        mesh_summary.push_str(&format!(
            " | tiles={}x{}({}x{},1px-shared)",
            wgrid.grid_x,
            wgrid.grid_y,
            wgrid.tiles.first().map(|t| t.width).unwrap_or(0),
            wgrid.tiles.first().map(|t| t.height).unwrap_or(0)
        ));
    }

    if !do_export_all
        && let Some(ci) = contour_interval_opt
    {
        let p_cnt = dir.join("contours.geojson");
        let n_cnt = export_contours_geojson(&p_cnt, &pkg.field, ci)
            .map_err(|e| io_err("write", &p_cnt, e))?;
        mesh_summary.push_str(&format!(" | contours={n_cnt}lines(@{ci:.0}m)"));
    }

    if !do_export_all && do_export_asc {
        let p_asc = dir.join("height32.asc");
        write_esri_asc(&p_asc, &pkg.field).map_err(|e| io_err("write", &p_asc, e))?;
        let p_ws = dir.join("watersheds.json");
        let ws_json = compute_watersheds(&pkg.field, 16).to_json();
        std::fs::write(&p_ws, ws_json).map_err(|e| io_err("write", &p_ws, e))?;
    }

    if do_export_roads || (do_export_all && !pkg.roads.is_empty()) {
        let p_rd = dir.join("roads.geojson");
        let n_rd =
            export_roads_geojson(&p_rd, &pkg.roads).map_err(|e| io_err("write", &p_rd, e))?;
        mesh_summary.push_str(&format!(" | roads={n_rd}"));
    }

    if let Some(ref ffield) = pkg.flood
        && (do_export_all || do_export_masks)
    {
        let p_fl = dir.join("flood_zones.geojson");
        let n_fl = export_flood_zones_geojson(&p_fl, ffield, pkg.field.scale.world_size_m)
            .map_err(|e| io_err("write", &p_fl, e))?;
        mesh_summary.push_str(&format!(
            " | flood={}({:.1}%,vol={:.0}m3,contours={n_fl})",
            ffield.mode.name(),
            ffield.flooded_area_pct,
            ffield.total_volume_m3
        ));
    }

    if !pkg.pcg_points.is_empty() || do_export_all {
        let p_sc = dir.join("scatter.geojson");
        let n_sc = export_scatter_geojson(&p_sc, &pkg.pcg_points, pkg.field.scale.world_size_m)
            .map_err(|e| io_err("write", &p_sc, e))?;
        if !pkg.pcg_points.is_empty() {
            mesh_summary.push_str(&format!(" | pcg_scatter={n_sc}pts"));
        }
    }

    if do_volumetric || (do_export_all && !pkg.volumetric_features.is_empty()) {
        let vcfg = VolumetricMeshConfig::default();
        let p_vglb = dir.join("terrain_volumetric.glb");
        let p_vobj = dir.join("terrain_volumetric.obj");
        let vmesh = export_volumetric_glb(&p_vglb, &pkg.field, &pkg.volumetric_features, vcfg)
            .map_err(|e| io_err("write", &p_vglb, e))?;
        verify_closed_manifold(&vmesh)
            .map_err(|e| format!("volumetric mesh manifold check failed: {e}"))?;
        export_volumetric_obj(&p_vobj, &pkg.field, &pkg.volumetric_features, vcfg)
            .map_err(|e| io_err("write", &p_vobj, e))?;
        mesh_summary.push_str(&format!(
            " | volumetric3d={}tris (closed manifold)",
            vmesh.triangle_count()
        ));
    }

    if do_export_masks && !pkg.masks.is_empty() {
        let mask_dir = dir.join("masks");
        std::fs::create_dir_all(&mask_dir).map_err(|e| io_err("create directory", &mask_dir, e))?;
        for (name, mf) in &pkg.masks.masks {
            let safe_name: String = name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let mp = mask_dir.join(format!("{safe_name}.png"));
            write_mask_png16(&mp, mf).map_err(|e| io_err("write", &mp, e))?;
        }
    }

    if let Some(ref spec) = splatmap_spec {
        let p_sp = dir.join("splatmap.png");
        if spec.trim().eq_ignore_ascii_case("auto") {
            export_default_splatmap(&p_sp, &pkg.field, &pkg.biomes, splatmap_sharpness)
                .map_err(|e| io_err("write", &p_sp, e))?;
            mesh_summary.push_str(" | splatmap=auto(R+G+B+A=255)");
        } else {
            let names: Vec<&str> = spec
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if names.len() != 4 {
                return Err(format!(
                    "`--splatmap` requires `auto` or exactly 4 comma-separated mask names (R,G,B,A), got `{spec}`"
                ));
            }
            let resolve_ch = |ch_spec: &str| -> Result<Vec<f32>, String> {
                let (inv, name) = match ch_spec.strip_prefix('!') {
                    Some(n) => (true, n),
                    None => (false, ch_spec),
                };
                let mf = pkg.masks.get(name).ok_or_else(|| {
                    format!("`--splatmap` references unknown mask `{name}` (define it with mask_* in DSL)")
                })?;
                if inv {
                    Ok(mf.values.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect())
                } else {
                    Ok(mf.values.clone())
                }
            };
            let ch_r = resolve_ch(names[0])?;
            let ch_g = resolve_ch(names[1])?;
            let ch_b = resolve_ch(names[2])?;
            let ch_a = resolve_ch(names[3])?;
            export_splatmap(
                &p_sp,
                pkg.field.width,
                pkg.field.height,
                [&ch_r, &ch_g, &ch_b, &ch_a],
                splatmap_sharpness,
            )?;
            mesh_summary.push_str(&format!(" | splatmap={} (R+G+B+A=255)", spec.trim()));
        }
    } else if do_export_all {
        let p_sp = dir.join("splatmap.png");
        export_default_splatmap(&p_sp, &pkg.field, &pkg.biomes, splatmap_sharpness)
            .map_err(|e| io_err("write", &p_sp, e))?;
    }

    if do_html {
        let p_html = dir.join("inspector.html");
        write_html_inspector(&p_html, &pkg, &report).map_err(|e| io_err("write", &p_html, e))?;
    }

    let mut render_summary = String::new();
    if do_render {
        let t_ren = Instant::now();
        let mut acfg = AerialConfig::for_theme(pkg.theme, rw, rh);
        if let Some(lp) = lighting_override {
            acfg.apply_lighting_preset(lp);
        }
        if let Some(az) = sun_az_override {
            acfg.sun_azimuth_deg = az;
        }
        if let Some(el) = sun_el_override {
            acfg.sun_elev_deg = el.clamp(4.0, 85.0);
        }
        if let Some(fog) = fog_override {
            let f = fog.clamp(0.0, 2.0);
            acfg.haze_density = f;
            acfg.valley_mist = (f * 0.65).clamp(0.0, 1.0);
        }
        if let Some(cl) = clouds_override {
            acfg.cloud_coverage = cl.clamp(0.0, 1.0);
        }
        acfg.aa_samples = aa_samples;

        let aerial = if do_volumetric_render || !pkg.volumetric_features.is_empty() {
            render_volumetric(&pkg.field, &pkg.biomes, &pkg.volumetric_features, acfg)
        } else {
            render_aerial(&pkg.field, &pkg.biomes, acfg)
        };
        let p_aer = dir.join("aerial.png");
        write_rgb8_png(&p_aer, rw, rh, &aerial).map_err(|e| io_err("write", &p_aer, e))?;

        let sat_sz = rh.min(1024);
        let sat = render_satellite(
            &pkg.field,
            &pkg.biomes,
            sat_sz,
            sat_sz,
            acfg.sun_elev_deg + 10.0,
            acfg.sun_azimuth_deg,
        );
        let p_sat = dir.join("satellite.png");
        write_rgb8_png(&p_sat, sat_sz, sat_sz, &sat).map_err(|e| io_err("write", &p_sat, e))?;

        let diag = render_diagnostic(&pkg.field, sat_sz, sat_sz);
        let dw = (sat_sz / 2) * 2;
        let p_diag = dir.join("diagnostic.png");
        write_rgb8_png(&p_diag, dw, dw, &diag).map_err(|e| io_err("write", &p_diag, e))?;
        render_summary = format!(
            " | render={:.1}ms ({rw}x{rh} {})",
            t_ren.elapsed().as_secs_f64() * 1000.0,
            acfg.lighting.name()
        );
    }

    let (lo, hi) = pkg.field.elevation_range();
    println!(
        "[strath] built {}x{} seed={} theme={} backend={} gpu={} sim={:.1}ms elev=[{:.1}m..{:.1}m] score={}/100 rivers={} wf={} lakes={} scatter={}{}{}",
        pkg.field.width,
        pkg.field.height,
        cur_seed,
        pkg.theme.name(),
        pkg.backend_name,
        pkg.used_gpu,
        pkg.total_ms,
        lo,
        hi,
        report.score,
        pkg.hydrology.rivers.len(),
        pkg.hydrology.waterfalls.len(),
        pkg.hydrology.lake_cell_count,
        pkg.scatter.len(),
        mesh_summary,
        render_summary
    );
    manifest_entries.push(format!(
        "    {{\"variant\": {}, \"dir\": \"variant_{}\", \"seed\": {}, \"elevation_m\": [{:.2}, {:.2}], \"rivers\": {}, \"waterfalls\": {}, \"eval_score\": {}, \"walkable_ratio\": {:.4}}}",
        vi,
        vi,
        cur_seed,
        lo,
        hi,
        pkg.hydrology.rivers.len(),
        pkg.hydrology.waterfalls.len(),
        report.score,
        report.walkable_ratio
    ));
    }

    if variants > 1 {
        let root_dir = Path::new(out_dir);
        std::fs::create_dir_all(root_dir).map_err(|e| io_err("create directory", root_dir, e))?;
        let manifest = format!(
            "{{\n  \"variants\": {},\n  \"base_seed\": {},\n  \"resolution\": {},\n  \"items\": [\n{}\n  ]\n}}\n",
            variants,
            base_seed,
            res,
            manifest_entries.join(",\n")
        );
        let p_man = root_dir.join("batch_manifest.json");
        std::fs::write(&p_man, manifest).map_err(|e| io_err("write", &p_man, e))?;
    }
    Ok(())
}

#[inline(never)]
fn cmd_tile(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(
        "tile",
        args,
        &[
            "--preset",
            "--dsl",
            "--res",
            "--seed",
            "--grid",
            "--lods",
            "--out",
            "--lod-error",
        ],
        &["--cpu", "--no-glb"],
    )?;

    let res = parsed.parse_usize("--res", 1025, 32, 4096)?;
    let out_dir = parsed.str_opt("--out").unwrap_or("tiles");
    let use_cpu = parsed.has("--cpu");
    let no_glb = parsed.has("--no-glb");
    let lod_err = parsed.parse_f32("--lod-error", 4.5)?;
    if lod_err <= 0.0 {
        return Err("`--lod-error` must be > 0".into());
    }
    let lod_levels = parsed.parse_usize("--lods", 4, 1, 4)?;
    let (gx, gy) = parse_grid(parsed.str_opt("--grid"))?;

    let dsl_src = load_dsl(&parsed, res)?;
    let pipe = parse_dsl(&dsl_src).map_err(|e| format!("DSL parse error: {e}"))?;
    let pref = if use_cpu {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };
    let pkg = execute_pipeline(&pipe, pref, Some(res))
        .map_err(|e| format!("pipeline execution error: {e}"))?;

    let t_exp = Instant::now();
    let cfg = TileExportConfig {
        grid_x: gx,
        grid_y: gy,
        lod_error_m: lod_err,
        lod_levels,
        export_r16: true,
        export_png: true,
        export_glb: !no_glb,
        export_splat: true,
    };
    let manifest = export_tiles(Path::new(out_dir), &pkg.field, Some(&pkg.biomes), cfg)
        .map_err(|e| format!("tile export error: {e}"))?;
    let exp_ms = t_exp.elapsed().as_secs_f64() * 1000.0;
    let tile0 = manifest
        .tiles
        .first()
        .ok_or_else(|| "tile export produced zero tiles".to_string())?;
    println!(
        "[strath] tiled {}x{} into {}x{} ({} tiles, {}x{}px/tile, 1px shared seam) | ue5_z_scale={:.2}% | tris={} | sim={:.1}ms export={:.1}ms -> {}/manifest.json",
        manifest.source_width,
        manifest.source_height,
        manifest.grid_x,
        manifest.grid_y,
        manifest.tiles.len(),
        tile0.width,
        tile0.height,
        manifest.ue5_landscape_z_scale,
        manifest.total_lod_triangles,
        pkg.total_ms,
        exp_ms,
        out_dir
    );
    Ok(())
}

#[inline(never)]
fn cmd_eval(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(
        "eval",
        args,
        &["--preset", "--dsl", "--res", "--seed"],
        &["--cpu", "--autofix"],
    )?;
    let res = parsed.parse_usize("--res", 512, 32, 4096)?;
    let use_cpu = parsed.has("--cpu");
    let do_autofix = parsed.has("--autofix");
    let dsl_src = load_dsl(&parsed, res)?;
    let pipe = parse_dsl(&dsl_src).map_err(|e| format!("DSL parse error: {e}"))?;
    let pref = if use_cpu {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };
    let mut pkg = execute_pipeline(&pipe, pref, Some(res))
        .map_err(|e| format!("execution error: {e}"))?;
    let rep = if do_autofix {
        evaluate_and_autofix(&mut pkg.field)
    } else {
        evaluate_terrain(&pkg.field)
    };
    println!("{}", rep.to_json());
    Ok(())
}

#[inline(never)]
fn cmd_diff(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut flag_args: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let tok = args[i].as_str();
        if matches!(tok, "--res" | "--out-png") {
            flag_args.push(args[i].clone());
            if let Some(v) = args.get(i + 1) {
                flag_args.push(v.clone());
                i += 2;
            } else {
                i += 1;
            }
        } else if tok.starts_with("--") {
            flag_args.push(args[i].clone());
            i += 1;
        } else {
            positional.push(tok);
            i += 1;
        }
    }
    let parsed = ParsedArgs::parse("diff", &flag_args, &["--res", "--out-png"], &["--cpu", "--json"])?;
    if positional.len() != 2 {
        return Err(
            "usage: `strath diff <before.strath> <after.strath> [--res <N>] [--cpu] [--json] [--out-png <file>]`"
                .into(),
        );
    }

    let res = parsed.parse_usize("--res", 256, 32, 4096)?;
    let use_cpu = parsed.has("--cpu");
    let as_json = parsed.has("--json");
    let pref = if use_cpu {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };

    let src_before = std::fs::read_to_string(positional[0])
        .map_err(|e| format!("failed to read `{}`: {e}", positional[0]))?;
    let src_after = std::fs::read_to_string(positional[1])
        .map_err(|e| format!("failed to read `{}`: {e}", positional[1]))?;

    let pipe_before =
        parse_dsl(&src_before).map_err(|e| format!("before DSL parse error: {e}"))?;
    let pipe_after = parse_dsl(&src_after).map_err(|e| format!("after DSL parse error: {e}"))?;

    let pkg_before = execute_pipeline(&pipe_before, pref, Some(res))
        .map_err(|e| format!("before pipeline error: {e}"))?;
    let pkg_after = execute_pipeline(&pipe_after, pref, Some(res))
        .map_err(|e| format!("after pipeline error: {e}"))?;

    let diff = compute_terrain_diff(&pkg_before.field, &pkg_after.field)?;

    if let Some(png_out) = parsed.str_opt("--out-png") {
        let rgb = render_diff_heatmap_rgb(&pkg_before.field, &pkg_after.field)?;
        let p = Path::new(png_out);
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create directory", parent, e))?;
        }
        write_rgb8_png(p, diff.width, diff.height, &rgb).map_err(|e| io_err("write", p, e))?;
    }

    if as_json {
        println!("{}", diff.to_json());
    } else {
        println!(
            "Terrain Diff ({}x{}, cell={:.1} m²):\n  Cut Volume:    {:>14.1} m³\n  Fill Volume:   {:>14.1} m³\n  Net Balance:   {:>+14.1} m³\n  RMSE Delta:    {:>10.3} m (max rise +{:.2} m / max drop -{:.2} m)\n  Slope Delta:   {:>+10.3}° | Walkability Delta: {:>+.2}%\n  Eval Score:    {} -> {} ({:+})",
            diff.width,
            diff.height,
            diff.cell_area_m2,
            diff.cut_volume_m3,
            diff.fill_volume_m3,
            diff.net_earthwork_m3,
            diff.rmse_elevation_m,
            diff.max_rise_m,
            diff.max_drop_m,
            diff.mean_slope_delta_deg,
            diff.walkable_ratio_delta * 100.0,
            diff.score_before,
            diff.score_after,
            diff.score_delta,
        );
    }
    Ok(())
}

fn parse_xy_pair(flag: &str, raw: &str) -> Result<[f32; 2], String> {
    let (xs, ys) = raw
        .split_once(',')
        .ok_or_else(|| format!("invalid `{flag}` `{raw}` (expected `x,y`, e.g. `0.1,0.5`)"))?;
    let x = xs
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid X coordinate `{xs}` in `{flag}`"))?;
    let y = ys
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid Y coordinate `{ys}` in `{flag}`"))?;
    if !x.is_finite() || !y.is_finite() {
        return Err(format!("non-finite coordinates `{raw}` in `{flag}`"));
    }
    Ok([x, y])
}

fn split_positional_and_flags<'a>(
    subcmd: &str,
    args: &'a [String],
    value_flags: &[&str],
) -> Result<(Option<&'a str>, Vec<String>), String> {
    let mut positional: Option<&'a str> = None;
    let mut flag_args: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let tok = args[i].as_str();
        if value_flags.contains(&tok) {
            flag_args.push(args[i].clone());
            if let Some(v) = args.get(i + 1) {
                flag_args.push(v.clone());
                i += 2;
            } else {
                i += 1;
            }
        } else if tok.starts_with("--") {
            flag_args.push(args[i].clone());
            i += 1;
        } else if positional.is_none() {
            positional = Some(tok);
            i += 1;
        } else {
            return Err(format!(
                "unexpected extra positional argument `{tok}` for `strath {subcmd}`"
            ));
        }
    }
    Ok((positional, flag_args))
}

#[inline(never)]
fn load_positional_or_flag_dsl(
    positional: Option<&str>,
    parsed: &ParsedArgs<'_>,
    res: usize,
    usage: &str,
) -> Result<String, String> {
    if let Some(pos) = positional {
        std::fs::read_to_string(pos).map_err(|e| format!("failed to read `{pos}`: {e}"))
    } else if parsed.str_opt("--dsl").is_some() || parsed.str_opt("--preset").is_some() {
        load_dsl(parsed, res)
    } else {
        Err(format!("usage: `{usage}`"))
    }
}

#[inline(never)]
fn cmd_profile(args: &[String]) -> Result<(), String> {
    const VFLAGS: &[&str] = &[
        "--preset", "--dsl", "--res", "--seed", "--from", "--to", "--samples", "--format", "--out",
    ];
    let (positional, flag_args) = split_positional_and_flags("profile", args, VFLAGS)?;
    let parsed = ParsedArgs::parse("profile", &flag_args, VFLAGS, &["--cpu"])?;

    let from_raw = parsed
        .str_opt("--from")
        .ok_or_else(|| "missing required `--from x0,y0` in `strath profile`".to_string())?;
    let to_raw = parsed
        .str_opt("--to")
        .ok_or_else(|| "missing required `--to x1,y1` in `strath profile`".to_string())?;
    let from_xy = parse_xy_pair("--from", from_raw)?;
    let to_xy = parse_xy_pair("--to", to_raw)?;
    let samples = parsed.parse_usize("--samples", 128, 2, 4096)?;
    let fmt = parsed
        .str_opt("--format")
        .unwrap_or("json")
        .to_ascii_lowercase();
    if !matches!(fmt.as_str(), "json" | "csv" | "svg") {
        return Err(format!(
            "unknown `--format` `{fmt}` in `strath profile` (expected: json, csv, svg)"
        ));
    }

    let res = parsed.parse_usize("--res", 256, 32, 4096)?;
    let dsl_src = load_positional_or_flag_dsl(
        positional,
        &parsed,
        res,
        "strath profile [<file.strath> | --dsl <file> | --preset <name>] --from x0,y0 --to x1,y1 [--samples 128] [--format json|csv|svg] [--out <file>]",
    )?;

    let pipe = parse_dsl(&dsl_src).map_err(|e| format!("DSL parse error: {e}"))?;
    let pref = if parsed.has("--cpu") {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };
    let pkg = execute_pipeline(&pipe, pref, Some(res))
        .map_err(|e| format!("pipeline execution error: {e}"))?;
    let prof = extract_profile(&pkg.field, from_xy, to_xy, samples)?;

    let payload = match fmt.as_str() {
        "csv" => prof.to_csv(),
        "svg" => prof.to_svg(),
        _ => prof.to_json(),
    };

    if let Some(out_path) = parsed.str_opt("--out") {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err("create directory", parent, e))?;
        }
        std::fs::write(p, &payload).map_err(|e| io_err("write", p, e))?;
        println!(
            "Profile written to {} ({} samples | L={:.1}m | 3D={:.1}m | +{:.1}m / -{:.1}m | max_grade={:.1}%)",
            p.display(),
            prof.points.len(),
            prof.horizontal_length_m,
            prof.surface_length_3d_m,
            prof.total_ascent_m,
            prof.total_descent_m,
            prof.max_grade_pct
        );
    } else {
        print!("{payload}");
        if !payload.ends_with('\n') {
            println!();
        }
    }
    Ok(())
}

#[inline(never)]
fn cmd_los(args: &[String]) -> Result<(), String> {
    const VFLAGS: &[&str] = &[
        "--preset",
        "--dsl",
        "--res",
        "--seed",
        "--from",
        "--to",
        "--tx-height",
        "--rx-height",
        "--freq-ghz",
        "--samples",
    ];
    let (positional, flag_args) = split_positional_and_flags("los", args, VFLAGS)?;
    let parsed = ParsedArgs::parse("los", &flag_args, VFLAGS, &["--cpu", "--earth-curvature", "--json"])?;

    let from_raw = parsed
        .str_opt("--from")
        .ok_or_else(|| "missing required `--from x0,y0` in `strath los`".to_string())?;
    let to_raw = parsed
        .str_opt("--to")
        .ok_or_else(|| "missing required `--to x1,y1` in `strath los`".to_string())?;
    let from_xy = parse_xy_pair("--from", from_raw)?;
    let to_xy = parse_xy_pair("--to", to_raw)?;
    let cfg = LosLinkConfig {
        tx_height_m: parsed.parse_f32("--tx-height", 30.0)?,
        rx_height_m: parsed.parse_f32("--rx-height", 20.0)?,
        freq_ghz: parsed.parse_f32("--freq-ghz", 2.4)?,
        earth_curvature: parsed.has("--earth-curvature"),
        samples: parsed.parse_usize("--samples", 257, 3, 4096)?,
    };

    let res = parsed.parse_usize("--res", 256, 32, 4096)?;
    let dsl_src = load_positional_or_flag_dsl(
        positional,
        &parsed,
        res,
        "strath los [<file.strath> | --dsl <file> | --preset <name>] --from x0,y0 --to x1,y1 [--tx-height 30] [--rx-height 20] [--freq-ghz 2.4] [--earth-curvature] [--json]",
    )?;

    let pipe = parse_dsl(&dsl_src).map_err(|e| format!("DSL parse error: {e}"))?;
    let pref = if parsed.has("--cpu") {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };
    let pkg = execute_pipeline(&pipe, pref, Some(res))
        .map_err(|e| format!("pipeline execution error: {e}"))?;
    let rep = analyze_los_link(&pkg.field, from_xy, to_xy, cfg)?;

    if parsed.has("--json") {
        println!("{}", rep.to_json());
    } else {
        println!(
            "RF LOS Link ({:.1}m @ {:.3}GHz, earth_curv={}):\n  Max F1 Radius:  {:.3} m\n  Min Clearance:  {:.2} m ({:.1}% F1) at ({:.1}m, {:.1}m) [d={:.1}m]\n  Verdict:        optical_clear={} | fresnel_60_clear={}",
            rep.distance_m,
            rep.freq_ghz,
            rep.earth_curvature,
            rep.max_fresnel_radius_m,
            rep.min_clearance_m,
            rep.min_fresnel_pct,
            rep.worst_point_m[0],
            rep.worst_point_m[1],
            rep.worst_distance_m,
            rep.optical_clear,
            rep.fresnel_60_clear
        );
    }
    Ok(())
}

#[inline(never)]
fn cmd_inspect(args: &[String]) -> Result<(), String> {
    const VFLAGS: &[&str] = &["--preset", "--dsl", "--res", "--seed"];
    let (positional, flag_args) = split_positional_and_flags("inspect", args, VFLAGS)?;
    let parsed = ParsedArgs::parse("inspect", &flag_args, VFLAGS, &["--json"])?;
    let res_override = match parsed.str_opt("--res") {
        Some(_) => Some(parsed.parse_usize("--res", 512, 32, 4096)?),
        None => None,
    };
    let dsl_src = load_positional_or_flag_dsl(
        positional,
        &parsed,
        res_override.unwrap_or(512),
        "strath inspect [<file.strath> | --dsl <file> | --preset <name>] [--res <N>] [--json]",
    )?;
    let pipe = parse_dsl(&dsl_src).map_err(|e| format!("DSL parse error: {e}"))?;
    let info = inspect_pipeline(&pipe, res_override);

    if parsed.has("--json") {
        println!("{}", info.to_json());
    } else {
        println!(
            "Pipeline Inspection:\n  World:       {}x{} ({:.0} m, max_h={:.0} m, tileable={}, seed={})\n  Stages:      {} stages (~{} tokens) | GPU erosion={} ops in {} fused batch(es)\n  Masks:       created=[{}] | consumed=[{}] | unresolved=[{}]\n  Features:    volumetric_3d={} | auto_roads={} | explicit_hydro={} | explicit_biome={}\n  Est Memory:  Host RAM ~{:.1} MiB | GPU VRAM ~{:.1} MiB",
            info.resolution,
            info.resolution,
            info.world_size_m,
            info.max_elevation_m,
            info.tileable,
            info.seed,
            info.stage_count,
            info.approx_tokens,
            info.gpu_erosion_ops,
            info.fused_gpu_batches,
            info.masks_created.join(", "),
            info.masks_consumed.join(", "),
            info.unresolved_masks.join(", "),
            info.volumetric_features,
            info.auto_roads,
            info.has_explicit_hydro,
            info.has_explicit_biome,
            info.est_host_ram_mb,
            info.est_gpu_vram_mb,
        );
    }
    Ok(())
}

#[inline(never)]
fn cmd_bench(args: &[String]) -> Result<(), String> {
    const VFLAGS: &[&str] = &[
        "--sizes", "--iters", "--droplets", "--preset", "--dsl", "--res", "--seed",
    ];
    let (positional, flag_args) = split_positional_and_flags("bench", args, VFLAGS)?;
    let parsed = ParsedArgs::parse(
        "bench",
        &flag_args,
        VFLAGS,
        &["--cpu-compare", "--cpu", "--json"],
    )?;

    // Pipeline per-operator profiling mode: `strath bench <file.strath> [--res 256] [--json]`
    if positional.is_some() || parsed.str_opt("--dsl").is_some() || parsed.str_opt("--preset").is_some() {
        let res = parsed.parse_usize("--res", 256, 32, 4096)?;
        let dsl_src = load_positional_or_flag_dsl(
            positional,
            &parsed,
            res,
            "strath bench [<file.strath> | --dsl <file> | --preset <name>] [--res 256] [--cpu] [--json]",
        )?;
        let pipe = parse_dsl(&dsl_src).map_err(|e| format!("DSL parse error: {e}"))?;
        let pref = if parsed.has("--cpu") {
            ComputeBackend::Cpu
        } else {
            ComputeBackend::Auto
        };
        let rep = benchmark_pipeline(&pipe, pref, Some(res))?;
        if parsed.has("--json") {
            println!("{}", rep.to_json());
        } else {
            println!(
                "Pipeline Profile ({}x{}, {}, gpu={}): total={:.2}ms ({:.3} MPix/s)",
                rep.resolution, rep.resolution, rep.backend, rep.used_gpu, rep.total_ms, rep.throughput_mpix_s
            );
            for (stage, ms, pct) in &rep.stages {
                println!("  {stage:<22} {ms:8.2} ms ({pct:5.1}%)");
            }
        }
        return Ok(());
    }

    let sizes_str = parsed.str_opt("--sizes").unwrap_or("1024,2048,4096");
    let sw_iters = parsed.parse_u32("--iters", 200)?;
    let droplets = parsed.parse_u32("--droplets", 500_000)?;
    let cpu_compare = parsed.has("--cpu-compare");
    let dev = active_device_info(ComputeBackend::Auto);

    let mut sizes = Vec::new();
    for tok in sizes_str.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let sz = t
            .parse::<usize>()
            .map_err(|_| format!("invalid size `{t}` in `--sizes` `{sizes_str}`"))?;
        if !(32..=4096).contains(&sz) {
            return Err(format!("benchmark size `{sz}` out of range [32..=4096]"));
        }
        sizes.push(sz);
    }
    if sizes.is_empty() {
        return Err("`--sizes` must specify at least one valid resolution".into());
    }

    println!(
        "=== strath {} Benchmark | device={} ({}) ===",
        env!("CARGO_PKG_VERSION"),
        dev.name,
        dev.backend
    );

    for sz in sizes {
        let t_init = Instant::now();
        let mut base = HeightField::new(sz, sz, WorldScale::default());
        apply_ridged(&mut base, FractalParams::default(), 2.3, 2400.0, BlendMode::Replace);
        let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
        let field_mem_mb = (sz * sz * 4 * 10) as f64 / (1024.0 * 1024.0);

        let mut hf_gpu = base.clone();
        let t_sw = Instant::now();
        let sw_g = erode_shallow_water(
            &mut hf_gpu,
            ShallowWaterConfig {
                iterations: sw_iters,
                ..ShallowWaterConfig::default()
            },
            ComputeBackend::Auto,
        );
        let sw_ms = t_sw.elapsed().as_secs_f64() * 1000.0;

        let t_dr = Instant::now();
        let dr_g = erode_droplets(
            &mut hf_gpu,
            DropletConfig {
                droplets,
                ..DropletConfig::default()
            },
            ComputeBackend::Auto,
        );
        let dr_ms = t_dr.elapsed().as_secs_f64() * 1000.0;

        let t_th = Instant::now();
        let th_g = erode_thermal(
            &mut hf_gpu,
            ThermalConfig {
                iterations: 60,
                ..ThermalConfig::default()
            },
            ComputeBackend::Auto,
        );
        let th_ms = t_th.elapsed().as_secs_f64() * 1000.0;

        let t_mesh = Instant::now();
        let mesh = build_rtin_lod_mesh(&hf_gpu, 4.0, 513);
        let mesh_ms = t_mesh.elapsed().as_secs_f64() * 1000.0;

        let mut hf_fused = base.clone();
        let t_fused = Instant::now();
        let fused_gpu = erode_fused_sequence(
            &mut hf_fused,
            &[
                GpuErosionOp::ShallowWater(ShallowWaterConfig {
                    iterations: sw_iters,
                    ..ShallowWaterConfig::default()
                }),
                GpuErosionOp::Droplets(DropletConfig {
                    droplets,
                    ..DropletConfig::default()
                }),
                GpuErosionOp::Thermal(ThermalConfig {
                    iterations: 60,
                    ..ThermalConfig::default()
                }),
            ],
            ComputeBackend::Auto,
        );
        let fused_ms = t_fused.elapsed().as_secs_f64() * 1000.0;
        let staged_total_ms = sw_ms + dr_ms + th_ms;

        println!(
            "RES={sz}x{sz} | mem~{field_mem_mb:.1}MiB | ridged={init_ms:.1}ms | SW({sw_iters}it,gpu={sw_g})={sw_ms:.1}ms | Drop({droplets},gpu={dr_g})={dr_ms:.1}ms | Thermal(60it,gpu={th_g})={th_ms:.1}ms | Staged={staged_total_ms:.1}ms vs Fused(gpu={fused_gpu})={fused_ms:.1}ms ({:.1}% faster) | RTIN_LOD={mesh_ms:.1}ms ({}tris)",
            ((staged_total_ms - fused_ms) / staged_total_ms.max(1.0)) * 100.0,
            mesh.triangle_count()
        );

        if cpu_compare && sz <= 2048 {
            let mut hf_cpu = base;
            let cpu_sw_iters = if sz >= 2048 { 40 } else { sw_iters };
            let tc_sw = Instant::now();
            erode_shallow_water(
                &mut hf_cpu,
                ShallowWaterConfig {
                    iterations: cpu_sw_iters,
                    ..ShallowWaterConfig::default()
                },
                ComputeBackend::Cpu,
            );
            let cpu_sw_ms =
                tc_sw.elapsed().as_secs_f64() * 1000.0 * (sw_iters as f64 / cpu_sw_iters.max(1) as f64);

            let tc_dr = Instant::now();
            erode_droplets(
                &mut hf_cpu,
                DropletConfig {
                    droplets,
                    ..DropletConfig::default()
                },
                ComputeBackend::Cpu,
            );
            let cpu_dr_ms = tc_dr.elapsed().as_secs_f64() * 1000.0;

            let tc_th = Instant::now();
            erode_thermal(
                &mut hf_cpu,
                ThermalConfig {
                    iterations: 60,
                    ..ThermalConfig::default()
                },
                ComputeBackend::Cpu,
            );
            let cpu_th_ms = tc_th.elapsed().as_secs_f64() * 1000.0;

            println!(
                "  CPU-ref ({sz}x{sz}): SW({sw_iters}it est)={cpu_sw_ms:.1}ms ({:.1}x speedup) | Drop({droplets})={cpu_dr_ms:.1}ms ({:.1}x) | Thermal(60it)={cpu_th_ms:.1}ms ({:.1}x)",
                cpu_sw_ms / sw_ms.max(0.1),
                cpu_dr_ms / dr_ms.max(0.1),
                cpu_th_ms / th_ms.max(0.1),
            );
        }
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(cmd) = args.first() else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match cmd.as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("strath {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "info" => cmd_info(rest),
        "presets" => cmd_presets(rest),
        "build" => cmd_build(rest),
        "tile" => cmd_tile(rest),
        "eval" => cmd_eval(rest),
        "diff" => cmd_diff(rest),
        "profile" => cmd_profile(rest),
        "los" => cmd_los(rest),
        "inspect" => cmd_inspect(rest),
        "bench" => cmd_bench(rest),
        "mcp" => {
            let _ = ParsedArgs::parse("mcp", rest, &[], &[])?;
            let mut srv = McpServer::new();
            srv.run_stdio().map_err(|e| format!("mcp io error: {e}"))
        }
        other => Err(format!(
            "unknown subcommand `{other}` (run `strath --help` for usage)"
        )),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(e) = run(&args[1..]) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
