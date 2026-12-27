use std::path::Path;
use std::time::Instant;
use strath::dsl::{execute_pipeline, parse_dsl, preset_dsl, preset_names};
use strath::erosion::{DropletConfig, ShallowWaterConfig, ThermalConfig};
use strath::eval::{evaluate_and_autofix, evaluate_terrain};
use strath::field::{HeightField, WorldScale};
use strath::gpu::{
    ComputeBackend, GpuErosionOp, active_device_info, erode_droplets, erode_fused_sequence,
    erode_shallow_water, erode_thermal,
};
use strath::io::html::write_html_inspector;
use strath::io::mesh::{build_rtin_lod_mesh, build_rtin_lod_pyramid, write_glb, write_obj, write_usda};
use strath::io::png::write_rgb8_png;
use strath::io::raster::{
    write_albedo_png, write_erosion_masks_png, write_exr, write_geotiff, write_heightmap_png,
    write_mask_png16, write_normal_map_png, write_orm_png, write_r16, write_rivers_geojson,
    write_scatter_csv, write_splatmaps, write_unity_raw,
};
use strath::mcp::McpServer;
use strath::noise::FractalParams;
use strath::render::{AerialConfig, render_aerial, render_diagnostic, render_satellite};
use strath::tectonics::{BlendMode, apply_ridged};
use strath::tiling::{TileExportConfig, export_tiles};

fn print_usage() {
    println!(
        concat!(
            "strath {} — AI-native pure Rust GPU hydraulic erosion terrain & open-world generator\n\n",
            "USAGE:\n",
            "  strath info\n",
            "  strath presets [--show <alpine|canyon|volcanic|highland>]\n",
            "  strath build [--preset <name> | --dsl <file>] [--res <N>] [--seed <S>] [--cpu]\n",
            "               [--autofix] [--out <dir>] [--render] [--render-size <WxH>] [--aa <1|2>]\n",
            "               [--export-all] [--export-masks] [--html] [--lod-error <m>]\n",
            "  strath tile  [--preset <name> | --dsl <file>] [--res <N>] [--seed <S>] [--cpu]\n",
            "               [--grid <GxG>] [--lods <1..4>] [--out <dir>] [--lod-error <m>] [--no-glb]\n",
            "  strath eval  [--preset <name> | --dsl <file>] [--res <N>] [--seed <S>] [--cpu] [--autofix]\n",
            "  strath bench [--sizes 1024,2048,4096] [--iters 200] [--droplets 250000] [--cpu-compare]\n",
            "  strath mcp\n"
        ),
        env!("CARGO_PKG_VERSION")
    );
}

fn flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn load_dsl(args: &[String], res: usize) -> Result<String, String> {
    if let Some(path) = flag_val(args, "--dsl") {
        std::fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))
    } else {
        let preset = flag_val(args, "--preset").unwrap_or("alpine");
        let seed = flag_val(args, "--seed").and_then(|s| s.parse::<u32>().ok());
        preset_dsl(preset, res, seed).ok_or_else(|| {
            format!(
                "unknown preset `{preset}` (available: {})",
                preset_names().join(", ")
            )
        })
    }
}

fn cmd_info() {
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
}

fn cmd_presets(args: &[String]) {
    if let Some(name) = flag_val(args, "--show") {
        if let Some(dsl) = preset_dsl(name, 1024, None) {
            println!("{dsl}");
        } else {
            eprintln!("unknown preset `{name}`");
            std::process::exit(1);
        }
    } else {
        println!("Built-in cinematic presets: {}", preset_names().join(", "));
        println!("Use `strath presets --show <name>` to inspect the compact pipeline DSL.");
    }
}

fn cmd_build(args: &[String]) {
    let res = flag_val(args, "--res")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(512);
    let out_dir = flag_val(args, "--out").unwrap_or("out");
    let use_cpu = has_flag(args, "--cpu");
    let do_autofix = has_flag(args, "--autofix");
    let do_render = has_flag(args, "--render") || has_flag(args, "--export-all");
    let do_export_all = has_flag(args, "--export-all");
    let do_export_masks = has_flag(args, "--export-masks") || do_export_all;
    let do_html = has_flag(args, "--html");
    let lod_err = flag_val(args, "--lod-error")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(4.5);
    let aa_samples = flag_val(args, "--aa")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 2);

    let (rw, rh) = flag_val(args, "--render-size")
        .and_then(|s| s.split_once('x'))
        .and_then(|(w, h)| Some((w.parse::<usize>().ok()?, h.parse::<usize>().ok()?)))
        .unwrap_or((1280, 720));

    let dsl_src = match load_dsl(args, res) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let pipe = match parse_dsl(&dsl_src) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("DSL parse error: {e}");
            std::process::exit(1);
        }
    };

    let pref = if use_cpu {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };
    let mut pkg = match execute_pipeline(&pipe, pref, Some(res)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("pipeline execution error: {e}");
            std::process::exit(1);
        }
    };

    let report = if do_autofix {
        evaluate_and_autofix(&mut pkg.field)
    } else {
        evaluate_terrain(&pkg.field)
    };

    let dir = Path::new(out_dir);
    std::fs::create_dir_all(dir).expect("failed to create output directory");

    // Always write 16-bit heightmap PNG + audit report JSON
    write_heightmap_png(&dir.join("height16.png"), &pkg.field)
        .expect("failed to write height16.png");
    std::fs::write(dir.join("eval_report.json"), report.to_json())
        .expect("failed to write eval_report.json");
    std::fs::write(dir.join("pipeline.strath"), &dsl_src).expect("failed to write pipeline.strath");

    let mut mesh_summary = String::new();
    if do_export_all {
        let t_exp = Instant::now();
        write_r16(&dir.join("height16.r16"), &pkg.field).expect("write r16");
        write_unity_raw(&dir.join("height16_unity.raw"), &pkg.field).expect("write unity raw");
        write_exr(&dir.join("height32.exr"), &pkg.field).expect("write exr");
        write_geotiff(&dir.join("height32.tif"), &pkg.field).expect("write geotiff");
        write_normal_map_png(&dir.join("normal.png"), &pkg.field).expect("write normal");
        write_albedo_png(&dir.join("albedo.png"), &pkg.field, &pkg.biomes).expect("write albedo");
        write_orm_png(&dir.join("orm.png"), &pkg.field, &pkg.biomes).expect("write orm");
        write_erosion_masks_png(&dir.join("erosion_masks.png"), &pkg.field, &pkg.biomes)
            .expect("write erosion masks");
        write_splatmaps(&dir.join("splat0.png"), &dir.join("splat1.png"), &pkg.biomes)
            .expect("write splatmaps");
        write_scatter_csv(&dir.join("scatter.csv"), &pkg.scatter).expect("write scatter");
        write_rivers_geojson(&dir.join("rivers.geojson"), &pkg.hydrology.rivers, &pkg.field)
            .expect("write rivers");

        let [mesh0, mesh1, mesh2, mesh3] = build_rtin_lod_pyramid(&pkg.field, lod_err, 513, true);
        for (lvl, m) in [&mesh0, &mesh1, &mesh2, &mesh3].iter().enumerate() {
            m.verify_watertight()
                .unwrap_or_else(|e| panic!("LOD{lvl} watertight check failed: {e}"));
            write_glb(&dir.join(format!("terrain_lod{lvl}.glb")), m).expect("write lod glb");
        }
        write_obj(&dir.join("terrain_lod0.obj"), &mesh0).expect("write obj");
        write_usda(&dir.join("terrain_lod0.usda"), &mesh0).expect("write usda");

        mesh_summary = format!(
            " | export={:.1}ms LOD0={}tris LOD1={}tris LOD2={}tris LOD3={}tris (watertight)",
            t_exp.elapsed().as_secs_f64() * 1000.0,
            mesh0.triangle_count(),
            mesh1.triangle_count(),
            mesh2.triangle_count(),
            mesh3.triangle_count()
        );
    }

    if do_export_masks && !pkg.masks.is_empty() {
        let mask_dir = dir.join("masks");
        std::fs::create_dir_all(&mask_dir).expect("create masks dir");
        for (name, mf) in &pkg.masks.masks {
            let safe_name: String = name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect();
            write_mask_png16(&mask_dir.join(format!("{safe_name}.png")), mf)
                .expect("write named mask png16");
        }
    }

    if do_html {
        write_html_inspector(&dir.join("inspector.html"), &pkg, &report)
            .expect("write inspector.html");
    }

    let mut render_summary = String::new();
    if do_render {
        let t_ren = Instant::now();
        let mut acfg = AerialConfig::for_theme(pkg.theme, rw, rh);
        acfg.aa_samples = aa_samples;
        let aerial = render_aerial(&pkg.field, &pkg.biomes, acfg);
        write_rgb8_png(&dir.join("aerial.png"), rw, rh, &aerial).expect("write aerial.png");

        let sat_sz = rh.min(1024);
        let sat = render_satellite(
            &pkg.field,
            &pkg.biomes,
            sat_sz,
            sat_sz,
            acfg.sun_elev_deg + 10.0,
            acfg.sun_azimuth_deg,
        );
        write_rgb8_png(&dir.join("satellite.png"), sat_sz, sat_sz, &sat)
            .expect("write satellite.png");

        let diag = render_diagnostic(&pkg.field, sat_sz, sat_sz);
        let dw = (sat_sz / 2) * 2;
        write_rgb8_png(&dir.join("diagnostic.png"), dw, dw, &diag).expect("write diagnostic.png");
        render_summary = format!(" | render={:.1}ms ({rw}x{rh})", t_ren.elapsed().as_secs_f64() * 1000.0);
    }

    let (lo, hi) = pkg.field.elevation_range();
    println!(
        "[strath] built {}x{} theme={} backend={} gpu={} sim={:.1}ms elev=[{:.1}m..{:.1}m] score={}/100 rivers={} wf={} lakes={} scatter={}{}{}",
        pkg.field.width,
        pkg.field.height,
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
}

fn cmd_tile(args: &[String]) {
    let res = flag_val(args, "--res")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1025);
    let out_dir = flag_val(args, "--out").unwrap_or("tiles");
    let use_cpu = has_flag(args, "--cpu");
    let no_glb = has_flag(args, "--no-glb");
    let lod_err = flag_val(args, "--lod-error")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(4.5);
    let lod_levels = flag_val(args, "--lods")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 4);
    let (gx, gy) = flag_val(args, "--grid")
        .and_then(|s| {
            if let Some((a, b)) = s.split_once('x') {
                Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
            } else {
                let n = s.parse::<usize>().ok()?;
                Some((n, n))
            }
        })
        .unwrap_or((4, 4));

    let dsl_src = load_dsl(args, res).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let pipe = parse_dsl(&dsl_src).unwrap_or_else(|e| {
        eprintln!("DSL parse error: {e}");
        std::process::exit(1);
    });
    let pref = if use_cpu {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };
    let pkg = execute_pipeline(&pipe, pref, Some(res)).unwrap_or_else(|e| {
        eprintln!("pipeline execution error: {e}");
        std::process::exit(1);
    });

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
        .unwrap_or_else(|e| {
            eprintln!("tile export error: {e}");
            std::process::exit(1);
        });
    let exp_ms = t_exp.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[strath] tiled {}x{} into {}x{} ({} tiles, {}x{}px/tile, 1px shared seam) | ue5_z_scale={:.2}% | tris={} | sim={:.1}ms export={:.1}ms -> {}/manifest.json",
        manifest.source_width,
        manifest.source_height,
        manifest.grid_x,
        manifest.grid_y,
        manifest.tiles.len(),
        manifest.tiles[0].width,
        manifest.tiles[0].height,
        manifest.ue5_landscape_z_scale,
        manifest.total_lod_triangles,
        pkg.total_ms,
        exp_ms,
        out_dir
    );
}

fn cmd_eval(args: &[String]) {
    let res = flag_val(args, "--res")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(512);
    let use_cpu = has_flag(args, "--cpu");
    let do_autofix = has_flag(args, "--autofix");
    let dsl_src = load_dsl(args, res).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let pipe = parse_dsl(&dsl_src).unwrap_or_else(|e| {
        eprintln!("DSL parse error: {e}");
        std::process::exit(1);
    });
    let pref = if use_cpu {
        ComputeBackend::Cpu
    } else {
        ComputeBackend::Auto
    };
    let mut pkg = execute_pipeline(&pipe, pref, Some(res)).unwrap_or_else(|e| {
        eprintln!("execution error: {e}");
        std::process::exit(1);
    });
    let rep = if do_autofix {
        evaluate_and_autofix(&mut pkg.field)
    } else {
        evaluate_terrain(&pkg.field)
    };
    println!("{}", rep.to_json());
}

fn cmd_bench(args: &[String]) {
    let sizes_str = flag_val(args, "--sizes").unwrap_or("1024,2048,4096");
    let sw_iters = flag_val(args, "--iters")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(200);
    let droplets = flag_val(args, "--droplets")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(500_000);
    let cpu_compare = has_flag(args, "--cpu-compare");
    let dev = active_device_info(ComputeBackend::Auto);

    println!(
        "=== strath {} Benchmark | device={} ({}) ===",
        env!("CARGO_PKG_VERSION"),
        dev.name,
        dev.backend
    );

    for tok in sizes_str.split(',') {
        let Ok(sz) = tok.trim().parse::<usize>() else {
            continue;
        };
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

        // Also benchmark fused single-session GPU erosion (zero intermediate host readbacks)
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
            let cpu_sw_ms = tc_sw.elapsed().as_secs_f64() * 1000.0 * (sw_iters as f64 / cpu_sw_iters as f64);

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
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 {
        print_usage();
        return;
    }
    match args[1].as_str() {
        "-h" | "--help" | "help" => print_usage(),
        "-V" | "--version" => println!("strath {}", env!("CARGO_PKG_VERSION")),
        "info" => cmd_info(),
        "presets" => cmd_presets(&args[2..]),
        "build" => cmd_build(&args[2..]),
        "tile" => cmd_tile(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "mcp" => {
            let mut srv = McpServer::new();
            if let Err(e) = srv.run_stdio() {
                eprintln!("mcp io error: {e}");
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("unknown subcommand `{other}`");
            print_usage();
            std::process::exit(1);
        }
    }
}
