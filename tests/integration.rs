use std::io::Write;
use std::process::{Command, Stdio};
use strath::dsl::{execute_pipeline, parse_dsl, preset_dsl, preset_names};
use strath::erosion::{ShallowWaterConfig, ThermalConfig};
use strath::eval::{evaluate_and_autofix, evaluate_terrain};
use strath::field::{HeightField, WorldScale};
use strath::gpu::{ComputeBackend, erode_shallow_water, erode_thermal};
use strath::io::mesh::{build_rtin_lod_mesh, encode_glb};
use strath::io::png::encode_gray16_png;
use strath::io::raster::encode_exr_f32;
use strath::mcp::{McpServer, parse_json};

#[test]
fn all_four_flagship_presets_produce_watertight_lod_ladders() {
    for &preset in preset_names() {
        let dsl = preset_dsl(preset, 128, Some(42)).unwrap();
        let pipe = parse_dsl(&dsl).unwrap();
        let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(128)).unwrap();
        assert_eq!(pkg.field.count_non_finite(), 0);

        let lod0 = build_rtin_lod_mesh(&pkg.field, 2.5, 129);
        let lod1 = build_rtin_lod_mesh(&pkg.field, 10.0, 129);
        let lod2 = build_rtin_lod_mesh(&pkg.field, 30.0, 129);
        lod0.verify_watertight()
            .unwrap_or_else(|e| panic!("{preset} LOD0 crack: {e}"));
        lod1.verify_watertight()
            .unwrap_or_else(|e| panic!("{preset} LOD1 crack: {e}"));
        lod2.verify_watertight()
            .unwrap_or_else(|e| panic!("{preset} LOD2 crack: {e}"));
        assert!(lod0.triangle_count() >= lod1.triangle_count());
        assert!(lod1.triangle_count() >= lod2.triangle_count());

        let glb = encode_glb(&lod0);
        assert_eq!(&glb[0..4], b"glTF");
        assert!(glb.len().is_multiple_of(4));
    }
}

#[test]
fn heightmap_16bit_has_no_staircase_quantization_banding_and_exr_is_exact() {
    let w = 256usize;
    let h = 32usize;
    let mut elevations = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            // Smooth ramp spanning -200m .. +3000m (3200m relief)
            let t = (x as f32 + y as f32 * 0.01) / (w as f32);
            elevations.push(-200.0 + t * 3200.0);
        }
    }
    let lo = -200.0f32;
    let hi = 3000.0f32;
    let samples: Vec<u16> = elevations
        .iter()
        .map(|&v| (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect();
    // Verify monotonic smoothness with sub-0.05m step resolution (no 8-bit 12.5m terracing!)
    for x in 1..w {
        let prev = lo + (samples[x - 1] as f32 / 65535.0) * (hi - lo);
        let cur = lo + (samples[x] as f32 / 65535.0) * (hi - lo);
        assert!(cur >= prev);
        let err = (cur - elevations[x]).abs();
        assert!(err < 0.04, "16-bit quantization error too high: {err}m");
    }
    let png = encode_gray16_png(w, h, &samples);
    assert_eq!(png[24], 16); // true 16-bit depth

    let exr = encode_exr_f32(w, h, &elevations);
    assert_eq!(&exr[0..4], &[0x76, 0x2f, 0x31, 0x01]);
    // Verify last pixel matches exact f32 bit-for-bit
    let last_bytes = &exr[exr.len() - 4..];
    let last_f32 = f32::from_le_bytes([last_bytes[0], last_bytes[1], last_bytes[2], last_bytes[3]]);
    assert_eq!(last_f32.to_bits(), elevations[w * h - 1].to_bits());
}

#[test]
fn dsl_handles_comments_edge_cases_and_rejects_malformed_input_gracefully() {
    assert!(parse_dsl("").is_err());
    assert!(parse_dsl("# comment only\n   ").is_err());

    let bad_op = parse_dsl("world 32 | unknown_magic_node foo=1").unwrap();
    assert!(execute_pipeline(&bad_op, ComputeBackend::Cpu, None).is_err());

    let bad_tok = parse_dsl("world 32 | ridged badtoken");
    assert!(bad_tok.is_err());

    // Zero-iteration edge cases must never divide-by-zero or produce NaN
    let edge = parse_dsl(
        "# minimal safe edge pipeline\n\
         world 32 size=1000 max_h=500 sea=0\n\
         | ridged freq=2 oct=3 amp=400\n\
         | erode_sw iters=0\n\
         | erode_drop count=0\n\
         | thermal iters=0\n\
         | erode_glacial iters=0\n\
         | erode_coastal iters=0",
    )
    .unwrap();
    let mut pkg = execute_pipeline(&edge, ComputeBackend::Auto, None).unwrap();
    assert_eq!(pkg.field.count_non_finite(), 0);
    let rep = evaluate_and_autofix(&mut pkg.field);
    assert_eq!(rep.non_finite_count, 0);
}

#[test]
fn gpu_and_cpu_erosion_stability_under_extreme_relief() {
    let mut hf = HeightField::new(
        64,
        64,
        WorldScale {
            world_size_m: 1024.0,
            max_elevation_m: 4000.0,
            sea_level_m: 0.0,
            tileable: true,
        },
    );
    for y in 0..64 {
        for x in 0..64 {
            let i = hf.idx(x, y);
            hf.bedrock[i] = if (x + y) % 7 == 0 { 3200.0 } else { 200.0 };
        }
    }
    let vol0 = hf.total_solid_volume_m3();
    erode_thermal(
        &mut hf,
        ThermalConfig {
            iterations: 50,
            talus_angle_deg: 30.0,
            bedrock_angle_deg: 40.0,
            rate: 0.4,
        },
        ComputeBackend::Auto,
    );
    let vol1 = hf.total_solid_volume_m3();
    let rel = (vol1 - vol0).abs() / vol0.abs().max(1.0);
    assert!(rel < 1e-4, "extreme thermal mass drift: {rel}");

    erode_shallow_water(
        &mut hf,
        ShallowWaterConfig {
            iterations: 60,
            ..ShallowWaterConfig::default()
        },
        ComputeBackend::Auto,
    );
    assert_eq!(hf.count_non_finite(), 0);
    let rep = evaluate_terrain(&hf);
    assert_eq!(rep.non_finite_count, 0);
}

#[test]
fn mcp_error_handling_and_protocol_conformance() {
    let mut srv = McpServer::new();
    // Malformed JSON -> -32700 parse error
    let parse_err = srv.handle_message("{broken json").unwrap();
    assert!(parse_err.contains("-32700"));

    // Notification (no id) -> no response
    assert!(
        srv.handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none()
    );

    // Unknown method -> -32601
    let meth_err = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":9,"method":"foo/bar"}"#)
        .unwrap();
    assert!(meth_err.contains("-32601"));

    // Eval before generate -> tool isError=true
    let early_eval = srv
        .handle_message(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"strath_eval","arguments":{}}}"#,
        )
        .unwrap();
    assert!(early_eval.contains("\"isError\":true"));

    // Unknown tool -> isError=true
    let bad_tool = srv
        .handle_message(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"nonexistent","arguments":{}}}"#,
        )
        .unwrap();
    assert!(bad_tool.contains("\"isError\":true"));
}

#[test]
fn cli_binary_subcommands_and_stdio_mcp_pipe_work() {
    let bin = env!("CARGO_BIN_EXE_strath");

    let info_out = Command::new(bin).arg("info").output().unwrap();
    assert!(info_out.status.success());
    let info_str = String::from_utf8_lossy(&info_out.stdout);
    assert!(info_str.contains("strath "));

    let eval_out = Command::new(bin)
        .args(["eval", "--preset", "alpine", "--res", "64", "--autofix"])
        .output()
        .unwrap();
    assert!(eval_out.status.success());
    let eval_json = String::from_utf8_lossy(&eval_out.stdout);
    let parsed = parse_json(&eval_json).expect("CLI eval output must be valid JSON");
    assert!(parsed.get("score").is_some());

    // Spawn real `strath mcp` over stdio pipes
    let mut child = Command::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"strath_list","arguments":{{}}}}}}"#
        )
        .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "expected 3 JSON-RPC responses, got: {stdout}");
    assert!(lines[0].contains("\"protocolVersion\""));
    assert!(lines[1].contains("strath_export"));
    assert!(lines[2].contains("\"isError\":false"));
}

#[test]
fn real_world_dem_import_level_design_and_6op_fused_gpu_pipeline() {
    let dir = std::env::temp_dir().join("strath_integration_v31_dem");
    std::fs::create_dir_all(&dir).unwrap();
    let asc_path = dir.join("ridge_tile.asc");
    let mut asc = String::from(
        "ncols 8\nnrows 8\nxllcorner 0\nyllcorner 0\ncellsize 250\nNODATA_value -9999\n",
    );
    for y in 0..8 {
        for x in 0..8 {
            if x == 3 && y == 3 {
                asc.push_str("-9999 ");
            } else {
                let elev = 200.0 + ((x as f32 - 3.5).abs() + (y as f32 - 3.5).abs()) * 240.0;
                asc.push_str(&format!("{elev:.1} "));
            }
        }
        asc.push('\n');
    }
    std::fs::write(&asc_path, &asc).unwrap();

    let dsl = format!(
        "world res=64 size=2048 max_h=2000 sea=350 seed=11 \
        | import_dem path=\"{}\" \
        | erode_glacial snowline=1100 strength=0.7 iters=12 \
        | erode_sw iters=25 rain=0.02 evap=0.015 \
        | erode_drop count=8192 radius=3 \
        | erode_coastal band=30 strength=0.6 iters=10 \
        | erode_wind iters=12 azimuth=300 strength=0.35 \
        | thermal iters=15 talus=32 rock=50 \
        | hydro fill_lakes=false carve=8 \
        | stamp_plateau cx=0.5 cy=0.5 radius=160 falloff=100 elev=750 \
        | flatten_spline points=0.1,0.5;0.5,0.5;0.9,0.5 width=44 falloff=80 elev=750",
        asc_path.display()
    );
    let pipe = parse_dsl(&dsl).unwrap();
    let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(64)).unwrap();
    assert_eq!(pkg.field.count_non_finite(), 0);
    // All 6 consecutive erosion ops must coalesce into a single fused GPU pass!
    assert!(
        pkg.stage_timings_ms
            .iter()
            .any(|(name, _)| name == "gpu_fused(6ops)"),
        "expected gpu_fused(6ops), got {:?}",
        pkg.stage_timings_ms
    );
    // Plateau & roadbed center must be graded cleanly to ~750m
    assert!((pkg.field.elevation(32, 32) - 750.0).abs() < 1.0);
    let lod = build_rtin_lod_mesh(&pkg.field, 4.0, 65);
    lod.verify_watertight().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v32_mask_graph_geotiff_unity_raw_multi_lod_and_html_inspector_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v32_cli");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let dsl_path = dir.join("masked_world.strath");
    let dsl = "\
world res=64 size=2048 max_h=1600 sea=0 seed=23
| ridged freq=1.8 oct=5 sharp=2.2 amp=1400 mode=replace
| mask_height min=650 max=1600 falloff=150 out=alpine_zone
| mask_slope min_deg=24 max_deg=85 falloff=6 out=cliff_zone
| mask_combine a=alpine_zone b=cliff_zone op=mul out=alpine_cliff
| mask_blur src=alpine_cliff radius=2 out=cliff_soft
| apply_hardness mask=cliff_soft min=0.15 max=0.95
| swiss freq=4.5 oct=4 amp=140 mode=add mask=alpine_zone
| thermal iters=12 talus=32 rock=50
| hydro fill_lakes=false
| biome theme=alpine
| scatter min_dist=36 max=1000 mask=!cliff_soft
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let status = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--export-all",
            "--export-masks",
            "--html",
            "--render-size",
            "320x180",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "strath build failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );

    // Verify all v3.2.0 outputs exist and are non-empty
    for rel in [
        "height32.tif",
        "height16_unity.raw",
        "terrain_lod0.glb",
        "terrain_lod1.glb",
        "terrain_lod2.glb",
        "terrain_lod3.glb",
        "inspector.html",
        "masks/alpine_zone.png",
        "masks/cliff_soft.png",
    ] {
        let p = out_dir.join(rel);
        assert!(p.exists(), "missing expected v3.2.0 export: {rel}");
        assert!(std::fs::metadata(&p).unwrap().len() > 64);
    }

    // Verify exported GeoTIFF can be directly re-imported by `import_dem`!
    let tif_path = out_dir.join("height32.tif");
    let reimport_dsl = format!(
        "world res=64 size=2048 max_h=1600 sea=0 | import_dem path=\"{}\"",
        tif_path.display()
    );
    let pipe = parse_dsl(&reimport_dsl).unwrap();
    let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
    assert_eq!(pkg.field.count_non_finite(), 0);
    let (lo, hi) = pkg.field.elevation_range();
    assert!(hi - lo > 400.0, "reimported GeoTIFF lost relief: {lo}..{hi}");

    let html = std::fs::read_to_string(out_dir.join("inspector.html")).unwrap();
    assert!(html.contains("alpine_cliff"));
    assert!(html.contains("Elevation Cross-Section Profiler"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v33_zero_panic_cli_error_handling_and_volumetric_lighting_export() {
    let bin = env!("CARGO_BIN_EXE_strath");

    // 1. Malformed / missing / invalid CLI arguments must NEVER panic and must report clean errors
    let bad_invocations: &[&[&str]] = &[
        &["build", "--res"],
        &["build", "--res", "not_a_number"],
        &["build", "--res", "0"],
        &["build", "--render-size", "badformat"],
        &["build", "--lighting", "moonlight"],
        &["build", "--unknown-flag"],
        &["build", "--dsl", "definitely_nonexistent_file_v33.strath"],
        &["tile", "--grid", "0x4"],
        &["bench", "--sizes", "abc"],
        &["bogus_subcmd"],
    ];
    for &argv in bad_invocations {
        let out = Command::new(bin).args(argv).output().unwrap();
        assert!(
            !out.status.success(),
            "expected non-zero exit for `{argv:?}`"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked"),
            "CLI panicked on `{argv:?}`: {stderr}"
        );
        assert!(
            stderr.contains("error:"),
            "expected clean `error:` message for `{argv:?}`, got: {stderr}"
        );
    }

    // 2. End-to-end 3D volumetric arch/overhang + alpenglow atmosphere lighting CLI build
    let dir = std::env::temp_dir().join("strath_integration_v33_vol");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let dsl_path = dir.join("arch_world.strath");
    let dsl = "\
world res=64 size=1024 max_h=600 sea=0 seed=9
| fbm freq=1.6 oct=4 amp=240 mode=replace
| carve_arch cx=0.5 cy=0.5 span=180 height=120 length=140 roof=55
| overhang_cliff cx=0.72 cy=0.68 radius=100 depth=80 height=70
| hydro fill_lakes=false
| biome theme=canyon
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--render",
            "--render-size",
            "240x135",
            "--lighting",
            "alpenglow",
            "--sun-az",
            "215",
            "--sun-el",
            "10",
            "--fog",
            "0.45",
            "--clouds",
            "0.6",
            "--volumetric-mesh",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.3 volumetric + alpenglow CLI failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_dir.join("terrain_volumetric.glb").exists());
    assert!(out_dir.join("terrain_volumetric.obj").exists());
    assert!(out_dir.join("aerial.png").exists());

    let glb = std::fs::read(out_dir.join("terrain_volumetric.glb")).unwrap();
    assert_eq!(&glb[0..4], b"glTF");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v34_geojson_roundtrip_and_textured_pbr_glb_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v34_geo_pbr");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Export rivers.geojson + textured PBR .glb via CLI (`--export-all`)
    let out_dir = dir.join("world_a");
    let build = Command::new(bin)
        .args([
            "build",
            "--preset",
            "alpine",
            "--res",
            "64",
            "--seed",
            "42",
            "--export-all",
            "--render-size",
            "240x135",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.4 build --export-all failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    // Also test standalone `--textured-glb` flag without `--export-all`
    let pbr_only_dir = dir.join("world_pbr_only");
    let pbr_only = Command::new(bin)
        .args([
            "build",
            "--preset",
            "alpine",
            "--res",
            "64",
            "--seed",
            "42",
            "--textured-glb",
            "--out",
            pbr_only_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pbr_only.status.success(),
        "v3.4 build --textured-glb failed: {}",
        String::from_utf8_lossy(&pbr_only.stderr)
    );

    for pbr_path in [
        out_dir.join("terrain_pbr_lod0.glb"),
        pbr_only_dir.join("terrain_pbr_lod0.glb"),
    ] {
        let bytes = std::fs::read(&pbr_path).expect("missing terrain_pbr_lod0.glb");
        assert!(bytes.len() > 1024);
        assert_eq!(&bytes[0..4], b"glTF");
        let total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        assert_eq!(total_len, bytes.len());
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(json_len % 4, 0);
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap();
        assert!(json_str.contains("\"baseColorTexture\""));
        assert!(json_str.contains("\"normalTexture\""));
        assert!(json_str.contains("\"occlusionTexture\""));
        assert!(json_str.contains("\"metallicRoughnessTexture\""));
        assert!(json_str.contains("\"TEXCOORD_0\""));
        assert!(json_str.contains("\"TANGENT\""));
        assert!(json_str.contains("\"image/png\""));
        // Embedded binary chunk must contain at least 3 PNG headers (albedo, normal, orm)
        let bin_start = 20 + json_len + 8;
        let png_headers = bytes[bin_start..]
            .windows(8)
            .filter(|w| *w == b"\x89PNG\r\n\x1a\n")
            .count();
        assert!(
            png_headers >= 3,
            "expected >=3 embedded PNG textures in PBR GLB, found {png_headers}"
        );
    }

    // 2. Roundtrip re-import exported `rivers.geojson` onto a fresh terrain via `import_geojson`
    let rivers_path = out_dir.join("rivers.geojson");
    assert!(rivers_path.exists(), "missing rivers.geojson");
    let base_dsl = "\
world res=64 size=9600 max_h=1200 sea=0 seed=77
| fbm freq=1.4 oct=4 amp=180 mode=replace
| normalize min=450 max=700
| hydro fill_lakes=false
";
    let base_pkg = execute_pipeline(&parse_dsl(base_dsl).unwrap(), ComputeBackend::Cpu, Some(64))
        .unwrap();

    let carved_dsl = format!(
        "{base_dsl}| import_geojson path=\"{}\" mode=river width=140 depth=32 falloff=180\n",
        rivers_path.display()
    );
    let carved_pkg =
        execute_pipeline(&parse_dsl(&carved_dsl).unwrap(), ComputeBackend::Cpu, Some(64)).unwrap();
    assert_eq!(carved_pkg.field.count_non_finite(), 0);

    let max_carve = base_pkg
        .field
        .bedrock
        .iter()
        .zip(&carved_pkg.field.bedrock)
        .map(|(&a, &b)| a - b)
        .fold(0.0f32, f32::max);
    let max_river_depth = carved_pkg
        .field
        .river_depth
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    assert!(
        max_carve > 5.0 && max_river_depth > 4.0,
        "roundtrip import_geojson should carve hydrographic channel (max_carve={max_carve}, max_river_depth={max_river_depth})"
    );

    // 3. Malformed GeoJSON must return clean error without panicking
    let bad_geo = dir.join("broken.geojson");
    std::fs::write(&bad_geo, r#"{"type":"FeatureCollection","features":[broken"#).unwrap();
    let bad_dsl = format!(
        "world res=64 size=2048 max_h=1000 sea=0 | import_geojson path=\"{}\" mode=river",
        bad_geo.display()
    );
    let err = execute_pipeline(&parse_dsl(&bad_dsl).unwrap(), ComputeBackend::Cpu, Some(64));
    assert!(err.is_err(), "malformed GeoJSON must return Err");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v35_insolation_volumetric_render_and_usda_pbr_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v35_sol_vol_usd");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let dsl_path = dir.join("sol_arch.strath");
    let dsl = "\
world res=64 size=1024 max_h=700 sea=0 seed=35
| ridged freq=1.8 oct=5 sharp=2.1 amp=420 mode=replace
| mask_insolation lat=45 out=sun_mask
| carve_arch cx=0.5 cy=0.5 span=180 height=120 length=140 roof=55
| overhang_cliff cx=0.72 cy=0.68 radius=100 depth=80 height=70
| hydro fill_lakes=false
| biome theme=canyon lat=36
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--export-all",
            "--export-masks",
            "--volumetric-render",
            "--render-size",
            "200x120",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5 build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    assert!(out_dir.join("masks/sun_mask.png").exists());
    assert!(out_dir.join("aerial.png").exists());
    let usda = std::fs::read_to_string(out_dir.join("terrain_lod0.usda")).unwrap();
    assert!(usda.contains("UsdPreviewSurface"));
    assert!(usda.contains("UsdUVTexture"));
    assert!(usda.contains("UsdPrimvarReader_float2"));
    assert!(usda.contains("rel material:binding = </TerrainRoot/Looks/TerrainPBR>"));
    assert!(usda.contains("@./albedo.png@"));
    assert!(usda.contains("@./normal.png@"));
    assert!(usda.contains("@./orm.png@"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v351_contours_geojson_and_plunge_pool_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v351_contours");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Standalone `--contours 50` CLI export
    let out_cnt = dir.join("cnt_only");
    let res = Command::new(bin)
        .args([
            "build",
            "--preset",
            "highland",
            "--res",
            "64",
            "--seed",
            "51",
            "--contours",
            "50",
            "--out",
            out_cnt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.1 build --contours failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let cnt_text = std::fs::read_to_string(out_cnt.join("contours.geojson")).unwrap();
    let parsed = parse_json(&cnt_text).expect("contours.geojson must be valid JSON");
    assert_eq!(
        parsed.get("type").and_then(|v| v.as_str()),
        Some("FeatureCollection")
    );
    assert!(cnt_text.contains("\"elevation_m\""));
    assert!(cnt_text.contains("\"is_index\":true"));

    // 2. Invalid `--contours 0` rejected cleanly without panic
    let bad = Command::new(bin)
        .args(["build", "--preset", "alpine", "--res", "64", "--contours", "0"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(!stderr.contains("panicked") && stderr.contains("error:"));

    // 3. Explicit `plunge_pools` DSL stage executes cleanly with zero NaNs
    let dsl = "world res=64 size=2048 max_h=1200 sea=0 seed=15 \
        | highland relief=1100 \
        | hydro fill_lakes=true min_flow=120 wf_slope=20 wf_flow=200 \
        | plunge_pools slope=20";
    let pkg = execute_pipeline(&parse_dsl(dsl).unwrap(), ComputeBackend::Cpu, Some(64)).unwrap();
    assert_eq!(pkg.field.count_non_finite(), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v352_auto_road_switchback_roads_geojson_and_esri_asc_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v352_road_asc");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let dsl_path = dir.join("alpine_pass.strath");
    let dsl = "\
world res=64 size=2048 max_h=1200 sea=0 seed=52
| ridged freq=1.6 oct=5 sharp=2.0 amp=780 mode=replace
| hydro fill_lakes=true min_lake=4.0
| auto_road from=0.15,0.20 to=0.85,0.80 max_grade=0.12 width=14 falloff=18
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--export-roads",
            "--export-asc",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.2 build --export-roads --export-asc failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    // 1. Validate exported roads.geojson schema & properties
    let roads_text = std::fs::read_to_string(out_dir.join("roads.geojson")).unwrap();
    let parsed = parse_json(&roads_text).expect("roads.geojson must be valid JSON");
    assert_eq!(
        parsed.get("type").and_then(|v| v.as_str()),
        Some("FeatureCollection")
    );
    assert!(roads_text.contains("\"LineString\""));
    assert!(roads_text.contains("\"length_m\""));
    assert!(roads_text.contains("\"max_grade\""));
    assert!(roads_text.contains("\"width_m\":14.00"));

    // 2. Validate symmetrical ESRI ASCII .asc export roundtrips cleanly through import_dem
    let asc_path = out_dir.join("height32.asc");
    assert!(asc_path.exists());
    let reimport_dsl = format!(
        "world res=64 size=2048 max_h=1200 sea=0 | import_dem path=\"{}\"",
        asc_path.display()
    );
    let re_pkg =
        execute_pipeline(&parse_dsl(&reimport_dsl).unwrap(), ComputeBackend::Cpu, Some(64))
            .unwrap();
    assert_eq!(re_pkg.field.count_non_finite(), 0);
    let (lo, hi) = re_pkg.field.elevation_range();
    assert!(hi - lo > 200.0, "reimported .asc lost relief: {lo}..{hi}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v353_terrain_diff_cut_fill_cli_and_heatmap_png() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v353_diff");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let before_path = dir.join("before.strath");
    let after_path = dir.join("after.strath");
    let png_path = dir.join("diff_heatmap.png");

    let base = "\
world res=64 size=1024 max_h=800 sea=0 seed=53
| ridged freq=1.6 oct=5 sharp=2.0 amp=600 mode=replace
| hydro fill_lakes=false
";
    let modified = format!(
        "{base}| stamp_plateau cx=0.5 cy=0.5 radius=160 falloff=80 elev=420\n\
         | auto_road from=0.15,0.20 to=0.85,0.80 max_grade=0.12 width=16 falloff=20\n"
    );
    std::fs::write(&before_path, base).unwrap();
    std::fs::write(&after_path, &modified).unwrap();

    let out = Command::new(bin)
        .args([
            "diff",
            before_path.to_str().unwrap(),
            after_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--json",
            "--out-png",
            png_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "strath diff failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed = parse_json(&stdout).expect("strath diff --json must output valid JSON");
    let cut = parsed
        .get("cut_volume_m3")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let fill = parsed
        .get("fill_volume_m3")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    assert!(
        cut > 1000.0 || fill > 1000.0,
        "expected substantial cut/fill volume from plateau + road grading, got cut={cut}, fill={fill}"
    );
    assert!(parsed.get("rmse_elevation_m").is_some());
    assert!(parsed.get("score_delta").is_some());

    let png_bytes = std::fs::read(&png_path).expect("missing diff_heatmap.png");
    assert_eq!(&png_bytes[0..8], b"\x89PNG\r\n\x1a\n");

    // Bad argument count must return clean error without panic
    let bad = Command::new(bin)
        .args(["diff", before_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(!stderr.contains("panicked") && stderr.contains("error:"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v354_watershed_mask_and_zero_sim_inspect_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v354_ws_inspect");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Instant zero-simulation `strath inspect --preset alpine --res 2048 --json`
    let insp_preset = Command::new(bin)
        .args(["inspect", "--preset", "alpine", "--res", "2048", "--json"])
        .output()
        .unwrap();
    assert!(
        insp_preset.status.success(),
        "strath inspect preset failed: {}",
        String::from_utf8_lossy(&insp_preset.stderr)
    );
    let insp_json = String::from_utf8_lossy(&insp_preset.stdout);
    let parsed = parse_json(&insp_json).expect("strath inspect --json must emit valid JSON");
    assert_eq!(parsed.get("gpu_erosion_ops").and_then(|v| v.as_f64()), Some(5.0));
    assert!(parsed.get("est_host_ram_mb").and_then(|v| v.as_f64()).unwrap_or(0.0) > 400.0);

    // 2. Inspect a custom `.strath` file using `mask_watershed` and build with `--export-masks`
    let dsl_path = dir.join("basins.strath");
    let dsl = "\
world res=64 size=2048 max_h=1200 sea=0 seed=54
| ridged freq=1.6 oct=5 sharp=2.0 amp=900 mode=replace
| mask_watershed top=6 out=basins
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp_file = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp_file.status.success());
    let fjson = String::from_utf8_lossy(&insp_file.stdout);
    assert!(fjson.contains("\"basins\""));

    let out_dir = dir.join("out");
    let built = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--export-all",
            "--export-masks",
            "--render-size",
            "160x90",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "v3.5.4 build with mask_watershed failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    assert!(out_dir.join("masks/basins.png").exists());
    let ws_text = std::fs::read_to_string(out_dir.join("watersheds.json")).unwrap();
    let ws_parsed = parse_json(&ws_text).expect("watersheds.json must be valid JSON");
    assert!(ws_parsed.get("basin_count").and_then(|v| v.as_f64()).unwrap_or(0.0) >= 1.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v355_snow_drift_dsl_mask_and_wasm_in_memory_pipeline() {
    use strath::wasm_api::{
        diff_dsl_json, export_textured_glb_bytes, generate_and_eval_json, inspect_dsl_json,
        render_aerial_png_bytes,
    };

    let dsl = "\
world res=64 size=2048 max_h=2200 sea=0 seed=55
| ridged freq=1.6 oct=5 sharp=2.2 amp=1900 mode=replace
| mask_snow_drift snowline=950 max_slope=38 azimuth=305 iters=20 out=snow_depth
| hydro fill_lakes=false
| biome theme=alpine
| scatter min_dist=32 max=1500 mask=!snow_depth
";
    let insp = inspect_dsl_json(dsl, None).unwrap();
    assert!(insp.contains("\"snow_depth\""));

    let generated = generate_and_eval_json(dsl, 64, None).unwrap();
    let parsed = parse_json(&generated).unwrap();
    assert_eq!(parsed.get("status").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(parsed.get("masks").and_then(|v| v.as_f64()), Some(1.0));

    let png = render_aerial_png_bytes(dsl, 64, 128, 72, Some("golden_hour")).unwrap();
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");

    let glb = export_textured_glb_bytes(dsl, 64, 8.0).unwrap();
    assert_eq!(&glb[0..4], b"glTF");

    let diff = diff_dsl_json(
        "world res=64 size=2048 max_h=2200 sea=0 | ridged freq=1.6 oct=4 amp=1500 mode=replace | hydro fill_lakes=false",
        dsl,
        64,
    )
    .unwrap();
    assert!(diff.contains("\"cut_volume_m3\""));
}

#[test]
fn v356_viewshed_dsl_mask_and_multi_seed_variants_batch_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v356_vis_variants");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. DSL `mask_viewshed` + `--variants 3` batch generation into `variant_0..2/` + `batch_manifest.json`
    let dsl_path = dir.join("watchtower.strath");
    let dsl = "\
world res=64 size=2048 max_h=1200 sea=0 seed=100
| ridged freq=1.8 oct=5 sharp=2.1 amp=850 mode=replace
| mask_viewshed x=0.5 y=0.5 height=25 radius=3000 out=vis_mask
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("batch");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--variants",
            "3",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.6 build --variants 3 failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    for vi in 0..3 {
        let vdir = out_dir.join(format!("variant_{vi}"));
        assert!(vdir.join("height16.png").exists(), "missing variant_{vi}/height16.png");
        assert!(vdir.join("eval_report.json").exists(), "missing variant_{vi}/eval_report.json");
        assert!(vdir.join("masks/vis_mask.png").exists(), "missing variant_{vi}/masks/vis_mask.png");
    }

    let manifest_text = std::fs::read_to_string(out_dir.join("batch_manifest.json")).unwrap();
    let parsed = parse_json(&manifest_text).expect("batch_manifest.json must be valid JSON");
    assert_eq!(parsed.get("variants").and_then(|v| v.as_f64()), Some(3.0));
    assert_eq!(parsed.get("base_seed").and_then(|v| v.as_f64()), Some(100.0));
    assert!(manifest_text.contains("\"seed\": 100"));
    assert!(manifest_text.contains("\"seed\": 101"));
    assert!(manifest_text.contains("\"seed\": 102"));

    // Invalid `--variants 0` or `--variants 64` rejected cleanly without panic
    for bad_n in ["0", "64"] {
        let bad = Command::new(bin)
            .args(["build", "--preset", "alpine", "--res", "64", "--variants", bad_n])
            .output()
            .unwrap();
        assert!(!bad.status.success());
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(!stderr.contains("panicked") && stderr.contains("error:"));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v357_landslide_hazard_dsl_and_quantized_web_tile_json() {
    use strath::wasm_api::{export_web_tile_json_str, generate_and_eval_json, inspect_dsl_json};

    let dsl = "\
world res=64 size=2048 max_h=1800 sea=0 seed=57
| ridged freq=1.8 oct=5 sharp=2.2 amp=1500 mode=replace
| thermal iters=20 talus=32 rock=50
| hydro fill_lakes=false
| mask_landslide cohesion=4.0 friction_deg=32 wetness=0.5 out=hazard
| biome theme=alpine
| scatter min_dist=32 max=1500 mask=!hazard
";
    let insp = inspect_dsl_json(dsl, None).unwrap();
    assert!(insp.contains("\"hazard\""));

    let gen_json = generate_and_eval_json(dsl, 64, None).unwrap();
    let gp = parse_json(&gen_json).unwrap();
    assert_eq!(gp.get("status").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(gp.get("masks").and_then(|v| v.as_f64()), Some(1.0));

    let tile_json = export_web_tile_json_str(dsl, 64, 8.0).unwrap();
    let tp = parse_json(&tile_json).expect("web tile JSON must parse cleanly");
    assert_eq!(
        tp.get("format").and_then(|v| v.as_str()),
        Some("strath_web_tile_v1")
    );
    assert!(tp.get("positions_u16").is_some());
    assert!(tp.get("indices").is_some());
    assert!(tp.get("elevation_max_m").and_then(|v| v.as_f64()).unwrap_or(0.0) > 400.0);
}

#[test]
fn v358_geomorphon_landform_dsl_and_hypsometric_eval() {
    use strath::wasm_api::{generate_and_eval_json, inspect_dsl_json};

    let dsl = "\
world res=64 size=2048 max_h=1600 sea=0 seed=58
| ridged freq=1.6 oct=5 sharp=2.2 amp=1400 mode=replace
| hydro fill_lakes=false
| mask_landform class=ridge,peak radius=160 flatness=1.5 out=crests
| mask_landform class=valley,hollow radius=160 flatness=1.5 out=basins
| biome theme=alpine
| scatter min_dist=28 max=1500 mask=basins
";
    let insp = inspect_dsl_json(dsl, None).unwrap();
    assert!(insp.contains("\"crests\"") && insp.contains("\"basins\""));

    let gen_json = generate_and_eval_json(dsl, 64, None).unwrap();
    let gp = parse_json(&gen_json).unwrap();
    assert_eq!(gp.get("status").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(gp.get("masks").and_then(|v| v.as_f64()), Some(2.0));

    let ev = gp.get("eval").expect("eval section must exist");
    let hi = ev
        .get("hypsometric_integral")
        .and_then(|v| v.as_f64())
        .expect("hypsometric_integral must exist");
    assert!((0.0..=1.0).contains(&hi), "HI out of range: {hi}");
    let stage = ev
        .get("geological_stage")
        .and_then(|v| v.as_str())
        .expect("geological_stage must exist");
    assert!(matches!(stage, "youthful" | "mature" | "old"));
    let curve = ev
        .get("hypsometric_curve")
        .and_then(|v| v.as_array())
        .expect("hypsometric_curve must be a JSON array");
    assert_eq!(curve.len(), 11, "hypsometric_curve must have 11 quantiles");
    assert!((curve[0].as_f64().unwrap() - 0.0).abs() < 1e-4);
    assert!((curve[10].as_f64().unwrap() - 1.0).abs() < 1e-4);
    for w in curve.windows(2) {
        assert!(w[1].as_f64().unwrap() >= w[0].as_f64().unwrap() - 1e-6);
    }
}

#[test]
fn v359_flood_sim_mask_geojson_and_import_asc_closed_loop() {
    use strath::field::{HeightField, WorldScale};
    use strath::io::raster::write_esri_asc;

    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v359_flood_asc");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Export a synthetic crater/bowl world to real ESRI ASCII Grid `.asc`
    let mut src_hf = HeightField::new(
        65,
        65,
        WorldScale {
            world_size_m: 1280.0,
            max_elevation_m: 800.0,
            sea_level_m: 0.0,
            tileable: false,
        },
    );
    for y in 0..65 {
        for x in 0..65 {
            let r_m = (x as f32 - 32.0).hypot(y as f32 - 32.0) * 20.0;
            let i = src_hf.idx(x, y);
            src_hf.bedrock[i] = if r_m < 280.0 {
                let u = r_m / 280.0;
                180.0 - 50.0 * (1.0 - u * u)
            } else {
                180.0 + ((x as f32) * 0.6)
            };
        }
    }
    let asc_path = dir.join("crater_dem.asc");
    write_esri_asc(&asc_path, &src_hf).unwrap();

    // 2. Run a full closed-loop pipeline importing the `.asc` via `import_asc`, running `mask_flood`,
    //    `mask_landform`, and exporting `flood_zones.geojson` + masks via CLI!
    let dsl_path = dir.join("closed_loop.strath");
    let asc_str = asc_path.to_string_lossy().replace('\\', "/");
    let dsl = format!(
        "\
world res=65 size=1280 max_h=800 sea=0 seed=59
| import_asc path=\"{asc_str}\" sync_scale=true
| mask_flood mode=lake out=flood_mask
| mask_landform class=valley,pit radius=120 flatness=1.5 out=basins
| hydro fill_lakes=false
| biome theme=alpine
"
    );
    std::fs::write(&dsl_path, &dsl).unwrap();

    let out_dir = dir.join("out");
    let out = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "65",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "v3.5.9 closed-loop import_asc + mask_flood build failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    assert!(out_dir.join("masks/flood_mask.png").exists());
    assert!(out_dir.join("masks/basins.png").exists());
    let fz_path = out_dir.join("flood_zones.geojson");
    assert!(fz_path.exists(), "missing flood_zones.geojson");
    let fz_text = std::fs::read_to_string(&fz_path).unwrap();
    let fz = parse_json(&fz_text).expect("flood_zones.geojson must be valid JSON");
    assert_eq!(fz.get("type").and_then(|v| v.as_str()), Some("FeatureCollection"));
    let props = fz.get("properties").unwrap();
    assert_eq!(props.get("mode").and_then(|v| v.as_str()), Some("lake"));
    let vol = props.get("total_volume_m3").and_then(|v| v.as_f64()).unwrap_or(0.0);
    assert!(vol > 5_000_000.0, "expected > 5M m^3 crater lake volume, got {vol}");

    // 3. Verify `strath inspect` recognizes `mask_flood` mask creation without simulation
    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_str = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_str.contains("\"flood_mask\"") && insp_str.contains("\"basins\""));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3510_twi_50th_op_and_strict_unit_partition_splatmap_cli() {
    use strath::io::png::decode_rgba8_png;

    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3510_twi_splat");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises the exact 50-operator milestone
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 50, "strath must expose >= 50 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_twi")));

    // 2. Build a terrain defining 4 semantic masks (cliff, meadow, twi_wet, snow) and export strict RGBA splatmap.png
    let dsl_path = dir.join("splat_world.strath");
    let dsl = "\
world res=64 size=2048 max_h=1600 sea=0 seed=60
| ridged freq=1.6 oct=5 sharp=2.1 amp=1400 mode=replace
| mask_slope min_deg=26 max_deg=65 falloff=6 out=cliff
| mask_twi min_slope=0.01 out=twi_wet
| mask_height min=900 max=1600 falloff=120 out=snow
| mask_height min=0 max=850 falloff=120 out=meadow
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let out = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--splatmap",
            "cliff,meadow,twi_wet,snow",
            "--splatmap-sharpness",
            "1.4",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "v3.5.10 build --splatmap failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let sp_bytes = std::fs::read(out_dir.join("splatmap.png")).expect("missing splatmap.png");
    let (sw, sh, rgba) = decode_rgba8_png(&sp_bytes).expect("splatmap.png must decode as 8-bit RGBA");
    assert_eq!((sw, sh), (64, 64));
    let mut max_ch = [0u8; 4];
    for px in rgba.chunks_exact(4) {
        let sum = px[0] as u16 + px[1] as u16 + px[2] as u16 + px[3] as u16;
        assert_eq!(sum, 255, "every splatmap pixel must sum strictly to 255");
        for (mc, &pv) in max_ch.iter_mut().zip(px) {
            *mc = (*mc).max(pv);
        }
    }
    // All 4 ecological layers must actively contribute on the ridged alpine world
    assert!(
        max_ch.iter().all(|&m| m > 30),
        "expected all 4 RGBA channels active, got max_ch={max_ch:?}"
    );

    // Invalid `--splatmap` mask count or unknown mask must return clean error without panic
    let bad = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--splatmap",
            "cliff,meadow,missing_mask",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(!stderr.contains("panicked") && stderr.contains("error:"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3511_52_ops_clear_sky_insolation_and_r16_png_import_closed_loop() {
    use strath::field::{HeightField, WorldScale};
    use strath::io::raster::{write_heightmap_png_with_range, write_r16_with_range};

    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3511_insol_r16");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 52 DSL operators (including import_r16, import_png, mask_insolation)
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 52, "strath must expose >= 52 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("import_r16")));
    assert!(ops.iter().any(|o| o.as_str() == Some("import_png")));
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_insolation")));

    // 2. Write a 64x64 1000m-relief ridge to `.r16` and `.png`, import via DSL `import_r16` + `import_png`,
    //    and run `mask_insolation latitude=45 season=equinox samples=13`
    let mut src = HeightField::new(
        64,
        64,
        WorldScale {
            world_size_m: 2048.0,
            max_elevation_m: 1000.0,
            sea_level_m: 0.0,
            tileable: false,
        },
    );
    for y in 0..64 {
        let dist = (y as f32 - 32.0).abs();
        let elev = (1000.0 - dist * 30.0).max(40.0);
        for x in 0..64 {
            let i = src.idx(x, y);
            src.bedrock[i] = elev;
        }
    }
    let p_r16 = dir.join("ridge.r16");
    let p_png = dir.join("ridge16.png");
    write_r16_with_range(&p_r16, &src, 0.0, 1000.0).unwrap();
    write_heightmap_png_with_range(&p_png, &src, 0.0, 1000.0).unwrap();

    let r16_s = p_r16.to_string_lossy().replace('\\', "/");
    let png_s = p_png.to_string_lossy().replace('\\', "/");
    let dsl_r16 = format!(
        "\
world res=64 size=2048 max_h=1000 sea=0 seed=61
| import_r16 path=\"{r16_s}\" endian=le min_h=0 max_h=1000
| mask_insolation latitude=45 season=equinox samples=13 out=insolation_mask
| hydro fill_lakes=false
| biome theme=alpine
"
    );
    let dsl_path = dir.join("r16_insol.strath");
    std::fs::write(&dsl_path, &dsl_r16).unwrap();

    let out_dir = dir.join("out_r16");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.11 import_r16 + mask_insolation CLI build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_dir.join("masks/insolation_mask.png").exists());

    // Also verify `import_png` via in-memory pipeline execution
    let dsl_png = format!(
        "\
world res=64 size=2048 max_h=1000 sea=0 seed=61
| import_png path=\"{png_s}\" min_h=0 max_h=1000
| mask_insolation latitude=45 season=winter samples=13 out=winter_sun
| hydro fill_lakes=false min_flow=99999999 wf_flow=99999999 carve=0
"
    );
    let pipe = strath::dsl::parse_dsl(&dsl_png).unwrap();
    let pkg = strath::dsl::execute_pipeline(&pipe, strath::gpu::ComputeBackend::Cpu, None).unwrap();
    let ins = pkg.insolation.expect("insolation field must be populated");
    assert!(ins.mean_kwh > 0.5 && ins.max_kwh > ins.mean_kwh);
    for (i, &b) in src.bedrock.iter().enumerate() {
        assert!(
            (pkg.field.elevation_idx(i) - b).abs() < 0.05,
            "import_png DSL roundtrip exceeded 0.05m"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3512_54_ops_grade_pad_balanced_and_winstral_wind_exposure_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3512_pad_wind");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 54 DSL operators (including grade_pad & mask_wind_exposure)
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 54, "strath must expose >= 54 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("grade_pad")));
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_wind_exposure")));

    // 2. End-to-end CLI build + inspect with grade_pad (balanced) + mask_wind_exposure
    let dsl_path = dir.join("site_wind.strath");
    let dsl = "\
world res=64 size=1600 max_h=1200 sea=0 seed=62
| ridged freq=1.4 oct=5 sharp=2.0 amp=950 mode=replace
| grade_pad x=0.5 y=0.5 width=240 length=180 angle=20 elev=balanced cut_slope=1.5 fill_slope=2.0 blend=15
| mask_wind_exposure azimuth=270 sector=30 max_dist=320 out=wind_mask
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("\"wind_mask\""));

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.12 build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_dir.join("masks/wind_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3513_56_ops_tpi_sat_and_carve_corridor_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3513_tpi_corridor");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 56 DSL operators (including mask_tpi & carve_corridor)
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 56, "strath must expose >= 56 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_tpi")));
    assert!(ops.iter().any(|o| o.as_str() == Some("carve_corridor")));

    // 2. End-to-end CLI build + inspect using JSON-array inline points + mask_tpi
    let dsl_path = dir.join("canal_tpi.strath");
    let dsl = "\
world res=64 size=1600 max_h=1200 sea=0 seed=63
| ridged freq=1.4 oct=5 sharp=2.0 amp=850 mode=replace
| carve_corridor points=[[0.1,0.5],[0.5,0.5],[0.9,0.5]] width=40 depth=14 bank_slope=1.5 mode=carve
| mask_tpi radius=150 inner_radius=20 mode=ridge out=tpi_ridge
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("\"tpi_ridge\""));

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.13 build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_dir.join("masks/tpi_ridge.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3514_58_ops_karst_dissolve_and_pcg_scatter_points_geojson_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3514_karst_pcg");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 58 DSL operators (including karst_dissolve & scatter_points)
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 58, "strath must expose >= 58 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("karst_dissolve")));
    assert!(ops.iter().any(|o| o.as_str() == Some("scatter_points")));

    // 2. Build a karst limestone plateau + TWI mask + blue-noise PCG scatter -> verify scatter.geojson
    let dsl_path = dir.join("karst_pcg.strath");
    let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=64
| fbm freq=1.2 oct=4 amp=140 mode=replace
| normalize min=220 max=360
| karst_dissolve count=18 radius=75 depth=35 steepness=2.5 fissures=0.35 seed=64
| mask_twi min_slope=0.01 out=wet_mask
| scatter_points mask=wet_mask min_dist=30 threshold=0.25 max_slope=35 max_count=500 tag=trees seed=64
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.14 karst + scatter_points CLI build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let sc_path = out_dir.join("scatter.geojson");
    assert!(sc_path.exists(), "missing scatter.geojson");
    let sc_text = std::fs::read_to_string(&sc_path).unwrap();
    let sc = parse_json(&sc_text).expect("scatter.geojson must be valid RFC 8259 JSON");
    assert_eq!(
        sc.get("type").and_then(|v| v.as_str()),
        Some("FeatureCollection")
    );
    let feats = sc
        .get("features")
        .and_then(|v| v.as_array())
        .expect("features must be an array");
    assert!(feats.len() >= 25, "expected >= 25 scattered trees, got {}", feats.len());

    // Validate strict blue-noise spacing across all exported GeoJSON points!
    let mut coords: Vec<[f64; 2]> = Vec::with_capacity(feats.len());
    for f in feats {
        let props = f.get("properties").unwrap();
        assert_eq!(props.get("tag").and_then(|v| v.as_str()), Some("trees"));
        assert!(props.get("slope_deg").and_then(|v| v.as_f64()).unwrap() <= 35.01);
        let c = f
            .get("geometry")
            .and_then(|g| g.get("coordinates"))
            .and_then(|v| v.as_array())
            .unwrap();
        assert_eq!(c.len(), 3);
        coords.push([c[0].as_f64().unwrap(), c[1].as_f64().unwrap()]);
    }
    for (i, a) in coords.iter().enumerate() {
        for b in &coords[i + 1..] {
            let d = (a[0] - b[0]).hypot(a[1] - b[1]);
            assert!(d >= 30.0 - 0.05, "exported scatter.geojson violated min_dist: {d:.4}");
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3515_60_op_milestone_stratovolcano_and_rothermel_wildfire_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3515_volcano_fire");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` hits the exact 60-DSL-operator milestone!
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 60, "strath must expose >= 60 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("stratovolcano")));
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_wildfire")));

    // 2. End-to-end CLI build + inspect combining stratovolcano caldera + crater lake + Rothermel wildfire
    let dsl_path = dir.join("fuji_fire.strath");
    let dsl = "\
world res=64 size=3200 max_h=2000 sea=0 seed=65
| stratovolcano x=0.5 y=0.5 radius=1200 height=1600 caldera_ratio=0.22 caldera_depth=350 gullies=16 seed=65
| mask_flood mode=lake out=crater_lake
| mask_wildfire azimuth=270 wind_speed=15 dryness=0.75 out=fire_mask
| hydro fill_lakes=false
| biome theme=volcanic
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_out = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_out.contains("\"fire_mask\"") && insp_out.contains("\"crater_lake\""));

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.15 build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_dir.join("masks/fire_mask.png").exists());
    assert!(out_dir.join("masks/crater_lake.png").exists());
    assert!(out_dir.join("flood_zones.geojson").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3516_61_ops_coastal_erosion_usda_and_profile_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3516_coast_usda_profile");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` exposes exact 61 DSL operators including `coastal_erosion`
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 61, "strath must expose >= 61 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("coastal_erosion")));

    // 2. End-to-end CLI `strath build --usda` with `coastal_erosion`
    let dsl_path = dir.join("coast.strath");
    let dsl = "\
world res=64 size=1600 max_h=1000 sea=220 seed=66
| ridged freq=1.4 oct=4 sharp=2.0 amp=800 mode=replace
| coastal_erosion sea_level=220 wave_energy=1.3 beach_width=90 cliff_steepness=1.9 iterations=8
| hydro fill_lakes=false
| biome theme=volcanic
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--usda",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.16 build --usda failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let usda = std::fs::read_to_string(out_dir.join("terrain_lod0.usda"))
        .expect("missing terrain_lod0.usda");
    assert!(usda.starts_with("#usda 1.0"));
    assert!(usda.contains("metersPerUnit = 1.0"));
    assert!(usda.contains("upAxis = \"Y\""));
    assert!(usda.contains("UsdPreviewSurface"));
    assert!(out_dir.join("albedo.png").exists());
    assert!(out_dir.join("normal.png").exists());
    assert!(out_dir.join("orm.png").exists());

    // 3. End-to-end CLI `strath profile` in JSON, CSV, and SVG formats
    let pj = Command::new(bin)
        .args([
            "profile",
            dsl_path.to_str().unwrap(),
            "--from",
            "0.1,0.5",
            "--to",
            "0.9,0.5",
            "--res",
            "64",
            "--cpu",
            "--samples",
            "64",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        pj.status.success(),
        "strath profile json failed: {}",
        String::from_utf8_lossy(&pj.stderr)
    );
    let pj_val = parse_json(&String::from_utf8_lossy(&pj.stdout))
        .expect("profile JSON output must be valid RFC 8259");
    assert_eq!(pj_val.get("samples").and_then(|v| v.as_f64()), Some(64.0));
    assert!(
        pj_val
            .get("surface_length_3d_m")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            >= 1280.0
    );

    let csv_path = dir.join("profile.csv");
    let pcsv = Command::new(bin)
        .args([
            "profile",
            dsl_path.to_str().unwrap(),
            "--from",
            "0.1,0.5",
            "--to",
            "0.9,0.5",
            "--res",
            "64",
            "--cpu",
            "--samples",
            "32",
            "--format",
            "csv",
            "--out",
            csv_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pcsv.status.success());
    let csv_txt = std::fs::read_to_string(&csv_path).unwrap();
    assert!(csv_txt.starts_with("distance_m,x_m,y_m,elevation_m,slope_deg\n"));
    assert_eq!(csv_txt.lines().count(), 33);

    let svg_path = dir.join("profile.svg");
    let psvg = Command::new(bin)
        .args([
            "profile",
            dsl_path.to_str().unwrap(),
            "--from",
            "0.1,0.5",
            "--to",
            "0.9,0.5",
            "--res",
            "64",
            "--cpu",
            "--samples",
            "64",
            "--format",
            "svg",
            "--out",
            svg_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(psvg.status.success());
    let svg_txt = std::fs::read_to_string(&svg_path).unwrap();
    assert!(svg_txt.starts_with("<svg") && svg_txt.contains("<polyline") && svg_txt.contains("</svg>"));

    // Invalid profile format must return clean error without panic
    let bad = Command::new(bin)
        .args([
            "profile",
            dsl_path.to_str().unwrap(),
            "--from",
            "0.1,0.5",
            "--to",
            "0.9,0.5",
            "--format",
            "xml",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(!stderr.contains("panicked") && stderr.contains("error:"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3517_62_ops_world_tiles_seam_bit_exact_and_river_meander_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3517_tiles_meander");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` exposes exact 62 DSL operators including `river_meander`
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 62, "strath must expose >= 62 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("river_meander")));

    // 2. End-to-end CLI `strath build --tiles 2x2` with `river_meander`
    let dsl_path = dir.join("meander.strath");
    let dsl = "\
world res=64 size=1600 max_h=800 sea=0 seed=67
| fbm freq=1.1 oct=3 amp=140 mode=replace
| normalize min=160 max=280
| river_meander wavelength=600 amplitude=180 width=55 depth=18 floodplain=180 angle=0 seed=67
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--tiles",
            "2x2",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.17 build --tiles 2x2 failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let tiles_dir = out_dir.join("tiles");
    let manifest_txt = std::fs::read_to_string(tiles_dir.join("tiles_manifest.json"))
        .expect("missing tiles/tiles_manifest.json");
    let manifest = parse_json(&manifest_txt).expect("tiles_manifest.json must be valid JSON");
    assert_eq!(
        manifest.get("shared_border_pixels").and_then(|v| v.as_f64()),
        Some(1.0)
    );
    let tiles = manifest
        .get("tiles")
        .and_then(|v| v.as_array())
        .expect("tiles array missing");
    assert_eq!(tiles.len(), 4);

    // Read all 4 `.r16` tiles and verify bit-identical shared 1px border columns & rows!
    let t00 = std::fs::read(tiles_dir.join("tile_0_0.r16")).unwrap();
    let t10 = std::fs::read(tiles_dir.join("tile_1_0.r16")).unwrap();
    let t01 = std::fs::read(tiles_dir.join("tile_0_1.r16")).unwrap();
    let t11 = std::fs::read(tiles_dir.join("tile_1_1.r16")).unwrap();
    for b in [&t00, &t10, &t01, &t11] {
        assert_eq!(b.len(), 33 * 33 * 2, "each 2x2 tile of 64x64 must be 33x33 r16");
    }
    let px = |buf: &[u8], x: usize, y: usize| -> u16 {
        let o = (y * 33 + x) * 2;
        u16::from_le_bytes([buf[o], buf[o + 1]])
    };
    for y in 0..33 {
        assert_eq!(px(&t00, 32, y), px(&t10, 0, y), "left-right seam mismatch y={y}");
        assert_eq!(px(&t01, 32, y), px(&t11, 0, y), "left-right seam mismatch y={y}");
    }
    for x in 0..33 {
        assert_eq!(px(&t00, x, 32), px(&t01, x, 0), "top-bottom seam mismatch x={x}");
        assert_eq!(px(&t10, x, 32), px(&t11, x, 0), "top-bottom seam mismatch x={x}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3518_64_ops_milestone_rusle_and_sand_dunes_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3518_rusle_dunes");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` hits the exact 2^6 = 64 DSL operators milestone!
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 64, "strath must expose >= 64 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_soil_erosion")));
    assert!(ops.iter().any(|o| o.as_str() == Some("sand_dunes")));

    // 2. End-to-end CLI inspect + build with masked `sand_dunes` + `mask_soil_erosion`
    let dsl_path = dir.join("erg_rusle.strath");
    let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=68
| fbm freq=1.1 oct=3 amp=160 mode=replace
| normalize min=60 max=220
| mask_height min=60 max=170 falloff=20 out=erg_basin
| sand_dunes azimuth=270 wavelength=180 height=28 asymmetry=0.72 barchan=0.45 seed=68 mask=erg_basin
| mask_soil_erosion r=250 k=0.28 c=0.15 p=1.0 severe=25 out=rusle_mask
| hydro fill_lakes=false
| biome theme=canyon
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_txt.contains("\"rusle_mask\"") && insp_txt.contains("\"erg_basin\""));

    let out_dir = dir.join("out");
    let res = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "v3.5.18 build failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(out_dir.join("masks/rusle_mask.png").exists());
    assert!(out_dir.join("masks/erg_basin.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3519_65_ops_glacial_carve_and_los_fresnel_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3519_glacial_los");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` exposes exact 65 DSL operators including `glacial_carve`
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 65, "strath must expose >= 65 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("glacial_carve")));

    // 2. End-to-end CLI `strath los --json` on a flat 10km plain @ 2.4GHz verifying exact F1 = 17.67m
    let flat_path = dir.join("flat_10km.strath");
    let flat_dsl = "\
world res=64 size=10000 max_h=1000 sea=-100 seed=69
| fbm freq=1.0 oct=1 amp=0.0 mode=replace
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&flat_path, flat_dsl).unwrap();

    let los_out = Command::new(bin)
        .args([
            "los",
            flat_path.to_str().unwrap(),
            "--from",
            "0,5000",
            "--to",
            "10000,5000",
            "--res",
            "64",
            "--cpu",
            "--tx-height",
            "30",
            "--rx-height",
            "30",
            "--freq-ghz",
            "2.4",
            "--earth-curvature",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        los_out.status.success(),
        "strath los failed: {}",
        String::from_utf8_lossy(&los_out.stderr)
    );
    let los_val = parse_json(&String::from_utf8_lossy(&los_out.stdout))
        .expect("strath los --json must emit valid RFC 8259 JSON");
    let f1 = los_val
        .get("max_fresnel_radius_m")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    assert!(
        (f1 - 17.666).abs() / 17.666 < 0.001,
        "10km 2.4GHz F1 mismatch: {f1}"
    );
    assert_eq!(los_val.get("optical_clear").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(los_val.get("fresnel_60_clear").and_then(|v| v.as_bool()), Some(true));

    // 3. End-to-end CLI build running `glacial_carve`
    let gl_path = dir.join("glacial_u.strath");
    let gl_dsl = "\
world res=64 size=2560 max_h=1600 sea=0 seed=69
| ridged freq=1.4 oct=5 sharp=2.1 amp=1200 mode=replace
| glacial_carve snowline=700 ice_depth=1.2 valley_width=160 depth=90 moraine=0.35 iterations=6
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&gl_path, gl_dsl).unwrap();
    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            gl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.19 glacial_carve build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("height16.png").exists());

    // Invalid freq_ghz <= 0 must return clean error without panic
    let bad = Command::new(bin)
        .args([
            "los",
            flat_path.to_str().unwrap(),
            "--from",
            "0,5000",
            "--to",
            "10000,5000",
            "--freq-ghz",
            "-1.0",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(!stderr.contains("panicked") && stderr.contains("error:"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3520_66_ops_zaksek_svf_and_pipeline_bench_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3520_svf_bench");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` exposes exact 66 DSL operators including `mask_svf`
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 66, "strath must expose >= 66 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_svf")));

    // 2. End-to-end CLI `strath bench <file.strath> --res 64 --cpu --json`
    let dsl_path = dir.join("svf_world.strath");
    let dsl = "\
world res=64 size=1600 max_h=1000 sea=0 seed=70
| ridged freq=1.5 oct=4 sharp=2.0 amp=800 mode=replace
| mask_svf azimuths=16 radius=180 out=svf_mask
| thermal iters=12 talus=32 rock=50
| hydro fill_lakes=false
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let bench = Command::new(bin)
        .args([
            "bench",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        bench.status.success(),
        "strath bench <file.strath> failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bval = parse_json(&String::from_utf8_lossy(&bench.stdout))
        .expect("strath bench --json must emit valid RFC 8259 JSON");
    assert!(bval.get("throughput_mpix_s").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0);
    let stages = bval
        .get("stages")
        .and_then(|v| v.as_array())
        .expect("stages array must exist");
    assert!(stages.iter().any(|s| s.get("stage").and_then(|v| v.as_str()) == Some("mask_svf")));

    // 3. Build & export masks verifying `masks/svf_mask.png`
    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(build.status.success());
    assert!(out_dir.join("masks/svf_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3521_68_ops_yokoyama_openness_and_mesa_strata_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3521_openness_mesa");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` exposes exact 68 DSL operators including `mask_openness` & `mesa_strata`
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 68, "strath must expose >= 68 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_openness")));
    assert!(ops.iter().any(|o| o.as_str() == Some("mesa_strata")));

    // 2. End-to-end CLI inspect + build with `mesa_strata` (tilted cuesta) + `mask_openness`
    let dsl_path = dir.join("cuesta_open.strath");
    let dsl = "\
world res=64 size=1600 max_h=1000 sea=0 seed=71
| ridged freq=1.4 oct=4 amp=750 mode=replace
| mask_height min=100 max=800 falloff=80 out=canyon_zone
| mesa_strata layers=5 caprock=0.75 sharpness=4.0 dip_x=0.05 dip_y=0.0 seed=71 mask=canyon_zone
| mask_openness mode=negative radius=200 azimuths=8 out=gully_open
| hydro fill_lakes=false
| biome theme=canyon
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_txt.contains("\"gully_open\"") && insp_txt.contains("\"canyon_zone\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.21 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/gully_open.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3522_70_ops_milestone_zt_curvature_and_impact_crater_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3522_curv_crater");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` hits the exact 70-DSL-operator milestone!
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 70, "strath v3.5.22 must expose >= 70 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_curvature_zt")));
    assert!(ops.iter().any(|o| o.as_str() == Some("impact_crater")));

    // 2. End-to-end CLI inspect + build with `impact_crater` + `mask_curvature kind=gaussian`
    let dsl_path = dir.join("tycho_crater.strath");
    let dsl = "\
world res=64 size=2560 max_h=1200 sea=0 seed=72
| fbm freq=0.9 oct=3 amp=40 mode=replace
| normalize min=280 max=320
| impact_crater x=0.5 y=0.5 radius=600 depth=180 rim_height=65 central_peak=0.35 ejecta=0.4 seed=72
| mask_curvature kind=gaussian gain=1.2 out=gauss_curv
| mask_curvature_zt kind=profile gain=1.0 out=prof_curv
| hydro fill_lakes=false
| biome theme=volcanic
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_txt.contains("\"gauss_curv\"") && insp_txt.contains("\"prof_curv\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.22 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/gauss_curv.png").exists());
    assert!(out_dir.join("masks/prof_curv.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3523_72_ops_multi_viewshed_and_geotiff_import_closed_loop_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3523_viewshed_geotiff");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 72 DSL operators
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 72, "strath v3.5.23 must expose >= 72 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_viewshed_multi")));
    assert!(ops.iter().any(|o| o.as_str() == Some("import_geotiff")));

    // 2. Write a real 32-bit Float32 GeoTIFF with metric cell scale and re-import via `import_geotiff`
    let tif_path = dir.join("source_dem.tif");
    let src_scale = strath::field::WorldScale {
        world_size_m: 1575.0, // 64x64 => exact 25.0 m/cell
        max_elevation_m: 1200.0,
        sea_level_m: 0.0,
        tileable: false,
    };
    let mut src_hf = strath::field::HeightField::new(64, 64, src_scale);
    for y in 0..64 {
        for x in 0..64 {
            let i = src_hf.idx(x, y);
            let ridge = 220.0 * (-((x as f32 - 32.0) / 4.5).powi(2)).exp();
            src_hf.bedrock[i] = 120.0 + ridge + (y as f32) * 0.5;
        }
    }
    strath::io::raster::write_geotiff(&tif_path, &src_hf).unwrap();

    // 3. End-to-end DSL pipeline: import_geotiff (sync_scale=true) -> mask_viewshed_multi (union + count)
    let dsl_path = dir.join("radio_coverage.strath");
    let dsl = format!(
        "world res=64 size=4096 max_h=1200 sea=0 seed=73\n\
| import_geotiff path=\"{}\" sync_scale=true\n\
| mask_viewshed_multi points=[[0.15,0.5],[0.85,0.5]] height=30 target_height=2 radius=2500 mode=union out=cov_union\n\
| mask_viewshed_multi points=[[0.15,0.5],[0.85,0.5]] height=30 target_height=2 radius=2500 mode=count out=cov_count\n\
| hydro fill_lakes=false carve=0 min_flow=999999\n\
| biome theme=alpine\n",
        tif_path.display()
    );
    std::fs::write(&dsl_path, &dsl).unwrap();

    // Verify lossless elevation + world scale restoration in library execution
    let pipe = strath::dsl::parse_dsl(&dsl).unwrap();
    let pkg = strath::dsl::execute_pipeline(&pipe, strath::gpu::ComputeBackend::Cpu, Some(64)).unwrap();
    assert!((pkg.field.scale.world_size_m - 1575.0).abs() < 1e-3);
    let mut max_err = 0.0f32;
    for (&sb, &pb) in src_hf.bedrock.iter().zip(&pkg.field.bedrock) {
        max_err = max_err.max((sb - pb).abs());
    }
    assert!(max_err < 1e-4, "CLI GeoTIFF closed-loop max error {max_err:.6}m >= 1e-4m");
    let mv = pkg.multi_viewshed.as_ref().expect("multi_viewshed must be populated");
    assert_eq!(mv.observers, 2);
    assert!(mv.coverage_pct > 90.0);

    // Verify CLI inspect & build --export-masks
    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_txt.contains("\"cov_union\"") && insp_txt.contains("\"cov_count\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.23 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/cov_union.png").exists());
    assert!(out_dir.join("masks/cov_count.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3524_74_ops_171_tests_milestone_distance_to_stream_and_hillshade_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3524_edt_hillshade");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 74 DSL operators
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 74, "strath v3.5.24 must expose >= 74 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_distance_to_stream")));
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_hillshade")));

    // 2. End-to-end CLI inspect + build with riparian buffer + USGS multidirectional hillshade
    let dsl_path = dir.join("riparian_hillshade.strath");
    let dsl = "\
world res=64 size=1600 max_h=1000 sea=0 seed=74
| ridged freq=1.6 oct=4 amp=750 mode=replace
| hydro fill_lakes=false min_flow=40 carve=8
| mask_distance_to_stream flow_threshold=40 max_dist=300 invert=true out=riparian_mask
| mask_hillshade mode=multi azimuth=315 altitude=45 z_factor=1.0 out=shade_multi
| mask_hillshade mode=single azimuth=315 altitude=45 z_factor=1.0 out=shade_single
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_txt.contains("\"riparian_mask\"") && insp_txt.contains("\"shade_multi\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.24 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/riparian_mask.png").exists());
    assert!(out_dir.join("masks/shade_multi.png").exists());
    assert!(out_dir.join("masks/shade_single.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3525_76_ops_mce_suitability_and_river_delta_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3525_suitability_delta");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 76 DSL operators
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 76, "strath v3.5.25 must expose >= 76 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_suitability")));
    assert!(ops.iter().any(|o| o.as_str() == Some("river_delta")));

    // 2. End-to-end CLI inspect + build combining river_delta -> insolation/twi/flood -> mask_suitability
    let dsl_path = dir.join("delta_site_selection.strath");
    let dsl = "\
world res=64 size=1600 max_h=600 sea=0 seed=75
| fbm freq=1.0 oct=3 amp=25 mode=replace
| normalize min=-8 max=10
| river_delta x=0.5 y=0.15 angle=90 spread=65 branches=5 length=800 depth=10 lobe_height=14 sea_level=0 seed=75
| mask_insolation lat=45 samples=5 out=insol
| mask_twi out=twi
| mask_flood mode=surge level=0 out=flood
| mask_suitability weights=\"insol:0.6,twi:-0.4\" max_slope=18 exclude=\"flood\" exclude_thresh=0.1 top_k=3 min_sep=120 out=site_mask
| hydro fill_lakes=false carve=0
| biome theme=highland
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_txt.contains("\"site_mask\"") && insp_txt.contains("\"flood\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.25 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/site_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3526_78_ops_180_tests_milestone_slf_avalanche_and_badlands_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3526_avalanche_badlands");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 78 DSL operators
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 78, "strath must expose >= 78 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_avalanche")));
    assert!(ops.iter().any(|o| o.as_str() == Some("badlands")));

    // 2. End-to-end CLI inspect + build with badlands + Swiss SLF mask_avalanche
    let dsl_path = dir.join("danxia_avalanche.strath");
    let dsl = "\
world res=64 size=1600 max_h=2200 sea=0 seed=76
| ridged freq=1.4 oct=4 amp=1800 mode=replace
| normalize min=750 max=2100
| badlands scale=120 depth=45 sharpness=3.0 rills=0.65 seed=76
| mask_avalanche snowline=1200 min_slope=28 max_slope=55 alpha=22 out=av_hazard
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("\"av_hazard\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.26 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/av_hazard.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3527_80_ops_milestone_moore_spi_and_lava_flow_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3527_spi_lava_80ops");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises the exact 80-DSL-operator milestone
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 80, "strath must expose >= 80 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_spi")));
    assert!(ops.iter().any(|o| o.as_str() == Some("lava_flow")));

    // 2. End-to-end CLI inspect + build with stratovolcano + lava_flow + Moore mask_spi
    let dsl_path = dir.join("volcano_lava_spi.strath");
    let dsl = "\
world res=64 size=2048 max_h=1800 sea=0 seed=80
| stratovolcano x=0.5 y=0.5 radius=900 height=1400 caldera_ratio=0.18 caldera_depth=220 gullies=14 seed=80
| lava_flow x=0.56 y=0.52 volume=2500000 thickness=18 viscosity=0.55 steps=60 out=lava_mask seed=80
| mask_spi high_thresh=90 out=spi_mask
| hydro fill_lakes=false carve=0
| biome theme=volcanic
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_str = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_str.contains("\"lava_mask\"") && insp_str.contains("\"spi_mask\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.27 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/lava_mask.png").exists());
    assert!(out_dir.join("masks/spi_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3528_82_ops_190_tests_milestone_vrm_and_fault_scarp_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3528_vrm_fault_82ops");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 82 DSL operators
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 82, "strath must expose >= 82 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_vrm")));
    assert!(ops.iter().any(|o| o.as_str() == Some("fault_scarp")));

    // 2. End-to-end CLI inspect + build with dip/strike-slip fault_scarp + Sappington mask_vrm
    let dsl_path = dir.join("san_andreas_vrm.strath");
    let dsl = "\
world res=64 size=1600 max_h=1200 sea=0 seed=82
| ridged freq=1.6 oct=4 amp=900 mode=replace
| fault_scarp x0=0.1 y0=0.5 x1=0.9 y1=0.5 throw=80 strike_slip=120 width=40 seed=82
| mask_vrm radius=40 threshold=0.05 out=vrm_mask
| hydro fill_lakes=false carve=0
| biome theme=canyon
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("\"vrm_mask\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.28 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/vrm_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3529_84_ops_200_tests_milestone_aspect_and_contour_terraces_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3529_aspect_terraces_84ops");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 84 DSL operators
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 84, "strath must expose >= 84 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_aspect")));
    assert!(ops.iter().any(|o| o.as_str() == Some("contour_terraces")));

    // 2. End-to-end CLI inspect + build with Longji contour_terraces + compass mask_aspect
    let dsl_path = dir.join("longji_aspect.strath");
    let dsl = "\
world res=64 size=1600 max_h=900 sea=0 seed=84
| ridged freq=1.4 oct=4 amp=700 mode=replace
| contour_terraces step=25 flatness=0.82 berm=1.5 min_slope=4 max_slope=38
| mask_aspect azimuth=180 tolerance=45 min_slope=5 out=south_facing
| hydro fill_lakes=false carve=0
| biome theme=highland
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("\"south_facing\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.29 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/south_facing.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn full_preset_catalog_and_cli_boundary_regression_suite() {
    let bin = env!("CARGO_BIN_EXE_strath");

    // 1. `strath presets` lists all 4 canonical presets
    let p_out = Command::new(bin).arg("presets").output().unwrap();
    assert!(p_out.status.success());
    let p_txt = String::from_utf8_lossy(&p_out.stdout);
    for preset in ["alpine", "canyon", "volcanic", "highland"] {
        assert!(p_txt.contains(preset), "presets output missing `{preset}`");
        let insp = Command::new(bin)
            .args(["inspect", "--preset", preset, "--res", "128", "--json"])
            .output()
            .unwrap();
        assert!(insp.status.success(), "inspect failed for preset {preset}");
        let j = parse_json(&String::from_utf8_lossy(&insp.stdout)).expect("valid inspect JSON");
        assert_eq!(j.get("resolution").and_then(|v| v.as_array()).map(|a| a.len()), Some(2));
    }

    // 2. Boundary CLI errors exit cleanly with non-zero status and zero panic backtraces
    for bad_args in [
        &["build", "--preset", "nonexistent_biome_xyz"][..],
        &["inspect", "--dsl", "/nonexistent_strath_file_99999.strath"][..],
        &["profile", "--preset", "alpine", "--from", "bad_coord", "--to", "0.9,0.5"][..],
        &["los", "--preset", "alpine", "--from", "0.1,0.5", "--to", "0.1,0.5"][..],
    ] {
        let out = Command::new(bin).args(bad_args).output().unwrap();
        assert!(!out.status.success(), "expected error exit for {:?}", bad_args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked at"),
            "CLI panicked on {:?}: {stderr}",
            bad_args
        );
    }
}

#[test]
fn v3530_87_ops_alpine_zones_alluvial_fan_and_fjord_carve_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3530_87ops");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 87 DSL operators
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 87, "strath must expose >= 87 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_alpine_zones")));
    assert!(ops.iter().any(|o| o.as_str() == Some("alluvial_fan")));
    assert!(ops.iter().any(|o| o.as_str() == Some("fjord_carve")));

    // 2. End-to-end CLI inspect + build with fjord_carve + alluvial_fan + mask_alpine_zones
    let dsl_path = dir.join("norway_fjord_zones.strath");
    let dsl = "\
world res=64 size=2048 max_h=2800 sea=0 seed=87
| ridged freq=1.3 oct=4 amp=2600 mode=replace
| normalize min=200 max=2800
| fjord_carve x0=0.5 y0=0.0 x1=0.5 y1=0.72 width=220 depth=280 wall_steepness=2.6 meanders=0.14 seed=87
| alluvial_fan x=0.25 y=0.25 angle=80 radius=650 spread=85 height=65 channels=7 seed=87
| mask_alpine_zones treeline=1700 snowline=2400 aspect_shift=150 latitude=45 zone=all out=alpine_belts
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("\"alpine_belts\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.30 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/alpine_belts.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3531_90_ops_milestone_prominence_braided_river_and_traversability_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3531_90ops_milestone");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises the exact 90-DSL-operator milestone
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 90, "strath must expose >= 90 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_prominence")));
    assert!(ops.iter().any(|o| o.as_str() == Some("braided_river")));
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_traversability")));

    // 2. End-to-end CLI inspect + build with braided_river + mask_prominence + mask_traversability
    let dsl_path = dir.join("alaska_rover_90ops.strath");
    let dsl = "\
world res=64 size=1920 max_h=1600 sea=0 seed=90
| ridged freq=1.5 oct=4 amp=1300 mode=replace
| braided_river x0=0.0 y0=0.5 x1=1.0 y1=0.5 width=320 strands=5 depth=10 bar_height=4 seed=90
| mask_prominence min_prominence=30 top_k=6 radius=100 out=peaks_mask
| mask_traversability max_slope=25 vrm_weight=0.4 max_water=0.5 out=trav_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_txt.contains("\"peaks_mask\"") && insp_txt.contains("\"trav_mask\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.31 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/peaks_mask.png").exists());
    assert!(out_dir.join("masks/trav_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3532_93_ops_mask_ridges_cirque_and_atoll_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3532_93ops");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 93 DSL operators including mask_ridges, cirque & atoll
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 93, "strath must expose >= 93 DSL operators");
    assert!(ops.iter().any(|o| o.as_str() == Some("mask_ridges")));
    assert!(ops.iter().any(|o| o.as_str() == Some("cirque")));
    assert!(ops.iter().any(|o| o.as_str() == Some("atoll")));

    // 2. End-to-end CLI inspect + build with cirque + atoll + mask_ridges
    let dsl_path = dir.join("cirque_atoll_ridges.strath");
    let dsl = "\
world res=64 size=2560 max_h=1200 sea=0 seed=93
| ridged freq=1.4 oct=4 amp=900 mode=replace
| cirque x=0.32 y=0.35 azimuth=0 radius=320 depth=150 headwall=2.3
| atoll x=0.72 y=0.72 radius=520 rim_width=100 rim_height=14 lagoon_depth=35 pass_angle=90 seed=93
| mask_ridges strength=1.2 min_elev=100 out=ridge_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
    std::fs::write(&dsl_path, dsl).unwrap();

    let insp = Command::new(bin)
        .args(["inspect", dsl_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    assert!(String::from_utf8_lossy(&insp.stdout).contains("\"ridge_mask\""));

    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.32 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/ridge_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3533_97_ops_moraine_salt_flat_scree_snowline_and_fmt_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3533_97ops_fmt");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify MCP `strath_list` advertises exact 97 DSL operators including moraine, salt_flat, scree & mask_snowline
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert!(ops.len() >= 97, "strath v3.5.33 must expose >= 97 DSL operators");
    for expected in ["moraine", "salt_flat", "scree", "mask_snowline"] {
        assert!(
            ops.iter().any(|o| o.as_str() == Some(expected)),
            "missing DSL operator `{expected}`"
        );
    }

    // 2. End-to-end CLI `strath fmt` (CRLF input, --check fail -> --write -> --check pass, stdout idempotent)
    let dsl_path = dir.join("alpine_playa_97ops.strath");
    let messy_dsl = concat!(
        "# 97-op glacial-playa showcase\r\n",
        "  WORLD  seed=97  res=64  size=2048  max_h=2400  sea=0 \r\n",
        "|  RIDGED  amp=2000  freq=1.4  oct=4  mode=replace\r\n",
        "|  normalize  max=2400  min=200\r\n",
        "|  moraine  height=55  radius=320  width=70  x=0.5  y=0.5  azimuth=0  asymmetry=0.7  lateral=0.5  seed=97\r\n",
        "|  salt_flat  blend=25  flatness=0.96  level=420  polygon_scale=50  ridge_height=0.35  seed=97\r\n",
        "|  scree  amount=1.1  cliff_deg=38  iterations=12  talus_deg=33\r\n",
        "|  mask_snowline  aspect_shift=200  hemisphere=north  max_slope=50  out=snow_mask  snowline=1500  transition=240\r\n",
        "|  hydro  carve=0  fill_lakes=false\r\n",
        "|  biome  theme=alpine\r\n",
    );
    std::fs::write(&dsl_path, messy_dsl).unwrap();

    // --check must fail on unformatted CRLF input
    let chk_fail = Command::new(bin)
        .args(["fmt", dsl_path.to_str().unwrap(), "--check"])
        .output()
        .unwrap();
    assert!(!chk_fail.status.success(), "strath fmt --check must fail on unformatted CRLF input");

    // stdout mode prints canonical LF-only DSL
    let fmt_out = Command::new(bin)
        .args(["fmt", dsl_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(fmt_out.status.success());
    let stdout_str = String::from_utf8_lossy(&fmt_out.stdout).to_string();
    assert!(!stdout_str.contains('\r'));
    assert!(stdout_str.starts_with("# 97-op glacial-playa showcase\nworld res=64 size=2048 max_h=2400 sea=0 seed=97\n"));

    // --write updates file in place, then --check passes with exit code 0
    let wr = Command::new(bin)
        .args(["fmt", dsl_path.to_str().unwrap(), "--write"])
        .output()
        .unwrap();
    assert!(wr.status.success(), "strath fmt --write failed: {}", String::from_utf8_lossy(&wr.stderr));
    let on_disk = std::fs::read_to_string(&dsl_path).unwrap();
    assert_eq!(on_disk, stdout_str);

    let chk_ok = Command::new(bin)
        .args(["fmt", dsl_path.to_str().unwrap(), "--check"])
        .output()
        .unwrap();
    assert!(chk_ok.status.success(), "strath fmt --check must succeed after --write");

    // --check + --write together returns clean CLI error
    let bad_combo = Command::new(bin)
        .args(["fmt", dsl_path.to_str().unwrap(), "--check", "--write"])
        .output()
        .unwrap();
    assert!(!bad_combo.status.success());

    // 3. Build formatted 97-op pipeline and verify snow_mask export
    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.33 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/snow_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3534_100_ops_milestone_canyon_slot_estuary_biome_index_and_ir_cli() {
    let bin = env!("CARGO_BIN_EXE_strath");
    let dir = std::env::temp_dir().join("strath_integration_v3534_100_ops_ir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Historic milestone: MCP `strath_list` MUST advertise exact 100 DSL operators!
    let mut srv = strath::mcp::McpServer::new();
    let list_resp = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"strath_list","arguments":{}}}"#)
        .unwrap();
    let outer = parse_json(&list_resp).unwrap();
    let text = outer
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|x| x.get("text"))
        .and_then(|t| t.as_str())
        .unwrap();
    let inner = parse_json(text).unwrap();
    let ops = inner
        .get("dsl_ops")
        .and_then(|v| v.as_array())
        .expect("dsl_ops must be a JSON array");
    assert_eq!(ops.len(), 100, "strath v3.5.34 must expose EXACT 100 DSL operators!");
    for expected in ["canyon_slot", "estuary", "mask_biome_index"] {
        assert!(
            ops.iter().any(|o| o.as_str() == Some(expected)),
            "missing DSL operator `{expected}`"
        );
    }

    // 2. Write a 100-op pipeline combining canyon_slot, estuary & mask_biome_index
    let dsl_path = dir.join("world_100ops.strath");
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
    std::fs::write(&dsl_path, dsl).unwrap();

    // 3. CLI `strath ir`: auto-detect .strath -> .json, then .json -> .strath, plus stdout & flag conflict error
    let ir_path = dir.join("world_100ops.ir.json");
    let rt_dsl_path = dir.join("world_100ops.roundtrip.strath");

    let to_ir = Command::new(bin)
        .args(["ir", dsl_path.to_str().unwrap(), "--out", ir_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        to_ir.status.success(),
        "strath ir (DSL -> JSON) failed: {}",
        String::from_utf8_lossy(&to_ir.stderr)
    );
    let ir_text = std::fs::read_to_string(&ir_path).unwrap();
    let ir_val = parse_json(&ir_text).expect("IR output must be valid RFC 8259 JSON");
    assert_eq!(ir_val.get("ir_version").and_then(|v| v.as_f64()), Some(1.0));
    assert_eq!(
        ir_val.get("stages").and_then(|v| v.as_array()).map(<[_]>::len),
        Some(8)
    );

    let to_dsl = Command::new(bin)
        .args(["ir", ir_path.to_str().unwrap(), "--out", rt_dsl_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        to_dsl.status.success(),
        "strath ir (JSON -> DSL) failed: {}",
        String::from_utf8_lossy(&to_dsl.stderr)
    );
    let rt_dsl = std::fs::read_to_string(&rt_dsl_path).unwrap();

    // Verify stdout mode with explicit --to-json matches file output
    let to_ir_stdout = Command::new(bin)
        .args(["ir", dsl_path.to_str().unwrap(), "--to-json"])
        .output()
        .unwrap();
    assert!(to_ir_stdout.status.success());
    assert_eq!(String::from_utf8_lossy(&to_ir_stdout.stdout), ir_text);

    // Reject conflicting flags cleanly
    let bad_flags = Command::new(bin)
        .args(["ir", dsl_path.to_str().unwrap(), "--to-json", "--to-dsl"])
        .output()
        .unwrap();
    assert!(!bad_flags.status.success());

    // Reject malformed JSON cleanly with non-zero exit (zero panic)
    let bad_json_path = dir.join("broken.json");
    std::fs::write(&bad_json_path, r#"{"ir_version":1,"stages":"not-an-array"}"#).unwrap();
    let bad_ir = Command::new(bin)
        .args(["ir", bad_json_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_ir.status.success());

    // 4. Verify exact bit-identical terrain heightfields before & after CLI IR roundtrip
    let p_orig = strath::dsl::parse_dsl(dsl).unwrap();
    let p_rt = strath::dsl::parse_dsl(&rt_dsl).unwrap();
    let r_orig = strath::dsl::execute_pipeline(&p_orig, strath::gpu::ComputeBackend::Cpu, Some(64)).unwrap();
    let r_rt = strath::dsl::execute_pipeline(&p_rt, strath::gpu::ComputeBackend::Cpu, Some(64)).unwrap();
    assert_eq!(r_orig.field.bedrock, r_rt.field.bedrock);
    assert_eq!(r_orig.field.sediment, r_rt.field.sediment);

    // 5. Build roundtripped 100-op pipeline and verify biome_mask export
    let out_dir = dir.join("out");
    let build = Command::new(bin)
        .args([
            "build",
            "--dsl",
            rt_dsl_path.to_str().unwrap(),
            "--res",
            "64",
            "--cpu",
            "--export-masks",
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "v3.5.34 build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_dir.join("masks/biome_mask.png").exists());

    let _ = std::fs::remove_dir_all(&dir);
}
