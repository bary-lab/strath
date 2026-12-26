//! Concise AI-native pipeline terrain DSL (`< 1,000` tokens per world) plus 4 cinematic showcase presets:
//! - `alpine`: Snow-capped Alpine peaks, sharp granite arêtes & glacial valley
//! - `canyon`: Grand Canyon stratified red-rock mesas & Horseshoe-bend meandering river
//! - `volcanic`: Volcanic archipelago caldera, coral turquoise lagoon & coastal cliff erosion
//! - `highland`: Scottish Highlands wet peat moors, terraced crags, dark lochs & cascading waterfalls

use crate::biome::{
    BiomeConfig, BiomeMap, BiomeTheme, ScatterConfig, ScatterInstance, compute_biomes,
    scatter_vegetation,
};
use crate::erosion::{
    DropletConfig, ShallowWaterConfig, ThermalConfig, erode_coastal_cpu, erode_glacial_cpu,
};
use crate::field::{HeightField, WorldScale};
use crate::gpu::{
    ComputeBackend, active_device_info, erode_droplets, erode_shallow_water, erode_thermal,
};
use crate::hydrology::{HydrologyConfig, HydrologyResult, solve_hydrology};
use crate::noise::FractalParams;
use crate::tectonics::{
    BlendMode, CanyonMeanderConfig, StrataConfig, TectonicConfig, VolcanoConfig,
    apply_canyon_meander, apply_domain_warp, apply_fbm, apply_glacial_valley,
    apply_highland_escarpment, apply_island_archipelago, apply_ridged, apply_strata_terrace,
    apply_swiss, apply_tectonic_voronoi, apply_volcano_caldera,
};
use std::collections::HashMap;
use std::time::Instant;

/// Parsed pipeline stage.
#[derive(Debug, Clone)]
pub struct Stage {
    pub op: String,
    pub args: HashMap<String, String>,
}

/// Parsed terrain DSL pipeline.
#[derive(Debug, Clone)]
pub struct Pipeline {
    pub stages: Vec<Stage>,
    pub raw_source: String,
}

/// Complete generated open-world terrain package.
#[derive(Debug, Clone)]
pub struct TerrainPackage {
    pub field: HeightField,
    pub biomes: BiomeMap,
    pub hydrology: HydrologyResult,
    pub scatter: Vec<ScatterInstance>,
    pub theme: BiomeTheme,
    pub backend_name: String,
    pub used_gpu: bool,
    pub stage_timings_ms: Vec<(String, f64)>,
    pub total_ms: f64,
}

/// Returns the canonical concise DSL script (`~140-220` tokens) for one of the 4 flagship presets.
pub fn preset_dsl(name: &str, resolution: usize, seed_override: Option<u32>) -> Option<String> {
    let res = resolution.clamp(64, 4096);
    let s = |default_seed: u32| seed_override.unwrap_or(default_seed);
    // Scale droplet count proportionally with map area so 512..4096 terrains share crisp gully density
    let drops = ((res as f64 / 512.0).powi(2) * 140_000.0).round() as u32;
    let sw_iters = if res >= 2048 { 220 } else { 260 };

    match name.to_ascii_lowercase().as_str() {
        "alpine" | "alps" => Some(format!(
            concat!(
                "world res={res} size=6400 max_h=3400 sea=0 tileable=false seed={seed}\n",
                "| ridged freq=1.75 oct=7 lac=2.14 gain=0.52 sharp=2.45 amp=1950 mode=replace\n",
                "| swiss freq=2.6 oct=6 lac=2.12 gain=0.52 warp=0.28 amp=740 mode=add\n",
                "| tectonic plates=5 uplift=1080 fault=240 warp=0.17\n",
                "| warp freq=1.35 oct=3 strength=0.13\n",
                "| glacial_valley depth=960 width=0.22 bend=0.15\n",
                "| normalize min=160 max=3450\n",
                "| erode_glacial snowline=1650 strength=0.82 iters=28\n",
                "| erode_sw iters={sw_iters} rain=0.020 evap=0.015 kc=4.8 ks=0.38 kd=0.28\n",
                "| erode_drop count={drops} radius=3 inertia=0.26 cap=7.5 erode=0.30\n",
                "| thermal iters=75 talus=33 rock=54 rate=0.35\n",
                "| hydro fill_lakes=true min_lake=2.5 max_lake=140 min_flow=150 carve=16 wf_slope=25\n",
                "| biome theme=alpine snowline=0.46 timberline=0.38 moisture=1.10\n",
                "| scatter min_dist=34 max=12000\n"
            ),
            res = res,
            seed = s(42),
            sw_iters = sw_iters,
            drops = drops,
        )),
        "canyon" | "grand_canyon" => Some(format!(
            concat!(
                "world res={res} size=7200 max_h=2200 sea=0 tileable=false seed={seed}\n",
                "| fbm freq=1.4 oct=5 lac=2.05 gain=0.48 amp=420 mode=replace\n",
                "| swiss freq=2.2 oct=5 lac=2.10 gain=0.48 warp=0.16 amp=360 mode=add\n",
                "| normalize min=1480 max=2180\n",
                "| canyon depth=1240 floor=0.022 rim=0.175 meander=0.22 freq=1.45 tribs=0.72\n",
                "| strata bands=15 terrace=0.64 tilt_x=115 tilt_y=-70 fold=85 contrast=0.86\n",
                "| erode_sw iters={sw_iters} rain=0.016 evap=0.018 kc=4.4 ks=0.40 kd=0.26\n",
                "| erode_drop count={drops} radius=3 inertia=0.22 cap=6.8 erode=0.32\n",
                "| thermal iters=65 talus=32 rock=62 rate=0.32\n",
                "| hydro fill_lakes=true min_lake=3.0 max_lake=60 min_flow=140 carve=20 wf_slope=26\n",
                "| biome theme=canyon snowline=1.40 timberline=0.24 moisture=0.34\n",
                "| scatter min_dist=42 max=8000\n"
            ),
            res = res,
            seed = s(108),
            sw_iters = sw_iters,
            drops = drops,
        )),
        "volcanic" | "volcano" | "island" => Some(format!(
            concat!(
                "world res={res} size=6000 max_h=1900 sea=0 tileable=false seed={seed}\n",
                "| ridged freq=2.4 oct=6 lac=2.12 gain=0.52 sharp=2.15 amp=520 mode=replace\n",
                "| volcano cx=0.47 cy=0.49 radius=0.35 height=1850 crater=0.23 depth=0.46 ribs=0.26\n",
                "| volcano cx=0.76 cy=0.30 radius=0.15 height=680 crater=0.18 depth=0.30 ribs=0.18\n",
                "| warp freq=1.9 oct=3 strength=0.065\n",
                "| island sea_floor=-220 shelf=-12 radius=0.37\n",
                "| erode_sw iters={sw_iters} rain=0.022 evap=0.014 kc=4.6 ks=0.38 kd=0.30\n",
                "| erode_drop count={drops} radius=3 inertia=0.28 cap=7.0 erode=0.28\n",
                "| erode_coastal band=32 strength=0.75 iters=22\n",
                "| thermal iters=65 talus=32 rock=50 rate=0.34\n",
                "| hydro fill_lakes=true min_lake=2.0 max_lake=150 min_flow=120 carve=12 wf_slope=25\n",
                "| biome theme=volcanic snowline=1.35 timberline=0.60 moisture=1.38\n",
                "| scatter min_dist=28 max=14000\n"
            ),
            res = res,
            seed = s(307),
            sw_iters = sw_iters,
            drops = drops,
        )),
        "highland" | "scottish" => Some(format!(
            concat!(
                "world res={res} size=5400 max_h=1450 sea=0 tileable=false seed={seed}\n",
                "| highland relief=1320\n",
                "| swiss freq=3.2 oct=6 lac=2.15 gain=0.52 warp=0.22 amp=340 mode=add\n",
                "| strata bands=10 terrace=0.36 tilt_x=65 tilt_y=45 fold=70 contrast=0.62\n",
                "| warp freq=1.6 oct=3 strength=0.09\n",
                "| normalize min=45 max=1420\n",
                "| erode_sw iters={sw_iters} rain=0.026 evap=0.012 kc=4.5 ks=0.36 kd=0.32\n",
                "| erode_drop count={drops} radius=3 inertia=0.30 cap=6.5 erode=0.26\n",
                "| thermal iters=60 talus=32 rock=52 rate=0.32\n",
                "| hydro fill_lakes=true min_lake=1.5 max_lake=95 min_flow=95 carve=15 wf_slope=20 wf_flow=60\n",
                "| biome theme=highland snowline=0.95 timberline=0.35 moisture=1.68\n",
                "| scatter min_dist=32 max=12000\n"
            ),
            res = res,
            seed = s(519),
            sw_iters = sw_iters,
            drops = drops,
        )),
        _ => None,
    }
}

/// Lists all built-in showcase presets.
pub fn preset_names() -> &'static [&'static str] {
    &["alpine", "canyon", "volcanic", "highland"]
}

/// Parses a pipe-delimited terrain DSL script into a `Pipeline`.
pub fn parse_dsl(src: &str) -> Result<Pipeline, String> {
    // Strip `#` line comments and join lines, splitting on `|` or newlines starting a command
    let mut cleaned = String::with_capacity(src.len());
    for line in src.lines() {
        let code = match line.find('#') {
            Some(pos) => &line[..pos],
            None => line,
        };
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !cleaned.is_empty() && !trimmed.starts_with('|') {
            cleaned.push('|');
        }
        cleaned.push_str(trimmed);
        cleaned.push(' ');
    }

    let mut stages = Vec::new();
    for raw_seg in cleaned.split('|') {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            continue;
        }
        let mut tokens = seg.split_whitespace();
        let Some(op) = tokens.next() else {
            continue;
        };
        let mut args = HashMap::new();
        for tok in tokens {
            if let Some((k, v)) = tok.split_once('=') {
                args.insert(k.to_ascii_lowercase(), v.to_string());
            } else {
                // Allow bare positional integer for `world 1024` shorthand
                if op.eq_ignore_ascii_case("world") && !args.contains_key("res") {
                    args.insert("res".to_string(), tok.to_string());
                } else {
                    return Err(format!("invalid token `{tok}` in stage `{op}` (expected key=value)"));
                }
            }
        }
        stages.push(Stage {
            op: op.to_ascii_lowercase(),
            args,
        });
    }

    if stages.is_empty() {
        return Err("empty terrain DSL pipeline".into());
    }
    Ok(Pipeline {
        stages,
        raw_source: src.to_string(),
    })
}

fn get_f32(args: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    args.get(key)
        .and_then(|s| s.trim_end_matches(['m', 'd', 'e', 'g']).parse::<f32>().ok())
        .unwrap_or(default)
}

fn get_u32(args: &HashMap<String, String>, key: &str, default: u32) -> u32 {
    args.get(key)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default)
}

fn get_usize(args: &HashMap<String, String>, key: &str, default: usize) -> usize {
    args.get(key)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

fn get_bool(args: &HashMap<String, String>, key: &str, default: bool) -> bool {
    args.get(key)
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on"))
        .unwrap_or(default)
}

fn get_blend(args: &HashMap<String, String>, default: BlendMode) -> BlendMode {
    match args.get("mode").map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("replace") => BlendMode::Replace,
        Some("add") => BlendMode::Add,
        Some("mul") | Some("multiply") => BlendMode::Multiply,
        Some("max") => BlendMode::Max,
        _ => default,
    }
}

/// Executes a parsed `Pipeline` end-to-end (tectonics -> GPU/CPU erosion -> hydrology -> biomes -> scatter).
pub fn execute_pipeline(
    pipeline: &Pipeline,
    backend_pref: ComputeBackend,
    res_override: Option<usize>,
) -> Result<TerrainPackage, String> {
    let total_t0 = Instant::now();
    let dev = active_device_info(backend_pref);

    // Initialize world parameters from first `world` stage if present
    let mut res = 512usize;
    let mut scale = WorldScale::default();
    let mut base_seed = 42u32;

    if let Some(first) = pipeline.stages.first()
        && first.op == "world"
    {
        res = get_usize(&first.args, "res", 512).clamp(32, 4096);
        scale.world_size_m = get_f32(&first.args, "size", 4096.0).max(64.0);
        scale.max_elevation_m = get_f32(&first.args, "max_h", 2400.0).max(50.0);
        scale.sea_level_m = get_f32(&first.args, "sea", 0.0);
        scale.tileable = get_bool(&first.args, "tileable", false);
        base_seed = get_u32(&first.args, "seed", 42);
    }
    if let Some(r) = res_override {
        res = r.clamp(32, 4096);
    }

    let mut hf = HeightField::new(res, res, scale);
    let mut theme = BiomeTheme::Alpine;
    let mut biome_cfg: Option<BiomeConfig> = None;
    let mut hydro_res: Option<HydrologyResult> = None;
    let mut scatter_cfg: Option<ScatterConfig> = None;
    let mut used_gpu = false;
    let mut stage_timings_ms = Vec::new();

    for (stage_idx, st) in pipeline.stages.iter().enumerate() {
        let t0 = Instant::now();
        let stage_seed = get_u32(
            &st.args,
            "seed",
            base_seed.wrapping_add((stage_idx as u32).wrapping_mul(131)),
        );
        match st.op.as_str() {
            "world" => {}
            "ridged" => {
                let p = FractalParams {
                    freq: get_f32(&st.args, "freq", 1.8),
                    octaves: get_u32(&st.args, "oct", 7),
                    lacunarity: get_f32(&st.args, "lac", 2.12),
                    gain: get_f32(&st.args, "gain", 0.52),
                    seed: stage_seed,
                    tileable: hf.scale.tileable,
                };
                let default_amp = hf.scale.max_elevation_m * 0.8;
                apply_ridged(
                    &mut hf,
                    p,
                    get_f32(&st.args, "sharp", 2.3),
                    get_f32(&st.args, "amp", default_amp),
                    get_blend(&st.args, BlendMode::Replace),
                );
            }
            "swiss" => {
                let p = FractalParams {
                    freq: get_f32(&st.args, "freq", 2.4),
                    octaves: get_u32(&st.args, "oct", 6),
                    lacunarity: get_f32(&st.args, "lac", 2.1),
                    gain: get_f32(&st.args, "gain", 0.5),
                    seed: stage_seed,
                    tileable: hf.scale.tileable,
                };
                apply_swiss(
                    &mut hf,
                    p,
                    get_f32(&st.args, "warp", 0.22),
                    get_f32(&st.args, "amp", 650.0),
                    get_blend(&st.args, BlendMode::Add),
                );
            }
            "fbm" => {
                let p = FractalParams {
                    freq: get_f32(&st.args, "freq", 1.6),
                    octaves: get_u32(&st.args, "oct", 5),
                    lacunarity: get_f32(&st.args, "lac", 2.05),
                    gain: get_f32(&st.args, "gain", 0.5),
                    seed: stage_seed,
                    tileable: hf.scale.tileable,
                };
                apply_fbm(
                    &mut hf,
                    p,
                    get_f32(&st.args, "amp", 600.0),
                    get_blend(&st.args, BlendMode::Add),
                );
            }
            "warp" => {
                let p = FractalParams {
                    freq: get_f32(&st.args, "freq", 1.5),
                    octaves: get_u32(&st.args, "oct", 3),
                    lacunarity: 2.05,
                    gain: 0.5,
                    seed: stage_seed,
                    tileable: hf.scale.tileable,
                };
                apply_domain_warp(&mut hf, p, get_f32(&st.args, "strength", 0.12));
            }
            "tectonic" => {
                apply_tectonic_voronoi(
                    &mut hf,
                    TectonicConfig {
                        plates: get_u32(&st.args, "plates", 5),
                        uplift_m: get_f32(&st.args, "uplift", 950.0),
                        fault_m: get_f32(&st.args, "fault", 280.0),
                        boundary_warp: get_f32(&st.args, "warp", 0.16),
                        seed: stage_seed,
                    },
                );
            }
            "strata" => {
                apply_strata_terrace(
                    &mut hf,
                    StrataConfig {
                        bands: get_f32(&st.args, "bands", 14.0),
                        terrace_strength: get_f32(&st.args, "terrace", 0.55),
                        tilt_x_m: get_f32(&st.args, "tilt_x", 110.0),
                        tilt_y_m: get_f32(&st.args, "tilt_y", -70.0),
                        fold_amp_m: get_f32(&st.args, "fold", 85.0),
                        hardness_contrast: get_f32(&st.args, "contrast", 0.8),
                        seed: stage_seed,
                    },
                );
            }
            "volcano" => {
                apply_volcano_caldera(
                    &mut hf,
                    VolcanoConfig {
                        cx: get_f32(&st.args, "cx", 0.48),
                        cy: get_f32(&st.args, "cy", 0.50),
                        radius: get_f32(&st.args, "radius", 0.36),
                        height_m: get_f32(&st.args, "height", 1750.0),
                        crater_ratio: get_f32(&st.args, "crater", 0.24),
                        crater_depth: get_f32(&st.args, "depth", 0.44),
                        flank_ridges: get_f32(&st.args, "ribs", 0.24),
                        seed: stage_seed,
                    },
                );
            }
            "canyon" => {
                apply_canyon_meander(
                    &mut hf,
                    CanyonMeanderConfig {
                        depth_m: get_f32(&st.args, "depth", 1180.0),
                        floor_width: get_f32(&st.args, "floor", 0.022),
                        rim_width: get_f32(&st.args, "rim", 0.17),
                        meander_amp: get_f32(&st.args, "meander", 0.21),
                        meander_freq: get_f32(&st.args, "freq", 1.5),
                        tributaries: get_f32(&st.args, "tribs", 0.68),
                        seed: stage_seed,
                    },
                );
            }
            "glacial_valley" | "fjord" => {
                apply_glacial_valley(
                    &mut hf,
                    get_f32(&st.args, "depth", 900.0),
                    get_f32(&st.args, "width", 0.22),
                    get_f32(&st.args, "bend", 0.14),
                    stage_seed,
                );
            }
            "island" => {
                apply_island_archipelago(
                    &mut hf,
                    get_f32(&st.args, "sea_floor", -220.0),
                    get_f32(&st.args, "shelf", -12.0),
                    get_f32(&st.args, "radius", 0.37),
                    stage_seed,
                );
            }
            "highland" => {
                apply_highland_escarpment(&mut hf, get_f32(&st.args, "relief", 1300.0), stage_seed);
            }
            "normalize" => {
                let default_max = hf.scale.max_elevation_m;
                hf.normalize_to(
                    get_f32(&st.args, "min", 0.0),
                    get_f32(&st.args, "max", default_max),
                );
            }
            "erode_sw" => {
                let g = erode_shallow_water(
                    &mut hf,
                    ShallowWaterConfig {
                        iterations: get_u32(&st.args, "iters", 220),
                        dt: get_f32(&st.args, "dt", 0.035),
                        rain_rate: get_f32(&st.args, "rain", 0.018),
                        evaporation: get_f32(&st.args, "evap", 0.016),
                        capacity: get_f32(&st.args, "kc", 4.2),
                        erosion_rate: get_f32(&st.args, "ks", 0.36),
                        deposition_rate: get_f32(&st.args, "kd", 0.30),
                        ..ShallowWaterConfig::default()
                    },
                    backend_pref,
                );
                used_gpu |= g;
            }
            "erode_drop" => {
                let g = erode_droplets(
                    &mut hf,
                    DropletConfig {
                        droplets: get_u32(&st.args, "count", 200_000),
                        max_lifetime: get_u32(&st.args, "life", 72),
                        radius: get_usize(&st.args, "radius", 3),
                        inertia: get_f32(&st.args, "inertia", 0.28),
                        capacity: get_f32(&st.args, "cap", 6.8),
                        erode_speed: get_f32(&st.args, "erode", 0.28),
                        deposit_speed: get_f32(&st.args, "deposit", 0.28),
                        seed: stage_seed as u64,
                        ..DropletConfig::default()
                    },
                    backend_pref,
                );
                used_gpu |= g;
            }
            "thermal" => {
                let g = erode_thermal(
                    &mut hf,
                    ThermalConfig {
                        iterations: get_u32(&st.args, "iters", 75),
                        talus_angle_deg: get_f32(&st.args, "talus", 33.0),
                        bedrock_angle_deg: get_f32(&st.args, "rock", 52.0),
                        rate: get_f32(&st.args, "rate", 0.35),
                    },
                    backend_pref,
                );
                used_gpu |= g;
            }
            "erode_glacial" => {
                erode_glacial_cpu(
                    &mut hf,
                    get_f32(&st.args, "snowline", 1600.0),
                    get_f32(&st.args, "strength", 0.8),
                    get_u32(&st.args, "iters", 25),
                );
            }
            "erode_coastal" => {
                erode_coastal_cpu(
                    &mut hf,
                    get_f32(&st.args, "band", 32.0),
                    get_f32(&st.args, "strength", 0.7),
                    get_u32(&st.args, "iters", 20),
                );
            }
            "hydro" => {
                let hr = solve_hydrology(
                    &mut hf,
                    HydrologyConfig {
                        fill_lakes: get_bool(&st.args, "fill_lakes", true),
                        min_lake_depth_m: get_f32(&st.args, "min_lake", 1.8),
                        max_lake_depth_m: get_f32(&st.args, "max_lake", 150.0),
                        min_river_flow: get_f32(&st.args, "min_flow", 150.0),
                        carve_depth_m: get_f32(&st.args, "carve", 15.0),
                        waterfall_slope_deg: get_f32(&st.args, "wf_slope", 24.0),
                        min_waterfall_flow: get_f32(&st.args, "wf_flow", 90.0),
                        mfd_exponent: get_f32(&st.args, "mfd", 1.45),
                    },
                );
                hydro_res = Some(hr);
            }
            "biome" => {
                if let Some(tname) = st.args.get("theme").or_else(|| st.args.get("preset"))
                    && let Some(t) = BiomeTheme::from_name(tname)
                {
                    theme = t;
                }
                let mut b = BiomeConfig::for_theme(theme);
                b.snowline = get_f32(&st.args, "snowline", b.snowline);
                b.timberline = get_f32(&st.args, "timberline", b.timberline);
                b.moisture = get_f32(&st.args, "moisture", b.moisture);
                b.seed = stage_seed;
                biome_cfg = Some(b);
            }
            "scatter" => {
                scatter_cfg = Some(ScatterConfig {
                    min_distance_m: get_f32(&st.args, "min_dist", 32.0),
                    max_instances: get_usize(&st.args, "max", 12_000),
                    max_slope_deg: get_f32(&st.args, "max_slope", 33.0),
                    seed: stage_seed as u64,
                });
            }
            other => {
                return Err(format!("unknown DSL stage `{other}`"));
            }
        }
        stage_timings_ms.push((st.op.clone(), t0.elapsed().as_secs_f64() * 1000.0));
    }

    // Ensure hydrology & biomes are always populated even if omitted in a minimal DSL script
    let hydrology = match hydro_res {
        Some(h) => h,
        None => solve_hydrology(&mut hf, HydrologyConfig::default()),
    };
    let b_cfg = biome_cfg.unwrap_or_else(|| BiomeConfig::for_theme(theme));
    let t_b = Instant::now();
    let biomes = compute_biomes(&hf, b_cfg);
    stage_timings_ms.push(("compute_biomes".into(), t_b.elapsed().as_secs_f64() * 1000.0));

    let t_s = Instant::now();
    let scatter = scatter_vegetation(&hf, &biomes, scatter_cfg.unwrap_or_default());
    stage_timings_ms.push(("scatter_exec".into(), t_s.elapsed().as_secs_f64() * 1000.0));

    Ok(TerrainPackage {
        field: hf,
        biomes,
        hydrology,
        scatter,
        theme,
        backend_name: format!("{} ({})", dev.name, dev.backend),
        used_gpu,
        stage_timings_ms,
        total_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_four_presets_parse_within_token_budget_and_execute_cleanly() {
        for &name in preset_names() {
            let dsl = preset_dsl(name, 64, Some(42)).unwrap();
            // Confirm concise AI-native token footprint (< 300 tokens, far under 1,000)
            let approx_tokens = dsl.split_whitespace().count();
            assert!(approx_tokens < 250, "preset {name} too verbose: {approx_tokens} tokens");
            let pipe = parse_dsl(&dsl).unwrap();
            let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(64)).unwrap();
            assert_eq!(pkg.field.count_non_finite(), 0);
            assert_eq!(pkg.field.width, 64);
        }
    }
}
