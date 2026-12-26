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
    DropletConfig, ShallowWaterConfig, ThermalConfig, WindConfig, erode_coastal_cpu,
    erode_glacial_cpu, erode_wind_cpu,
};
use crate::field::{HeightField, WorldScale};
use crate::gpu::{
    ComputeBackend, GpuErosionOp, active_device_info, erode_fused_sequence,
};
use crate::hydrology::{HydrologyConfig, HydrologyResult, solve_hydrology};
use crate::noise::FractalParams;
use crate::tectonics::{
    BlendMode, CanyonMeanderConfig, LochConfig, StrataConfig, TectonicConfig, VolcanoConfig,
    apply_canyon_meander, apply_canyon_river_ribbon, apply_domain_warp, apply_fbm,
    apply_glacial_valley, apply_highland_escarpment, apply_island_archipelago, apply_ridged,
    apply_river_or_loch_basin, apply_strata_terrace, apply_swiss, apply_tectonic_voronoi,
    apply_volcano_caldera,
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
    // Scale droplet count proportionally with map area so 512..4096 terrains share crisp dendritic gullies
    let drops = ((res as f64 / 512.0).powi(2) * 200_000.0).round() as u32;
    let sw_iters = if res >= 2048 { 240 } else { 280 };

    match name.to_ascii_lowercase().as_str() {
        "alpine" | "alps" => Some(format!(
            concat!(
                "world res={res} size=9600 max_h=3050 sea=0 tileable=false seed={seed}\n",
                "| ridged freq=1.35 oct=8 lac=2.08 gain=0.52 sharp=2.45 amp=1850 mode=replace\n",
                "| swiss freq=2.2 oct=7 lac=2.10 gain=0.52 warp=0.25 amp=780 mode=add\n",
                "| tectonic plates=2 uplift=880 fault=180 warp=0.26\n",
                "| warp freq=1.25 oct=3 strength=0.11\n",
                "| glacial_valley depth=940 width=0.23 bend=0.14\n",
                "| normalize min=220 max=3080\n",
                "| erode_glacial snowline=1500 strength=0.78 iters=24\n",
                "| erode_sw iters={sw_iters} rain=0.022 evap=0.015 kc=5.2 ks=0.42 kd=0.30\n",
                "| erode_drop count={drops} radius=3 inertia=0.26 cap=9.2 erode=0.40\n",
                "| ridged freq=9.5 oct=4 lac=2.18 gain=0.50 sharp=2.3 amp=125 mode=add\n",
                "| erode_wind iters=20 azimuth=305 strength=0.30 carry=1.5\n",
                "| thermal iters=60 talus=32 rock=56 rate=0.34\n",
                "| hydro fill_lakes=true min_lake=6.0 max_lake=95 min_flow=520 carve=16 wf_slope=36 wf_flow=4200\n",
                "| biome theme=alpine snowline=0.46 timberline=0.56 moisture=1.28\n",
                "| scatter min_dist=36 max=14000\n"
            ),
            res = res,
            seed = s(42),
            sw_iters = sw_iters,
            drops = drops,
        )),
        "canyon" | "grand_canyon" => Some(format!(
            concat!(
                "world res={res} size=9200 max_h=1950 sea=0 tileable=false seed={seed}\n",
                "| fbm freq=1.2 oct=5 lac=2.04 gain=0.46 amp=240 mode=replace\n",
                "| swiss freq=2.0 oct=5 lac=2.08 gain=0.48 warp=0.14 amp=200 mode=add\n",
                "| normalize min=1480 max=1920\n",
                "| canyon depth=940 floor=0.026 rim=0.185 meander=0.22 freq=1.15 tribs=0.74\n",
                "| strata bands=14 terrace=0.64 tilt_x=95 tilt_y=-55 fold=60 contrast=0.88\n",
                "| erode_sw iters={sw_iters} rain=0.016 evap=0.018 kc=4.8 ks=0.42 kd=0.28\n",
                "| erode_drop count={drops} radius=3 inertia=0.20 cap=8.2 erode=0.38\n",
                "| thermal iters=52 talus=31 rock=64 rate=0.30\n",
                "| erode_wind iters=26 azimuth=290 strength=0.42 carry=1.8\n",
                "| hydro fill_lakes=false min_lake=8.0 max_lake=20 min_flow=1800 carve=18 wf_slope=48 wf_flow=99999999\n",
                "| canyon_river floor=0.034 meander=0.22 freq=1.15 depth=12.0\n",
                "| biome theme=canyon snowline=1.40 timberline=0.22 moisture=0.32\n",
                "| scatter min_dist=44 max=9000\n"
            ),
            res = res,
            seed = s(108),
            sw_iters = sw_iters,
            drops = drops,
        )),
        "volcanic" | "volcano" | "island" => Some(format!(
            concat!(
                "world res={res} size=8600 max_h=1450 sea=0 tileable=false seed={seed}\n",
                "| ridged freq=2.2 oct=6 lac=2.10 gain=0.50 sharp=1.95 amp=260 mode=replace\n",
                "| volcano cx=0.45 cy=0.48 radius=0.33 height=1360 crater=0.22 depth=0.36 ribs=0.38\n",
                "| volcano cx=0.77 cy=0.31 radius=0.14 height=520 crater=0.18 depth=0.28 ribs=0.26\n",
                "| warp freq=1.7 oct=3 strength=0.055\n",
                "| island sea_floor=-180 shelf=-9 radius=0.35\n",
                "| erode_sw iters={sw_iters} rain=0.026 evap=0.013 kc=5.4 ks=0.46 kd=0.30\n",
                "| erode_drop count={drops} radius=3 inertia=0.20 cap=11.8 erode=0.50\n",
                "| erode_coastal band=26 strength=0.72 iters=20\n",
                "| thermal iters=60 talus=31 rock=52 rate=0.34\n",
                "| hydro fill_lakes=true min_lake=12.0 max_lake=420 min_flow=520 carve=10 wf_slope=45 wf_flow=99999999\n",
                "| biome theme=volcanic snowline=1.35 timberline=0.72 moisture=1.55\n",
                "| scatter min_dist=32 max=15000\n"
            ),
            res = res,
            seed = s(307),
            sw_iters = sw_iters,
            drops = drops,
        )),
        "highland" | "scottish" => Some(format!(
            concat!(
                "world res={res} size=7800 max_h=1180 sea=0 tileable=false seed={seed}\n",
                "| highland relief=1120\n",
                "| swiss freq=2.4 oct=6 lac=2.10 gain=0.46 warp=0.12 amp=95 mode=add\n",
                "| strata bands=8 terrace=0.26 tilt_x=45 tilt_y=30 fold=42 contrast=0.55\n",
                "| warp freq=1.4 oct=3 strength=0.055\n",
                "| normalize min=95 max=1160\n",
                "| erode_sw iters={sw_iters} rain=0.028 evap=0.012 kc=4.6 ks=0.34 kd=0.34\n",
                "| erode_drop count={drops} radius=4 inertia=0.32 cap=6.4 erode=0.25\n",
                "| thermal iters=54 talus=30 rock=54 rate=0.32\n",
                "| hydro fill_lakes=true min_lake=3.5 max_lake=140 min_flow=340 carve=16 wf_slope=20 wf_flow=820\n",
                "| biome theme=highland snowline=0.96 timberline=0.40 moisture=1.78\n",
                "| scatter min_dist=34 max=14000\n"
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

    let mut pending_gpu_ops: Vec<GpuErosionOp> = Vec::new();
    let flush_gpu_ops = |hf: &mut HeightField,
                         pending: &mut Vec<GpuErosionOp>,
                         used_gpu: &mut bool,
                         timings: &mut Vec<(String, f64)>| {
        if pending.is_empty() {
            return;
        }
        let tf = Instant::now();
        let count = pending.len();
        let g = erode_fused_sequence(hf, pending, backend_pref);
        *used_gpu |= g;
        timings.push((format!("gpu_fused({count}ops)"), tf.elapsed().as_secs_f64() * 1000.0));
        pending.clear();
    };

    for (stage_idx, st) in pipeline.stages.iter().enumerate() {
        let stage_seed = get_u32(
            &st.args,
            "seed",
            base_seed.wrapping_add((stage_idx as u32).wrapping_mul(131)),
        );
        // Coalesce consecutive GPU-accelerable erosion ops into a single zero-roundtrip VRAM session
        match st.op.as_str() {
            "erode_sw" => {
                pending_gpu_ops.push(GpuErosionOp::ShallowWater(ShallowWaterConfig {
                    iterations: get_u32(&st.args, "iters", 220),
                    dt: get_f32(&st.args, "dt", 0.035),
                    rain_rate: get_f32(&st.args, "rain", 0.018),
                    evaporation: get_f32(&st.args, "evap", 0.016),
                    capacity: get_f32(&st.args, "kc", 4.2),
                    erosion_rate: get_f32(&st.args, "ks", 0.36),
                    deposition_rate: get_f32(&st.args, "kd", 0.30),
                    ..ShallowWaterConfig::default()
                }));
                continue;
            }
            "erode_drop" => {
                pending_gpu_ops.push(GpuErosionOp::Droplets(DropletConfig {
                    droplets: get_u32(&st.args, "count", 200_000),
                    max_lifetime: get_u32(&st.args, "life", 72),
                    radius: get_usize(&st.args, "radius", 3),
                    inertia: get_f32(&st.args, "inertia", 0.28),
                    capacity: get_f32(&st.args, "cap", 6.8),
                    erode_speed: get_f32(&st.args, "erode", 0.28),
                    deposit_speed: get_f32(&st.args, "deposit", 0.28),
                    seed: stage_seed as u64,
                    ..DropletConfig::default()
                }));
                continue;
            }
            "thermal" => {
                pending_gpu_ops.push(GpuErosionOp::Thermal(ThermalConfig {
                    iterations: get_u32(&st.args, "iters", 75),
                    talus_angle_deg: get_f32(&st.args, "talus", 33.0),
                    bedrock_angle_deg: get_f32(&st.args, "rock", 52.0),
                    rate: get_f32(&st.args, "rate", 0.35),
                }));
                continue;
            }
            _ => {
                flush_gpu_ops(&mut hf, &mut pending_gpu_ops, &mut used_gpu, &mut stage_timings_ms);
            }
        }
        let t0 = Instant::now();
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
            "canyon_river" => {
                apply_canyon_river_ribbon(
                    &mut hf,
                    CanyonMeanderConfig {
                        floor_width: get_f32(&st.args, "floor", 0.026),
                        meander_amp: get_f32(&st.args, "meander", 0.22),
                        meander_freq: get_f32(&st.args, "freq", 1.15),
                        seed: stage_seed,
                        ..CanyonMeanderConfig::default()
                    },
                    get_f32(&st.args, "depth", 9.0),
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
            "loch" => {
                apply_river_or_loch_basin(
                    &mut hf,
                    LochConfig {
                        cx: get_f32(&st.args, "cx", 0.50),
                        cy: get_f32(&st.args, "cy", 0.72),
                        rx: get_f32(&st.args, "rx", 0.16),
                        ry: get_f32(&st.args, "ry", 0.11),
                        water_level_bias_m: get_f32(&st.args, "bias", 12.0),
                        max_depth_m: get_f32(&st.args, "depth", 50.0),
                        seed: stage_seed,
                    },
                );
            }
            "normalize" => {
                let default_max = hf.scale.max_elevation_m;
                hf.normalize_to(
                    get_f32(&st.args, "min", 0.0),
                    get_f32(&st.args, "max", default_max),
                );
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
            "erode_wind" => {
                erode_wind_cpu(
                    &mut hf,
                    WindConfig {
                        iterations: get_u32(&st.args, "iters", 30),
                        azimuth_deg: get_f32(&st.args, "azimuth", 315.0),
                        strength: get_f32(&st.args, "strength", 0.38),
                        carry_cells: get_f32(&st.args, "carry", 1.6),
                    },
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
    flush_gpu_ops(&mut hf, &mut pending_gpu_ops, &mut used_gpu, &mut stage_timings_ms);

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
            let approx_tokens = dsl.split_whitespace().count();
            assert!(approx_tokens < 250, "preset {name} too verbose: {approx_tokens} tokens");
            let pipe = parse_dsl(&dsl).unwrap();
            let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(64)).unwrap();
            assert_eq!(pkg.field.count_non_finite(), 0);
            assert_eq!(pkg.field.width, 64);
        }
    }

    #[test]
    fn tileable_pipeline_with_gpu_erosion_stitches_seamlessly() {
        let dsl = "world res=64 size=4096 max_h=1200 sea=-100 tileable=true seed=7 \
            | ridged freq=2 oct=5 sharp=2.0 amp=900 mode=replace \
            | erode_sw iters=40 rain=0.02 evap=0.015 \
            | erode_drop count=16384 radius=3 \
            | thermal iters=30 talus=32 rock=48";
        let pipe = parse_dsl(dsl).unwrap();
        let mut pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(64)).unwrap();
        let rep = crate::eval::evaluate_and_autofix(&mut pkg.field);
        assert_eq!(rep.non_finite_count, 0);
        assert!(rep.seam_max_diff_m < 1e-3, "seam error too high: {}", rep.seam_max_diff_m);
        assert!(rep.score >= 85, "unexpectedly low tileable score: {} issues={:?}", rep.score, rep.issues);
    }
}
