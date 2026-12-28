//! Concise AI-native pipeline terrain DSL (`< 1,000` tokens per world) plus 4 cinematic showcase presets:
//! - `alpine`: Snow-capped Alpine peaks, sharp granite arêtes & glacial valley
//! - `canyon`: Grand Canyon stratified red-rock mesas & Horseshoe-bend meandering river
//! - `volcanic`: Volcanic archipelago caldera, coral turquoise lagoon & coastal cliff erosion
//! - `highland`: Scottish Highlands wet peat moors, terraced crags, dark lochs & cascading waterfalls

use crate::biome::{
    BiomeConfig, BiomeMap, BiomeTheme, PcgPointInstance, PcgScatterConfig, ScatterConfig,
    ScatterInstance, compute_biomes, scatter_pcg_points, scatter_vegetation_masked,
};
use crate::erosion::{
    CoastalConfig, CoastalErosionConfig, DropletConfig, GlacialCarveConfig, GlacialConfig,
    ShallowWaterConfig, ThermalConfig, WindConfig, apply_coastal_erosion, apply_glacial_carve,
};
use crate::field::{HeightField, WorldScale};
use crate::gpu::{
    ComputeBackend, GpuErosionOp, active_device_info, erode_fused_sequence,
};
use crate::hydrology::{
    AlluvialFanConfig, BraidedRiverConfig, HydrologyConfig, HydrologyResult, RiverDeltaConfig,
    RiverMeanderConfig, apply_alluvial_fan, apply_braided_river, apply_plunge_pools_standalone,
    apply_river_delta, apply_river_meander, solve_hydrology,
};
use crate::io::dem::{
    DemFormat, DemImportConfig, import_dem_file, import_esri_asc_file, import_geotiff_file,
    import_png_file, import_r16_file,
};
use crate::io::geojson::{
    GeoCoordSpace, GeoJsonImportConfig, GeoJsonMode, import_geojson_file,
};
use crate::level::{
    AutoRoadConfig, CorridorConfig, CorridorMode, CorridorResult, GradePadConfig, GradePadResult,
    PadElevation, PadShape, PlateauConfig, RoutedRoad, SplineFlattenConfig, apply_carve_corridor,
    apply_carve_corridor_geojson, apply_flatten_spline, apply_grade_pad, apply_stamp_plateau,
    route_road,
};
use crate::mask::{
    AlpineZone, AlpineZonesConfig, AlpineZonesField, AspectConfig, AspectField, AvalancheConfig,
    AvalancheField, CurvatureKind, CurvatureMode, CurvatureZtConfig, CurvatureZtField, FloodConfig,
    FloodField, FloodMode, GeomorphonConfig, HillshadeConfig, HillshadeField, HillshadeMode,
    InsolationConfig, InsolationField, LandslideConfig, MaskCombineOp, MaskRegister,
    MultiViewshedConfig, MultiViewshedField, MultiViewshedMode, OpennessConfig, OpennessField,
    OpennessMode, ProminenceConfig, ProminenceField, RusleConfig, RusleField, SnowDriftConfig,
    SolarSeason, SpiConfig, SpiField, StreamDistanceConfig, StreamDistanceField, SuitabilityConfig,
    SuitabilityField, SvfConfig, SvfField, TpiConfig, TpiField, TpiMode, TraversabilityConfig,
    TraversabilityField, TwiConfig, TwiField, ViewshedConfig, VrmConfig, VrmField, WildfireConfig,
    WildfireField, WindExposureConfig, WindExposureField, apply_hardness_mask, mask_alpine_zones,
    mask_aspect, mask_avalanche, mask_blur, mask_cavity, mask_combine, mask_curvature,
    mask_curvature_zt, mask_distance_to_stream, mask_flood, mask_flow, mask_height, mask_hillshade,
    mask_insolation_with_config, mask_landform, mask_landslide, mask_openness, mask_prominence,
    mask_slope, mask_snow_drift, mask_soil_erosion, mask_spi, mask_suitability, mask_svf, mask_tpi,
    mask_traversability, mask_twi, mask_viewshed, mask_viewshed_multi, mask_vrm, mask_watershed,
    mask_wildfire, mask_wind_exposure,
};
use crate::noise::FractalParams;
use crate::tectonics::{
    BadlandsConfig, BlendMode, CanyonMeanderConfig, ContourTerracesConfig, FaultScarpConfig,
    FjordCarveConfig, ImpactCraterConfig, KarstConfig, LavaFlowConfig, LavaFlowResult, LochConfig,
    MesaStrataConfig, SandDunesConfig, StrataConfig, StratovolcanoConfig, TectonicConfig,
    VolcanoConfig, apply_badlands, apply_canyon_meander, apply_canyon_river_ribbon,
    apply_contour_terraces, apply_domain_warp, apply_fault_scarp, apply_fbm, apply_fjord_carve,
    apply_glacial_valley, apply_highland_escarpment, apply_impact_crater, apply_island_archipelago,
    apply_karst_dissolve, apply_lava_flow, apply_mesa_strata, apply_ridged,
    apply_river_or_loch_basin, apply_sand_dunes, apply_strata_terrace, apply_stratovolcano,
    apply_swiss, apply_tectonic_voronoi, apply_volcano_caldera,
};
use crate::volumetric::{ArchConfig, CaveConfig, OverhangCliffConfig, VolumetricFeature};
use std::collections::HashMap;

/// Cross-platform monotonic timer (no-op returning `0.0 ms` on `wasm32-unknown-unknown`).
struct StageTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl StageTimer {
    #[inline]
    fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_secs_f64() * 1000.0
        }
        #[cfg(target_arch = "wasm32")]
        {
            0.0
        }
    }
}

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
    /// Open-world PCG blue-noise Poisson-disk scattered instances (`scatter_points`) exportable as `scatter.geojson`.
    pub pcg_points: Vec<PcgPointInstance>,
    pub masks: MaskRegister,
    /// True 3D volumetric SDF features (overhangs, natural arches, caves) breaking the 2.5D ceiling.
    pub volumetric_features: Vec<VolumetricFeature>,
    /// Least-cost A* routed terrain roads (`auto_road`) exportable as `roads.geojson`.
    pub roads: Vec<RoutedRoad>,
    /// Civil-engineering cut/fill graded site pads (`grade_pad`).
    pub graded_pads: Vec<GradePadResult>,
    /// Trapezoidal excavated/raised/flattened vector corridors (`carve_corridor`).
    pub corridors: Vec<CorridorResult>,
    /// Optional physical flood inundation simulation (`mask_flood` / `flood_sim`) exportable as `flood_zones.geojson`.
    pub flood: Option<FloodField>,
    /// Optional Beven & Kirkby Topographic Wetness Index (`mask_twi`) statistics.
    pub twi: Option<TwiField>,
    /// Optional clear-sky horizon-occluded solar irradiance (`mask_insolation`) statistics.
    pub insolation: Option<InsolationField>,
    /// Optional Winstral (2002) upwind wind exposure & shelter (`mask_wind_exposure`) statistics.
    pub wind_exposure: Option<WindExposureField>,
    /// Optional Weiss (2001) Topographic Position Index & Riley (1999) TRI (`mask_tpi`) statistics.
    pub tpi: Option<TpiField>,
    /// Optional Rothermel (1972) slope-wind coupled wildfire spread risk (`mask_wildfire`) statistics.
    pub wildfire: Option<WildfireField>,
    /// Optional USDA/FAO RUSLE soil-loss (`mask_soil_erosion`) physical metrics.
    pub rusle: Option<RusleField>,
    /// Optional Zakšek (2011) Sky-View Factor (`mask_svf`) physical openness metrics.
    pub svf: Option<SvfField>,
    /// Optional Yokoyama (2002) Positive/Negative Topographic Openness (`mask_openness`) metrics.
    pub openness: Option<OpennessField>,
    /// Optional Zevenbergen & Thorne (1987) 2nd-order differential curvature (`mask_curvature` / `mask_curvature_zt`) metrics.
    pub curvature_zt: Option<CurvatureZtField>,
    /// Optional multi-observer 3D viewshed coverage & overlap (`mask_viewshed_multi`) metrics.
    pub multi_viewshed: Option<MultiViewshedField>,
    /// Optional exact $O(N)$ Euclidean distance-to-stream buffer (`mask_distance_to_stream`) metrics.
    pub stream_distance: Option<StreamDistanceField>,
    /// Optional USGS / Swiss multidirectional or single-azimuth hillshade (`mask_hillshade`) metrics.
    pub hillshade: Option<HillshadeField>,
    /// Optional GIS Multi-Criteria Evaluation suitability map & Top-K optimal sites (`mask_suitability`).
    pub suitability: Option<SuitabilityField>,
    /// Optional Swiss SLF alpine avalanche PRA & alpha-angle runout (`mask_avalanche`) metrics.
    pub avalanche: Option<AvalancheField>,
    /// Optional Moore et al. (1991) Stream Power Index (`mask_spi`) incision metrics.
    pub spi: Option<SpiField>,
    /// Optional Sappington et al. (2007) 3D Vector Ruggedness Measure (`mask_vrm`) metrics.
    pub vrm: Option<VrmField>,
    /// Optional compass aspect sector & 8-direction rose distribution (`mask_aspect`) metrics.
    pub aspect: Option<AspectField>,
    /// Optional aspect-shifted vertical mountain life-zone belt (`mask_alpine_zones`) metrics.
    pub alpine_zones: Option<AlpineZonesField>,
    /// Optional 0D persistent-homology topological peak prominence (`mask_prominence`) telemetry.
    pub prominence: Option<ProminenceField>,
    /// Optional off-road vehicle / planetary rover traversability (`mask_traversability`) metrics.
    pub traversability: Option<TraversabilityField>,
    /// Terrain-routed viscous basalt lava flows (`lava_flow`) telemetry.
    pub lava_flows: Vec<LavaFlowResult>,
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

fn split_stage_tokens(seg: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = seg.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
            }
            '\\' if in_quotes => {
                // Only escape `\"` and `\\` so Windows file paths like `C:\Users\...\dem.asc` stay intact
                if matches!(chars.peek(), Some('"' | '\\')) {
                    if let Some(esc) = chars.next() {
                        cur.push(esc);
                    }
                } else {
                    cur.push('\\');
                }
            }
            c if c.is_whitespace() && !in_quotes => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if in_quotes {
        return Err(format!("unterminated quoted string in stage `{seg}`"));
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    Ok(tokens)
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
        let toks = split_stage_tokens(seg)?;
        let mut tokens = toks.into_iter();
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
                    args.insert("res".to_string(), tok);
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

#[inline(never)]
fn get_arg<'a>(args: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    args.get(key).map(String::as_str)
}

#[inline(never)]
fn req_arg<'a>(args: &'a HashMap<String, String>, key: &str, op: &str) -> Result<&'a str, String> {
    get_arg(args, key).ok_or_else(|| format!("{op} requires `{key}`"))
}

#[inline(never)]
fn bad_enum(op: &str, val: &str, expected: &str) -> String {
    format!("unknown {op} `{val}` (expected {expected})")
}

#[inline(never)]
fn parse_fractal(
    args: &HashMap<String, String>,
    freq: f32,
    oct: u32,
    lac: f32,
    gain: f32,
    seed: u32,
    tileable: bool,
) -> FractalParams {
    FractalParams {
        freq: get_f32(args, "freq", freq),
        octaves: get_u32(args, "oct", oct),
        lacunarity: get_f32(args, "lac", lac),
        gain: get_f32(args, "gain", gain),
        seed,
        tileable,
    }
}

#[inline(never)]
fn parse_stratovolcano(args: &HashMap<String, String>, seed: u32) -> StratovolcanoConfig {
    let d = StratovolcanoConfig::default();
    StratovolcanoConfig {
        x: get_opt_f32(args, "x").or_else(|| get_opt_f32(args, "cx")).unwrap_or(d.x),
        y: get_opt_f32(args, "y").or_else(|| get_opt_f32(args, "cy")).unwrap_or(d.y),
        radius_m: get_f32(args, "radius", d.radius_m),
        height_m: get_f32(args, "height", d.height_m),
        caldera_ratio: get_opt_f32(args, "caldera_ratio")
            .or_else(|| get_opt_f32(args, "crater"))
            .unwrap_or(d.caldera_ratio),
        caldera_depth_m: get_opt_f32(args, "caldera_depth")
            .or_else(|| get_opt_f32(args, "depth"))
            .unwrap_or(d.caldera_depth_m),
        breach_angle_deg: get_opt_f32(args, "breach_angle"),
        gullies: get_usize(args, "gullies", d.gullies),
        seed,
    }
}

#[inline(never)]
fn build_dem_cfg(args: &HashMap<String, String>, format: DemFormat, big_endian: bool) -> DemImportConfig {
    DemImportConfig {
        format,
        min_elevation_m: get_opt_f32(args, "min_h").or_else(|| get_opt_f32(args, "min")),
        max_elevation_m: get_opt_f32(args, "max_h").or_else(|| get_opt_f32(args, "max")),
        z_scale: get_f32(args, "scale", 1.0),
        z_offset_m: get_f32(args, "offset", 0.0),
        src_width: get_opt_usize(args, "width").or_else(|| get_opt_usize(args, "src_w")),
        src_height: get_opt_usize(args, "height").or_else(|| get_opt_usize(args, "src_h")),
        big_endian,
        blend: get_blend(args, BlendMode::Replace),
    }
}

#[inline(never)]
fn get_opt_f32(args: &HashMap<String, String>, key: &str) -> Option<f32> {
    get_arg(args, key).and_then(|s| s.trim_end_matches(['m', 'd', 'e', 'g']).parse::<f32>().ok())
}

#[inline(never)]
fn get_opt_usize(args: &HashMap<String, String>, key: &str) -> Option<usize> {
    get_arg(args, key).and_then(|s| s.parse::<usize>().ok())
}

#[inline(never)]
fn parse_point_list(spec: &str, min_pts: usize, op: &str) -> Result<Vec<[f32; 2]>, String> {
    let trimmed = spec.trim();
    let mut pts = Vec::new();
    if trimmed.starts_with('[') {
        let val = crate::json::parse_json(trimmed)
            .map_err(|e| format!("invalid {op} JSON points: {e}"))?;
        let arr = val
            .as_array()
            .ok_or_else(|| format!("{op} `points` must be a JSON array of [x,y] pairs"))?;
        for item in arr {
            let pair = item
                .as_array()
                .ok_or_else(|| format!("each {op} point must be a [x,y] array"))?;
            if pair.len() < 2 {
                return Err(format!("each {op} point must contain at least 2 coordinates"));
            }
            let x = pair[0]
                .as_f64()
                .ok_or_else(|| format!("{op} point x must be numeric"))? as f32;
            let y = pair[1]
                .as_f64()
                .ok_or_else(|| format!("{op} point y must be numeric"))? as f32;
            pts.push([x, y]);
        }
    } else {
        for pair in trimmed.split(';') {
            let p = pair.trim();
            if p.is_empty() {
                continue;
            }
            let (us, vs) = p
                .split_once(',')
                .ok_or_else(|| format!("invalid {op} point `{p}` (expected x,y)"))?;
            let u = us
                .trim()
                .parse::<f32>()
                .map_err(|e| format!("invalid {op} x `{us}`: {e}"))?;
            let v = vs
                .trim()
                .parse::<f32>()
                .map_err(|e| format!("invalid {op} y `{vs}`: {e}"))?;
            pts.push([u, v]);
        }
    }
    if pts.len() < min_pts {
        return Err(format!("{op} requires at least {min_pts} point(s)"));
    }
    Ok(pts)
}

#[inline(never)]
fn arg_out(args: &HashMap<String, String>, default: &str) -> String {
    get_arg(args, "out").unwrap_or(default).to_string()
}

#[inline(never)]
fn get_f32(args: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    get_opt_f32(args, key).unwrap_or(default)
}

#[inline(never)]
fn get_u32(args: &HashMap<String, String>, key: &str, default: u32) -> u32 {
    get_arg(args, key)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default)
}

#[inline(never)]
fn get_usize(args: &HashMap<String, String>, key: &str, default: usize) -> usize {
    get_opt_usize(args, key).unwrap_or(default)
}

#[inline(never)]
fn get_bool(args: &HashMap<String, String>, key: &str, default: bool) -> bool {
    get_arg(args, key)
        .map(|s| {
            s.eq_ignore_ascii_case("true")
                || s == "1"
                || s.eq_ignore_ascii_case("yes")
                || s.eq_ignore_ascii_case("on")
        })
        .unwrap_or(default)
}

#[inline(never)]
fn get_blend(args: &HashMap<String, String>, default: BlendMode) -> BlendMode {
    match get_arg(args, "mode") {
        Some(s) if s.eq_ignore_ascii_case("replace") => BlendMode::Replace,
        Some(s) if s.eq_ignore_ascii_case("add") => BlendMode::Add,
        Some(s) if s.eq_ignore_ascii_case("mul") || s.eq_ignore_ascii_case("multiply") => {
            BlendMode::Multiply
        }
        Some(s) if s.eq_ignore_ascii_case("max") => BlendMode::Max,
        _ => default,
    }
}

/// Executes a parsed `Pipeline` end-to-end (tectonics -> GPU/CPU erosion -> hydrology -> biomes -> scatter).
pub fn execute_pipeline(
    pipeline: &Pipeline,
    backend_pref: ComputeBackend,
    res_override: Option<usize>,
) -> Result<TerrainPackage, String> {
    let total_t0 = StageTimer::now();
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
    let mut scatter_mask_spec: Option<String> = None;
    let mut masks = MaskRegister::new();
    let mut pcg_points: Vec<PcgPointInstance> = Vec::new();
    let mut volumetric_features: Vec<VolumetricFeature> = Vec::new();
    let mut roads: Vec<RoutedRoad> = Vec::new();
    let mut graded_pads: Vec<GradePadResult> = Vec::new();
    let mut corridors: Vec<CorridorResult> = Vec::new();
    let mut flood: Option<FloodField> = None;
    let mut twi: Option<TwiField> = None;
    let mut insolation: Option<InsolationField> = None;
    let mut wind_exposure: Option<WindExposureField> = None;
    let mut tpi: Option<TpiField> = None;
    let mut wildfire: Option<WildfireField> = None;
    let mut rusle: Option<RusleField> = None;
    let mut svf: Option<SvfField> = None;
    let mut openness: Option<OpennessField> = None;
    let mut curvature_zt: Option<CurvatureZtField> = None;
    let mut multi_viewshed: Option<MultiViewshedField> = None;
    let mut stream_distance: Option<StreamDistanceField> = None;
    let mut hillshade: Option<HillshadeField> = None;
    let mut suitability: Option<SuitabilityField> = None;
    let mut avalanche: Option<AvalancheField> = None;
    let mut spi: Option<SpiField> = None;
    let mut vrm: Option<VrmField> = None;
    let mut aspect: Option<AspectField> = None;
    let mut alpine_zones: Option<AlpineZonesField> = None;
    let mut prominence: Option<ProminenceField> = None;
    let mut traversability: Option<TraversabilityField> = None;
    let mut lava_flows: Vec<LavaFlowResult> = Vec::new();
    let mut used_gpu = false;
    let mut stage_timings_ms = Vec::new();

    let resolve_mask = |reg: &MaskRegister, spec: &str| -> Result<Vec<f32>, String> {
        let (invert, name) = match spec.strip_prefix('!') {
            Some(n) => (true, n),
            None => (false, spec),
        };
        let mf = reg
            .get(name)
            .ok_or_else(|| format!("unknown mask `{name}` (define it with mask_* first)"))?;
        if invert {
            Ok(mf.values.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect())
        } else {
            Ok(mf.values.clone())
        }
    };

    struct FieldSnapshot {
        bedrock: Vec<f32>,
        sediment: Vec<f32>,
        wear: Vec<f32>,
        deposition: Vec<f32>,
        glacial: Vec<f32>,
    }
    let take_snapshot = |hf: &HeightField| FieldSnapshot {
        bedrock: hf.bedrock.clone(),
        sediment: hf.sediment.clone(),
        wear: hf.wear.clone(),
        deposition: hf.deposition.clone(),
        glacial: hf.glacial.clone(),
    };
    let blend_snapshot = |hf: &mut HeightField, snap: FieldSnapshot, w_mask: &[f32]| {
        for (i, &mv) in w_mask.iter().enumerate().take(hf.len()) {
            let m = mv.clamp(0.0, 1.0);
            hf.bedrock[i] = snap.bedrock[i] + (hf.bedrock[i] - snap.bedrock[i]) * m;
            hf.sediment[i] = (snap.sediment[i] + (hf.sediment[i] - snap.sediment[i]) * m).max(0.0);
            hf.wear[i] = (snap.wear[i] + (hf.wear[i] - snap.wear[i]) * m).max(0.0);
            hf.deposition[i] =
                (snap.deposition[i] + (hf.deposition[i] - snap.deposition[i]) * m).max(0.0);
            hf.glacial[i] = (snap.glacial[i] + (hf.glacial[i] - snap.glacial[i]) * m).max(0.0);
        }
    };

    let mut pending_gpu_ops: Vec<GpuErosionOp> = Vec::new();
    let flush_gpu_ops = |hf: &mut HeightField,
                         pending: &mut Vec<GpuErosionOp>,
                         used_gpu: &mut bool,
                         timings: &mut Vec<(String, f64)>| {
        if pending.is_empty() {
            return;
        }
        let tf = StageTimer::now();
        let count = pending.len();
        let g = erode_fused_sequence(hf, pending, backend_pref);
        *used_gpu |= g;
        timings.push((format!("gpu_fused({count}ops)"), tf.elapsed_ms()));
        pending.clear();
    };

    for (stage_idx, st) in pipeline.stages.iter().enumerate() {
        let stage_seed = get_u32(
            &st.args,
            "seed",
            base_seed.wrapping_add((stage_idx as u32).wrapping_mul(131)),
        );
        let stage_mask_spec = st.args.get("mask").cloned();

        // Coalesce consecutive unmasked GPU-accelerable erosion ops into a single zero-roundtrip VRAM session
        let parsed_gpu_op = match st.op.as_str() {
            "erode_sw" => Some(GpuErosionOp::ShallowWater(ShallowWaterConfig {
                iterations: get_u32(&st.args, "iters", 220),
                dt: get_f32(&st.args, "dt", 0.035),
                rain_rate: get_f32(&st.args, "rain", 0.018),
                evaporation: get_f32(&st.args, "evap", 0.016),
                capacity: get_f32(&st.args, "kc", 4.2),
                erosion_rate: get_f32(&st.args, "ks", 0.36),
                deposition_rate: get_f32(&st.args, "kd", 0.30),
                ..ShallowWaterConfig::default()
            })),
            "erode_drop" => Some(GpuErosionOp::Droplets(DropletConfig {
                droplets: get_u32(&st.args, "count", 200_000),
                max_lifetime: get_u32(&st.args, "life", 72),
                radius: get_usize(&st.args, "radius", 3),
                inertia: get_f32(&st.args, "inertia", 0.28),
                capacity: get_f32(&st.args, "cap", 6.8),
                erode_speed: get_f32(&st.args, "erode", 0.28),
                deposit_speed: get_f32(&st.args, "deposit", 0.28),
                seed: stage_seed as u64,
                ..DropletConfig::default()
            })),
            "thermal" => Some(GpuErosionOp::Thermal(ThermalConfig {
                iterations: get_u32(&st.args, "iters", 75),
                talus_angle_deg: get_f32(&st.args, "talus", 33.0),
                bedrock_angle_deg: get_f32(&st.args, "rock", 52.0),
                rate: get_f32(&st.args, "rate", 0.35),
            })),
            "erode_glacial" => Some(GpuErosionOp::Glacial(GlacialConfig {
                snowline_m: get_f32(&st.args, "snowline", 1600.0),
                strength: get_f32(&st.args, "strength", 0.8),
                iterations: get_u32(&st.args, "iters", 25),
            })),
            "erode_coastal" => Some(GpuErosionOp::Coastal(CoastalConfig {
                wave_band_m: get_f32(&st.args, "band", 32.0),
                strength: get_f32(&st.args, "strength", 0.7),
                iterations: get_u32(&st.args, "iters", 20),
            })),
            "erode_wind" => Some(GpuErosionOp::Wind(WindConfig {
                iterations: get_u32(&st.args, "iters", 30),
                azimuth_deg: get_f32(&st.args, "azimuth", 315.0),
                strength: get_f32(&st.args, "strength", 0.38),
                carry_cells: get_f32(&st.args, "carry", 1.6),
            })),
            _ => None,
        };

        if let Some(gpu_op) = parsed_gpu_op {
            if let Some(ref mspec) = stage_mask_spec {
                flush_gpu_ops(&mut hf, &mut pending_gpu_ops, &mut used_gpu, &mut stage_timings_ms);
                let mask_vals = resolve_mask(&masks, mspec)?;
                let snap = take_snapshot(&hf);
                let tm = StageTimer::now();
                let g = erode_fused_sequence(&mut hf, &[gpu_op], backend_pref);
                used_gpu |= g;
                blend_snapshot(&mut hf, snap, &mask_vals);
                stage_timings_ms.push((format!("{}[masked]", st.op), tm.elapsed_ms()));
            } else {
                pending_gpu_ops.push(gpu_op);
            }
            continue;
        } else {
            flush_gpu_ops(&mut hf, &mut pending_gpu_ops, &mut used_gpu, &mut stage_timings_ms);
        }

        let op_uses_stage_mask = matches!(
            st.op.as_str(),
            "import_dem"
                | "import_geojson"
                | "ridged"
                | "swiss"
                | "fbm"
                | "warp"
                | "tectonic"
                | "strata"
                | "mesa_strata"
                | "volcano"
                | "stratovolcano"
                | "impact_crater"
                | "canyon"
                | "canyon_river"
                | "glacial_valley"
                | "fjord"
                | "island"
                | "highland"
                | "karst_dissolve"
                | "badlands"
                | "fault_scarp"
                | "contour_terraces"
                | "alluvial_fan"
                | "braided_river"
                | "fjord_carve"
                | "coastal_erosion"
                | "glacial_carve"
                | "river_meander"
                | "river_delta"
                | "sand_dunes"
                | "loch"
                | "normalize"
                | "flatten_spline"
                | "stamp_plateau"
                | "auto_road"
        );
        let active_mask = if op_uses_stage_mask {
            match stage_mask_spec.as_deref() {
                Some(mspec) => Some((take_snapshot(&hf), resolve_mask(&masks, mspec)?)),
                None => None,
            }
        } else {
            None
        };

        let t0 = StageTimer::now();
        match st.op.as_str() {
            "world" => {}
            "mask_height" => {
                let out_name = arg_out(&st.args, "height");
                let lo = get_f32(&st.args, "min", 0.0);
                let hi = get_f32(&st.args, "max", hf.scale.max_elevation_m);
                let falloff = get_f32(&st.args, "falloff", 100.0);
                masks.insert(out_name, mask_height(&hf, lo, hi, falloff));
            }
            "mask_slope" => {
                let out_name = arg_out(&st.args, "slope");
                let lo = get_opt_f32(&st.args, "min_deg")
                    .or_else(|| get_opt_f32(&st.args, "min"))
                    .unwrap_or(20.0);
                let hi = get_opt_f32(&st.args, "max_deg")
                    .or_else(|| get_opt_f32(&st.args, "max"))
                    .unwrap_or(90.0);
                let falloff = get_f32(&st.args, "falloff", 6.0);
                masks.insert(out_name, mask_slope(&hf, lo, hi, falloff));
            }
            "mask_curvature" => {
                let out_name = arg_out(&st.args, "curvature");
                if let Some(ks) = get_arg(&st.args, "kind") {
                    let kind = CurvatureKind::from_str_name(ks)
                        .ok_or_else(|| bad_enum("mask_curvature kind", ks, "profile|plan|mean|gaussian"))?;
                    let (m, cfield) = mask_curvature_zt(
                        &hf,
                        CurvatureZtConfig {
                            kind,
                            gain: get_f32(&st.args, "gain", 1.0),
                        },
                    );
                    masks.insert(out_name, m);
                    curvature_zt = Some(cfield);
                } else {
                    let mode = get_arg(&st.args, "mode")
                        .and_then(CurvatureMode::from_str_name)
                        .unwrap_or(CurvatureMode::Convex);
                    masks.insert(out_name, mask_curvature(&hf, mode, get_f32(&st.args, "strength", 1.5)));
                }
            }
            "mask_curvature_zt" => {
                let out_name = arg_out(&st.args, "curv_mask");
                let d = CurvatureZtConfig::default();
                let kind = match get_arg(&st.args, "kind") {
                    None => d.kind,
                    Some(ks) => CurvatureKind::from_str_name(ks)
                        .ok_or_else(|| bad_enum("mask_curvature_zt kind", ks, "profile|plan|mean|gaussian"))?,
                };
                let (m, cfield) = mask_curvature_zt(
                    &hf,
                    CurvatureZtConfig {
                        kind,
                        gain: get_f32(&st.args, "gain", d.gain),
                    },
                );
                masks.insert(out_name, m);
                curvature_zt = Some(cfield);
            }
            "mask_flow" => {
                let out_name = arg_out(&st.args, "flow");
                let threshold = get_f32(&st.args, "threshold", 80.0);
                let falloff = get_f32(&st.args, "falloff", threshold * 0.5);
                masks.insert(out_name, mask_flow(&hf, threshold, falloff));
            }
            "mask_cavity" => {
                let out_name = arg_out(&st.args, "cavity");
                let radius = get_usize(&st.args, "radius", 5);
                let strength = get_f32(&st.args, "strength", 1.2);
                masks.insert(out_name, mask_cavity(&hf, radius, strength));
            }
            "mask_insolation" => {
                let out_name = arg_out(&st.args, "insolation");
                let lat = get_opt_f32(&st.args, "lat")
                    .or_else(|| get_opt_f32(&st.args, "latitude"))
                    .unwrap_or(45.0);
                let decl = if let Some(d) = get_opt_f32(&st.args, "declination") {
                    d
                } else if let Some(season_s) = get_arg(&st.args, "season") {
                    SolarSeason::from_str_name(season_s)
                        .ok_or_else(|| bad_enum("mask_insolation season", season_s, "summer|equinox|winter"))?
                        .declination_deg()
                } else {
                    0.0
                };
                let samples = get_usize(&st.args, "samples", 13).clamp(3, 49);
                let cfg = InsolationConfig {
                    latitude_deg: lat,
                    declination_deg: decl,
                    samples,
                };
                let (m, ifield) = mask_insolation_with_config(&hf, cfg);
                masks.insert(out_name, m);
                insolation = Some(ifield);
            }
            "mask_watershed" => {
                let out_name = arg_out(&st.args, "basins");
                let top_k = get_usize(&st.args, "top", 8).clamp(1, 64);
                masks.insert(out_name, mask_watershed(&hf, top_k));
            }
            "mask_snow_drift" => {
                let out_name = arg_out(&st.args, "snow_depth");
                let d = SnowDriftConfig::default();
                let cfg = SnowDriftConfig {
                    snowline_m: get_f32(&st.args, "snowline", d.snowline_m),
                    max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                    wind_azimuth_deg: get_f32(&st.args, "azimuth", d.wind_azimuth_deg),
                    iterations: get_u32(&st.args, "iters", d.iterations),
                    drift_strength: get_f32(&st.args, "drift", d.drift_strength),
                };
                masks.insert(out_name, mask_snow_drift(&hf, cfg));
            }
            "mask_viewshed" => {
                let out_name = arg_out(&st.args, "viewshed");
                let d = ViewshedConfig::default();
                let cfg = ViewshedConfig {
                    observer_uv: [
                        get_f32(&st.args, "x", d.observer_uv[0]),
                        get_f32(&st.args, "y", d.observer_uv[1]),
                    ],
                    observer_height_m: get_f32(&st.args, "height", d.observer_height_m),
                    target_height_m: get_f32(&st.args, "target_h", d.target_height_m),
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                };
                masks.insert(out_name, mask_viewshed(&hf, cfg));
            }
            "mask_viewshed_multi" => {
                let out_name = arg_out(&st.args, "cov_mask");
                let d = MultiViewshedConfig::default();
                let observers_uv = match get_arg(&st.args, "points") {
                    Some(ps) => parse_point_list(ps, 1, "mask_viewshed_multi")?,
                    None => d.observers_uv,
                };
                let mode = match get_arg(&st.args, "mode") {
                    None => d.mode,
                    Some(ms) => MultiViewshedMode::from_str_name(ms)
                        .ok_or_else(|| bad_enum("mask_viewshed_multi mode", ms, "union|count"))?,
                };
                let target_height_m = get_opt_f32(&st.args, "target_height")
                    .or_else(|| get_opt_f32(&st.args, "target_h"))
                    .unwrap_or(d.target_height_m);
                let cfg = MultiViewshedConfig {
                    observers_uv,
                    observer_height_m: get_f32(&st.args, "height", d.observer_height_m),
                    target_height_m,
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                    mode,
                };
                let (m, mv_field) = mask_viewshed_multi(&hf, &cfg)?;
                masks.insert(out_name, m);
                multi_viewshed = Some(mv_field);
            }
            "mask_landslide" => {
                let out_name = arg_out(&st.args, "hazard");
                let d = LandslideConfig::default();
                let cfg = LandslideConfig {
                    cohesion_kpa: get_f32(&st.args, "cohesion", d.cohesion_kpa),
                    friction_deg: get_f32(&st.args, "friction_deg", d.friction_deg),
                    wetness: get_f32(&st.args, "wetness", d.wetness),
                    soil_unit_weight: get_f32(&st.args, "soil_weight", d.soil_unit_weight),
                    min_depth_m: get_f32(&st.args, "min_depth", d.min_depth_m),
                };
                masks.insert(out_name, mask_landslide(&hf, cfg));
            }
            "mask_landform" => {
                let out_name = arg_out(&st.args, "landform");
                let class_spec = get_arg(&st.args, "class").unwrap_or("ridge");
                let d = GeomorphonConfig::default();
                let cfg = GeomorphonConfig {
                    lookup_m: get_f32(&st.args, "radius", get_f32(&st.args, "lookup", d.lookup_m)),
                    flatness_deg: get_f32(&st.args, "flatness", d.flatness_deg),
                };
                masks.insert(out_name, mask_landform(&hf, class_spec, cfg)?);
            }
            "mask_flood" | "flood_sim" => {
                let out_name = arg_out(&st.args, "flood_mask");
                let mode_str = get_arg(&st.args, "mode").unwrap_or("lake");
                let mode = FloodMode::from_str_name(mode_str)
                    .ok_or_else(|| bad_enum("mask_flood mode", mode_str, "surge|lake|pluvial"))?;
                let cfg = FloodConfig {
                    mode,
                    level_m: get_f32(&st.args, "level", hf.scale.sea_level_m + 20.0),
                    max_depth_m: get_opt_f32(&st.args, "max_depth"),
                };
                let (m, ffield) = mask_flood(&hf, cfg);
                masks.insert(out_name, m);
                flood = Some(ffield);
            }
            "mask_twi" => {
                let out_name = arg_out(&st.args, "twi_mask");
                let d = TwiConfig::default();
                let cfg = TwiConfig {
                    min_slope: get_f32(&st.args, "min_slope", d.min_slope),
                    min_twi: get_opt_f32(&st.args, "min_twi"),
                    max_twi: get_opt_f32(&st.args, "max_twi"),
                    wetland_threshold: get_f32(&st.args, "wetland", d.wetland_threshold),
                };
                let (m, tfield) = mask_twi(&hf, cfg);
                masks.insert(out_name, m);
                twi = Some(tfield);
            }
            "mask_wind_exposure" => {
                let out_name = arg_out(&st.args, "wind_mask");
                let d = WindExposureConfig::default();
                let cfg = WindExposureConfig {
                    azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                    sector_deg: get_f32(&st.args, "sector", d.sector_deg),
                    max_dist_m: get_f32(&st.args, "max_dist", d.max_dist_m),
                };
                let (m, wfield) = mask_wind_exposure(&hf, cfg);
                masks.insert(out_name, m);
                wind_exposure = Some(wfield);
            }
            "mask_tpi" => {
                let out_name = arg_out(&st.args, "tpi_mask");
                let d = TpiConfig::default();
                let mode = match get_arg(&st.args, "mode") {
                    None => d.mode,
                    Some(ms) => TpiMode::from_str_name(ms)
                        .ok_or_else(|| bad_enum("mask_tpi mode", ms, "both|ridge|valley"))?,
                };
                let cfg = TpiConfig {
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                    inner_radius_m: get_f32(&st.args, "inner_radius", d.inner_radius_m),
                    mode,
                };
                let (m, tfield) = mask_tpi(&hf, cfg);
                masks.insert(out_name, m);
                tpi = Some(tfield);
            }
            "mask_wildfire" => {
                let out_name = arg_out(&st.args, "fire_mask");
                let d = WildfireConfig::default();
                let cfg = WildfireConfig {
                    azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                    wind_speed_ms: get_f32(&st.args, "wind_speed", d.wind_speed_ms),
                    dryness: get_f32(&st.args, "dryness", d.dryness),
                };
                let (m, wfield) = mask_wildfire(&hf, cfg);
                masks.insert(out_name, m);
                wildfire = Some(wfield);
            }
            "mask_soil_erosion" => {
                let out_name = arg_out(&st.args, "rusle_mask");
                let d = RusleConfig::default();
                let cfg = RusleConfig {
                    r_factor: get_f32(&st.args, "r", d.r_factor),
                    k_factor: get_f32(&st.args, "k", d.k_factor),
                    c_factor: get_f32(&st.args, "c", d.c_factor),
                    p_factor: get_f32(&st.args, "p", d.p_factor),
                    severe_threshold: get_f32(&st.args, "severe", d.severe_threshold),
                };
                let (m, rfield) = mask_soil_erosion(&hf, cfg);
                masks.insert(out_name, m);
                rusle = Some(rfield);
            }
            "mask_svf" => {
                let out_name = arg_out(&st.args, "svf_mask");
                let d = SvfConfig::default();
                let cfg = SvfConfig {
                    azimuths: get_usize(&st.args, "azimuths", d.azimuths),
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                    enclosed_threshold: get_f32(&st.args, "enclosed", d.enclosed_threshold),
                };
                let (m, sfield) = mask_svf(&hf, cfg);
                masks.insert(out_name, m);
                svf = Some(sfield);
            }
            "mask_openness" => {
                let out_name = arg_out(&st.args, "openness_mask");
                let d = OpennessConfig::default();
                let mode = match get_arg(&st.args, "mode") {
                    None => d.mode,
                    Some(ms) => OpennessMode::from_str_name(ms)
                        .ok_or_else(|| bad_enum("mask_openness mode", ms, "positive|negative|diff"))?,
                };
                let cfg = OpennessConfig {
                    mode,
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                    azimuths: get_usize(&st.args, "azimuths", d.azimuths),
                };
                let (m, ofield) = mask_openness(&hf, cfg);
                masks.insert(out_name, m);
                openness = Some(ofield);
            }
            "mask_distance_to_stream" => {
                let out_name = arg_out(&st.args, "riparian_mask");
                let d = StreamDistanceConfig::default();
                let cfg = StreamDistanceConfig {
                    flow_threshold: get_f32(&st.args, "flow_threshold", d.flow_threshold),
                    water_level_m: get_opt_f32(&st.args, "water_level"),
                    max_dist_m: get_f32(&st.args, "max_dist", d.max_dist_m),
                    invert: get_bool(&st.args, "invert", d.invert),
                };
                let (m, sfield) = mask_distance_to_stream(&hf, cfg);
                masks.insert(out_name, m);
                stream_distance = Some(sfield);
            }
            "mask_hillshade" => {
                let out_name = arg_out(&st.args, "shade_mask");
                let d = HillshadeConfig::default();
                let mode = match get_arg(&st.args, "mode") {
                    None => d.mode,
                    Some(ms) => HillshadeMode::from_str_name(ms)
                        .ok_or_else(|| bad_enum("mask_hillshade mode", ms, "multi|single"))?,
                };
                let cfg = HillshadeConfig {
                    mode,
                    azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                    altitude_deg: get_f32(&st.args, "altitude", d.altitude_deg),
                    z_factor: get_f32(&st.args, "z_factor", d.z_factor),
                };
                let (m, hfield) = mask_hillshade(&hf, cfg);
                masks.insert(out_name, m);
                hillshade = Some(hfield);
            }
            "mask_suitability" => {
                let out_name = arg_out(&st.args, "site_mask");
                let w_spec = req_arg(&st.args, "weights", "mask_suitability")?;
                let mut weights = Vec::new();
                for entry in w_spec.split([',', ';']) {
                    let e = entry.trim();
                    if e.is_empty() {
                        continue;
                    }
                    let (mname, wval) = e.split_once(':').ok_or_else(|| {
                        bad_enum("mask_suitability weight", e, "name:weight")
                    })?;
                    let wf = wval.trim().parse::<f32>().map_err(|_| {
                        bad_enum("mask_suitability weight", wval, "finite number")
                    })?;
                    weights.push((mname.trim().to_string(), wf));
                }
                let exclude: Vec<String> = get_arg(&st.args, "exclude")
                    .map(|ex| {
                        ex.split([',', ';', '|'])
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                let d = SuitabilityConfig::default();
                let cfg = SuitabilityConfig {
                    weights,
                    max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                    exclude,
                    exclude_thresh: get_f32(&st.args, "exclude_thresh", d.exclude_thresh),
                    suitable_threshold: get_f32(&st.args, "threshold", d.suitable_threshold),
                    top_k: get_usize(&st.args, "top_k", d.top_k),
                    min_sep_m: get_f32(&st.args, "min_sep", d.min_sep_m),
                };
                let (m, sfield) = mask_suitability(&hf, &masks, &cfg)?;
                masks.insert(out_name, m);
                suitability = Some(sfield);
            }
            "mask_avalanche" => {
                let out_name = arg_out(&st.args, "avalanche_mask");
                let d = AvalancheConfig::default();
                let cfg = AvalancheConfig {
                    snowline_m: get_f32(&st.args, "snowline", d.snowline_m),
                    min_slope_deg: get_f32(&st.args, "min_slope", d.min_slope_deg),
                    max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                    peak_slope_deg: get_f32(&st.args, "peak_slope", d.peak_slope_deg),
                    alpha_deg: get_f32(&st.args, "alpha", d.alpha_deg),
                };
                let (m, afield) = mask_avalanche(&hf, cfg);
                masks.insert(out_name, m);
                avalanche = Some(afield);
            }
            "mask_spi" => {
                let out_name = arg_out(&st.args, "spi_mask");
                let d = SpiConfig::default();
                let cfg = SpiConfig {
                    min_log_spi: get_opt_f32(&st.args, "min_spi"),
                    max_log_spi: get_opt_f32(&st.args, "max_spi"),
                    high_threshold: get_f32(&st.args, "high_thresh", d.high_threshold),
                };
                let (m, sfield) = mask_spi(&hf, cfg);
                masks.insert(out_name, m);
                spi = Some(sfield);
            }
            "mask_vrm" => {
                let out_name = arg_out(&st.args, "vrm_mask");
                let d = VrmConfig::default();
                let cfg = VrmConfig {
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                    rugged_threshold: get_f32(&st.args, "threshold", d.rugged_threshold),
                    gain: get_f32(&st.args, "gain", d.gain),
                };
                let (m, vfield) = mask_vrm(&hf, cfg);
                masks.insert(out_name, m);
                vrm = Some(vfield);
            }
            "mask_aspect" => {
                let out_name = arg_out(&st.args, "aspect_mask");
                let d = AspectConfig::default();
                let cfg = AspectConfig {
                    azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                    tolerance_deg: get_f32(&st.args, "tolerance", d.tolerance_deg),
                    min_slope_deg: get_f32(&st.args, "min_slope", d.min_slope_deg),
                };
                let (m, afield) = mask_aspect(&hf, cfg);
                masks.insert(out_name, m);
                aspect = Some(afield);
            }
            "mask_alpine_zones" => {
                let out_name = arg_out(&st.args, "zone_mask");
                let d = AlpineZonesConfig::default();
                let zone = match get_arg(&st.args, "zone") {
                    None => d.zone,
                    Some(s) => AlpineZone::from_str_name(s)
                        .ok_or_else(|| bad_enum("mask_alpine_zones zone", s, "all|lowland|montane|subalpine|alpine|nival"))?,
                };
                let cfg = AlpineZonesConfig {
                    treeline_m: get_f32(&st.args, "treeline", d.treeline_m),
                    snowline_m: get_f32(&st.args, "snowline", d.snowline_m),
                    aspect_shift_m: get_f32(&st.args, "aspect_shift", d.aspect_shift_m),
                    latitude_deg: get_f32(&st.args, "latitude", get_f32(&st.args, "lat", d.latitude_deg)),
                    zone,
                };
                let (m, zfield) = mask_alpine_zones(&hf, cfg);
                masks.insert(out_name, m);
                alpine_zones = Some(zfield);
            }
            "mask_prominence" => {
                let out_name = arg_out(&st.args, "peaks_mask");
                let d = ProminenceConfig::default();
                let cfg = ProminenceConfig {
                    min_prominence_m: get_f32(&st.args, "min_prominence", d.min_prominence_m),
                    top_k: get_usize(&st.args, "top_k", d.top_k),
                    marker_radius_m: get_f32(&st.args, "radius", d.marker_radius_m),
                };
                let (m, pfield) = mask_prominence(&hf, cfg);
                masks.insert(out_name, m);
                prominence = Some(pfield);
            }
            "mask_traversability" => {
                let out_name = arg_out(&st.args, "trav_mask");
                let d = TraversabilityConfig::default();
                let cfg = TraversabilityConfig {
                    max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                    vrm_weight: get_f32(&st.args, "vrm_weight", d.vrm_weight),
                    max_water_depth_m: get_f32(&st.args, "max_water", d.max_water_depth_m),
                    mud_weight: get_f32(&st.args, "mud_weight", d.mud_weight),
                };
                let (m, tfield) = mask_traversability(&hf, cfg);
                masks.insert(out_name, m);
                traversability = Some(tfield);
            }
            "mask_combine" => {
                let a_name = req_arg(&st.args, "a", "mask_combine")?;
                let op_str = req_arg(&st.args, "op", "mask_combine")?;
                let op = MaskCombineOp::from_str_name(op_str)
                    .ok_or_else(|| bad_enum("mask_combine op", op_str, "mul|add|sub|min|max|invert"))?;
                let out_name = arg_out(&st.args, a_name);
                let a_mask = masks
                    .get(a_name)
                    .ok_or_else(|| bad_enum("mask", a_name, "defined mask"))?;
                let b_mask = match get_arg(&st.args, "b") {
                    Some(bn) => Some(masks.get(bn).ok_or_else(|| bad_enum("mask", bn, "defined mask"))?),
                    None => None,
                };
                let combined = mask_combine(a_mask, b_mask, op)?;
                masks.insert(out_name, combined);
            }
            "mask_blur" => {
                let src_name = get_arg(&st.args, "src")
                    .or_else(|| get_arg(&st.args, "mask"))
                    .ok_or_else(|| "mask_blur requires `src=<mask>`".to_string())?;
                let out_name = arg_out(&st.args, src_name);
                let radius = get_usize(&st.args, "radius", 3);
                let src = masks
                    .get(src_name)
                    .ok_or_else(|| bad_enum("mask", src_name, "defined mask"))?;
                masks.insert(out_name, mask_blur(src, radius));
            }
            "apply_hardness" => {
                let mspec = req_arg(&st.args, "mask", "apply_hardness")?;
                let vals = resolve_mask(&masks, mspec)?;
                let mf = crate::mask::MaskField {
                    width: hf.width,
                    height: hf.height,
                    values: vals,
                };
                apply_hardness_mask(&mut hf, &mf, get_f32(&st.args, "min", 0.15), get_f32(&st.args, "max", 0.92));
            }
            "import_dem" | "load_dem" => {
                let path_str = req_arg(&st.args, "path", "import_dem")?;
                let format = match get_arg(&st.args, "format") {
                    Some(s) if s.eq_ignore_ascii_case("png") => DemFormat::Png,
                    Some(s) if s.eq_ignore_ascii_case("r16") || s.eq_ignore_ascii_case("raw") => DemFormat::Raw16,
                    Some(s) if s.eq_ignore_ascii_case("asc") || s.eq_ignore_ascii_case("ascii") || s.eq_ignore_ascii_case("esri") => DemFormat::EsriAscii,
                    Some(s) if s.eq_ignore_ascii_case("tif") || s.eq_ignore_ascii_case("tiff") || s.eq_ignore_ascii_case("geotiff") => DemFormat::GeoTiff,
                    _ => DemFormat::Auto,
                };
                let cfg = build_dem_cfg(&st.args, format, get_bool(&st.args, "be", false));
                import_dem_file(&mut hf, std::path::Path::new(path_str), &cfg)?;
            }
            "import_asc" => {
                let path_str = req_arg(&st.args, "path", "import_asc")?;
                let cfg = build_dem_cfg(&st.args, DemFormat::EsriAscii, false);
                let _ = import_esri_asc_file(&mut hf, std::path::Path::new(path_str), &cfg, get_bool(&st.args, "sync_scale", false))?;
            }
            "import_r16" => {
                let path_str = req_arg(&st.args, "path", "import_r16")?;
                let big_endian = match get_arg(&st.args, "endian") {
                    Some(s) if s.eq_ignore_ascii_case("be") || s.eq_ignore_ascii_case("big") => true,
                    Some(s) if s.eq_ignore_ascii_case("le") || s.eq_ignore_ascii_case("little") => false,
                    None => get_bool(&st.args, "be", false),
                    Some(other) => return Err(bad_enum("import_r16 endian", other, "le|be")),
                };
                let cfg = build_dem_cfg(&st.args, DemFormat::Raw16, big_endian);
                let _ = import_r16_file(&mut hf, std::path::Path::new(path_str), &cfg)?;
            }
            "import_png" => {
                let path_str = req_arg(&st.args, "path", "import_png")?;
                let cfg = build_dem_cfg(&st.args, DemFormat::Png, false);
                let _ = import_png_file(&mut hf, std::path::Path::new(path_str), &cfg)?;
            }
            "import_geotiff" => {
                let path_str = req_arg(&st.args, "path", "import_geotiff")?;
                let cfg = build_dem_cfg(&st.args, DemFormat::GeoTiff, false);
                let _ = import_geotiff_file(&mut hf, std::path::Path::new(path_str), &cfg, get_bool(&st.args, "sync_scale", false))?;
            }
            "import_geojson" => {
                let path_str = req_arg(&st.args, "path", "import_geojson")?;
                let mode = match get_arg(&st.args, "mode") {
                    None => GeoJsonMode::Road,
                    Some(s) if s.eq_ignore_ascii_case("road") || s.eq_ignore_ascii_case("path") || s.eq_ignore_ascii_case("spline") => GeoJsonMode::Road,
                    Some(s) if s.eq_ignore_ascii_case("river") || s.eq_ignore_ascii_case("stream") || s.eq_ignore_ascii_case("channel") => GeoJsonMode::River,
                    Some(s) if s.eq_ignore_ascii_case("plateau") || s.eq_ignore_ascii_case("pad") || s.eq_ignore_ascii_case("polygon") => GeoJsonMode::Plateau,
                    Some(other) => return Err(bad_enum("import_geojson mode", other, "road|river|plateau")),
                };
                let coord_space = match get_arg(&st.args, "coords") {
                    None => GeoCoordSpace::Auto,
                    Some(s) if s.eq_ignore_ascii_case("auto") => GeoCoordSpace::Auto,
                    Some(s) if s.eq_ignore_ascii_case("uv") || s.eq_ignore_ascii_case("norm") => GeoCoordSpace::Uv,
                    Some(s) if s.eq_ignore_ascii_case("metric") || s.eq_ignore_ascii_case("meters") => GeoCoordSpace::Metric,
                    Some(s) if s.eq_ignore_ascii_case("bbox") || s.eq_ignore_ascii_case("lonlat") || s.eq_ignore_ascii_case("geo") => GeoCoordSpace::BboxFit,
                    Some(other) => return Err(bad_enum("import_geojson coords", other, "auto|uv|metric|bbox")),
                };
                let defaults = GeoJsonImportConfig::default();
                let cfg = GeoJsonImportConfig {
                    mode,
                    coords: coord_space,
                    width_m: get_f32(&st.args, "width", defaults.width_m),
                    depth_m: get_f32(&st.args, "depth", defaults.depth_m),
                    falloff_m: get_f32(&st.args, "falloff", defaults.falloff_m),
                    elevation_m: get_opt_f32(&st.args, "elev"),
                    max_grade: get_f32(&st.args, "max_grade", defaults.max_grade),
                    cut_slope: get_f32(&st.args, "cut_slope", defaults.cut_slope),
                    fill_slope: get_f32(&st.args, "fill_slope", defaults.fill_slope),
                };
                import_geojson_file(&mut hf, std::path::Path::new(path_str), &cfg)?;
            }
            "ridged" => {
                let p = parse_fractal(&st.args, 1.8, 7, 2.12, 0.52, stage_seed, hf.scale.tileable);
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
                let p = parse_fractal(&st.args, 2.4, 6, 2.1, 0.5, stage_seed, hf.scale.tileable);
                apply_swiss(
                    &mut hf,
                    p,
                    get_f32(&st.args, "warp", 0.22),
                    get_f32(&st.args, "amp", 650.0),
                    get_blend(&st.args, BlendMode::Add),
                );
            }
            "fbm" => {
                let p = parse_fractal(&st.args, 1.6, 5, 2.05, 0.5, stage_seed, hf.scale.tileable);
                apply_fbm(
                    &mut hf,
                    p,
                    get_f32(&st.args, "amp", 600.0),
                    get_blend(&st.args, BlendMode::Add),
                );
            }
            "warp" => {
                let p = parse_fractal(&st.args, 1.5, 3, 2.05, 0.5, stage_seed, hf.scale.tileable);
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
                let use_strato = ["caldera_ratio", "caldera_depth", "breach_angle", "gullies", "x", "y"]
                    .iter()
                    .any(|k| get_arg(&st.args, k).is_some())
                    || get_opt_f32(&st.args, "radius").is_some_and(|r| r > 1.0);
                if use_strato {
                    apply_stratovolcano(&mut hf, parse_stratovolcano(&st.args, stage_seed));
                } else {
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
            }
            "stratovolcano" => {
                apply_stratovolcano(&mut hf, parse_stratovolcano(&st.args, stage_seed));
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
            "karst_dissolve" => {
                let d = KarstConfig::default();
                apply_karst_dissolve(
                    &mut hf,
                    KarstConfig {
                        count: get_usize(&st.args, "count", d.count),
                        radius_m: get_f32(&st.args, "radius", d.radius_m),
                        depth_m: get_f32(&st.args, "depth", d.depth_m),
                        steepness: get_f32(&st.args, "steepness", d.steepness),
                        fissures: get_f32(&st.args, "fissures", d.fissures),
                        seed: stage_seed,
                    },
                );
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
            "flatten_spline" => {
                let pts_spec = st
                    .args
                    .get("points")
                    .ok_or_else(|| "flatten_spline requires `points=u0,v0;u1,v1;...`".to_string())?;
                let points = parse_point_list(pts_spec, 2, "flatten_spline")?;
                let cfg = SplineFlattenConfig {
                    points,
                    width_m: get_f32(&st.args, "width", 28.0),
                    falloff_m: get_f32(&st.args, "falloff", 75.0),
                    elevation_m: get_opt_f32(&st.args, "elev"),
                    max_grade: get_f32(&st.args, "max_grade", 0.14),
                    cut_slope: get_f32(&st.args, "cut_slope", 0.85),
                    fill_slope: get_f32(&st.args, "fill_slope", 0.55),
                };
                apply_flatten_spline(&mut hf, &cfg)?;
            }
            "grade_pad" => {
                let shape = if let (Some(w_m), Some(l_m)) = (
                    get_opt_f32(&st.args, "width"),
                    get_opt_f32(&st.args, "length"),
                ) {
                    PadShape::Rect {
                        width_m: w_m,
                        length_m: l_m,
                        angle_deg: get_f32(&st.args, "angle", 0.0),
                    }
                } else {
                    PadShape::Circle {
                        radius_m: get_f32(&st.args, "radius", 150.0),
                    }
                };
                let elevation = match st.args.get("elev").map(|s| s.trim()) {
                    None => PadElevation::Balanced,
                    Some(s) if s.eq_ignore_ascii_case("balanced") || s.eq_ignore_ascii_case("auto") => {
                        PadElevation::Balanced
                    }
                    Some(s) => {
                        let z = s.parse::<f32>().map_err(|_| {
                            format!("invalid grade_pad `elev` `{s}` (expected `balanced` or finite meters)")
                        })?;
                        PadElevation::Fixed(z)
                    }
                };
                let d = GradePadConfig::default();
                let cfg = GradePadConfig {
                    x: get_opt_f32(&st.args, "x")
                        .or_else(|| get_opt_f32(&st.args, "cx"))
                        .unwrap_or(d.x),
                    y: get_opt_f32(&st.args, "y")
                        .or_else(|| get_opt_f32(&st.args, "cy"))
                        .unwrap_or(d.y),
                    shape,
                    elevation,
                    cut_slope_hv: get_f32(&st.args, "cut_slope", d.cut_slope_hv),
                    fill_slope_hv: get_f32(&st.args, "fill_slope", d.fill_slope_hv),
                    blend_m: get_f32(&st.args, "blend", d.blend_m),
                };
                let res = apply_grade_pad(&mut hf, &cfg)?;
                graded_pads.push(res);
            }
            "carve_corridor" => {
                let d = CorridorConfig::default();
                let width_m = get_f32(&st.args, "width", d.width_m);
                let depth_m = get_f32(&st.args, "depth", d.depth_m);
                let bank_slope_hv = get_f32(&st.args, "bank_slope", d.bank_slope_hv);
                let mode = match st.args.get("mode") {
                    None => d.mode,
                    Some(ms) => CorridorMode::from_str_name(ms).ok_or_else(|| {
                        format!("unknown carve_corridor mode `{ms}` (expected carve|raise|flatten)")
                    })?,
                };
                let res = if let Some(path_str) = st.args.get("path") {
                    apply_carve_corridor_geojson(
                        &mut hf,
                        std::path::Path::new(path_str),
                        width_m,
                        depth_m,
                        bank_slope_hv,
                        mode,
                    )?
                } else if let Some(pts_spec) = st.args.get("points") {
                    let points = parse_point_list(pts_spec, 2, "carve_corridor")?;
                    apply_carve_corridor(
                        &mut hf,
                        &CorridorConfig {
                            points,
                            width_m,
                            depth_m,
                            bank_slope_hv,
                            mode,
                        },
                    )?
                } else {
                    return Err("carve_corridor requires `points=...` or `path=<file.geojson>`".into());
                };
                corridors.push(res);
            }
            "stamp_plateau" => {
                let cfg = PlateauConfig {
                    cx: get_f32(&st.args, "cx", 0.5),
                    cy: get_f32(&st.args, "cy", 0.5),
                    radius_m: get_f32(&st.args, "radius", 160.0),
                    falloff_m: get_f32(&st.args, "falloff", 120.0),
                    elevation_m: get_opt_f32(&st.args, "elev"),
                    cut_slope: get_f32(&st.args, "cut_slope", 0.90),
                    fill_slope: get_f32(&st.args, "fill_slope", 0.55),
                    irregularity: get_f32(&st.args, "irregularity", 0.0),
                    seed: stage_seed,
                };
                apply_stamp_plateau(&mut hf, &cfg);
            }
            "auto_road" => {
                let parse_uv = |key: &str, default: [f32; 2]| -> Result<[f32; 2], String> {
                    match st.args.get(key) {
                        None => Ok(default),
                        Some(raw) => {
                            let (a, b) = raw.split_once(',').ok_or_else(|| {
                                format!("auto_road `{key}` expects `u,v`, got `{raw}`")
                            })?;
                            let u = a.trim().parse::<f32>().map_err(|_| {
                                format!("invalid auto_road `{key}` u coord `{a}`")
                            })?;
                            let v = b.trim().parse::<f32>().map_err(|_| {
                                format!("invalid auto_road `{key}` v coord `{b}`")
                            })?;
                            if !u.is_finite() || !v.is_finite() {
                                return Err(format!("non-finite auto_road `{key}` coord"));
                            }
                            Ok([u, v])
                        }
                    }
                };
                let d = AutoRoadConfig::default();
                let cfg = AutoRoadConfig {
                    from: parse_uv("from", d.from)?,
                    to: parse_uv("to", d.to)?,
                    max_grade: get_f32(&st.args, "max_grade", d.max_grade),
                    width_m: get_f32(&st.args, "width", d.width_m),
                    falloff_m: get_f32(&st.args, "falloff", d.falloff_m),
                    cut_slope: get_f32(&st.args, "cut_slope", d.cut_slope),
                    fill_slope: get_f32(&st.args, "fill_slope", d.fill_slope),
                };
                let routed = route_road(&mut hf, &cfg)?;
                roads.push(routed);
            }
            "overhang_cliff" => {
                volumetric_features.push(VolumetricFeature::OverhangCliff(OverhangCliffConfig {
                    cx: get_f32(&st.args, "cx", 0.5),
                    cz: get_opt_f32(&st.args, "cz")
                        .or_else(|| get_opt_f32(&st.args, "cy"))
                        .unwrap_or(0.5),
                    radius_m: get_f32(&st.args, "radius", 140.0),
                    depth_m: get_f32(&st.args, "depth", 95.0),
                    azimuth_deg: get_f32(&st.args, "azimuth", 0.0),
                    elev_m: get_opt_f32(&st.args, "elev"),
                    notch_height_m: get_f32(&st.args, "height", 90.0),
                    roughness: get_f32(&st.args, "roughness", 0.25),
                    seed: stage_seed,
                }));
            }
            "carve_arch" => {
                volumetric_features.push(VolumetricFeature::Arch(ArchConfig {
                    cx: get_f32(&st.args, "cx", 0.5),
                    cz: get_opt_f32(&st.args, "cz")
                        .or_else(|| get_opt_f32(&st.args, "cy"))
                        .unwrap_or(0.5),
                    azimuth_deg: get_f32(&st.args, "azimuth", 0.0),
                    span_m: get_f32(&st.args, "span", 150.0),
                    height_m: get_f32(&st.args, "height", 110.0),
                    length_m: get_f32(&st.args, "length", 130.0),
                    roof_thickness_m: get_f32(&st.args, "roof", 55.0),
                    base_elev_m: get_opt_f32(&st.args, "elev"),
                    build_bridge: get_bool(&st.args, "bridge", true),
                    roughness: get_f32(&st.args, "roughness", 0.22),
                    seed: stage_seed,
                }));
            }
            "carve_cave" => {
                volumetric_features.push(VolumetricFeature::Cave(CaveConfig {
                    cx: get_f32(&st.args, "cx", 0.45),
                    cz: get_opt_f32(&st.args, "cz")
                        .or_else(|| get_opt_f32(&st.args, "cy"))
                        .unwrap_or(0.50),
                    azimuth_deg: get_f32(&st.args, "azimuth", 25.0),
                    length_m: get_f32(&st.args, "length", 320.0),
                    radius_m: get_f32(&st.args, "radius", 48.0),
                    elev_m: get_opt_f32(&st.args, "elev"),
                    bend_m: get_f32(&st.args, "bend", 65.0),
                    roughness: get_f32(&st.args, "roughness", 0.30),
                    seed: stage_seed,
                }));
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
            "plunge_pools" => {
                let slope_deg = get_f32(&st.args, "slope", 24.0);
                apply_plunge_pools_standalone(&mut hf, slope_deg);
            }
            "biome" => {
                if let Some(tname) = get_arg(&st.args, "theme").or_else(|| get_arg(&st.args, "preset"))
                    && let Some(t) = BiomeTheme::from_name(tname)
                {
                    theme = t;
                }
                let mut b = BiomeConfig::for_theme(theme);
                b.snowline = get_f32(&st.args, "snowline", b.snowline);
                b.timberline = get_f32(&st.args, "timberline", b.timberline);
                b.moisture = get_f32(&st.args, "moisture", b.moisture);
                b.latitude_deg = get_opt_f32(&st.args, "lat")
                    .or_else(|| get_opt_f32(&st.args, "latitude"))
                    .unwrap_or(b.latitude_deg);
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
                scatter_mask_spec = stage_mask_spec.clone();
            }
            "scatter_points" => {
                let d = PcgScatterConfig::default();
                let mask_vec = match st.args.get("mask") {
                    Some(mspec) => Some(resolve_mask(&masks, mspec)?),
                    None => None,
                };
                let cfg = PcgScatterConfig {
                    min_dist_m: get_f32(&st.args, "min_dist", d.min_dist_m),
                    threshold: get_f32(&st.args, "threshold", d.threshold),
                    max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                    max_count: get_usize(&st.args, "max_count", get_usize(&st.args, "max", d.max_count)),
                    tag: st
                        .args
                        .get("tag")
                        .cloned()
                        .unwrap_or(d.tag),
                    seed: stage_seed as u64,
                };
                let pts = scatter_pcg_points(&hf, mask_vec.as_deref(), &cfg)?;
                pcg_points.extend(pts);
            }
            "coastal_erosion" => {
                let d = CoastalErosionConfig::default();
                let sea_level = st
                    .args
                    .get("sea_level")
                    .or_else(|| st.args.get("sea"))
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|v| v.is_finite());
                let cfg = CoastalErosionConfig {
                    sea_level,
                    wave_energy: get_f32(&st.args, "wave_energy", d.wave_energy),
                    beach_width_m: get_f32(&st.args, "beach_width", d.beach_width_m),
                    cliff_steepness: get_f32(&st.args, "cliff_steepness", d.cliff_steepness),
                    iterations: get_u32(&st.args, "iterations", get_u32(&st.args, "iters", d.iterations)),
                };
                apply_coastal_erosion(&mut hf, cfg);
            }
            "glacial_carve" => {
                let d = GlacialCarveConfig::default();
                let snowline_m = st
                    .args
                    .get("snowline")
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|v| v.is_finite());
                let cfg = GlacialCarveConfig {
                    snowline_m,
                    ice_depth: get_f32(&st.args, "ice_depth", d.ice_depth),
                    valley_width_m: get_f32(&st.args, "valley_width", d.valley_width_m),
                    depth_m: get_f32(&st.args, "depth", d.depth_m),
                    moraine: get_f32(&st.args, "moraine", d.moraine),
                    iterations: get_u32(
                        &st.args,
                        "iterations",
                        get_u32(&st.args, "iters", d.iterations),
                    ),
                };
                apply_glacial_carve(&mut hf, cfg);
            }
            "river_meander" => {
                let d = RiverMeanderConfig::default();
                let cfg = RiverMeanderConfig {
                    wavelength_m: get_f32(&st.args, "wavelength", d.wavelength_m),
                    amplitude_m: get_f32(&st.args, "amplitude", d.amplitude_m),
                    width_m: get_f32(&st.args, "width", d.width_m),
                    depth_m: get_f32(&st.args, "depth", d.depth_m),
                    floodplain_m: get_f32(&st.args, "floodplain", d.floodplain_m),
                    angle_deg: get_f32(&st.args, "angle", d.angle_deg),
                    seed: stage_seed,
                };
                apply_river_meander(&mut hf, cfg);
            }
            "river_delta" => {
                let d = RiverDeltaConfig::default();
                let cfg = RiverDeltaConfig {
                    x: get_f32(&st.args, "x", d.x),
                    y: get_f32(&st.args, "y", d.y),
                    angle_deg: get_f32(&st.args, "angle", d.angle_deg),
                    spread_deg: get_f32(&st.args, "spread", d.spread_deg),
                    branches: get_u32(&st.args, "branches", d.branches),
                    length_m: get_f32(&st.args, "length", d.length_m),
                    depth_m: get_f32(&st.args, "depth", d.depth_m),
                    lobe_height_m: get_f32(&st.args, "lobe_height", d.lobe_height_m),
                    sea_level_m: get_f32(&st.args, "sea_level", hf.scale.sea_level_m),
                    seed: stage_seed,
                };
                apply_river_delta(&mut hf, cfg);
            }
            "sand_dunes" => {
                let d = SandDunesConfig::default();
                let cfg = SandDunesConfig {
                    azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                    wavelength_m: get_f32(&st.args, "wavelength", d.wavelength_m),
                    height_m: get_f32(&st.args, "height", d.height_m),
                    asymmetry: get_f32(&st.args, "asymmetry", d.asymmetry),
                    barchan: get_f32(&st.args, "barchan", d.barchan),
                    seed: stage_seed,
                };
                apply_sand_dunes(&mut hf, cfg);
            }
            "mesa_strata" => {
                let d = MesaStrataConfig::default();
                let cfg = MesaStrataConfig {
                    layers: get_u32(&st.args, "layers", d.layers),
                    caprock: get_f32(&st.args, "caprock", d.caprock),
                    sharpness: get_f32(&st.args, "sharpness", d.sharpness),
                    dip_x: get_f32(&st.args, "dip_x", d.dip_x),
                    dip_y: get_f32(&st.args, "dip_y", d.dip_y),
                    seed: stage_seed,
                };
                apply_mesa_strata(&mut hf, cfg);
            }
            "impact_crater" => {
                let d = ImpactCraterConfig::default();
                let cfg = ImpactCraterConfig {
                    x: get_f32(&st.args, "x", d.x),
                    y: get_f32(&st.args, "y", d.y),
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                    depth_m: get_f32(&st.args, "depth", d.depth_m),
                    rim_height_m: get_f32(&st.args, "rim_height", d.rim_height_m),
                    central_peak: get_f32(&st.args, "central_peak", d.central_peak),
                    ejecta: get_f32(&st.args, "ejecta", d.ejecta),
                    seed: stage_seed,
                };
                apply_impact_crater(&mut hf, cfg);
            }
            "badlands" => {
                let d = BadlandsConfig::default();
                let cfg = BadlandsConfig {
                    scale_m: get_f32(&st.args, "scale", d.scale_m),
                    depth_m: get_f32(&st.args, "depth", d.depth_m),
                    sharpness: get_f32(&st.args, "sharpness", d.sharpness),
                    rills: get_f32(&st.args, "rills", d.rills),
                    seed: stage_seed,
                };
                apply_badlands(&mut hf, cfg);
            }
            "lava_flow" => {
                let d = LavaFlowConfig::default();
                let cfg = LavaFlowConfig {
                    x: get_f32(&st.args, "x", d.x),
                    y: get_f32(&st.args, "y", d.y),
                    volume_m3: get_f32(&st.args, "volume", d.volume_m3),
                    thickness_m: get_f32(&st.args, "thickness", d.thickness_m),
                    viscosity: get_f32(&st.args, "viscosity", d.viscosity),
                    steps: get_u32(&st.args, "steps", d.steps),
                    seed: stage_seed,
                };
                let (lres, lmask) = apply_lava_flow(&mut hf, cfg);
                if let Some(out_name) = get_arg(&st.args, "out") {
                    masks.insert(out_name.to_string(), lmask);
                }
                lava_flows.push(lres);
            }
            "fault_scarp" => {
                let d = FaultScarpConfig::default();
                let cfg = FaultScarpConfig {
                    x0: get_f32(&st.args, "x0", d.x0),
                    y0: get_f32(&st.args, "y0", d.y0),
                    x1: get_f32(&st.args, "x1", d.x1),
                    y1: get_f32(&st.args, "y1", d.y1),
                    throw_m: get_f32(&st.args, "throw", d.throw_m),
                    strike_slip_m: get_f32(&st.args, "strike_slip", d.strike_slip_m),
                    width_m: get_f32(&st.args, "width", d.width_m),
                    seed: stage_seed,
                };
                apply_fault_scarp(&mut hf, cfg);
            }
            "contour_terraces" => {
                let d = ContourTerracesConfig::default();
                let cfg = ContourTerracesConfig {
                    step_m: get_f32(&st.args, "step", d.step_m),
                    flatness: get_f32(&st.args, "flatness", d.flatness),
                    berm_m: get_f32(&st.args, "berm", d.berm_m),
                    min_slope_deg: get_f32(&st.args, "min_slope", d.min_slope_deg),
                    max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                };
                apply_contour_terraces(&mut hf, cfg);
            }
            "alluvial_fan" => {
                let d = AlluvialFanConfig::default();
                let cfg = AlluvialFanConfig {
                    x: get_f32(&st.args, "x", d.x),
                    y: get_f32(&st.args, "y", d.y),
                    angle_deg: get_f32(&st.args, "angle", d.angle_deg),
                    radius_m: get_f32(&st.args, "radius", d.radius_m),
                    spread_deg: get_f32(&st.args, "spread", d.spread_deg),
                    height_m: get_f32(&st.args, "height", d.height_m),
                    channels: get_u32(&st.args, "channels", d.channels),
                    seed: stage_seed,
                };
                apply_alluvial_fan(&mut hf, cfg);
            }
            "braided_river" => {
                let d = BraidedRiverConfig::default();
                let cfg = BraidedRiverConfig {
                    x0: get_f32(&st.args, "x0", d.x0),
                    y0: get_f32(&st.args, "y0", d.y0),
                    x1: get_f32(&st.args, "x1", d.x1),
                    y1: get_f32(&st.args, "y1", d.y1),
                    width_m: get_f32(&st.args, "width", d.width_m),
                    strands: get_u32(&st.args, "strands", d.strands),
                    depth_m: get_f32(&st.args, "depth", d.depth_m),
                    bar_height_m: get_f32(&st.args, "bar_height", d.bar_height_m),
                    seed: stage_seed,
                };
                apply_braided_river(&mut hf, cfg);
            }
            "fjord_carve" => {
                let d = FjordCarveConfig::default();
                let cfg = FjordCarveConfig {
                    x0: get_f32(&st.args, "x0", d.x0),
                    y0: get_f32(&st.args, "y0", d.y0),
                    x1: get_f32(&st.args, "x1", d.x1),
                    y1: get_f32(&st.args, "y1", d.y1),
                    width_m: get_f32(&st.args, "width", d.width_m),
                    depth_m: get_f32(&st.args, "depth", d.depth_m),
                    wall_steepness: get_f32(&st.args, "wall_steepness", d.wall_steepness),
                    sea_level_m: get_f32(&st.args, "sea_level", hf.scale.sea_level_m),
                    meanders: get_f32(&st.args, "meanders", d.meanders),
                    seed: stage_seed,
                };
                apply_fjord_carve(&mut hf, cfg);
            }
            other => {
                return Err(format!("unknown DSL stage `{other}`"));
            }
        }
        if let Some((snap, mask_vals)) = active_mask {
            blend_snapshot(&mut hf, snap, &mask_vals);
        }
        stage_timings_ms.push((st.op.clone(), t0.elapsed_ms()));
    }
    flush_gpu_ops(&mut hf, &mut pending_gpu_ops, &mut used_gpu, &mut stage_timings_ms);

    // Ensure hydrology & biomes are always populated even if omitted in a minimal DSL script
    let hydrology = match hydro_res {
        Some(h) => h,
        None => solve_hydrology(&mut hf, HydrologyConfig::default()),
    };
    let b_cfg = biome_cfg.unwrap_or_else(|| BiomeConfig::for_theme(theme));
    let t_b = StageTimer::now();
    let biomes = compute_biomes(&hf, b_cfg);
    stage_timings_ms.push(("compute_biomes".into(), t_b.elapsed_ms()));

    let scatter_mask_vals = match scatter_mask_spec.as_deref() {
        Some(mspec) => Some(resolve_mask(&masks, mspec)?),
        None => None,
    };
    let t_s = StageTimer::now();
    let scatter = scatter_vegetation_masked(
        &hf,
        &biomes,
        scatter_cfg.unwrap_or_default(),
        scatter_mask_vals.as_deref(),
    );
    stage_timings_ms.push(("scatter_exec".into(), t_s.elapsed_ms()));

    Ok(TerrainPackage {
        field: hf,
        biomes,
        hydrology,
        scatter,
        pcg_points,
        masks,
        volumetric_features,
        roads,
        graded_pads,
        corridors,
        flood,
        twi,
        insolation,
        wind_exposure,
        tpi,
        wildfire,
        rusle,
        svf,
        openness,
        curvature_zt,
        multi_viewshed,
        stream_distance,
        hillshade,
        suitability,
        avalanche,
        spi,
        vrm,
        aspect,
        alpine_zones,
        prominence,
        traversability,
        lava_flows,
        theme,
        backend_name: format!("{} ({})", dev.name, dev.backend),
        used_gpu,
        stage_timings_ms,
        total_ms: total_t0.elapsed_ms(),
    })
}

/// Zero-simulation static diagnostic report produced by [`inspect_pipeline`].
#[derive(Debug, Clone)]
pub struct PipelineInspection {
    pub resolution: usize,
    pub world_size_m: f32,
    pub max_elevation_m: f32,
    pub tileable: bool,
    pub seed: u32,
    pub stage_count: usize,
    pub approx_tokens: usize,
    pub gpu_erosion_ops: usize,
    pub fused_gpu_batches: usize,
    pub masks_created: Vec<String>,
    pub masks_consumed: Vec<String>,
    pub unresolved_masks: Vec<String>,
    pub volumetric_features: usize,
    pub auto_roads: usize,
    pub has_explicit_hydro: bool,
    pub has_explicit_biome: bool,
    pub est_host_ram_mb: f64,
    pub est_gpu_vram_mb: f64,
}

impl PipelineInspection {
    pub fn to_json(&self) -> String {
        let fmt_arr = |items: &[String]| -> String {
            let inner: Vec<String> = items
                .iter()
                .map(|s| format!("\"{}\"", crate::json::escape_json_str(s)))
                .collect();
            format!("[{}]", inner.join(", "))
        };
        format!(
            concat!(
                "{{\n",
                "  \"resolution\": [{}, {}],\n",
                "  \"world_size_m\": {:.1},\n",
                "  \"max_elevation_m\": {:.1},\n",
                "  \"tileable\": {},\n",
                "  \"seed\": {},\n",
                "  \"stage_count\": {},\n",
                "  \"approx_tokens\": {},\n",
                "  \"gpu_erosion_ops\": {},\n",
                "  \"fused_gpu_batches\": {},\n",
                "  \"masks_created\": {},\n",
                "  \"masks_consumed\": {},\n",
                "  \"unresolved_masks\": {},\n",
                "  \"volumetric_features\": {},\n",
                "  \"auto_roads\": {},\n",
                "  \"has_explicit_hydro\": {},\n",
                "  \"has_explicit_biome\": {},\n",
                "  \"est_host_ram_mb\": {:.2},\n",
                "  \"est_gpu_vram_mb\": {:.2}\n",
                "}}"
            ),
            self.resolution,
            self.resolution,
            self.world_size_m,
            self.max_elevation_m,
            self.tileable,
            self.seed,
            self.stage_count,
            self.approx_tokens,
            self.gpu_erosion_ops,
            self.fused_gpu_batches,
            fmt_arr(&self.masks_created),
            fmt_arr(&self.masks_consumed),
            fmt_arr(&self.unresolved_masks),
            self.volumetric_features,
            self.auto_roads,
            self.has_explicit_hydro,
            self.has_explicit_biome,
            self.est_host_ram_mb,
            self.est_gpu_vram_mb,
        )
    }
}

/// Instantly analyzes a parsed terrain [`Pipeline`] without running any simulation, reporting
/// resolution, GPU fusion batching, token count, named mask graph dependencies, volumetric 3D
/// features, and estimated host RAM / GPU VRAM footprints.
pub fn inspect_pipeline(pipeline: &Pipeline, res_override: Option<usize>) -> PipelineInspection {
    let mut res = 512usize;
    let mut world_size_m = 4096.0f32;
    let mut max_elevation_m = 2400.0f32;
    let mut tileable = false;
    let mut seed = 42u32;

    if let Some(first) = pipeline.stages.first()
        && first.op == "world"
    {
        res = get_usize(&first.args, "res", 512).clamp(32, 4096);
        world_size_m = get_f32(&first.args, "size", 4096.0).max(64.0);
        max_elevation_m = get_f32(&first.args, "max_h", 2400.0).max(50.0);
        tileable = get_bool(&first.args, "tileable", false);
        seed = get_u32(&first.args, "seed", 42);
    }
    if let Some(r) = res_override {
        res = r.clamp(32, 4096);
    }

    let mut gpu_erosion_ops = 0usize;
    let mut fused_gpu_batches = 0usize;
    let mut in_gpu_batch = false;
    let mut masks_created: Vec<String> = Vec::new();
    let mut masks_consumed: Vec<String> = Vec::new();
    let mut unresolved_masks: Vec<String> = Vec::new();
    let mut volumetric_features = 0usize;
    let mut auto_roads = 0usize;
    let mut has_explicit_hydro = false;
    let mut has_explicit_biome = false;

    let record_consume = |spec: &str,
                              created: &[String],
                              consumed: &mut Vec<String>,
                              unresolved: &mut Vec<String>| {
        let name = spec.strip_prefix('!').unwrap_or(spec);
        if name.is_empty() {
            return;
        }
        if !consumed.iter().any(|s| s == name) {
            consumed.push(name.to_string());
        }
        if !created.iter().any(|s| s == name) && !unresolved.iter().any(|s| s == name) {
            unresolved.push(name.to_string());
        }
    };

    for st in &pipeline.stages {
        let is_gpu_op = matches!(
            st.op.as_str(),
            "erode_sw" | "erode_drop" | "thermal" | "erode_glacial" | "erode_coastal" | "erode_wind"
        );
        let has_mask = st.args.contains_key("mask");
        if let Some(mspec) = st.args.get("mask") {
            record_consume(mspec, &masks_created, &mut masks_consumed, &mut unresolved_masks);
        }

        if is_gpu_op {
            gpu_erosion_ops += 1;
            if has_mask {
                // Masked erosion flushes any open batch and runs as its own isolated pass
                in_gpu_batch = false;
                fused_gpu_batches += 1;
            } else if !in_gpu_batch {
                in_gpu_batch = true;
                fused_gpu_batches += 1;
            }
        } else {
            in_gpu_batch = false;
        }

        let default_mask_out = match st.op.as_str() {
            "mask_height" => Some("height"),
            "mask_slope" => Some("slope"),
            "mask_curvature" => Some("curvature"),
            "mask_curvature_zt" => Some("curv_mask"),
            "mask_flow" => Some("flow"),
            "mask_cavity" => Some("cavity"),
            "mask_insolation" => Some("insolation"),
            "mask_watershed" => Some("basins"),
            "mask_snow_drift" => Some("snow_depth"),
            "mask_viewshed" => Some("viewshed"),
            "mask_viewshed_multi" => Some("cov_mask"),
            "mask_landslide" => Some("hazard"),
            "mask_landform" => Some("landform"),
            "mask_flood" | "flood_sim" => Some("flood_mask"),
            "mask_twi" => Some("twi_mask"),
            "mask_wind_exposure" => Some("wind_mask"),
            "mask_tpi" => Some("tpi_mask"),
            "mask_wildfire" => Some("fire_mask"),
            "mask_soil_erosion" => Some("rusle_mask"),
            "mask_svf" => Some("svf_mask"),
            "mask_openness" => Some("openness_mask"),
            "mask_distance_to_stream" => Some("riparian_mask"),
            "mask_hillshade" => Some("shade_mask"),
            "mask_avalanche" => Some("avalanche_mask"),
            "mask_spi" => Some("spi_mask"),
            "mask_vrm" => Some("vrm_mask"),
            "mask_aspect" => Some("aspect_mask"),
            "mask_alpine_zones" => Some("zone_mask"),
            "mask_prominence" => Some("peaks_mask"),
            "mask_traversability" => Some("trav_mask"),
            _ => None,
        };
        if let Some(def_out) = default_mask_out {
            let n = arg_out(&st.args, def_out);
            if !masks_created.contains(&n) {
                masks_created.push(n);
            }
            continue;
        }

        match st.op.as_str() {
            "mask_combine" => {
                if let Some(a) = get_arg(&st.args, "a") {
                    record_consume(a, &masks_created, &mut masks_consumed, &mut unresolved_masks);
                }
                if let Some(b) = get_arg(&st.args, "b") {
                    record_consume(b, &masks_created, &mut masks_consumed, &mut unresolved_masks);
                }
                if let Some(out) = get_arg(&st.args, "out").or_else(|| get_arg(&st.args, "a"))
                    && !masks_created.iter().any(|s| s == out)
                {
                    masks_created.push(out.to_string());
                }
            }
            "mask_suitability" => {
                if let Some(ws) = get_arg(&st.args, "weights") {
                    for entry in ws.split([',', ';']) {
                        if let Some((mname, _)) = entry.trim().split_once(':') {
                            record_consume(
                                mname.trim(),
                                &masks_created,
                                &mut masks_consumed,
                                &mut unresolved_masks,
                            );
                        }
                    }
                }
                if let Some(ex) = get_arg(&st.args, "exclude") {
                    for mname in ex.split([',', ';', '|']) {
                        record_consume(
                            mname.trim(),
                            &masks_created,
                            &mut masks_consumed,
                            &mut unresolved_masks,
                        );
                    }
                }
                let out = arg_out(&st.args, "site_mask");
                if !masks_created.contains(&out) {
                    masks_created.push(out);
                }
            }
            "mask_blur" => {
                if let Some(src) = get_arg(&st.args, "src") {
                    record_consume(src, &masks_created, &mut masks_consumed, &mut unresolved_masks);
                }
                if let Some(out) = get_arg(&st.args, "out").or_else(|| get_arg(&st.args, "src"))
                    && !masks_created.iter().any(|s| s == out)
                {
                    masks_created.push(out.to_string());
                }
            }
            "lava_flow" => {
                if let Some(out) = get_arg(&st.args, "out")
                    && !masks_created.iter().any(|s| s == out)
                {
                    masks_created.push(out.to_string());
                }
            }
            "overhang_cliff" | "carve_arch" | "carve_cave" => volumetric_features += 1,
            "auto_road" => auto_roads += 1,
            "hydro" => has_explicit_hydro = true,
            "biome" => has_explicit_biome = true,
            _ => {}
        }
    }

    let cells = (res as f64) * (res as f64);
    let est_host_ram_mb = (cells * (112.0 + 4.0 * masks_created.len() as f64)) / (1024.0 * 1024.0);
    let est_gpu_vram_mb = if gpu_erosion_ops > 0 {
        (cells * 80.0) / (1024.0 * 1024.0)
    } else {
        0.0
    };

    PipelineInspection {
        resolution: res,
        world_size_m,
        max_elevation_m,
        tileable,
        seed,
        stage_count: pipeline.stages.len(),
        approx_tokens: pipeline.raw_source.split_whitespace().count(),
        gpu_erosion_ops,
        fused_gpu_batches,
        masks_created,
        masks_consumed,
        unresolved_masks,
        volumetric_features,
        auto_roads,
        has_explicit_hydro,
        has_explicit_biome,
        est_host_ram_mb,
        est_gpu_vram_mb,
    }
}

/// Per-operator execution timing profile produced by [`benchmark_pipeline`] (`strath bench <file.strath>`).
#[derive(Debug, Clone)]
pub struct PipelineBenchReport {
    pub resolution: usize,
    pub backend: String,
    pub used_gpu: bool,
    pub total_ms: f64,
    pub throughput_mpix_s: f64,
    /// `(stage_name, elapsed_ms, share_pct)` for every executed stage.
    pub stages: Vec<(String, f64, f64)>,
}

impl PipelineBenchReport {
    pub fn to_json(&self) -> String {
        use std::fmt::Write as _;
        let mut s = String::with_capacity(256 + self.stages.len() * 64);
        let _ = write!(
            s,
            concat!(
                "{{\n",
                "  \"resolution\": [{}, {}],\n",
                "  \"backend\": \"{}\",\n",
                "  \"used_gpu\": {},\n",
                "  \"total_ms\": {:.3},\n",
                "  \"throughput_mpix_s\": {:.3},\n",
                "  \"stages\": [\n"
            ),
            self.resolution,
            self.resolution,
            crate::json::escape_json_str(&self.backend),
            self.used_gpu,
            self.total_ms,
            self.throughput_mpix_s
        );
        for (idx, (name, ms, pct)) in self.stages.iter().enumerate() {
            let comma = if idx + 1 < self.stages.len() { "," } else { "" };
            let _ = writeln!(
                s,
                "    {{\"stage\":\"{}\",\"ms\":{:.3},\"pct\":{:.2}}}{}",
                crate::json::escape_json_str(name),
                ms,
                pct,
                comma
            );
        }
        s.push_str("  ]\n}");
        s
    }
}

/// Executes `pipeline` and returns a per-stage timing breakdown (`ms`, `%`) and overall throughput (`MPix/s`).
pub fn benchmark_pipeline(
    pipeline: &Pipeline,
    backend_pref: ComputeBackend,
    res_override: Option<usize>,
) -> Result<PipelineBenchReport, String> {
    let pkg = execute_pipeline(pipeline, backend_pref, res_override)?;
    let sum_ms: f64 = pkg.stage_timings_ms.iter().map(|(_, t)| *t).sum();
    let total_ms = pkg.total_ms.max(sum_ms).max(1e-6);
    let denom = sum_ms.max(1e-6);
    let stages = pkg
        .stage_timings_ms
        .into_iter()
        .map(|(name, ms)| (name, ms, (ms / denom) * 100.0))
        .collect();
    let mpix = ((pkg.field.width as f64) * (pkg.field.height as f64)) / 1_000_000.0;
    let throughput_mpix_s = mpix / (total_ms / 1000.0);
    Ok(PipelineBenchReport {
        resolution: pkg.field.width,
        backend: pkg.backend_name,
        used_gpu: pkg.used_gpu,
        total_ms,
        throughput_mpix_s,
        stages,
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

    #[test]
    fn dsl_import_dem_flatten_spline_and_stamp_plateau_execute_cleanly() {
        let dir = std::env::temp_dir().join("strath_dsl_v31_test");
        std::fs::create_dir_all(&dir).unwrap();
        let asc_path = dir.join("sample_dem.asc");
        let asc = "\
ncols 4
nrows 4
xllcorner 0
yllcorner 0
cellsize 100
NODATA_value -9999
200 300 400 500
300 450 550 650
400 550 700 800
500 650 800 950
";
        std::fs::write(&asc_path, asc).unwrap();

        let dsl = format!(
            "world res=64 size=2048 max_h=1200 sea=0 seed=7 \
            | import_dem path=\"{}\" scale=1.0 \
            | stamp_plateau cx=0.5 cy=0.5 radius=160 falloff=120 elev=600 \
            | flatten_spline points=0.1,0.5;0.5,0.5;0.9,0.5 width=48 falloff=90 elev=600 \
            | erode_wind iters=12 azimuth=300 strength=0.3 \
            | thermal iters=12 talus=32 rock=50",
            asc_path.display()
        );
        let pipe = parse_dsl(&dsl).unwrap();
        let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(64)).unwrap();
        assert_eq!(pkg.field.count_non_finite(), 0);
        // Verify all 2 erosion ops (erode_wind + thermal) coalesced into a single fused GPU batch
        assert!(
            pkg.stage_timings_ms
                .iter()
                .any(|(name, _)| name == "gpu_fused(2ops)"),
            "expected fused 2-op erosion stage, got {:?}",
            pkg.stage_timings_ms
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dsl_named_mask_graph_modulates_tectonics_hardness_erosion_and_scatter() {
        let dsl = "world res=64 size=2048 max_h=1800 sea=0 seed=19 \
            | ridged freq=1.8 oct=6 sharp=2.2 amp=1500 mode=replace \
            | mask_height min=750 max=1800 falloff=150 out=high_zone \
            | mask_slope min_deg=22 max_deg=85 falloff=6 out=steep_zone \
            | mask_curvature mode=convex strength=1.5 out=ridge_mask \
            | mask_cavity radius=4 strength=1.2 out=cavity_mask \
            | mask_combine a=high_zone b=steep_zone op=mul out=cliff_mask \
            | mask_blur src=cliff_mask radius=2 out=cliff_soft \
            | apply_hardness mask=cliff_soft min=0.15 max=0.95 \
            | swiss freq=4.0 oct=4 amp=180 mode=add mask=ridge_mask \
            | thermal iters=18 talus=31 rock=50 mask=cavity_mask \
            | hydro fill_lakes=false \
            | mask_flow threshold=20 out=river_mask \
            | biome theme=alpine \
            | scatter min_dist=32 max=2000 mask=!cliff_soft";
        let pipe = parse_dsl(dsl).unwrap();
        let pkg = execute_pipeline(&pipe, ComputeBackend::Auto, Some(64)).unwrap();
        assert_eq!(pkg.field.count_non_finite(), 0);
        assert_eq!(pkg.masks.len(), 7);
        assert!(pkg.masks.get("cliff_soft").is_some());
        assert!(pkg.masks.get("river_mask").is_some());
    }

    #[test]
    fn dsl_volumetric_features_extract_true_3d_overhang_arch_mesh() {
        use crate::volumetric::{
            VolumetricMeshConfig, count_max_column_intersections, extract_volumetric_mesh,
            verify_closed_manifold,
        };

        let dsl = "world res=64 size=1024 max_h=600 sea=0 seed=5 \
            | fbm freq=1.6 oct=4 amp=220 mode=replace \
            | carve_arch cx=0.5 cy=0.5 span=180 height=120 length=140 roof=55 \
            | overhang_cliff cx=0.72 cy=0.68 radius=100 depth=80 height=70 \
            | carve_cave cx=0.25 cy=0.30 length=220 radius=42";
        let pipe = parse_dsl(dsl).unwrap();
        let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        assert_eq!(pkg.volumetric_features.len(), 3);
        let mesh = extract_volumetric_mesh(
            &pkg.field,
            &pkg.volumetric_features,
            VolumetricMeshConfig {
                grid_xz: 36,
                grid_y: 26,
                base_depth_m: 150.0,
            },
        );
        verify_closed_manifold(&mesh).unwrap();
        assert!(count_max_column_intersections(&mesh, 20) >= 4);
    }

    #[test]
    fn dsl_import_geojson_carves_river_and_grades_road_and_plateau() {
        let dir = std::env::temp_dir().join("strath_dsl_v34_geojson");
        std::fs::create_dir_all(&dir).unwrap();
        let river_path = dir.join("river.geojson");
        let geo = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]]
                    }
                }
            ]
        }"#;
        std::fs::write(&river_path, geo).unwrap();

        let dsl = format!(
            "world res=64 size=2048 max_h=1000 sea=0 seed=3 \
            | fbm freq=1.4 oct=4 amp=300 mode=replace \
            | normalize min=200 max=600 \
            | hydro fill_lakes=false \
            | import_geojson path=\"{}\" mode=river width=64 depth=28 falloff=90",
            river_path.display()
        );
        let pipe = parse_dsl(&dsl).unwrap();
        let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        assert_eq!(pkg.field.count_non_finite(), 0);
        let max_depth = pkg
            .field
            .river_depth
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        assert!(
            max_depth > 8.0,
            "DSL import_geojson mode=river should carve & fill river_depth, got {max_depth}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_pipeline_analyzes_gpu_batches_masks_volumetrics_and_memory_without_sim() {
        let dsl = "\
world res=1024 size=8192 max_h=2400 sea=0 seed=99
| ridged freq=1.6 oct=6 amp=1800 mode=replace
| mask_watershed top=6 out=basins
| mask_slope min_deg=25 max_deg=85 out=cliffs
| mask_combine a=basins b=cliffs op=mul out=basin_cliffs
| erode_glacial snowline=1400 iters=20
| erode_sw iters=200
| erode_drop count=200000
| thermal iters=40
| carve_arch cx=0.5 cy=0.5 span=160 height=110
| auto_road from=0.1,0.2 to=0.9,0.8 max_grade=0.12
| hydro fill_lakes=true
| biome theme=alpine
| scatter min_dist=32 mask=!basin_cliffs
";
        let pipe = parse_dsl(dsl).unwrap();
        let rep = inspect_pipeline(&pipe, None);
        assert_eq!(rep.resolution, 1024);
        assert_eq!(rep.stage_count, 14);
        assert_eq!(rep.gpu_erosion_ops, 4);
        assert_eq!(rep.fused_gpu_batches, 1, "4 consecutive unmasked GPU ops fuse into 1 batch");
        assert_eq!(rep.masks_created.len(), 3);
        assert!(rep.unresolved_masks.is_empty());
        assert_eq!(rep.volumetric_features, 1);
        assert_eq!(rep.auto_roads, 1);
        assert!(rep.est_host_ram_mb > 100.0 && rep.est_gpu_vram_mb > 60.0);
        let j = rep.to_json();
        assert!(j.contains("\"fused_gpu_batches\": 1"));
    }

    #[test]
    fn inspect_pipeline_tracks_all_mask_ops_including_rusle_and_svf() {
        let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=70
| ridged freq=1.4 oct=4 amp=600 mode=replace
| mask_soil_erosion r=250 k=0.28 c=0.15 out=rusle_m
| mask_svf azimuths=8 radius=160 out=svf_m
| mask_combine a=rusle_m b=svf_m op=mul out=combined_m
| hydro fill_lakes=false
| biome theme=alpine
";
        let pipe = parse_dsl(dsl).unwrap();
        let rep = inspect_pipeline(&pipe, None);
        assert!(rep.masks_created.iter().any(|s| s == "rusle_m"));
        assert!(rep.masks_created.iter().any(|s| s == "svf_m"));
        assert!(rep.masks_created.iter().any(|s| s == "combined_m"));
        assert!(rep.unresolved_masks.is_empty());
    }

    #[test]
    fn benchmark_pipeline_profiles_stage_timings_percentages_and_throughput() {
        let dsl = "\
world res=64 size=1280 max_h=800 sea=0 seed=70
| ridged freq=1.4 oct=4 amp=600 mode=replace
| mask_svf azimuths=8 radius=140 out=svf_mask
| thermal iters=12 talus=32 rock=50
| hydro fill_lakes=false
| biome theme=alpine
";
        let pipe = parse_dsl(dsl).unwrap();
        let rep = benchmark_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        assert_eq!(rep.resolution, 64);
        assert!(rep.stages.len() >= 4);
        let pct_sum: f64 = rep.stages.iter().map(|(_, _, p)| *p).sum();
        assert!((pct_sum - 100.0).abs() < 0.5, "stage pct sum must be ~100%, got {pct_sum}");
        assert!(rep.throughput_mpix_s > 0.0 && rep.total_ms > 0.0);
        let j = rep.to_json();
        assert!(j.contains("\"throughput_mpix_s\":") && j.contains("\"mask_svf\""));
    }

    #[test]
    fn all_presets_inspect_with_zero_unresolved_masks_and_positive_ram_estimates() {
        assert_eq!(preset_names().len(), 4);
        for &name in preset_names() {
            let src = preset_dsl(name, 256, Some(42)).expect("preset must resolve");
            let pipe = parse_dsl(&src).expect("preset must parse");
            let rep = inspect_pipeline(&pipe, Some(256));
            assert_eq!(rep.resolution, 256);
            assert!(rep.stage_count >= 5, "preset {name} too few stages");
            assert!(rep.approx_tokens < 320, "preset {name} exceeded concise token budget");
            assert!(rep.unresolved_masks.is_empty(), "preset {name} had unresolved masks");
            assert!(rep.est_host_ram_mb > 1.0 && rep.est_gpu_vram_mb > 0.0);
        }
    }

    #[test]
    fn dsl_preset_determinism_same_seed_bit_identical_different_seed_distinct() {
        let dsl_a = "\
world res=48 size=1280 max_h=900 sea=0 seed=101
| ridged freq=1.6 oct=4 amp=700 mode=replace
| contour_terraces step=25 flatness=0.80 berm=1.2
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
        let dsl_b = dsl_a.replace("seed=101", "seed=202");
        let p_a = parse_dsl(dsl_a).unwrap();
        let p_b = parse_dsl(&dsl_b).unwrap();
        let r1 = execute_pipeline(&p_a, ComputeBackend::Cpu, Some(48)).unwrap();
        let r2 = execute_pipeline(&p_a, ComputeBackend::Cpu, Some(48)).unwrap();
        let r3 = execute_pipeline(&p_b, ComputeBackend::Cpu, Some(48)).unwrap();
        assert_eq!(r1.field.bedrock, r2.field.bedrock);
        assert_eq!(r1.field.sediment, r2.field.sediment);
        assert_ne!(r1.field.bedrock, r3.field.bedrock);
    }

    #[test]
    fn dsl_90_op_pipeline_combines_braided_river_prominence_and_traversability() {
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
        let pipe = parse_dsl(dsl).unwrap();
        let rep = inspect_pipeline(&pipe, Some(64));
        assert!(rep.masks_created.iter().any(|s| s == "peaks_mask"));
        assert!(rep.masks_created.iter().any(|s| s == "trav_mask"));
        let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        assert!(pkg.prominence.as_ref().is_some_and(|p| !p.top_peaks.is_empty()));
        assert!(pkg.traversability.as_ref().is_some_and(|t| t.mean_mobility > 0.05 && t.blocked_water_pct > 1.0));
    }
}
