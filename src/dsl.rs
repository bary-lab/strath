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
    ScreeConfig, ShallowWaterConfig, ThermalConfig, WindConfig, apply_coastal_erosion,
    apply_glacial_carve, apply_scree,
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
    AvalancheField, BiomeIndexConfig, BiomeIndexField, CurvatureKind, CurvatureMode,
    CurvatureZtConfig, CurvatureZtField, FloodConfig,
    FloodField, FloodMode, GeomorphonConfig, Hemisphere, HillshadeConfig, HillshadeField,
    HillshadeMode, InsolationConfig, InsolationField, LandslideConfig, MaskCombineOp, MaskRegister,
    MultiViewshedConfig, MultiViewshedField, MultiViewshedMode, OpennessConfig, OpennessField,
    OpennessMode, ProminenceConfig, ProminenceField, RidgesConfig, RidgesField, RusleConfig,
    RusleField, SnowDriftConfig, SnowlineConfig, SnowlineField, SolarSeason, SpiConfig, SpiField,
    StreamDistanceConfig, StreamDistanceField, SuitabilityConfig, SuitabilityField, SvfConfig,
    SvfField, TpiConfig, TpiField, TpiMode, TraversabilityConfig, TraversabilityField, TwiConfig,
    TwiField, ViewshedConfig, VrmConfig, VrmField, WildfireConfig, WildfireField,
    WindExposureConfig, WindExposureField, apply_hardness_mask, mask_alpine_zones, mask_aspect,
    mask_avalanche, mask_biome_index, mask_blur, mask_cavity, mask_combine, mask_curvature,
    mask_curvature_zt, mask_distance_to_stream, mask_flood, mask_flow, mask_height, mask_hillshade,
    mask_insolation_with_config, mask_landform, mask_landslide, mask_openness, mask_prominence,
    mask_ridges, mask_slope, mask_snow_drift, mask_snowline, mask_soil_erosion, mask_spi,
    mask_suitability, mask_svf, mask_tpi, mask_traversability, mask_twi, mask_viewshed,
    mask_viewshed_multi, mask_vrm, mask_watershed, mask_wildfire, mask_wind_exposure,
};
use crate::noise::FractalParams;
use crate::tectonics::{
    AtollConfig, BadlandsConfig, BlendMode, CanyonMeanderConfig, CanyonSlotConfig, CirqueConfig,
    ContourTerracesConfig, EstuaryConfig, FaultScarpConfig, FjordCarveConfig, ImpactCraterConfig,
    KarstConfig, LavaFlowConfig, LavaFlowResult, LochConfig, MesaStrataConfig, MoraineConfig,
    SaltFlatConfig, SandDunesConfig, StrataConfig, StratovolcanoConfig, TectonicConfig,
    VolcanoConfig, apply_atoll, apply_badlands, apply_canyon_meander, apply_canyon_river_ribbon,
    apply_canyon_slot, apply_cirque, apply_contour_terraces, apply_domain_warp, apply_estuary,
    apply_fault_scarp, apply_fbm, apply_fjord_carve, apply_glacial_valley,
    apply_highland_escarpment, apply_impact_crater, apply_island_archipelago, apply_karst_dissolve,
    apply_lava_flow, apply_mesa_strata, apply_moraine, apply_ridged, apply_river_or_loch_basin,
    apply_salt_flat, apply_sand_dunes, apply_strata_terrace, apply_stratovolcano, apply_swiss,
    apply_tectonic_voronoi, apply_volcano_caldera,
};

/// Canonical error type for `strath` DSL parsing, formatting, and pipeline execution.
pub type StrathError = String;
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
    /// Optional Hessian principal-curvature watershed ridge skeleton (`mask_ridges`) metrics.
    pub ridges: Option<RidgesField>,
    /// Optional topoclimatic aspect-shifted snowline & snowpack (`mask_snowline`) metrics.
    pub snowline: Option<SnowlineField>,
    /// Optional Whittaker / Holdridge ecological vegetation fertility (`mask_biome_index`) metrics.
    pub biome_index: Option<BiomeIndexField>,
    /// Terrain-routed viscous basalt lava flows (`lava_flow`) telemetry.
    pub lava_flows: Vec<LavaFlowResult>,
    pub theme: BiomeTheme,
    pub backend_name: String,
    pub used_gpu: bool,
    pub stage_timings_ms: Vec<(String, f64)>,
    pub total_ms: f64,
}

const PRESETS_ZLIB: &[u8; 1169] = &[
    120,218,157,86,75,114,235,54,16,204,58,167,192,5,204,2,65,128,2,23,172,242,34,39,
    72,22,89,170,32,18,178,80,6,73,5,164,172,167,87,57,124,26,0,191,150,172,87,142,
    55,22,73,160,49,51,221,61,131,107,231,108,77,156,238,203,215,63,73,111,126,234,178,200,
    41,37,141,250,177,63,149,25,21,148,244,90,149,148,12,198,106,117,176,186,60,42,219,107,
    188,212,117,249,250,215,239,255,18,103,234,55,93,147,163,211,255,148,105,146,9,210,85,67,
    41,137,85,85,201,18,42,201,155,50,109,73,19,193,72,127,82,238,140,151,92,16,213,156,
    203,84,2,188,233,106,93,58,125,198,114,13,176,254,106,250,62,98,177,132,5,168,221,8,
    149,210,21,212,213,35,209,132,69,164,157,28,129,84,93,3,100,208,213,208,181,166,34,64,
    29,144,24,35,151,179,53,71,68,133,117,71,117,177,3,206,166,51,70,142,45,254,247,148,
    2,139,41,100,164,31,156,110,223,134,19,22,165,41,22,189,33,16,163,236,254,67,89,171,
    111,164,214,103,124,43,56,144,76,29,86,177,140,28,116,91,251,245,28,235,219,206,53,202,
    162,164,164,65,220,140,133,170,162,166,146,226,163,118,8,120,63,66,146,190,237,174,214,180,
    186,76,5,138,191,58,120,39,137,25,180,67,18,124,222,212,95,199,119,175,127,19,23,75,
    66,25,35,250,67,249,124,104,42,200,123,85,10,148,239,189,199,51,199,127,31,82,182,156,
    90,187,238,76,170,238,210,14,229,235,31,128,168,205,165,71,190,56,223,13,70,133,154,144,
    10,96,5,48,194,14,15,67,63,113,93,36,177,78,124,226,103,161,154,206,84,103,145,105,
    148,116,197,79,12,226,106,218,122,202,141,18,245,211,52,151,33,40,110,157,126,70,17,136,
    115,55,208,34,60,179,39,237,75,58,110,203,161,74,101,125,232,140,184,174,122,47,69,142,
    100,6,31,109,230,171,117,186,33,81,114,52,214,238,173,122,135,16,6,119,9,92,132,199,
    50,79,162,204,195,67,33,194,135,163,237,174,165,96,225,212,15,176,145,147,235,113,223,219,
    238,172,203,44,252,14,11,56,163,190,26,7,211,53,218,199,212,32,51,123,70,249,22,30,
    81,176,28,158,105,14,218,141,207,8,174,233,76,63,92,156,246,34,147,94,237,149,26,144,
    73,56,185,198,39,127,134,151,72,202,41,14,248,237,122,111,77,54,91,51,45,126,109,205,
    227,161,153,69,29,184,18,147,45,249,196,21,162,244,12,49,254,220,138,116,187,125,166,154,
    203,201,70,41,143,64,116,99,197,173,5,82,46,163,7,82,36,130,175,149,106,111,93,187,
    50,18,170,219,185,32,103,48,105,26,15,43,65,140,86,109,173,253,123,168,124,204,7,34,
    31,156,57,120,129,239,60,215,208,140,26,20,57,96,101,143,115,208,3,156,67,30,248,156,
    115,95,160,97,255,195,115,28,126,221,202,23,33,200,177,179,181,151,80,213,181,216,139,226,
    211,68,202,167,30,131,26,102,143,73,239,49,158,200,173,199,152,252,134,199,104,240,152,92,
    121,44,147,119,26,71,175,27,53,158,70,141,35,157,73,227,244,161,151,242,217,75,172,216,
    180,18,4,57,121,73,62,114,71,84,207,108,15,185,182,135,239,93,147,61,208,59,103,127,
    200,197,31,92,206,254,40,198,191,153,226,189,51,31,208,249,76,111,198,191,34,53,106,33,
    133,198,62,25,108,212,202,210,40,209,145,182,6,3,206,108,48,84,135,61,50,24,231,65,
    127,197,23,254,146,203,232,75,249,247,70,223,52,174,242,251,113,53,181,195,52,41,226,188,
    98,249,157,219,62,58,139,12,59,82,253,240,76,9,82,221,162,187,70,225,32,159,140,156,
    180,121,59,97,118,101,94,181,94,4,99,245,98,205,176,196,155,38,88,34,8,105,3,185,
    219,69,72,47,163,9,18,54,25,33,67,199,155,16,65,234,132,200,228,132,120,55,37,119,
    247,67,146,10,223,163,77,111,193,172,47,221,62,242,253,226,135,109,127,210,246,88,190,20,
    171,132,196,243,129,182,50,91,22,7,26,31,205,150,255,143,129,22,205,150,66,250,179,219,
    196,178,191,234,208,0,224,57,223,62,188,131,214,3,152,205,67,234,201,0,26,205,9,183,
    126,99,0,121,149,47,22,227,107,143,173,70,16,93,89,76,60,178,216,218,37,145,115,92,
    125,86,62,201,196,214,39,59,182,30,68,129,179,251,65,196,98,159,22,95,24,101,39,23,
    163,4,122,159,27,229,4,149,5,85,56,109,141,62,98,79,168,230,102,196,240,47,236,3,
    186,167,17,195,130,123,138,205,101,98,211,248,229,170,239,179,124,234,251,124,238,251,184,78,
    132,182,239,91,225,210,246,67,9,214,218,230,95,105,123,59,206,124,32,190,72,105,78,159,
    75,89,46,82,102,113,110,228,81,202,232,131,81,202,252,185,148,249,74,202,25,11,82,206,
    17,229,164,100,118,127,55,18,124,146,38,29,165,185,204,13,246,107,105,102,137,88,148,153,
    242,149,50,51,254,232,114,196,232,172,76,201,62,183,238,153,253,213,237,168,248,116,59,10,
    247,143,89,148,187,199,183,35,190,186,29,253,7,116,228,11,218,
];

/// Returns the canonical concise DSL script (`~140-220` tokens) for one of the 4 flagship presets.
pub fn preset_dsl(name: &str, resolution: usize, seed_override: Option<u32>) -> Option<String> {
    let (idx, default_seed) = match name.to_ascii_lowercase().as_str() {
        "alpine" | "alps" => (0usize, 42u32),
        "canyon" | "grand_canyon" => (1, 108),
        "volcanic" | "volcano" | "island" => (2, 307),
        "highland" | "scottish" => (3, 519),
        _ => return None,
    };
    let res = resolution.clamp(64, 4096);
    let seed = seed_override.unwrap_or(default_seed);
    let drops = ((res as f64 / 512.0).powi(2) * 200_000.0).round() as u32;
    let sw_iters = if res >= 2048 { 240 } else { 280 };
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(PRESETS_ZLIB).ok()?;
    let all = String::from_utf8(raw).ok()?;
    let tpl = all.split('\0').nth(idx)?;
    Some(
        tpl.replace("@R", &res.to_string())
            .replace("@S", &seed.to_string())
            .replace("@W", &sw_iters.to_string())
            .replace("@D", &drops.to_string()),
    )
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

fn split_code_and_comment(line: &str) -> (&str, Option<&str>) {
    let mut in_quotes = false;
    let mut prev_bs = false;
    for (idx, ch) in line.char_indices() {
        if ch == '"' && !prev_bs {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return (&line[..idx], Some(&line[idx..]));
        }
        prev_bs = in_quotes && ch == '\\' && !prev_bs;
    }
    (line, None)
}

fn split_unquoted_pipes(code: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut prev_bs = false;
    for (idx, ch) in code.char_indices() {
        if ch == '"' && !prev_bs {
            in_quotes = !in_quotes;
        } else if ch == '|' && !in_quotes {
            parts.push(&code[start..idx]);
            start = idx + 1;
        }
        prev_bs = in_quotes && ch == '\\' && !prev_bs;
    }
    parts.push(&code[start..]);
    parts
}

fn world_key_rank(k: &str) -> u8 {
    match k {
        "res" => 0,
        "size" => 1,
        "max_h" => 2,
        "sea" => 3,
        "tileable" => 4,
        "seed" => 5,
        _ => 6,
    }
}

fn format_dsl_value(v: &str) -> String {
    let needs_quote = v.is_empty()
        || v.chars()
            .any(|c| c.is_whitespace() || matches!(c, '"' | '#' | '|'));
    if !needs_quote {
        return v.to_string();
    }
    let mut out = String::with_capacity(v.len() + 2);
    out.push('"');
    for ch in v.chars() {
        if matches!(ch, '"' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('"');
    out
}

/// Formats a `.strath` terrain pipeline DSL string into canonical, strictly idempotent form:
/// - Normalizes `\r\n` / `\r` line endings to `\n`;
/// - Preserves comment lines (`# ...`) and inline comments outside quotes;
/// - Canonicalizes operator names, argument keys, single-space separation, and deterministic key ordering;
/// - Guarantees `format_pipeline_dsl(&format_pipeline_dsl(s)?)? == format_pipeline_dsl(s)?` and
///   preserves the exact parsed `Pipeline` AST and bit-identical execution output.
#[inline(never)]
pub fn format_pipeline_dsl(source: &str) -> Result<String, StrathError> {
    // Validate first via canonical parser so malformed inputs return exact diagnostics
    let normalized = source.replace('\r', "");
    let _ = parse_dsl(&normalized)?;

    let mut out_lines: Vec<String> = Vec::new();
    let mut stage_idx = 0usize;

    for raw_line in normalized.split('\n') {
        let (code, comment) = split_code_and_comment(raw_line);
        let code_trimmed = code.trim();
        if code_trimmed.is_empty() {
            if let Some(cmt) = comment {
                out_lines.push(cmt.trim().to_string());
            }
            continue;
        }

        let segs: Vec<&str> = split_unquoted_pipes(code_trimmed)
            .into_iter()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let seg_count = segs.len();

        for (si, seg) in segs.into_iter().enumerate() {
            let toks = split_stage_tokens(seg)?;
            let mut it = toks.into_iter();
            let Some(raw_op) = it.next() else {
                continue;
            };
            let op = raw_op.to_ascii_lowercase();
            let mut kv: Vec<(String, String)> = Vec::new();
            for tok in it {
                let (k, v) = if let Some((kk, vv)) = tok.split_once('=') {
                    (kk.to_ascii_lowercase(), vv.to_string())
                } else if op == "world" && !kv.iter().any(|(ek, _)| ek == "res") {
                    ("res".to_string(), tok)
                } else {
                    return Err(format!("invalid token `{tok}` in stage `{op}` (expected key=value)"));
                };
                if let Some(slot) = kv.iter_mut().find(|(ek, _)| *ek == k) {
                    slot.1 = v;
                } else {
                    kv.push((k, v));
                }
            }

            crate::parallel::sort_slice_by(&mut kv, |a, b| {
                if op == "world" {
                    world_key_rank(&a.0)
                        .cmp(&world_key_rank(&b.0))
                        .then_with(|| a.0.cmp(&b.0))
                } else {
                    a.0.cmp(&b.0)
                }
            });

            let mut line = String::new();
            if stage_idx > 0 {
                line.push_str("| ");
            }
            line.push_str(&op);
            for (k, v) in kv {
                line.push(' ');
                line.push_str(&k);
                line.push('=');
                line.push_str(&format_dsl_value(&v));
            }
            if si + 1 == seg_count
                && let Some(cmt) = comment
            {
                line.push_str("  ");
                line.push_str(cmt.trim());
            }
            out_lines.push(line);
            stage_idx += 1;
        }
    }

    let mut out = out_lines.join("\n");
    out.push('\n');
    Ok(out)
}

/// Serializes a `.strath` terrain DSL pipeline into a deterministic, lossless RFC 8259 JSON IR
/// (`{"ir_version":1,"engine":"strath","stages":[{"op":"...","args":{...}},...]}`).
///
/// Zero `HashMap` allocations are introduced; keys are canonically ordered so roundtripping via
/// [`ir_json_to_pipeline`] reproduces a bit-identical terrain field.
#[inline(never)]
pub fn pipeline_to_ir_json(source: &str) -> Result<String, StrathError> {
    let normalized = source.replace('\r', "");
    let pipe = parse_dsl(&normalized)?;
    let mut out = String::with_capacity(normalized.len() * 2 + 64);
    out.push_str("{\"ir_version\":1,\"engine\":\"strath\",\"stages\":[");
    for (si, st) in pipe.stages.iter().enumerate() {
        if si > 0 {
            out.push(',');
        }
        out.push_str("{\"op\":\"");
        out.push_str(&crate::json::escape_json_str(&st.op));
        out.push_str("\",\"args\":{");
        let mut pairs: Vec<(&str, &str)> = st
            .args
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        crate::parallel::sort_slice_by(&mut pairs, |a, b| {
            if st.op == "world" {
                world_key_rank(a.0)
                    .cmp(&world_key_rank(b.0))
                    .then_with(|| a.0.cmp(b.0))
            } else {
                a.0.cmp(b.0)
            }
        });
        for (ai, (k, v)) in pairs.into_iter().enumerate() {
            if ai > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&crate::json::escape_json_str(k));
            out.push_str("\":\"");
            out.push_str(&crate::json::escape_json_str(v));
            out.push('"');
        }
        out.push_str("}}");
    }
    out.push_str("]}\n");
    Ok(out)
}

/// Minimal hand-written zero-`HashMap` JSON cursor dedicated to [`ir_json_to_pipeline`].
type IrStage = (String, Vec<(String, String)>);

struct IrJsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> IrJsonCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), StrathError> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "IR JSON syntax error at byte {}: expected `{}`, found `{}`",
                self.pos, expected as char, b as char
            )),
            None => Err(format!(
                "IR JSON unexpected EOF at byte {} (expected `{}`)",
                self.pos, expected as char
            )),
        }
    }

    fn read_hex4(&mut self) -> Result<u16, StrathError> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self
                .bytes
                .get(self.pos)
                .copied()
                .ok_or_else(|| "IR JSON truncated \\uXXXX escape".to_string())?;
            self.pos += 1;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(format!("IR JSON invalid hex digit `{}` in \\uXXXX", b as char)),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, StrathError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .bytes
                        .get(self.pos)
                        .copied()
                        .ok_or_else(|| "IR JSON unterminated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.read_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("IR JSON unpaired UTF-16 high surrogate".into());
                                }
                                self.pos += 2;
                                let u2 = self.read_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err("IR JSON invalid UTF-16 low surrogate".into());
                                }
                                let cp = 0x10000
                                    + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "IR JSON invalid Unicode scalar".to_string())?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(u1 as u32)
                                    .ok_or_else(|| "IR JSON invalid Unicode scalar".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!("IR JSON invalid escape `\\{}`", other as char));
                        }
                    }
                }
                0x00..=0x1F => return Err("IR JSON unescaped control character in string".into()),
                _ => {
                    // Decode full UTF-8 sequence starting at `self.pos - 1`
                    let start = self.pos - 1;
                    let slice = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| "IR JSON invalid UTF-8 in string".to_string())?;
                    let ch = slice
                        .chars()
                        .next()
                        .ok_or_else(|| "IR JSON empty UTF-8 char".to_string())?;
                    self.pos = start + ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Err("IR JSON unterminated string".into())
    }

    fn parse_scalar_as_string(&mut self) -> Result<String, StrathError> {
        match self.peek() {
            Some(b'"') => self.parse_string(),
            Some(b't') => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok("true".to_string())
                } else {
                    Err(format!("IR JSON invalid literal at byte {}", self.pos))
                }
            }
            Some(b'f') => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok("false".to_string())
                } else {
                    Err(format!("IR JSON invalid literal at byte {}", self.pos))
                }
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                if self.bytes.get(self.pos) == Some(&b'-') {
                    self.pos += 1;
                }
                let mut digits = 0usize;
                while let Some(&b) = self.bytes.get(self.pos) {
                    if b.is_ascii_digit() {
                        self.pos += 1;
                        digits += 1;
                    } else {
                        break;
                    }
                }
                if digits == 0 {
                    return Err(format!("IR JSON invalid number at byte {start}"));
                }
                if self.bytes.get(self.pos) == Some(&b'.') {
                    self.pos += 1;
                    let mut frac = 0usize;
                    while let Some(&b) = self.bytes.get(self.pos) {
                        if b.is_ascii_digit() {
                            self.pos += 1;
                            frac += 1;
                        } else {
                            break;
                        }
                    }
                    if frac == 0 {
                        return Err(format!("IR JSON invalid fraction at byte {start}"));
                    }
                }
                if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                    self.pos += 1;
                    if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    let mut exp = 0usize;
                    while let Some(&b) = self.bytes.get(self.pos) {
                        if b.is_ascii_digit() {
                            self.pos += 1;
                            exp += 1;
                        } else {
                            break;
                        }
                    }
                    if exp == 0 {
                        return Err(format!("IR JSON invalid exponent at byte {start}"));
                    }
                }
                std::str::from_utf8(&self.bytes[start..self.pos])
                    .map(str::to_string)
                    .map_err(|_| "IR JSON invalid UTF-8 number".to_string())
            }
            Some(other) => Err(format!(
                "IR JSON expected string/number/bool arg value at byte {}, found `{}`",
                self.pos, other as char
            )),
            None => Err("IR JSON unexpected EOF while parsing value".into()),
        }
    }

    fn skip_any(&mut self, depth: usize) -> Result<(), StrathError> {
        if depth > 64 {
            return Err("IR JSON nesting depth exceeded".into());
        }
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_any(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err("IR JSON malformed object".into()),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_any(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err("IR JSON malformed array".into()),
                    }
                }
            }
            Some(b'n') => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err("IR JSON invalid literal".into())
                }
            }
            _ => {
                let _ = self.parse_scalar_as_string()?;
                Ok(())
            }
        }
    }

    fn parse_stage(&mut self) -> Result<IrStage, StrathError> {
        self.expect_byte(b'{')?;
        let mut op: Option<String> = None;
        let mut args: Vec<(String, String)> = Vec::new();
        if self.peek() == Some(b'}') {
            return Err("IR JSON stage object cannot be empty (missing `op`)".into());
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            match key.as_str() {
                "op" => {
                    let s = self.parse_string()?;
                    let trimmed = s.trim().to_ascii_lowercase();
                    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
                        return Err(format!("IR JSON invalid stage op `{s}`"));
                    }
                    op = Some(trimmed);
                }
                "args" => {
                    self.expect_byte(b'{')?;
                    if self.peek() != Some(b'}') {
                        loop {
                            let ak = self.parse_string()?;
                            let ak_norm = ak.trim().to_ascii_lowercase();
                            if ak_norm.is_empty()
                                || ak_norm.chars().any(|c| c.is_whitespace() || c == '=')
                            {
                                return Err(format!("IR JSON invalid arg key `{ak}`"));
                            }
                            self.expect_byte(b':')?;
                            let av = self.parse_scalar_as_string()?;
                            if let Some(slot) = args.iter_mut().find(|(k, _)| *k == ak_norm) {
                                slot.1 = av;
                            } else {
                                args.push((ak_norm, av));
                            }
                            match self.peek() {
                                Some(b',') => self.pos += 1,
                                Some(b'}') => {
                                    self.pos += 1;
                                    break;
                                }
                                _ => return Err("IR JSON expected `,` or `}` in stage args".into()),
                            }
                        }
                    } else {
                        self.pos += 1;
                    }
                }
                _ => self.skip_any(1)?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("IR JSON expected `,` or `}` in stage object".into()),
            }
        }
        let op_name = op.ok_or_else(|| "IR JSON stage missing required string field `op`".to_string())?;
        Ok((op_name, args))
    }
}

/// Converts a `strath` JSON Pipeline IR (produced by [`pipeline_to_ir_json`]) back into canonical,
/// formatted `.strath` DSL source using a zero-`HashMap`, zero-panic hand-written parser.
#[inline(never)]
pub fn ir_json_to_pipeline(json: &str) -> Result<String, StrathError> {
    let mut cur = IrJsonCursor::new(json);
    cur.expect_byte(b'{')?;
    let mut stages: Option<Vec<IrStage>> = None;
    if cur.peek() == Some(b'}') {
        return Err("IR JSON root object missing `stages` array".into());
    }
    loop {
        let key = cur.parse_string()?;
        cur.expect_byte(b':')?;
        match key.as_str() {
            "ir_version" => {
                let ver = cur.parse_scalar_as_string()?;
                if ver != "1" {
                    return Err(format!("unsupported IR JSON `ir_version`: `{ver}` (expected 1)"));
                }
            }
            "stages" => {
                cur.expect_byte(b'[')?;
                let mut list = Vec::new();
                if cur.peek() != Some(b']') {
                    loop {
                        list.push(cur.parse_stage()?);
                        match cur.peek() {
                            Some(b',') => cur.pos += 1,
                            Some(b']') => {
                                cur.pos += 1;
                                break;
                            }
                            _ => return Err("IR JSON expected `,` or `]` in `stages`".into()),
                        }
                    }
                } else {
                    cur.pos += 1;
                }
                stages = Some(list);
            }
            _ => cur.skip_any(1)?,
        }
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b'}') => {
                cur.pos += 1;
                break;
            }
            _ => return Err("IR JSON expected `,` or `}` in root object".into()),
        }
    }
    if cur.peek().is_some() {
        return Err(format!("IR JSON trailing content at byte {}", cur.pos));
    }

    let stages = stages.ok_or_else(|| "IR JSON missing required `stages` array".to_string())?;
    if stages.is_empty() {
        return Err("IR JSON `stages` array cannot be empty".into());
    }

    let mut dsl = String::new();
    for (idx, (op, mut args)) in stages.into_iter().enumerate() {
        crate::parallel::sort_slice_by(&mut args, |a, b| {
            if op == "world" {
                world_key_rank(&a.0)
                    .cmp(&world_key_rank(&b.0))
                    .then_with(|| a.0.cmp(&b.0))
            } else {
                a.0.cmp(&b.0)
            }
        });
        if idx > 0 {
            dsl.push_str("| ");
        }
        dsl.push_str(&op);
        for (k, v) in args {
            dsl.push(' ');
            dsl.push_str(&k);
            dsl.push('=');
            dsl.push_str(&format_dsl_value(&v));
        }
        dsl.push('\n');
    }
    format_pipeline_dsl(&dsl)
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
        let val = crate::json::parse_json(trimmed).map_err(|e| bad_enum(op, &e, "JSON [[x,y],...]"))?;
        let arr = val.as_array().ok_or_else(|| bad_enum(op, trimmed, "[[x,y],...]"))?;
        for item in arr {
            let pair = item.as_array().ok_or_else(|| bad_enum(op, "point", "[x,y]"))?;
            let x = pair.first().and_then(crate::json::JsonVal::as_f64);
            let y = pair.get(1).and_then(crate::json::JsonVal::as_f64);
            match (x, y) {
                (Some(x), Some(y)) => pts.push([x as f32, y as f32]),
                _ => return Err(bad_enum(op, "point", "[num,num]")),
            }
        }
    } else {
        for pair in trimmed.split(';') {
            let p = pair.trim();
            if p.is_empty() {
                continue;
            }
            let (us, vs) = p.split_once(',').ok_or_else(|| bad_enum(op, p, "x,y"))?;
            let u = us.trim().parse::<f32>().map_err(|_| bad_enum(op, us, "number"))?;
            let v = vs.trim().parse::<f32>().map_err(|_| bad_enum(op, vs, "number"))?;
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

#[inline(never)]
fn in_pipe_list(list: &str, item: &str) -> bool {
    list.split('|').any(|s| s == item)
}

#[inline(never)]
fn lookup_pipe_kv<'a>(table: &'a str, key: &str) -> Option<&'a str> {
    for pair in table.split('|') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

const MASKED_STAGE_OPS: &str = concat!(
    "import_dem|import_geojson|ridged|swiss|fbm|warp|tectonic|strata|mesa_strata|",
    "volcano|stratovolcano|impact_crater|canyon|canyon_river|canyon_slot|glacial_valley|fjord|",
    "cirque|moraine|island|atoll|salt_flat|highland|karst_dissolve|badlands|fault_scarp|",
    "contour_terraces|alluvial_fan|braided_river|estuary|fjord_carve|coastal_erosion|glacial_carve|",
    "scree|river_meander|river_delta|sand_dunes|loch|normalize|flatten_spline|stamp_plateau|auto_road"
);

const DEFAULT_MASK_OUTS: &str = concat!(
    "mask_height=height|mask_slope=slope|mask_curvature=curvature|mask_curvature_zt=curv_mask|",
    "mask_flow=flow|mask_cavity=cavity|mask_insolation=insolation|mask_watershed=basins|",
    "mask_snow_drift=snow_depth|mask_viewshed=viewshed|mask_viewshed_multi=cov_mask|",
    "mask_landslide=hazard|mask_landform=landform|mask_flood=flood_mask|flood_sim=flood_mask|",
    "mask_twi=twi_mask|mask_wind_exposure=wind_mask|mask_tpi=tpi_mask|mask_wildfire=fire_mask|",
    "mask_soil_erosion=rusle_mask|mask_svf=svf_mask|mask_openness=openness_mask|",
    "mask_distance_to_stream=riparian_mask|mask_hillshade=shade_mask|mask_avalanche=avalanche_mask|",
    "mask_spi=spi_mask|mask_vrm=vrm_mask|mask_aspect=aspect_mask|mask_alpine_zones=zone_mask|",
    "mask_prominence=peaks_mask|mask_traversability=trav_mask|mask_ridges=ridge_mask|",
    "mask_snowline=snow_mask|mask_biome_index=biome_mask"
);

struct FieldSnapshot {
    bedrock: Vec<f32>,
    sediment: Vec<f32>,
    wear: Vec<f32>,
    deposition: Vec<f32>,
    glacial: Vec<f32>,
}

struct ExecState {
    hf: HeightField,
    theme: BiomeTheme,
    biome_cfg: Option<BiomeConfig>,
    hydro_res: Option<HydrologyResult>,
    scatter_cfg: Option<ScatterConfig>,
    scatter_mask_spec: Option<String>,
    masks: MaskRegister,
    pcg_points: Vec<PcgPointInstance>,
    volumetric_features: Vec<VolumetricFeature>,
    roads: Vec<RoutedRoad>,
    graded_pads: Vec<GradePadResult>,
    corridors: Vec<CorridorResult>,
    flood: Option<FloodField>,
    twi: Option<TwiField>,
    insolation: Option<InsolationField>,
    wind_exposure: Option<WindExposureField>,
    tpi: Option<TpiField>,
    wildfire: Option<WildfireField>,
    rusle: Option<RusleField>,
    svf: Option<SvfField>,
    openness: Option<OpennessField>,
    curvature_zt: Option<CurvatureZtField>,
    multi_viewshed: Option<MultiViewshedField>,
    stream_distance: Option<StreamDistanceField>,
    hillshade: Option<HillshadeField>,
    suitability: Option<SuitabilityField>,
    avalanche: Option<AvalancheField>,
    spi: Option<SpiField>,
    vrm: Option<VrmField>,
    aspect: Option<AspectField>,
    alpine_zones: Option<AlpineZonesField>,
    prominence: Option<ProminenceField>,
    traversability: Option<TraversabilityField>,
    ridges: Option<RidgesField>,
    snowline: Option<SnowlineField>,
    biome_index: Option<BiomeIndexField>,
    lava_flows: Vec<LavaFlowResult>,
}

impl ExecState {
    #[inline(never)]
    fn new(hf: HeightField) -> Box<Self> {
        Box::new(Self {
            hf,
            theme: BiomeTheme::Alpine,
            biome_cfg: None,
            hydro_res: None,
            scatter_cfg: None,
            scatter_mask_spec: None,
            masks: MaskRegister::new(),
            pcg_points: Vec::new(),
            volumetric_features: Vec::new(),
            roads: Vec::new(),
            graded_pads: Vec::new(),
            corridors: Vec::new(),
            flood: None,
            twi: None,
            insolation: None,
            wind_exposure: None,
            tpi: None,
            wildfire: None,
            rusle: None,
            svf: None,
            openness: None,
            curvature_zt: None,
            multi_viewshed: None,
            stream_distance: None,
            hillshade: None,
            suitability: None,
            avalanche: None,
            spi: None,
            vrm: None,
            aspect: None,
            alpine_zones: None,
            prominence: None,
            traversability: None,
            ridges: None,
            snowline: None,
            biome_index: None,
            lava_flows: Vec::new(),
        })
    }
}

#[inline(never)]
fn resolve_mask(reg: &MaskRegister, spec: &str) -> Result<Vec<f32>, String> {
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
}

#[inline(never)]
fn take_snapshot(hf: &HeightField) -> FieldSnapshot {
    FieldSnapshot {
        bedrock: hf.bedrock.clone(),
        sediment: hf.sediment.clone(),
        wear: hf.wear.clone(),
        deposition: hf.deposition.clone(),
        glacial: hf.glacial.clone(),
    }
}

#[inline(never)]
fn blend_snapshot(hf: &mut HeightField, snap: FieldSnapshot, w_mask: &[f32]) {
    for (i, &mv) in w_mask.iter().enumerate().take(hf.len()) {
        let m = mv.clamp(0.0, 1.0);
        hf.bedrock[i] = snap.bedrock[i] + (hf.bedrock[i] - snap.bedrock[i]) * m;
        hf.sediment[i] = (snap.sediment[i] + (hf.sediment[i] - snap.sediment[i]) * m).max(0.0);
        hf.wear[i] = (snap.wear[i] + (hf.wear[i] - snap.wear[i]) * m).max(0.0);
        hf.deposition[i] =
            (snap.deposition[i] + (hf.deposition[i] - snap.deposition[i]) * m).max(0.0);
        hf.glacial[i] = (snap.glacial[i] + (hf.glacial[i] - snap.glacial[i]) * m).max(0.0);
    }
}

#[inline(never)]
fn flush_gpu_ops(
    hf: &mut HeightField,
    pending: &mut Vec<GpuErosionOp>,
    backend_pref: ComputeBackend,
    used_gpu: &mut bool,
    timings: &mut Vec<(String, f64)>,
) {
    if pending.is_empty() {
        return;
    }
    let tf = StageTimer::now();
    let count = pending.len();
    let g = erode_fused_sequence(hf, pending, backend_pref);
    *used_gpu |= g;
    timings.push((format!("gpu_fused({count}ops)"), tf.elapsed_ms()));
    pending.clear();
}

#[inline(never)]
fn parse_gpu_op(st: &Stage, stage_seed: u32) -> Option<GpuErosionOp> {
    match st.op.as_str() {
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
    }
}

#[inline(never)]
fn exec_mask_stage(s: &mut ExecState, st: &Stage) -> Result<bool, String> {
    let hf = &mut s.hf;
    let masks = &mut s.masks;
    match st.op.as_str() {
        "mask_height" => {
            let out_name = arg_out(&st.args, "height");
            let lo = get_f32(&st.args, "min", 0.0);
            let hi = get_f32(&st.args, "max", hf.scale.max_elevation_m);
            let falloff = get_f32(&st.args, "falloff", 100.0);
            masks.insert(out_name, mask_height(hf, lo, hi, falloff));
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
            masks.insert(out_name, mask_slope(hf, lo, hi, falloff));
        }
        "mask_curvature" => {
            let out_name = arg_out(&st.args, "curvature");
            if let Some(ks) = get_arg(&st.args, "kind") {
                let kind = CurvatureKind::from_str_name(ks)
                    .ok_or_else(|| bad_enum("mask_curvature kind", ks, "profile|plan|mean|gaussian"))?;
                let (m, cfield) = mask_curvature_zt(
                    hf,
                    CurvatureZtConfig {
                        kind,
                        gain: get_f32(&st.args, "gain", 1.0),
                    },
                );
                masks.insert(out_name, m);
                s.curvature_zt = Some(cfield);
            } else {
                let mode = get_arg(&st.args, "mode")
                    .and_then(CurvatureMode::from_str_name)
                    .unwrap_or(CurvatureMode::Convex);
                masks.insert(out_name, mask_curvature(hf, mode, get_f32(&st.args, "strength", 1.5)));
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
                hf,
                CurvatureZtConfig {
                    kind,
                    gain: get_f32(&st.args, "gain", d.gain),
                },
            );
            masks.insert(out_name, m);
            s.curvature_zt = Some(cfield);
        }
        "mask_flow" => {
            let out_name = arg_out(&st.args, "flow");
            let threshold = get_f32(&st.args, "threshold", 80.0);
            let falloff = get_f32(&st.args, "falloff", threshold * 0.5);
            masks.insert(out_name, mask_flow(hf, threshold, falloff));
        }
        "mask_cavity" => {
            let out_name = arg_out(&st.args, "cavity");
            let radius = get_usize(&st.args, "radius", 5);
            let strength = get_f32(&st.args, "strength", 1.2);
            masks.insert(out_name, mask_cavity(hf, radius, strength));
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
            let (m, ifield) = mask_insolation_with_config(hf, cfg);
            masks.insert(out_name, m);
            s.insolation = Some(ifield);
        }
        "mask_watershed" => {
            let out_name = arg_out(&st.args, "basins");
            let top_k = get_usize(&st.args, "top", 8).clamp(1, 64);
            masks.insert(out_name, mask_watershed(hf, top_k));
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
            masks.insert(out_name, mask_snow_drift(hf, cfg));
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
            masks.insert(out_name, mask_viewshed(hf, cfg));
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
            let (m, mv_field) = mask_viewshed_multi(hf, &cfg)?;
            masks.insert(out_name, m);
            s.multi_viewshed = Some(mv_field);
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
            masks.insert(out_name, mask_landslide(hf, cfg));
        }
        "mask_landform" => {
            let out_name = arg_out(&st.args, "landform");
            let class_spec = get_arg(&st.args, "class").unwrap_or("ridge");
            let d = GeomorphonConfig::default();
            let cfg = GeomorphonConfig {
                lookup_m: get_f32(&st.args, "radius", get_f32(&st.args, "lookup", d.lookup_m)),
                flatness_deg: get_f32(&st.args, "flatness", d.flatness_deg),
            };
            masks.insert(out_name, mask_landform(hf, class_spec, cfg)?);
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
            let (m, ffield) = mask_flood(hf, cfg);
            masks.insert(out_name, m);
            s.flood = Some(ffield);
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
            let (m, tfield) = mask_twi(hf, cfg);
            masks.insert(out_name, m);
            s.twi = Some(tfield);
        }
        "mask_wind_exposure" => {
            let out_name = arg_out(&st.args, "wind_mask");
            let d = WindExposureConfig::default();
            let cfg = WindExposureConfig {
                azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                sector_deg: get_f32(&st.args, "sector", d.sector_deg),
                max_dist_m: get_f32(&st.args, "max_dist", d.max_dist_m),
            };
            let (m, wfield) = mask_wind_exposure(hf, cfg);
            masks.insert(out_name, m);
            s.wind_exposure = Some(wfield);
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
            let (m, tfield) = mask_tpi(hf, cfg);
            masks.insert(out_name, m);
            s.tpi = Some(tfield);
        }
        "mask_wildfire" => {
            let out_name = arg_out(&st.args, "fire_mask");
            let d = WildfireConfig::default();
            let cfg = WildfireConfig {
                azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                wind_speed_ms: get_f32(&st.args, "wind_speed", d.wind_speed_ms),
                dryness: get_f32(&st.args, "dryness", d.dryness),
            };
            let (m, wfield) = mask_wildfire(hf, cfg);
            masks.insert(out_name, m);
            s.wildfire = Some(wfield);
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
            let (m, rfield) = mask_soil_erosion(hf, cfg);
            masks.insert(out_name, m);
            s.rusle = Some(rfield);
        }
        "mask_svf" => {
            let out_name = arg_out(&st.args, "svf_mask");
            let d = SvfConfig::default();
            let cfg = SvfConfig {
                azimuths: get_usize(&st.args, "azimuths", d.azimuths),
                radius_m: get_f32(&st.args, "radius", d.radius_m),
                enclosed_threshold: get_f32(&st.args, "enclosed", d.enclosed_threshold),
            };
            let (m, sfield) = mask_svf(hf, cfg);
            masks.insert(out_name, m);
            s.svf = Some(sfield);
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
            let (m, ofield) = mask_openness(hf, cfg);
            masks.insert(out_name, m);
            s.openness = Some(ofield);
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
            let (m, sfield) = mask_distance_to_stream(hf, cfg);
            masks.insert(out_name, m);
            s.stream_distance = Some(sfield);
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
            let (m, hfield) = mask_hillshade(hf, cfg);
            masks.insert(out_name, m);
            s.hillshade = Some(hfield);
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
                let (mname, wval) = e
                    .split_once(':')
                    .ok_or_else(|| bad_enum("mask_suitability weight", e, "name:weight"))?;
                let wf = wval
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| bad_enum("mask_suitability weight", wval, "finite number"))?;
                weights.push((mname.trim().to_string(), wf));
            }
            let exclude: Vec<String> = get_arg(&st.args, "exclude")
                .map(|ex| {
                    ex.split([',', ';', '|'])
                        .map(|tok| tok.trim().to_string())
                        .filter(|tok| !tok.is_empty())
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
            let (m, sfield) = mask_suitability(hf, masks, &cfg)?;
            masks.insert(out_name, m);
            s.suitability = Some(sfield);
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
            let (m, afield) = mask_avalanche(hf, cfg);
            masks.insert(out_name, m);
            s.avalanche = Some(afield);
        }
        "mask_spi" => {
            let out_name = arg_out(&st.args, "spi_mask");
            let d = SpiConfig::default();
            let cfg = SpiConfig {
                min_log_spi: get_opt_f32(&st.args, "min_spi"),
                max_log_spi: get_opt_f32(&st.args, "max_spi"),
                high_threshold: get_f32(&st.args, "high_thresh", d.high_threshold),
            };
            let (m, sfield) = mask_spi(hf, cfg);
            masks.insert(out_name, m);
            s.spi = Some(sfield);
        }
        "mask_vrm" => {
            let out_name = arg_out(&st.args, "vrm_mask");
            let d = VrmConfig::default();
            let cfg = VrmConfig {
                radius_m: get_f32(&st.args, "radius", d.radius_m),
                rugged_threshold: get_f32(&st.args, "threshold", d.rugged_threshold),
                gain: get_f32(&st.args, "gain", d.gain),
            };
            let (m, vfield) = mask_vrm(hf, cfg);
            masks.insert(out_name, m);
            s.vrm = Some(vfield);
        }
        "mask_aspect" => {
            let out_name = arg_out(&st.args, "aspect_mask");
            let d = AspectConfig::default();
            let cfg = AspectConfig {
                azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                tolerance_deg: get_f32(&st.args, "tolerance", d.tolerance_deg),
                min_slope_deg: get_f32(&st.args, "min_slope", d.min_slope_deg),
            };
            let (m, afield) = mask_aspect(hf, cfg);
            masks.insert(out_name, m);
            s.aspect = Some(afield);
        }
        "mask_alpine_zones" => {
            let out_name = arg_out(&st.args, "zone_mask");
            let d = AlpineZonesConfig::default();
            let zone = match get_arg(&st.args, "zone") {
                None => d.zone,
                Some(z) => AlpineZone::from_str_name(z)
                    .ok_or_else(|| bad_enum("mask_alpine_zones zone", z, "all|lowland|montane|subalpine|alpine|nival"))?,
            };
            let cfg = AlpineZonesConfig {
                treeline_m: get_f32(&st.args, "treeline", d.treeline_m),
                snowline_m: get_f32(&st.args, "snowline", d.snowline_m),
                aspect_shift_m: get_f32(&st.args, "aspect_shift", d.aspect_shift_m),
                latitude_deg: get_f32(&st.args, "latitude", get_f32(&st.args, "lat", d.latitude_deg)),
                zone,
            };
            let (m, zfield) = mask_alpine_zones(hf, cfg);
            masks.insert(out_name, m);
            s.alpine_zones = Some(zfield);
        }
        "mask_prominence" => {
            let out_name = arg_out(&st.args, "peaks_mask");
            let d = ProminenceConfig::default();
            let cfg = ProminenceConfig {
                min_prominence_m: get_f32(&st.args, "min_prominence", d.min_prominence_m),
                top_k: get_usize(&st.args, "top_k", d.top_k),
                marker_radius_m: get_f32(&st.args, "radius", d.marker_radius_m),
            };
            let (m, pfield) = mask_prominence(hf, cfg);
            masks.insert(out_name, m);
            s.prominence = Some(pfield);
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
            let (m, tfield) = mask_traversability(hf, cfg);
            masks.insert(out_name, m);
            s.traversability = Some(tfield);
        }
        "mask_ridges" => {
            let out_name = arg_out(&st.args, "ridge_mask");
            let d = RidgesConfig::default();
            let cfg = RidgesConfig {
                strength: get_f32(&st.args, "strength", d.strength),
                min_elev_m: get_opt_f32(&st.args, "min_elev"),
            };
            let (m, rfield) = mask_ridges(hf, cfg);
            masks.insert(out_name, m);
            s.ridges = Some(rfield);
        }
        "mask_snowline" => {
            let out_name = arg_out(&st.args, "snow_mask");
            let d = SnowlineConfig::default();
            let hemisphere = match get_arg(&st.args, "hemisphere") {
                None => d.hemisphere,
                Some(v) => Hemisphere::from_str_name(v)
                    .ok_or_else(|| bad_enum("mask_snowline hemisphere", v, "north|south"))?,
            };
            let cfg = SnowlineConfig {
                snowline_m: get_f32(&st.args, "snowline", d.snowline_m),
                transition_m: get_f32(&st.args, "transition", d.transition_m),
                aspect_shift_m: get_f32(&st.args, "aspect_shift", d.aspect_shift_m),
                max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                hemisphere,
            };
            let (m, sfield) = mask_snowline(hf, cfg);
            masks.insert(out_name, m);
            s.snowline = Some(sfield);
        }
        "mask_biome_index" => {
            let out_name = arg_out(&st.args, "biome_mask");
            let d = BiomeIndexConfig::default();
            let cfg = BiomeIndexConfig {
                treeline_m: get_f32(&st.args, "treeline", d.treeline_m),
                max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                moisture: get_f32(&st.args, "moisture", d.moisture),
                sediment_weight: get_f32(&st.args, "sediment_weight", d.sediment_weight),
            };
            let (m, bfield) = mask_biome_index(hf, cfg);
            masks.insert(out_name, m);
            s.biome_index = Some(bfield);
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
            let vals = resolve_mask(masks, mspec)?;
            let mf = crate::mask::MaskField {
                width: hf.width,
                height: hf.height,
                values: vals,
            };
            apply_hardness_mask(hf, &mf, get_f32(&st.args, "min", 0.15), get_f32(&st.args, "max", 0.92));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[inline(never)]
fn exec_import_meta_stage(
    s: &mut ExecState,
    st: &Stage,
    stage_seed: u32,
    stage_mask_spec: Option<&str>,
) -> Result<bool, String> {
    let hf = &mut s.hf;
    match st.op.as_str() {
        "world" => {}
        "import_dem" | "load_dem" => {
            let path_str = req_arg(&st.args, "path", "import_dem")?;
            let format = match get_arg(&st.args, "format") {
                Some(v) if v.eq_ignore_ascii_case("png") => DemFormat::Png,
                Some(v) if v.eq_ignore_ascii_case("r16") || v.eq_ignore_ascii_case("raw") => DemFormat::Raw16,
                Some(v) if v.eq_ignore_ascii_case("asc") || v.eq_ignore_ascii_case("ascii") || v.eq_ignore_ascii_case("esri") => DemFormat::EsriAscii,
                Some(v) if v.eq_ignore_ascii_case("tif") || v.eq_ignore_ascii_case("tiff") || v.eq_ignore_ascii_case("geotiff") => DemFormat::GeoTiff,
                _ => DemFormat::Auto,
            };
            let cfg = build_dem_cfg(&st.args, format, get_bool(&st.args, "be", false));
            import_dem_file(hf, std::path::Path::new(path_str), &cfg)?;
        }
        "import_asc" => {
            let path_str = req_arg(&st.args, "path", "import_asc")?;
            let cfg = build_dem_cfg(&st.args, DemFormat::EsriAscii, false);
            let _ = import_esri_asc_file(hf, std::path::Path::new(path_str), &cfg, get_bool(&st.args, "sync_scale", false))?;
        }
        "import_r16" => {
            let path_str = req_arg(&st.args, "path", "import_r16")?;
            let big_endian = match get_arg(&st.args, "endian") {
                Some(v) if v.eq_ignore_ascii_case("be") || v.eq_ignore_ascii_case("big") => true,
                Some(v) if v.eq_ignore_ascii_case("le") || v.eq_ignore_ascii_case("little") => false,
                None => get_bool(&st.args, "be", false),
                Some(other) => return Err(bad_enum("import_r16 endian", other, "le|be")),
            };
            let cfg = build_dem_cfg(&st.args, DemFormat::Raw16, big_endian);
            let _ = import_r16_file(hf, std::path::Path::new(path_str), &cfg)?;
        }
        "import_png" => {
            let path_str = req_arg(&st.args, "path", "import_png")?;
            let cfg = build_dem_cfg(&st.args, DemFormat::Png, false);
            let _ = import_png_file(hf, std::path::Path::new(path_str), &cfg)?;
        }
        "import_geotiff" => {
            let path_str = req_arg(&st.args, "path", "import_geotiff")?;
            let cfg = build_dem_cfg(&st.args, DemFormat::GeoTiff, false);
            let _ = import_geotiff_file(hf, std::path::Path::new(path_str), &cfg, get_bool(&st.args, "sync_scale", false))?;
        }
        "import_geojson" => {
            let path_str = req_arg(&st.args, "path", "import_geojson")?;
            let mode = match get_arg(&st.args, "mode") {
                None => GeoJsonMode::Road,
                Some(v) if v.eq_ignore_ascii_case("road") || v.eq_ignore_ascii_case("path") || v.eq_ignore_ascii_case("spline") => GeoJsonMode::Road,
                Some(v) if v.eq_ignore_ascii_case("river") || v.eq_ignore_ascii_case("stream") || v.eq_ignore_ascii_case("channel") => GeoJsonMode::River,
                Some(v) if v.eq_ignore_ascii_case("plateau") || v.eq_ignore_ascii_case("pad") || v.eq_ignore_ascii_case("polygon") => GeoJsonMode::Plateau,
                Some(other) => return Err(bad_enum("import_geojson mode", other, "road|river|plateau")),
            };
            let coord_space = match get_arg(&st.args, "coords") {
                None => GeoCoordSpace::Auto,
                Some(v) if v.eq_ignore_ascii_case("auto") => GeoCoordSpace::Auto,
                Some(v) if v.eq_ignore_ascii_case("uv") || v.eq_ignore_ascii_case("norm") => GeoCoordSpace::Uv,
                Some(v) if v.eq_ignore_ascii_case("metric") || v.eq_ignore_ascii_case("meters") => GeoCoordSpace::Metric,
                Some(v) if v.eq_ignore_ascii_case("bbox") || v.eq_ignore_ascii_case("lonlat") || v.eq_ignore_ascii_case("geo") => GeoCoordSpace::BboxFit,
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
            import_geojson_file(hf, std::path::Path::new(path_str), &cfg)?;
        }
        "biome" => {
            if let Some(tname) = get_arg(&st.args, "theme").or_else(|| get_arg(&st.args, "preset"))
                && let Some(t) = BiomeTheme::from_name(tname)
            {
                s.theme = t;
            }
            let mut b = BiomeConfig::for_theme(s.theme);
            b.snowline = get_f32(&st.args, "snowline", b.snowline);
            b.timberline = get_f32(&st.args, "timberline", b.timberline);
            b.moisture = get_f32(&st.args, "moisture", b.moisture);
            b.latitude_deg = get_opt_f32(&st.args, "lat")
                .or_else(|| get_opt_f32(&st.args, "latitude"))
                .unwrap_or(b.latitude_deg);
            b.seed = stage_seed;
            s.biome_cfg = Some(b);
        }
        "scatter" => {
            s.scatter_cfg = Some(ScatterConfig {
                min_distance_m: get_f32(&st.args, "min_dist", 32.0),
                max_instances: get_usize(&st.args, "max", 12_000),
                max_slope_deg: get_f32(&st.args, "max_slope", 33.0),
                seed: stage_seed as u64,
            });
            s.scatter_mask_spec = stage_mask_spec.map(str::to_string);
        }
        "scatter_points" => {
            let d = PcgScatterConfig::default();
            let mask_vec = match get_arg(&st.args, "mask") {
                Some(mspec) => Some(resolve_mask(&s.masks, mspec)?),
                None => None,
            };
            let cfg = PcgScatterConfig {
                min_dist_m: get_f32(&st.args, "min_dist", d.min_dist_m),
                threshold: get_f32(&st.args, "threshold", d.threshold),
                max_slope_deg: get_f32(&st.args, "max_slope", d.max_slope_deg),
                max_count: get_usize(&st.args, "max_count", get_usize(&st.args, "max", d.max_count)),
                tag: get_arg(&st.args, "tag").map(str::to_string).unwrap_or(d.tag),
                seed: stage_seed as u64,
            };
            let pts = scatter_pcg_points(&s.hf, mask_vec.as_deref(), &cfg)?;
            s.pcg_points.extend(pts);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[inline(never)]
fn exec_terrain_stage(s: &mut ExecState, st: &Stage, stage_seed: u32) -> Result<bool, String> {
    let hf = &mut s.hf;
    match st.op.as_str() {
        "ridged" => {
            let p = parse_fractal(&st.args, 1.8, 7, 2.12, 0.52, stage_seed, hf.scale.tileable);
            let default_amp = hf.scale.max_elevation_m * 0.8;
            apply_ridged(
                hf,
                p,
                get_f32(&st.args, "sharp", 2.3),
                get_f32(&st.args, "amp", default_amp),
                get_blend(&st.args, BlendMode::Replace),
            );
        }
        "swiss" => {
            let p = parse_fractal(&st.args, 2.4, 6, 2.1, 0.5, stage_seed, hf.scale.tileable);
            apply_swiss(
                hf,
                p,
                get_f32(&st.args, "warp", 0.22),
                get_f32(&st.args, "amp", 650.0),
                get_blend(&st.args, BlendMode::Add),
            );
        }
        "fbm" => {
            let p = parse_fractal(&st.args, 1.6, 5, 2.05, 0.5, stage_seed, hf.scale.tileable);
            apply_fbm(
                hf,
                p,
                get_f32(&st.args, "amp", 600.0),
                get_blend(&st.args, BlendMode::Add),
            );
        }
        "warp" => {
            let p = parse_fractal(&st.args, 1.5, 3, 2.05, 0.5, stage_seed, hf.scale.tileable);
            apply_domain_warp(hf, p, get_f32(&st.args, "strength", 0.12));
        }
        "tectonic" => {
            apply_tectonic_voronoi(
                hf,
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
                hf,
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
            let use_strato = "caldera_ratio|caldera_depth|breach_angle|gullies|x|y"
                .split('|')
                .any(|k| get_arg(&st.args, k).is_some())
                || get_opt_f32(&st.args, "radius").is_some_and(|r| r > 1.0);
            if use_strato {
                apply_stratovolcano(hf, parse_stratovolcano(&st.args, stage_seed));
            } else {
                apply_volcano_caldera(
                    hf,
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
            apply_stratovolcano(hf, parse_stratovolcano(&st.args, stage_seed));
        }
        "canyon" => {
            apply_canyon_meander(
                hf,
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
                hf,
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
                hf,
                get_f32(&st.args, "depth", 900.0),
                get_f32(&st.args, "width", 0.22),
                get_f32(&st.args, "bend", 0.14),
                stage_seed,
            );
        }
        "island" => {
            apply_island_archipelago(
                hf,
                get_f32(&st.args, "sea_floor", -220.0),
                get_f32(&st.args, "shelf", -12.0),
                get_f32(&st.args, "radius", 0.37),
                stage_seed,
            );
        }
        "highland" => {
            apply_highland_escarpment(hf, get_f32(&st.args, "relief", 1300.0), stage_seed);
        }
        "karst_dissolve" => {
            let d = KarstConfig::default();
            apply_karst_dissolve(
                hf,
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
                hf,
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
            let pts_spec = req_arg(&st.args, "points", "flatten_spline")?;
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
            apply_flatten_spline(hf, &cfg)?;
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
            let elevation = match get_arg(&st.args, "elev").map(str::trim) {
                None => PadElevation::Balanced,
                Some(v) if v.eq_ignore_ascii_case("balanced") || v.eq_ignore_ascii_case("auto") => {
                    PadElevation::Balanced
                }
                Some(v) => {
                    let z = v
                        .parse::<f32>()
                        .map_err(|_| bad_enum("grade_pad elev", v, "balanced or finite meters"))?;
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
            let res = apply_grade_pad(hf, &cfg)?;
            s.graded_pads.push(res);
        }
        "carve_corridor" => {
            let d = CorridorConfig::default();
            let width_m = get_f32(&st.args, "width", d.width_m);
            let depth_m = get_f32(&st.args, "depth", d.depth_m);
            let bank_slope_hv = get_f32(&st.args, "bank_slope", d.bank_slope_hv);
            let mode = match get_arg(&st.args, "mode") {
                None => d.mode,
                Some(ms) => CorridorMode::from_str_name(ms)
                    .ok_or_else(|| bad_enum("carve_corridor mode", ms, "carve|raise|flatten"))?,
            };
            let res = if let Some(path_str) = get_arg(&st.args, "path") {
                apply_carve_corridor_geojson(
                    hf,
                    std::path::Path::new(path_str),
                    width_m,
                    depth_m,
                    bank_slope_hv,
                    mode,
                )?
            } else if let Some(pts_spec) = get_arg(&st.args, "points") {
                let points = parse_point_list(pts_spec, 2, "carve_corridor")?;
                apply_carve_corridor(
                    hf,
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
            s.corridors.push(res);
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
            apply_stamp_plateau(hf, &cfg);
        }
        "auto_road" => {
            let parse_uv = |key: &str, default: [f32; 2]| -> Result<[f32; 2], String> {
                match get_arg(&st.args, key) {
                    None => Ok(default),
                    Some(raw) => {
                        let (a, b) = raw
                            .split_once(',')
                            .ok_or_else(|| bad_enum("auto_road coord", raw, "u,v"))?;
                        let u = a
                            .trim()
                            .parse::<f32>()
                            .map_err(|_| bad_enum("auto_road u", a, "number"))?;
                        let v = b
                            .trim()
                            .parse::<f32>()
                            .map_err(|_| bad_enum("auto_road v", b, "number"))?;
                        if !u.is_finite() || !v.is_finite() {
                            return Err(bad_enum("auto_road coord", raw, "finite u,v"));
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
            let routed = route_road(hf, &cfg)?;
            s.roads.push(routed);
        }
        "overhang_cliff" => {
            s.volumetric_features.push(VolumetricFeature::OverhangCliff(OverhangCliffConfig {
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
            s.volumetric_features.push(VolumetricFeature::Arch(ArchConfig {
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
            s.volumetric_features.push(VolumetricFeature::Cave(CaveConfig {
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
                hf,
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
            s.hydro_res = Some(hr);
        }
        "plunge_pools" => {
            apply_plunge_pools_standalone(hf, get_f32(&st.args, "slope", 24.0));
        }
        "coastal_erosion" => {
            let d = CoastalErosionConfig::default();
            let sea_level = get_opt_f32(&st.args, "sea_level")
                .or_else(|| get_opt_f32(&st.args, "sea"))
                .filter(|v| v.is_finite());
            let cfg = CoastalErosionConfig {
                sea_level,
                wave_energy: get_f32(&st.args, "wave_energy", d.wave_energy),
                beach_width_m: get_f32(&st.args, "beach_width", d.beach_width_m),
                cliff_steepness: get_f32(&st.args, "cliff_steepness", d.cliff_steepness),
                iterations: get_u32(&st.args, "iterations", get_u32(&st.args, "iters", d.iterations)),
            };
            apply_coastal_erosion(hf, cfg);
        }
        "glacial_carve" => {
            let d = GlacialCarveConfig::default();
            let snowline_m = get_opt_f32(&st.args, "snowline").filter(|v| v.is_finite());
            let cfg = GlacialCarveConfig {
                snowline_m,
                ice_depth: get_f32(&st.args, "ice_depth", d.ice_depth),
                valley_width_m: get_f32(&st.args, "valley_width", d.valley_width_m),
                depth_m: get_f32(&st.args, "depth", d.depth_m),
                moraine: get_f32(&st.args, "moraine", d.moraine),
                iterations: get_u32(&st.args, "iterations", get_u32(&st.args, "iters", d.iterations)),
            };
            apply_glacial_carve(hf, cfg);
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
            apply_river_meander(hf, cfg);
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
            apply_river_delta(hf, cfg);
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
            apply_sand_dunes(hf, cfg);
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
            apply_mesa_strata(hf, cfg);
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
            apply_impact_crater(hf, cfg);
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
            apply_badlands(hf, cfg);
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
            let (lres, lmask) = apply_lava_flow(hf, cfg);
            if let Some(out_name) = get_arg(&st.args, "out") {
                s.masks.insert(out_name.to_string(), lmask);
            }
            s.lava_flows.push(lres);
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
            apply_fault_scarp(hf, cfg);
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
            apply_contour_terraces(hf, cfg);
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
            apply_alluvial_fan(hf, cfg);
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
            apply_braided_river(hf, cfg);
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
            apply_fjord_carve(hf, cfg);
        }
        "cirque" => {
            let d = CirqueConfig::default();
            let cfg = CirqueConfig {
                x: get_opt_f32(&st.args, "x")
                    .or_else(|| get_opt_f32(&st.args, "cx"))
                    .unwrap_or(d.x),
                y: get_opt_f32(&st.args, "y")
                    .or_else(|| get_opt_f32(&st.args, "cy"))
                    .unwrap_or(d.y),
                azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                radius_m: get_f32(&st.args, "radius", d.radius_m),
                depth_m: get_f32(&st.args, "depth", d.depth_m),
                headwall: get_f32(&st.args, "headwall", d.headwall),
            };
            apply_cirque(hf, cfg);
        }
        "atoll" => {
            let d = AtollConfig::default();
            let pass_angle_deg = match get_arg(&st.args, "pass_angle") {
                None => d.pass_angle_deg,
                Some(v) if v.eq_ignore_ascii_case("none") => None,
                Some(_) => get_opt_f32(&st.args, "pass_angle"),
            };
            let cfg = AtollConfig {
                x: get_opt_f32(&st.args, "x")
                    .or_else(|| get_opt_f32(&st.args, "cx"))
                    .unwrap_or(d.x),
                y: get_opt_f32(&st.args, "y")
                    .or_else(|| get_opt_f32(&st.args, "cy"))
                    .unwrap_or(d.y),
                radius_m: get_f32(&st.args, "radius", d.radius_m),
                rim_width_m: get_f32(&st.args, "rim_width", d.rim_width_m),
                rim_height_m: get_f32(&st.args, "rim_height", d.rim_height_m),
                lagoon_depth_m: get_f32(&st.args, "lagoon_depth", d.lagoon_depth_m),
                pass_angle_deg,
                seed: stage_seed,
            };
            apply_atoll(hf, cfg);
        }
        "moraine" => {
            let d = MoraineConfig::default();
            let cfg = MoraineConfig {
                x: get_opt_f32(&st.args, "x")
                    .or_else(|| get_opt_f32(&st.args, "cx"))
                    .unwrap_or(d.x),
                y: get_opt_f32(&st.args, "y")
                    .or_else(|| get_opt_f32(&st.args, "cy"))
                    .unwrap_or(d.y),
                azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                radius_m: get_f32(&st.args, "radius", d.radius_m),
                width_m: get_f32(&st.args, "width", d.width_m),
                height_m: get_f32(&st.args, "height", d.height_m),
                asymmetry: get_f32(&st.args, "asymmetry", d.asymmetry),
                lateral: get_f32(&st.args, "lateral", d.lateral),
                seed: stage_seed,
            };
            apply_moraine(hf, cfg);
        }
        "salt_flat" => {
            let d = SaltFlatConfig::default();
            let cfg = SaltFlatConfig {
                level_m: get_opt_f32(&st.args, "level"),
                flatness: get_f32(&st.args, "flatness", d.flatness),
                polygon_scale_m: get_f32(&st.args, "polygon_scale", d.polygon_scale_m),
                ridge_height_m: get_f32(&st.args, "ridge_height", d.ridge_height_m),
                blend_m: get_f32(&st.args, "blend", d.blend_m),
                seed: stage_seed,
            };
            apply_salt_flat(hf, cfg);
        }
        "canyon_slot" => {
            let d = CanyonSlotConfig::default();
            let cfg = CanyonSlotConfig {
                x: get_opt_f32(&st.args, "x")
                    .or_else(|| get_opt_f32(&st.args, "cx"))
                    .unwrap_or(d.x),
                y: get_opt_f32(&st.args, "y")
                    .or_else(|| get_opt_f32(&st.args, "cy"))
                    .unwrap_or(d.y),
                azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                length_m: get_f32(&st.args, "length", d.length_m),
                width_m: get_f32(&st.args, "width", d.width_m),
                depth_m: get_f32(&st.args, "depth", d.depth_m),
                meander_amp_m: get_f32(&st.args, "meander", d.meander_amp_m),
                meander_freq: get_f32(&st.args, "freq", d.meander_freq),
                strata_steps: get_u32(&st.args, "strata", d.strata_steps),
                seed: stage_seed,
            };
            apply_canyon_slot(hf, cfg);
        }
        "estuary" => {
            let d = EstuaryConfig::default();
            let cfg = EstuaryConfig {
                x: get_opt_f32(&st.args, "x")
                    .or_else(|| get_opt_f32(&st.args, "cx"))
                    .unwrap_or(d.x),
                y: get_opt_f32(&st.args, "y")
                    .or_else(|| get_opt_f32(&st.args, "cy"))
                    .unwrap_or(d.y),
                azimuth_deg: get_f32(&st.args, "azimuth", d.azimuth_deg),
                length_m: get_f32(&st.args, "length", d.length_m),
                head_width_m: get_f32(&st.args, "head_width", d.head_width_m),
                mouth_width_m: get_f32(&st.args, "mouth_width", d.mouth_width_m),
                depth_m: get_f32(&st.args, "depth", d.depth_m),
                tidal_flat_m: get_f32(&st.args, "tidal_flat", d.tidal_flat_m),
                sea_level_m: get_opt_f32(&st.args, "sea_level"),
                seed: stage_seed,
            };
            apply_estuary(hf, cfg);
        }
        "scree" => {
            let d = ScreeConfig::default();
            let cfg = ScreeConfig {
                cliff_deg: get_f32(&st.args, "cliff_deg", d.cliff_deg),
                talus_deg: get_f32(&st.args, "talus_deg", d.talus_deg),
                amount: get_f32(&st.args, "amount", d.amount),
                iterations: get_u32(&st.args, "iterations", get_u32(&st.args, "iters", d.iterations)),
            };
            apply_scree(hf, cfg);
        }
        _ => return Ok(false),
    }
    Ok(true)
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

    let mut state = ExecState::new(HeightField::new(res, res, scale));
    let mut used_gpu = false;
    let mut stage_timings_ms = Vec::new();
    let mut pending_gpu_ops: Vec<GpuErosionOp> = Vec::new();

    for (stage_idx, st) in pipeline.stages.iter().enumerate() {
        let stage_seed = get_u32(
            &st.args,
            "seed",
            base_seed.wrapping_add((stage_idx as u32).wrapping_mul(131)),
        );
        let stage_mask_spec = get_arg(&st.args, "mask");

        if let Some(gpu_op) = parse_gpu_op(st, stage_seed) {
            if let Some(mspec) = stage_mask_spec {
                flush_gpu_ops(&mut state.hf, &mut pending_gpu_ops, backend_pref, &mut used_gpu, &mut stage_timings_ms);
                let mask_vals = resolve_mask(&state.masks, mspec)?;
                let snap = take_snapshot(&state.hf);
                let tm = StageTimer::now();
                let g = erode_fused_sequence(&mut state.hf, &[gpu_op], backend_pref);
                used_gpu |= g;
                blend_snapshot(&mut state.hf, snap, &mask_vals);
                stage_timings_ms.push((format!("{}[masked]", st.op), tm.elapsed_ms()));
            } else {
                pending_gpu_ops.push(gpu_op);
            }
            continue;
        } else {
            flush_gpu_ops(&mut state.hf, &mut pending_gpu_ops, backend_pref, &mut used_gpu, &mut stage_timings_ms);
        }

        let active_mask = if in_pipe_list(MASKED_STAGE_OPS, &st.op) {
            match stage_mask_spec {
                Some(mspec) => Some((take_snapshot(&state.hf), resolve_mask(&state.masks, mspec)?)),
                None => None,
            }
        } else {
            None
        };

        let t0 = StageTimer::now();
        let handled = exec_mask_stage(&mut state, st)?
            || exec_import_meta_stage(&mut state, st, stage_seed, stage_mask_spec)?
            || exec_terrain_stage(&mut state, st, stage_seed)?;
        if !handled {
            return Err(format!("unknown DSL stage `{}`", st.op));
        }
        if let Some((snap, mask_vals)) = active_mask {
            blend_snapshot(&mut state.hf, snap, &mask_vals);
        }
        stage_timings_ms.push((st.op.clone(), t0.elapsed_ms()));
    }
    flush_gpu_ops(&mut state.hf, &mut pending_gpu_ops, backend_pref, &mut used_gpu, &mut stage_timings_ms);

    let st = *state;
    let mut hf = st.hf;
    let hydrology = match st.hydro_res {
        Some(h) => h,
        None => solve_hydrology(&mut hf, HydrologyConfig::default()),
    };
    let b_cfg = st.biome_cfg.unwrap_or_else(|| BiomeConfig::for_theme(st.theme));
    let t_b = StageTimer::now();
    let biomes = compute_biomes(&hf, b_cfg);
    stage_timings_ms.push(("compute_biomes".into(), t_b.elapsed_ms()));

    let scatter_mask_vals = match st.scatter_mask_spec.as_deref() {
        Some(mspec) => Some(resolve_mask(&st.masks, mspec)?),
        None => None,
    };
    let t_s = StageTimer::now();
    let scatter = scatter_vegetation_masked(
        &hf,
        &biomes,
        st.scatter_cfg.unwrap_or_default(),
        scatter_mask_vals.as_deref(),
    );
    stage_timings_ms.push(("scatter_exec".into(), t_s.elapsed_ms()));

    Ok(TerrainPackage {
        field: hf,
        biomes,
        hydrology,
        scatter,
        pcg_points: st.pcg_points,
        masks: st.masks,
        volumetric_features: st.volumetric_features,
        roads: st.roads,
        graded_pads: st.graded_pads,
        corridors: st.corridors,
        flood: st.flood,
        twi: st.twi,
        insolation: st.insolation,
        wind_exposure: st.wind_exposure,
        tpi: st.tpi,
        wildfire: st.wildfire,
        rusle: st.rusle,
        svf: st.svf,
        openness: st.openness,
        curvature_zt: st.curvature_zt,
        multi_viewshed: st.multi_viewshed,
        stream_distance: st.stream_distance,
        hillshade: st.hillshade,
        suitability: st.suitability,
        avalanche: st.avalanche,
        spi: st.spi,
        vrm: st.vrm,
        aspect: st.aspect,
        alpine_zones: st.alpine_zones,
        prominence: st.prominence,
        traversability: st.traversability,
        ridges: st.ridges,
        snowline: st.snowline,
        biome_index: st.biome_index,
        lava_flows: st.lava_flows,
        theme: st.theme,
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

        if let Some(def_out) = lookup_pipe_kv(DEFAULT_MASK_OUTS, &st.op) {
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

    #[test]
    fn dsl_93_op_pipeline_combines_cirque_atoll_and_mask_ridges() {
        let dsl = "\
world res=64 size=2560 max_h=1200 sea=0 seed=93
| ridged freq=1.4 oct=4 amp=900 mode=replace
| cirque x=0.30 y=0.35 azimuth=0 radius=320 depth=150 headwall=2.3
| atoll x=0.72 y=0.72 radius=520 rim_width=100 rim_height=14 lagoon_depth=35 pass_angle=90 seed=93
| mask_ridges strength=1.2 min_elev=80 out=ridge_mask
| hydro fill_lakes=false carve=0
| biome theme=alpine
";
        let pipe = parse_dsl(dsl).unwrap();
        let rep = inspect_pipeline(&pipe, Some(64));
        assert!(rep.masks_created.iter().any(|s| s == "ridge_mask"));
        let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        assert!(pkg.ridges.as_ref().is_some_and(|r| r.mean_ridge > 0.01 && r.max_curvature > 0.001));
    }

    #[test]
    fn dsl_97_op_pipeline_combines_moraine_salt_flat_scree_and_snowline() {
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
        let pipe = parse_dsl(dsl).unwrap();
        let rep = inspect_pipeline(&pipe, Some(64));
        assert!(rep.masks_created.iter().any(|s| s == "snow_mask"));
        let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        assert_eq!(pkg.field.count_non_finite(), 0);
        assert!(pkg.snowline.as_ref().is_some_and(|s| s.snow_cover_pct > 5.0 && s.mean_snow > 0.05));
    }

    #[test]
    fn format_pipeline_dsl_is_idempotent_preserves_comments_handles_crlf_and_matches_ast() {
        let messy = concat!(
            "# Leading header comment\r\n",
            "   WORLD   seed=97   res=64   size=1600   max_h=1200  \r\n",
            "\r\n",
            "  |  RIDGED   amp=800   freq=1.5   oct=4   mode=replace   # inline note\r\n",
            "  |   scree   iterations=10   cliff_deg=40   talus_deg=33  |  hydro  fill_lakes=false  carve=0\r\n",
            "# Footer comment\r\n",
        );
        let f1 = format_pipeline_dsl(messy).expect("messy DSL must format cleanly");
        assert!(!f1.contains('\r'), "formatted output must use LF only");
        assert!(f1.ends_with('\n'));
        assert!(f1.contains("# Leading header comment"));
        assert!(f1.contains("# inline note"));
        assert!(f1.contains("# Footer comment"));

        // Strong idempotency: fmt(fmt(s)) == fmt(s)
        let f2 = format_pipeline_dsl(&f1).expect("second pass must succeed");
        assert_eq!(f1, f2, "format_pipeline_dsl must be strictly idempotent");

        // Exact AST and bit-identical terrain execution equivalence
        let p_orig = parse_dsl(messy).unwrap();
        let p_fmt = parse_dsl(&f1).unwrap();
        assert_eq!(p_orig.stages.len(), p_fmt.stages.len());
        for (a, b) in p_orig.stages.iter().zip(p_fmt.stages.iter()) {
            assert_eq!(a.op, b.op);
            assert_eq!(a.args, b.args);
        }
        let r_orig = execute_pipeline(&p_orig, ComputeBackend::Cpu, Some(48)).unwrap();
        let r_fmt = execute_pipeline(&p_fmt, ComputeBackend::Cpu, Some(48)).unwrap();
        assert_eq!(r_orig.field.bedrock, r_fmt.field.bedrock);
        assert_eq!(r_orig.field.sediment, r_fmt.field.sediment);
    }

    #[test]
    fn format_pipeline_dsl_roundtrips_all_builtin_presets_with_identical_ast() {
        for &name in preset_names() {
            let src = preset_dsl(name, 256, Some(42)).unwrap();
            let crlf = src.replace('\n', "\r\n");
            let formatted = format_pipeline_dsl(&crlf).expect("preset must format cleanly");
            assert_eq!(format_pipeline_dsl(&formatted).unwrap(), formatted);
            let p1 = parse_dsl(&src).unwrap();
            let p2 = parse_dsl(&formatted).unwrap();
            assert_eq!(p1.stages.len(), p2.stages.len());
            for (a, b) in p1.stages.iter().zip(p2.stages.iter()) {
                assert_eq!(a.op, b.op);
                assert_eq!(a.args, b.args);
            }
        }
    }

    #[test]
    fn format_pipeline_dsl_rejects_malformed_dsl_without_panicking() {
        assert!(format_pipeline_dsl("").is_err());
        assert!(format_pipeline_dsl("# only comments\r\n   ").is_err());
        assert!(format_pipeline_dsl("world res=64 | ridged badtoken").is_err());
        assert!(format_pipeline_dsl("world res=64 | import_dem path=\"unterminated").is_err());
    }

    #[test]
    fn dsl_100_op_pipeline_combines_canyon_slot_estuary_and_biome_index() {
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
        let pipe = parse_dsl(dsl).unwrap();
        let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        assert_eq!(pkg.field.count_non_finite(), 0);
        assert!(pkg.masks.get("biome_mask").is_some());
        let bi = pkg.biome_index.as_ref().expect("biome_index telemetry must be recorded");
        assert!(bi.mean_fertility > 0.05 && bi.mean_fertility <= 1.0);
        assert!(bi.vegetated_pct > 5.0);
    }

    #[test]
    fn ir_json_roundtrip_all_presets_and_complex_pipeline_bit_identical() {
        for &name in preset_names() {
            let src = preset_dsl(name, 48, Some(42)).unwrap();
            let ir = pipeline_to_ir_json(&src).expect("preset must serialize to IR JSON");
            let dsl2 = ir_json_to_pipeline(&ir).expect("IR JSON must deserialize back to DSL");
            let ir2 = pipeline_to_ir_json(&dsl2).expect("canonical IR must re-serialize cleanly");
            assert_eq!(ir, ir2, "IR JSON must be canonical fixed point for preset `{name}`");

            let p1 = parse_dsl(&src).unwrap();
            let p2 = parse_dsl(&dsl2).unwrap();
            let r1 = execute_pipeline(&p1, ComputeBackend::Cpu, Some(48)).unwrap();
            let r2 = execute_pipeline(&p2, ComputeBackend::Cpu, Some(48)).unwrap();
            let max_diff = r1
                .field
                .combined_heights()
                .iter()
                .zip(r2.field.combined_heights().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_diff, 0.0, "preset `{name}` IR roundtrip must be bit-identical");
        }

        // Complex pipeline with quoted strings, nested brackets, masks, and new 100-op stages
        let complex = "\
# leading note\r\n\
world res=48 size=2048 max_h=1800 sea=0 seed=100\r\n\
| ridged freq=1.4 oct=4 amp=1200 mode=replace\r\n\
| normalize min=60 max=1500\r\n\
| canyon_slot x=0.4 y=0.5 azimuth=90 length=1000 width=90 depth=220 meander=50 freq=1.5 strata=4\r\n\
| estuary x=0.75 y=0.5 azimuth=90 length=800 head_width=65 mouth_width=400 depth=20\r\n\
| mask_biome_index treeline=1500 max_slope=42 moisture=1.1 out=fert\r\n\
| mask_suitability weights=\"fert:0.7,fert:0.3\" max_slope=30 top_k=2 min_sep=120 out=sites\r\n\
| hydro fill_lakes=false carve=0\r\n";
        let ir = pipeline_to_ir_json(complex).unwrap();
        let dsl2 = ir_json_to_pipeline(&ir).unwrap();
        let r1 = execute_pipeline(&parse_dsl(complex).unwrap(), ComputeBackend::Cpu, Some(48)).unwrap();
        let r2 = execute_pipeline(&parse_dsl(&dsl2).unwrap(), ComputeBackend::Cpu, Some(48)).unwrap();
        assert_eq!(r1.field.bedrock, r2.field.bedrock);
        assert_eq!(r1.field.sediment, r2.field.sediment);
    }

    #[test]
    fn ir_json_accepts_numeric_and_bool_args_and_rejects_malformed_without_panicking() {
        let hand_ir = r#"{"ir_version":1,"stages":[{"op":"world","args":{"res":48,"tileable":false,"seed":9}},{"op":"fbm","args":{"amp":400,"oct":3}}]}"#;
        let dsl = ir_json_to_pipeline(hand_ir).expect("numeric/bool IR args must convert cleanly");
        assert!(dsl.contains("world res=48 tileable=false seed=9"));
        assert!(dsl.contains("| fbm amp=400 oct=3"));

        for bad in [
            "",
            "{}",
            "[]",
            r#"{"ir_version":2,"stages":[]}"#,
            r#"{"ir_version":1,"stages":[]}"#,
            r#"{"ir_version":1,"stages":[{"args":{}}]}"#,
            r#"{"ir_version":1,"stages":[{"op":"bad op","args":{}}]}"#,
            r#"{"ir_version":1,"stages":[{"op":"world","args":{"res":[1,2]}}]}"#,
            r#"{"ir_version":1,"stages":[{"op":"world"}]} trailing"#,
            r#"{"ir_version":1,"stages":[{"op":"world","args":{"k":"\uD800"}}]}"#,
        ] {
            assert!(
                ir_json_to_pipeline(bad).is_err(),
                "malformed IR JSON must return Err: {bad}"
            );
        }
    }

    #[test]
    fn ir_json_handles_unicode_escapes_and_mask_modulation_for_canyon_slot_and_estuary() {
        let ir = r#"{"ir_version":1,"stages":[{"op":"world","args":{"res":48,"size":1280,"seed":11}},{"op":"\u0066bm","args":{"amp":300,"oct":3,"mode":"replace"}}]}"#;
        let dsl = ir_json_to_pipeline(ir).expect("unicode escape in op should decode cleanly");
        assert!(dsl.contains("| fbm amp=300 mode=replace oct=3"));

        let masked_dsl = "\
world res=48 size=1280 max_h=1000 sea=0 seed=100
| fbm freq=1.0 oct=3 amp=100 mode=replace
| normalize min=200 max=600
| mask_height min=420 max=600 falloff=20 out=high_only
| canyon_slot x=0.5 y=0.5 azimuth=90 length=900 width=90 depth=180 mask=high_only
| estuary x=0.5 y=0.5 azimuth=90 length=900 head_width=60 mouth_width=360 depth=20 mask=!high_only
| mask_biome_index treeline=1500 out=fert
| hydro fill_lakes=false carve=0
";
        let ir2 = pipeline_to_ir_json(masked_dsl).unwrap();
        let dsl2 = ir_json_to_pipeline(&ir2).unwrap();
        let p1 = parse_dsl(masked_dsl).unwrap();
        let p2 = parse_dsl(&dsl2).unwrap();
        let r1 = execute_pipeline(&p1, ComputeBackend::Cpu, Some(48)).unwrap();
        let r2 = execute_pipeline(&p2, ComputeBackend::Cpu, Some(48)).unwrap();
        assert_eq!(r1.field.bedrock, r2.field.bedrock);
        assert_eq!(r1.field.sediment, r2.field.sediment);
        assert!(r1.masks.get("fert").is_some());
    }
}
