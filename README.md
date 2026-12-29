# `strath` — AI-Native Pure-Rust GPU Hydraulic Erosion & Open-World Terrain Engine

[English](./README.md) | [简体中文](./README.zh-CN.md)

**`strath`** (*n., Scottish Gaelic / geology: a wide, river-carved glaciated bedrock valley*) is a **2.32 MiB single-binary, cross-platform, 100% safe (`#![forbid(unsafe_code)]`) pure-Rust GPU hydraulic erosion terrain & open-world generator** engineered as an open-source, AI-native alternative to multi-gigabyte commercial DCCs (SideFX Houdini HeightFields, Windows-only QuadSpinner Gaea 2, World Machine, World Creator).

---

## Flagship Showcase (2048×2048 Fused GPU Simulation · 1600×900 4× RGSS SSAA Built-In Aerial Preview)

All four worlds below were synthesized purely from `< 240`-token `strath` DSL pipelines on Apple M1 Metal GPU and rendered directly by `strath`'s built-in pyramid-accelerated 4× RGSS SSAA physical atmosphere & raytraced-reflection water renderer — **no Blender, no Unreal, no external textures**:

| Alpine Glacial Massif (`alpine`) | Grand Canyon Red-Rock Strata & Emerald River (`canyon`) |
| :---: | :---: |
| ![Alpine Peaks & Glacial Valley](./showcase/final/alpine/aerial.png) | ![Grand Canyon Strata & Horseshoe River](./showcase/final/canyon/aerial.png) |
| Deep slate-granite arêtes, aeolian snowpacks, sapphire tarns & conifer valleys (`88/100` eval) | Horseshoe-Bend crimson/ochre stepped strata, mirror-reflective emerald Colorado river (`88/100` eval) |

| Volcanic Caldera Archipelago (`volcanic`) | Scottish Highlands Wetlands & Waterfalls (`highland`) |
| :---: | :---: |
| ![Volcanic Archipelago & Lagoon](./showcase/final/volcanic/aerial.png) | ![Scottish Highlands Loch & Waterfalls](./showcase/final/highland/aerial.png) |
| Asymmetric basalt caldera, deep radial ravines, coral motu & crystal lagoon | Mirror glacial Loch reflecting twin mist-haloed waterfalls & Glencoe ridges (`95/100` eval) |

> Satellite orthographic views, 4-quadrant hydrology/erosion/walkability diagnostic panels, 16-bit heightmaps, and pipeline sources are archived in [`showcase/final/`](./showcase/final/).

---

## Why `strath`?

| Capability | Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | **`strath` (`v3.5.34` — 100 DSL Ops Milestone!)** |
| :--- | :--- | :--- | :--- | :--- |
| **Install Footprint** | 3–5 GB+ | ~10 GB | Hundreds of MB | **`881.2 KiB` (`lite` CPU) / `2.32 MiB` (`full` GPU)** |
| **Platform** | Win / macOS / Linux | **Windows only** | Win (macOS limited) | **Native macOS Metal · Linux Vulkan · Win DX12/Vulkan + Browser `wasm32-unknown-unknown` (`wasm_api`)** |
| **Licensing** | Subscription (\$269–\$4,495/yr) | Free 1K / \$99–\$299 | Free 1K / \$119–\$1,999 | **MIT / Apache-2.0, zero resolution or core locks** |
| **GPU Erosion & True 3D** | OpenCL / VDB (heavy) | 2.5D heightfield only | 2.5D heightfield only | **100% GPU Parity 6-Kernel Fused `GpuSession` + 100 DSL Operators Milestone: Whittaker/Holdridge Biome Fertility Mask (`mask_biome_index` #100), Convergent Tidal Funnel Estuaries & Mudflats (`estuary` #99), Steep-Walled Slot Canyons (`canyon_slot` #98), Topoclimatic Snowline Mask (`mask_snowline`), Alpine Cliff Talus Aprons (`scree`), Endorheic Salt Flats (`salt_flat`), Glacial Moraine Arcs (`moraine`), Coral Atolls (`atoll`), Glacial Cirques (`cirque`), Hessian Watershed Ridges (`mask_ridges`), Off-Road Traversability (`mask_traversability`), Braided Rivers (`braided_river`), 0D Persistent-Homology Peak Prominence (`mask_prominence`), Deep Fjords (`fjord_carve`), Alluvial Fans (`alluvial_fan`), Vertical Life Zones (`mask_alpine_zones`), Contour Rice Terraces (`contour_terraces`), Compass Aspect (`mask_aspect`), Tectonic Fault Scarps (`fault_scarp`), Sappington $O(N)$ VRM (`mask_vrm`), Viscous Basalt Lava Flow (`lava_flow`), Moore SPI (`mask_spi`), Badlands (`badlands`), Swiss SLF Avalanche (`mask_avalanche`), River Delta (`river_delta`), GIS MCE Suitability (`mask_suitability`), Multidirectional Hillshade (`mask_hillshade`), $O(N)$ Distance-to-Stream (`mask_distance_to_stream`), Multi-Tower Viewshed (`mask_viewshed_multi`), Impact Craters (`impact_crater`), Zevenbergen-Thorne Curvature (`mask_curvature_zt`), Mesa Caprock Strata (`mesa_strata`), Yokoyama Openness (`mask_openness`), Zakšek SVF (`mask_svf`), Glacial U-Trough (`glacial_carve`), Sand Dunes (`sand_dunes`), USDA/FAO RUSLE (`mask_soil_erosion`), Meandering Rivers (`river_meander`), Coastal Cliffs/Beaches (`coastal_erosion`), Stratovolcanoes (`stratovolcano`), Karst Sinkholes (`karst_dissolve`), Plunge Pools, Watersheds (`mask_watershed`), Snow Drift (`mask_snow_drift`), 3D Viewshed (`mask_viewshed`), Landslide Hazard (`mask_landslide`), Wildfire Risk (`mask_wildfire`), 10-Class Geomorphons (`mask_landform`), Storm-Surge/Priority-Flood (`mask_flood`), Beven-Kirkby TWI (`mask_twi`), Winstral $Sx$ Wind (`mask_wind_exposure`), $O(N)$ SAT TPI/TRI (`mask_tpi`) + True 3D Volumetric SDF Overhangs, Arches & Caves** |
| **Solar Ecology, GIS & Level Tools** | Heavy DCC pipeline | PNG16 / RAW / EXR / Mesh | Tiled build (paid) | **RF/Drone First Fresnel Zone LOS Link Analyzer (`strath los` w/ ITU-R 60% clearance & $k=4/3$ Earth curvature) + Bit-Exact 1px-Shared World Partition Tile Splitter (`--tiles NxN` -> `tiles/tile_{x}_{y}.r16` + `tiles_manifest.json`) + Clear-Sky Horizon-Occluded Daily Solar Irradiance (`mask_insolation`, $\text{kWh/m}^2/\text{day}$) + Engineering Longitudinal Profile (`strath profile` JSON/CSV/SVG) + Open-World PCG Blue-Noise Poisson Scatter (`scatter_points` -> `scatter.geojson`) + Civil Balanced Cut/Fill Site Grading (`grade_pad`) & Trapezoidal Corridor Excavation (`carve_corridor`) + Strahler Hypsometric Integral (`eval`) + Strict Unit-Partition RGBA Splatmap (`--splatmap`, `R+G+B+A==255`) + A* Switchback Auto-Road Pathfinder (`auto_road` -> `roads.geojson`) + Named Mask Graph + GeoJSON Carving & Contours + Lossless Symmetrical GeoTIFF `.tif` (`import_geotiff`, Float32/UInt16 II/MM w/ `sync_scale` & `GDAL_NODATA`) / ESRI `.asc` (`import_asc`) / `.r16` (`import_r16`) / PNG16 (`import_png`) / `.raw` + Textured PBR `.glb`, OpenUSD `#usda 1.0` (`--usda`), Quantized Web Tile JSON & `LOD0`–`LOD3`** |
| **AI Native & Safety** | External bridge needing live Houdini | None | None | **Concise `< 250`-token Pipeline DSL (**100 ops milestone** · **246/246** dual-mode tests) + Lossless Bidirectional JSON Pipeline IR (`strath ir <in> [--to-json\|--to-dsl] [--out <f>]` & `wasm_api::strath_dsl_to_ir_json` / `strath_ir_to_dsl_json`) + Canonical Formatter `strath fmt` + Per-Operator Profiler `strath bench` + Multi-Seed `--variants N`, Zero-Sim `strath inspect`, Cut/Fill `strath diff`, `strath profile`, `strath los` & In-Memory `wasm_api` + `#![forbid(unsafe_code)]` (`0` unsafe, `0` prod unwraps) + Slim 5 MCP Server** |

See [`COMPETITOR_ANALYSIS.md`](./COMPETITOR_ANALYSIS.md) for the full market & architecture breakdown.

---

## Core Architecture

```
Concise Pipeline DSL (< 250 tokens, 100 ops milestone) / Zero-Panic CLI (`fmt` / `ir` / `inspect` / `bench` / `diff` / `profile` / `los` / `--usda` / `--tiles` / `--variants` / `--splatmap`) / In-Memory `wasm_api` / Slim 5 MCP Server (RFC 8259 JSON · #![forbid(unsafe_code)])
   │
   ▼
1. Tectonics, Named Mask Graph, Solar Insolation, GIS DEM/GeoJSON, Level Design & 3D Volumetric SDF (src/tectonics.rs, src/mask.rs, src/io/dem.rs, src/io/geojson.rs, src/level.rs, src/volumetric.rs)
   • Dual-layer bedrock + loose sediment + spatially varying rock hardness + 3D river_depth + Stratovolcano caldera/breach & Karst sinkhole landforms
   • True 3D Volumetric SDF Overhangs, Arches & Caves (overhang_cliff, carve_arch, carve_cave -> Closed Manifold 3D Marching Tetrahedra + 3D SDF Sphere-Traced Renderer)
   • First-Class Named Mask Graph (height/slope/curvature/flow/cavity/clear-sky kWh solar insolation/watershed basins/snow avalanche & wind-drift/3D line-of-sight viewshed/Infinite-Slope landslide hazard/Rothermel slope-wind wildfire spread risk/10-class Geomorphon landforms/storm-surge & Priority-Flood/Beven-Kirkby TWI wetness/Winstral Sx wind exposure/O(N) SAT Weiss TPI & Riley TRI, algebra/blur, hardness painting & selective mask=<name> modulation)
   • Real-World Satellite & Engine DEM Import (`import_dem` / `import_asc` / `import_r16` / `import_png` / `load_dem`: GeoTIFF .tif, 8/16-bit PNG, UE5/Unity .r16 LE/BE, ESRI ASCII .asc w/ xll/yll validation, NODATA repair, cellsize scale sync & bilinear resample)
   • Real-World Vector GeoJSON Ingestion (import_geojson: FeatureCollection/LineString/MultiLineString/Polygon -> road, river & plateau carving w/ UV/metric/lon-lat auto-projection)
   • Civil Site & Corridor Grading (`grade_pad` balanced cut/fill pads, `carve_corridor` trapezoidal canal/levee/road cut-fill from inline points or GeoJSON), Least-Cost Switchback Road Pathfinder (`auto_road` -> `roads.geojson`), Hermite Spline Road Grading (`flatten_spline`) & Outpost Pads (`stamp_plateau`)
   │
   ▼
2. 100% GPU Fused Multi-Physics Erosion (src/gpu.rs 6 WGSL Shaders + src/erosion.rs Multi-Core CPU)
   • VRAM-resident Fused GpuSession: zero intermediate host readbacks across ALL 6 erosion physics ops
   • 8-neighbor isotropic Pipe-Model Shallow Water Equations (64-step batched, zero cross artifacts)
   • Fixed-point atomic<i32> Lagrangian Raindrop Erosion (millions of droplets, circular brush kernel)
   • Strictly mass-conserving 8-neighbor Thermal / Talus Erosion & Directional Aeolian Wind Erosion (GPU)
   • Glacial U-valley abrasion & moraine deposition (GPU) + Coastal wave cliff undercutting (GPU)
   │
   ▼
3. Hydrology, Ecology & UE5 World Partition Tiling (src/hydrology.rs, src/biome.rs, src/tiling.rs)
   • Barnes (2014) Priority-Flood connected-basin flat mirror lakes (zero hollow rings)
   • Hybrid Freeman MFD / D8 flow accumulation, hydrological watershed basin segmentation (`mask_watershed` / `watersheds.json`), 3D hydraulic river depth, waterfalls, plunge pools, valley alluvial sediment fans & river splines
   • Normalized 8-channel Biome Splatmaps + O(N) Bridson Poisson-Disk vegetation/boulder scatter
   • Seamless M×N Open-World Tiling (1px shared border, unified global 16-bit range, watertight tiles)
   │
   ▼
4. GIS/Engine Exports, Boundary-Locked LOD0–LOD3, HTML5 Inspector & Raymarcher (src/io/, src/render.rs, src/eval.rs)
   • 25+ Engine & GIS Exports: GeoTIFF Float32 .tif (EPSG:3857), ESRI ASCII Grid .asc, Float32 .exr, PNG16, UE5 .r16, Unity .raw,
     Normals, Albedo, ORM (AO/Rough/Wet), 4-ch Erosion Masks, Strict Unit-Partition RGBA Splatmap (`splatmap.png`, Largest-Remainder `R+G+B+A==255` for UE5/Unity/Godot), 8-ch Biome Splatmaps, Named Masks, Scatter CSV & PCG 3D Point GeoJSON (`scatter.geojson`),
     River/Road/Contour/Flood-Zone GeoJSON (rivers.geojson, roads.geojson, contours.geojson, flood_zones.geojson), Quantized Web Tile JSON (`strath_web_tile_v1` u16 positions + indices for Three.js/Cesium), Embedded-PBR Textured .glb (terrain_pbr_lod0.glb w/ Albedo+Normal+ORM PNGs, UVs & Tangents),
     PBR OpenUSD .usda (UsdPreviewSurface + UsdUVTexture referencing Albedo/Normal/ORM & primvars:st)
     & Boundary-Locked Watertight RTIN LOD0–LOD3 (.glb/.obj/.usda — zero mixed-LOD tile cracks!)
   • Zero-CDN Single-File HTML5 3D/2D Inspector (--html): 3D Orbit, Aerial/Sat/Diag/Heightmap & Elevation Profiler
   • 3D Volumetric SDF Sphere-Traced Preview (--volumetric-render) + Time-of-Day Physical Atmosphere & 2-Layer Volumetric Cloud Sky (--lighting golden_hour|noon|alpenglow|overcast, --sun-az/--sun-el/--fog/--clouds)
   • Two-level Conservative Max-Height Pyramid Raymarcher: 4× RGSS SSAA, true planar water reflections & ACES Filmic
```

---

## Hardware Benchmarks (Apple M1 · 8-Core CPU / 8-Core Metal GPU · 16 GB RAM)

Full methodology, fused vs staged GPU timings, UE5 tiling speed, and OS peak RSS metrics are documented in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md).

| Resolution | 8-Dir Shallow Water (200 steps, GPU) | Speedup vs 8-Core CPU | Staged vs Fused `GpuSession` (SW+500k Drop+Th) | Watertight RTIN LOD | Full-Pipeline Peak RSS |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **1024 × 1024** | **1.40 s** | **6.7×** | 2.93 s → **2.71 s** *(-7.6%)* | **13.2 ms** *(88k tris)* | **533 MiB** *(14 exports + 1600×900 4× SSAA)* |
| **2048 × 2048** | **5.08 s** | **7.9×** | 11.32 s → **10.39 s** *(-8.2%)* | **25.6 ms** *(183k tris)* | **1.15 GiB** *(14 exports + 1600×900 4× SSAA)* |
| **2049 × 2049** | *UE5 4×4 Seamless Tiling* | — | **2.27 s export** *(16 × `513×513` tiles)* | **343k tris** *(0.000m seam)* | `ue5_z_scale = 555.41%` |
| **4096 × 4096** | **21.53 s** *(156M cells/s)* | — | 32.79 s → **30.83 s** *(-6.0%)* | **24.7 ms** *(306k tris)* | **3.05 GiB** |

### Two Ultra-Compact Single-Binary Tiers (`--profile release-lite`)
- **`lite` tier** (pure multi-core CPU, zero GPU deps, plus `wasm32-unknown-unknown` in-memory `wasm_api`): **`881.2 KiB`** (`902,304 bytes`, target `<= 895 KiB`)
  ```bash
  cargo build --profile release-lite --no-default-features
  ```
- **`full` tier** (`wgpu 31` Metal/Vulkan/DX12 Compute + CPU fallback): **`2.32 MiB`** (`2,437,584 bytes`, target `<= 2.40 MiB`)
  ```bash
  cargo build --profile release-lite
  ```

---

## Quick Start (CLI, UE5 Tiling & Concise Terrain DSL)

```bash
# Inspect active GPU/CPU compute device & build tier
strath info

# Build a 2K Alpine world with Alpenglow atmosphere, 2-layer volumetric clouds, 4x RGSS SSAA, textured PBR .glb, all GIS/engine assets & HTML5 inspector
strath build --preset alpine --res 2048 --autofix --render --render-size 1600x900 --aa 2 --lighting alpenglow --clouds 0.55 --fog 0.40 --export-all --export-masks --html --out out/alpine

# Export standalone textured PBR .glb + OpenUSD #usda 1.0 + seamless 4x4 1px-shared .r16 world tiles + 50m contours
strath build --preset canyon --res 1024 --textured-glb --usda --tiles 4x4 --contours 50 --export-asc --out out/canyon_pbr

# Extract engineering longitudinal elevation profile (3D surface length, ascent/descent, max grade %) as JSON / CSV / SVG
strath profile --preset alpine --from 0.1,0.5 --to 0.9,0.5 --samples 128 --format svg --out out/alpine_profile.svg

# Analyze point-to-point RF / drone Line-of-Sight & ITU-R 60% First Fresnel Zone clearance with k=4/3 Earth curvature
strath los --preset alpine --from 0.1,0.5 --to 0.9,0.5 --tx-height 30 --rx-height 20 --freq-ghz 2.4 --earth-curvature --json

# Export & 3D SDF sphere-trace true 3D volumetric overhangs, natural arches & caves (closed manifold .glb/.obj + volumetric render)
strath build --dsl arch_canyon.strath --res 512 --volumetric-mesh --volumetric-render --out out/volumetric

# Split a 2049x2049 open world into 16 seamless UE5 World Partition 513x513 tiles with boundary-locked LOD0-LOD3 .glb
strath tile --preset alpine --res 2049 --grid 4x4 --lods 4 --out out/ue5_tiles

# Audit playability, slope distribution, spikes, tileable seams & hydrology connectivity
strath eval --preset highland --res 1024 --autofix

# Instant zero-simulation pipeline diagnostics (GPU batch count, mask graph, token count, est RAM/VRAM)
strath inspect --preset alpine --res 2048 --json

# Canonical idempotent DSL pipeline formatter (preserves # comments, normalizes CRLF -> LF, --check for CI or --write in-place)
strath fmt my_world.strath --check
strath fmt my_world.strath --write

# Lossless bidirectional JSON Pipeline IR (DSL <-> JSON IR, bit-identical execution roundtrip)
strath ir my_world.strath --out my_world.ir.json
strath ir my_world.ir.json --out roundtrip.strath

# Synthesize 8 deterministic seed variations into variant_0..7/ with batch_manifest.json comparison
strath build --preset alpine --res 512 --seed 100 --variants 8 --out out/alpine_batch

# Compute civil-engineering Cut/Fill earthwork volume (m³) & diverging heatmap PNG between two terrain pipelines
strath diff before.strath after.strath --res 256 --json --out-png out/diff_heatmap.png

# Profile per-operator pipeline timings (ms, %, MPix/s) OR run 1K/2K/4K fused GPU vs CPU benchmark
strath bench my_world.strath --res 256 --json
strath bench --sizes 1024,2048,4096 --iters 200 --droplets 500000 --cpu-compare
```

### Example Concise Pipeline DSL (`~160` tokens)
```text
world res=1024 size=9600 max_h=3050 sea=0 tileable=false seed=42
| ridged freq=1.35 oct=8 lac=2.08 gain=0.52 sharp=2.45 amp=1850 mode=replace
| swiss freq=2.2 oct=7 lac=2.10 gain=0.52 warp=0.25 amp=780 mode=add
| tectonic plates=2 uplift=880 fault=180 warp=0.26
| glacial_valley depth=940 width=0.23 bend=0.14
| erode_glacial snowline=1500 strength=0.78 iters=24
| erode_sw iters=260 rain=0.022 evap=0.015 kc=5.2 ks=0.42 kd=0.30
| erode_drop count=800000 radius=3 inertia=0.26 cap=9.2 erode=0.40
| erode_wind iters=20 azimuth=305 strength=0.30 carry=1.5
| thermal iters=60 talus=32 rock=56 rate=0.34
| hydro fill_lakes=true min_lake=6.0 max_lake=95 min_flow=520 carve=16
| biome theme=alpine snowline=0.46 timberline=0.56 moisture=1.28
| scatter min_dist=36 max=14000
```

---

## AI-Native Slim 5 MCP Server

Start the zero-dependency JSON-RPC 2.0 stdio MCP server:
```bash
strath mcp
```

| # | MCP Tool | Purpose |
| :---: | :--- | :--- |
| 1 | `strath_list` | Discover all **100 DSL operators** (**100-op Hall of Fame Milestone!** Including Whittaker/Holdridge Biome Fertility Mask `mask_biome_index` #100, Convergent Tidal Funnel Estuaries `estuary` #99, Steep-Walled Slot Canyons `canyon_slot` #98, Topoclimatic Snowline Mask `mask_snowline`, Alpine Cliff Talus/Scree Aprons `scree`, Endorheic Salt Flats & Polygonal Playas `salt_flat`, Glacial Terminal/Lateral Moraine Arcs `moraine`, Tropical Coral Atolls `atoll`, Alpine Glacial Cirques `cirque`, Hessian Watershed Ridge Skeletons `mask_ridges`, Off-Road Vehicle / Rover Physical Traversability `mask_traversability`, Multi-Strand Braided Gravel Rivers `braided_river`, 0D Persistent-Homology Peak Prominence `mask_prominence`, Deep Glacial Fjords `fjord_carve`, Piedmont Alluvial Fans `alluvial_fan`, Aspect-Shifted Mountain Vertical Life Zones `mask_alpine_zones`, Contour Agricultural Rice Terraces & Open-Pit Benches `contour_terraces`, Compass Aspect Sector & 8-Octant Rose `mask_aspect`, Dip-Slip & Strike-Slip Tectonic Fault Scarps `fault_scarp`, Sappington (2007) $O(N)$ 3D Vector Ruggedness Measure `mask_vrm`, Terrain-Routed Viscous Basalt Lava Flow `lava_flow`, Moore (1991) Stream Power Index `mask_spi`, Arid Badlands / Danxia Knife-Ridge Rill Erosion `badlands`, Swiss SLF Alpine Avalanche PRA & Alpha-Angle Runout `mask_avalanche`, Bifurcating River Delta & Alluvial Lobes `river_delta`, GIS Multi-Criteria Weighted Suitability & Top-K NMS Site Selection `mask_suitability`, Mark/USGS Multidirectional Hillshade `mask_hillshade`, $O(N)$ Exact Euclidean Distance-to-Stream Buffer `mask_distance_to_stream`, Multi-Tower 3D Viewshed Coverage & Overlap `mask_viewshed_multi`, Lossless Baseline GeoTIFF Importer `import_geotiff`, Complex Planetary Impact Craters `impact_crater`, Zevenbergen & Thorne (1987) Profile/Plan/Mean/Gaussian Curvature `mask_curvature_zt`, Differential-Weathering Mesa & Cuesta Caprock Strata `mesa_strata`, Yokoyama (2002) Positive/Negative Topographic Openness `mask_openness`, Zakšek (2011) Horizon Sky-View Factor `mask_svf`, Glacial U-Trough & Moraine Carver `glacial_carve`, USDA/FAO RUSLE Soil Erosion `mask_soil_erosion`, Asymmetric Barchan/Transverse Sand Dunes `sand_dunes`, Meandering River & Alluvial Floodplain `river_meander`, Wave-Cut Sea Cliffs & Graded Sandy Beaches `coastal_erosion`, Stratovolcano Caldera & Flank Breaches `stratovolcano`, Rothermel Slope-Wind Wildfire Hazard `mask_wildfire`, Karst Limestone Sinkholes `karst_dissolve`, Open-World PCG Blue-Noise Poisson Scatter `scatter_points`, $O(N)$ SAT Weiss TPI & Riley TRI `mask_tpi`, Trapezoidal Vector Corridor `carve_corridor`, Civil Balanced Site Grading `grade_pad`, Winstral $Sx$ Wind Exposure `mask_wind_exposure`, Clear-Sky Horizon-Occluded kWh Solar Insolation `mask_insolation`, Game-Engine 16-bit `.r16`/`PNG16` Importers `import_r16`/`import_png`, Beven & Kirkby TWI `mask_twi`, Storm-Surge & Priority-Flood Inundation `mask_flood`, ESRI ASCII DEM `import_asc`, 10-Class Geomorphon Landforms `mask_landform`, Infinite-Slope Landslide Hazard `mask_landslide`, 3D Viewshed LOS `mask_viewshed`, Snow Avalanche/Drift `mask_snow_drift`, Watershed Basins `mask_watershed`, Switchback `auto_road`, Plunge Pools, GeoJSON ingestion, Named Mask Graph & 3D Volumetric SDF), 4 flagship presets, and active GPU/CPU backend |
| 2 | `strath_generate` | Synthesize a physically eroded terrain from preset or concise `< 1,000`-token DSL |
| 3 | `strath_eval` | Audit slope histograms, spikes, NaNs, tileable seams, walkability & water connectivity (`autofix`) |
| 4 | `strath_render` | Render 3D aerial view (automatic 3D SDF sphere-tracing when volumetric overhangs/arches/caves exist, `lighting`, `sun_az`, `sun_el`, `fog`, `clouds`, `aa=2` 4× RGSS SSAA & true reflections), satellite map & 4-quadrant diagnostic |
| 5 | `strath_export` | Export GeoTIFF `.tif`, ESRI ASCII `.asc`, Float32 `.exr`, PNG16, UE5 `.r16`, Unity `.raw`, normals, PBR albedo/ORM/masks, splatmaps, named masks, scatter CSV, river/road/contour GeoJSON, `watersheds.json`, embedded-PBR `terrain_pbr_lod0.glb`, PBR `UsdPreviewSurface` `.usda`, boundary-locked watertight `LOD0`–`LOD3` `.glb`/`.obj`, true 3D volumetric `.glb`/`.obj` & optional zero-CDN HTML5 inspector |

---

## Verification & 69-Version Evolution (**100 DSL Ops Milestone** · `strath ir` · `strath fmt` · **246/246** Dual-Mode Tests!)

- Cross-platform CI (`ubuntu-latest`, `macos-latest`, `windows-latest` + `wasm32-unknown-unknown` browser library target) + automated 6-binary Release workflow (`strath` + `strath-lite` for `macos-arm64`, `linux-x86_64`, `windows-x86_64` with `SHA256SUMS.txt`).
- **100% Safe & Zero-Panic Production Rust**: crate-wide `#![forbid(unsafe_code)]` (`0` `unsafe` blocks across the entire codebase) + `0` production `.unwrap()/.expect()` calls across `src/`.
- Dual-mode zero-warning verification: `RUSTFLAGS="-D warnings" cargo test` (both `full` GPU and `lite` `--no-default-features` CPU modes: **246/246** unit + integration tests across the historic **100 DSL operators milestone**, including steep-walled Antelope/Zion slot canyons `canyon_slot` #98, exponentially flared Savenije convergent tidal estuaries `estuary` #99, Whittaker/Holdridge continuous ecological biome fertility `mask_biome_index` #100, lossless bidirectional zero-`HashMap` JSON Pipeline IR `pipeline_to_ir_json` / `ir_json_to_pipeline` / `strath ir` / `wasm_api::strath_dsl_to_ir_json` & `strath_ir_to_dsl_json` verified bit-identical `max_diff == 0.0` across all 4 presets & complex masked pipelines, canonical pipeline formatter `format_pipeline_dsl` / `strath fmt [--check|--write]` / `wasm_api::strath_format_dsl_json`, glacial terminal/lateral moraine arcs `moraine`, endorheic salt flats & polygonal playas `salt_flat`, alpine cliff rockfall & angle-of-repose talus aprons `scree`, hemisphere-aware topoclimatic snowline & cliff-shedding mask `mask_snowline`, tropical coral atolls `atoll`, alpine glacial cirques `cirque`, Hessian watershed ridge skeletons `mask_ridges`, 0D persistent-homology Descending Union-Find topological peak prominence `mask_prominence`, multi-strand braided rivers `braided_river`, off-road traversability `mask_traversability`, vertical life zones `mask_alpine_zones`, piedmont alluvial fans `alluvial_fan`, deep glacial fjords `fjord_carve`, compass aspect `mask_aspect`, contour rice terraces `contour_terraces`, $O(N)$ SAT VRM `mask_vrm`, dip/strike-slip fault scarps `fault_scarp`, Moore SPI `mask_spi`, mass-conserving viscous basalt lava flow `lava_flow`, Swiss SLF avalanche `mask_avalanche`, arid badlands `badlands`, GIS MCE suitability `mask_suitability`, river delta `river_delta`, $O(N)$ Euclidean distance-to-stream `mask_distance_to_stream`, multidirectional hillshade `mask_hillshade`, multi-tower 3D viewshed `mask_viewshed_multi`, native Baseline GeoTIFF roundtrip `import_geotiff`, Zevenbergen-Thorne differential curvature `mask_curvature_zt`, complex impact craters `impact_crater`, Yokoyama openness `mask_openness`, mesa strata `mesa_strata`, Zakšek SVF `mask_svf`, per-operator profiler `strath bench`, glacial U-trough `glacial_carve`, ITU-R First Fresnel LOS `strath los`, USDA/FAO RUSLE `mask_soil_erosion`, aeolian sand dunes `sand_dunes`, bit-exact 1px-shared `.r16` world tiles `--tiles`, meandering rivers `river_meander`, coastal cliffs/beaches `coastal_erosion`, OpenUSD `#usda 1.0`, longitudinal profile `strath profile`, stratovolcanoes `stratovolcano`, Rothermel wildfire `mask_wildfire`, karst sinkholes `karst_dissolve`, PCG blue-noise scatter `scatter_points`, $O(N)$ SAT TPI/TRI `mask_tpi`, trapezoidal corridors `carve_corridor`, cut/fill-balanced site pads `grade_pad`, Winstral $Sx$ wind exposure `mask_wind_exposure`, clear-sky kWh insolation `mask_insolation`, `.r16`/PNG16 importers, Beven-Kirkby TWI `mask_twi`, strict unit-partition RGBA `splatmap.png`, storm-surge/Priority-Flood `mask_flood`, ESRI `.asc` closed-loop, 10-class Geomorphons `mask_landform`, Strahler Hypsometric Integral, Infinite-Slope landslide hazard, quantized web tile JSON, 3D viewshed, `--variants N`, pure in-memory `wasm_api`, snow avalanche/drift, watershed segmentation, zero-sim `strath inspect`, cut/fill `strath diff`, `wasm32-unknown-unknown`, A* switchback `auto_road`, Marching Squares contours, plunge pools, 3D SDF sphere-traced rendering, GeoJSON carving, embedded-PBR `.glb`, 3D manifold topology, CPU↔GPU parity, mixed-LOD zero-crack tiling, and Named Mask Graph) and dual-mode `cargo clippy --all-targets -- -D warnings`.
- Complete evolution chronicle (`v0.1.0` → `v3.5.34`, 6 rounds of visual inspection) in [`ITERATION_LOG.md`](./ITERATION_LOG.md).

## License

Dual-licensed under MIT OR Apache-2.0.
