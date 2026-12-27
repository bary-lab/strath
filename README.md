# `strath` — AI-Native Pure-Rust GPU Hydraulic Erosion & Open-World Terrain Engine

[English](./README.md) | [简体中文](./README.zh-CN.md)

**`strath`** (*n., Scottish Gaelic / geology: a wide, river-carved glaciated bedrock valley*) is a **2.10 MiB single-binary, cross-platform, pure-Rust GPU hydraulic erosion terrain & open-world generator** engineered as an open-source, AI-native alternative to multi-gigabyte commercial DCCs (SideFX Houdini HeightFields, Windows-only QuadSpinner Gaea 2, World Machine, World Creator).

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

| Capability | Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | **`strath` (`v3.2.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Install Footprint** | 3–5 GB+ | ~10 GB | Hundreds of MB | **`653.8 KB` (`lite` CPU) / `2.10 MiB` (`full` GPU)** |
| **Platform** | Win / macOS / Linux | **Windows only** | Win (macOS limited) | **Native macOS Metal · Linux Vulkan · Win DX12/Vulkan (automated cross-platform CI + Release binaries)** |
| **Licensing** | Subscription (\$269–\$4,495/yr) | Free 1K / \$99–\$299 | Free 1K / \$119–\$1,999 | **MIT / Apache-2.0, zero resolution or core locks** |
| **GPU Erosion** | OpenCL (heavy setup) | Proprietary GPU | CPU-focused | **100% GPU Parity `wgpu 31` Fused Zero-Roundtrip `GpuSession` — all 6 physics kernels on GPU (8-dir SWE + Atomic Droplets + Thermal + Aeolian Wind + Glacial U-Valley + Coastal Wave) + exact CPU fallback** |
| **Mask Graph, GIS & LODs** | Heavy DCC pipeline | PNG16 / RAW / EXR / Mesh | Tiled build (paid) | **First-Class Named Mask Graph (`mask_height/slope/curvature/flow/cavity`, `mask_combine/blur`, `apply_hardness`, `mask=<name>` modulation) + Real-World GIS DEM Import/Export (GeoTIFF `.tif`, 16-bit PNG, UE5 `.r16`, Unity `.raw`, ESRI `.asc`) + Boundary-Locked Watertight `LOD0`–`LOD3` Pyramid + Zero-CDN HTML5 3D/2D Inspector (`--html`)** |
| **AI Native & MCP** | External bridge needing live Houdini | None | None | **Concise `< 250`-token Pipeline DSL (35 ops) + RFC 8259 JSON Slim 5 stdio MCP Server + `eval --autofix`** |

See [`COMPETITOR_ANALYSIS.md`](./COMPETITOR_ANALYSIS.md) for the full market & architecture breakdown.

---

## Core Architecture

```
Concise Pipeline DSL (< 250 tokens, 35 ops) / CLI / Slim 5 MCP Server (RFC 8259 JSON)
   │
   ▼
1. Tectonics, Named Mask Graph, GIS DEM & Level Design (src/tectonics.rs, src/mask.rs, src/io/dem.rs, src/level.rs)
   • Dual-layer bedrock + loose sediment + spatially varying rock hardness + 3D river_depth
   • First-Class Named Mask Graph (height/slope/curvature/flow/cavity, algebra/blur, hardness painting & selective mask=<name> modulation)
   • Real-World Satellite DEM Import (GeoTIFF .tif, 16-bit PNG, .r16, ESRI ASCII .asc w/ NODATA repair & bilinear resample)
   • Hermite Spline Road/Corridor Grading (flatten_spline, max-grade & cut/fill slopes) & Outpost Pads (stamp_plateau)
   • Musgrave Ridged Multifractal, Analytical-Derivative Swiss Turbulence, Domain Warping, Strata, Caldera, Canyon & Lochs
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
   • Hybrid Freeman MFD / D8 flow accumulation, 3D hydraulic river depth, waterfalls & river splines
   • Normalized 8-channel Biome Splatmaps + O(N) Bridson Poisson-Disk vegetation/boulder scatter
   • Seamless M×N Open-World Tiling (1px shared border, unified global 16-bit range, watertight tiles)
   │
   ▼
4. GIS/Engine Exports, Boundary-Locked LOD0–LOD3, HTML5 Inspector & Raymarcher (src/io/, src/render.rs, src/eval.rs)
   • 17+ Engine & GIS Exports: GeoTIFF Float32 .tif (EPSG:3857), Float32 .exr, PNG16, UE5 .r16, Unity .raw,
     Normals, Albedo, ORM (AO/Rough/Wet), 4-ch Erosion Masks, Splatmaps, Named Masks, Scatter CSV,
     River GeoJSON & Boundary-Locked Watertight RTIN LOD0–LOD3 (.glb/.obj/.usda — zero mixed-LOD tile cracks!)
   • Zero-CDN Single-File HTML5 3D/2D Inspector (--html): 3D Orbit, Aerial/Sat/Diag/Heightmap & Elevation Profiler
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
- **`lite` tier** (pure multi-core CPU, zero GPU deps): **`653.8 KB`** (`669,504 bytes`, target `<= 700 KB`)
  ```bash
  cargo build --profile release-lite --no-default-features
  ```
- **`full` tier** (`wgpu 31` Metal/Vulkan/DX12 Compute + CPU fallback): **`2.10 MiB`** (`2,205,040 bytes`, target `<= 2.35 MiB`)
  ```bash
  cargo build --profile release-lite
  ```

---

## Quick Start (CLI, UE5 Tiling & Concise Terrain DSL)

```bash
# Inspect active GPU/CPU compute device & build tier
strath info

# Build a 2K Alpine world with autofix, 1600x900 4x RGSS SSAA aerial preview, all GIS/engine assets & interactive HTML5 inspector
strath build --preset alpine --res 2048 --autofix --render --render-size 1600x900 --aa 2 --export-all --export-masks --html --out out/alpine

# Split a 2049x2049 open world into 16 seamless UE5 World Partition 513x513 tiles with boundary-locked LOD0-LOD3 .glb
strath tile --preset alpine --res 2049 --grid 4x4 --lods 4 --out out/ue5_tiles

# Audit playability, slope distribution, spikes, tileable seams & hydrology connectivity
strath eval --preset highland --res 1024 --autofix

# Run on-device 1K/2K/4K fused GPU vs staged GPU vs CPU benchmark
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
| 1 | `strath_list` | Discover all 35 DSL operators (including Named Mask Graph), 4 flagship presets, and active GPU/CPU backend |
| 2 | `strath_generate` | Synthesize a physically eroded terrain from preset or concise `< 1,000`-token DSL |
| 3 | `strath_eval` | Audit slope histograms, spikes, NaNs, tileable seams, walkability & water connectivity (`autofix`) |
| 4 | `strath_render` | Render 3D aerial view (with optional `aa=2` 4× RGSS SSAA & true reflections), satellite map & 4-quadrant diagnostic |
| 5 | `strath_export` | Export GeoTIFF `.tif`, Float32 `.exr`, PNG16, UE5 `.r16`, Unity `.raw`, normals, PBR albedo/ORM/masks, splatmaps, named masks, scatter CSV, river GeoJSON, boundary-locked watertight `LOD0`–`LOD3` `.glb`/`.obj`/`.usda` & optional zero-CDN HTML5 inspector |

---

## Verification & 32-Version Evolution

- Cross-platform CI (`ubuntu-latest`, `macos-latest`, `windows-latest`) + automated 6-binary Release workflow (`strath` + `strath-lite` for `macos-arm64`, `linux-x86_64`, `windows-x86_64` with `SHA256SUMS.txt`).
- Dual-mode zero-warning verification: `RUSTFLAGS="-D warnings" cargo test` (both `full` GPU and `lite` `--no-default-features` CPU modes: **59/59** unit + integration tests, including CPU↔GPU numerical parity, GeoTIFF roundtrip, mixed-LOD zero-crack tiling, Named Mask Graph, and HTML5 inspector) and dual-mode `cargo clippy --all-targets -- -D warnings`.
- Complete 32-version evolution chronicle (`v0.1.0` → `v3.2.0`, 6 rounds of visual inspection) in [`ITERATION_LOG.md`](./ITERATION_LOG.md).

## License

Dual-licensed under MIT OR Apache-2.0.
