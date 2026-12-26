# `strath` — AI-Native Pure-Rust GPU Hydraulic Erosion & Open-World Terrain Engine

[English](./README.md) | [简体中文](./README.zh-CN.md)

**`strath`** (*n., Scottish Gaelic / geology: a wide, river-carved glaciated bedrock valley*) is a **1.98 MiB single-binary, cross-platform, pure-Rust GPU hydraulic erosion terrain & open-world generator** engineered as an open-source, AI-native alternative to multi-gigabyte commercial DCCs (SideFX Houdini HeightFields, Windows-only QuadSpinner Gaea 2, World Machine, World Creator).

---

## Flagship Showcase (2048×2048 GPU Simulation · 1600×900 Built-In Raymarched Aerial Preview)

All four worlds below were synthesized purely from `< 220`-token `strath` DSL pipelines on Apple M1 Metal GPU and rendered directly by `strath`'s built-in physical atmosphere & water raymarcher — **no Blender, no Unreal, no external textures**:

| Alpine Glacial Massif (`alpine`) | Grand Canyon Red-Rock Strata (`canyon`) |
| :---: | :---: |
| ![Alpine Peaks & Glacial Valley](./showcase/final/alpine/aerial.png) | ![Grand Canyon Strata & Meander](./showcase/final/canyon/aerial.png) |
| Sharp granite arêtes, snowpacks, glacial lakes & pine valleys | Stratified sandstone/shale benches, incised Horseshoe meander |

| Volcanic Caldera Archipelago (`volcanic`) | Scottish Highlands Wetlands & Waterfalls (`highland`) |
| :---: | :---: |
| ![Volcanic Archipelago & Lagoon](./showcase/final/volcanic/aerial.png) | ![Scottish Highlands Loch & Waterfalls](./showcase/final/highland/aerial.png) |
| Emergent coral lagoon, rainforest barrancos & sapphire crater lakes | Mirror glacial Loch, twin escarpment waterfalls & heather moors (`100/100` eval) |

> Satellite orthographic views, 4-quadrant hydrology/erosion/walkability diagnostic panels, 16-bit heightmaps, and pipeline sources are archived in [`showcase/final/`](./showcase/final/).

---

## Why `strath`?

| Capability | Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | **`strath` (`v2.0.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Install Footprint** | 3–5 GB+ | ~10 GB | Hundreds of MB | **`556 KB` (`lite` CPU) / `1.98 MiB` (`full` GPU)** |
| **Platform** | Win / macOS / Linux | **Windows only** | Win (macOS limited) | **Native macOS Metal · Linux Vulkan · Win DX12/Vulkan** |
| **Licensing** | Subscription (\$269–\$4,495/yr) | Free 1K / \$99–\$299 | Free 1K / \$119–\$1,999 | **MIT / Apache-2.0, zero resolution or core locks** |
| **GPU Erosion** | OpenCL (heavy setup) | Proprietary GPU | CPU-focused | **`wgpu 31` WGSL Compute (8-dir SWE + Atomic Droplets + Thermal) + exact CPU fallback** |
| **Industrial Exports** | Heavy DCC pipeline | PNG16 / RAW / EXR / Mesh | PNG16 / RAW / Mesh | **Zero-bloat 16-bit PNG, `.r16`, Float32 `.exr`, Normals, 8-ch Splatmaps, Poisson Scatter CSV, River GeoJSON, Watertight RTIN LOD (`.glb`/`.obj`/`.usda`)** |
| **AI Native & MCP** | External bridge needing live Houdini | None | None | **Concise `< 250`-token Pipeline DSL + Slim 5 stdio MCP Server + `eval --autofix`** |

See [`COMPETITOR_ANALYSIS.md`](./COMPETITOR_ANALYSIS.md) for the full market & architecture breakdown.

---

## Core Architecture

```
Concise Pipeline DSL (< 250 tokens) / CLI / Slim 5 MCP Server
   │
   ▼
1. Geological Tectonics (src/tectonics.rs & src/noise.rs)
   • Dual-layer bedrock + loose sediment + spatially varying rock hardness
   • Musgrave Ridged Multifractal, Analytical-Derivative Swiss Turbulence, Domain Warping
   • Organic Voronoi Tectonic Uplift, Tilted Sedimentary Strata/Terraces, Volcano Caldera,
     Horseshoe Canyon Meander, Glacial U-Valleys, Coral Archipelago & Highland Escarpments
   │
   ▼
2. Multi-Physics Erosion (src/gpu.rs WGSL Compute + src/erosion.rs Multi-Core CPU)
   • 8-neighbor isotropic Pipe-Model Shallow Water Equations (zero 4-dir cross artifacts, 64-step batched)
   • Fixed-point atomic<i32> Lagrangian Raindrop Erosion (millions of droplets, circular brush kernel)
   • Strictly mass-conserving 8-neighbor Thermal / Talus Erosion (separate bedrock vs scree repose angles)
   • Glacial U-valley abrasion & Coastal wave cliff undercutting
   │
   ▼
3. Hydrology & Ecology (src/hydrology.rs & src/biome.rs)
   • Barnes (2014) Priority-Flood connected-basin flat mirror lakes (zero hollow rings)
   • Hybrid Freeman MFD / D8 flow accumulation, adaptive river carving, escarpment waterfalls & splines
   • Normalized 8-channel Biome Splatmaps + O(N) Bridson Poisson-Disk vegetation/boulder scatter
   │
   ▼
4. Exports, Rendering & Audit (src/io/, src/render.rs, src/eval.rs)
   • Lossless 16-bit PNG, UE5/Unity .r16, Float32 OpenEXR .exr, Tangent Normals, Splatmaps
   • Evans/Martini RTIN watertight adaptive LOD meshes (.glb, .obj, .usda) with topological verification
   • Physical 3D Aerial Raymarcher (soft shadows, Beer-Lambert water, Rayleigh/Mie sky, cloud shadows, ACES)
   • Geomorphology & Open-World Playability Auditor (eval --autofix)
```

---

## Hardware Benchmarks (Apple M1 · 8-Core CPU / 8-Core Metal GPU · 16 GB RAM)

Full hardware methodology and OS peak RSS metrics are documented in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md).

| Resolution | 8-Dir Shallow Water (200 steps, GPU) | Speedup vs 8-Core CPU | 500k Droplets (GPU) | 8-Dir Thermal (60 steps, GPU) | Watertight RTIN LOD | Full-Pipeline Peak RSS |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **1024 × 1024** | **1.24 s** *(6.2 ms/step)* | **6.3×** | **1.33 s** | **238 ms** *(5.8×)* | **28.4 ms** *(88k tris)* | **505 MiB** |
| **2048 × 2048** | **5.24 s** *(26.2 ms/step)* | **6.0×** | **4.26 s** | **880 ms** *(6.7×)* | **17.3 ms** *(183k tris)* | **1.05 GiB** |
| **4096 × 4096** | **20.16 s** *(166M cells/s)* | — | **7.71 s** | **3.45 s** | **24.5 ms** *(306k tris)* | **3.05 GiB** |

### Two Ultra-Compact Single-Binary Tiers (`--profile release-lite`)
- **`lite` tier** (pure multi-core CPU, zero GPU deps): **`556 KB`** (`569,728 bytes`, target `<= 1.2 MB`)
  ```bash
  cargo build --profile release-lite --no-default-features
  ```
- **`full` tier** (`wgpu 31` Metal/Vulkan/DX12 Compute + CPU fallback): **`1.98 MiB`** (`2,072,304 bytes`, target `<= 4.0 MB`)
  ```bash
  cargo build --profile release-lite
  ```

---

## Quick Start (CLI & Concise Terrain DSL)

```bash
# Inspect active GPU/CPU compute device & build tier
strath info

# Build a 2K Alpine world with autofix, cinematic 1600x900 aerial renders, and all industrial assets
strath build --preset alpine --res 2048 --autofix --render --render-size 1600x900 --export-all --out out/alpine

# Audit playability, slope distribution, spikes, tileable seams & hydrology connectivity
strath eval --preset highland --res 1024 --autofix

# Run on-device 1K/2K/4K GPU vs CPU benchmark
strath bench --sizes 1024,2048,4096 --iters 200 --droplets 500000 --cpu-compare
```

### Example Concise Pipeline DSL (`~150` tokens)
```text
world res=1024 size=9600 max_h=3050 sea=0 tileable=false seed=42
| ridged freq=1.35 oct=8 lac=2.08 gain=0.52 sharp=2.45 amp=1850 mode=replace
| swiss freq=2.2 oct=7 lac=2.10 gain=0.52 warp=0.25 amp=780 mode=add
| tectonic plates=2 uplift=880 fault=180 warp=0.26
| glacial_valley depth=940 width=0.23 bend=0.14
| erode_glacial snowline=1500 strength=0.78 iters=24
| erode_sw iters=260 rain=0.022 evap=0.015 kc=5.2 ks=0.42 kd=0.30
| erode_drop count=800000 radius=3 inertia=0.26 cap=9.2 erode=0.40
| thermal iters=60 talus=32 rock=56 rate=0.34
| hydro fill_lakes=true min_lake=6.0 max_lake=95 min_flow=520 carve=16
| biome theme=alpine snowline=0.42 timberline=0.44 moisture=1.18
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
| 1 | `strath_list` | Discover all 21 DSL operators, 4 flagship presets, and active GPU/CPU backend |
| 2 | `strath_generate` | Synthesize a physically eroded terrain from preset or concise `< 1,000`-token DSL |
| 3 | `strath_eval` | Audit slope histograms, spikes, NaNs, tileable seams, walkability & water connectivity (`autofix`) |
| 4 | `strath_render` | Render 3D aerial view, orthographic satellite map, and 4-quadrant diagnostic PNGs |
| 5 | `strath_export` | Export 16-bit PNG, `.r16`, Float32 `.exr`, normals, splatmaps, scatter CSV, river GeoJSON & watertight `.glb`/`.obj`/`.usda` |

---

## Verification & Development History

- Zero-warning build & lint: `RUSTFLAGS="-D warnings" cargo test` (both GPU & `lite` CPU modes: **33/33** unit + integration tests) and `cargo clippy --all-targets -- -D warnings`.
- Full 20-version autonomous development chronicle in [`ITERATION_LOG.md`](./ITERATION_LOG.md).

## License

Dual-licensed under MIT OR Apache-2.0.
