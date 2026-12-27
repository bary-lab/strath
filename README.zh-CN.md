# `strath` — AI 原生纯 Rust GPU 水力侵蚀地形与开放世界生成器

[English](./README.md) | [简体中文](./README.zh-CN.md)

**`strath`**（*苏格兰盖尔语 / 地质学术语：被河流与冰川深切基岩形成的宽阔岩阶河谷*）是一款**仅 2.10 MiB 单文件、全平台原生、零运行时依赖的纯 Rust GPU 物理侵蚀地形引擎**，正面替代数 GB 体积的 SideFX Houdini HeightFields、仅限 Windows 且收费的 QuadSpinner Gaea 2、World Machine 与 World Creator。

---

## 四大电影/开放世界级地貌大片实拍（2048×2048 融合 GPU 模拟 · 1600×900 4× RGSS SSAA 真水面倒影）

以下 4 幅大片全部仅由 `< 240` tokens 的 `strath` 管道式 DSL 在 Apple M1 Metal GPU 上端到端生成，并由内置两级金字塔加速 4× RGSS SSAA 物理大气与水面倒影光线步进器直接出片——**无需 Blender、无需 UE5、零外部贴图**：

| 阿尔卑斯雪峰冰川峡谷 (`alpine`) | 大峡谷红岩沉积层与翡翠大河 (`canyon`) |
| :---: | :---: |
| ![阿尔卑斯雪峰冰川峡谷](./showcase/final/alpine/aerial.png) | ![大峡谷红岩沉积层与翡翠大河](./showcase/final/canyon/aerial.png) |
| 深炭青花岗岩刃脊、风雪积雪脊、蓝宝石冰斗湖群与冷杉翠谷（审计 **88/100**） | 马蹄湾夕阳金红千层沉积绝壁、波光翡翠科罗拉多大河与云天倒影（审计 **88/100**） |

| 火山群岛礁湖与海岸侵蚀 (`volcanic`) | 苏格兰高地湿地瀑布 (`highland`) |
| :---: | :---: |
| ![火山群岛礁湖与海岸侵蚀](./showcase/final/volcanic/aerial.png) | ![苏格兰高地湿地瀑布](./showcase/final/highland/aerial.png) |
| 不对称锯齿黑玄武岩破火山口、深切辐射冲沟、环礁白沙 Motu 与通透浅海 | 镜面自然冰碛大 Loch 清晰倒映双级水雾飞瀑、泥炭湿地与格伦科高地（审计 **95/100**） |

> 完整卫星正射俯视图、四象限水文/侵蚀/坡度诊断图、16-bit 高度图与 DSL 脚本均保存在 [`showcase/final/`](./showcase/final/)。

---

## 核心优势与竞品对比

| 维度 | SideFX Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | **`strath` (`v3.2.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **安装体量** | 3–5 GB+ | ~10 GB | 数百 MB | **`653.8 KB` (`lite` 纯 CPU) / `2.10 MiB` (`full` GPU)** |
| **跨平台支持** | Win / macOS / Linux | **仅限 Windows** | Win 主力 | **全平台单文件：macOS Metal · Linux Vulkan · Win DX12/Vulkan（三端 CI + 自动发布 6 份二进制）** |
| **授权定价** | 订阅制（\$269–\$4,495/年） | 免费限 1K / \$99–\$299 | 免费限 1K / \$119–\$1,999 | **MIT / Apache-2.0 开源免费，无分辨率锁、无核数锁** |
| **物理侵蚀核心** | OpenCL（搭建复杂） | 闭源 GPU | CPU 为主 | **100% GPU 全算子覆盖 `wgpu 31` 显存融合零往返 `GpuSession`（6 大物理核心全部上 GPU：8 邻域浅水方程 + 原子百万雨滴 + 热力崩塌 + 风成盐跃 + 冰川 U 形谷 + 海岸波浪）+ 多核 CPU 精确回退** |
| **遮罩图、GIS 与多级 LOD** | 重型 DCC 管线 | PNG16 / RAW / EXR / Mesh | 分块需高阶付费版 | **一等命名遮罩图（`mask_height/slope/curvature/flow/cavity`、`mask_combine/blur`、`apply_hardness`、选择性 `mask=<name>` 调制）+ 真实 GIS GeoTIFF `.tif` / PNG16 / UE5 `.r16` / Unity `.raw` / `.asc` 双向读写 + 边界锁定水密 `LOD0`–`LOD3` 金字塔（混合 LOD 零裂缝）+ 零 CDN 单文件 HTML5 3D/2D 交互检视器（`--html`）** |
| **AI 原生闭环** | 依赖外部桥接开启数 GB 软件 | 无 | 无 | **`< 250` tokens 管道式 DSL（35 算子）+ RFC 8259 JSON Slim 5 stdio MCP Server + `eval --autofix` 审计修复** |

完整竞品调研报告见 [`COMPETITOR_ANALYSIS.md`](./COMPETITOR_ANALYSIS.md)。

---

## 核心技术体系

1. **双层地质构造引擎 (`src/field.rs` / `src/tectonics.rs` / `src/noise.rs`)**
   - 真实物理米制双层模型（坚硬 `bedrock` + 松散 `sediment` + 空间分层岩性抗侵蚀 `hardness` + 真实三维河流水深 `river_depth`）。
   - 解析导数梯度噪声、Musgrave 锐利 Ridged Multifractal、Swiss Turbulence、多级域扭曲、弧形 Voronoi 板块隆起、倾斜褶皱沉积岩层（Strata/Terrace）、不对称锯齿黑玄武岩破火山口、马蹄湾蜿蜒峡谷与翡翠河床、冰川 U 形谷、环礁群岛与格伦科高地冰碛湖。
2. **100% GPU 融合多物理场侵蚀引擎 (`src/gpu.rs` 6 套 WGSL + `src/erosion.rs`)**
   - **显存驻留零往返融合 `GpuSession`**：全部 6 大侵蚀核心（浅水方程、原子粒子雨滴、热力崩塌、方向性风成侵蚀、冰川 U 形谷磨损、海岸波浪崖蚀）均已原生移植至 WGSL Compute Shader 并接入单次显存融合会话，彻底消除 2K/4K 场景中连续侵蚀算子之间的 GPU↔CPU 回读瓶颈。
   - **8 邻域各向同性浅水方程 Pipe-Model** + **定点原子 (`atomic<i32>`) 百万雨滴** + **严格质量守恒 8 邻域热力/风蚀** + **冰川冰碛与海岸浅滩沉积**。
3. **一等命名遮罩图、真实 GIS GeoTIFF、边界锁定 `LOD0`–`LOD3` 与零 CDN HTML5 检视器 (`src/mask.rs` / `src/io/dem.rs` / `src/io/mesh.rs` / `src/io/html.rs`)**
   - **命名遮罩图（Gaea 2 / Houdini 工作流）**：支持高程、坡度、曲率、汇流与凹腔遮罩生成，支持 `mul/add/sub/min/max/invert` 遮罩代数与分离模糊，`apply_hardness` 岩性绘制以及对构造/侵蚀/植被散布的 `mask=<name>` 选择性调制，并可导出 16-bit 遮罩 PNG（`--export-masks`）。
   - **真实 GIS GeoTIFF & Unity `.raw`**：纯 Rust 零新依赖导出 Float32 GeoTIFF `.tif`（内置 `EPSG:3857` 地理参考标签）与 Unity `.raw`，`import_dem` 同时原生支持 `.tif`、`.png`、`.r16` 与 `.asc`。
   - **边界锁定水密多级 LOD 金字塔 (`LOD0`–`LOD3`)**：强制相邻瓦片共享完全一致的边界顶点链，即使在 `LOD0` 紧邻 `LOD3` 的混合 LOD 拼接下亦严格 **0.000m 零裂缝**。
   - **零 CDN 单文件 HTML5 3D/2D 地形检视器 (`--html`)**：内置航拍/卫星/四联诊断/着色高度图/交互 3D 旋转线框视图，支持鼠标在俯视图任意拖拽划线实时绘制真实米制高程与坡度剖面图。
   - Barnes (2014) Priority-Flood 连通盆地平镜面湖泊（杜绝空心甜甜圈湖）+ 混合 MFD/D8 汇流 + 真实水力几何河道水深 + 陡崖瀑布检测与河道矢量中心线。
   - 8 通道严格归一化 Biome Splatmap + $O(N)$ Bridson 泊松盘植被/岩石点云散布。
   - **UE5 World Partition 无缝分块 (`strath tile`)**：严格 1 像素共享边界行/列 + 统一全局 16-bit 量化量程 + 官方 `ue5_landscape_z_scale` 清单 + 逐块水密 RTIN `.glb`。
   - **一键直出 14 项开箱即用引擎资产**：16-bit PNG、`.r16`、Float32 OpenEXR `.exr`、法线、无阴影 PBR BaseColor Albedo、线性 ORM（AO/Roughness/Wetness）、四通道工业侵蚀遮罩 RGBA、Splatmap、植被 CSV、河道 GeoJSON 与 **100% 拓扑水密 RTIN LOD 网格**（`.glb`/`.obj`/`.usda`）。
4. **金字塔加速 4× SSAA 真水面倒影渲染器与 AI 闭环 (`src/render.rs` / `src/dsl.rs` / `src/eval.rs` / `src/mcp.rs`)**
   - 两级保守 3×3 膨胀 Max-Height 金字塔光线步进加速 + 旋转网格 4× RGSS SSAA + 物理水面真实地形/雪峰/悬崖/瀑布反射追踪 + 瀑布体积水雾光晕 + 积云光斑投影 + ACES Filmic 色调映射。
   - `eval --autofix` 自动审计坡度直方图、异常尖刺、NaN/Inf、无缝拼接接缝、BFS 最大可通行连通域与水体连通性并执行确定性修复。

---

## 同机实测性能与体积（Apple M1 · 8 核 CPU / 8 核 Metal GPU · 16 GB RAM）

完整基准报告与 `/usr/bin/time -l` 系统级峰值 RSS 采样见 [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md)。

| 分辨率 | 8 邻域浅水方程 (200 步 GPU) | 对比 8 核 CPU 加速比 | 分阶段 vs 融合 `GpuSession` (浅水+50万滴+热力) | 水密 RTIN LOD | 完整管线峰值内存 (RSS) |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **1024 × 1024** | **1.40 s** | **6.7×** | 2.93 s → **2.71 s** *(-7.6%)* | **13.2 ms** *(8.8 万面)* | **533 MiB** *(14 项导出 + 1600×900 4× SSAA)* |
| **2048 × 2048** | **5.08 s** | **7.9×** | 11.32 s → **10.39 s** *(-8.2%)* | **25.6 ms** *(18.3 万面)* | **1.15 GiB** *(14 项导出 + 1600×900 4× SSAA)* |
| **2049 × 2049** | *UE5 4×4 无缝分块* | — | **2.27 s 全量导出** *(16 块 `513×513` 瓦片)* | **34.4 万面** *(0.000m 接缝)* | `ue5_z_scale = 555.41%` |
| **4096 × 4096** | **21.53 s** *(1.56 亿单元/秒)* | — | 32.79 s → **30.83 s** *(-6.0%)* | **24.7 ms** *(30.6 万面)* | **3.05 GiB** |

### 两档极致体量编译（`--profile release-lite`）
- **`lite` 档**（纯 CPU 多核，零 GPU 依赖）：**`653.8 KB`**（`669,504 bytes`，稳居 `<= 700 KB` 红线内）
  ```bash
  cargo build --profile release-lite --no-default-features
  ```
- **`full` 正式版**（`wgpu 31` Metal/Vulkan/DX12 Compute + CPU 自动回退）：**`2.10 MiB`**（`2,205,040 bytes`，稳居 `<= 2.35 MiB` 红线内）
  ```bash
  cargo build --profile release-lite
  ```

---

## 快速开始（CLI、UE5 无缝分块与 MCP）

```bash
# 查看硬件计算设备与构建档位
strath info

# 生成 2K 阿尔卑斯雪峰大片 + 自动修复 + 4× RGSS SSAA 渲染 + 全套 GIS/引擎资产 + 单文件 HTML5 检视器
strath build --preset alpine --res 2048 --autofix --render --render-size 1600x900 --aa 2 --export-all --export-masks --html --out out/alpine

# 将 2049x2049 开放世界无缝切分为 16 块标准 UE5 513x513 瓦片并导出边界锁定 LOD0–LOD3 水密网格
strath tile --preset alpine --res 2049 --grid 4x4 --lods 4 --out out/ue5_tiles

# 审计地貌与开放世界可玩性并输出 JSON 报告
strath eval --preset highland --res 1024 --autofix

# 运行同机 1K/2K/4K 融合 GPU vs 分阶段 GPU vs CPU 性能基准
strath bench --sizes 1024,2048,4096 --iters 200 --droplets 500000 --cpu-compare

# 启动 AI 原生 Slim 5 MCP 服务（JSON-RPC 2.0 stdio）
strath mcp
```

### Slim 5 MCP 工具清单
1. `strath_list` — 查询全部 35 个 DSL 地质与遮罩图算子、4 大预设与当前 GPU/CPU 设备
2. `strath_generate` — 从预设或 `< 1,000` tokens 管道式 DSL 执行融合 GPU/CPU 物理地形模拟
3. `strath_eval` — 审计坡度、尖刺、NaN、无缝边界、开放世界可通行性与水体连通性（支持 `autofix`）
4. `strath_render` — 渲染高清 3D 航拍透视图（支持 `aa=2` 4× RGSS SSAA 与真水面倒影）、卫星正射图与四联诊断图
5. `strath_export` — 一键直出 GeoTIFF `.tif`、Float32 `.exr`、16-bit PNG、UE5 `.r16`、Unity `.raw`、法线、PBR Albedo/ORM/侵蚀遮罩、Splatmap、命名遮罩、植被点云、河道 GeoJSON、边界锁定水密 `LOD0`–`LOD3`（`.glb`/`.obj`/`.usda`）及可选零 CDN HTML5 检视器

---

## 32 版本演进与三端 CI 零警告验证

- 三端全自动 CI（`ubuntu-latest`、`macos-latest`、`windows-latest`）+ 标签自动构建 6 份预编译二进制发布工作流（`macos-arm64`、`linux-x86_64`、`windows-x86_64` 含 `SHA256SUMS.txt`）。
- 双模式全量零警告校验：`RUSTFLAGS="-D warnings" cargo test`（`full` GPU 与 `lite` `--no-default-features` 纯 CPU 双模式共 **59/59** 项单元与集成测试全绿）及双模式 `cargo clippy --all-targets -- -D warnings`。
- 完整 32 个版本迭代日志（`v0.1.0` → `v3.2.0`）与 6 轮肉眼审片精修过程见 [`ITERATION_LOG.md`](./ITERATION_LOG.md)。

## 开源协议

MIT OR Apache-2.0 双重授权。
