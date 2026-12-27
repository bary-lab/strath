# `strath` — AI 原生纯 Rust GPU 水力侵蚀地形与开放世界生成器

[English](./README.md) | [简体中文](./README.zh-CN.md)

**`strath`**（*苏格兰盖尔语 / 地质学术语：被河流与冰川深切基岩形成的宽阔岩阶河谷*）是一款**仅 2.01 MiB 单文件、全平台原生、零运行时依赖的纯 Rust GPU 物理侵蚀地形引擎**，正面替代数 GB 体积的 SideFX Houdini HeightFields、仅限 Windows 且收费的 QuadSpinner Gaea 2、World Machine 与 World Creator。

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

| 维度 | SideFX Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | **`strath` (`v3.0.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **安装体量** | 3–5 GB+ | ~10 GB | 数百 MB | **`572.7 KB` (`lite` 纯 CPU) / `2.01 MiB` (`full` GPU)** |
| **跨平台支持** | Win / macOS / Linux | **仅限 Windows** | Win 主力 | **全平台单文件：macOS Metal · Linux Vulkan · Win DX12/Vulkan** |
| **授权定价** | 订阅制（\$269–\$4,495/年） | 免费限 1K / \$99–\$299 | 免费限 1K / \$119–\$1,999 | **MIT / Apache-2.0 开源免费，无分辨率锁、无核数锁** |
| **物理侵蚀核心** | OpenCL（搭建复杂） | 闭源 GPU | CPU 为主 | **`wgpu 31` 显存融合零往返 `GpuSession`（8 邻域浅水方程 + 原子百万雨滴 + 质量守恒热力）+ 风成/冰川/海岸侵蚀 + 多核 CPU 精确回退** |
| **开放世界分块与 PBR** | 重型 DCC 管线 | PNG16 / RAW / EXR / Mesh | 分块需高阶付费版 | **UE5 World Partition 无缝分块（`strath tile`，`0.000m` 共享边 + UE5 Z-Scale）+ 一键直出 14 项工业资产（PNG16 / `.r16` / Float32 `.exr` / 法线 / PBR Albedo / ORM / 四通道侵蚀遮罩 / 8 通道 Splatmap / 植被 CSV / 河道 GeoJSON / 水密 RTIN `.glb`/`.obj`/`.usda`）** |
| **AI 原生闭环** | 依赖外部桥接开启数 GB 软件 | 无 | 无 | **`< 250` tokens 管道式 DSL（24 算子）+ Slim 5 stdio MCP Server + `eval --autofix` 审计修复** |

完整竞品调研报告见 [`COMPETITOR_ANALYSIS.md`](./COMPETITOR_ANALYSIS.md)。

---

## 核心技术体系

1. **双层地质构造引擎 (`src/field.rs` / `src/tectonics.rs` / `src/noise.rs`)**
   - 真实物理米制双层模型（坚硬 `bedrock` + 松散 `sediment` + 空间分层岩性抗侵蚀 `hardness` + 真实三维河流水深 `river_depth`）。
   - 解析导数梯度噪声、Musgrave 锐利 Ridged Multifractal、Swiss Turbulence、多级域扭曲、弧形 Voronoi 板块隆起、倾斜褶皱沉积岩层（Strata/Terrace）、不对称锯齿黑玄武岩破火山口、马蹄湾蜿蜒峡谷与翡翠河床、冰川 U 形谷、环礁群岛与格伦科高地冰碛湖。
2. **显存融合多物理场 GPU/CPU 侵蚀引擎 (`src/gpu.rs` / `src/erosion.rs`)**
   - **显存驻留零往返融合 `GpuSession`**：连续的浅水、雨滴与热力阶段在单次显存会话中完成（零中间 CPU↔GPU 回读，1K/2K/4K 端到端再提速 6.0%–8.2%）。
   - **8 邻域各向同性浅水方程 Pipe-Model**：4 正交 + 4 对角虚拟管道消除十字轴向伪影，严格流量守恒、半拉格朗日输沙、深潭防锅穴衰减，64 步单 CommandEncoder 批提交。
   - **GPU 定点原子 (`atomic<i32>`) 粒子雨滴侵蚀**：65,536 颗雨滴并发波次，旋转对称刷核无毛刺。
   - **严格质量守恒 8 邻域热力崩塌 + 方向性风成侵蚀 (`erode_wind`)** + **冰川 U 形谷磨损** + **海岸波浪侵蚀**。
3. **水文网络、生态群落、UE5 无缝分块与 PBR 资产直出 (`src/hydrology.rs` / `src/biome.rs` / `src/tiling.rs` / `src/io/`)**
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
- **`lite` 档**（纯 CPU 多核，零 GPU 依赖）：**`572.7 KB`**（`586,448 bytes`，远低于 `<= 1.2 MB` 门槛）
  ```bash
  cargo build --profile release-lite --no-default-features
  ```
- **`full` 正式版**（`wgpu 31` Metal/Vulkan/DX12 Compute + CPU 自动回退）：**`2.01 MiB`**（`2,105,536 bytes`，远低于 `<= 4.0 MB` 门槛）
  ```bash
  cargo build --profile release-lite
  ```

---

## 快速开始（CLI、UE5 无缝分块与 MCP）

```bash
# 查看硬件计算设备与构建档位
strath info

# 生成 2K 阿尔卑斯雪峰大片 + 自动修复 + 1600x900 4× RGSS SSAA 真倒影渲染 + 全套 14 项工业格式直出
strath build --preset alpine --res 2048 --autofix --render --render-size 1600x900 --aa 2 --export-all --out out/alpine

# 将 2049x2049 开放世界无缝切分为 16 块标准 UE5 World Partition 513x513 瓦片（0.000m 接缝）
strath tile --preset alpine --res 2049 --grid 4x4 --out out/ue5_tiles

# 审计地貌与开放世界可玩性并输出 JSON 报告
strath eval --preset highland --res 1024 --autofix

# 运行同机 1K/2K/4K 融合 GPU vs 分阶段 GPU vs CPU 性能基准
strath bench --sizes 1024,2048,4096 --iters 200 --droplets 500000 --cpu-compare

# 启动 AI 原生 Slim 5 MCP 服务（JSON-RPC 2.0 stdio）
strath mcp
```

### Slim 5 MCP 工具清单
1. `strath_list` — 查询全部 24 个 DSL 地质算子、4 大预设与当前 GPU/CPU 设备
2. `strath_generate` — 从预设或 `< 1,000` tokens 管道式 DSL 执行融合 GPU/CPU 物理地形模拟
3. `strath_eval` — 审计坡度、尖刺、NaN、无缝边界、开放世界可通行性与水体连通性（支持 `autofix`）
4. `strath_render` — 渲染高清 3D 航拍透视图（支持 `aa=2` 4× RGSS SSAA 与真水面倒影）、卫星正射图与四联诊断图
5. `strath_export` — 一键直出 14 项游戏引擎资产（16-bit PNG、`.r16`、Float32 `.exr`、法线、PBR Albedo、ORM、四通道侵蚀遮罩、Splatmap、植被点云、河道 GeoJSON 与水密 `.glb`/`.obj`/`.usda`）

---

## 30 版本演进与双模式零警告验证

- 双模式全量零警告校验：`RUSTFLAGS="-D warnings" cargo test`（`full` GPU 与 `lite` `--no-default-features` 纯 CPU 双模式共 **39/39** 项单元与集成测试全绿）及双模式 `cargo clippy --all-targets -- -D warnings`。
- 完整 30 个本地版本迭代日志（`v0.1.0` → `v3.0.0`）与 6 轮肉眼审片精修过程见 [`ITERATION_LOG.md`](./ITERATION_LOG.md)。

## 开源协议

MIT OR Apache-2.0 双重授权。
