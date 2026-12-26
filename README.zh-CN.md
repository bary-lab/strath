# `strath` — AI 原生纯 Rust GPU 水力侵蚀地形与开放世界生成器

[English](./README.md) | [简体中文](./README.zh-CN.md)

**`strath`**（*苏格兰盖尔语 / 地质学术语：被河流与冰川深切基岩形成的宽阔岩阶河谷*）是一款**仅 1.98 MiB 单文件、全平台原生、零运行时依赖的纯 Rust GPU 物理侵蚀地形引擎**，正面替代数 GB 体积的 SideFX Houdini HeightFields、仅限 Windows 且收费的 QuadSpinner Gaea 2、World Machine 与 World Creator。

---

## 四大电影/开放世界级地貌大片实拍（2048×2048 GPU 物理侵蚀 · 1600×900 内置光线步进渲染）

以下 4 幅大片全部仅由 `< 220` tokens 的 `strath` 管道式 DSL 在 Apple M1 Metal GPU 上端到端生成，并由内置物理大气与水体光线步进渲染器直接出片——**无需 Blender、无需 UE5、零外部贴图**：

| 阿尔卑斯雪峰冰川峡谷 (`alpine`) | 大峡谷红岩沉积层与蜿蜒河道 (`canyon`) |
| :---: | :---: |
| ![阿尔卑斯雪峰冰川峡谷](./showcase/final/alpine/aerial.png) | ![大峡谷红岩沉积层与蜿蜒河道](./showcase/final/canyon/aerial.png) |
| 锐利花岗岩刃脊、高对比厚雪冰川、冰斗湖与深松林谷地 | 四层红砂岩/赤陶/赭石沉积阶崖、马蹄湾深切曲流与黄金时刻光影 |

| 火山群岛礁湖与海岸侵蚀 (`volcanic`) | 苏格兰高地湿地瀑布 (`highland`) |
| :---: | :---: |
| ![火山群岛礁湖与海岸侵蚀](./showcase/final/volcanic/aerial.png) | ![苏格兰高地湿地瀑布](./showcase/final/highland/aerial.png) |
| 蓝宝石破火山口湖、雨林放射状冲沟、浅滩绿松石礁湖与无缝太平洋 | 镜面自然冰碛大 Loch、双级玄武岩飞瀑、泥炭湿地与秋褐石南（审计 **100/100**） |

> 完整卫星正射俯视图、四象限水文/侵蚀/坡度诊断图、16-bit 高度图与 DSL 脚本均保存在 [`showcase/final/`](./showcase/final/)。

---

## 核心优势与竞品对比

| 维度 | SideFX Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | **`strath` (`v2.0.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **安装体量** | 3–5 GB+ | ~10 GB | 数百 MB | **`556 KB` (`lite` 纯 CPU) / `1.98 MiB` (`full` GPU)** |
| **跨平台支持** | Win / macOS / Linux | **仅限 Windows** | Win 主力 | **全平台单文件：macOS Metal · Linux Vulkan · Win DX12/Vulkan** |
| **授权定价** | 订阅制（\$269–\$4,495/年） | 免费限 1K / \$99–\$299 | 免费限 1K / \$119–\$1,999 | **MIT / Apache-2.0 开源免费，无分辨率锁、无核数锁** |
| **物理侵蚀核心** | OpenCL（搭建复杂） | 闭源 GPU | CPU 为主 | **`wgpu 31` WGSL Compute（8 邻域浅水方程 + 原子百万雨滴 + 质量守恒热力崩塌）+ 多核 CPU 精确回退** |
| **工业资产直出** | 重型 DCC 管线 | PNG16 / RAW / EXR / Mesh | PNG16 / RAW / Mesh | **零臃肿直出 16-bit PNG、`.r16`、Float32 `.exr`、法线、8 通道 Splatmap、泊松盘植被 `.csv`、河道 `.geojson`、水密 RTIN LOD (`.glb`/`.obj`/`.usda`)** |
| **AI 原生闭环** | 依赖外部桥接开启数 GB 软件 | 无 | 无 | **`< 250` tokens 管道式 DSL + Slim 5 stdio MCP Server + `eval --autofix` 审计修复** |

完整竞品调研报告见 [`COMPETITOR_ANALYSIS.md`](./COMPETITOR_ANALYSIS.md)。

---

## 核心技术体系

1. **双层地质构造引擎 (`src/field.rs` / `src/tectonics.rs` / `src/noise.rs`)**
   - 真实物理米制双层模型（坚硬 `bedrock` + 松散 `sediment` + 空间分层岩性抗侵蚀 `hardness`）。
   - 解析导数梯度噪声、Musgrave 锐利 Ridged Multifractal、Swiss Turbulence、多级域扭曲、弧形 Voronoi 板块隆起、倾斜褶皱沉积岩层（Strata/Terrace）、复式破火山口、马蹄湾蜿蜒峡谷、冰川 U 形谷、环礁群岛与苏格兰高地台地。
2. **多物理场 GPU/CPU 侵蚀引擎 (`src/gpu.rs` / `src/erosion.rs`)**
   - **8 邻域各向同性浅水方程 Pipe-Model**：4 正交 + 4 对角虚拟管道消除十字轴向伪影，严格流量缩放守恒、半拉格朗日回溯输沙、深水潭防锅穴物理衰减，64 步单 CommandEncoder 批提交。
   - **GPU 定点原子 (`atomic<i32>`) 粒子雨滴侵蚀**：65,536 颗雨滴并发波次，旋转对称刷核无单像素毛刺，刻画刀削斧劈的树枝状山坡冲沟。
   - **严格质量守恒 8 邻域热力/碎石坡侵蚀**：区分硬岩悬崖安息角与松散碎石安息角，实测质量守恒误差 `< 1e-4`。
   - **冰川 U 形谷磨损与冰碛沉积** + **海岸波浪海蚀崖与浅滩砂沉积**。
3. **水文网络、生态群落与水密资产导出 (`src/hydrology.rs` / `src/biome.rs` / `src/io/`)**
   - Barnes (2014) Priority-Flood 连通盆地填洼（严格平镜面湖泊、杜绝空心甜甜圈湖）+ 混合 MFD/D8 汇流面积 + 河床自适应雕琢 + 陡崖瀑布检测与河道矢量中心线。
   - 8 通道严格归一化 Biome Splatmap + $O(N)$ Bridson 泊松盘植被/岩石点云散布。
   - 零外部重依赖导出 16-bit PNG、UE5/Unity `.r16`、Float32 OpenEXR `.exr` 及基于 Evans/Martini 的 **100% 拓扑水密 RTIN 自适应 LOD 网格**（`.glb` / `.obj` / `.usda`）。
4. **电影级内置航拍渲染器与 AI 闭环 (`src/render.rs` / `src/dsl.rs` / `src/eval.rs` / `src/mcp.rs`)**
   - 双线性亚像素光线步进渲染器：解析地形软阴影、8 方向 4 尺度视界 AO、Beer-Lambert 水深光谱吸收 + Schlick Fresnel 倒影、Rayleigh/Mie 物理天空、高空积云阴影光斑、树冠微绒毛法线、ACES Filmic 色调映射。
   - `eval --autofix` 自动审计坡度直方图、异常单像素尖刺、NaN/Inf、无缝拼接接缝、BFS 最大可通行连通域与水体连通性并执行确定性修复。

---

## 同机实测性能与体积（Apple M1 · 8 核 CPU / 8 核 Metal GPU · 16 GB RAM）

完整基准报告与 `/usr/bin/time -l` 系统级内存采样见 [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md)。

| 分辨率 | 8 邻域浅水方程 (200 步 GPU) | 对比 8 核 CPU 加速比 | 50 万颗雨滴 (GPU) | 8 邻域热力 (60 步 GPU) | 水密 RTIN LOD | 完整管线峰值内存 (RSS) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **1024 × 1024** | **1.24 s** *(6.2 ms/步)* | **6.3×** | **1.33 s** | **238 ms** *(5.8×)* | **28.4 ms** *(8.8 万面)* | **505 MiB** |
| **2048 × 2048** | **5.24 s** *(26.2 ms/步)* | **6.0×** | **4.26 s** | **880 ms** *(6.7×)* | **17.3 ms** *(18.3 万面)* | **1.05 GiB** |
| **4096 × 4096** | **20.16 s** *(1.66 亿单元/秒)* | — | **7.71 s** | **3.45 s** | **24.5 ms** *(30.6 万面)* | **3.05 GiB** |

### 两档极致体量编译（`--profile release-lite`）
- **`lite` 档**（纯 CPU 多核，零 GPU 依赖）：**`556 KB`**（`569,728 bytes`，远低于 `<= 1.2 MB` 门槛）
  ```bash
  cargo build --profile release-lite --no-default-features
  ```
- **`full` 正式版**（`wgpu 31` Metal/Vulkan/DX12 Compute + CPU 自动回退）：**`1.98 MiB`**（`2,072,304 bytes`，远低于 `<= 4.0 MB` 门槛）
  ```bash
  cargo build --profile release-lite
  ```

---

## 快速开始（CLI 与 MCP）

```bash
# 查看硬件计算设备与构建档位
strath info

# 生成 2K 阿尔卑斯雪峰大片 + 自动修复 + 1600x900 航拍渲染 + 全工业格式导出
strath build --preset alpine --res 2048 --autofix --render --render-size 1600x900 --export-all --out out/alpine

# 审计地貌与开放世界可玩性并输出 JSON 报告
strath eval --preset highland --res 1024 --autofix

# 运行同机 1K/2K/4K GPU vs CPU 性能基准
strath bench --sizes 1024,2048,4096 --iters 200 --droplets 500000 --cpu-compare

# 启动 AI 原生 Slim 5 MCP 服务（JSON-RPC 2.0 stdio）
strath mcp
```

### Slim 5 MCP 工具清单
1. `strath_list` — 查询全部 21 个 DSL 地质算子、4 大预设与当前 GPU/CPU 设备
2. `strath_generate` — 从预设或 `< 1,000` tokens 管道式 DSL 执行物理地形模拟
3. `strath_eval` — 审计坡度、尖刺、NaN、无缝边界、开放世界可通行性与水体连通性（支持 `autofix`）
4. `strath_render` — 渲染高清 3D 航拍透视图、卫星正射图与四联诊断图
5. `strath_export` — 一键导出 16-bit PNG、`.r16`、Float32 `.exr`、法线、Splatmap、植被点云、河道 GeoJSON 与水密 `.glb`/`.obj`/`.usda`

---

## 演进与质量保障

- 全量零警告校验：`RUSTFLAGS="-D warnings" cargo test`（GPU + Lite CPU 双模式共 **33/33** 项单元与集成测试）及双模式 `cargo clippy --all-targets -- -D warnings`。
- 完整 20 个本地迭代版本记录与多轮肉眼审片改进过程见 [`ITERATION_LOG.md`](./ITERATION_LOG.md)。

## 开源协议

MIT OR Apache-2.0 双重授权。
