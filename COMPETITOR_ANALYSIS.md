# 竞品深度分析与生态空白调研 (`COMPETITOR_ANALYSIS.md`)

> 调研日期：2026-12-26 | 目标引擎：**`strath`** — 纯 Rust AI 原生 GPU 水力侵蚀地形与开放世界生成器

---

## 1. 老牌商业与工业级地形工具对比

| 维度 | SideFX Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | World Creator (3/4) | **`strath` (目标定位)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心范式** | 全套 3D/VFX 程序化软件内置 2D Volume 节点 | 艺术家导向的纯地形节点图 (Erosion 2 / God Mode) | 经典数学确定性节点图 + 分块大世界 | 实时 GPU 图层 + 笔刷雕刻滤镜栈 | **AI 原生管道式 DSL + 多物理场 GPU/CPU 节点引擎** |
| **安装体积** | **3 – 5 GB+**（核心安装包及资产库） | **~10 GB**（含缓存与节点库） | 数百 MB（传统桌面安装包） | **~1 GB+**（不含数 GB 材质包） | **`lite` <= 1.2 MB / `full (wgpu)` <= 4.0 MB 单文件** |
| **跨平台支持** | Win / macOS / Linux | **仅限 Windows 10/11**（无原生 macOS/Linux） | 主力 Windows（macOS 受限，无 Linux） | Win / macOS / Linux (Vulkan 1.3) | **全平台原生单文件**（macOS Metal / Linux Vulkan / Win DX12+Vulkan） |
| **授权与定价** | 订阅制（Indie \$269/年，Core/FX 数千美元/年） | 买断制（免费版限 1K 非商用；Indie \$99 / Pro \$199 / Ent \$299） | 买断制（免费版限 1K/4线程；Indie \$119 / Pro \$299 / Studio \$1,999） | 买断制（个人 \$149 / 企业 \$899 每席位） | **完全开源免费，无分辨率锁、无线程锁、无商业限制** |
| **硬件门槛** | 推荐 32 GB+ RAM，高内存占用 | 必须独立 GPU + 16–32 GB RAM | Pro 版才解锁全核 AVX-512 | 强依赖高性能 GPU | **双档设计**：`lite` 零 GPU 多核 CPU；`full` `wgpu` 毫秒/秒级 GPU Compute |
| **水力/热力物理** | 强（OpenCL 加速浅水/热力，需复杂节点搭建） | 极强（Erosion 2 写实侵蚀与沉积遮罩） | 强（经典粒子与流动侵蚀，稳定但较慢） | 强（实时 GPU 过滤侵蚀） | **混合双求解器**：8 邻域浅水方程 Pipe-Model + 粒子雨滴 + 双层岩性硬度 + 热力安息角 + 冰川/海岸 |
| **水文与生态** | 需组合复杂节点与 VEX 脚本 | 内置河流与数据遮罩 | 内置 Flow/Water 与分块 | 内置生物群落滤镜 | **开箱即用**：Priority-Flood 填洼湖泊 + MFD 汇流 + 河道矢量/瀑布检测 + 8 通道 Biome Splatmap + 泊松盘植被点云 |
| **工业资产直出** | 全格式但极度笨重 | 16-bit PNG/RAW/EXR、Mesh | 16-bit Heightmap/Splatmap/Mesh | Heightmap/Splatmap/Mesh | **原生零依赖直出**：16-bit PNG / `.r16` / Float32 `.exr` / 法线 / Splatmap / 水密 RTIN LOD (`.glb`/`.obj`/`.usda`) |
| **AI 原生 / MCP** | 仅靠外部社区桥接（需开启数 GB Houdini 进程） | 无原生 MCP / 难以由 LLM 无头驱动 | 无原生 AI 接口，脚本较古老 | GUI 强绑定，无轻量 CLI/MCP | **原生 `< 1,000` tokens 管道 DSL + Slim 5 MCP Server + `eval --autofix` 自动审计闭环** |

---

## 2. 现有开源生态与 MCP 桥接工具痛点分析

### 2.1 `houdini-bridge-mcp` / `fxhoudinimcp` / `houdini-mcp`
- 现有生态（如 `eviscerations/houdini-bridge-mcp`、`healkeiser/fxhoudinimcp`、`ysk424/houdini-mcp`）通过 IPC/TCP 把 Claude/Codex 桥接到正在运行的 SideFX Houdini 桌面会话中。
- **核心短板**：
  1. **部署极重**：必须安装并运行数 GB 体积的商业 Houdini 软件及商业授权，无法在 CI/CD、无头服务器、轻量开发环境或 macOS 笔记本上即插即用。
  2. **高延迟与高错误率**：LLM 必须操控庞大晦涩的 Houdini SOP/HeightField 参数名，容易出现节点连接错误或参数名幻觉，且每次调试需要跨越 IPC 通信与 GUI 重绘。
  3. **缺少内置地貌与可玩性审计**：无法自动闭环检测坡度直方图、单像素异常尖刺、无缝拼接边界、开放世界可通行连通域或水体连通性。

### 2.2 现有开源 Rust / GPU 地形生成项目
调研 GitHub 与 crates.io 现有开源项目发现呈现明显的**碎片化**：
- **`kaylendog/kosmos`**（Rust + WebGPU）：侧重于噪声与瓦片化原型探索，缺乏工业级 16-bit/EXR/USDA/RTIN-LOD 完整资产导出、完整水文填洼湖泊与 AI MCP 闭环。
- **`danemadsen/nerthus`**（Rust + egui）：仿 Gaea 的桌面 GUI 实验项目，依赖重型 GUI 框架，缺少无头 CLI 管道 DSL、物理航拍离线渲染和 MCP 接口。
- **`Elumenix/HydroErosion` / `loimabean/terrain-gen`**：多为单一算法演示 Demo（仅粒子或仅基础渲染），缺乏双层基岩/沉积岩性模型、热力崩塌、Priority-Flood 湖泊与多群落 Splatmap。
- **`fabio-t/terrain-generator`**：纯 CPU 单线程实现，大尺寸（2K/4K）性能瓶颈显著，且缺少 GPU 加速与电影级内置航拍渲染验收。
- **底层散装 Crates（`fastnoise-lite`、`martini`、`startin`、`lidar-rs`）**：各自只解决单一环节（噪声、三角化或 GIS 填洼），没有整合为面向游戏/影视/AI Agent 的一体化高性能可执行引擎。

---

## 3. 市场与技术空白结论

目前全球开源与商业生态中**极度稀缺**满足以下全部特征的一体化引擎：
1. **极致轻量跨平台单文件**：无运行时依赖、`lite <= 1.2 MB`（纯 CPU 多核零 GPU）、`full <= 4.0 MB`（`wgpu` 原生 Metal / Vulkan / DX12 Compute 加速），彻底摆脱 3–10 GB 重型商业软件和 Windows 锁定。
2. **真物理双层地质侵蚀引擎**：将构造板块、沉积岩层硬度、浅水方程网格流（河谷/冲积扇）、粒子雨滴（细密冲沟）、热力安息角（碎石坡）、冰川/海岸侵蚀与 Priority-Flood 湖泊水文无缝串联，彻底告别“圆钝塑料 Perlin 山包”。
3. **端到端工业级资产 + 电影级航拍渲染**：无需打开 Blender/UE5，自带四叉树光线步进物理天空航拍渲染器用于视觉闭环验证，同时直接输出 16-bit PNG / `.r16` / Float32 `.exr` / Splatmap / 泊松盘植被 / 水密自适应 LOD 网格（`.glb`/`.obj`/`.usda`）。
4. **AI Agent 原生工作流**：紧凑到 `< 1,000` tokens 的管道式地形 DSL + 仅 5 个高内聚工具的 Slim MCP Server + `eval --autofix` 自动化地貌与游戏可玩性审计修复闭环。

这正是 **`strath`** 的核心定位与不可替代价值。
