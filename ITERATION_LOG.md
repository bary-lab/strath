# `strath` 迭代日志 (`ITERATION_LOG.md`)

> 全自主本地演进日志 | 纯 Rust AI 原生 GPU 水力侵蚀地形与开放世界生成器

---

## `v0.1.0` — 竞品调研、双层高度场骨架与 16-bit PNG 基线
- 完成全网竞品分析 [`COMPETITOR_ANALYSIS.md`](./COMPETITOR_ANALYSIS.md)（Gaea 2 / World Machine / Houdini HeightFields / World Creator / `houdini-bridge-mcp` / Rust 开源生态）。
- 初始化本地仓库 `strath`（6 字母无撞车，地质学"岩阶河谷"）。
- 实现双层物理高度场 [`src/field.rs`](./src/field.rs)（`bedrock` + `sediment` + `hardness` + 水文/侵蚀诊断图层，真实米制尺度）。
- 实现零依赖 `std::thread::scope` 多核行并行调度器 [`src/parallel.rs`](./src/parallel.rs)。
- 实现解析导数 Gradient Noise、Musgrave Ridged Multifractal、Swiss Turbulence 与周期无缝噪声 [`src/noise.rs`](./src/noise.rs)。
- 实现纯 Rust 零重依赖 16-bit 灰度 / 8-bit RGB & RGBA PNG 编码器 [`src/io/png.rs`](./src/io/png.rs)。
- **验证**：6/6 单元测试通过（含解析导数精度、16-bit 无损回环、双层岩性侵蚀、无缝边界）、`clippy -D warnings` 零警告。
- **二进制实测**：`release-lite` (`--no-default-features`) = **329 KB (`336,384 bytes`)**（远低于 `<= 1.2 MB` 硬门槛）。

## `v0.2.0` — 全套地质构造与地貌基底节点引擎
- 新增 [`src/tectonics.rs`](./src/tectonics.rs)，实现 9 大非塑料感地质构造节点：
  - `apply_ridged`（Musgrave 锐利阿尔卑斯刃脊）
  - `apply_swiss`（解析导数斜率抑制 Swiss Turbulence）
  - `apply_fbm`（多阶旋转 FBM）
  - `apply_domain_warp`（双场域向量褶皱扭曲）
  - `apply_tectonic_voronoi`（Voronoi 板块碰撞造山带 + 推覆断层崖）
  - `apply_strata_terrace`（非均匀倾斜褶皱沉积岩层 + 同步生成软硬交替 `hardness` 岩性场）
  - `apply_volcano_caldera`（双曲复式火山锥 + 塌陷破火山口 + 放射状岩浆脊与泻湖缺口）
  - `apply_canyon_meander`（马蹄湾蜿蜒深切主峡谷 + 树枝状支峡谷）
  - `apply_glacial_valley`、`apply_island_archipelago`、`apply_highland_escarpment`
- **验证**：8/8 单元测试通过、`RUSTFLAGS="-D warnings"` + `clippy -D warnings` 零警告。

## `v0.3.0` — 多核物理侵蚀核心（浅水方程 + 粒子雨滴 + 热力崩塌 + 冰川 + 海岸）
- 新增 [`src/erosion.rs`](./src/erosion.rs) 实现 5 大多物理场 CPU 多核参考求解器：
  - **8 邻域各向同性浅水方程网格流**（Pipe-Model SWE，消除纯 4 管十字伪影，严格流量 $K$ 缩放保证水体非负，双层基岩/沉积+岩性硬度差异侵蚀，半拉格朗日输沙）
  - **粒子雨滴水力侵蚀**（预计算旋转对称侵蚀刷核、惯性追踪、双线性坡度、无单像素尖刺）
  - **严格质量守恒 8 邻域热力/碎石坡侵蚀**（区分硬岩悬崖安息角与松散碎石安息角，实测质量守恒相对误差 `< 1e-4`）
  - **冰川 U 形谷磨损与冰碛沉积** + **海岸波浪海蚀崖与浅滩砂沉积**
- **验证**：11/11 单元测试通过、`RUSTFLAGS="-D warnings"` + `clippy -D warnings` 零警告。

## `v0.4.0` — `wgpu` Metal/Vulkan/DX12 Compute GPU 侵蚀引擎与双档体积锁死
- 新增 [`src/gpu.rs`](./src/gpu.rs) 跨平台 `wgpu 31` Compute 管线（macOS Metal / Linux Vulkan / Windows DX12+Vulkan）及自动精确 CPU 回退：
  - 内嵌 3 套 WGSL Compute Shaders：`SHALLOW_WATER_WGSL`（8 邻域 Pipe-Model + 双层岩性硬度 + 半拉格朗日输沙，32 步单 CommandEncoder 批提交）、`THERMAL_WGSL`（严格质量守恒 8 邻域双安息角崩塌）、`DROPLET_WGSL`（定点数 `atomic<i32>` 并发百万雨滴无竞争刷核侵蚀）。
  - 动态请求适配器完整 `limits()`（Apple M1 单 Buffer 上限 **4095 MiB**，支持 4096×4096 GPU 原生计算）。
- **验证**：Full(GPU) 与 Lite(CPU) 双模式 13/13 测试通过、`clippy -D warnings` 零警告；实测 GPU vs CPU 热力质量守恒误差 `< 1e-4`、高程最大偏差 `< 1e-2`。
- **双档 `release-lite` 真实链接体积实测**：
  - `lite`（纯 CPU 零 GPU）：**361 KB (`369,680 bytes`)**（门槛 `<= 1.2 MB`）
  - `full`（含完整 `wgpu` Metal + 3 套 WGSL）：**1.82 MB (`1,905,856 bytes`)**（门槛 `<= 4.0 MB`）

## `v0.5.0` — 水文网络求解器（Priority-Flood 湖泊 + MFD 汇流 + 河床雕刻 + 瀑布检测）
- 新增 [`src/hydrology.rs`](./src/hydrology.rs)：
  - **Barnes (2014) Priority-Flood 精确填洼**：提取封闭盆地高山冰斗湖、火山口湖与谷底湖泊 (`hf.lake`)，平坦区域加微梯度防死锁。
  - **Freeman MFD 多流向汇流面积**：拓扑降序遍历（无环），地形雨调制，刻画自然分形树枝水系 (`hf.flow`)。
  - **水力几何河床自适应雕刻** + 河岸侧向平滑。
  - **瀑布落差检测 (`WaterfallSite`)** 与 **主干河道中心线矢量化 (`RiverPolyline`)**。
- **验证**：15/15 单元测试通过（含精确堰塞口水位填洼、人工断崖瀑布命中与河道提取）、`clippy -D warnings` 零警告。

## `v0.6.0` — 生态群落 8 通道 Splatmap 与 Bridson 泊松盘植被散布
- 新增 [`src/biome.rs`](./src/biome.rs)：
  - 基于海拔、坡度、Laplacian 曲率、太阳朝向日照（Insolation）、地形湿润指数（TWI）、沉积/冲刷、岩性硬度，自动生成严格归一化（$\sum w = 1$）的 **8 通道语义 Biome Splatmap**（雪/冰、悬崖岩、高山草甸/石南/灌丛、针叶林/热带林、碎石坡/河滩砂石、湿地/泥炭/河岸、沉积岩阶/火山玄武岩、水体），内置 `Alpine` / `Canyon` / `Volcanic` / `Highland` 4 大生态主题。
  - 实现 $O(N)$ 网格加速 **Bridson Poisson-Disk Sampling** 植被/漂砾点云散布（严格最小间距、坡度过滤、避水避雪）。
- **验证**：17/17 单元测试通过（全主题权重归一化、泊松盘最小间距与避水校验）、`clippy -D warnings` 零警告。

## `v0.7.0` — 全工业格式资产直出与 RTIN 水密自适应 LOD 网格
- 新增 [`src/io/raster.rs`](./src/io/raster.rs)：纯 Rust 零重依赖导出 **16-bit PNG**、**16-bit RAW `.r16`**（UE5/Unity 标准）、**32-bit Float OpenEXR 2.0 `.exr`**（绝对米制浮点无量化损失）、切线空间法线图 PNG、8 通道 Biome Splatmap RGBA PNG、泊松盘植被 `.csv` 与河道矢量 `.geojson`。
- 新增 [`src/io/mesh.rs`](./src/io/mesh.rs)：基于 Evans (1997) / Martini 的自底向上误差传播 **RTIN 自适应 LOD 网格简化器**，内置拓扑水密验证器（内部边严格共享 2 次、零 T-junction 裂缝、零退化三角形），直出二进制 **glTF 2.0 `.glb`**、Wavefront **`.obj`** 与 OpenUSD **`.usda`**。
- **验证**：21/21 单元测试通过（LOD0/LOD1/LOD2 全部拓扑水密校验通过、EXR/R16/GLB/OBJ/USDA 格式头与载荷校验通过）、`clippy -D warnings` 零警告。

## `v0.8.0` — 内置电影级 3D 航拍光线步进渲染器、卫星俯视图与四联诊断图
- 新增 [`src/render.rs`](./src/render.rs)：
  - **3D 航拍透视光线步进渲染器**：6 次二分亚像素表面求精、解析地形软阴影射线、8 方向多尺度视界 AO、Beer-Lambert 水深吸收 + Schlick Fresnel 反射 + 太阳高光、Rayleigh/Mie 物理天空与高空云层、低海拔谷底薄雾 + 远山空气透视 + ACES Filmic 色调映射。
  - **主题地质微着色**：分别针对 `Alpine`、`Canyon`、`Volcanic`、`Highland` 定制真实矿岩色带、湿润岸线压暗、河道反光与瀑布白沫。
  - **卫星正射俯视图 (`render_satellite`)** 与 **2×2 四象限诊断图 (`render_diagnostic`)**（海拔等高线 / 侵蚀沉积双极 / 河网湖泊瀑布 / 坡度可通行性）。
- **验证**：22/22 单元测试通过、`clippy -D warnings` 零警告。

## `v0.9.0` — 管道式地形节点 DSL（`< 250` tokens）与 `eval --autofix` 地貌可玩性审计
- 新增 [`src/dsl.rs`](./src/dsl.rs)：AI 原生极简管道式节点 DSL（支持 `world / ridged / swiss / fbm / warp / tectonic / strata / volcano / canyon / glacial_valley / island / highland / normalize / erode_sw / erode_drop / thermal / erode_glacial / erode_coastal / hydro / biome / scatter` 21 个地质算子）与 4 大电影级预设（`alpine`、`canyon`、`volcanic`、`highland`，每套仅 ~130–180 tokens，远小于 `< 1,000` tokens 门槛）。
- 新增 [`src/eval.rs`](./src/eval.rs)：完整地貌与开放世界可玩性审计（坡度直方图、8 邻域中位数异常尖刺检测、NaN/Inf 检测、无缝拼接边界检查、BFS 最大可通行连通域占比、水体连通性报告、16-bit 量化步长审计）与确定性 `--autofix` 修复引擎。
- **验证**：24/24 单元测试通过（含 4 大预设端到端执行与注入 NaN/尖刺/破损接缝自动修复验证）、`clippy -D warnings` 零警告。

## `v1.0.0` — AI 原生 Slim 5 MCP Server 与全功能生产级 CLI 里程碑
- 新增 [`src/mcp.rs`](./src/mcp.rs)：纯 Rust 零依赖 JSON 解析/序列化器 + 标准 JSON-RPC 2.0 stdio **Slim 5 工具 MCP Server**（`strath_list`, `strath_generate`, `strath_eval`, `strath_render`, `strath_export`）。
- 升级 [`src/main.rs`](./src/main.rs)：完整子命令体系 `info / presets / build / eval / bench / mcp`。
- **验证**：Full(GPU) & Lite(CPU) 双档 25/25 单元测试全绿（含 MCP 5 工具完整生命周期端到端测试）、双档 `clippy -D warnings` 零警告。
- **双档 `release-lite` 单文件体量实测**：
  - `lite`（纯 CPU 零 GPU）：**540 KB (`553,152 bytes`)**（硬门槛 `<= 1.2 MB`）
  - `full`（完整 `wgpu` Metal GPU Compute）：**1.96 MB (`2,055,712 bytes`)**（硬门槛 `<= 4.0 MB`）

## `v1.1.0` — 第 1 轮审片物理重构：水文根治与真实地球地质纵横比
- 基于 `v1.0.0` 四大片肉眼审片与四联诊断图发现的根因进行外科手术级重构：
  - **水文根治 ([`src/hydrology.rs`](./src/hydrology.rs))**：改用连通盆地 BFS 整体湖泊判定（彻底消除“空心甜甜圈湖”并保证绝对水平镜面水位）；按网格面积缩放汇流阈值，严格限定瀑布仅发生在主干大河跃过陡峭断崖处（彻底根除满山坡白色斑马条假瀑布）。
  - **地质构造重构 ([`src/tectonics.rs`](./src/tectonics.rs))**：重塑 `apply_tectonic_voronoi`（消除规则多边形蜂窝墙，改为强烈扭曲的宏伟弧形造山山脉）；重塑 `apply_volcano_caldera`（彻底移除 `sin(angle*11)` 橘子瓣伪影，改为自然分形岩浆脊+后续百万雨滴物理冲沟）；重塑 `apply_canyon_meander`（单调下坡河床+Tonto Platform 大峡谷三级台地）；重塑 `apply_island_archipelago` 与 `apply_highland_escarpment`（开阔珊瑚礁湖环礁与苏格兰瀑布谷地+Loch 湖泊）。
  - **真实地球纵横比 ([`src/dsl.rs`](./src/dsl.rs))**：世界尺度升级为 7.8–9.6 km，消除过度垂直夸张，同步提升雨滴侵蚀密度以刻画清晰树枝冲沟。
- **验证**：26/26 单元测试通过（新增平镜面无空心湖测试）、`clippy -D warnings` 零警告。

## `v1.2.0` — 第 2 轮视觉大升级：国家地理级光学渲染、双线性微材质与黄金构图
- 重构 [`src/render.rs`](./src/render.rs) 与 [`src/biome.rs`](./src/biome.rs)，彻底解决 `v1.0.0` 审片中发现的“发灰洗白、锯齿采样与构图逼仄”问题：
  - **连续双线性属性采样**：对法线、AO、8 通道 Biome、冲刷 `wear`、沉积 `deposition`、汇流与瀑布全面双线性插值，并叠加 2 阶解析导数岩石微法线扰动。
  - **高动态黄金时刻光影**：深钴蓝 Rayleigh 天空（锐利地平线衰减）+ 暖金直射光 vs 深蓝冷阴影对比 + 8 方向 4 尺度强化 AO + 克制清澈的空气透视 + 火山群岛无限深蓝外海平面（消除边缘悬浮切边）。
  - **四大主题地质微色带重构**：阿尔卑斯陡坡刮雪露深炭青花岗岩刃脊与谷底深松林、大峡谷红墙/赤陶/赭石/奶白四层沉积砂岩、火山岛深翠热带雨林与翡翠浅滩珊瑚礁、苏格兰高地紫褐石南+金秋羊齿+翠绿泥炭苔藓+柔丝飞瀑。
  - 精调 4 大片国家地理黄金航拍机位。
- **验证**：26/26 测试通过、`clippy -D warnings` 零警告，重新渲染 `showcase/v2` 四大片。

## `v1.3.0` — 第 3 轮物理与水文精修：消除波前水痕、优雅马蹄湾、露水环礁与苏格兰镜面大 Loch
- **水文求解器 ([`src/hydrology.rs`](./src/hydrology.rs))**：在 Priority-Flood 平坦填洼区切换为严格 D8 单路径排水，彻底消除非湖盆地漫溢形成的几何三角水痕；提高最小湖泊面积门槛消除山坡碎水坑。
- **地貌构造 ([`src/tectonics.rs`](./src/tectonics.rs) & [`src/dsl.rs`](./src/dsl.rs))**：
  - 新增 `loch` 算子（`apply_river_or_loch_basin`），在苏格兰高地前景塑造连贯深邃的镜面 Loch 冰蚀湖（取代散乱碎水坑）。
  - 升级 `apply_canyon_meander` 为 280 点大弧度平滑马蹄湾与单调下坡翡翠河床。
  - 升级 `apply_island_archipelago` 抬升外环礁白色沙洲（Motu）与宽阔绿松石浅海礁湖，并恢复主破火山口蓝宝石湖泊。
  - 阿尔卑斯预设叠加高频花岗岩微脊并调校雪线与冰川谷深。
- **验证**：26/26 单元测试通过、`clippy -D warnings` 零警告。

## `v1.4.0` — 树冠微法线、天空积云光斑投影与四大生态终极对比度精修
- **渲染器 ([`src/render.rs`](./src/render.rs))**：
  - 引入高频解析树冠微绒毛法线（Canopy Micro-Bump）与树冠缝隙明暗调色，让针叶林与热带雨林呈现浓密绒毯质感。
  - 引入大尺度天空积云光斑投影（Cloud Shadow Dappled Light），大幅提升航拍画面的自然真实纵深感。
  - 河道着色降饱和加深（告别荧光青），真实匹配冰川青蓝、科罗拉多深翠与苏格兰深褐墨蓝。
- **生态权重 ([`src/biome.rs`](./src/biome.rs))**：阿尔卑斯雪坡与雪槽放宽至 `37°–53°` 与炭黑花岗岩陡脊强反差；火山岛热带雨林覆盖至 `38°–52°` 纳帕利海岸级尖锐棱脊；抬升外环礁白沙 Motu 对比度。
- **验证**：26/26 单元测试通过、`clippy -D warnings` 零警告，渲染并归档 `showcase/v3` 四大片。

## `v1.5.0` — 精细美学与无缝世界（Tileable World）闭环升级
- **火山群岛无限深海无缝融合 ([`src/render.rs`](./src/render.rs))**：将地图外侧无限大洋的 Beer-Lambert 亮度、高光与大气散射公式与地图内部深水完全统一，彻底消除远海 AABB 边界切线；抬升火山岛视角展现破火山口湖与珊瑚礁环礁。
- **阿尔卑斯花岗岩斜向节理 ([`src/render.rs`](./src/render.rs))**：阿尔卑斯悬崖改用斜向晶体断裂节理纹理，消除远山花岗岩上的水平条纹。
- **苏格兰高地连贯大 Loch 与丝绒湿地 ([`src/tectonics.rs`](./src/tectonics.rs))**：`loch` 算子增加环湖天然冰碛堤蓄水保障，抑制低谷噪点小坑；河道出口加入平滑展宽（[`src/hydrology.rs`](./src/hydrology.rs)）消除 1px 锯齿折线。
- **无缝拼接验证 ([`src/dsl.rs`](./src/dsl.rs))**：新增 `tileable_pipeline_with_gpu_erosion_stitches_seamlessly` 端到端测试（GPU 浅水+雨滴+热力+autofix 后边界误差 `< 1e-3 m`）。
- **验证**：27/27 单元测试通过、`clippy -D warnings` 零警告，渲染 `showcase/v4`。

## `v1.6.0` — 修复 Highland 湖盆平滑边界、解锁火山破火山口宝石湖与 4K GPU 批提交优化
- **精确缺陷修复 ([`src/tectonics.rs`](./src/tectonics.rs) & [`src/dsl.rs`](./src/dsl.rs))**：修复 `v1.5.0` 审片发现的 `apply_river_or_loch_basin` 中 `smoothstep` 边缘参数倒置导致的悬崖大坑 bug，增加海平面下界保护并将 `loch` 置于热力平滑之前，确保湖岸丝滑自然；将 `volcanic` 的 `max_lake` 放宽至 `420m` 以蓄满主破火山口蓝宝石湖。
- **GPU Compute 批吞吐优化 ([`src/gpu.rs`](./src/gpu.rs))**：将浅水与热力 WGSL CommandEncoder 单批提交提升至 64 步、GPU 粒子雨滴波次提升至 65,536 颗，显著降低 2K/4K CPU-GPU 同步开销。
- **验证**：27/27 测试通过、`clippy -D warnings` 零警告，复核 `highland` 与 `volcanic` 航拍图。

## `v1.7.0` — 浅水深潭防锅穴物理修正与 2K / 1600×900 电影级四连大片终极渲染
- **流体物理修正 ([`src/erosion.rs`](./src/erosion.rs) & [`src/gpu.rs`](./src/gpu.rs))**：强化浅水方程 `depth_factor` 在深水潭中的衰减（`1 / (1 + (0.72 d)^2)`）并收紧单步最大下切 `max_step_cut`，彻底根除湿地与缓谷中的深水旋涡锅穴，同时保持山坡锐利侵蚀沟壑。
- **苏格兰高地天然冰碛湖 ([`src/tectonics.rs`](./src/tectonics.rs) & [`src/dsl.rs`](./src/dsl.rs))**：以自然冰碛围堰与湿地水网替代人工椭圆坑，`highland` 地貌审计评分达 **100/100**。
- **终极四连大片制作 (`showcase/final/`)**：全部 4 大电影级地貌（阿尔卑斯雪峰冰川峡谷、大峡谷红岩沉积层与蜿蜒河道、火山群岛礁湖与海岸侵蚀、苏格兰高地湿地瀑布）全部升级至 **2048×2048 GPU 物理侵蚀模拟 + 1600×900 超清 3D 航拍透视图 + 900×900 卫星正射图 + 900×900 四联诊断图**，并全套通过水密 LOD 网格导出与肉眼审片验收。
- **验证**：27/27 单元测试通过、`clippy -D warnings` 零警告。

## `v1.8.0` — 同机 1K/2K/4K 性能压测与 `BENCHMARK_REPORT.md`
- 同机（Apple M1 8-core CPU + 8-core Metal GPU, 16 GB RAM）完整实测 1024 / 2048 / 4096 GPU vs CPU 物理侵蚀耗时、RTIN LOD 导出耗时、操作系统级峰值常驻内存（`/usr/bin/time -l` Peak RSS）与双档 `release-lite` 单文件精确字节数，落盘 [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md)：
  - `lite`: **556 KB (`569,728 bytes`)**；`full (wgpu Metal)`: **1.98 MiB (`2,072,304 bytes`)**
  - GPU 相比 8 核 CPU 实测 **5.8× – 6.7×** 加速；4K 浅水方程吞吐 **1.66 亿 cell-steps / 秒**；1K/2K/4K 全管线峰值 RSS 分别为 **505 MiB / 1.05 GiB / 3.05 GiB**。
- **验证**：全量压测无崩溃、无 NaN、LOD 水密 100% 通过。

## `v1.9.0` — 全栈鲁棒性、水密性、精度与子进程 CLI/MCP 集成测试加固
- 新增 [`tests/integration.rs`](./tests/integration.rs) 全面集成测试套件：
  - 4 大预设全档位 LOD0/LOD1/LOD2 拓扑水密性压力验证（零 T-junction、零退化三角形、4 字节对齐 `.glb`）。
  - 16-bit PNG 无量化阶梯断层（误差 `< 0.04m`）与 Float32 OpenEXR 逐 bit 无损物理海拔校验。
  - 极限尖峰起伏地形下的 GPU/CPU 质量守恒（`< 1e-4`）与无发散稳定性检验。
  - 畸形 DSL、零迭代边界参数、MCP 非法 JSON / 未知方法 / 未初始化调用错误处理检验。
  - 真实二进制子进程 CLI（`info / eval --autofix`）与 stdio 管道 MCP 协议交互集成测试。
- **验证**：Full(GPU) & Lite(CPU) 双模式 **33/33** 测试全绿、`RUSTFLAGS="-D warnings"` + `clippy --all-targets -- -D warnings` 零警告。

## `v2.0.0` — 正式里程碑发布：中英文双语文档与全栈最终核验
- 新增专业级英文主文档 [`README.md`](./README.md) 与简体中文镜像文档 [`README.zh-CN.md`](./README.zh-CN.md)，全面呈现 4 幅 2K / 1600×900 电影级实拍大片预览、竞品对比、系统架构、1K/2K/4K 实测基准表、精简 DSL 与 Slim 5 MCP 工具手册。
- **终极全栈核验**：
  - Full(GPU) & Lite(CPU) 双模式 `RUSTFLAGS="-D warnings" cargo test`：**33/33** 测试全绿。
  - Full(GPU) & Lite(CPU) 双模式 `cargo clippy --all-targets -- -D warnings`：零警告。
  - 双档 `release-lite` 单文件体量核验：`lite` **556 KB** (`<= 1.2 MB`)、`full (wgpu Metal)` **1.98 MiB** (`<= 4.0 MB`)。
  - 严守红线：所有产物与全部 20 个版本提交/标签严格保留在本地，无任何远程仓库配置。

## `v2.1.0` — 显存驻留零往返融合 `GpuSession`（消除多阶段 CPU↔GPU 拷贝瓶颈）
- 新增 [`src/gpu.rs`](./src/gpu.rs) `erode_fused_sequence` / `try_erode_fused_gpu`：
  - 将连续的 `ShallowWater`、`Droplets`、`Thermal` 阶段合并至单次显存驻留会话中（单次上传 + 共享复用的 `flux_card / flux_diag` 显存缓冲 + 零中间回读 + 单次读回），大幅降低 2K/4K 峰值显存与 CPU↔GPU 传输开销。
- 升级 [`src/dsl.rs`](./src/dsl.rs)：DSL 管线执行器自动识别并融合连续 GPU 侵蚀算子（`lite` 档与 `--cpu` 模式透明回退顺序 CPU 执行）。
- **验证**：Full(GPU) & Lite(CPU) 双模式 34/34 测试全绿、`clippy --all-targets -- -D warnings` 零警告。

## `v2.2.0` — 风成侵蚀算子（`erode_wind` 雅丹/风沙/雪檐）与不对称火山/高地峰脊升级
- 新增 [`src/erosion.rs`](./src/erosion.rs) `erode_wind_cpu`（并接入 DSL `erode_wind`）：严格质量守恒的方向性风蚀与背风面盐跃堆积（风沙丘、雅丹流线崖、阿尔卑斯雪檐），实测质量守恒误差 `< 1e-4`。
- 升级 [`src/tectonics.rs`](./src/tectonics.rs)：
  - 火山破火山口升级为不对称锯齿双峰环壁（打破完美几何圆锥轮廓），并将外环礁珊瑚沙洲 Motu 拉近环抱翡翠礁湖。
  - 苏格兰高地两侧山脊升级为格伦科三姐妹峰式锐利冰蚀山肩。
- **验证**：35/35 单元测试与集成测试全绿、`clippy --all-targets -- -D warnings` 零警告。

## `v2.3.0` — 真实三维河流水面水深模型（`river_depth`）与大峡谷翡翠科罗拉多大河
- 扩展 [`src/field.rs`](./src/field.rs) 新增物理河流水深图层 `river_depth`（米制），接入 [`src/hydrology.rs`](./src/hydrology.rs) 按水力几何宽度律自动在缓坡主干河道生成平滑连续河槽与真实水深。
- 新增 [`src/tectonics.rs`](./src/tectonics.rs) `apply_canyon_river_ribbon`（DSL 算子 `canyon_river`），在大峡谷马蹄湾底部生成连贯、宽阔、单调下坡的翡翠科罗拉多大河，并在 [`src/render.rs`](./src/render.rs) 统一纳入物理水体 Beer-Lambert 折射与镜面反射水面。
- 将风成侵蚀 `erode_wind` 融入 `alpine` 与 `canyon` 旗舰预设。
- **验证**：35/35 单元测试与集成测试全绿、`clippy --all-targets -- -D warnings` 零警告。

## `v2.4.0` — 物理水面真实地形/瀑布倒影、瀑布水雾光晕与旋转网格 4× RGSS SSAA
- 升级 [`src/render.rs`](./src/render.rs)：
  - **真实水面平面反射光线追踪 (`trace_water_reflection`)**：从任意湖泊/大河/礁湖水面命中点沿微波动反射向量发射最多 48 步 + 4 次二分求精的反射射线，将雪峰、红岩悬崖、针叶林与飞瀑真实倒映在镜面水体中，并与天空反射、Beer-Lambert 折射与 Schlick Fresnel 物理融合。
  - **瀑布体积水雾光晕 (`wf_mist`)**：2-pass 可分离盒式模糊在瀑布跌落区与水潭表面生成柔和的阳光水雾散射光晕。
  - **旋转网格 4× 超采样抗锯齿（RGSS 4× SSAA）**：支持 `--aa 2` 与 MCP `strath_render(aa=2)` 消除远山锋利雪脊与水面高光锯齿。
- 同步在 [`src/main.rs`](./src/main.rs) 与 [`src/mcp.rs`](./src/mcp.rs) 开放 `--aa` 参数并更新完整 DSL 算子清单。
- **验证**：36/36 单元测试与集成测试全绿、`clippy --all-targets -- -D warnings` 零警告。

## `v2.5.0` — 两级保守 3×3 膨胀 Max-Height 金字塔光线步进加速
- 在 [`src/render.rs`](./src/render.rs) `RenderScene` 中新增两级保守最大高度金字塔（`L1: 16×16`、`L2: 64×64`，经 3×3 邻域膨胀保证射线水平移动 `<= 0.88 * block_world` 时数学上严格不漏穿任何锐利山脊）。
- 将金字塔空域跳跃全面接入主射线 (`march_primary_ray`)、软阴影射线 (`soft_shadow`) 与水面真倒影射线 (`trace_water_reflection`)，大幅加速 1600×900 4× RGSS SSAA 渲染。
- 新增精确一致性单元测试 `pyramid_raymarch_matches_brute_force_with_zero_missed_ridges`，验证金字塔加速与朴素步进在陡峭阿尔卑斯山脊上命中率与命中距离误差 `< 0.5%`、零漏穿破洞。
- **验证**：37/37 单元测试与集成测试全绿、`clippy --all-targets -- -D warnings` 零警告。

## `v2.6.0` — 超大开放世界无缝分块系统（`src/tiling.rs` + `strath tile` 对接 UE5 World Partition）
- 新增 [`src/tiling.rs`](./src/tiling.rs) 与 [`src/io/raster.rs`](./src/io/raster.rs) 统一全局量程 16-bit 导出器（`write_r16_with_range` / `write_heightmap_png_with_range`）：
  - 支持将任意高分辨率地形无缝切分为 `M × N` 瓦片（严格共享 1 像素边界行/列，例如 `2049×2049` 切 4×4 精准产出 16 块 UE5 标准 `513×513` Landscape 瓦片）。
  - 所有瓦片共享全局统一高程量程 `[global_min_h, global_max_h]`，确保相邻瓦片 `.r16` / `.png` 边界像素逐字节相等（`0.000 m` 台阶误差）。
  - 每块瓦片自动导出水密 RTIN LOD `.glb` 网格、8 通道 Biome Splatmap，并产出含官方 UE5 Landscape `ue5_landscape_z_scale` 与世界坐标偏移的 `manifest.json`。
- 在 [`src/main.rs`](./src/main.rs) 新增 `strath tile` 子命令。
- **验证**：38/38 单元测试与集成测试全绿（含 `.r16` 逐字节边界 0 误差与水密性/JSON 清单验证）、`clippy --all-targets -- -D warnings` 零警告。

## `v2.7.0` — 游戏引擎开箱即用 PBR 烘焙贴图直出（Albedo + ORM + Erosion Masks）
- 在 [`src/io/raster.rs`](./src/io/raster.rs) 新增 3 大多核并行纯 Rust PBR 纹理烘焙导出器：
  - `write_albedo_png`（无烘焙阴影的 4 大主题 PBR BaseColor sRGB PNG，融合红岩沉积层、花岗岩节理、冲刷沟壑与岸线湿润）。
  - `write_orm_png`（glTF/UE5/Unity 标准 ORM 打包线性贴图：`R = 8向多尺度 Horizon AO`、`G = 物理 Roughness`、`B = Wetness/Specularity 遮罩`）。
  - `write_erosion_masks_png`（工业程序化材质四通道 RGBA 遮罩：`R = Wear冲刷`、`G = Deposition沉积`、`B = Flow汇流`、`A = 凸起山脊/悬崖`）。
- 完整接入 `strath build --export-all` 与 MCP `strath_export`（单次直出全部 14 项工业级资产）。
- **验证**：39/39 单元测试与集成测试全绿（全 4 主题 PBR 贴图烘焙 + MCP 资产导出校验）、`clippy --all-targets -- -D warnings` 零警告。

## `v2.8.0` — 第 5 轮 2K / 1600×900 4× RGSS SSAA 电影级四连大片重制与高清肉眼审片
- 使用 2048×2048 显存融合 `GpuSession` + 1600×900 4× RGSS SSAA + 真实水面倒影 + 瀑布水雾光晕全面重制 `showcase/final/{alpine,canyon,volcanic,highland}` 全部 4 大电影级大片，并逐张高清肉眼审片与二次精修：
  - **大峡谷 (`canyon`)**：切换至亚利桑那马蹄湾南缘高崖绝佳机位，将宽阔蜿蜒的翡翠科罗拉多大河与千层夕阳红岩悬崖完整纳入景深，并提高干旱高原 `hydro min_flow` 消除干台地杂乱细支流。
  - **火山群岛 (`volcanic`)**：压深主火山锥焦黑玄武岩肌理、强化辐射状熔岩脊与百万雨滴深邃沟壑，调校太平洋珊瑚礁 Beer-Lambert 衰减消除浅滩荧光感。
  - **阿尔卑斯 (`alpine`)**：深化冷炭青花岗岩刃脊与谷底冷杉针叶林反差，地貌审计评分由 `83/100` 升至 **`88/100`**。
  - **苏格兰高地 (`highland`)**：双级丝绸飞瀑体积水雾 + 镜面大 Loch 真实山峰瀑布倒影，审计评分 **`95/100`**。
- 同步抽检 `canyon` 1K 烘焙 `albedo.png` 与 `erosion_masks.png`，确认马蹄湾等高层理与沟壑/冲积扇遮罩达到 AAA 引擎直用标准。
- **验证**：39/39 单元测试与集成测试全绿、`clippy --all-targets -- -D warnings` 零警告。

## `v2.9.0` — 第 6 轮河岸物理水面精修与全场景 1K/2K/4K 同机基准复测
- **河岸水面物理修复 ([`src/tectonics.rs`](./src/tectonics.rs))**：将 `apply_canyon_river_ribbon` 升级为平滑 U 形河槽 + 渐变砂岩缓滩护岸，严格仅在 `final_z < water_surf` 处写入真实水深，彻底消除大峡谷马蹄湾转弯外侧左岸微弱贴崖水壳；同步微调 [`src/render.rs`](./src/render.rs) `alpine` 机位避开右下底边汇流口，重渲染并通过第 6 轮高清肉眼复核验收。
- **全场景基准升级 ([`src/main.rs`](./src/main.rs) & [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md))**：`strath bench` 新增融合 `GpuSession` vs 分阶段端到端耗时对比，同机完整复测 1K/2K/4K 融合 GPU（提速 **6.0%–8.2%**，2K 浅水较 8 核 CPU 达 **7.9×**）、2049×2049 UE5 4×4 16 块 `513×513` 瓦片导出（**2.27s**，零接缝全水密）、14 项全资产导出与 1600×900 4× SSAA 峰值 RSS（1K **533 MiB** / 2K **1.15 GiB**），最新双档体量 `lite = 572.7 KB`、`full = 2.01 MiB`。
- **验证**：39/39 单元测试与集成测试全绿、`clippy --all-targets -- -D warnings` 零警告。

## `v3.0.0` — 终极里程碑发布（第 30 个本地版本）：全栈双模零警告核验与双语文档收官
- 全面升级英文主文档 [`README.md`](./README.md) 与简体中文镜像文档 [`README.zh-CN.md`](./README.zh-CN.md)，完整呈现 `v0.1.0`–`v3.0.0` 全套世界级能力：显存融合 `GpuSession`、24 算子管道式 DSL、风成侵蚀、三维河流水面水深、两级保守 Max-Height 金字塔 4× RGSS SSAA 真水面倒影渲染、UE5 World Partition 无缝分块（`strath tile`）、14 项引擎开箱即用 PBR 烘焙资产与 4 幅 2K 4× SSAA 电影大片。
- **终极全量双模式核验**：
  - `full` (GPU) 与 `lite` (`--no-default-features` 纯 CPU) 双模式 `RUSTFLAGS="-D warnings" cargo test`：**39/39** 单元与集成测试全绿。
  - `full` (GPU) 与 `lite` (CPU) 双模式 `cargo clippy --all-targets -- -D warnings`：零警告。
  - 双档 `release-lite` 单文件体量最终核验：`lite` **572.7 KB** (`<= 1.2 MB`)、`full (wgpu Metal)` **2.01 MiB** (`<= 4.0 MB`)。
  - 严守红线：30 个本地提交与标签（`v0.1.0` → `v3.0.0`）全部保留在本地，无任何远程仓库配置。

## `v3.1.0` — 100% GPU 融合侵蚀齐平、真实 GIS DEM 导入、开放世界关卡整平与架构加固
- **GitHub Actions CI & Rust 1.101 Clippy 修复**：
  - 移除 [`Cargo.toml`](./Cargo.toml) 中与 `repository` 重复的 `homepage` 字段（消除 `cargo::redundant_homepage` 警告）。
  - 修复 [`src/io/raster.rs`](./src/io/raster.rs)、[`src/io/png.rs`](./src/io/png.rs) 与 [`src/erosion.rs`](./src/erosion.rs) 中潜在 `clippy::needless_range_loop` 警告并全仓审计清零。
- **100% GPU 侵蚀齐平与 6 算子零往返融合 `GpuSession` ([`src/gpu.rs`](./src/gpu.rs), [`src/erosion.rs`](./src/erosion.rs), [`src/dsl.rs`](./src/dsl.rs))**：
  - 新增 3 套全确定性 WGSL Compute Shaders：`WIND_WGSL`（定点数精确整数质量守恒风成盐跃）、`GLACIAL_WGSL`（3 阶段无竞争冰川积消/蠕变/冰碛磨损）与 `COASTAL_WGSL`（无竞争海蚀崖波浪冲蚀与浅滩沉积）。
  - 统一接入 `GpuErosionOp`、`try_erode_fused_gpu` 与 DSL 融合执行器——`alpine`、`canyon`、`volcanic`、`highland` 全部侵蚀算子实现 100% VRAM 常驻执行，彻底消除 2K/4K 连续侵蚀的 GPU↔CPU 往返停顿；单算子 GPU 入口统一复用到融合管线以精简代码体积。
  - 新增 `Wind`、`Glacial`、`Coastal` 及 6 算子全融合 CPU↔GPU 数值一致性、质量守恒与比特确定性测试（在无 GPU 的 Linux CI 上优雅跳过 GPU-only 断言，本机 Metal 全量实测通过）。
- **真实世界 GIS DEM 导入 ([`src/io/png.rs`](./src/io/png.rs), [`src/io/dem.rs`](./src/io/dem.rs))**：
  - 零新依赖新增纯 Rust 全 5 种滤波 PNG 解码器（原生无损 16-bit 灰度 + 8-bit / RGB / RGBA 回退）。
  - 新增 `import_dem` DSL 算子与库 API：支持 16-bit 灰度 `.png`、RAW `.r16`（自动方阵推导或显式尺寸/字节序）与 ESRI ASCII Grid `.asc`（保留真实米制海拔并迭代修复 `NODATA_value` 孔洞），自动双线性重采样至目标分辨率并支持高程缩放与混合模式。
- **开放世界关卡设计整平工具 ([`src/level.rs`](./src/level.rs))**：
  - 新增 `flatten_spline`（Catmull-Rom 样条 + 五次 $C^2$ Hermite 平滑道路/河道走廊整平，支持自动贴地平滑、最大纵坡 `max_grade` 迭代约束及物理挖方/填方边坡）。
  - 新增 `stamp_plateau`（平顶营地/据点/Boss 竞技场台地整平，支持自动局部均值高程、有机边界扰动与挖方/填方边坡过渡）。
- **架构加固：独立 RFC 8259 JSON 模块 ([`src/json.rs`](./src/json.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 将 `src/mcp.rs` 内嵌的临时 JSON 解析/序列化器抽离至独立 [`src/json.rs`](./src/json.rs)，完整支持 RFC 8259 转义、UTF-16 代理对解码、严格数字语法、确定性排序键序列化、尾随垃圾拒绝与 128 层深度防爆栈加固。
- **全栈双模式验证与体积核验**：
  - `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`（`full` & `lite` 双模式）：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` GPU & `lite` `--no-default-features` 双模式）：**52/52**（45 单元测试 + 7 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **605.2 KB (`619,744 B`, `<= 700 KB`)**、`full` = **2.06 MiB (`2,155,312 B`, `<= 2.3 MiB`)**。

## `v3.2.0` — 一等命名遮罩图、GeoTIFF/Unity RAW、边界锁定 `LOD0`–`LOD3`、HTML5 检视器与三端自动发布
- **一等命名遮罩图与选择性艺术导向工作流 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/biome.rs`](./src/biome.rs))**：
  - 新增 `MaskRegister` 与 5 大程序化选择器：`mask_height`、`mask_slope`、`mask_curvature`（`convex|concave|both`）、`mask_flow`、`mask_cavity`。
  - 新增遮罩代数与滤波：`mask_combine`（`mul|add|sub|min|max|invert`）、`mask_blur`（2-pass 分离盒式模糊）与 `apply_hardness`（按遮罩绘制空间岩性抗侵蚀度）。
  - 全管线支持 `mask=<name>`（及 `mask=!<name>` 反选）对地质构造、噪声、关卡整平、侵蚀强度与泊松盘植被散布（`scatter_vegetation_masked`）进行精准局部调制，支持 `--export-masks` 导出 16-bit 遮罩 PNG。
- **工业 GIS GeoTIFF (`.tif`) + Unity `.raw` + 边界锁定水密 `LOD0`–`LOD3` 金字塔 ([`src/io/raster.rs`](./src/io/raster.rs), [`src/io/dem.rs`](./src/io/dem.rs), [`src/io/mesh.rs`](./src/io/mesh.rs), [`src/tiling.rs`](./src/tiling.rs))**：
  - 零新依赖实现 Baseline Float32 GeoTIFF 1.1 编码器（内置 `ModelPixelScaleTag`、`ModelTiepointTag` 与 `EPSG:3857` `GeoKeyDirectoryTag`）及纯 Rust GeoTIFF/TIFF 读取器（支持大小端、无压缩/Deflate、Float32/Float64/UInt16/Int16/UInt8 及 `GDAL_NODATA` 修复），并新增 Unity Terrain 16-bit `.raw` 导出。
  - 升级 RTIN 网格器新增 `build_rtin_lod_mesh_constrained` 与 `build_rtin_lod_pyramid`（`LOD0`–`LOD3`），修复右/下边界 `1e-4` 采样回拉并强制锁定四边共享顶点链——验证相邻瓦片即使在 `LOD0` 与 `LOD3` 混合拼接下亦严格 **0.000 m 零裂缝**；`strath tile --lods 4` 自动输出全套水密 4 级 LOD。
- **零 CDN 单文件交互式 HTML5 3D/2D 地形检视器 ([`src/io/html.rs`](./src/io/html.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `--html` 导出单文件 `inspector.html`（无任何外部 CDN 依赖），内嵌航拍/卫星/四联诊断/着色高度图与交互 3D 旋转线框画布，支持在俯视图任意拖拽划线实时绘制真实米制高程与坡度剖面图并展示完整审计评分与命名遮罩。
- **Windows 三端 CI 与自动发布工作流 ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml), [`.github/workflows/release.yml`](./.github/workflows/release.yml))**：
  - 将 `windows-latest` 纳入 CI 矩阵并加固 `parse_dsl` 引号内 Windows 反斜杠路径兼容性。
  - 新增标签触发的自动发布工作流，并行构建 `macos-arm64`、`linux-x86_64`、`windows-x86_64` 的 `strath-lite` 与 `strath` 共 6 份单文件二进制并生成 `SHA256SUMS.txt`。
- **全栈双模式验证与体积核验**：
  - `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`（`full` & `lite` 双模式）：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**59/59**（51 单元测试 + 8 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **653.8 KB (`669,504 B`, `<= 700 KB`)**、`full` = **2.10 MiB (`2,205,040 B`, `<= 2.35 MiB`)**。

## `v3.3.0` — 突破 2.5D 高度场天花板（真 3D 体积悬崖/石拱/洞穴）、物理时辰大气双层体积云与零 Panic CLI 加固
- **零 Panic CLI 与生产级错误处理加固 ([`src/main.rs`](./src/main.rs))**：
  - 彻底重构 CLI 参数解析器与全部子命令（`info / presets / build / tile / eval / bench / mcp`）为严格 `Result<(), String>` 返回路径，清零 `src/main.rs` 中全部 `.unwrap()` / `.expect()` 调用。
  - 对缺失参数值、非法数字、越界尺寸、未知子命令/标志及不存在的 DSL 文件返回清晰可操作的 `error:` 提示且零 panic 崩溃，并在 [`tests/integration.rs`](./tests/integration.rs) 新增 10 类异常输入端到端子进程回归测试。
- **真 3D 体积悬崖倒挂、天然石拱桥与洞穴 ([`src/volumetric.rs`](./src/volumetric.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 3D 体积 SDF 特征层（`overhang_cliff`、`carve_arch`、`carve_cave` 接入 DSL 与 `TerrainPackage`，总计 38 个算子），在 `sdf(x,y,z) = y - height(x,z)` 基础上通过平滑 CSG 布尔运算生成真实悬崖倒挂凹槽、上下悬空天然石拱桥与蜿蜒山体溶洞。
  - 实现纯 Rust **Kuhn 6-四面体 Marching Tetrahedra 水密 3D 网格提取器**（零面歧义、解析 3D SDF 梯度法线、`export_volumetric_glb` / `export_volumetric_obj`、`--volumetric-mesh`），并内置严格闭合流形校验（`verify_closed_manifold`，每条边严格共享 2 个三角形）与竖直射线多重交点校验（`count_max_column_intersections >= 4`，从几何拓扑上严格证明超越 2.5D 高度场）。
- **物理时辰大气与双层体积云天空控制 ([`src/render.rs`](./src/render.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `LightingPreset`（`golden_hour`、`noon`、`alpenglow`、`overcast`）及 `--lighting` / `--sun-az` / `--sun-el` / `--fog` / `--clouds` CLI 与 MCP `strath_render` 控制参数。
  - 升级物理 Rayleigh/Mie 霞光散射、低层积云+高层卷云双层程序化体积云（含自阴影与太阳银边前向散射）与海拔感知谷雾，并新增色温/亮度差异与无 NaN 单元测试。
- **全栈双模式验证与体积核验**：
  - `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`（`full` & `lite` 双模式）：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**63/63**（54 单元测试 + 9 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **702.3 KiB (`719,184 B`, `<= 720 KB`)**、`full` = **2.12 MiB (`2,221,728 B`, `<= 2.38 MiB`)**。

## `v3.4.0` — 真实 GeoJSON 矢量雕刻、内嵌 PBR 贴图 `.glb` 直出与 100% 安全零 Panic Rust (`#![forbid(unsafe_code)]`)
- **真实世界矢量 GeoJSON 河网/道路/台地导入 ([`src/io/geojson.rs`](./src/io/geojson.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 零新依赖基于 RFC 8259 [`src/json.rs`](./src/json.rs) 实现完整 GeoJSON 解析器，支持 `FeatureCollection`、`Feature`、`GeometryCollection`、`LineString`、`MultiLineString`、`Polygon` 与 `MultiPolygon`。
  - 新增 `import_geojson path="..." mode=road|river|plateau width=... depth=... [falloff=...] [max_grade=...] [elev=...] [coords=auto|uv|metric|bbox]`（总计 39 个 DSL 算子，支持 `mask=<name>` 局部调制）。
  - 自动投影归一化 `[0..1]` UV、米制 `[0..world_size_m]` 坐标或经纬度外包框（自动北朝上拟合）至地形空间：河道模式自动下切单调顺坡河床、塑造平滑河岸斜坡并填充 3D `river_depth`；道路模式接入 `flatten_spline`；多边形台地模式精确求取点在多边形内并带挖/填方边坡整平。
  - 新增端到端闭环集成测试：导出 `rivers.geojson` 后经 `import_geojson mode=river` 回灌至新地形验证真实水文雕刻，并验证畸形 GeoJSON 返回清晰错误且零 panic。
- **内嵌贴图影院级 PBR `.glb` 导出 ([`src/io/raster.rs`](./src/io/raster.rs), [`src/io/mesh.rs`](./src/io/mesh.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 抽离无冗余内存 PNG 编码器 `encode_albedo_png`、`encode_normal_map_png` 与 `encode_orm_png`。
  - 新增 `encode_glb_textured` / `write_glb_textured` 与 CLI `--textured-glb`（`--export-all` 及 MCP `strath_export` 自动产出 `terrain_pbr_lod0.glb`）：在单一二进制 glTF 2.0 缓冲区中严格按 4 字节对齐内嵌 `POSITION`、`NORMAL`、`TEXCOORD_0`、Gram-Schmidt 正交 `TANGENT` (`VEC4`)、索引以及 Albedo / Normal / ORM 三张 PNG 贴图（绑定 `baseColorTexture`、`normalTexture`、`occlusionTexture`、`metallicRoughnessTexture`），单元测试严格校验 4 字节块对齐、PNG 魔数头与切线/UV 完整性。
- **100% 安全 Rust (`#![forbid(unsafe_code)]`) 与零生产 Panic 加固 ([`src/parallel.rs`](./src/parallel.rs), [`src/gpu.rs`](./src/gpu.rs), [`src/lib.rs`](./src/lib.rs), [`src/main.rs`](./src/main.rs))**：
  - 消除 [`src/parallel.rs`](./src/parallel.rs) 中最后一处生产路径 `.expect()`（工作线程异常时安全回退），全仓 `src/` 生产代码 `.unwrap()/.expect()` 数量严格归 **0**。
  - 彻底移除 [`src/gpu.rs`](./src/gpu.rs) 中全部 3 处 `unsafe` 字节强转块（替换为零开销安全小端字节打包与 `chunks_exact(16)` 解码），在 [`src/lib.rs`](./src/lib.rs) 与 [`src/main.rs`](./src/main.rs) 启用编译期铁律 `#![forbid(unsafe_code)]`，全仓 `unsafe` 严格归 **0**。
- **全栈双模式验证与体积核验**：
  - `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`（`full` & `lite` 双模式）：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**68/68**（58 单元测试 + 10 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **718.6 KiB (`735,824 B`, `<= 740 KB`)**、`full` = **2.13 MiB (`2,238,352 B`, `<= 2.42 MiB`)**。

## `v3.5.0` — 物理太阳辐射与坡向生态、真 3D 体积 SDF 球追踪渲染与 OpenUSD PBR `.usda`
- **物理多方位角太阳辐射与半球天空视野因子 ([`src/mask.rs`](./src/mask.rs), [`src/biome.rs`](./src/biome.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/tiling.rs`](./src/tiling.rs))**：
  - 新增 `compute_insolation` 与 `mask_insolation(lat=45, out=sun_mask)`（第 40 个 DSL 算子）：基于地理纬度与晨-午-暮 6 方位太阳弧 + Kasten 大气透射率 + 指数步长地形自阴影追踪计算真实日积分太阳辐射，并同步计算 8 方位 Dozier/Yokoyama 半球 Sky-View Factor (`sky_view`)。
  - 将 `insolation` 与 `sky_view` 深度集成进 `compute_biomes`（支持 `biome lat=...`）：高纬北坡背阴面自然保留更深积雪与繁茂苔藓/针叶林，向阳南坡则更早消融并裸露岩壁碎石。
  - 新增南北坡辐射不对称（南北半球反转）、峡谷 vs 山脊 Sky-View Factor 及阿尔卑斯北坡积雪/苔藓生态单元测试。
- **真 3D 体积 SDF 球追踪预览渲染器 ([`src/volumetric.rs`](./src/volumetric.rs), [`src/render.rs`](./src/render.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 抽象可复用 `VolumetricSdf` 评估器，提供保守 Lipschitz 球追踪（`sphere_trace` + 7 步二分求精）、支持朝下顶板法线的 3D SDF 梯度法线（`normal`）、真 3D 软阴影（`soft_shadow`）与 5 步 3D 环境光遮蔽（`ambient_occlusion`）。
  - 新增 `render_volumetric` 与 `--volumetric-render` CLI 标志（当场景存在 `overhang_cliff` / `carve_arch` / `carve_cave` 时 CLI 与 MCP `strath_render` 自动启用）：光线穿透天然石拱门直接呈现背后蓝天白云，悬崖倒挂下方投射真实 3D 阴影与暗部 AO；单元测试严格验证穿拱光线命中蓝天、上方拱梁与下方地面命中暖色砂岩。
- **OpenUSD 完整 PBR 材质 `.usda` 导出 ([`src/io/mesh.rs`](./src/io/mesh.rs))**：
  - 新增 `write_usda_pbr` 并升级 `write_usda`：自动生成 `MaterialBindingAPI`、`UsdPreviewSurface`、`UsdPrimvarReader_float2`（绑定 `primvars:st`）及 3 个 `UsdUVTexture` 节点引用 `./albedo.png`（sRGB）、`./normal.png`（raw + `[2,2,2]/[-1,-1,-1]` 切线空间映射）与 `./orm.png`（R=AO, G=Roughness），在 Houdini Solaris / Omniverse / Blender / Unreal 中开箱即用。
- **全栈双模式验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`（`full` & `lite` 双模式）：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**73/73**（62 单元测试 + 11 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **718.7 KiB (`735,920 B`, `<= 780 KB`)**、`full` = **2.15 MiB (`2,254,960 B`, `<= 2.48 MiB`)**。

## `v3.5.1` — Marching Squares 地形等高线导出、瀑布深潭/冲积扇地貌与 CI 队列优化
- **GitHub Actions CI 队列优化 ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml))**：
  - 移除 `ci.yml` 中与 `release.yml` 重叠的 `tags: ["v*"]` 触发条件（保留 `branches: [main]` 与 `pull_request`），避免发版标签重复排队。
- **纯 Rust Marching Squares 等高线 GeoJSON 导出器 ([`src/io/geojson.rs`](./src/io/geojson.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 零新依赖实现带渐近鞍点消歧与端点哈希缝合的 Marching Squares 等高线提取器 (`extract_contours` / `export_contours_geojson`)，支持自定义等高距（如 `50 m` / `100 m`），每 5 档自动标注计曲线 (`is_index: true`)，导出标准 `contours.geojson`（`FeatureCollection` / `LineString`，含 `elevation_m` / `is_index` / `interval_m` 属性）。
  - 接入 CLI `--contours <interval_m>`、`--export-all` 及 MCP `strath_export`（可选 `contour_interval_m`）。
  - 新增解析圆锥测试严格校验等高线顶点半径与理论半径误差 `< 4.5 m`、计曲线标记与标准 GeoJSON Schema。
- **瀑布跌水深潭与山谷冲积扇地貌 ([`src/hydrology.rs`](./src/hydrology.rs), [`src/dsl.rs`](./src/dsl.rs))**：
  - 新增 `apply_plunge_pools_and_alluvial_fans`（自动集成进 `solve_hydrology`）及显式 DSL 算子 `plunge_pools`（第 41 个算子）：在陡崖瀑布底部自动冲蚀圆形深潭（`bedrock` 下切 + 加深 `river_depth`），并在高汇流陡坡谷口（`>18°`）过渡至平坦谷底（`<5°`）处沉积扇形冲积砂砾扇（`sediment` + `deposition`）。
  - 新增阶梯断崖单元测试验证瀑布底部深潭下切深度、`river_depth` 抬升、平谷冲积扇沉积与零 NaN/Inf。
- **全栈双模式验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`（`full` & `lite` 双模式）：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**76/76**（64 单元测试 + 12 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **734.9 KiB (`752,544 B`, `<= 795 KB`)**、`full` = **2.17 MiB (`2,271,600 B`, `<= 2.50 MiB`)**。

## `v3.5.2` — 最小代价 A* 盘山公路寻路 (`auto_road` / `roads.geojson`) 与对称 ESRI ASCII (`.asc`) 导出
- **最小代价高山盘山公路寻路器 ([`src/level.rs`](./src/level.rs), [`src/io/geojson.rs`](./src/io/geojson.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `route_road` 与 DSL 第 42 个算子 `auto_road from=0.15,0.20 to=0.85,0.80 max_grade=0.12 width=14 falloff=18`：采用 24 方向多角度模板（8 邻域 + 8 骑士步 + 8 浅角等高线步）+ 三次超坡惩罚 + 转向代价 + 深水体（`water_depth > 0.5m`）重惩罚，自动在陡峭山脊合成宽幅高山盘山回头弯并绕开湖泊障碍。
  - 引入岸线防切角平滑、回头弯外扩等高平台与双向 Gauss-Seidel 纵坡精确钳位，自动执行 `flatten_spline` 挖填方整平并记录至 `TerrainPackage.roads`。
  - 新增 `export_roads_geojson` 与 CLI `--export-roads`（`--export-all` 及 MCP `strath_export` 自动导出），输出标准 `roads.geojson`（`FeatureCollection` / `LineString`，含 `length_m` / `max_grade` / `width_m`）。
  - 新增单元与集成测试验证陡坡盘山绕行（路径自然拉长 > 1.15× 且严格满足 `<= max_grade`）、中央深湖零涉水绕避以及 `roads.geojson` 合法导出。
- **对称无损 ESRI ASCII Grid (`.asc`) 导出 ([`src/io/raster.rs`](./src/io/raster.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `write_esri_asc` 与 CLI `--export-asc`（`--export-all` 及 MCP 自动导出 `height32.asc`），与 `import_dem` 的 `.asc` 读取形成双向无损 GIS 闭环，单元测试严格校验最大误差 `< 1e-3 m`。
- **全栈双模式验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `RUSTFLAGS="-D warnings" cargo clippy --all-targets -- -D warnings`（`full` & `lite` 双模式）：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**79/79**（66 单元测试 + 13 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **751.1 KiB (`769,136 B`, `<= 810 KB`)**、`full` = **2.20 MiB (`2,304,672 B`, `<= 2.52 MiB`)**。

## `v3.5.3` — 浏览器 `wasm32-unknown-unknown` 原生兼容与土方挖/填量对比 (`strath diff`)
- **浏览器 `wasm32-unknown-unknown` 库兼容 ([`src/parallel.rs`](./src/parallel.rs), [`src/dsl.rs`](./src/dsl.rs), [`.github/workflows/ci.yml`](./.github/workflows/ci.yml))**：
  - 在 `src/parallel.rs` 为 `wasm32` 提供零开销单线程顺序执行回退，在 `src/dsl.rs` 封装跨平台 `StageTimer` 避免 `wasm32` 上 `Instant::now()` 运行时 panic。
  - `RUSTFLAGS="-D warnings" cargo check --lib --no-default-features --target wasm32-unknown-unknown` 零警告通过，并已接入 GitHub Actions `ubuntu-latest` CI 矩阵持续守卫。
- **工程级地形差异与挖/填土方量计算器 ([`src/eval.rs`](./src/eval.rs), [`src/main.rs`](./src/main.rs))**：
  - 新增 `compute_terrain_diff`（2D 梯形积分精确计算挖方量 `cut_volume_m3`、填方量 `fill_volume_m3`、净土方平衡 `net_earthwork_m3`、RMSE 高程变化、最大抬升/下切、平均坡度与可通行性变化及评估分差值）与红蓝发散山体阴影差异热力图 `render_diff_heatmap_rgb`。
  - 新增零 Panic CLI 子命令 `strath diff <before.strath> <after.strath> [--res <N>] [--cpu] [--json] [--out-png <file>]`。
  - 新增解析矩形挖填场单元测试（体积精度误差 `< 0.01%`）与 CLI `--json` + `--out-png` 集成测试。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**81/81**（67 单元测试 + 14 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **751.1 KiB (`769,168 B`, `<= 825 KB`)**、`full` = **2.20 MiB (`2,304,704 B`, `<= 2.54 MiB`)**。

## `v3.5.4` — 水文流域/集水盆地分割 (`mask_watershed` / `watersheds.json`) 与零模拟管线静态诊断 (`strath inspect`)
- **水文流域/集水盆地分割 ([`src/hydrology.rs`](./src/hydrology.rs), [`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `compute_watersheds`：结合 Priority-Flood 水文预处理与 $O(N)$ D8 最陡下降路径压缩，将每个网格单元精确归属至其终端汇水口，统计 Top-K 最大流域面积（$\text{km}^2$）与汇水口坐标，并支持导出标准 `watersheds.json`（`--export-all` 及 MCP `strath_export` 自动写出）。
  - 新增 `mask_watershed(top=8, out=basins)`（第 43 个 DSL 算子）用于按河谷流域划分生态群落/地缘领地/艺术导向遮罩。
  - 新增双谷分水岭解析单元测试严格校验 100% 左谷单元归属 Basin A、100% 右谷单元归属 Basin B。
- **零模拟毫秒级管线诊断 ([`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs))**：
  - 新增 `inspect_pipeline` 与零 Panic CLI 子命令 `strath inspect [<file.strath> | --dsl <file> | --preset <name>] [--res <N>] [--json]`：无需运行物理模拟即可在毫秒内报告分辨率、世界尺度、算子数、token 数、GPU 融合批次数、命名遮罩创建/消费/未解析依赖、3D 体积特征、自动公路数及预估 Host RAM / GPU VRAM 占用（MiB）。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**84/84**（69 单元测试 + 15 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **767.4 KiB (`785,808 B`, `<= 840 KB`)**、`full` = **2.21 MiB (`2,321,344 B`, `<= 2.56 MiB`)**。

## `v3.5.5` — 浏览器 WASM 零文件 I/O 内存 API (`src/wasm_api.rs`) 与物理雪崩风雪堆积 (`mask_snow_drift`)
- **浏览器 WASM 纯内存公共 API ([`src/wasm_api.rs`](./src/wasm_api.rs), [`src/lib.rs`](./src/lib.rs))**：
  - 零文件 I/O、零 `unsafe`、零 Panic，暴露 5 个端到端内存接口：`generate_and_eval_json`、`inspect_dsl_json`、`diff_dsl_json`、`render_aerial_png_bytes` 与 `export_textured_glb_bytes`，在原生与 `wasm32-unknown-unknown --no-default-features` 下均零警告编译，并附畸形 DSL 零 Panic 单元测试。
- **物理质量守恒雪崩与风雪堆积重分布 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `compute_snow_drift` 与 DSL 第 44 个算子 `mask_snow_drift(snowline=..., max_slope=38, azimuth=305, iters=20, out=snow_depth)`：在雪线以上生成初始积雪，按同步双缓冲质量守恒算法将超安息角陡崖积雪崩滑至背阴凹谷与下风向背风槽，相对质量守恒误差 `< 1e-4`。
  - 新增高崖-庇护凹谷单元测试严格验证质量守恒、陡崖滑雪与谷底厚雪堆积及零 NaN/Inf。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**88/88**（72 单元测试 + 16 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **767.4 KiB (`785,808 B`, `<= 855 KB`)**、`full` = **2.21 MiB (`2,321,360 B`, `<= 2.58 MiB`)**。

## `v3.5.6` — 3D 地形通视域求解器 (`mask_viewshed`) 与多种子世界批生成 (`--variants N`)
- **3D 地形通视域 / 视线可达性求解器 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `compute_viewshed` 与 DSL 第 45 个算子 `mask_viewshed(x=0.5, y=0.5, height=25, radius=3000, out=vis_mask)`：基于并行 0.5 栅格步长精确双线性视线追踪计算 `[0, 1]` 3D 地形通视遮罩，并同步统计可见面积（$\text{km}^2$）与可见率（`%`）。
  - 新增阻挡墙解析几何单元测试严格校验墙前 100% 可见、墙后几何阴影区 100% 遮挡、抬高观测塔后远端视线 100% 恢复。
- **多种子世界批生成 CLI ([`src/main.rs`](./src/main.rs))**：
  - 为 `strath build` 新增 `--variants N`（`1..=32`）参数：自动按 `seed..seed+N-1` 确定性批量生成 `variant_0..N/` 子目录资产，并输出跨种子汇总清单 `batch_manifest.json`（含各变体高程区间、河道数、瀑布数、评估分与可通行率），非法值（如 `0` / `64`）零 Panic 清晰报错。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**90/90**（73 单元测试 + 17 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **783.5 KiB (`802,352 B`, `<= 870 KB`)**、`full` = **2.21 MiB (`2,321,392 B`, `<= 2.60 MiB`)**。

## `v3.5.7` — 岩土无限边坡滑坡风险求解器 (`mask_landslide`) 与浏览器量化地形瓦片 JSON (`export_web_tile_json`)
- **岩土无限边坡安全系数滑坡风险模型 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增 `compute_landslide_risk` 与 DSL 第 46 个算子 `mask_landslide(cohesion=4.0, friction_deg=32, wetness=0.5, out=hazard)`：实现经典岩土力学无限边坡公式 $FoS = \frac{c}{\gamma_s z \sin\theta \cos\theta} + \frac{\tan\phi}{\tan\theta}(1 - m\frac{\gamma_w}{\gamma_s})$，结合局部坡角、松散沉积层厚、水文汇流孔隙水压比、土壤黏聚力与内摩擦角输出归一化失稳风险遮罩 `[0..1]`（$FoS \le 1.0$ 映射为 `1.0`）并统计高危区域面积（$\text{km}^2$ 与 `%`）。
  - 新增倾斜饱和沉积斜面解析单元测试：二分求解精确临界破坏角 $\theta_c$（$FoS(\theta_c)=1.0$），验证临界角上下误差 `< 1%` 且零 NaN/Inf。
- **浏览器直载量化地形瓦片 JSON 导出 ([`src/io/mesh.rs`](./src/io/mesh.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增 `encode_web_tile_json`、`export_web_tile_json` 与零文件 I/O 内存接口 `wasm_api::export_web_tile_json_str`：输出紧凑 `strath_web_tile_v1` JSON（`u16` `[0..=65535]` 量化顶点坐标、`indices`、`bbox_min`/`bbox_max`、`elevation_min_m`/`elevation_max_m`），面向 `bary-web` / Three.js / Cesium Web 客户端零解析开销加载，单元测试验证量化重构误差 `< 5 cm` 与畸形参数零 Panic。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**93/93**（75 单元测试 + 18 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **783.6 KiB (`802,368 B`, `<= 885 KB`)**、`full` = **2.21 MiB (`2,321,408 B`, `<= 2.62 MiB`)**。

## `v3.5.8` — Jasiewicz & Stepinski 10 类 Geomorphon 地貌分类器 (`mask_landform`) 与 Strahler 高程积分 (`eval`)
- **Jasiewicz & Stepinski (2013) 10 类 Geomorphon 地貌分类器 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 实现 GRASS GIS `r.geomorphon` 规范的 8 方位天顶/天底三元视线模式查表分类器（`classify_geomorphons`、`GeomorphonClass`、`GeomorphonField`），覆盖全部 10 类标准地貌（`flat`、`peak`、`ridge`、`shoulder`、`spur`、`slope`、`hollow`、`footslope`、`valley`、`pit`）。
  - 新增 DSL 第 47 个算子 `mask_landform(class=ridge|peak|valley|hollow|flat|..., radius=120, flatness=1.5, out=landform_mask)`（支持单类、逗号组合类如 `ridge,peak` 及 `all` 编码输出），助力城堡峰脊选址、村落平缓谷麓布局与洞穴湿地定位。
  - 新增解析几何单元测试严格校验对称圆锥（顶点为 `Peak`、外侧斜坡为 `Slope`）与 V 形谷槽（谷底为 `Valley`、两侧槽脊为 `Ridge`）。
- **Strahler 高程积分与 11 点累计高程曲线 ([`src/eval.rs`](./src/eval.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 在 `evaluate_terrain` 与 `EvalReport::to_json`（同步透传至 `wasm_api::generate_and_eval_json`）中计算精确 Strahler 高程积分 $HI = (\bar{h} - h_{\min})/(h_{\max} - h_{\min}) \in [0, 1]$、地质演进阶段（`youthful > 0.6`、`mature 0.35..=0.6`、`old < 0.35`）以及 11 点分位高程曲线（`0%..100%`）。
  - 新增三阶段解析合成地形单元测试精确校验幼年期高原（`HI=0.80`）、壮年期斜坡（`HI=0.50`）与老年期准平原（`HI=0.20`）。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**96/96**（77 单元测试 + 19 集成测试）全绿。
  - 双档 `release-lite` 体积：`lite` = **783.6 KiB (`802,448 B`, `<= 900 KB`)**、`full` = **2.23 MiB (`2,337,984 B`, `<= 2.64 MiB`)**。

## `v3.5.9` — 突破 100+ 双模式测试里程碑：洪水淹没与 Priority-Flood 蓄水仿真 (`mask_flood`) & ESRI `.asc` 导入闭环 (`import_asc`)
- **洪水淹没与 Barnes Priority-Flood 洼地蓄水仿真 ([`src/mask.rs`](./src/mask.rs), [`src/io/geojson.rs`](./src/io/geojson.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增 `simulate_flood`、`mask_flood`（第 48 个 DSL 算子，别名 `flood_sim`）及 `FloodField`：支持 `surge`（4 邻域边界连通风暴潮淹没，严格受连续海堤阻隔、缺口处精确淹没）与 `lake` / `pluvial`（Barnes 2014 Priority-Flood $O(N \log N)$ 二叉堆精确求解盆地溢流高程与蓄水深度），精确计算 2D 梯形蓄水体积（$\text{m}^3$）、淹没面积占比与最大水深。
  - 复用纯 Rust Marching Squares 等值线引擎新增 `encode_flood_zones_geojson` / `export_flood_zones_geojson`，自动导出标准 GeoJSON `flood_zones.geojson` 并在 `wasm_api::generate_and_eval_json` 透传洪水统计指标。
  - 新增海堤保护/决口解析测试与抛物面盆地解析体积测试（蓄水体积与解析解误差 `< 0.5%`）。
- **真实世界 ESRI `.asc` DEM 导入闭环 ([`src/io/dem.rs`](./src/io/dem.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 49 个 DSL 算子 `import_asc`（别名 `load_dem`）与 `import_esri_asc_str` / `import_esri_asc_file`：严格校验 `xllcorner`/`xllcenter`、`yllcorner`/`yllcenter`、`cellsize > 0` 与 `NODATA_value`，支持自适应大空洞安全插值修复与 `sync_scale=true` 世界尺度同步。
  - 新增 `write_esri_asc` → `import_asc` 端到端闭环测试（往返误差 `< 1e-3 m`）及大空洞 `NODATA_value` 修复与畸形头零 Panic 测试。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**102/102**（82 单元测试 + 20 集成测试）全绿，正式突破 100+ 双模式测试里程碑！
  - 双档 `release-lite` 体积：`lite` = **799.8 KiB (`819,024 B`, `<= 900 KB`)**、`full` = **2.23 MiB (`2,338,048 B`, `<= 2.64 MiB`)**。

## `v3.5.10` — 突破 50 算子里程碑：Beven & Kirkby 地形湿度指数 (`mask_twi`) 与严格单位分解 RGBA Splatmap (`--splatmap`)
- **Beven & Kirkby (1979) 地形湿度指数 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增 `compute_twi`、`mask_twi`（第 50 个 DSL 算子）及 `TwiField`：结合 Priority-Flood 水文预处理与 Freeman/Quinn MFD 多流向精确计算单位等高线汇水面积 $a$ 与 $TWI = \ln(a / \max(\tan\beta, \epsilon))$，输出归一化土壤湿度遮罩及物理统计（`mean_twi`、`p95_twi`、`wetland_area_pct`），同步透传至 `wasm_api::generate_and_eval_json` 与 MCP `strath_list` 完整 50 算子目录。
  - 解析几何单元测试严格验证均匀倾斜平面 $TWI(y)$ 精确匹配解析式 $\ln((y+1)\Delta x / \tan\beta)$ 且单调递增，V 形河谷谷底 TWI 显著高于山脊。
- **游戏引擎严格单位分解 4 通道 RGBA Splatmap 导出器 ([`src/io/raster.rs`](./src/io/raster.rs), [`src/io/png.rs`](./src/io/png.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增最大余数法（Largest Remainder Method）整数归一化打包器 `pack_splatmap_rgba8` / `encode_splatmap_png` / `export_splatmap` / `export_default_splatmap` 及 8-bit RGBA PNG 解码器 `decode_rgba8_png`：严格保证 100% 像素满足 `R + G + B + A == 255`（零黑缝），支持 `--splatmap auto|r,g,b,a` 与 `--splatmap-sharpness` 权重对比度锐化直连 UE5 / Unity / Godot。
  - 单元与端到端 CLI 测试逐像素解码 `splatmap.png` 校验 100% 像素和精确等于 `255` 且四通道精准响应目标地貌遮罩。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**106/106**（85 单元测试 + 21 集成测试）全绿，正式达成 **50 DSL 算子里程碑**！
  - 双档 `release-lite` 体积：`lite` = **816.1 KiB (`835,696 B`, `<= 900 KB`)**、`full` = **2.25 MiB (`2,354,720 B`, `<= 2.64 MiB`)**。

## `v3.5.11` — 晴空地平线自阴影日辐射量积分 (`mask_insolation`, kWh/m²/day) & 16-bit `.r16`/PNG 导入闭环（52 算子）
- **晴空地平线自阴影太阳辐射积分器 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 升级 `compute_insolation_with_config` / `mask_insolation_with_config` 与 `InsolationConfig` / `SolarSeason`：支持地理纬度 `latitude`、季节 `season=summer|equinox|winter` 或显式赤纬 `declination` 与日出至日落 `samples=13` 太阳轨迹采样，基于 Kasten-Young 大气质量与 Meinel 晴空透射率叠加精确近密远疏地平线自阴影光线步进（Direct + Diffuse SVF），输出物理日辐射量（$\text{kWh/m}^2/\text{day}$）与统计（`mean_kwh`、`max_kwh`、`shadowed_pct`）并透传至 `wasm_api::generate_and_eval_json`。
  - 解析几何单元测试验证 45°N 夏至 > 春秋分 > 冬至、同坡度南坡 > 北坡、以及东西向深峡谷谷底较同高程平地被地平线显著自阴影遮挡（`< 45%`）。
- **游戏引擎 16-bit `.r16` 与 PNG 高程图原生导入闭环 ([`src/io/dem.rs`](./src/io/dem.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 51、52 个 DSL 算子 `import_r16`（支持 `endian=le|be`、自动平方尺寸或显式 `width`/`height`、`min_h`/`max_h` 物理映射）与 `import_png`（支持 8/16-bit 灰度 PNG），及无文件 I/O 内存函数 `import_r16_bytes` / `import_png_bytes`。
  - 往返单元测试与 CLI 集成测试验证 1000 m 起伏下 `.r16` 与 `PNG16` 往返误差严格 `< 0.05 m`，截断/奇数长度/非 PNG 畸形输入零 Panic 清晰报错，MCP `strath_list` 精确暴露 52 个算子。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**110/110**（88 单元测试 + 22 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **816.2 KiB (`835,760 B`, `<= 900 KB`, 仅增 `+64 B`)**、`full` = **2.26 MiB (`2,371,232 B`, `<= 2.64 MiB`)**。

## `v3.5.12` — 土木零净土方场地平整 (`grade_pad`) 与 Winstral (2002) 风暴露指数 (`mask_wind_exposure`，54 算子)
- **土木场地平整与挖填平衡放坡算子 ([`src/level.rs`](./src/level.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 53 个 DSL 算子 `grade_pad`（`apply_grade_pad`、`GradePadConfig`、`GradePadResult`）：支持归一化 `[0,1]` 或物理米定位、圆形与可旋转矩形台地、规范 `1:cut_slope` 挖方边坡与 `1:fill_slope` 填方边坡平滑收口，以及 `elev=balanced` 32 步单调二分零净土方高程求解，记录 `cut_m3`/`fill_m3`/`net_m3`/`elevation_m` 并透传至 `wasm_api::generate_and_eval_json`。
  - 解析斜坡单元测试严格校验台地内部高程方差 `< 1e-4`、外围挖填边坡不超限且 `|cut_m3 - fill_m3| / (cut_m3 + fill_m3) < 0.02`。
- **Winstral (2002) 上风向地形风暴露与背风遮蔽指数 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 54 个 DSL 算子 `mask_wind_exposure`（`compute_wind_exposure`、`WindExposureConfig`、`WindExposureField`）：沿气象来风方位角 `azimuth` 与扇区 `sector` 在 `max_dist` 内计算 Winstral $Sx = \max \arctan((h_{\text{upwind}} - h_0)/d)$，输出归一化 `[0, 1]` 风暴露遮罩（1=迎风脊，0=背风谷）与 `mean_sx_deg`/`exposed_pct`/`sheltered_pct` 统计。
  - 对称山脊解析单元测试严格验证西风 (`270°`) 迎风暴露与背风遮蔽及东风 (`90°`) 精确镜像反转。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**114/114**（91 单元测试 + 23 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **816.2 KiB (`835,808 B`, `<= 900 KB`, 仅增 `+48 B`)**、`full` = **2.26 MiB (`2,371,280 B`, `<= 2.64 MiB`, 仅增 `+48 B`)**。

## `v3.5.13` — $O(N)$ 积分图多尺度 TPI/TRI (`mask_tpi`) 与矢量走廊梯形开挖/填筑 (`carve_corridor`，56 算子)
- **$O(N)$ 积分图多尺度地形位置指数与崎岖度 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 55 个 DSL 算子 `mask_tpi`（`compute_tpi`、`TpiConfig`、`TpiField`、`TpiMode`）：采用高精度 `f64` 2D Summed-Area Table（前缀和积分图）实现 $O(1)$/像元任意半径与环形窗口 Weiss (2001) TPI 及 Riley (1999) 8 邻域 TRI，透传 `tpi: {mean_tri, tpi_std, ridge_pct, valley_pct}` 至 `wasm_api`。
  - 解析单元测试验证倾斜平面内部 $TPI \equiv 0.0$（误差 `< 1e-4`），与暴力邻域均值完全一致（误差 `< 1e-4`），峰脊为正、谷坑为负。
- **矢量走廊梯形开挖/填筑/顺坡整平算子 ([`src/level.rs`](./src/level.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 56 个 DSL 算子 `carve_corridor`（`apply_carve_corridor`、`apply_carve_corridor_geojson`、`CorridorConfig`、`CorridorResult`）：支持内联 JSON 点列 `points=[[...]]`、分号点列或 GeoJSON `LineString` 文件，沿垂直平齐端面走廊按标准梯形横断面执行 `carve`/`raise`/`flatten` 并精确记录 `cut_m3`/`fill_m3`/`length_m`。
  - 解析运河单元测试验证开挖与填筑总体积与解析式 $V=(W+sD)D\cdot L$ 误差严格 `< 2.5%`，同时覆盖 GeoJSON 导入与畸形输入零 Panic。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**118/118**（94 单元测试 + 24 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **832.4 KiB (`852,368 B`, `<= 900 KB`)**、`full` = **2.28 MiB (`2,387,872 B`, `<= 2.64 MiB`)**。

## `v3.5.14` — 突破 120+ 双模式测试里程碑：喀斯特溶蚀天坑 (`karst_dissolve`) & PCG 蓝噪声散布 (`scatter_points` → `scatter.geojson`，58 算子)
- **物理驱动喀斯特溶蚀天坑与裂隙算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 57 个 DSL 算子 `karst_dissolve`（`apply_karst_dissolve`、`KarstConfig`）：结合缓坡台地与汇流偏置选址生成陡壁平底漏斗状天坑（Doline/Cenote）与定向石灰岩节理溶沟（karren fissures），严格限制总高程下切不超 `depth` 且确定性比特级复现。
  - 单元测试验证平坦石灰岩台地溶蚀后产生正 Priority-Flood 封闭蓄水体积、下切深度严格受 `depth` 约束且双次运行完全一致。
- **开放世界 PCG Bridson 蓝噪声 Poisson-Disk 散布与 `scatter.geojson` ([`src/biome.rs`](./src/biome.rs), [`src/io/geojson.rs`](./src/io/geojson.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 58 个 DSL 算子 `scatter_points`（`scatter_pcg_points`、`PcgScatterConfig`、`PcgPointInstance`）：支持任意命名遮罩（`mask >= threshold`）与最大坡度联合过滤，采用 Bridson $O(N)$ 空间哈希网格蓝噪声采样，精确输出 3D 坐标 `(x,y,z)`、单位法线、坡度、随机缩放与偏航角，并自动导出标准 RFC 7946 `scatter.geojson` 与 `wasm_api` `pcg_scatter` 统计。
  - 单元与端到端 CLI 集成测试逐点校验所有实例对间距严格满足 $d_{ij} \ge \text{min\_dist} - 10^{-4}$（100% 零重叠）、全部满足遮罩阈值与坡度上限、MCP `strath_list` 精确暴露 **58 个 DSL 算子**。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**123/123**（98 单元测试 + 25 集成测试）全绿，正式突破 120+ 双模式测试里程碑！
  - 双档 `release-lite` 体积：`lite` = **848.6 KiB (`868,960 B`, `<= 900 KB`)**、`full` = **2.28 MiB (`2,387,952 B`, `<= 2.64 MiB`, 仅增 `+80 B`)**。

## `v3.5.15` — 达成 60 DSL 算子里程碑：复式破火山口 (`stratovolcano` / 增强 `volcano`) & Rothermel 林火风险 (`mask_wildfire`)
- **复式层状火山与破火山口地貌算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 59 个 DSL 算子 `stratovolcano`（`apply_stratovolcano`、`StratovolcanoConfig`，同时增强 `volcano` 在传入 `caldera_ratio`/`caldera_depth`/`breach_angle`/`gullies`/`x`/`y`/`radius>1` 时自动调度至物理复式火山生成器，并 100% 保持原 `volcanic` 旗舰预设向后兼容）：精确刻画上陡下缓的指数凹坡侧翼、陡壁中央环形破火山口塌陷坑（联用 `mask_flood mode=lake` 一键蓄水形成火山口湖）、可选定向侧翼崩塌泄流缺口 (`breach_angle`) 及放射状火山灰冲沟 (`gullies`)。
  - 单元测试验证中心高程严格低于火山口环缘（`h_center < h_rim - 0.5 * caldera_depth`）、闭合破火山口 Priority-Flood 蓄水体积严格为正、设置 `breach_angle` 后火山口蓄水泄流至 `< 20%`。
- **Rothermel (1972) 物理坡度-风向耦合林火蔓延风险指数 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 60 个 DSL 算子 `mask_wildfire`（`compute_wildfire_risk`、`WildfireConfig`、`WildfireField`）：融合 Rothermel 坡度预热项（$\phi_s \propto \tan^2\beta$）、上坡顺风耦合项（$\phi_w \propto U^{1.5}\max(0, \cos\Delta\theta)$）及局地干燥度/高程暴露，输出归一化 `[0, 1]` 林火风险遮罩与统计指标（`mean_hazard`、`high_risk_pct`、`extreme_risk_pct`），同步透传至 `wasm_api::generate_and_eval_json` 与 MCP `strath_list`（精确暴露 **60 个 DSL 算子**）。
  - 解析单元测试与 CLI 集成测试验证顺风上坡火险显著高于平地与背风下坡、增大 `wind_speed` 时顺风上坡火险单调严格上升、西风 (`270°`) 反转至东风 (`90°`) 时两侧火险精确镜像对称（误差 `< 1e-4`）。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**127/127**（101 单元测试 + 26 集成测试）全绿，正式达成 **60 DSL 算子里程碑**！
  - 双档 `release-lite` 体积：`lite` = **848.6 KiB (`868,992 B`, `<= 900 KB`, 仅增 `+32 B`)**、`full` = **2.29 MiB (`2,404,496 B`, `<= 2.64 MiB`)**。

## `v3.5.16` — 突破 130+ 双模式测试里程碑：海岸波浪海蚀崖与沙滩 (`coastal_erosion`, 61 算子)、OpenUSD `--usda` & 工程纵断面 (`strath profile`)
- **物理海岸波浪海蚀崖与缓坡沙滩沉积算子 ([`src/erosion.rs`](./src/erosion.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 61 个 DSL 算子 `coastal_erosion`（`CoastalErosionConfig`、`apply_coastal_erosion`）：基于两遍 Chamfer 海岸带距离场区分陡岸岬角与缓坡海湾，陡岸侧下切海蚀平台并加陡海蚀崖壁，缓坡低能区按 Bruun/Dean 凹平衡剖面沉积砂质海滩与潮间浅滩；接入 MCP `strath_list`（精确 **61** 算子）。
  - 双海岸单元测试验证岬角坡脚下切海蚀平台、海蚀崖最大坡度严格增大、缓坡海湾沙滩沉积显著增加且全图零 `NaN`/越界。
- **OpenUSD `#usda 1.0` 3D 地形网格与 PBR 材质导出 ([`src/io/mesh.rs`](./src/io/mesh.rs), [`src/main.rs`](./src/main.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 提取纯内存零文件 I/O `encode_terrain_usda`（声明 `metersPerUnit = 1.0`、`upAxis = "Y"`、`points`/`faceVertexCounts`/`faceVertexIndices`/`normals`/`primvars:st` 与 `UsdPreviewSurface` + `UsdUVTexture` PBR 绑定）与 `export_terrain_usda`，接入独立 CLI 标志 `strath build --usda` 及 `wasm_api::export_terrain_usda_str`。
  - 单元测试校验水密闭合索引拓扑、所有顶点法线单位长度（误差 `< 1e-3`）与 OpenUSD 语法括号平衡完整性。
- **工程级纵断面地形剖面提取工具 ([`src/eval.rs`](./src/eval.rs), [`src/main.rs`](./src/main.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增 `extract_profile`、`TerrainProfile`（`to_json`/`to_csv`/`to_svg`）、CLI 子命令 `strath profile`（支持 `--from`/`--to`/`--samples`/`--format json|csv|svg`/`--out`）与 `wasm_api::extract_profile_json`，精确计算 3D 地表路径长度、累计爬升/下降、最大纵坡（%）并生成零依赖清晰矢量 SVG 高程图。
  - 解析斜坡单元测试校验 25% 倾斜平面爬升量、最大纵坡与 3D 地表路径长度与解析解误差严格 `< 0.5%`。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**132/132**（105 单元测试 + 27 集成测试）全绿，正式突破 **130+ 双模式测试里程碑**！
  - 双档 `release-lite` 体积：`lite` = **864.9 KiB (`885,664 B`, `<= 900 KB`)**、`full` = **2.29 MiB (`2,404,592 B`, `<= 2.64 MiB`, 仅增 `+96 B`)**。

## `v3.5.17` — 大世界无缝 1px 共享边瓦片分块 (`--tiles NxN`)、曲流河道 (`river_meander`, 62 算子) & `lite` 零增长体积整理
- **大世界无缝瓦片分块导出引擎 ([`src/io/tiles.rs`](./src/io/tiles.rs), [`src/io/mod.rs`](./src/io/mod.rs), [`src/main.rs`](./src/main.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增 `TileGridConfig`、`HeightmapTile`、`WorldTileGrid`、`split_heightmap_tiles` 与 `export_world_tiles`：支持 `2^k` 与 `2^k+1` 任意分辨率切分为精确 `(res/N + 1) × (res/N + 1)` 1px 共享边瓦片，写出 `tiles/tile_{x}_{y}.r16` 与统一全局 `[min_h, max_h]` 归一化标尺 `tiles/tiles_manifest.json`（含 UE5 `ue5_landscape_z_scale`、每块世界坐标偏移与高程极值），并接入 CLI `strath build --tiles 2x2|4x4` 及 `wasm_api::export_world_tiles_manifest_json`。
  - 单元与 CLI 端到端集成测试逐像元校验 `2x2` 切分出 4 块 `.r16` 瓦片的全部左右共享列、上下共享行与中心四向交点 **0-bit 完全比特一致**。
- **曲流河道与河漫滩冲积平原算子 ([`src/hydrology.rs`](./src/hydrology.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 62 个 DSL 算子 `river_meander`（`RiverMeanderConfig`、`apply_river_meander`）：生成正弦曲流主河道（外弯凹岸深槽陡壁 + 内弯凸岸缓坡点坝沉积）与宽阔平坦河漫滩，接入 MCP `strath_list`（精确 **62 算子**）。
  - 单元测试验证曲流顶点外弯凹岸坡度严格大于内弯点坝坡度（`> 1.35×`）且河道纵剖面底床平滑连续、零 `NaN`。
- **`lite` 体积整理与全量三目标门禁**：
  - 抽取 `src/main.rs` 公共参数拆分器 `split_positional_and_flags` 合并 `cmd_inspect`/`cmd_profile` 重复代码，实现新增 2 项大功能的同时 `lite` 体积 **`+0 B` 零增长**！
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**136/136**（108 单元测试 + 28 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **864.9 KiB (`885,664 B`, `+0 B` 零增长，严格 `<= 875 KiB` & `<= 900 KB`)**、`full` = **2.31 MiB (`2,421,104 B`, `<= 2.64 MiB`)**。

## `v3.5.18` — $2^6 = 64$ 算子 + 140+ 双模式测试双里程碑：USDA/FAO RUSLE (`mask_soil_erosion`) & 非对称风成沙丘 (`sand_dunes`)
- **USDA/FAO 修正通用土壤流失方程 RUSLE ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 63 个 DSL 算子 `mask_soil_erosion`（`RusleConfig`、`RusleField`、`compute_rusle`、`mask_soil_erosion`）：复用 `compute_twi` 的 Priority-Flood + MFD 上游汇水面积 $a$ 计算 Moore & Burch (1986) 坡长坡度因子 $LS = (a/22.13)^{0.4}(\sin\beta/0.0896)^{1.3}$ 与年土壤流失量 $A = R K LS C P$（$\text{t}\cdot\text{ha}^{-1}\cdot\text{yr}^{-1}$），透传 `rusle: {mean_loss_t_ha_yr, max_loss_t_ha_yr, severe_erosion_pct}` 至 `wasm_api`。
  - 解析单元测试验证均匀倾斜平面 $A$ 与解析公式误差 `< 2%`、严格随 $R, K, C, P$ 线性成比例（误差 `< 1e-4`）、陡坡远大于缓坡、平地及淹没水域流失为 `0`。
- **非对称风成新月/横向沙丘地貌算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 64 个 DSL 算子 `sand_dunes`（`SandDunesConfig`、`apply_sand_dunes`）：沿主导风向生成平缓迎风坡（stoss）与陡峭背风滑落面（slip face）、新月形侧翼弯曲并沉积至松散沙层（`sediment`），无缝支持 `mask=<name>` 局部调制，MCP `strath_list` 精确暴露 **$2^6 = 64$ 个 DSL 算子**。
  - 解析单元测试验证背风滑落面坡度严格大于迎风坡（`> 1.8×`）且风向反转 `180°` 后滑落面方向精确翻转。
- **全栈三目标验证、安全审计与双档体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**141/141**（112 单元测试 + 29 集成测试）全绿，正式达成 **$2^6 = 64$ 算子 + 140+ 双模式测试双里程碑**！
  - 双档 `release-lite` 体积：`lite` = **864.9 KiB (`885,696 B`, 仅增 `+32 B`, 严格 `<= 885 KiB` & `<= 900 KB`)**、`full` = **2.31 MiB (`2,421,136 B`, 仅增 `+32 B`, `<= 2.64 MiB`)**。

## `v3.5.19` — 冰川 U 形槽谷与冰碛垄雕刻 (`glacial_carve`, 65 算子) & 第一菲涅耳区视距链路分析仪 (`strath los`)
- **物理冰川 U 形谷、冰斗与冰碛垄雕刻算子 ([`src/erosion.rs`](./src/erosion.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 65 个 DSL 算子 `glacial_carve`（`GlacialCarveConfig`、`apply_glacial_carve`）：基于雪线以上高程排序冰流路由与沿冰流纵坡正交投影，适度下切谷心并重点刻蚀 V 形谷两翼拓宽为宽平坦抛物线 U 形冰川槽谷（严格受 `depth` 上限约束），同时在冰缘与末端沉积侧碛/终碛垄；支持 `mask=<name>` 局部调制，MCP `strath_list` 精确暴露 **65 算子**。
  - 单元测试验证尖锐 V 形谷底显著展宽为平缓 U 形槽谷、最大下切严格 `<= depth`、正冰碛沉积且全图零 `NaN`。
- **点对点通信/无人机视距与第一菲涅耳区净空分析仪 ([`src/eval.rs`](./src/eval.rs), [`src/main.rs`](./src/main.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增 `LosLinkConfig`、`LosLinkReport`、`analyze_los_link`、CLI 子命令 `strath los`（支持 `--from`/`--to`/`--tx-height`/`--rx-height`/`--freq-ghz`/`--earth-curvature`/`--json`）与 `wasm_api::analyze_los_link_json`：精确计算 $F_1(d_1,d_2) = \sqrt{\lambda d_1 d_2/(d_1+d_2)}$、ITU-R $k=4/3$ 地球曲率折射凸起 $d_1 d_2/(2kR_E)$、`min_clearance_m`、`min_fresnel_pct`、最严重遮挡点坐标及 `optical_clear` / `fresnel_60_clear` 判定。
  - 黄金解析单元测试验证 10 km `2.4 GHz` 平地跨中 $F_1 = 17.6715\text{ m}$（相对误差 `< 0.1%`）、地球曲率凸起 `1.47 m` 精确匹配、跨中升起山脊精准检出负净空与遮挡坐标。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**145/145**（115 单元测试 + 30 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **881.2 KiB (`902,304 B`, `<= 900 KB`)**、`full` = **2.32 MiB (`2,437,744 B`, `<= 2.64 MiB`)**。

## `v3.5.20` — 突破 150+ 双模式测试里程碑 & `-32.4 KiB` 无损瘦身：Zakšek 天空开阔度 (`mask_svf`, 66 算子) & 逐算子剖析 (`strath bench`)
- **Zakšek et al. (2011) 精确地平线天空开阔度系数 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 66 个 DSL 算子 `mask_svf`（`SvfConfig`、`SvfField`、`compute_svf`、`mask_svf`）：采用精确无超越函数恒等式 $\sin(\arctan s) = s/\sqrt{1+s^2}$ 计算 $\text{SVF} = 1 - \frac{1}{N}\sum_{i=1}^{N}\sin(\max(0,\gamma_i))$，输出 `[0, 1]` 漫射天空开阔度遮罩与统计（`mean_svf`、`min_svf`、`enclosed_pct`），同步透传至 `wasm_api::generate_and_eval_json` 与 MCP `strath_list`（精确 **66 算子**）。
  - 解析单元测试验证水平无限平面 `SVF == 1.000`（误差 `< 1e-4`）、深天坑底 `< 0.50`、山脊顶 `> 0.90` 且 8/16 方位角各向同性对称。
- **地形管线逐算子性能剖析命令 ([`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增 `PipelineBenchReport`、`benchmark_pipeline`、`wasm_api::bench_dsl_json` 并升级 `strath bench <file.strath> [--res 256] [--json]`（完全兼容原 `--sizes` GPU/CPU 硬件基准），精确报告每个 DSL 算子耗时（`ms`）、占比（`%`）与总吞吐量（`MPix/s`）。
- **`lite` 与 `full` 双档 `-32.4 KiB` 无损瘦身治理 ([`src/parallel.rs`](./src/parallel.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 将 `par_for_each_row_mut` / `par_map_rows` 内部线程分发改为闭包类型擦除 `par_for_each_row_mut_dyn` / `par_map_rows_dyn`（彻底消除 30+ 处 `std::thread::scope` 闭包单态化膨胀），同时在 `dsl.rs` 合并 18 处重复 `mask_*` 分支与 `arg_out`、在 `main.rs`/`mcp.rs` 抽离共享 `load_positional_or_flag_dsl` 与 `io_str`，**零功能削弱、零性能损失**下直接回收整整 **2 个 Mach-O `__TEXT` 页（`-33,184 B`）**！
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**151/151**（120 单元测试 + 31 集成测试）全绿，正式突破 **150+ 双模式测试里程碑**！
  - 双档 `release-lite` 体积：`lite` = **848.8 KiB (`869,120 B`, 较 `v3.5.19` 直降 `-32.4 KiB`, 远低于 `<= 868 KiB` 目标)**、`full` = **2.29 MiB (`2,404,544 B`, 较 `v3.5.19` 直降 `-32.4 KiB`, `<= 2.64 MiB`)**。

## `v3.5.21` — Yokoyama 正/负地形开阔度 (`mask_openness`) & 差异风化盖岩台地 (`mesa_strata`，68 算子 · 155/155 测试)
- **Yokoyama et al. (2002) 正/负地形开阔度 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 67 个 DSL 算子 `mask_openness`（`OpennessMode`、`OpennessConfig`、`OpennessField`、`compute_openness`、`mask_openness`）：沿 8/16 方位精确计算平均天顶角（正开阔度 $\Phi_L$）与平均天底角（负开阔度 $\Psi_L$），支持 `positive` / `negative` / `diff`（RRIM 凹凸对比）三种模式并透传 `mean_pos_deg`/`mean_neg_deg` 至 `wasm_api`。
  - 解析单元测试验证水平无限平面 $\Phi_L \equiv 90.0^\circ$ 且 $\Psi_L \equiv 90.0^\circ$（误差 `< 1e-3`），凸起山脊顶严格满足 $\Phi_L > 90^\circ > \Psi_L$，凹陷 V 形谷底严格满足 $\Psi_L > 90^\circ > \Phi_L$。
- **差异风化沉积岩层台地/单面山盖岩算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 68 个 DSL 算子 `mesa_strata`（`MesaStrataConfig`、`apply_mesa_strata`）：采用 $C^\infty$ 单调阶梯传递函数将连续斜坡塑造成交替的硬质砂岩垂直悬崖与平坦台面（同步按岩性抗侵蚀性写入 `hardness` 层），支持 `dip_x`/`dip_y` 地层倾角生成倾斜单面山 Cuesta 地貌与 `mask=<name>` 局部调制；MCP `strath_list` 精确暴露 **68 算子**。
  - 解析单元测试验证对均匀线性斜坡施加 `mesa_strata` 后坡度直方图形成清晰双峰分布（平缓台面 `< 12°` 与垂直崖壁 `> 35°` 均远多于中间过渡带）且零 `NaN`。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**155/155**（123 单元测试 + 32 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **865.0 KiB (`885,712 B`, `<= 900 KiB`)**、`full` = **2.29 MiB (`2,404,576 B`, 仅增 `+32 B`, `<= 2.64 MiB`)**。

## `v3.5.22` — 70 算子 + 160+ 测试双里程碑：Zevenbergen-Thorne 微分曲率 (`mask_curvature_zt`) & 复杂行星撞击坑 (`impact_crater`)
- **Zevenbergen & Thorne (1987) 解析二阶微分地貌曲率 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 69 个 DSL 算子 `mask_curvature_zt`（同时向下兼容升级 `mask_curvature kind=profile|plan|mean|gaussian`）：基于 3×3 局地二次多项式微分（`p, q, r, s, t`）精确求解 `profile`（沿坡加速度/侵蚀曲率）、`plan`（等高线汇流/发散曲率）、`mean`（平均曲率 $H$）与 `gaussian`（高斯曲率 $K = \kappa_1 \kappa_2$），计算物理统计 `mean_curv`、`std_curv`、`convex_pct`、`concave_pct` 并透传至 `wasm_api::generate_and_eval_json`。
  - 解析单元测试验证：抛物面 $z = a(x^2 + y^2)$ 内部平均曲率与高斯曲率分别精确匹配解析解 $2a$ 与 $4a^2$（误差 `< 1%`）；圆柱槽谷 $z = a x^2$ 高斯曲率精确为 `0`（`< 1e-4`）；水平平面 4 种曲率均严格等于 `0.0`。
- **复杂行星撞击坑与中央反弹峰算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 70 个 DSL 算子 `impact_crater`（`ImpactCraterConfig`、`apply_impact_crater`）：刻画抛物线挖掘坑底、可选复杂撞击坑中央反弹隆起峰（`central_peak > 0`）与内壁阶地、陡峭隆起坑缘环壁以及 $u^{-3}$ 幂律放射状溅射毯，支持 `mask=<name>` 局部调制；MCP `strath_list` 精确暴露 **70 个 DSL 算子**（正式达成 **70 算子里程碑**）。
  - 解析单元测试验证：复杂撞击坑中央峰显著高于周边环形槽谷且坑缘高于外围基准面；`central_peak == 0` 退化为单调凹碗且 Priority-Flood 封闭蓄水体积与水深均显著为正；确定性可复现且外围零扰动。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**161/161**（128 单元测试 + 33 集成测试）全绿，正式达成 **70 DSL 算子 + 160+ 双模式测试双里程碑**！
  - 双档 `release-lite` 体积：`lite` = **865.0 KiB (`885,744 B`, 仅增 `+32 B`, `<= 900 KiB`)**、`full` = **2.29 MiB (`2,404,608 B`, 仅增 `+32 B`, `<= 2.64 MiB`)**。

## `v3.5.23` — 多观测塔联合 3D 视域 (`mask_viewshed_multi`) & 原生 Baseline GeoTIFF 导入闭环 (`import_geotiff`，72 算子 · 166/166 测试)
- **多站点联合视域与覆盖重叠度分析 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 71 个 DSL 算子 `mask_viewshed_multi`（`MultiViewshedMode`、`MultiViewshedConfig`、`MultiViewshedField`、`compute_viewshed_multi`、`mask_viewshed_multi`）：支持 `1..=64` 个观测站点（JSON 数组 `points=[[0.2,0.2],[0.8,0.8],...]` 或分号格式，自动兼容归一化 UV 与米制坐标），提供 `union`（联合覆盖率/盲区）与 `count`（多塔冗余重叠度热图）双模式，并将 `observers`/`coverage_pct`/`blind_spot_pct`/`overlap_pct` 透传至 `wasm_api::generate_and_eval_json`；同时将 `dsl.rs` 中多处点列解析器统一合并为共享 `parse_point_list` 辅助函数。
  - 解析单元测试验证：单山脊两侧各布设 1 座观测塔时，双塔联合覆盖率严格高于任意单塔（彻底消除山脊背侧盲区），且 `count` 模式精确标出山脊顶部双塔重叠区（`counts == 2`）与单侧单塔覆盖区（`counts == 1`）。
- **原生 Baseline GeoTIFF (`Float32` / `UInt16`) 无损导入闭环 ([`src/io/dem.rs`](./src/io/dem.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 72 个 DSL 算子 `import_geotiff`（`import_geotiff_bytes`、`import_geotiff_file`），并加固 `parse_geotiff_bytes`（精确计数 `nodata_repaired`、兼容归一化 `UInt16`/`UInt8` 的 `GDAL_NODATA (42113)` 阈值与 IFD 条目数安全上限）；支持 `II` (LE) / `MM` (BE)、`Float32`/`Float64`/`UInt16`/`Int16`/`UInt8`、自动解析 `ModelPixelScaleTag (33550)` 与 `sync_scale=true` 还原物理世界尺度；MCP `strath_list` 精确暴露 **72 个 DSL 算子**。
  - 解析与端到端闭环验证：`write_geotiff` → `import_geotiff sync_scale=true` 逐像元高程最大误差 `< 1e-4 m`、世界尺度精确还原、`MM` 大端 `UInt16` + `GDAL_NODATA` 空洞自动修复、畸形/截断文件零 Panic 报错。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**166/166**（132 单元测试 + 34 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **865.0 KiB (`885,760 B`, 仅增 `+16 B`, `<= 900 KiB`)**、`full` = **2.31 MiB (`2,421,136 B`, `<= 2.64 MiB`)**。

## `v3.5.24` — 突破 170+ 测试里程碑：$O(N)$ 精确距河缓冲带 (`mask_distance_to_stream`) & USGS 多方位山影 (`mask_hillshade`，74 算子 · 171/171 测试)
- **$O(N)$ 精确欧氏距河/距水体缓冲带遮罩 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 73 个 DSL 算子 `mask_distance_to_stream`（`StreamDistanceConfig`、`StreamDistanceField`、`compute_distance_to_stream`、`mask_distance_to_stream`）：纯 Rust 实现 $O(N)$ Felzenszwalb-Huttenlocher 可分离抛物线精确 2D 欧氏距离变换（`f64` 零漂移，支持 `flow_threshold`、显式 `water_level`、`max_dist` 与 `invert=true/false`，未运行 `hydro` 时自动基于 MFD 汇水推导河网），透传 `mean_dist_m`/`riparian_pct`/`stream_cells` 至 `wasm_api::generate_and_eval_json`。
  - 解析单元测试验证：平地中心笔直河道全网格逐像元计算距离与解析垂直距离 $|x - L/2|$ 误差严格 `< 1e-4 m`，3-4-5 对角点距离精确等于 `100.0 m`。
- **USGS / 瑞士风格多方位制图山体阴影 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 74 个 DSL 算子 `mask_hillshade`（`HillshadeMode`、`HillshadeConfig`、`HillshadeField`、`compute_hillshade`、`mask_hillshade`）：实现 Mark (1992) / USGS 四方位加权多向山影（`225°, 270°, 315°, 360°` 正交 $\cos^2$ 权重恒等于 `2.0`）与经典 Horn (1981) 单方位山影，并透传 `mode`/`mean_shade`/`std_shade`/`shadowed_pct` 至 `wasm_api`；MCP `strath_list` 精确暴露 **74 个 DSL 算子**。
  - 解析单元测试验证：水平平面在单/多方位模式下任意太阳高度角均精确输出 $\sin(\text{altitude})$（误差 `< 1e-4`）；对平行主光束走向的 NW–SE 山脊（单向 `315°` 对比度 `< 1e-3` 扁平化），`mode=multi` 保持 `> 0.25` 清晰明暗对比，N–S/E–W 正交山脊亦均保持清晰立体感。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**171/171**（136 单元测试 + 35 集成测试）全绿，正式突破 **170+ 双模式测试里程碑**！
  - 双档 `release-lite` 体积：`lite` = **865.2 KiB (`885,952 B`, 仅增 `+192 B`, `<= 900 KiB`)**、`full` = **2.31 MiB (`2,421,232 B`, 仅增 `+96 B`, `<= 2.64 MiB`)**。

## `v3.5.25` — GIS 多准则加权选址评价 (`mask_suitability`) & 分汊河口三角洲 (`river_delta`，76 算子 · 175/175 测试)
- **GIS 多准则加权适宜性评价与 Top-K NMS 选址算子 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 75 个 DSL 算子 `mask_suitability`（`SuitabilityCandidate`、`SuitabilityConfig`、`SuitabilityField`、`compute_suitability`、`mask_suitability`）：支持将任意命名物理遮罩按正负权重（正权重偏好高值，负权重偏好 `1 - mask`）进行自动归一化的加权线性综合评价（MCE / WLC），硬约束排除超坡（`max_slope`）与洪水/滑坡等灾害区（`exclude` / `exclude_thresh`），并采用非极大值抑制（NMS）自动提取间距严格 `>= min_sep` 的 Top-K 最优候选选址 `(x_m, y_m, elev_m, score)` 及适宜面积（`suitable_pct`、`suitable_area_km2`、`excluded_pct`）透传至 `wasm_api::generate_and_eval_json`。
  - 单元测试验证：高权重无灾害区得分最高、被 `exclude` 覆盖及超坡悬崖区严格归 `0.0`、Top-K 候选点按得分严格降序且两两距离 `>= min_sep`。
- **分汊河口三角洲与冲积沙洲算子 ([`src/hydrology.rs`](./src/hydrology.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 76 个 DSL 算子 `river_delta`（`RiverDeltaConfig`、`apply_river_delta`）：从入海口沿扇形张角 `spread` 沉积平缓扇状三角洲淤积洲滩（含叶状入海口沙嘴），并递归分汊刻蚀多级曲折入海汊道与天然岸堤，支持 `mask=<name>` 局部调制；MCP `strath_list` 精确暴露 **76 个 DSL 算子**。
  - 单元测试验证三角洲扇区同时存在隆起出露冲积沙洲与多条深切入海汊道（含正 `river_depth`）、零 `NaN` 且确定性复现。
- **全栈三目标验证、安全审计与体积核验**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**175/175**（139 单元测试 + 36 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **881.4 KiB (`902,544 B`, `<= 900 KiB`)**、`full` = **2.32 MiB (`2,437,824 B`, `<= 2.64 MiB`)**。

## `v3.5.26` — 78 算子、180/180 测试里程碑 & `-Wl,-map` Mach-O 专项深度无损瘦身（`-48.9 KiB`）：瑞士 SLF 雪崩 (`mask_avalanche`) & 干旱丹霞恶地 (`badlands`)
- **`-Wl,-map` Mach-O 双档专项无损瘦身 ([`src/parallel.rs`](./src/parallel.rs), [`src/mask.rs`](./src/mask.rs), [`src/hydrology.rs`](./src/hydrology.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/main.rs`](./src/main.rs), [`src/io/html.rs`](./src/io/html.rs))**：
  - 使用 `-C link-arg=-Wl,-map` 剖析全库符号分布，在 [`src/parallel.rs`](./src/parallel.rs) 实现零 `unsafe`、零额外堆分配、最坏时间 $O(N \log N)$ 的共享紧凑堆排 `heapsort_by_dyn` / `sort_slice_by` / `sort_f32_asc` / `sort_indices_by_f32_desc`，替换全仓全部 18 处生产 `.sort*`（消除 100% 属于 `strath` 的 `core::slice::sort` driftsort 泛型单态化膨胀，`~33.4 KiB`）；
  - 将 `MaskRegister` 中全仓唯一的 `BTreeMap<String, MaskField>` 替换为保持相同有序语义的 `Vec<(String, MaskField)>` 二分查找（彻底剥离 `alloc::collections::btree`）；将 `compute_watersheds` 的 `HashMap<usize, _>` 替换为更快的扁平 `Vec` 数组；在 `dsl.rs` 与 `main.rs` 抽离 `#[inline(never)]` 公共参数与 `FractalParams`/`StratovolcanoConfig`/`DemImportConfig` 解析器并精简 `html.rs` 模板空白；
  - **在新增两大复杂算子的前提下**，实现跨 16 KiB Mach-O `__TEXT` 页（48 页 → 47 页）无损回落：`lite` 从 `881.4 KiB` (`902,544 B`) 直降至 **`832.5 KiB` (`852,512 B`, `-48.9 KiB`)**，`full` 从 `2.32 MiB` (`2,437,824 B`) 直降至 **`2.28 MiB` (`2,387,808 B`, `-48.8 KiB`)**！
- **瑞士 SLF 高山雪崩起始区（PRA）与能量线冲出区评估 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 77 个 DSL 算子 `mask_avalanche`（`AvalancheConfig`、`AvalancheField`、`compute_avalanche`、`mask_avalanche`）：基于 Maggioni & Gruber (2003) 与瑞士 SLF 工程雪崩模型，在 `snowline` 以上坡度处于 `min_slope..=max_slope`（默认 `28°..55°`、`38°` 达峰值；平地 `<28°` 与垂直崖壁 `>60°` 严格为 `0`）计算起始概率 PRA，再按高程降序沿最陡下降邻域按 Heim $\alpha$ 能量角（`alpha_deg = 22°`）向谷底延伸冲出堆积带；透传 `release_pct`/`runout_pct`/`high_hazard_pct` 至 `wasm_api::generate_and_eval_json`。
  - 解析单元测试验证：`0°` 平地与 `75°` 悬崖 PRA 严格为 `0.0`，`38°` 雪线上方陡坡精准触发高 PRA 并沿下坡冲出至平坦谷底且在能量线末端精准归 `0`。
- **干旱恶地/丹霞密集刀脊冲沟地貌算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 78 个 DSL 算子 `badlands`（`BadlandsConfig`、`apply_badlands`）：面向南达科他恶地/中国丹霞地貌，采用多级锐利 Ridged 刀脊分形与斜坡方向拉长分枝冲沟，沿中等坡面雕刻高密度陡直细沟（自动保护平坦台顶与极陡岩壁，严格受 `depth` 上限约束，支持 `mask=<name>` 局部调制）；MCP `strath_list` 精确暴露 **78 个 DSL 算子**。
  - 单元测试验证在倾斜斜坡上刻蚀出高密度刀脊冲沟、下切幅度严格有界、零 `NaN` 且确定性复现。
- **全栈三目标验证、安全审计与 180/180 测试里程碑**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**180/180**（143 单元测试 + 37 集成测试）全绿，正式突破 **180+ 双模式测试里程碑**！
  - 双档 `release-lite` 体积：`lite` = **832.5 KiB (`852,512 B`, `-48.9 KiB`, `<= 835 KiB`)**、`full` = **2.28 MiB (`2,387,808 B`, `-48.8 KiB`, `<= 2.64 MiB`)**。

## `v3.5.27` — 正式突破 80 DSL 算子里程碑 & 185/185 双模式全绿：Moore 河流侵蚀功率 (`mask_spi`) & 顺地形黏性熔岩流 (`lava_flow`)
- **Moore et al. (1991) 河流侵蚀功率指数 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 79 个 DSL 算子 `mask_spi`（`SpiConfig`、`SpiField`、`compute_spi`、`mask_spi`）：与 `mask_twi` 严格对偶，直接复用 Priority-Flood + Freeman/Quinn MFD 上游单位等高线汇水面积 $a$ 计算 $SPI = a \cdot \tan\beta$（零新增排序单态化），输出对数归一化 `[0, 1]` 侵蚀动能遮罩并将 `mean_spi`/`p95_spi`/`high_incision_pct` 透传至 `wasm_api::generate_and_eval_json`。
  - 解析单元测试验证：均匀倾斜平面内部 $SPI(y) = (y+1)\Delta x\tan\beta$ 随下坡严格线性增长且与解析解误差 `< 1.0%`；平地严格为 `0.0`，陡峭汇水 V 形沟槽远高于山脊顶（`> 5×`）。
- **顺地形黏性熔岩流与玄武岩冷却舌算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 80 个 DSL 算子 `lava_flow`（`LavaFlowConfig`、`LavaFlowResult`、`apply_lava_flow`）：基于 Hulme (1974) 宾汉塑性流变元胞模型（坡度越陡屈服临界厚度越薄、进入平谷随流距与时间冷却加厚凝固），严格优先向下坡基岩排泄杜绝开放斜坡逆坡爬升、遇封闭盆地溢流越槛、精准质量守恒、抬升坚硬玄武岩 `bedrock` 与 `hardness` 并支持 `out=lava_mask`；MCP `strath_list` 精确暴露 **80 个 DSL 算子**（达成 80 算子里程碑！），并将 `lava_flows` 统计透传至 `wasm_api`。
  - 物理单元测试验证：倾斜平面释放熔岩体积守恒误差 `< 0.5%`、严格零逆坡爬升、确定性可复现；带横向 V 形峡谷斜坡释放熔岩准确汇流填谷（谷底熔岩厚 `> 10×` 远侧山脊）并显著强化基岩抗侵蚀 `hardness`。
- **全栈三目标验证、安全审计与 80 算子 / 185 测试里程碑**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**185/185**（147 单元测试 + 38 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **848.7 KiB (`869,056 B`, `<= 860 KiB`)**、`full` = **2.28 MiB (`2,387,840 B`, 仅增 `+32 B`, `<= 2.64 MiB`)**。

## `v3.5.28` — 突破 190+ 双模式测试里程碑（82 算子 · 191/191 全绿）：Sappington $O(N)$ 矢量崎岖度 (`mask_vrm`) & 倾滑/走滑断层崖 (`fault_scarp`)
- **Sappington et al. (2007) $O(N)$ 3D 法线矢量地形崎岖度指数 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 81 个 DSL 算子 `mask_vrm`（`VrmConfig`、`VrmField`、`compute_vrm`、`mask_vrm`）：基于 3 通道高精度 `f64` 2D 前缀和积分图在 $O(1)$/像元计算任意窗口半径的 3D 法线矢量分散度 $\text{VRM} = 1 - \|\sum\hat{\mathbf{n}}_i\|/N \in [0, 1]$，彻底解耦坡度与破碎度；输出归一化 `[0, 1]` 遮罩并将 `mean_vrm`/`max_vrm`/`rugged_pct` 透传至 `wasm_api::generate_and_eval_json`。
  - 解析单元测试验证：任意倾角（`35°`/`45°`）光滑倾斜平面 `VRM == 0.0000`（误差 `< 1e-5`），积分图与暴力邻域求和误差 `< 1e-5`，破碎起伏乱石地形 `mean_vrm > 0.15` 且 `rugged_pct > 80%`。
- **地质正/逆断层崖与走滑断层错动算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 82 个 DSL 算子 `fault_scarp`（`FaultScarpConfig`、`apply_fault_scarp`）：沿断层线 `(x0, y0) -> (x1, y1)` 同步支持盆岭式倾滑断层崖抬升/下沉 `throw`（断层带外精确保持步阶高差，断层崖面叠加微破裂岩面并强化 `hardness`）与圣安德烈亚斯/Wallace Creek 式切向走滑双线性平流错断 `strike_slip`，支持 `mask=<name>` 局部调制；MCP `strath_list` 精确暴露 **82 个 DSL 算子**。
  - 解析几何验证：水平基准面施加 `throw=80` 后上下盘高程差精确等于 `80.0 m`（误差 `< 0.1 m`）；南北向笔直山脊施加 `strike_slip=120` 后上盘脊顶精确横向错位 `120.0 m`（误差 `< 1e-3 m`）；负断距逆断层确定性可复现且零 `NaN`。
- **全栈三目标验证、安全审计与 190+ 测试里程碑**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**191/191**（152 单元测试 + 39 集成测试）全绿，正式突破 **190+ 双模式测试里程碑**！
  - 双档 `release-lite` 体积：`lite` = **848.7 KiB (`869,088 B`, 仅增 `+32 B`, `<= 875 KiB`)**、`full` = **2.29 MiB (`2,404,368 B`, `<= 2.64 MiB`)**。

## `v3.5.29` — 正式突破 200+ 双模式自动化测试里程碑（84 算子 · 201/201 全绿）：罗盘坡向扇区 (`mask_aspect`) & 等高线梯田 (`contour_terraces`)
- **罗盘方位坡向扇区与八方位玫瑰统计 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 83 个 DSL 算子 `mask_aspect`（`AspectConfig`、`AspectField`、`compute_aspect`、`mask_aspect`）：严格遵循地理罗盘约定（`0°=N, 90°=E, 180°=S, 270°=W`），坡度小于 `min_slope` 的平地精确归零输出避免方位噪点，目标方位扇区内按平滑余弦衰减输出 `[0, 1]`，同步计算四向/平地与八方位玫瑰占比并将 `north_pct`/`east_pct`/`south_pct`/`west_pct`/`flat_pct` 透传至 `wasm_api::generate_and_eval_json`。
  - 解析验证：纯南向斜坡 `azimuth=180` 精确输出 `1.000`、`azimuth=0` 输出 `0.000`（误差 `< 1e-4`）；纯水平平面 `flat_pct == 100.0%` 且全图遮罩为 `0.0`；对称圆锥四向及八方位玫瑰总和严格等于 `100.0%`。
- **等高线梯田与带田埂阶梯台地算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 84 个 DSL 算子 `contour_terraces`（`ContourTerracesConfig`、`apply_contour_terraces`）：按精确高程步距 `step` 划分平坦阶面与陡坎坎壁，支持在阶缘外侧堆起灌溉田埂/矿山安全挡墙 `berm`，仅在有效坡度带 `min_slope..max_slope` 内作用以保留平地与绝壁，支持 `mask=<name>` 局部调制；MCP `strath_list` 精确暴露 **84 个 DSL 算子**。
  - 解析验证：15° 均匀斜坡经 `contour_terraces step=25` 后形成间距精确 `25.0 m` 的宽阔平坦阶面（平台坡度 `< 5.5°`），`0°` 平地与 `62°` 陡崖保持 `< 1e-4 m` 零扰动。
- **全预设目录与 CLI 边界回归套件 + 201/201 里程碑核验**：
  - 新增全预设目录静态诊断、同种子位级确定性、零起伏/错维 `eval`/`diff` 边界以及 CLI 非法参数零 Panic 回归套件。
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**201/201**（160 单元测试 + 41 集成测试）全绿，正式跨越 **200+ 双模式自动化测试里程碑**！
  - 双档 `release-lite` 体积：`lite` = **848.7 KiB (`869,104 B`, 仅增 `+16 B`, `<= 875 KiB`)**、`full` = **2.29 MiB (`2,404,384 B`, 仅增 `+16 B`, `<= 2.64 MiB`)**。

## `v3.5.30` — 迈向 90 算子（87 算子 · 208/208 全绿）：山地垂直带 (`mask_alpine_zones`)、山前冲积扇 (`alluvial_fan`) & 冰川峡湾 (`fjord_carve`)
- **山地垂直生态带谱分类遮罩 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 85 个 DSL 算子 `mask_alpine_zones`（`AlpineZone`、`AlpineZonesConfig`、`AlpineZonesField`、`compute_alpine_zones`、`mask_alpine_zones`）：划分 `lowland`/`montane`/`subalpine`/`alpine`/`nival` 5 级垂直带，引入南北半球感知的阳坡/阴坡热量偏移 `±aspect_shift`，输出全带序号或单带二值遮罩并将 5 带面积占比透传至 `wasm_api::generate_and_eval_json`。
  - 解析验证：对称东西向山脊北半球南坡林线严格高于北坡（差值精确匹配 `2 * aspect_shift`），南半球阳坡方向精确反转，5 带占比总和严格等于 `100.0%`。
- **山前冲积扇与辫状浅槽算子 ([`src/hydrology.rs`](./src/hydrology.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 86 个 DSL 算子 `alluvial_fan`（`AlluvialFanConfig`、`apply_alluvial_fan`）：从山口顶点呈指数凹面扇形沉积松散冲积层（写入 `hf.sediment` 并适度软化 `hf.hardness`），同步刻蚀放射状辫状浅汊槽，支持 `mask=<name>` 局部调制。
- **冰川深切峡湾算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 87 个 DSL 算子 `fjord_carve`（`FjordCarveConfig`、`apply_fjord_carve`）：在海岸高原深切低于海平面的宽底 U 形峡湾深槽、近直立冰蚀绝壁与内陆冰斗源壁，支持 S 形冰川曲流与 `mask=<name>` 局部调制；MCP `strath_list` 精确暴露 **87 个 DSL 算子**。
- **配套无损体积治理 & 全量门禁核验**：
  - 消除 `src/io/mesh.rs`、`src/volumetric.rs`、`src/io/geojson.rs` 的 `HashMap<(u32,u32),u32>` 与 `HashMap<(i64,i64),Vec<usize>>` 泛型膨胀，合并 `encode_terrain_usda` 65 处静态 `writeln!` 与 `mask_twi`/`mask_spi` 分位数归一化逻辑，成功将新增 3 算子后的 `lite` 压回 48 页 `__TEXT` 边界内。
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**208/208**（166 单元测试 + 42 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **864.9 KiB (`885,616 B`, `<= 880 KiB`)**、`full` = **2.29 MiB (`2,404,400 B`, 仅增 `+16 B`, `<= 2.64 MiB`)**。

## `v3.5.31` — 正式达成 90 DSL 算子里程碑 & 216/216 全绿：山峰突起度 (`mask_prominence`)、辫状河 (`braided_river`) & 越野通行性 (`mask_traversability`)
- **0D 持久同调拓扑山峰突起度提取 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 88 个 DSL 算子 `mask_prominence`（`ProminentPeak`、`ProminenceConfig`、`ProminenceField`、`compute_prominence`、`mask_prominence`）：基于高程降序 Elder-Rule 并查集（0D Superlevel-Set Persistent Homology）精确计算每座局地山峰的地理突起度 `elev_m - key_col_m`（主峰取全地形总起伏），输出 Top-K 显著山峰列表 `(x_m, y_m, elev_m, prominence_m)` 与 `[0, 1]` 山峰显著度遮罩，透传至 `wasm_api::generate_and_eval_json`。
  - 解析验证：双峰地形（主峰 `1000 m`、次峰 `750 m`、关键鞍部 `500 m`、基面 `200 m`）精确检出次峰突起度 `250.0 m`（误差 `< 1.0 m`）与主峰突起度 `800.0 m`。
- **多股辫状砾石河谷地貌算子 ([`src/hydrology.rs`](./src/hydrology.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 89 个 DSL 算子 `braided_river`（`BraidedRiverConfig`、`apply_braided_river`）：在宽谷砾石滩内交织刻蚀多股分合游荡浅水道（写入 `hf.river_depth` 与 `hf.flow`）并沉积纺锤状砾石心滩（写入 `hf.sediment`），支持 `mask=<name>` 局部调制。
- **越野车辆/火星车全域物理通行性地图 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 90 个 DSL 算子 `mask_traversability`（`TraversabilityConfig`、`TraversabilityField`、`compute_traversability`、`mask_traversability`）：融合坡度上限 `max_slope`、Sappington VRM 破碎乱石惩罚、涉水深度阻断与泥泞阻力，输出 `[0, 1]` 物理通行性代价地图并将 `traversable_pct`/`mean_mobility`/`blocked_water_pct`/`blocked_slope_pct` 透传至 `wasm_api`；MCP `strath_list` 精确暴露 **90 个 DSL 算子**（正式达成 90 算子里程碑！）。
  - 解析验证：平坦干燥平地通行性 `1.000`，`45°` 陡崖与深水湖底严格为 `0.0`，高 VRM 乱石区通行性显著低于同坡度光滑路面。
- **全栈三目标验证、安全审计与 90 算子 / 216 测试里程碑**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**216/216**（173 单元测试 + 43 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **881.0 KiB (`902,176 B`, `<= 885 KiB`)**、`full` = **2.31 MiB (`2,420,944 B`, `<= 2.64 MiB`)**。

## `v3.5.32` — Mach-O 专项双页无损瘦身（`-32.3 KiB` → `848.7 KiB`）& 93 DSL 算子（223/223 全绿）：山脊骨架 (`mask_ridges`)、高山冰斗 (`cirque`) & 珊瑚环礁 (`atoll`)
- **Mach-O 双分段无损瘦身（`-Wl,-map` 剖析治理，零功能削弱）**：
  - 将 `src/dsl.rs` 中 56 KB 的单体 `execute_pipeline` 拆解为 `Box<ExecState>` + 3 个 `#[inline(never)]` 阶段分发器，并以零指针管道分隔单字符串表替换 `MASKED_STAGE_OPS` 与 `DEFAULT_MASK_OUTS`；
  - 将 `src/main.rs` 全部 CLI 标志数组改为零指针空格分隔单字符串，提取共享 `export_full_bundle` (`src/io/mod.rs`)、`render_preview_bundle` (`src/render.rs`) 与 `parse_and_exec` 消除 CLI/MCP 双端重复导出与渲染代码；
  - 复用已有 `miniz_oxide` 对 `src/io/html.rs` 12.2 KB 模板与 `src/dsl.rs` 四大预设模板进行无损 zlib-9 嵌入式存储（输出逐字节完全等价）；
  - 消除 `src/erosion.rs`（合并 `vel_x`/`vel_y` 单遍并行 + 迭代器去边界检查）、`src/hydrology.rs` 与 `src/mask.rs` 中高频 `panic::Location` 边界检查冗余，成功回收 **2 个完整 16 KiB Mach-O 分页**（`__TEXT: 802,816 → 786,432`，`__DATA_CONST: 65,536 → 49,152`），将 `lite` 从 `881.0 KiB` 压降至 **`848.7 KiB`（`-32.3 KiB`）**、`full` 从 `2.31 MiB` 压降至 **`2.29 MiB`（`-16.2 KiB`）**！
- **二阶海森分水岭山脊骨架提取 ([`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs))**：
  - 新增第 91 个 DSL 算子 `mask_ridges`（`RidgesConfig`、`RidgesField`、`compute_ridges`、`mask_ridges`）：基于 2D 高程海森矩阵最小特征值 $-\lambda_{\min}$ 提取尺度无关的锐利分水岭山脊骨架，支持 `min_elev` 截断并透传 `ridges` 统计至 `wasm_api::generate_and_eval_json`。
  - 解析验证：双斜坡屋脊地形脊顶精确命中 `> 0.75`，两侧平缓斜坡与倒置 V 形河谷底严格归零（`< 1e-4`）。
- **高山半圆形冰斗算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 92 个 DSL 算子 `cirque`（`CirqueConfig`、`apply_cirque`）：沿指定冰川出口方位 `azimuth` 刻蚀背靠陡峭围岩（Headwall）与微隆刃脊、面向冰川阈值出口的经典环形剧场冰斗，支持 `mask=<name>` 局部调制；验证围岩最大坡度显著大于开口端（`> +8°`）且完全确定性。
- **热带珊瑚环礁、中央潟湖与礁门算子 ([`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs))**：
  - 新增第 93 个 DSL 算子 `atoll`（`AtollConfig`、`apply_atoll`）：塑造露出海面的环状珊瑚礁盘、浅水中央潟湖、陡峭外礁斜坡及可选通海深水礁门缺口 `pass_angle`（支持 `none` 形成闭合环礁），支持 `mask=<name>` 调制；MCP `strath_list` 精确暴露 **93 个 DSL 算子**。
- **全量门禁核验（>= 222 测试全绿）**：
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**223/223**（179 单元测试 + 44 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **848.7 KiB (`869,104 B`, `-32.3 KiB`, `<= 855 KiB`)**、`full` = **2.29 MiB (`2,404,384 B`, `-16.2 KiB`, `<= 2.64 MiB`)**。

## `v3.5.33` — 冲刺 97 DSL 算子 + 规范化流水线格式化器 (`strath fmt`) + 234/234 双模式测试全绿
- **新增 4 个高价值物理地貌与高山 GIS 算子（93 → 97 DSL 算子）**：
  - **#94 `moraine`**（[`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs)）：冰川终碛/侧碛弧垄沉积算子（`MoraineConfig`、`apply_moraine`），沿指定出口方位 `azimuth` 与高程带堆积内侧陡峭（proximal）、外侧平缓（distal）的非对称弧形冰碛垄（写入 `hf.sediment` 并适度软化 `hf.hardness`），天然衔接 `glacial_carve` 与 `cirque`，支持 `mask=<name>` 局部调制；解析单测验证弧形垄体显著抬升、内外非对称剖面与位级确定性。
  - **#95 `salt_flat`**（[`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs)）：内流盐沼/干盐湖 Playa 平坦化算子（`SaltFlatConfig`、`apply_salt_flat`），将低于阈值的闭塞干盐盆地沉积整平（写入 `hf.sediment`）并可选生成 Voronoi 多边形盐结晶脊微起伏，支持 `mask=<name>` 局部调制；解析单测验证盆地内部高程标准差收敛极低、外部高地完全零破坏。
  - **#96 `scree`**（[`src/erosion.rs`](./src/erosion.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs)）：高山岩屑坡/倒石堆 Talus Apron 算子（`ScreeConfig`、`apply_scree`），识别坡度高于 `cliff_deg` 的陡崖并按重力休止角 `repose_deg`（默认 `34°`）向崖脚崩塌堆积岩屑裙边，自然平滑崖脚过渡，支持 `mask=<name>`；解析单测验证陡崖坡脚严格抬升、新堆积岩屑坡度收敛至休止角附近、平地严格零变化。
  - **#97 `mask_snowline`**（[`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs)）：地形气候雪线与积雪遮罩算子（`Hemisphere`、`SnowlineConfig`、`SnowlineField`、`compute_snowline`、`mask_snowline`），融合海拔雪线直减率、南北半球坡向太阳辐射偏移（`hemisphere=north|south`、`aspect_shift`）与陡崖雪崩吹蚀剔除（`max_slope`），输出 `[0, 1]` 连续积雪遮罩并透传 `snowline: {mean_snow, snow_covered_pct, effective_snowline_m}` 至 `wasm_api::generate_and_eval_json`；解析单测严格验证“高海拔背阴缓坡 > 同海拔阳坡 > 陡崖/低谷”且南半球阳坡方向精确反转；MCP `strath_list` 精确暴露 **97 个 DSL 算子**。
- **规范化流水线格式化器（[`src/dsl.rs`](./src/dsl.rs), [`src/lib.rs`](./src/lib.rs), [`src/main.rs`](./src/main.rs), [`src/wasm_api.rs`](./src/wasm_api.rs)）**：
  - 公开 `pub type StrathError = String;` 与 `pub fn format_pipeline_dsl(source: &str) -> Result<String, StrathError>`：完整保留 `#` 独立注释行与行尾注释、统一将 Windows CRLF (`\r\n`) 规范化为 LF (`\n`)、严格幂等（`fmt(fmt(s)) == fmt(s)`）、解析后 AST 与模拟输出完全一致，且对非法 DSL 返回可读错误零 Panic。
  - 新增 CLI 子命令 `strath fmt <input.strath> [--check | --write]`（`--check` 存在差异返回非零退出码供 CI 门禁、`--write` 原地覆写，默认输出至 stdout）与 `wasm_api::strath_format_dsl_json(dsl)`；同步审计全仓零 `include_str!` CRLF 敏感断言。
- **配套 `__DATA_CONST` 零损耗边界检查优化 & 全量门禁核验（>= 232 双模式测试）**：
  - 将 `src/erosion.rs`（`erode_thermal_cpu`、`erode_wind_cpu`、`apply_coastal_erosion`、`apply_glacial_carve`、`apply_scree`）与 `src/tectonics.rs`（`apply_moraine`、`apply_salt_flat`）高频循环改为切片迭代与安全 `.get()`/`.get_mut()`，回收 1 个完整 16 KiB `__DATA_CONST` Mach-O 分页（`65,536 → 49,152 B`），在新增 4 大物理算子与完整格式化器后将 `lite` 严控在 **`864.9 KiB`**！
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**234/234**（189 单元测试 + 45 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **864.9 KiB (`885,680 B`, `<= 875 KiB`)**、`full` = **2.31 MiB (`2,420,960 B`, `<= 2.38 MiB`)**。

## `v3.5.34` — 历史性里程碑：正式跨入 **100 DSL 算子殿堂** + 双向无损 JSON 管线 IR (`strath ir`) + **246/246** 双模式测试全绿（最终封版）
- **压轴 3 大旗舰算子，正式达成 100 DSL 算子里程碑（97 → 100 DSL 算子，MCP `strath_list` 精确暴露 `ops.len() == 100`！）**：
  - **#98 `canyon_slot`**（[`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs)）：Antelope/Zion 风格狭缝峡谷深切算子（`CanyonSlotConfig`、`apply_canyon_slot`），在高原台面沿任意方位与双谐波蜿蜒度深切窄壁陡崖峡谷（带沉积岩阶梯侧壁与谷底冲积/浅溪），支持 `mask=<name>`；解析单测验证谷心深度显著下切（`> 180 m`）、谷壁陡峭（`> 35°`）、远离谷道的高原面严格零扰动（`delta == 0.0`）且位级确定。
  - **#99 `estuary`**（[`src/tectonics.rs`](./src/tectonics.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs)）：Savenije (2005) 指数展宽潮汐漏斗河口与潮间带滩涂算子（`EstuaryConfig`、`apply_estuary`），沿出海方位按 $W(s) = W_{\text{head}}(W_{\text{mouth}}/W_{\text{head}})^s$ 指数展宽入海口，雕琢加深潮下主河槽与海平面附近平缓潮间带淤泥滩涂，支持 `mask=<name>`；解析单测验证出海端开口宽度严格超过上游端 `2×` 以上（东西/南北多方位均成立）、潮间带平滑过渡且位级确定。
  - **#100 `mask_biome_index`**（[`src/mask.rs`](./src/mask.rs), [`src/dsl.rs`](./src/dsl.rs), [`src/mcp.rs`](./src/mcp.rs), [`src/wasm_api.rs`](./src/wasm_api.rs)）：第 100 号收官算子！Whittaker / Holdridge 生态植被肥力遮罩（`BiomeIndexConfig`、`BiomeIndexField`、`compute_biome_index`、`mask_biome_index`），融合海拔生物温度直减率、区域降水与汇水湿润度、陡崖坡度上限与松散沉积物土层厚度输出 `[0, 1]` 连续植被肥力遮罩，并将 `biome: {mean_fertility, vegetated_pct, barren_pct}` 透传至 `wasm_api::generate_and_eval_json`；解析单测严格验证“低中海拔缓坡湿润冲积区 > 高海拔严寒区 / 陡峭绝壁 / 水下零肥力”与干湿气候敏感性。
- **双向无损 JSON 管线中间表示（[`src/dsl.rs`](./src/dsl.rs), [`src/lib.rs`](./src/lib.rs), [`src/main.rs`](./src/main.rs), [`src/wasm_api.rs`](./src/wasm_api.rs)）**：
  - 公开 `pipeline_to_ir_json(source: &str) -> Result<String, StrathError>` 与 `ir_json_to_pipeline(json: &str) -> Result<String, StrathError>`：零新增外部依赖、零 `HashMap` 引入，采用纯手写 RFC 8259 字节游标支持 UTF-16 代理对与字符串/数值/布尔参数解析、严格畸形 JSON 零 Panic 拒斥；
  - 新增 CLI `strath ir <input.strath|input.json> [--to-json | --to-dsl] [--out <file>]`（默认按 `.json`/`.strath` 扩展名自动识别方向）与 `wasm_api::strath_dsl_to_ir_json` / `strath_ir_to_dsl_json`；
  - 严格验证全部 4 大内置预设与复杂多步遮罩管线经 `DSL → IR JSON → DSL` 往返后地形高度场与原 DSL **位级完全一致（`max_abs_diff == 0.0`）**。
- **Rust 1.101 Clippy 全仓清理 & `__DATA_CONST` 分页守卫 & 封版门禁核验**：
  - 同步清零 `tests/integration.rs`、`src/io/dem.rs`、`src/level.rs`、`src/field.rs`、`src/hydrology.rs`、`src/gpu.rs` 与 `src/mask.rs` 中全部 `clippy::needless_range_loop` 隐患并压缩 `__DATA_CONST` 至 `49,048 B <= 49,152 B`（稳定守住 3 个 Mach-O 分页！）。
  - `#![forbid(unsafe_code)]`：`0` `unsafe`、`0` 生产 `.unwrap()/.expect()`。
  - `wasm32-unknown-unknown` 检查 + 双模式严格 Clippy (`-D clippy::needless_range_loop -D clippy::manual_slice_fill -D warnings`)：**0 警告**。
  - `RUSTFLAGS="-D warnings" cargo test`（`full` Metal GPU & `lite` CPU 双模式）：**246/246**（200 单元测试 + 46 集成测试）全绿！
  - 双档 `release-lite` 体积：`lite` = **881.2 KiB (`902,304 B`, `<= 895 KiB`)**、`full` = **2.32 MiB (`2,437,584 B`, `<= 2.40 MiB`)**。
