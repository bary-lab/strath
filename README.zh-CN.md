# `strath` — AI 原生纯 Rust GPU 水力侵蚀地形与开放世界生成器

[English](./README.md) | [简体中文](./README.zh-CN.md)

**`strath`**（*苏格兰盖尔语 / 地质学术语：被河流与冰川深切基岩形成的宽阔岩阶河谷*）是一款**仅 2.32 MiB 单文件、全平台原生、100% 安全 Rust (`#![forbid(unsafe_code)]`)、零运行时依赖的 GPU 物理侵蚀地形引擎**，正面替代数 GB 体积的 SideFX Houdini HeightFields、仅限 Windows 且收费的 QuadSpinner Gaea 2、World Machine 与 World Creator。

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

| 维度 | SideFX Houdini HeightFields | QuadSpinner Gaea 2 | World Machine | **`strath` (`v3.5.34` — 100 DSL 算子里程碑！)** |
| :--- | :--- | :--- | :--- | :--- |
| **安装体量** | 3–5 GB+ | ~10 GB | 数百 MB | **`881.2 KiB` (`lite` 纯 CPU) / `2.32 MiB` (`full` GPU)** |
| **跨平台支持** | Win / macOS / Linux | **仅限 Windows** | Win 主力 | **全平台单文件：macOS Metal · Linux Vulkan · Win DX12/Vulkan + 浏览器 `wasm32-unknown-unknown` (`wasm_api`)** |
| **授权定价** | 订阅制（\$269–\$4,495/年） | 免费限 1K / \$99–\$299 | 免费限 1K / \$119–\$1,999 | **MIT / Apache-2.0 开源免费，无分辨率锁、无核数锁** |
| **GPU 侵蚀与真 3D 体积** | OpenCL / VDB（重型） | 仅 2.5D 高度场 | 仅 2.5D 高度场 | **100% GPU 6 核融合 `GpuSession` + 100 DSL 算子殿堂：Whittaker/Holdridge 生态肥力遮罩 (`mask_biome_index` #100) / 潮汐漏斗河口与滩涂 (`estuary` #99) / 狭缝峡谷深切 (`canyon_slot` #98) / 地形气候雪线积雪遮罩 (`mask_snowline`) / 高山岩屑倒石堆 (`scree`) / 内流盐沼与多边形盐脊 (`salt_flat`) / 冰川终碛侧碛弧垄 (`moraine`) / 热带珊瑚环礁 (`atoll`) / 高山冰斗 (`cirque`) / 二阶海森分水岭山脊 (`mask_ridges`) / 越野通行性 (`mask_traversability`) / 辫状砾石河 (`braided_river`) / 山峰突起度 (`mask_prominence`) / 冰川深切峡湾 (`fjord_carve`) / 山前冲积扇 (`alluvial_fan`) / 垂直山地生态带谱 (`mask_alpine_zones`) / 等高线梯田 (`contour_terraces`) / 罗盘坡向扇区 (`mask_aspect`) / 倾滑走滑断层崖 (`fault_scarp`) / Sappington $O(N)$ VRM (`mask_vrm`) / 黏性玄武岩熔岩流 (`lava_flow`) / Moore 河流侵蚀功率 (`mask_spi`) / 雅丹恶地 (`badlands`) / 瑞士 SLF 雪崩 (`mask_avalanche`) / 河口三角洲 (`river_delta`) / GIS 多准则选址 (`mask_suitability`) / 多方位山影 (`mask_hillshade`) / $O(N)$ 欧氏距河 (`mask_distance_to_stream`) / 多塔联合视域 (`mask_viewshed_multi`) / 复杂撞击坑 (`impact_crater`) / Zevenbergen-Thorne 微分曲率 (`mask_curvature_zt`) / 盖岩台地 (`mesa_strata`) / Yokoyama 开阔度 (`mask_openness`) / Zakšek 天空开阔度 (`mask_svf`) / 冰川 U 形谷 (`glacial_carve`) / 风成沙丘 (`sand_dunes`) / USDA/FAO RUSLE (`mask_soil_erosion`) / 曲流河 (`river_meander`) / 海岸崖与沙滩 (`coastal_erosion`) / 复式火山 (`stratovolcano`) / 喀斯特天坑 (`karst_dissolve`) / 瀑布深潭/流域分割 (`mask_watershed`) / 雪崩风雪 (`mask_snow_drift`) / 3D 通视域 (`mask_viewshed`) / 滑坡风险 (`mask_landslide`) / 林火风险 (`mask_wildfire`) / 10 类 Geomorphon (`mask_landform`) / 洪水仿真 (`mask_flood`) / TWI (`mask_twi`) / Winstral $Sx$ 风暴露 (`mask_wind_exposure`) / $O(N)$ 积分图 TPI & TRI (`mask_tpi`) + 真 3D 体积 SDF 悬崖倒挂、石拱与山洞** |
| **太阳辐射生态、GIS 与关卡寻路** | 重型 DCC 管线 | PNG16 / RAW / EXR / Mesh | 分块需高阶付费版 | **通信/无人机第一菲涅耳区视距链路分析仪 (`strath los`，ITU-R 60% 净空 & $k=4/3$ 地球曲率) + 比特级 1px 共享边无缝世界瓦片分块 (`--tiles NxN` → `tiles/tile_{x}_{y}.r16` + `tiles_manifest.json`) + 晴空地平线自阴影日辐射量积分 (`mask_insolation`, $\text{kWh/m}^2/\text{day}$) + 工程级纵断面剖面提取 (`strath profile` JSON/CSV/SVG) + PCG 蓝噪声泊松散布 (`scatter_points` → `scatter.geojson`) + 土木挖填平衡场平 (`grade_pad`) & 梯形走廊开挖填筑 (`carve_corridor`) + Strahler 高程积分 (`eval`) + 严格单位分解 RGBA Splatmap (`--splatmap`, `R+G+B+A==255`) + A* 盘山公路寻路 (`auto_road` → `roads.geojson`) + 命名遮罩图 + GeoJSON 雕刻 & 等高线 + 双向无损 GeoTIFF `.tif` (`import_geotiff`，`Float32`/`UInt16` `II`/`MM` 含 `sync_scale` 与 `GDAL_NODATA` 修复) / ESRI `.asc` (`import_asc`) / `.r16` (`import_r16`) / PNG16 (`import_png`) / `.raw` + 内嵌 PBR `.glb`、OpenUSD `#usda 1.0` (`--usda`)、量化 Web 瓦片 JSON & `LOD0`–`LOD3`** |
| **AI 原生与工程安全** | 依赖外部桥接开启数 GB 软件 | 无 | 无 | **`< 250` tokens 管道式 DSL（**100 算子里程碑** · **246/246** 双模式全绿）+ 双向无损 JSON 管线 IR `strath ir <in> [--to-json\|--to-dsl] [--out <f>]` & `wasm_api::strath_dsl_to_ir_json` / `strath_ir_to_dsl_json` + 规范化格式化器 `strath fmt` / 逐算子剖析 `strath bench` / 多随机种子批生成 `--variants N` / 零模拟 `strath inspect` / 土方 `strath diff` / 纵断面 `strath profile` / 菲涅耳 `strath los` / `wasm_api` + `#![forbid(unsafe_code)]`（`0` unsafe、`0` 生产 unwrap）+ Slim 5 MCP Server** |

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
4. **真 3D 体积悬崖/石拱/洞穴、物理时辰大气双层体积云与零 Panic CLI (`src/volumetric.rs` / `src/render.rs` / `src/main.rs`)**
   - **突破 2.5D 高度场天花板 (`overhang_cliff` / `carve_arch` / `carve_cave`)**：3D 体积 SDF 结合 Kuhn 6-四面体 Marching Tetrahedra 提取 100% 闭合流形水密真 3D `.glb`/`.obj` 网格，单 `(x,z)` 竖柱具备 4+ 次真实表面交点。
   - **物理时辰大气与双层体积云 (`--lighting golden_hour|noon|alpenglow|overcast`、`--sun-az`/`--sun-el`/`--fog`/`--clouds`)**：Rayleigh/Mie 霞光散射、低层积云+高层卷云双层程序化体积云与太阳银边前向散射、海拔感知谷雾。
   - **真实 GIS GeoJSON 矢量河网/道路/台地雕刻 (`src/io/geojson.rs`)**：零新依赖解析 `FeatureCollection` / `LineString` / `MultiLineString` / `Polygon`，自动识别归一化 UV / 米制坐标 / 经纬度外包框并执行河道下切+河岸斜坡+水深填充或道路/多边形台地整平。
   - **内嵌贴图影院级 PBR `.glb` 直出 (`--textured-glb` / `--export-all`)**：直接将 Albedo PNG、切线空间法线 PNG 与 ORM（AO/粗糙度/金属度）PNG 打包进严格 4 字节对齐的 glTF 2.0 二进制块（含 `TEXCOORD_0` 与 Gram-Schmidt `TANGENT`），开箱即拖入 Blender / UE5 / Three.js 渲染。
   - **正式跨入 100 DSL 算子殿堂：狭缝峡谷深切 (`canyon_slot` #98)、潮汐漏斗河口 (`estuary` #99)、Whittaker/Holdridge 生态肥力遮罩 (`mask_biome_index` #100) & 双向无损 JSON 管线 IR (`strath ir` / `pipeline_to_ir_json` / `ir_json_to_pipeline`，246/246 双模式全绿！)**：`canyon_slot` 在高原台面深切带沉积岩阶梯侧壁的蜿蜒窄壁狭缝峡谷（周边高原面严格零扰动）；`estuary` 按 Savenije 指数张角雕琢向海展宽的潮汐漏斗河口与平缓潮间带淤泥滩涂；`mask_biome_index` 作为第 100 号收官算子融合海拔直减温度、水文湿润度、崖坡上限与沉积土层输出 `[0, 1]` 连续植被肥力遮罩并透传 `biome: {mean_fertility, vegetated_pct, barren_pct}` 至 `wasm_api`；同步推出零 `HashMap` 纯手写双向无损 JSON 管线 IR（`strath ir <in> [--to-json|--to-dsl] [--out <file>]` 及 `wasm_api::strath_dsl_to_ir_json`/`strath_ir_to_dsl_json`），全部 4 大预设与复杂多步管线经 `DSL → IR JSON → DSL` 往返后地形高度场**位级完全一致（`max_diff == 0.0`）**。
   - **冰川终碛/侧碛弧垄 (`moraine`)、内流盐沼/干盐湖 (`salt_flat`)、高山岩屑倒石堆 (`scree`)、地形气候雪线积雪遮罩 (`mask_snowline`) & 规范化 DSL 格式化器 (`strath fmt` / `format_pipeline_dsl`，97 算子 · 234/234 全绿！)**：`moraine` 沿冰川谷出口与高程带堆积非对称弧形终碛与侧碛垄；`salt_flat` 平坦化低于阈值的内流干盐盆地并可选生成 Voronoi 多边形盐结晶脊；`scree` 在 `slope > cliff_deg` 陡崖脚下按物理休止角堆积重力崩塌岩屑裙边（平地零扰动）；`mask_snowline` 融合海拔直减率、南北半球坡向热量偏移与陡崖雪崩剥蚀输出连续 `[0, 1]` 积雪遮罩并透传至 `wasm_api`；同步推出幂等、保留 `#` 注释且规范化 CRLF→LF 的流水线格式化器 `format_pipeline_dsl`、CLI `strath fmt <input.strath> [--check|--write]` 与 `wasm_api::strath_format_dsl_json`。
   - **0D 持久同调山峰突起度 (`mask_prominence`)、多股辫状砾石河床 (`braided_river`) & 越野车辆/火星车物理通行性 (`mask_traversability`，正式达成 90 DSL 算子里程碑 · 216/216 全绿！)**：`mask_prominence` 采用高程降序 Elder-Rule 并查集精确求解每座山峰的关键鞍部（Key Col）与真实地理突起度（双峰地形次峰 `750 - 500 = 250.0 m` 误差 `< 1.0 m`）并输出 Top-K 山峰与显著度遮罩；`braided_river` 在宽谷砾石滩内交织刻蚀多股分合游荡浅水道（写入 `river_depth`）与纺锤状砾石心滩（写入 `sediment`）；`mask_traversability` 融合坡度上限、Sappington VRM 乱石粗糙度惩罚、涉水深阻断与泥泞阻力生成 `[0, 1]` 车辆/火星车全域通行性地图并将 `traversable_pct`/`mean_mobility`/`blocked_water_pct`/`blocked_slope_pct` 透传至 `wasm_api`。
   - **山地垂直生态带谱 (`mask_alpine_zones`)、山前冲积扇 (`alluvial_fan`) & 冰川深切峡湾 (`fjord_carve`)**：`mask_alpine_zones` 划定 `lowland`/`montane`/`subalpine`/`alpine`/`nival` 五级山地垂直自然带并引入南北半球感知的阳坡/阴坡热量偏移 `±aspect_shift`（北半球向阳南坡林线较北坡抬升精确 `2 * aspect_shift`，五带占比严格求和 `100.0%` 并透传至 `wasm_api`）；`alluvial_fan` 沿山前扇区沉积指数凹形松散冲积层 `sediment` 并刻蚀放射状辫状浅槽；`fjord_carve` 刻蚀低于海平面的宽底 U 形冰川峡湾与近直立花岗岩绝壁及内陆冰斗源壁；同步消除 `mesh.rs`/`volumetric.rs`/`geojson.rs` 边表/线段表 `HashMap` 泛型膨胀并合并 `encode_terrain_usda` 65 处冗余 `writeln!`，将新增 3 大算子后的 `lite` 稳守 **`864.9 KiB`**、`full` 仅增 `+16 B`。
   - **罗盘方位坡向扇区 (`mask_aspect`)、等高线稻田/露天矿梯田 (`contour_terraces`) & 全预设边界回归套件**：`mask_aspect` 严格遵循地理罗盘约定（`0°=N, 90°=E, 180°=S, 270°=W`）对坡度 `< min_slope` 平地归零输出并按平滑余弦衰减筛选目标方位扇区，同步计算四向/平地与八方位玫瑰分布透传至 `wasm_api`（四正方向与平地精度 `< 1e-4`）；`contour_terraces` 按精确 `step` 步距雕刻龙脊/巴厘岛等高线平阶梯田与外缘田埂 `berm`（严格限定于 `min_slope..max_slope` 坡度带以保护平地与绝壁，支持 `mask=<name>`）；同步补齐 4 大预设目录与 CLI 零 Panic 边界回归套件，双模式测试正式跨过 **200+ 里程碑（201/201 全绿）**。
   - **Sappington (2007) $O(N)$ 3D 法线矢量崎岖度 (`mask_vrm`) & 正/逆/走滑断层崖地貌 (`fault_scarp`)**：`mask_vrm` 基于 3 通道 `f64` 2D 积分图在 $O(1)$/像元计算 $\text{VRM} = 1 - \|\sum\hat{\mathbf{n}}_i\|/N \in [0, 1]$，彻底解耦坡度与地形破碎度（任意 `35°`/`45°` 光滑斜坡严格为 `0.0000` 误差 `< 1e-5`、与暴力法一致 `< 1e-5`，透传 `mean_vrm`/`max_vrm`/`rugged_pct` 至 `wasm_api`）；`fault_scarp` 同时支持盆岭式倾滑断层崖 `throw`（精确步阶高差误差 `< 0.1 m`）与圣安德烈亚斯/Wallace Creek 式横向走滑错断 `strike_slip`（双线性平流精确错位 `120.0 m`），支持 `mask=<name>` 局部调制。
   - **Moore (1991) 河流侵蚀功率指数 (`mask_spi`) & 顺地形黏性熔岩流冷却舌 (`lava_flow`)**：`mask_spi` 与 `mask_twi` 严格对偶，复用 Priority-Flood + Freeman/Quinn MFD 上游单位等高线汇水面积 $a$ 计算 $SPI = a \cdot \tan\beta$（均匀斜坡解析误差 `< 1.0%`，透传 `mean_spi`/`p95_spi`/`high_incision_pct` 至 `wasm_api`）；`lava_flow` 采用严格质量守恒的 Hulme (1974) 宾汉塑性流变元胞路由，从喷口沿真实地形严格顺坡下泄（零逆坡爬升，体积守恒误差 `< 0.5%`）、遇横向河谷自然汇聚填谷、随流距与时间冷却凝固抬升坚硬玄武岩基岩与 `hardness` 并可选输出 `out=lava_mask`。
   - **瑞士 SLF 高山雪崩起始与能量线冲出区评估 (`mask_avalanche`)、干旱雅丹/丹霞密集冲沟 (`badlands`) & `-Wl,-map` Mach-O 专项无损瘦身**：`mask_avalanche` 实现 Maggioni & Gruber (2003) / SLF 高山雪崩起始区（PRA，高程高于 `snowline` 且坡度处于 `28°..55°`、`38°` 达峰值，平地 `<28°` 与垂直陡崖 `>60°` 严格为 `0`）与 Heim $\alpha$ 能量角冲出区（沿最陡下降路径自高向低延伸至谷底并按 `alpha_deg` 精确停止），透传 `release_pct`/`runout_pct`/`high_hazard_pct` 至 `wasm_api`；`badlands` 沿中等坡面雕刻高密度锋利刀脊与分枝冲沟（严格受 `depth` 上限约束，支持 `mask=<name>`）；同步通过 `-Wl,-map` 符号剖析消除全库 `core::slice::sort` 泛型膨胀（替换为零 `unsafe` 紧凑堆排）并移除孤立 `BTreeMap` / `HashMap<usize>`，在新增两大复杂算子的同时将 `lite` 从 `881.4 KiB` 直压至 **`832.5 KiB`（`-48.9 KiB`）**、`full` 从 `2.32 MiB` 压至 **`2.28 MiB`（`-48.8 KiB`）**。
   - **GIS 多准则加权选址评价 (`mask_suitability`) & 分汊河口三角洲地貌 (`river_delta`)**：`mask_suitability` 支持对任意物理遮罩组合正负加权线性综合评价（`weights="insol:0.6,twi:-0.4"`）、硬约束排除超坡（`max_slope`）与洪水/滑坡灾害区（`exclude`），并通过 NMS 自动提取间距严格 `>= min_sep` 的 Top-K 最优候选选址 `(x_m, y_m, elev_m, score)` 透传至 `wasm_api`；`river_delta` 从入海口沿扇形张角沉积平缓三角洲淤积洲滩并递归分汊刻蚀多级曲折入海汊道与天然岸堤。
   - **$O(N)$ 精确欧氏距河缓冲带 (`mask_distance_to_stream`) & USGS/瑞士多方位制图山体阴影 (`mask_hillshade`)**：`mask_distance_to_stream` 采用纯 Rust Felzenszwalb-Huttenlocher $O(N)$ 可分离抛物线精确 2D 欧氏距离变换，自动按汇水阈值/水位提取河道与水体种子并计算物理距河距离（米）与河岸缓冲带遮罩（笔直河道解析垂直距离误差 `< 1e-4 m`，透传 `mean_dist_m`/`riparian_pct`/`stream_cells` 至 `wasm_api`）；`mask_hillshade` 实现 Mark (1992) / USGS 四方位加权多向山影（`225°, 270°, 315°, 360°` 正交权重）与经典 Horn 单方位山影，水平平面精确输出 $\sin(\text{altitude})$（`< 1e-4`）且对平行主光束走向的 NW–SE 山脊仍保持清晰明暗对比。
   - **多站点联合 3D 视域与重叠度分析 (`mask_viewshed_multi`) & 原生 Baseline GeoTIFF 无损导入闭环 (`import_geotiff`)**：`mask_viewshed_multi` 支持同时布设多达 64 座瞭望塔/5G 基站/雷达坐标（`points=[[0.2,0.2],[0.8,0.8],...]`），输出 `union` 联合覆盖与盲区遮罩或 `count` 冗余重叠热图，并将 `observers`/`coverage_pct`/`blind_spot_pct`/`overlap_pct` 透传至 `wasm_api`；`import_geotiff` 原生支持 Little-Endian (`II`) / Big-Endian (`MM`) 的 `Float32`/`Float64`/`UInt16`/`Int16`/`UInt8` GeoTIFF，自动解析 `ModelPixelScaleTag (33550)`（`sync_scale=true` 还原物理尺度）并修复 `GDAL_NODATA (42113)` 空洞（与 `write_geotiff` 往返误差 `< 1e-4 m`）。
   - **Zevenbergen & Thorne (1987) 解析二阶微分曲率 (`mask_curvature_zt` / `mask_curvature kind=...`) & 复杂行星撞击坑 (`impact_crater`)**：`mask_curvature_zt` 基于 3×3 局地二次曲面拟合精确计算 `profile`（沿坡加速侵蚀曲率）、`plan`（等高线汇流曲率）、`mean`（平均曲率 $H$）与 `gaussian`（高斯曲率 $K = \kappa_1 \kappa_2$），抛物面 $z = a(x^2+y^2)$ 匹配解析解 $2a$/$4a^2$（误差 `< 1%`）、圆柱槽谷高斯曲率严格为 `0` 且透传 `mean_curv`/`std_curv`/`convex_pct`/`concave_pct` 至 `wasm_api`；`impact_crater` 精确刻画抛物线挖掘坑底、复杂撞击坑中央反弹隆起峰（`central_peak > 0`）与内壁阶地、陡峭隆起坑缘及 $u^{-3}$ 放射状溅射毯，支持 `mask=<name>` 局部调制。
   - **Yokoyama (2002) 正/负地形开阔度 (`mask_openness`) & 差异风化盖岩台地/单面山地层 (`mesa_strata`)**：`mask_openness` 沿 8/16 方位精确计算平均天顶角（正开阔度 $\Phi_L$）与平均天底角（负开阔度 $\Psi_L$），平地精确 `90.0°`（`< 1e-3`）、山脊 $\Phi_L > 90^\circ > \Psi_L$、河谷 $\Psi_L > 90^\circ > \Phi_L$；`mesa_strata` 刻画硬质砂岩盖层陡崖与软质页岩平坦台阶交替双峰坡度地貌，支持 `dip_x`/`dip_y` 倾斜单面山 Cuesta 与 `mask=<name>` 局部调制。
   - **Zakšek (2011) 精确天空开阔度系数 (`mask_svf`)、逐算子性能剖析 (`strath bench <file.strath>`) & `-32.4 KiB` 无损二进制瘦身**：`mask_svf` 基于 $\text{SVF} = 1 - \frac{1}{N}\sum\sin(\max(0,\gamma_i))$ 实现无方向阴影偏置的 LiDAR 级漫射天空开阔度遮罩（平地精确 `1.000`、天坑底 `< 0.50`、山脊顶 `> 0.90`）；`strath bench <file.strath> --json` 逐节点输出耗时 `ms`、占比 `%` 与 `MPix/s` 吞吐量；通过对 `parallel.rs` 行并行调度去闭包单态化与 `dsl.rs`/`mcp.rs` 公共助手合并，双档体积同时直降 `-32.4 KiB`。
   - **冰川 U 形槽谷与冰碛垄雕刻 (`glacial_carve`) & 无线通信/无人机第一菲涅耳区视距链路分析仪 (`strath los` / `analyze_los_link`)**：`glacial_carve` 基于雪线以上冰川汇流沿纵坡正交切面将尖锐 V 形谷拓宽刻蚀为抛物线 U 形冰川槽谷（严格受 `depth` 上限约束）并在冰缘与末端沉积侧碛/终碛垄；`strath los` 精确计算第一菲涅耳区半径 $F_1(d_1,d_2)$、$k=4/3$ 地球曲率折射凸起、ITU-R `>= 60%` 净空判定与最严重遮挡点坐标（10 km 2.4 GHz 跨中 $F_1$ 精度 `< 0.1%`）。
   - **USDA/FAO RUSLE 水土流失方程 (`mask_soil_erosion`) & 非对称风成新月/横向沙丘 (`sand_dunes`)**：`mask_soil_erosion` 复用高精度 MFD 上游汇水面积计算 Moore & Burch (1986) 坡长坡度因子 $LS$ 与年土壤流失量 $A = R K LS C P$（$\text{t}\cdot\text{ha}^{-1}\cdot\text{yr}^{-1}$），透传 `mean_loss_t_ha_yr`/`max_loss_t_ha_yr`/`severe_erosion_pct` 至 `wasm_api`；`sand_dunes` 沿主导风向生成平缓迎风坡（stoss）与陡峭背风滑落面（slip face，`> 1.8×` 迎风坡度）、新月形侧翼弯曲并支持 `mask=<name>` 局部调制。
   - **大世界无缝 1px 共享边瓦片分块 (`--tiles NxN` / `export_world_tiles`) & 曲流河道与冲积平原 (`river_meander`)**：`src/io/tiles.rs` 面向 UE5 World Partition / Unity Terrain Streaming / Godot Terrain3D，将任意分辨率地形严格切分为 `(res/N + 1) × (res/N + 1)` 瓦片并写出 `tiles/tile_{x}_{y}.r16` + 统一全局归一化标尺 `tiles/tiles_manifest.json`（相邻瓦片共享边 0-bit 零裂缝）；`river_meander` 生成正弦曲流主河道（外弯陡峭凹岸侵蚀 + 内弯缓坡凸岸点坝沉积）与平坦河漫滩台地。
   - **物理海岸波浪海蚀崖/沙滩沉积 (`coastal_erosion`)、OpenUSD `#usda 1.0` 直出 (`--usda`) & 工程级纵断面剖面提取 (`strath profile`)**：`coastal_erosion` 通过海岸带距离场区分陡岸岬角与缓坡海湾，陡岸侧下切海蚀平台并加陡海蚀崖壁，缓坡区按 Bruun/Dean 平衡剖面沉积平滑砂质海滩与潮间浅滩；新增独立 `--usda` 与无文件 I/O `encode_terrain_usda` / `wasm_api::export_terrain_usda_str` 直出标准 `#usda 1.0` (`metersPerUnit = 1.0`, `upAxis = "Y"`, `UsdPreviewSurface`)；新增 `extract_profile` 与 `strath profile --format json|csv|svg` 精确提取 3D 地表路径长度、累计爬升/下降、最大纵坡 (%) 及零依赖矢量 SVG 纵断面高程图。
   - **复式层状火山/破火山口 (`stratovolcano` / 增强 `volcano`) & Rothermel 林火蔓延风险指数 (`mask_wildfire`)**：`stratovolcano` 精确刻画富士/圣海伦斯级上陡下缓指数凹坡侧翼、中央环形破火山口塌陷坑（联用 `mask_flood mode=lake` 一键蓄水成火山口湖）、可选定向侧翼崩塌泄流缺口 (`breach_angle`) 与放射状火山灰冲沟 (`gullies`)；`mask_wildfire` 基于 Rothermel (1972) 坡度预热项（$\phi_s \propto \tan^2\beta$）、顺风上坡耦合项（$\phi_w \propto U^{1.5}\max(0,\cos\Delta\theta)$）与燃料干燥度输出 `[0, 1]` 林火风险遮罩及 `mean_hazard`/`high_risk_pct`/`extreme_risk_pct` 统计。
   - **喀斯特溶蚀天坑/裂隙 (`karst_dissolve`) & 开放世界 PCG 蓝噪声 Poisson-Disk 实例散布 (`scatter_points` → `scatter.geojson`)**：`karst_dissolve` 结合汇水与缓坡台地偏置选址生成陡壁平底漏斗状天坑（Doline/Cenote）与定向石灰岩节理溶沟（严格受 `depth` 上限约束）；`scatter_points` 对标 Unreal PCG / Houdini Scatter，实现 Bridson $O(N)$ 蓝噪声泊松盘采样并按任意命名遮罩阈值与坡度上限过滤，精确采样 3D 坐标/单位法线/坡度/缩放/偏航角并直出标准 `scatter.geojson`（100% 零重叠）。
   - **$O(N)$ 积分图多尺度 TPI/TRI (`mask_tpi`) & 矢量走廊梯形开挖/填筑 (`carve_corridor`)**：`mask_tpi` 基于高精度 `f64` 2D Summed-Area Table 积分图常数时间计算任意半径（含环形窗口）Weiss (2001) 地形位置指数与 Riley (1999) 崎岖度指数（`mean_tri`/`tpi_std`/`ridge_pct`/`valley_pct`）；`carve_corridor` 支持内联折线点列或 GeoJSON `LineString` 沿标准梯形横断面精确执行 `carve` 河道运河开挖、`raise` 堤坝填筑与 `flatten` 顺坡整平，精确记录 `cut_m3`/`fill_m3`/`length_m`（与解析梯形体误差 `< 2.5%`）。
   - **土木场地平整与零净土方平衡放坡 (`grade_pad`) & Winstral (2002) 上风向地形风暴露指数 (`mask_wind_exposure`)**：`grade_pad` 支持圆形与可旋转矩形台地、规范 `1:cut_slope` 挖方边坡与 `1:fill_slope` 填方边坡（平滑放坡收口）以及 `elev=balanced` 自动二分求解零净土方高程（`|cut-fill|/(cut+fill) < 2%`），精确回传 `cut_m3`/`fill_m3`/`net_m3` 至 `wasm_api`；`mask_wind_exposure` 沿气象来风方位角及上风扇区计算 Winstral $Sx$ 仰角，输出 `[0, 1]` 迎风暴露/背风遮蔽遮罩与 `mean_sx_deg`/`exposed_pct`/`sheltered_pct` 统计。
   - **晴空地平线自阴影日辐射量积分 (`mask_insolation`, $\text{kWh/m}^2/\text{day}$) & 游戏引擎 16-bit `.r16`/PNG 导入闭环 (`import_r16` / `import_png`)**：升级 `mask_insolation` 为支持纬度、夏至/春秋分/冬至赤纬与日出至日落 `samples=13` 太阳轨迹的晴空辐射积分器（精确光线步进地平线自阴影遮挡 + 散射天空视野分量，输出 `mean_kwh`/`max_kwh`/`shadowed_pct` 并透传至 `wasm_api`）；新增游戏引擎原生 `import_r16`（支持 `endian=le|be`、自动平方尺寸/显式宽高、`min_h`/`max_h` 物理映射）与 `import_png`（8/16-bit 灰度 PNG），1000 m 起伏往返精度 `< 0.05 m`、零 Panic。
   - **Beven & Kirkby (1979) 地形湿度指数 (`mask_twi`) & 游戏引擎严格单位分解 RGBA Splatmap (`--splatmap` / `export_splatmap`)**：基于 Priority-Flood 与 Freeman/Quinn MFD 多流向精确计算 $TWI = \ln(a / \max(\tan\beta, \epsilon))$（含 `mean_twi`、`p95_twi` 与 `wetland_area_pct` 统计）；同步新增最大余数整数归一化 4 通道 RGBA Splatmap 导出器，保证 100% 像素精确满足 `R + G + B + A == 255`（零黑缝，支持自定义 4 命名遮罩 `--splatmap r,g,b,a` 与 `--splatmap-sharpness` 过渡锐化，直连 Unreal / Unity / Godot 地形材质）。
   - **洪水淹没与 Barnes Priority-Flood 蓄水仿真 (`mask_flood` / `flood_sim` → `flood_zones.geojson`) & 真实世界 ESRI `.asc` 导入闭环 (`import_asc` / `load_dem`)**：支持 `surge` 边界连通风暴潮淹没（严格受连续海堤阻隔，缺口处准确进水）与 `lake` Barnes (2014) Priority-Flood $O(N \log N)$ 天然盆地溢流蓄水填充（精确计算蓄水体积 $\text{m}^3$、淹没面积占比与最大水深并导出 Marching Squares `flood_zones.geojson`）；新增原生 `import_asc`（含 `xll`/`yll` 校验、`NODATA_value` 空洞安全插值修复与 `cellsize` 尺度同步）让真实 USGS/SRTM/LiDAR 地形无损闭环接入全部水力侵蚀、地貌分类与寻路算子。
   - **Jasiewicz & Stepinski (2013) 10 类 Geomorphon 地貌分类器 (`classify_geomorphons` / `mask_landform`) 与 Strahler 高程积分 (`eval`)**：采用计算地貌学黄金标准（GRASS GIS `r.geomorphon`），沿 8 方位计算天顶/天底三元视线模式，精准划分 `flat` / `peak` / `ridge` / `shoulder` / `spur` / `slope` / `hollow` / `footslope` / `valley` / `pit` 10 类微地貌（支持单类与组合类遮罩选址）；`EvalReport` 与 `wasm_api::generate_and_eval_json` 同步输出精确 Strahler 高程积分 $HI$、地质演进阶段（`youthful` / `mature` / `old`）与 11 点累计高程曲线。
   - **岩土无限边坡滑坡风险求解器 (`compute_landslide_risk` / `mask_landslide`) 与浏览器量化地形瓦片 JSON (`export_web_tile_json`)**：内置经典岩土力学安全系数模型 $FoS = \frac{c}{\gamma_s z \sin\theta \cos\theta} + \frac{\tan\phi}{\tan\theta}(1 - m\frac{\gamma_w}{\gamma_s})$，结合松散沉积厚、局部坡角、土壤黏聚力/内摩擦角与汇流孔隙水压比生成归一化 `[0..1]` 失稳风险遮罩并统计高危面积 ($\text{km}^2$ / %)；同步新增 `strath_web_tile_v1` 紧凑 `u16` 量化网格 JSON（含 `wasm_api::export_web_tile_json_str`）供 `bary-web` / Three.js / Cesium 零解析开销直载。
   - **3D 地形通视域/视距求解器 (`compute_viewshed` / `mask_viewshed`) 与多种子世界批生成 (`--variants N`)**：支持从观测点高塔（`terrain_h + height`）精确计算 3D 视线通视遮罩与可见面积 ($\text{km}^2$ / %)，用于开放世界地标/瞭望塔视线设计与通信基站覆盖分析；`strath build --variants N` 一键输出 `variant_0..N/` 与 `batch_manifest.json` 跨种子指标对比。
   - **浏览器 WASM 零文件 I/O 内存 API (`src/wasm_api.rs`) 与物理雪崩风雪重分布 (`mask_snow_drift`)**：提供 `generate_and_eval_json` / `inspect_dsl_json` / `diff_dsl_json` / `render_aerial_png_bytes` / `export_textured_glb_bytes` 供浏览器端直接调用；新增严格质量守恒（`< 1e-4`）重力雪崩与顺风积雪槽重分布算子 `mask_snow_drift`。
   - **水文流域分割 (`compute_watersheds` / `mask_watershed` / `watersheds.json`) 与零模拟管线诊断 (`strath inspect`)**：基于 Priority-Flood + D8 路径压缩按终点汇水口精确划分 Top-K 集水流域（支持 `mask_watershed top=8 out=basins` 与流域面积 $\text{km}^2$ 统计）；`strath inspect` 毫秒级静态诊断分辨率、GPU 融合批次数、遮罩依赖与预估 RAM/VRAM 占用。
   - **浏览器 `wasm32-unknown-unknown` 库原生兼容 & 工程土方量对比 (`strath diff`)**：零警告编译至 `wasm32-unknown-unknown`（自动单线程回退）；新增 `compute_terrain_diff` 与 `strath diff <before.strath> <after.strath>`，精确计算挖方量 / 填方量 / 净土方平衡 ($\text{m}^3$)、RMSE 高程变化、坡度与可通行性变化、评分差值及红蓝发散差异热力图 PNG（`--out-png`）。
   - **最小代价 A* 盘山公路寻路与路网导出 (`auto_road` / `--export-roads` → `roads.geojson`)**：24 方向含浅角等高线移动的 A* 寻路器在陡峭山脊自动生成逼真高山盘山之字回头弯（严格控制 `max_grade`）、自动绕避深湖/海洋并自动执行 `flatten_spline` 挖填方整平。
   - **对称无损 ESRI ASCII Grid (`.asc`) 导出 (`write_esri_asc` / `--export-asc`)**：与 `import_dem` 的 `.asc` 读取形成双向闭环（`< 1e-3 m` 精度往返）。
   - **纯 Rust Marching Squares 地形等高线导出 (`--contours <m>` / `contours.geojson`)**：零依赖提取连通等高线折线（每 5 档自动标注计曲线 `is_index: true`），直出标准 GeoJSON `FeatureCollection` 供 QGIS / Mapbox / Cesium / 飞行模拟地图使用。
   - **瀑布跌水深潭与山谷冲积扇地貌 (`src/hydrology.rs` / `plunge_pools`)**：在陡崖瀑布底部自动冲蚀圆形深潭并加深 `river_depth`，在陡坡河道（`>18°`）冲入平坦谷底（`<5°`）的谷口自动沉积平滑扇形冲积砂砾扇。
   - **物理多方位角太阳辐射与天空视野因子生态 (`compute_insolation` / `mask_insolation`)**：依据地理纬度模拟晨-午-暮太阳弧与地形自阴影及 8 方位半球 Sky-View Factor，北坡背阴面自然保留更深高山积雪与繁茂苔藓针叶林，南坡向阳面裸露岩壁碎石；支持 `mask_insolation lat=45 out=sun_mask` 算子。
   - **真 3D 体积 SDF 球追踪预览渲染 (`render_volumetric` / `--volumetric-render`)**：支持直接透过镂空天然石拱门看到背后蓝天白云，并在倒挂海蚀崖下方投射真实 3D SDF 软阴影与三维环境光遮蔽。
   - **OpenUSD 完整 PBR 材质 `.usda` 直出 (`write_usda_pbr`)**：`terrain_lod0.usda` 自动绑定 `UsdPreviewSurface` + `UsdUVTexture` + `UsdPrimvarReader_float2`（关联 `./albedo.png`、`./normal.png`、`./orm.png` 与 `primvars:st`），拖入 Houdini Solaris / Omniverse / Blender / UE5 即刻呈现完整 PBR 材质。
   - **全仓 `#![forbid(unsafe_code)]` 与零生产 Panic 加固**：彻底清零全仓 `unsafe` 代码块（`0` 处）与生产路径 `.unwrap()` / `.expect()`（`0` 处），所有非法参数、损坏文件与线程异常均安全收敛为可读错误或优雅回退。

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
- **`lite` 档**（纯 CPU 多核，零 GPU 依赖，同时支持 `wasm32-unknown-unknown` 浏览器内存 `wasm_api`）：**`881.2 KiB`**（`902,304 bytes`，严格低于 `<= 895 KiB` / `<= 900 KiB` 红线）
  ```bash
  cargo build --profile release-lite --no-default-features
  ```
- **`full` 正式版**（`wgpu 31` Metal/Vulkan/DX12 Compute + CPU 自动回退）：**`2.32 MiB`**（`2,437,584 bytes`，严格低于 `<= 2.40 MiB` 红线）
  ```bash
  cargo build --profile release-lite
  ```

---

## 快速开始（CLI、UE5 无缝分块与 MCP）

```bash
# 查看硬件计算设备与构建档位
strath info

# 生成 2K 阿尔卑斯日照金山 (Alpenglow) 大片 + 双层体积云 + 4× RGSS SSAA + 全套资产 + HTML5 检视器
strath build --preset alpine --res 2048 --autofix --render --render-size 1600x900 --aa 2 --lighting alpenglow --clouds 0.55 --fog 0.40 --export-all --export-masks --html --out out/alpine

# 单独导出内嵌 PBR `.glb`、OpenUSD `#usda 1.0`、4×4 1px 共享边无缝 `.r16` 瓦片、50m 等高线 GeoJSON 及无损 ESRI ASCII `.asc`
strath build --preset canyon --res 1024 --textured-glb --usda --tiles 4x4 --contours 50 --export-asc --out out/canyon_pbr

# 提取工程级纵断面高程剖面（3D 地表长度、累计爬升/下降、最大纵坡 %），支持 JSON / CSV / SVG 输出
strath profile --preset alpine --from 0.1,0.5 --to 0.9,0.5 --samples 128 --format svg --out out/alpine_profile.svg

# 无线通信/无人机点对点第一菲涅耳区视距链路与 ITU-R 60% 净空校核（支持 k=4/3 地球曲率）
strath los --preset alpine --from 0.1,0.5 --to 0.9,0.5 --tx-height 30 --rx-height 20 --freq-ghz 2.4 --earth-curvature --json

# 导出并 3D SDF 球追踪渲染真 3D 体积悬崖倒挂、天然石拱桥与洞穴的闭合流形 .glb/.obj 网格
strath build --dsl arch_canyon.strath --res 512 --volumetric-mesh --volumetric-render --out out/volumetric

# 将 2049x2049 开放世界无缝切分为 16 块标准 UE5 513x513 瓦片并导出边界锁定 LOD0–LOD3 水密网格
strath tile --preset alpine --res 2049 --grid 4x4 --lods 4 --out out/ue5_tiles

# 审计地貌与开放世界可玩性并输出 JSON 报告
strath eval --preset highland --res 1024 --autofix

# 毫秒级零模拟静态诊断管线（GPU 融合批次数、命名遮罩图依赖、预估内存/显存）
strath inspect --preset alpine --res 2048 --json

# 规范化幂等 DSL 流水线格式化器（完整保留 # 注释、统一 LF 换行，支持 CI --check 与原地 --write）
strath fmt my_world.strath --check
strath fmt my_world.strath --write

# 双向无损 JSON 管线 IR（DSL <-> IR JSON，按扩展名自动识别方向，往返执行位级完全一致）
strath ir my_world.strath --out my_world.ir.json
strath ir my_world.ir.json --out roundtrip.strath

# 一键批量生成 8 个不同随机种子变体至 variant_0..7/ 并汇总 batch_manifest.json
strath build --preset alpine --res 512 --seed 100 --variants 8 --out out/alpine_batch

# 对比两个地形脚本的工程挖/填土方量 (m³)、可玩性变化并输出差异热力图 PNG
strath diff before.strath after.strath --res 256 --json --out-png out/diff_heatmap.png

# 逐算子剖析自定义地形管线耗时（ms / 占比 % / MPix/s）或运行 1K/2K/4K 融合 GPU vs CPU 性能基准
strath bench my_world.strath --res 256 --json
strath bench --sizes 1024,2048,4096 --iters 200 --droplets 500000 --cpu-compare

# 启动 AI 原生 Slim 5 MCP 服务（JSON-RPC 2.0 stdio）
strath mcp
```

### Slim 5 MCP 工具清单
1. `strath_list` — 查询全部 **100 个 DSL 算子（百算子里程碑！）**：生态植被肥力 `mask_biome_index` (#100)/潮汐漏斗河口 `estuary` (#99)/狭缝峡谷 `canyon_slot` (#98)/地形气候雪线 `mask_snowline`/高山岩屑倒石堆 `scree`/内流盐沼 `salt_flat`/冰川终碛弧垄 `moraine`/热带珊瑚环礁 `atoll`/高山冰斗 `cirque`/海森分水岭山脊 `mask_ridges`/越野车辆通行性 `mask_traversability`/多股辫状砾石河 `braided_river`/山峰突起度 `mask_prominence`/冰川深切峡湾 `fjord_carve`/山前冲积扇 `alluvial_fan`/垂直山地生态带谱 `mask_alpine_zones`/等高线梯田 `contour_terraces`/罗盘坡向扇区 `mask_aspect`/倾滑走滑断层崖 `fault_scarp`/3D 法线矢量崎岖度 `mask_vrm`/顺地形黏性熔岩流 `lava_flow`/河流侵蚀功率指数 `mask_spi`/干旱恶地丹霞 `badlands`/瑞士 SLF 高山雪崩 `mask_avalanche`/分汊河口三角洲 `river_delta`/GIS 多准则加权选址 `mask_suitability`/多方位制图山影 `mask_hillshade`/精确欧氏距河缓冲带 `mask_distance_to_stream`/多塔联合视域 `mask_viewshed_multi`/无损 GeoTIFF 导入 `import_geotiff`/行星撞击坑 `impact_crater`/Zevenbergen-Thorne 微分曲率 `mask_curvature_zt`/盖岩台地 `mesa_strata`/正负地形开阔度 `mask_openness`/天空开阔度 `mask_svf`/冰川 U 形谷 `glacial_carve`/RUSLE 水土流失 `mask_soil_erosion`/非对称风成沙丘 `sand_dunes`/曲流河道 `river_meander`/海岸波浪海蚀崖与沙滩 `coastal_erosion`/复式火山破火山口 `stratovolcano`/Rothermel 林火风险 `mask_wildfire`/喀斯特溶蚀 `karst_dissolve`/PCG 蓝噪声散布 `scatter_points`/$O(N)$ TPI&TRI `mask_tpi`/走廊开挖 `carve_corridor`/土木场平 `grade_pad`/Winstral 风暴露 `mask_wind_exposure`/晴空日照 kWh/游戏引擎 `.r16`&`PNG` 导入/地形湿度指数 TWI/洪水淹没/ESRI `.asc` 导入/Geomorphon 地貌分类/滑坡风险/3D 通视域/雪崩积雪/流域分割/盘山寻路/跌水潭/GeoJSON/遮罩图/真 3D 体积算子、4 大预设与当前 GPU/CPU 设备
2. `strath_generate` — 从预设或 `< 1,000` tokens 管道式 DSL 执行融合 GPU/CPU 物理地形模拟
3. `strath_eval` — 审计坡度、尖刺、NaN、无缝边界、开放世界可通行性与水体连通性（支持 `autofix`）
4. `strath_render` — 渲染高清 3D 航拍透视图（含体积特征时自动启用真 3D SDF 球追踪，支持 `lighting` 时辰预设、`sun_az`/`sun_el`/`fog`/`clouds`、`aa=2` 4× RGSS SSAA 与真水面倒影）、卫星正射图与四联诊断图
5. `strath_export` — 一键直出 GeoTIFF `.tif`、ESRI `.asc`、Float32 `.exr`、16-bit PNG、UE5 `.r16`、Unity `.raw`、法线、PBR Albedo/ORM/侵蚀遮罩、Splatmap、命名遮罩、植被点云、河道/道路/等高线 GeoJSON、`watersheds.json`、内嵌 PBR 贴图 `terrain_pbr_lod0.glb`、带 `UsdPreviewSurface` 材质的 `.usda`、边界锁定水密 `LOD0`–`LOD3`、真 3D 体积 `.glb`/`.obj` 及可选零 CDN HTML5 检视器

---

## 69 版本演进与三端 + WASM CI 零警告验证（**100 DSL 算子里程碑** · `strath ir` · `strath fmt` · **246/246** 双模式测试全绿！）

- 三端全自动 CI（`ubuntu-latest`、`macos-latest`、`windows-latest` + `wasm32-unknown-unknown` 浏览器库检查）+ 标签自动构建 6 份预编译二进制发布工作流（`macos-arm64`、`linux-x86_64`、`windows-x86_64` 含 `SHA256SUMS.txt`）。
- 全仓 `#![forbid(unsafe_code)]`（`0` 处 `unsafe`）+ `0` 处生产 `.unwrap()/.expect()` + 双模式全量零警告校验：`RUSTFLAGS="-D warnings" cargo test`（`full` GPU 与 `lite` `--no-default-features` 纯 CPU 双模式共 **246/246** 项单元与集成测试全绿，正式达成 **100 DSL 算子里程碑** + 双向无损 JSON 管线 IR `strath ir` + 规范化格式化器 `strath fmt`）及双模式 `cargo clippy --all-targets -- -D warnings`。
- 完整演进迭代日志（`v0.1.0` → `v3.5.34`）与 6 轮肉眼审片精修过程见 [`ITERATION_LOG.md`](./ITERATION_LOG.md)。

## 开源协议

MIT OR Apache-2.0 双重授权。
