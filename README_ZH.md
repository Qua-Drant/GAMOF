<p align="center">
  <img src="docs/media/gamof-mark.svg" width="88" height="88" alt="GAMOF 几何标识">
</p>

<h1 align="center">GAMOF</h1>

<p align="center">
  <b>GAMOF：面向开源建筑足迹更新的几何感知多模态优化框架</b><br>
  <sub>GAMOF: A Geometry-Aware Multimodal Optimisation Framework for Updating Open-Source Building Footprints</sub><br>
  Yujia Feng · Yingdong Pi · Xu Huang
</p>

<p align="center">
  协同高分辨率光学卫星影像（含 RPC 传感器模型）与同源配准立体 DSM 更新 OpenStreetMap（OSM）建筑轮廓——通过顾及高程投影差的邻域共识刚体配准、受控主动轮廓精化与 SAM 3 原生实例融合，在延续存量记录实体 ID 的前提下同步完成几何修订与缺失建筑补全。
</p>

<p align="center">
  <a href="https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0"><img alt="Release data-v1.0 (ODbL 1.0)" src="https://img.shields.io/badge/Release-data--v1.0%20(ODbL%201.0)-1868A8?style=flat-square"></a>
  <a href="LICENSE"><img alt="Code License MIT" src="https://img.shields.io/badge/Code%20License-MIT-334155?style=flat-square"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <a href="requirements-sam3.txt"><img alt="SAM 3 Backbone" src="https://img.shields.io/badge/Backbone-SAM%203-0F766E?style=flat-square"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#问题动机与方法架构">方法概览</a> ·
  <a href="#实验亮点与公开图表">实验结果</a> ·
  <a href="#快速开始总览">快速开始</a> ·
  <a href="#路径-a免受限数据复现论文图表">路径 A：复现论文</a> ·
  <a href="#路径-b在自有区域数据上运行-gamof">路径 B：自有数据</a> ·
  <a href="#仓库目录结构">目录结构</a> ·
  <a href="#数据可用性与许可边界">数据与许可</a> ·
  <a href="#引用与开源许可">引用信息</a>
</p>

---

## 问题动机与方法架构

持续维护 OpenStreetMap（OSM）等众源开源建筑数据库面临双重耦合挑战：一方面需消除存量矢量因异源底图误差与斜视卫星**建筑高程投影差**造成的平面偏移与边界失真；另一方面需补录快速建设区域中漏绘的新建建筑——且全过程不能破坏既有 OSM 实体标识符（ID）谱系，也不能因阴影或高程噪声误改原本准确的存量记录。

| 技术路线 | 偏移修正 | 边界贴合 | 新建补全 | 存量 OSM ID 延续 |
| :--- | :---: | :---: | :---: | :---: |
| **原始 OSM（`Raw OSM`）** | 否（保留历史底图偏移） | 不同贡献者精度参差不齐 | 否（存在更新滞后与漏绘） | 完整保留（100%） |
| **纯影像提取（`SAM 3` / 分割网络）** | 不适用（脱离既有地图） | 斜视成像下屋顶相对基底偏移 | 是（零样本或监督实例发现） | 丢失（无既有实体关联） |
| **朴素追加（`OSM + SAM 3`）** | 否（既有偏移原样保留） | 存量轮廓未经精修 | 是（补充零重叠实例） | 存量部分保留 |
| **GAMOF（本文方法）** | **顾及高程投影差的刚体配准 + 邻域共识** | **受控主动轮廓精化 + 一对一核验融合** | **是（锁定零重叠补录集 $\mathcal{A}_0$）** | **门控守护下完整延续** |

<p align="center">
  <img src="docs/media/gamof-pipeline-zh.svg" width="100%" alt="GAMOF 三阶段几何感知多模态建筑足迹更新架构">
</p>

GAMOF 将前端候选实例提取与米制地面空间中的多模态几何优化解耦，依托四类互补输入（**含 RPC 的高分辨率光学卫星影像**、**同源配准立体 DSM**、**存量 OSM 建筑轮廓**、**冻结参数的 SAM 3 原生提取实例**）依次执行三个递进阶段：

1. **Stage 1 · 邻域共识刚体配准（Neighborhood-Consensus Rigid Registration）**：由立体 DSM 估计单栋建筑屋顶高程，经 RPC 模型将地面平移与旋转候选位姿正向投影至原始卫星像素空间以补偿高程投影差；联合像方屋顶边缘梯度与物方面内高程一致性评分，并在相邻建筑组上检验共享刚体变换以消除局部系统性偏移。
2. **Stage 2 · 受控主动轮廓精化（Guarded Active Contour / Guarded ACM）**：融合光学边界梯度、DSM 高程跃变压力项与建筑主方向约束，在配准位姿基础上局部演化轮廓边界，并通过显式的多模态评分与拓扑有效性门控拒绝阴影或遮挡诱发的退化形变。
3. **Stage 3 · 保身份重叠替换与缺漏补全（Identity-Preserving Fusion & Completion）**：在配准轮廓、受控主动轮廓精化结果与一对一交叠的 SAM 3 备选轮廓之间执行严格门控择优，完整保留每一条存量 OSM 记录的原始标识符与归属关系，同时无冲突并入锁定的零重叠 SAM 3 实例集 $\mathcal{A}_0$ 以补全漏绘建筑。

---

## 实验亮点与公开图表

GAMOF 在预登记正式实验协议（[`configs/sam3_backbone/formal_v1.json`](configs/sam3_backbone/formal_v1.json)）下横跨 **Brooklyn（布鲁克林）**、**Dandong（丹东）**、**Guangzhou（广州）** 三个异质城市研究区开展评测（共 **153** 个 400 m 归属瓦片、**22** 种评测方法与变体、**16** 种区域对比方法）。下文全部图表与指标数字均由公开数据包 [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) 经 `Paper/scripts/reproduce_tables.py` 与 `Paper/scripts/build_qualitative_figures_20261006.py` 确定性复算导出，无需任何受限商业数据。

### 三城核心定量对比（论文主表 Table 3）

代表性方法在三个研究区上的区域 F1 与初始匹配存量群（$P_1$）保持指标（`Delta` 为 `GAMOF − OSM + SAM 3` 的百分点差值，用于在完全相同的新增补录集 $\mathcal{A}_0$ 上剥离既有轮廓几何修订的净增益）：

| 研究区 | 方法 | Area F1 (%) | Obj. F1 (%) | BF1 (%) | $P_1$ Retention (%) | $P_1$ Mean IoU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Brooklyn** | Raw OSM | 86.91 | 36.85 | 32.57 | 100.0 | 0.6820 |
| | OSM + SAM 3 | 86.60 | 37.06 | 32.55 | 100.0 | 0.6820 |
| | SAM 3 | 66.97 | 38.11 | 40.83 | 56.0 | 0.4246 |
| | He et al. | 86.85 | 37.66 | 43.14 | 88.0 | 0.6574 |
| | **GAMOF** | **87.38** | **38.05** | **41.15** | **98.5** | **0.7145** |
| | *Delta (vs. OSM + SAM 3)* | *+0.78* | *+0.99* | *+8.60* | — | — |
| **Dandong** | Raw OSM | 33.69 | 3.60 | 5.85 | 100.0 | 0.8413 |
| | OSM + SAM 3 | 73.32 | 35.83 | 34.69 | 100.0 | 0.8413 |
| | SAM 3 | 74.23 | 35.39 | 35.36 | 66.7 | 0.5310 |
| | He et al. | 34.26 | 3.60 | 11.85 | 91.7 | 0.8285 |
| | **GAMOF** | **73.42** | **35.83** | **35.29** | **100.0** | **0.8505** |
| | *Delta (vs. OSM + SAM 3)* | *+0.10* | *+0.00* | *+0.60* | — | — |
| **Guangzhou** | Raw OSM | 59.18 | 27.72 | 14.78 | 100.0 | 0.6764 |
| | OSM + SAM 3 | 71.58 | 45.00 | 25.17 | 100.0 | 0.6764 |
| | SAM 3 | 77.36 | 49.33 | 36.71 | 74.5 | 0.5580 |
| | He et al. | 63.03 | 34.24 | 27.24 | 88.2 | 0.6614 |
| | **GAMOF** | **73.53** | **46.25** | **32.82** | **96.1** | **0.7198** |
| | *Delta (vs. OSM + SAM 3)* | *+1.95* | *+1.25* | *+7.64* | — | — |

### 综合排名热力图与配对增益对比（图 6 与图 5）

<p align="center">
  <img src="docs/media/fig06_heatmap_zh.svg" width="96%" alt="图 6：全部 16 种区域对比方法在九个研究区—指标单元上的区域 F1 与排名热图">
  <br><sub><b>图 6.</b> 全部 16 种区域对比方法在三个研究区 Area / Object / Boundary F1 九个单元上的区域得分（%）与综合名次热力图。</sub>
</p>

<p align="center">
  <img src="docs/media/fig05_delta_zh.svg" width="96%" alt="图 5：三研究区区域 F1 配对差值（GAMOF 减对比方法，百分点）">
  <br><sub><b>图 5.</b> 三个研究区上相对关键对照基线的区域 F1 配对差值（<code>GAMOF − 对比方法</code>，百分点）。</sub>
</p>

<details>
<summary><b>展开更多公开实验图表与固定配对修订明细表（图 8、图 9、图 11 及主表 Table 4）</b></summary>

<br>

#### 更新前固定匹配存量对的逐栋几何修订统计（论文主表 Table 4）

对更新前已匹配的固定“存量 OSM—参考建筑”配对（`N`）逐栋追踪几何变化，评估单栋修订安全性（实质改善 `gain`：$\Delta\mathrm{IoU} \ge +0.05$；实质退化 `loss`：$\Delta\mathrm{IoU} \le -0.05$，含误删记录）：

| 研究区 | 方法 | $N$ | Mean IoU | Deleted | Improved | Degraded | Gain $n$ (%) | Loss $n$ (%) | Undetected |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Brooklyn** | Raw OSM | 2151 | 0.6820 | 0 | 0 | 0 | 0 (0.0) | 0 (0.0) | 0 |
| | He et al. | 2151 | 0.6924 | 0 | 1320 | 742 | 870 (40.4) | 450 (20.9) | 258 |
| | Vargas-Munoz et al. | 2151 | 0.0418 | 2023 | 29 | 2060 | 10 (0.5) | 2049 (95.3) | 2031 |
| | **GAMOF** | **2151** | **0.7197** | **0** | **875** | **193** | **615 (28.6)** | **67 (3.1)** | **33** |
| **Dandong** | Raw OSM | 12 | 0.8413 | 0 | 0 | 0 | 0 (0.0) | 0 (0.0) | 0 |
| | He et al. | 12 | 0.8285 | 0 | 8 | 4 | 4 (33.3) | 1 (8.3) | 1 |
| | Vargas-Munoz et al. | 12 | 0.5374 | 4 | 0 | 8 | 0 (0.0) | 5 (41.7) | 4 |
| | **GAMOF** | **12** | **0.8505** | **0** | **4** | **3** | **1 (8.3)** | **0 (0.0)** | **0** |
| **Guangzhou** | Raw OSM | 51 | 0.6764 | 0 | 0 | 0 | 0 (0.0) | 0 (0.0) | 0 |
| | He et al. | 51 | 0.6922 | 0 | 34 | 17 | 30 (58.8) | 12 (23.5) | 6 |
| | Vargas-Munoz et al. | 51 | 0.0358 | 48 | 1 | 50 | 1 (2.0) | 50 (98.0) | 48 |
| | **GAMOF** | **51** | **0.7231** | **0** | **29** | **7** | **23 (45.1)** | **3 (5.9)** | **2** |

#### 轮廓边界几何误差（图 8）

<p align="center">
  <img src="docs/media/fig08_boundary_errors_zh.svg" width="96%" alt="图 8：轮廓边界几何误差（RMSE、AHD、PoLiS）">
  <br><sub><b>图 8.</b> 轮廓边界几何误差（有向边界 RMSE、AHD、PoLiS）：（a）更新前固定匹配对；（b）共同检出的参考建筑。</sub>
</p>

#### 先验覆盖分群检出表现（图 9）

<p align="center">
  <img src="docs/media/fig09_cohorts_zh.svg" width="96%" alt="图 9：各方法在 P1 至 P4 先验覆盖群体中的检出参考建筑数与检出率">
  <br><sub><b>图 9.</b> 各方法在 <i>P</i><sub>1</sub>–<i>P</i><sub>4</sub> 先验覆盖群体中的检出参考建筑数与检出率。</sub>
</p>

#### 核心模块消融与融合策略变体森林图（图 11）

<p align="center">
  <img src="docs/media/fig11_ablation_forest_zh.svg" width="96%" alt="图 11：核心模块消融与描述性融合策略变体对比">
  <br><sub><b>图 11.</b> 核心模块消融与描述性融合策略变体对比（<code>变体 − GAMOF</code>，百分点）。</sub>
</p>

</details>

> **图 7 与图 10 合规说明：** 论文图 7 与图 10 叠加了受许可限制的商业卫星正射底图与参考真值建筑标注。依据数据供应方许可协议（详见 [`NOTICE.md`](NOTICE.md)），这两幅图不随公开仓库分发；在公开数据包上运行 `build_qualitative_figures_20261006.py` 时将自动跳过并打印提示。

---

## 快速开始总览

请按使用目标选择对应路径：

| 路径 | 适用目标 | 硬件需求 | 所需数据 | 核心入口脚本 |
| :--- | :--- | :--- | :--- | :--- |
| **[路径 A](#路径-a免受限数据复现论文图表)** | 免受限数据复现论文图 5、6、8、9、11 与主表 3–4 | 仅需 CPU（无需 GPU） | 仅需公开包 [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) | `Paper/scripts/build_qualitative_figures_20261006.py`<br>`Paper/scripts/reproduce_tables.py` |
| **[路径 B](#路径-b在自有区域数据上运行-gamof)** | 在自有城市/区域影像与 DSM 上更新 OSM 建筑轮廓 | 几何优化用 CPU + SAM 3 提取需 CUDA GPU（`bf16`） | 含 RPC 光学卫星影像 + 米制 DSM + OSM 建筑矢量 + 单多边形 ROI + 官方 `sam3.pt` | `preprocess/preprocessing.py`<br>`Code.experiments.sam3_backbone.*`<br>`run.py` |

### 环境安装与合成冒烟测试

```bash
conda env create -f environment.yml
conda activate gamof
python -m unittest tests.test_public_smoke tests.test_preprocess_smoke
```

已在 Python 3.11 及 [`requirements.txt`](requirements.txt) 锁定依赖版本下验证通过（冒烟测试使用合成几何数据，无需 GPU 或任何受限数据）。若需运行 SAM 3 原生实例提取阶段，还需具备支持 `bfloat16` 的 NVIDIA CUDA GPU 并按 [`requirements-sam3.txt`](requirements-sam3.txt) 安装相关依赖。

---

## 路径 A（免受限数据复现论文图表）

1. 从本仓库 GitHub Release [`data-v1.0`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) 下载 `GAMOF_public_data_v1.0.zip` 并解压至仓库外部目录。公开包内含：
   - 清洗后的三城 OSM 建筑提取数据（`osm/`）；
   - Brooklyn、Dandong、Guangzhou 三个研究区全部 22 种对比方法的地面空间预测矢量（`predictions/`，共 66 个 GeoPackage）；
   - 400 m 正方形处理瓦片网格（`tiles/*/processing_tiles.gpkg`）及瓦片公开元数据（`tiles/metadata_public.csv`）；
   - 已保存的正式评测汇总统计表（`formal_v1/`）。

   其中 `MANIFEST.csv` 列出了包内全部文件清单，`methods.csv` 给出了方法内部 ID 与论文方法名称的对应关系。

2. 重新生成图 5、6、8、9、11（`--en-svg` 导出英文矢量图，`--zh3-svg` 导出中文矢量图）：

   ```bash
   python Paper/scripts/build_qualitative_figures_20261006.py --en-svg \
       --data-root GAMOF_public_data_v1.0 --output figures_out/en

   python Paper/scripts/build_qualitative_figures_20261006.py --zh3-svg \
       --data-root GAMOF_public_data_v1.0 --output figures_out/zh
   ```

   图 7 与图 10 需要受许可限制的正射影像与参考真值标注，脚本会自动跳过并输出提示说明。

3. 重新计算论文主表 3–4 的全部数值（若本地备有手稿表格目录，亦可传入 `--paper-tables` 逐位核验全部补充材料汇总表）：

   ```bash
   python Paper/scripts/reproduce_tables.py --data-root GAMOF_public_data_v1.0
   python Paper/scripts/reproduce_tables.py --data-root GAMOF_public_data_v1.0 --paper-tables <manuscript>/tables
   ```

由于参考真值标注不可二次分发，路径 A 直接基于公开包中保存的汇总统计量复算论文图表，而非重新相对受限真值打分。公开包中保存的各方法预测矢量可直接检视，也可通过 `python run.py evaluate --prediction ... --truth ...` 与您自有的参考真值数据进行精度评估。

---

## 路径 B（在自有区域数据上运行 GAMOF）

运行自有区域更新需准备以下四项输入：
- 内嵌 RPC 元数据的光学卫星影像；
- 覆盖同一区域的数字表面模型 DSM（GeoTIFF，米制投影坐标系）；
- OSM 建筑轮廓数据（`.osm` / `.pbf` 或任意矢量文件）；
- 单多边形研究区范围文件（ROI）。

1. **构建 400 m 瓦片。** 生成带 48 m 处理上下文缓冲的 400 m 归属瓦片（ownership tiles）：

   ```bash
   python preprocess/preprocessing.py --output Dataset --region MyCity --prefix mc \
       --crs EPSG:32650 --image scene.tif --dsm dsm.tif --osm buildings.osm --roi roi.gpkg
   ```

   该命令会生成 `Dataset/metadata.csv`、`Dataset/regions/<region>/`，以及每个瓦片对应的 `image.tif`、`dsm.tif`、`osm.gpkg`、`ownership.gpkg`、`coverage.gpkg` 与 `processing_extent.gpkg`（可选参数 `--bands` 指定从 1 开始计数的影像波段；可选参数 `--dev-fraction` 按确定性连续网格带划分开发集比例，论文在一个研究区上设为 `0.20`）。代码遵循论文工作区布局约定：请在仓库根目录下运行命令，并保持 `Dataset/` 位于仓库根目录。单瓦片运行器还会自动检查 `Dataset/truth/<tile_id>.gpkg`（图层名 `buildings`）；若您备有参考真值建筑轮廓，可放入该位置，仅用于精度评估。

2. **提取 SAM 3 原生实例缓存。**
   - 按锁定提交（`2345a4ad109ac29c569da749c91d84f10dc08c40`）克隆并安装官方 SAM 3 仓库（详见 [`requirements-sam3.txt`](requirements-sam3.txt)）。
   - 通过 Meta 官方 SAM 3 仓库（<https://github.com/facebookresearch/sam3>）申请并获取官方 `sam3.pt` 权重文件；本仓库不分发任何模型权重。
   - 对每个瓦片运行实例提取：

     ```bash
     python -m Code.experiments.sam3_backbone.produce_native_cache \
         --sam3-repo <sam3 checkout> --checkpoint <sam3.pt> --tile mc_001 --output-root results/<date>_native_cache
     ```

   文本提示词（`building`）、置信度阈值（`0.5`）以及 `512` px 窗口 / `384` px 步长的滑动窗口协议均已在代码中固定锁定。

3. **执行 GAMOF 多模态几何优化。** 基于生成的原生实例缓存逐瓦片运行几何阶段：

   ```bash
   python -m Code.experiments.sam3_backbone.run_cached_tile --tile mc_001 \
       --cache results/<date>_native_cache/mc_001/cache.json --output-root results/<date>_gamof --phase test
   ```

   - 基础科学参数定义于 [`configs/sam3_backbone/M1_pipeline_config.json`](configs/sam3_backbone/M1_pipeline_config.json)。
   - 论文正式锁定的 `guarded_overlap` 配置覆盖项（启用邻域共识、在存量轮廓上启用受控主动轮廓形变、启用一对一重叠替换备选、关闭边界规则化后处理）由 `Code/experiments/sam3_backbone/formal_v1.py::job_configuration` 在代码中自动施加。
   - 跨瓦片归属拼接与区域级成果组装由 [`Code/experiments/sam3_backbone/assemble_native_regions.py`](Code/experiments/sam3_backbone/assemble_native_regions.py) 完成。

4. **精度评估**（可选，需自备参考真值轮廓）：

   ```bash
   python run.py evaluate --prediction <buildings.gpkg> --truth <reference.gpkg>
   ```

<details>
<summary><b>预登记正式实验协议与环境变量占位符说明（<code>formal_v1.json</code>）</b></summary>

<br>

[`configs/sam3_backbone/formal_v1.json`](configs/sam3_backbone/formal_v1.json) 保存了论文正式实验的预登记协议记录（涵盖 153 个瓦片、7 条 GAMOF 内部路线、22 种对比方法及完整评测规则），予以保留以供方法学透明核查。其中指向非公开中间产物的本地路径均已替换为环境变量占位符，由协议驱动器在运行时动态展开：

- `${GAMOF_SAM3_REPO}`、`${GAMOF_SAM3_CHECKPOINT}` 与 `${GAMOF_EXTERNAL_ROOT}`；
- `${GAMOF_NATIVE_CACHE_ROOT}`（SAM 3 原生实例缓存根目录）、`${GAMOF_FORMAL_REGISTRY_ROOT}` 与 `${GAMOF_DEVELOPMENT_REGISTRY_ROOT}`（公共候选注册表目录）；
- `${GAMOF_LOCK_SOURCE_CONFIGURATION}`：正式运行锁定科学配置所参照的开发阶段作业配置路径；该科学配置本身已由 [`configs/sam3_backbone/M1_pipeline_config.json`](configs/sam3_backbone/M1_pipeline_config.json) 与 `Code/experiments/sam3_backbone/formal_v1.py::job_configuration` 中的覆盖项在仓内代码完整复现；
- `GAMOF_RECORDED_WORKSPACE_ROOTS`：`evaluate_formal_v1.py` 重新读取历史保存记录时解析的工作区根目录环境变量（以 `;` 分隔）。

协议文件中的所有科学超参数与判别阈值均保持原样未改动。完整重跑该协议需具备受许可限制的原始输入数据。

</details>

---

## 仓库目录结构

```text
GAMOF/
├── Code/                         # GAMOF 核心实现（RPC 正反投影、刚体配准、邻域共识、受控 ACM、融合仲裁与评测指标）
│   └── experiments/sam3_backbone/  # SAM 3 原生缓存提取、单瓦片运行器、区域归属拼接与论文协议驱动器
├── configs/sam3_backbone/        # 冻结的预登记实验协议配置（formal_v1.json、M1_pipeline_config.json 等）
├── preprocess/                   # 自有影像（RPC）+ DSM + OSM + ROI 的 400 m 归属瓦片与 48 m 上下文切块工具
├── Paper/scripts/                # 确定性图表与统计表复算脚本（reproduce_tables.py 等）
├── docs/media/                   # 几何品牌标识、纯矢量三阶段方法架构图与公开双语基准测试 SVG 图表
├── tests/                        # 免受限数据、免 GPU 的合成几何冒烟单元测试
├── run.py                        # 统一命令行入口（流水线执行、配置静态校验与独立 evaluate 评估）
├── aggregate_results.py          # 多瓦片实验结果汇总工具
├── environment.yml               # Conda 环境定义文件（Python 3.11）
├── requirements.txt              # 核心几何优化、评估与图表复现锁定的 CPU 依赖清单
├── requirements-sam3.txt         # 可选的 CUDA GPU 与锁定提交 SAM 3 安装说明
├── CITATION.cff                  # 机器可读引用元数据
├── LICENSE                       # 源代码 MIT 开源许可证
├── NOTICE.md                     # ODbL 1.0 数据署名、OSM 获取记录与第三方对比方法许可说明
├── README.md                     # 英文主文档（Primary Documentation）
└── README_ZH.md                  # 简体中文完整文档
```

---

## 数据可用性与许可边界

> [!IMPORTANT]
> **公开成果与受限数据的严格合规边界：**
> - **公开分发内容（`MIT` + `ODbL 1.0`）**：
>   - **本仓库源代码与冻结协议配置**：按 **MIT 许可证**（[`LICENSE`](LICENSE)）开源发布。
>   - **公开数据包 [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0)**：因包含并衍生自 OpenStreetMap 数据，按 **开放数据库许可证（ODbL）1.0**（[`NOTICE.md`](NOTICE.md)；© OpenStreetMap contributors）发布，内含 `2026-03-22` 获取并清洗的三城 OSM 建筑数据、全部 22 种评测方法脱敏后的地面预测矢量、未按参考真值裁剪的 400 m 瓦片网格及汇总评估统计表。
> - **受许可限制不予分发的内容**：
>   - 原始商业高分辨率卫星光学影像与 SSR 重建的立体数字表面模型（DSM）；
>   - 数据供应方生产的地面真值参考建筑标注、任何逐对象真值关联关系、取自真值包的评估 ROI 边界及其派生的裁剪网格图层；
>   - Meta 官方 SAM 3 模型权重（`sam3.pt`），须遵循 SAM 许可证直接前往 [<https://github.com/facebookresearch/sam3>](https://github.com/facebookresearch/sam3) 申请获取。

关于 OpenStreetMap 各研究区检索接口记录及第三方对比方法输出矢量的许可与引用要求，请参阅 [`NOTICE.md`](NOTICE.md)。

---

## 引用与开源许可

若本软件或配套公开数据包对您的研究有所帮助，欢迎引用：

```bibtex
@article{gamof,
  title  = {GAMOF: A Geometry-Aware Multimodal Optimisation Framework for Updating Open-Source Building Footprints},
  author = {Feng, Yujia and Pi, Yingdong and Huang, Xu},
  note   = {BibTeX entry to be updated upon publication}
}
```

- **代码许可证**：MIT（[`LICENSE`](LICENSE)）。
- **公开数据包（`data-v1.0`）**：ODbL 1.0（[`NOTICE.md`](NOTICE.md)）。
