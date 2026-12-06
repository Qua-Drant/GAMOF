<p align="center">
  <img src="docs/media/gamof-mark.svg" width="88" height="88" alt="GAMOF Geometric Mark">
</p>

<h1 align="center">GAMOF</h1>

<p align="center">
  <b>GAMOF: A Geometry-Aware Multimodal Optimisation Framework for Updating Open-Source Building Footprints</b><br>
  Yujia Feng · Yingdong Pi · Xu Huang
</p>

<p align="center">
  Revises and completes OpenStreetMap (OSM) building footprints from VHR optical satellite imagery (with RPCs) and co-registered stereo DSMs — coupling relief-aware rigid registration, guarded active-contour refinement, and SAM 3 native instance fusion while preserving existing record identities.
</p>

<p align="center">
  <a href="https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0"><img alt="Release data-v1.0 (ODbL 1.0)" src="https://img.shields.io/badge/Release-data--v1.0%20(ODbL%201.0)-1868A8?style=flat-square"></a>
  <a href="LICENSE"><img alt="Code License MIT" src="https://img.shields.io/badge/Code%20License-MIT-334155?style=flat-square"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <a href="requirements-sam3.txt"><img alt="SAM 3 Backbone" src="https://img.shields.io/badge/Backbone-SAM%203-0F766E?style=flat-square"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <a href="#why-gamof-and-method-overview">Overview</a> ·
  <a href="#benchmark-highlights">Results</a> ·
  <a href="#quick-start-overview">Quick Start</a> ·
  <a href="#path-a-reproduce-paper-figures-and-tables">Path A: Reproduce Paper</a> ·
  <a href="#path-b-run-gamof-on-your-own-data">Path B: Custom Data</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="#data-availability-and-licensing">Data &amp; License</a> ·
  <a href="#citation-and-license">Citation</a>
</p>

---

## Why GAMOF and Method Overview

Maintaining open-source building inventories such as OpenStreetMap (OSM) requires resolving two coupled challenges simultaneously: **correcting planimetric shifts and boundary distortions** in existing records (under off-nadir satellite relief displacement and heterogeneous digitisation baselines) and **completing unmapped buildings** — without breaking persistent OSM identifiers or corrupting already accurate footprints.

| Paradigm | Offset Correction | Boundary Fidelity | Missing Completion | OSM ID Continuity |
| :--- | :---: | :---: | :---: | :---: |
| **Raw OSM** | No (retains base-map shifts) | Uneven across contributors | No (update lag & omissions) | Preserved (100%) |
| **Pure Extraction (`SAM 3` / Seg)** | N/A (detached from prior map) | Roof-shifted under off-nadir relief | Yes (zero-shot / learned discovery) | Lost (no entity linkage) |
| **Naive Append (`OSM + SAM 3`)** | No (existing shifts untouched) | Prior outlines left unrefined | Yes (zero-overlap additions) | Preserved on priors |
| **GAMOF (Ours)** | **Relief-aware rigid + consensus** | **Guarded ACM + verified 1-to-1 fusion** | **Yes (locked zero-overlap set $\mathcal{A}_0$)** | **Preserved with quality gates** |

<p align="center">
  <img src="docs/media/gamof-pipeline-en.svg" width="100%" alt="GAMOF Three-Stage Multimodal Footprint Updating Pipeline">
</p>

GAMOF decouples candidate extraction from metric multimodal geometry optimisation across **three progressive stages** on top of four complementary inputs (**VHR optical imagery with RPCs**, **co-registered stereo DSM**, **existing OSM footprints**, and **frozen SAM 3 native instances**):

1. **Stage 1 · Neighborhood-Consensus Rigid Registration**: Estimates per-building roof elevation from the stereo DSM, forward-projects candidate ground shifts and rotations onto raw satellite pixels via RPCs to compensate height-induced relief displacement, scores optical roof-edge gradients jointly with ground-space interior height consistency, and tests shared group transforms across adjacent buildings to remove coherent local shifts.
2. **Stage 2 · Guarded Active Contour Refinement (Guarded ACM)**: Evolves registered outlines locally under optical boundary gradients, DSM elevation step pressure, and dominant building orientation, gated by explicit multimodal score and topological validity checks that reject shadow- or occlusion-induced degeneration.
3. **Stage 3 · Identity-Preserving Fusion & Missing Completion**: Arbitrates among the registered outline, the guarded active-contour outline, and eligible one-to-one overlapping SAM 3 contours while retaining every original OSM identifier and record ownership, and appends the locked zero-overlap SAM 3 set $\mathcal{A}_0$ to recover unmapped buildings without spatial conflict.

---

## Benchmark Highlights

GAMOF is evaluated under a pre-registered protocol (`configs/sam3_backbone/formal_v1.json`) across **three heterogeneous urban regions** — **Brooklyn**, **Dandong**, and **Guangzhou** (**153** square 400 m ownership tiles, **22** evaluated methods and variants, **16** regional comparison methods). Every figure and table metric below is deterministically reproduced from the public data archive [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) via `Paper/scripts/reproduce_tables.py` and `Paper/scripts/build_qualitative_figures_20261006.py`.

### Main Regional Comparison (Table 3)

Comparison against representative baselines across all three study areas (`Delta` denotes `GAMOF − OSM + SAM 3` in percentage points, isolating the net contribution of revising existing footprints on top of identical zero-overlap additions):

| Region | Method | Area F1 (%) | Obj. F1 (%) | BF1 (%) | $P_1$ Retention (%) | $P_1$ Mean IoU |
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

### Regional Performance Ranks & Paired Gains (Figs. 6 & 5)

<p align="center">
  <img src="docs/media/fig06_heatmap_en.svg" width="96%" alt="Figure 6: Regional F1 scores and performance ranks of all 16 methods across Brooklyn, Dandong, and Guangzhou">
  <br><sub><b>Figure 6.</b> Regional F1 scores (%) and performance ranks of all 16 regional comparison methods across nine region–metric cells.</sub>
</p>

<p align="center">
  <img src="docs/media/fig05_delta_en.svg" width="96%" alt="Figure 5: Paired regional F1 differences (GAMOF minus comparator, pp) across the three study areas">
  <br><sub><b>Figure 5.</b> Paired regional F1 differences (<code>GAMOF − comparator</code>, percentage points) across Brooklyn, Dandong, and Guangzhou.</sub>
</p>

<details>
<summary><b>More Public Figures &amp; Fixed-Pair Revision Table (Figs. 8, 9, 11 &amp; Table 4)</b></summary>

<br>

#### Fixed-Pair Revision on Pre-Update Matched Priors (Table 4)

Tracking every fixed pre-update OSM–reference pair (`N`) isolates per-record revision safety (`gain`: $\Delta\mathrm{IoU} \ge +0.05$; `loss`: $\Delta\mathrm{IoU} \le -0.05$ including deleted records):

| Region | Method | $N$ | Mean IoU | Deleted | Improved | Degraded | Gain $n$ (%) | Loss $n$ (%) | Undetected |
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

#### Boundary Geometric Errors (Figure 8)

<p align="center">
  <img src="docs/media/fig08_boundary_errors_en.svg" width="96%" alt="Figure 8: Boundary geometric errors (Directed Boundary RMSE, AHD, PoLiS)">
  <br><sub><b>Figure 8.</b> Contour boundary geometric errors (Directed Boundary RMSE, AHD, PoLiS) on (a) fixed pre-update matched pairs and (b) jointly detected reference buildings.</sub>
</p>

#### Prior-Coverage Cohort Detection (Figure 9)

<p align="center">
  <img src="docs/media/fig09_cohorts_en.svg" width="96%" alt="Figure 9: Detected reference building counts and detection rates across prior-coverage cohorts P1 to P4">
  <br><sub><b>Figure 9.</b> Detected reference building counts and detection rates across prior-coverage cohorts (<i>P</i><sub>1</sub>–<i>P</i><sub>4</sub>).</sub>
</p>

#### Core Module Ablations & Fusion-Policy Variants (Figure 11)

<p align="center">
  <img src="docs/media/fig11_ablation_forest_en.svg" width="96%" alt="Figure 11: Core module ablations and descriptive fusion-policy variants">
  <br><sub><b>Figure 11.</b> Core module ablations and descriptive fusion-policy variants (<code>variant − GAMOF</code>, percentage points).</sub>
</p>

</details>

> **Compliance note on Figures 7 & 10:** Manuscript Figures 7 and 10 overlay licence-restricted commercial orthophotos and provider-produced reference annotations. Under data-provider licensing ([NOTICE.md](NOTICE.md)), they are not redistributed in this repository and are automatically skipped with a notice when running `build_qualitative_figures_20261006.py` on the public data package.

---

## Quick Start Overview

Choose the workflow matching your goal:

| Track | Goal | Hardware | Required Inputs | Key Entry Points |
| :--- | :--- | :--- | :--- | :--- |
| **[Path A](#path-a-reproduce-paper-figures-and-tables)** | Reproduce paper Figs. 5, 6, 8, 9, 11 & Tables 3–4 | CPU only (no GPU required) | Public [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) only (zero restricted data) | `Paper/scripts/build_qualitative_figures_20261006.py`<br>`Paper/scripts/reproduce_tables.py` |
| **[Path B](#path-b-run-gamof-on-your-own-data)** | Update OSM footprints on your own region | CPU for geometry + CUDA GPU (`bf16`) for SAM 3 | VHR optical image (with RPCs) + metric DSM + OSM buildings + single-polygon ROI + official `sam3.pt` | `preprocess/preprocessing.py`<br>`Code.experiments.sam3_backbone.*`<br>`run.py` |

### Environment Setup & Synthetic Smoke Tests

```bash
conda env create -f environment.yml
conda activate gamof
python -m unittest tests.test_public_smoke tests.test_preprocess_smoke
```

Verified with Python 3.11 and the package versions pinned in [`requirements.txt`](requirements.txt). Running SAM 3 native-instance extraction additionally requires an NVIDIA CUDA GPU (`bfloat16`) and [`requirements-sam3.txt`](requirements-sam3.txt).

---

## Path A: Reproduce Paper Figures and Tables

1. Download `GAMOF_public_data_v1.0.zip` from the GitHub release [`data-v1.0`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) and unzip it outside the repository. It contains:
   - the cleaned OSM extracts (`osm/`);
   - the saved ground-space predictions of all 22 compared methods for Brooklyn, Dandong, and Guangzhou (`predictions/`, 66 GeoPackages);
   - the 400 m square processing-tile grid (`tiles/*/processing_tiles.gpkg`) and tile metadata (`tiles/metadata_public.csv`);
   - the saved aggregate evaluation statistics (`formal_v1/`).

   `MANIFEST.csv` lists every file and `methods.csv` maps method IDs to the names used in the paper.

2. Rebuild Figs. 5, 6, 8, 9, and 11 (in English with `--en-svg`, or in Chinese with `--zh3-svg`):

   ```bash
   python Paper/scripts/build_qualitative_figures_20261006.py --en-svg \
       --data-root GAMOF_public_data_v1.0 --output figures_out/en

   python Paper/scripts/build_qualitative_figures_20261006.py --zh3-svg \
       --data-root GAMOF_public_data_v1.0 --output figures_out/zh
   ```

   Figs. 7 and 10 are skipped with a notice because they draw the licence-restricted orthophotos and reference annotations.

3. Recompute the numbers in main Tables 3–4 (and, if you have the manuscript table files, verify every SI aggregate table value):

   ```bash
   python Paper/scripts/reproduce_tables.py --data-root GAMOF_public_data_v1.0
   python Paper/scripts/reproduce_tables.py --data-root GAMOF_public_data_v1.0 --paper-tables <manuscript>/tables
   ```

The reference annotations cannot be redistributed. Path A therefore reproduces the figures and tables from the saved aggregate statistics; it does not re-score predictions against the reference. The saved prediction vectors can be inspected directly, or scored against your own reference footprints with `python run.py evaluate --prediction ... --truth ...`.

---

## Path B: Run GAMOF on Your Own Data

You need:
- an optical satellite image with embedded RPC metadata;
- a DSM over the same area (GeoTIFF, metric CRS);
- OSM buildings (`.osm`/`.pbf` or any vector file);
- a single-polygon ROI.

1. **Tiles.** Build the 400 m ownership tiles with a 48 m processing context:

   ```bash
   python preprocess/preprocessing.py --output Dataset --region MyCity --prefix mc \
       --crs EPSG:32650 --image scene.tif --dsm dsm.tif --osm buildings.osm --roi roi.gpkg
   ```

   This writes `Dataset/metadata.csv`, `Dataset/regions/<region>/`, and per-tile `image.tif`, `dsm.tif`, `osm.gpkg`, `ownership.gpkg`, `coverage.gpkg`, and `processing_extent.gpkg` (optional `--bands` selects 1-based image bands; optional `--dev-fraction` creates a deterministic contiguous grid-band dev/test split, set to `0.20` for one region in the paper). The code follows the paper's workspace layout: run commands from the repository root, with `Dataset/` at the root. The tile runner also checks for a per-tile reference file `Dataset/truth/<tile_id>.gpkg` (layer `buildings`). If you have reference footprints, put them there; they are used only for evaluation.

2. **SAM 3 native instances.**
   - Install SAM 3 at the pinned commit (`2345a4ad109ac29c569da749c91d84f10dc08c40`; see [`requirements-sam3.txt`](requirements-sam3.txt)).
   - Obtain the official `sam3.pt` checkpoint from Meta through the official SAM 3 repository (<https://github.com/facebookresearch/sam3>). Access must be requested there; no weights are distributed here.
   - Run, for each tile:

     ```bash
     python -m Code.experiments.sam3_backbone.produce_native_cache \
         --sam3-repo <sam3 checkout> --checkpoint <sam3.pt> --tile mc_001 --output-root results/<date>_native_cache
     ```

   The prompt (`building`), confidence threshold (`0.5`), and the `512` px / `384` px stride window protocol are fixed in the code.

3. **GAMOF geometry stages.** Run each tile on its cache:

   ```bash
   python -m Code.experiments.sam3_backbone.run_cached_tile --tile mc_001 \
       --cache results/<date>_native_cache/mc_001/cache.json --output-root results/<date>_gamof --phase test
   ```

   - The scientific base parameters are in [`configs/sam3_backbone/M1_pipeline_config.json`](configs/sam3_backbone/M1_pipeline_config.json).
   - The paper's locked `guarded_overlap` overrides (consensus on, guarded contour deformation on existing footprints, overlap-replacement alternatives, no boundary regularisation) are applied in code by `Code/experiments/sam3_backbone/formal_v1.py::job_configuration`.
   - [`Code/experiments/sam3_backbone/assemble_native_regions.py`](Code/experiments/sam3_backbone/assemble_native_regions.py) performs owner-based regional assembly.

4. **Evaluation** (optional, needs reference footprints):

   ```bash
   python run.py evaluate --prediction <buildings.gpkg> --truth <reference.gpkg>
   ```

<details>
<summary><b>Pre-Registered Formal Protocol &amp; Environment Placeholders (<code>formal_v1.json</code>)</b></summary>

<br>

[`configs/sam3_backbone/formal_v1.json`](configs/sam3_backbone/formal_v1.json) is the pre-registered protocol of the paper's formal run: 153 tiles, 7 GAMOF routes, 22 compared methods, and the evaluation rules. It is kept for transparency. Paths to intermediate artefacts that are not part of this repository have been replaced by environment-variable placeholders, which the protocol drivers expand at run time:

- `${GAMOF_SAM3_REPO}`, `${GAMOF_SAM3_CHECKPOINT}`, and `${GAMOF_EXTERNAL_ROOT}`;
- `${GAMOF_NATIVE_CACHE_ROOT}` (SAM 3 native caches), `${GAMOF_FORMAL_REGISTRY_ROOT}`, and `${GAMOF_DEVELOPMENT_REGISTRY_ROOT}` (common candidate registries);
- `${GAMOF_LOCK_SOURCE_CONFIGURATION}`, the development job configuration that the formal run's scientific settings were locked against. The settings themselves are reproduced in code by [`configs/sam3_backbone/M1_pipeline_config.json`](configs/sam3_backbone/M1_pipeline_config.json) plus the overrides in `Code/experiments/sam3_backbone/formal_v1.py::job_configuration`;
- `GAMOF_RECORDED_WORKSPACE_ROOTS`, an environment variable read by `evaluate_formal_v1.py` (`;`-separated) when it re-reads saved records.

All scientific parameters and thresholds in the protocol files are unchanged. Re-executing this protocol end-to-end requires the licence-restricted inputs.

</details>

---

## Repository Layout

```text
GAMOF/
├── Code/                         # Core GAMOF implementation (RPC projection, registration, guarded ACM, fusion, metrics)
│   └── experiments/sam3_backbone/  # SAM 3 native cache producer, tile runner, regional assembly & protocol drivers
├── configs/sam3_backbone/        # Frozen, pre-registered protocol configs (formal_v1.json, M1_pipeline_config.json, ...)
├── preprocess/                   # 400 m ownership-tile & 48 m context builder from custom image (RPC) + DSM + OSM + ROI
├── Paper/scripts/                # Deterministic figure & table reproduction scripts (reproduce_tables.py, ...)
├── docs/media/                   # Brand mark, pure-vector pipeline schematics & public bilingual benchmark SVGs
├── tests/                        # Synthetic CPU smoke tests requiring zero restricted data
├── run.py                        # Unified CLI entry point (pipeline execution, config validation & standalone evaluate)
├── aggregate_results.py          # Multi-tile experiment summary aggregator
├── environment.yml               # Conda environment specification (Python 3.11)
├── requirements.txt              # Pinned CPU dependencies for geometry, evaluation & figure reproduction
├── requirements-sam3.txt         # Optional CUDA GPU + pinned SAM 3 setup instructions
├── CITATION.cff                  # Machine-readable citation metadata
├── LICENSE                       # MIT License for source code
├── NOTICE.md                     # ODbL 1.0 attribution, OSM retrieval record & third-party method notices
├── README.md                     # Primary documentation (English)
└── README_ZH.md                  # Full Simplified Chinese documentation
```

---

## Data Availability and Licensing

> [!IMPORTANT]
> **Clear separation between open artefacts and provider-restricted inputs:**
> - **Publicly Released (`MIT` + `ODbL 1.0`)**:
>   - **Source code & protocol configurations** in this repository — released under the **MIT License** ([LICENSE](LICENSE)).
>   - **Public data archive [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0)** — released under the **Open Database License (ODbL) 1.0** ([NOTICE.md](NOTICE.md); © OpenStreetMap contributors), containing cleaned OSM building extracts (retrieved `2026-03-22`), sanitised ground-space predictions for all 22 evaluated methods across Brooklyn, Dandong, and Guangzhou, unclipped 400 m processing-tile grids, and aggregate evaluation statistics.
> - **Licence-Restricted (Not Redistributed)**:
>   - Raw commercial VHR satellite imagery and SSR-reconstructed stereo DSMs;
>   - Provider-produced ground-truth reference annotations, per-object links to them, evaluation ROIs taken from reference packages, and any ROI-clipped grid layers derived from them;
>   - Official Meta SAM 3 model weights (`sam3.pt`), which must be requested directly from [<https://github.com/facebookresearch/sam3>](https://github.com/facebookresearch/sam3) under the SAM License.

See [`NOTICE.md`](NOTICE.md) for full OpenStreetMap attribution, per-region retrieval interfaces, and licensing notes on saved outputs from external comparison methods.

---

## Citation and License

If you use this software or the companion public data package in your research, please cite:

```bibtex
@article{gamof,
  title  = {GAMOF: A Geometry-Aware Multimodal Optimisation Framework for Updating Open-Source Building Footprints},
  author = {Feng, Yujia and Pi, Yingdong and Huang, Xu},
  note   = {BibTeX entry to be updated upon publication}
}
```

- **Code License**: MIT ([`LICENSE`](LICENSE)).
- **Public Data Package (`data-v1.0`)**: ODbL 1.0 ([`NOTICE.md`](NOTICE.md)).
