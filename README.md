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

Maintaining open-source building inventories such as OpenStreetMap (OSM) requires resolving two coupled challenges simultaneously: **correcting planimetric shifts and boundary distortions** in existing records (where conventional orthophoto extraction still leaves elevated roof outlines horizontally displaced from ground bases under off-nadir satellite viewing geometry, while historical OSM baselines carry uneven digitisation offsets) and **completing unmapped buildings** — without breaking persistent OSM identifiers or corrupting already accurate footprints.

| Paradigm | Offset Correction | Boundary Fidelity | Missing Completion | OSM ID Continuity |
| :--- | :---: | :---: | :---: | :---: |
| **Raw OSM** | No (retains base-map shifts) | Uneven across contributors | No (update lag & omissions) | Preserved (100%) |
| **Standalone Extraction (`SAM 3` / Seg)** | N/A (detached from prior map) | Shared ground-mapped instances (`SAM 3`) or image-only contours; no geometric revision of prior footprints | Yes (zero-shot / learned discovery) | Lost (no entity linkage) |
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

GAMOF is evaluated under a pre-registered protocol ([`configs/sam3_backbone/formal_v1.json`](configs/sam3_backbone/formal_v1.json)) across **three heterogeneous urban regions** — **Brooklyn**, **Dandong**, and **Guangzhou** (**153** formal evaluation 400 m ownership tiles: **120** in Brooklyn, **22** in Dandong, and **11** in Guangzhou; **22** evaluated methods and variants; **16** regional comparison methods). Every figure and table metric below is deterministically reproduced from the public data archive [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) via `Paper/scripts/reproduce_tables.py` and `Paper/scripts/build_qualitative_figures_20261006.py`.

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

- **$P_1$ cohort retention vs. fixed-pair tracking (Table 3 vs. Table 4):** In Table 3, **$P_1$ Retention (%)** is the proportion of reference buildings initially matched by `Raw OSM` ($P_1$) that remain matched ($\mathrm{IoU} \ge 0.5$) by **any prediction record** (existing or appended) in the final regional map, and **$P_1$ Mean IoU** averages matched IoU across all $P_1$ references while assigning `0` IoU to undetected $P_1$ references (e.g., Brooklyn GAMOF: `98.5%`, `0.7145`). By contrast, **Table 4** (in the collapsible section below) tracks each **fixed pre-update `Raw OSM`–reference pair** by persistent record identity, assigning `0` IoU only to deleted records while retaining post-update IoU even when it falls below `0.5` (e.g., Brooklyn GAMOF across `2151` fixed pairs: `0.7197`).
- **Reproduced prior-guided baselines:** `He et al.` in Tables 3–4 ([He et al., 2023](https://doi.org/10.3390/rs15051443), DOI: `10.3390/rs15051443`) and `Vargas-Munoz et al.` in Table 4 ([Vargas-Muñoz et al., 2019](https://doi.org/10.1016/j.isprsjprs.2018.11.010), DOI: `10.1016/j.isprsjprs.2018.11.010`) are independent reproductions implemented and executed by the GAMOF team on the same study tiles, ROIs, and evaluation protocol (see [`NOTICE.md`](NOTICE.md)).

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

Tracking every fixed pre-update `Raw OSM`–reference pair (`N`) by persistent record identity isolates per-record revision safety (`Mean IoU` assigns `0` to deleted records and retains actual post-update IoU on surviving records; `gain`: $\Delta\mathrm{IoU} \ge +0.05$; `loss`: $\Delta\mathrm{IoU} \le -0.05$ including deleted records; `He et al.` [[DOI: 10.3390/rs15051443](https://doi.org/10.3390/rs15051443)] and `Vargas-Munoz et al.` [[DOI: 10.1016/j.isprsjprs.2018.11.010](https://doi.org/10.1016/j.isprsjprs.2018.11.010)] are our team's reproductions under the shared protocol):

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
| **[Path B](#path-b-run-gamof-on-your-own-data)** | Update OSM footprints on your own region | CPU for geometry + CUDA GPU (`bf16`) for SAM 3 | VHR optical image (with RPCs) + metric DSM + OSM buildings + single-polygon ROI + per-tile `Dataset/truth/*.gpkg` (reference or same-CRS empty placeholder) + official `sam3.pt` | `preprocess/preprocessing.py`<br>`Code.experiments.sam3_backbone.*`<br>`run.py` |

### Environment Setup & Synthetic Smoke Tests

```bash
conda env create -f environment.yml
conda activate gamof
python -m unittest tests.test_public_smoke tests.test_preprocess_smoke
```

Verified with Python 3.11 and the package versions pinned in [`requirements.txt`](requirements.txt). Running SAM 3 native-instance extraction additionally requires an NVIDIA CUDA GPU (`bfloat16`) and [`requirements-sam3.txt`](requirements-sam3.txt).

---

## Path A: Reproduce Paper Figures and Tables

1. Download `GAMOF_public_data_v1.0.zip` from the GitHub release [`data-v1.0`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0) and unzip it to a directory outside the repository (set `DATA_ROOT` below to that unpacked directory). It contains:
   - the cleaned OSM extracts (`osm/`);
   - the saved ground-space predictions of all 22 compared methods for Brooklyn, Dandong, and Guangzhou (`predictions/`, 66 GeoPackages);
   - the processing-tile grid (a 400 m ownership grid with a 48 m context margin on each side, yielding 496 m × 496 m geometries in `tiles/*/processing_tiles.gpkg`) and tile metadata (`tiles/metadata_public.csv`, which indexes **182** tiles in total: the **153** formal evaluation tiles — **120** in Brooklyn, **22** in Dandong, and **11** in Guangzhou — plus the **29** Brooklyn `brooklyn_dev` calibration tiles excluded from formal evaluation);
   - the saved aggregate evaluation statistics (`formal_v1/`).

   `MANIFEST.csv` lists every file and `methods.csv` maps method IDs to the names used in the paper.

2. Rebuild Figs. 5, 6, 8, 9, and 11 from the repository root (in English with `--en-svg`, or in Chinese with `--zh3-svg`):

   ```bash
   DATA_ROOT="/path/to/GAMOF_public_data_v1.0"

   python Paper/scripts/build_qualitative_figures_20261006.py --en-svg \
       --data-root "$DATA_ROOT" --output figures_out/en

   python Paper/scripts/build_qualitative_figures_20261006.py --zh3-svg \
       --data-root "$DATA_ROOT" --output figures_out/zh
   ```

   Figs. 7 and 10 are skipped with a notice because they draw the licence-restricted orthophotos and reference annotations.

3. Recompute the numbers in main Tables 3–4 (and, if you have the manuscript table files locally, cross-check every SI aggregate table value):

   ```bash
   python Paper/scripts/reproduce_tables.py --data-root "$DATA_ROOT"

   # Optional: verify every SI table value against a local manuscript tables/ directory
   PAPER_TABLES="/path/to/manuscript/tables"
   python Paper/scripts/reproduce_tables.py --data-root "$DATA_ROOT" --paper-tables "$PAPER_TABLES"
   ```

The reference annotations cannot be redistributed. Path A therefore reproduces the figures and tables from the saved aggregate statistics; it does not re-score predictions against the reference. The saved prediction vectors under `"$DATA_ROOT/predictions/"` can be inspected directly, or optionally scored against your own same-extent metric-CRS reference footprints via [`Code/evaluate.py`](Code/evaluate.py) (`python run.py evaluate`):

```bash
# Optional: score a saved public prediction GeoPackage (e.g., Brooklyn GAMOF) against your own reference footprints
DATA_ROOT="/path/to/GAMOF_public_data_v1.0"
PRED_GPKG="$DATA_ROOT/predictions/Brooklyn/guarded_overlap.gpkg"
REF_GPKG="/path/to/brooklyn_reference.gpkg"
EVAL_OUT="figures_out/eval_brooklyn"

python run.py evaluate --prediction "$PRED_GPKG" --truth "$REF_GPKG" --output "$EVAL_OUT"
```

---

## Path B: Run GAMOF on Your Own Data

You need:
- an optical satellite image with embedded RPC metadata;
- a DSM over the same area (GeoTIFF, metric CRS);
- OSM buildings (`.osm`/`.pbf` or any vector file);
- a single-polygon ROI;
- a per-tile `Dataset/truth/<tile_id>.gpkg` file (layer `buildings`, same metric CRS) **before launching Step 3** — unconditionally checked for file existence at startup by [`Code/experiment.py`](Code/experiment.py) (`dataset_tile`), even for inference-only geometry execution (place real reference footprints there if available, or create a same-CRS empty polygon placeholder as shown in Step 1).

1. **Tiles & required `Dataset/truth/<tile_id>.gpkg` setup.** Build the 400 m ownership tiles with a 48 m processing context:

   ```bash
   python preprocess/preprocessing.py --output Dataset --region MyCity --prefix mc \
       --crs EPSG:32650 --image scene.tif --dsm dsm.tif --osm buildings.osm --roi roi.gpkg
   ```

   This writes `Dataset/metadata.csv`, `Dataset/regions/MyCity/`, `Dataset/ownership.gpkg`, and per-tile `image.tif`, `dsm.tif`, `osm.gpkg`, `ownership.gpkg`, `coverage.gpkg`, and `processing_extent.gpkg` (optional `--bands` selects 1-based image bands; optional `--dev-fraction` creates a deterministic contiguous grid-band dev/test split, set to `0.20` for one region in the paper). The code follows the paper's workspace layout: run commands from the repository root, with `Dataset/` at the root.

   **Startup prerequisite (`Dataset/truth/<tile_id>.gpkg`):** `preprocess/preprocessing.py` does not create `Dataset/truth/`, whereas [`Code/experiments/sam3_backbone/run_cached_tile.py`](Code/experiments/sam3_backbone/run_cached_tile.py) invokes [`Code/experiment.py`](Code/experiment.py) (`dataset_tile`), which unconditionally checks that `Dataset/truth/<tile_id>.gpkg` (e.g., `Dataset/truth/mc_001.gpkg`, layer `buildings`, same metric CRS) exists before starting Step 3 — even though Step 3 never reads truth labels during geometry updating.
   - **If you have reference footprints:** save the reference polygons for each tile to its own `Dataset/truth/<tile_id>.gpkg` (layer `buildings`, matching `--crs`).
   - **If running inference-only without ground truth:** create a same-CRS empty polygon GeoPackage placeholder per tile so Step 3 runs end-to-end without reference data:

     ```bash
     python -c '
     from pathlib import Path
     import geopandas as gpd, pandas as pd
     for row in pd.read_csv("Dataset/metadata.csv", dtype=str).itertuples():
         out = Path("Dataset/truth") / f"{row.tile_id}.gpkg"
         out.parent.mkdir(parents=True, exist_ok=True)
         if not out.exists():
             gpd.GeoDataFrame({"building_id": pd.Series(dtype="str")}, geometry=gpd.GeoSeries([], crs=row.crs), crs=row.crs).to_file(out, layer="buildings", driver="GPKG", geometry_type="Polygon")
     '
     ```

2. **SAM 3 native instances.**
   - Install SAM 3 at the pinned commit (`2345a4ad109ac29c569da749c91d84f10dc08c40`; see [`requirements-sam3.txt`](requirements-sam3.txt)).
   - Obtain the official `sam3.pt` checkpoint from Meta through the official SAM 3 repository (<https://github.com/facebookresearch/sam3>). Access must be requested there; no weights are distributed here.
   - Run, for each tile:

     ```bash
     SAM3_REPO="/path/to/sam3"
     SAM3_CKPT="/path/to/sam3.pt"
     CACHE_ROOT="results/20261206_native_cache"

     python -m Code.experiments.sam3_backbone.produce_native_cache \
         --sam3-repo "$SAM3_REPO" --checkpoint "$SAM3_CKPT" \
         --tile mc_001 --output-root "$CACHE_ROOT"
     ```

   The prompt (`building`), confidence threshold (`0.5`), and the `512` px / `384` px stride window protocol are fixed in the code.

3. **GAMOF per-tile geometry execution (custom-data runner vs. paper formal protocol).** Run each tile on its cache via the per-tile executor:

   ```bash
   GAMOF_OUT="results/20261206_gamof_tiles"

   python -m Code.experiments.sam3_backbone.run_cached_tile \
       --tile mc_001 --cache "$CACHE_ROOT/mc_001/cache.json" \
       --output-root "$GAMOF_OUT" --phase test
   ```

   - **What `run_cached_tile` executes (per-tile custom-data entry point above):** [`Code/experiments/sam3_backbone/run_cached_tile.py`](Code/experiments/sam3_backbone/run_cached_tile.py) loads base scientific parameters from [`configs/sam3_backbone/M1_pipeline_config.json`](configs/sam3_backbone/M1_pipeline_config.json) with `--variant full` and `--mapping-policy reject_invalid` by default, retains DL candidate quality filtering (`dl.quality_filter.enabled = true`) and post-ACM boundary regularisation (`acm.regularization_enabled = true`), and uses `--phase test` only for split checking (reserving `--phase development` for the 29 `brooklyn_dev` calibration tiles) and phase metadata tagging. **It does not call `formal_v1.py::job_configuration`.**
   - **How the paper's locked benchmark (`guarded_overlap`) differs:** The formal benchmark reported in the paper is executed through [`Code/experiments/sam3_backbone/formal_v1.py`](Code/experiments/sam3_backbone/formal_v1.py) (`--protocol configs/sam3_backbone/formal_v1.json`). Its `formal_v1.py::job_configuration` starts from the same `M1_pipeline_config.json` base but applies explicit formal overrides not enabled by default in `run_cached_tile`:
     1. uses `--mapping-policy coherent_roof_fallback_v1`;
     2. loads the locked regional candidate append whitelist (`native_append_whitelist.json`) and one-to-one overlap-replacement alternatives (`alternatives.json` → `acm.native_instance_alternatives`);
     3. enables native-instance safety checks (`native_safety`, `alignment.native_safety`, `acm.native_safety_enabled`), restricts rigid and contour updates to existing OSM footprints (`geometry_update_existing_only = true`, `deformation_existing_only = true`), and preserves all footprints on height-support failure (`preserve_all_on_support_failure = true`);
     4. disables the legacy DL quality filter (`dl.quality_filter.enabled = false`) and disables post-ACM boundary regularisation (`acm.regularization_enabled = false`).
   - **Verifiable custom-region outputs (per-tile GeoPackage level):** For an unregistered custom region such as `MyCity`, Path B's verifiable deliverables are the **per-tile GeoPackages** written under `"$GAMOF_OUT/mc_001/"` — primarily `"$GAMOF_OUT/mc_001/gamof_sam3_tile/buildings.gpkg"` (updated footprints, accompanied by `stages.gpkg` and `run.json`), alongside `"$GAMOF_OUT/mc_001/common/sam3_standalone.gpkg"`, `"$GAMOF_OUT/mc_001/common/osm_sam3_zero_overlap.gpkg"`, and `"$GAMOF_OUT/mc_001/status.json"` (`"state": "tile_development_complete"`). Note that [`Code/experiments/sam3_backbone/assemble_native_regions.py`](Code/experiments/sam3_backbone/assemble_native_regions.py) **cannot be applied directly to unregistered custom regions** (such as `MyCity`): its `--phase development` selects only `brooklyn_dev`, its `--phase test` enforces the fixed pre-registered regions and tile populations in [`configs/sam3_backbone/protocol_prospective_v1.json`](configs/sam3_backbone/protocol_prospective_v1.json), and full-route stitching requires per-tile runs already filtered by an upstream locked regional candidate whitelist (`--whitelist`).

4. **Standalone accuracy evaluation** (optional, on-demand via [`Code/evaluate.py`](Code/evaluate.py); run **only** when `Dataset/truth/mc_001.gpkg` holds real reference footprints rather than an inference-only empty placeholder):

   ```bash
   PRED_GPKG="$GAMOF_OUT/mc_001/gamof_sam3_tile/buildings.gpkg"
   REF_GPKG="Dataset/truth/mc_001.gpkg"

   python run.py evaluate --prediction "$PRED_GPKG" --truth "$REF_GPKG"
   ```

<details>
<summary><b>Pre-Registered Formal Protocol &amp; Environment Placeholders (<code>formal_v1.json</code>)</b></summary>

<br>

[`configs/sam3_backbone/formal_v1.json`](configs/sam3_backbone/formal_v1.json) is the pre-registered protocol of the paper's formal run: 153 tiles, 7 GAMOF routes, 22 compared methods, and the evaluation rules (paired with [`Code/experiments/sam3_backbone/formal_v1.py`](Code/experiments/sam3_backbone/formal_v1.py) for formal execution/assembly and [`Code/experiments/sam3_backbone/assemble_native_regions.py`](Code/experiments/sam3_backbone/assemble_native_regions.py) for shared-registry selection and owner-based stitching on `brooklyn_dev` or the fixed 153-tile benchmark regions). It is kept for transparency. Paths to intermediate artefacts that are not part of this repository have been replaced by environment-variable placeholders, which the protocol drivers expand at run time:

- `${GAMOF_SAM3_REPO}`, `${GAMOF_SAM3_CHECKPOINT}`, and `${GAMOF_EXTERNAL_ROOT}`;
- `${GAMOF_NATIVE_CACHE_ROOT}` (SAM 3 native caches), `${GAMOF_FORMAL_REGISTRY_ROOT}`, and `${GAMOF_DEVELOPMENT_REGISTRY_ROOT}` (common candidate registries);
- `${GAMOF_LOCK_SOURCE_CONFIGURATION}`, the development job configuration that the formal run's scientific settings were locked against. The settings themselves are defined in code by [`configs/sam3_backbone/M1_pipeline_config.json`](configs/sam3_backbone/M1_pipeline_config.json) together with the formal overrides in `Code/experiments/sam3_backbone/formal_v1.py::job_configuration`;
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
>   - **Public data archive [`GAMOF_public_data_v1.0.zip`](https://github.com/Qua-Drant/GAMOF/releases/tag/data-v1.0)** — released under the **Open Database License (ODbL) 1.0** ([NOTICE.md](NOTICE.md); © OpenStreetMap contributors), containing cleaned OSM building extracts (retrieved `2026-03-22`), sanitised ground-space predictions for all 22 evaluated methods across Brooklyn, Dandong, and Guangzhou, unclipped 496 m × 496 m processing geometries in `tiles/*/processing_tiles.gpkg` (400 m ownership grid with a 48 m context margin on each side), and aggregate evaluation statistics.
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
