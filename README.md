# GAMOF

**GAMOF: A Geometry-Aware Multimodal Optimisation Framework for Updating Open-Source Building Footprints**

Yujia Feng, Yingdong Pi, Xu Huang

GAMOF revises and completes OpenStreetMap (OSM) building footprints from very-high-resolution
satellite imagery with rational polynomial coefficients (RPCs) and a digital surface model (DSM).
It registers each OSM footprint to roof evidence (rigid search with neighbourhood consensus),
refines its contour with a guarded active-contour step, and adds missing buildings from
SAM 3 native instances while keeping the identity and ownership of the existing records.

This repository holds the source code, the frozen protocol configurations, and scripts that
reproduce the paper's figures and tables from the public data package.

## Repository layout

```text
Code/                       GAMOF implementation (registration, refinement, fusion, evaluation)
  experiments/sam3_backbone/  SAM 3 extraction, tile runner, regional assembly, paper protocol drivers
configs/sam3_backbone/      Frozen, pre-registered protocol configurations (formal_v1.json = paper run)
preprocess/                 Build 400 m tiles from your own image (RPC) + DSM + OSM + ROI
Paper/scripts/              Figure and table reproduction, evaluation modules used by the protocol
tests/                      Synthetic smoke tests (no restricted data needed)
run.py, aggregate_results.py  Command-line entry points
```

## Installation

```bash
conda env create -f environment.yml
conda activate gamof
python -m unittest tests.test_public_smoke tests.test_preprocess_smoke
```

Verified with Python 3.11 and the versions pinned in `requirements.txt`.
Running SAM 3 extraction also needs a CUDA GPU and `requirements-sam3.txt`.

## Path A — reproduce the paper's figures and tables without restricted data

1. Download `GAMOF_public_data_v1.0.zip` from the GitHub release `data-v1.0` and unzip it.
   It contains:
   - the cleaned OSM extracts;
   - the saved predictions of all 22 compared methods for Brooklyn, Dandong and Guangzhou;
   - the 400 m square processing-tile grid (`tiles/*/processing_tiles.gpkg`) and tile metadata;
   - the aggregate evaluation statistics.

   `MANIFEST.csv` lists every file and `methods.csv` maps method IDs to the names used in the paper.
2. Rebuild Figs. 5, 6, 8, 9 and 11:

   ```bash
   python Paper/scripts/build_qualitative_figures_20261006.py --en-svg \
       --data-root GAMOF_public_data_v1.0 --output figures_out
   ```

   Figs. 7 and 10 are skipped with a notice, because they draw the licence-restricted
   orthophotos and reference annotations.
3. Recompute the numbers in main Tables 3–4 (and, if you have the manuscript table files, the SI aggregate tables):

   ```bash
   python Paper/scripts/reproduce_tables.py --data-root GAMOF_public_data_v1.0
   python Paper/scripts/reproduce_tables.py --data-root GAMOF_public_data_v1.0 --paper-tables <manuscript>/tables
   ```

The reference annotations cannot be redistributed. Path A therefore reproduces the figures
and tables from the saved aggregate statistics; it does not re-score predictions against the
reference. The saved prediction vectors can be inspected, or scored against your own
references with `python run.py evaluate --prediction ... --truth ...`.

## Path B — run GAMOF on your own data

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

   This writes `Dataset/metadata.csv`, `Dataset/regions/<region>/`, and per-tile
   `image.tif`, `dsm.tif`, `osm.gpkg`, `ownership.gpkg`, `coverage.gpkg` and
   `processing_extent.gpkg`. The code follows the paper's workspace layout: run commands
   from the repository root, with `Dataset/` at the root. The tile runner also checks for a
   per-tile reference file `Dataset/truth/<tile_id>.gpkg` (layer `buildings`). If you have
   reference footprints, put them there; they are used only for evaluation.
2. **SAM 3 native instances.**
   - Install SAM 3 at the pinned commit (see `requirements-sam3.txt`).
   - Obtain the official `sam3.pt` checkpoint from Meta through the official SAM 3 repository
     (<https://github.com/facebookresearch/sam3>). Access must be requested there; no weights
     are distributed here.
   - Run, for each tile:

     ```bash
     python -m Code.experiments.sam3_backbone.produce_native_cache \
         --sam3-repo <sam3 checkout> --checkpoint <sam3.pt> --tile mc_001 --output-root results/<date>_native_cache
     ```

   The prompt (`building`), confidence threshold (0.5) and the 512 px / 384 px stride
   window protocol are fixed in the code.
3. **GAMOF geometry stages.** Run each tile on its cache:

   ```bash
   python -m Code.experiments.sam3_backbone.run_cached_tile --tile mc_001 \
       --cache results/<date>_native_cache/mc_001/cache.json --output-root results/<date>_gamof --phase test
   ```

   - The scientific base parameters are in `configs/sam3_backbone/M1_pipeline_config.json`.
   - The paper's locked `guarded_overlap` overrides (consensus on, guarded contour deformation
     on existing footprints, overlap-replacement alternatives, no boundary regularisation) are
     applied in code by `Code/experiments/sam3_backbone/formal_v1.py::job_configuration`.
   - `Code/experiments/sam3_backbone/assemble_native_regions.py` performs owner-based regional
     assembly.
4. **Evaluation** (optional, needs reference footprints):

   ```bash
   python run.py evaluate --prediction <buildings.gpkg> --truth <reference.gpkg>
   ```

### Paper protocol record

`configs/sam3_backbone/formal_v1.json` is the pre-registered protocol of the paper's formal
run: 153 tiles, 7 GAMOF routes, 22 compared methods and the evaluation rules. It is kept for
transparency. Paths to intermediate artefacts that are not part of this repository have
been replaced by environment-variable placeholders, which the protocol drivers expand at
run time:
- `${GAMOF_SAM3_REPO}`, `${GAMOF_SAM3_CHECKPOINT}` and `${GAMOF_EXTERNAL_ROOT}`;
- `${GAMOF_NATIVE_CACHE_ROOT}` (SAM 3 native caches), `${GAMOF_FORMAL_REGISTRY_ROOT}` and
  `${GAMOF_DEVELOPMENT_REGISTRY_ROOT}` (common candidate registries);
- `${GAMOF_LOCK_SOURCE_CONFIGURATION}`, the development job configuration that the formal
  run's scientific settings were locked against. The settings themselves are reproduced in
  code by `configs/sam3_backbone/M1_pipeline_config.json` plus the overrides in
  `Code/experiments/sam3_backbone/formal_v1.py::job_configuration`;
- `GAMOF_RECORDED_WORKSPACE_ROOTS`, an environment variable read by
  `evaluate_formal_v1.py` (`;`-separated) when it re-reads saved records.

All scientific parameters and thresholds in the protocol files are unchanged.

Re-executing this protocol needs the licence-restricted inputs.

## Data availability

- **Public:**
  - extracted OSM data (© OpenStreetMap contributors, ODbL 1.0);
  - saved prediction results and aggregate statistics (release `data-v1.0`);
  - this source code (MIT).
- **Licence-restricted (not distributed):**
  - raw satellite imagery;
  - SSR-reconstructed DSMs;
  - provider-produced reference annotations, including any per-object link to them.

See `NOTICE.md` for attribution, OSM retrieval details and the licences of third-party method outputs.

## Citation

```bibtex
@article{gamof,
  title  = {GAMOF: A Geometry-Aware Multimodal Optimisation Framework for Updating Open-Source Building Footprints},
  author = {Feng, Yujia and Pi, Yingdong and Huang, Xu},
  note   = {BibTeX entry to be updated upon publication}
}
```

## License

Code: MIT (`LICENSE`). Data package: ODbL 1.0 (`NOTICE.md`).
