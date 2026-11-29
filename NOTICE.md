# NOTICE

## Source code

The GAMOF source code in this repository is released under the MIT License (see `LICENSE`).

## Public data package (`GAMOF_public_data_v1.0.zip`)

The data package distributed with the `data-v1.0` release is made available under the
**Open Database License (ODbL) 1.0** (<https://opendatacommons.org/licenses/odbl/1-0/>),
because it contains and is derived from OpenStreetMap data.

**© OpenStreetMap contributors, ODbL 1.0.** OpenStreetMap data are available from
<https://www.openstreetmap.org/copyright>.

OSM building footprints were retrieved on **2026-03-22**:

| Region    | Retrieval interface |
|-----------|---------------------|
| Brooklyn  | Overpass API        |
| Dandong   | OSM API             |
| Guangzhou | OSM API             |

The extracts were cleaned (geometry repair, part grouping, internal identifiers such as
`BK_OSM_000001`) as described in the paper. Every prediction layer that keeps or edits OSM
footprints is a derivative database of OpenStreetMap and is shared under the same licence.

The study-area tiling is distributed only as the square 400 m processing-tile grid
(`tiles/*/processing_tiles.gpkg`) with tile metadata (`tiles/metadata_public.csv`).

### Predictions from external comparison methods

The package also contains saved outputs of external methods that we ran ourselves on the
study tiles for comparison: RSBuilding, SkySense-O, CBR-Net, HD-Net, HiSup, DeepLabV3+,
U-Net, FFL (Frame Field Learning), PolyWorld, OSM + RSBuilding, and our reproductions of
He et al. (2023) and Vargas-Muñoz et al. (2019). These vectors are released only so that
the paper's comparisons can be checked. The methods, implementations and pretrained weights
belong to their original authors and are covered by their original licences. Consult and
follow those licences before using these outputs for anything else, and cite the original
publications.

SAM 3 (Meta) is used through its official repository and checkpoint under the SAM License.
No SAM 3 code or weights are redistributed here.

## Data that is not distributed

Raw commercial satellite imagery, the SSR-reconstructed DSMs and the provider-produced
reference annotations are restricted by data-provider licences and are **not** included,
in either the repository or the data package. Neither is any per-object link to the
reference annotations, the evaluation ROI taken from the reference data package, or any
ROI-clipped grid layer derived from it.
