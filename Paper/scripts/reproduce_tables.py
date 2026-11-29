"""Recompute the numbers of the paper's main Tables 3-4 and SI aggregate tables from the public data package.

Only saved aggregate statistics are read; no inference, geometry optimisation, matching or
evaluation is run, and no licence-restricted data is needed.

    python Paper/scripts/reproduce_tables.py --data-root <GAMOF_public_data_v1.0> [--paper-tables <tables_dir>]

Without --paper-tables the recomputed rows are printed. With --paper-tables (the manuscript
``tables/`` directory) every printed number of each table row is compared with the recomputed
value at the number's own printed precision; the script exits non-zero on any mismatch.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

REGIONS = {'Brooklyn': 'Brooklyn', 'Dandong': 'DanDong', 'Guangzhou': 'GuangZhou'}
LABELS = {
    'Raw OSM': 'raw_osm', 'OSM + SAM 3': 'append', 'OSM + RSBuilding': 'osm_plus_rsbuilding', 'SAM 3': 'sam3_native',
    'RSBuilding': 'rsbuilding', 'SkySense-O': 'skysense_o', 'CBR-Net': 'cbrnet', 'HD-Net': 'hdnet', 'HiSup': 'hisup',
    'DeepLabV3+': 'deeplabv3plus', 'U-Net': 'unet', 'FFL': 'ffl', 'PolyWorld': 'polyworld',
    'He et al.': 'he2023_reproduction', 'Vargas-Munoz et al.': 'vargas2019_reproduction', 'GAMOF': 'guarded_overlap',
}
ABLATIONS = {'Without consensus': 'no_consensus', 'Without overlap replacement': 'no_overlap_alternative',
             'Without contour refinement': 'no_contour_deformation', 'Without DSM score': 'no_dsm_score',
             'SAM 3 boundary processing': 'native_boundary_descriptive', 'Variant A': 'single_prior_evidence_descriptive'}
PRIOR_METHODS = {'raw_osm', 'append', 'osm_plus_rsbuilding', 'he2023_reproduction', 'vargas2019_reproduction',
                 'guarded_overlap'}
NUMBER = re.compile(r'[-+]?\d+(?:\.\d+)?')


def clean(cell):
    cell = re.sub(r'\\(textbf|textit|mbox|scriptsize)\{?', '', cell)
    cell = cell.replace('$^{\\dagger}$', '').replace('$^\\dagger$', '').replace('\\~n', 'n').replace('(ours)', '')
    return re.sub(r'[{}$]', '', cell).strip()


def method_of(label):
    label = clean(label)
    for name, method in sorted(LABELS.items(), key=lambda item: -len(item[0])):
        if label == name or label.startswith(name + ' ') or (name.startswith('Vargas') and label.startswith('Vargas')):
            return method
    raise KeyError(label)


class Data:
    def __init__(self, root: Path):
        formal = root / 'formal_v1'
        self.summary = pd.read_csv(formal / 'summary/primary_single_instance.csv').set_index(['region', 'method'])
        cohort = pd.read_csv(formal / 'statistics_v1/cohort_metrics.csv')
        self.cohort = cohort.set_index(['region', 'method', 'table', 'metric'])['value']
        self.paired = pd.read_csv(formal / 'statistics_v1/paired_spatial_f1.csv').set_index(['region', 'comparator', 'metric'])
        grouping = pd.read_csv(formal / 'statistics_v1/reference_grouping_metrics.csv')
        self.grouping = grouping.set_index(['region', 'method', 'truth', 'prediction_view', 'metric'])

    def f1(self, region, method, metric):
        return float(self.summary.loc[(region, method), metric]) * 100

    def c(self, region, method, table, metric):
        return float(self.cohort.loc[(region, method, table, metric)])


# Each builder maps one parsed table row (list of cells) to the expected numbers in that row's data cells.
def regional_summary(data, region, cells):
    method = method_of(cells[0])
    values = [data.f1(region, method, m) for m in ('area_f1', 'object_f1', 'boundary_f1')]
    values += [data.c(region, method, 'T5', 'detection_rate') * 100,
               data.c(region, method, 'T5', 'mean_match_iou_zero_undetected')]
    return values


def regional_delta(data, region):
    return [data.f1(region, 'guarded_overlap', m) - data.f1(region, 'append', m)
            for m in ('area_f1', 'object_f1', 'boundary_f1')]


def correction(data, region, cells):
    method = method_of(cells[1])
    n = data.c(region, method, 'T3', 'fixed_pairs_n')
    gain = data.c(region, method, 'T3', 'material_gain_005_n')
    loss = data.c(region, method, 'T3', 'material_loss_005_including_deleted_n')
    return [n, data.c(region, method, 'T3', 'mean_final_iou_zero_deleted'),
            data.c(region, method, 'T3', 'deleted_identity_n'), data.c(region, method, 'T3', 'improved_n'),
            data.c(region, method, 'T3', 'degraded_including_deleted_n'), gain, gain / n * 100, loss, loss / n * 100,
            n - data.c(region, method, 'T3', 'fixed_gt_detected_any_source_n')]


def primary_regional(data, region, cells):
    method = method_of(cells[0])
    row = data.summary.loc[(region, method)]
    return [row.global_iou * 100, row.area_f1 * 100, row.object_precision * 100, row.object_recall * 100,
            row.object_f1 * 100, row.boundary_f1 * 100, row.n_final_unique, row.n_matched,
            data.c(region, method, 'T11', 'missing_recall_any_source') * 100]


def fixed_inventory(data, cells):
    method = method_of(cells[0])
    values = []
    for region in REGIONS.values():
        values += [data.c(region, method, 'T5', 'detected_any_source_n'),
                   data.c(region, method, 'T5', 'detection_rate') * 100,
                   data.c(region, method, 'T5', 'mean_match_iou_zero_undetected')]
    return values


def final_completion(data, region, cells):
    method = method_of(cells[1])
    any_source = data.c(region, method, 'T11', 'missing_recall_any_source') * 100
    if method not in PRIOR_METHODS:  # independent extractors: admission columns are inapplicable ('--')
        return [any_source]
    n_add = data.c(region, method, 'T6', 'new_identity_n')
    precision = [data.c(region, method, 'T6', 'new_all_reference_precision') * 100] if n_add else []
    return [n_add, *precision, data.c(region, method, 'T6', 'missing_recall_new_identity') * 100, any_source]


def ablation(data, region, cells):
    label = clean(cells[1])
    if label.startswith('GAMOF'):
        return [data.f1(region, 'guarded_overlap', m) for m in ('area_f1', 'object_f1', 'boundary_f1')]
    method = next(m for name, m in ABLATIONS.items() if label.startswith(name))
    values = []
    for metric in ('area_f1', 'object_f1', 'boundary_f1'):
        rec = data.paired.loc[(region, method, metric)]
        values += [-rec.delta_pp] + ([-rec.ci_high_pp, -rec.ci_low_pp] if pd.notna(rec.ci_low_pp) else [])
    return values


def truth_units(data, region, cells):
    truth = {'T_auto': 'T_auto', 'T_existing': 'T_existing', 'T_part': 'T_part'}[clean(cells[1]).replace('mathrm', '').replace('\\', '')]
    view = {'Single': 'single_instance', 'Grouped': 'geometry_grouped_v1'}[clean(cells[2])]
    g = data.grouping

    def value(method, metric):
        return float(g.loc[(region, method, truth, view, metric), 'value']) * 100

    n_gt = float(g.loc[(region, 'guarded_overlap', truth, view, 'object_f1'), 'n_gt'])
    gamof, sam3 = value('guarded_overlap', 'object_f1'), value('sam3_native', 'object_f1')
    return [n_gt, value('raw_osm', 'object_f1'), gamof, sam3, gamof - sam3,
            value('guarded_overlap', 'boundary_f1'), value('sam3_native', 'boundary_f1')]


TABLES = [
    # (label, relative tex path, kind)
    ('Table 3 (main): regional comparison', 'main_v2/regional_summary_en.tex', 'regional_summary'),
    ('Table 4 (main): fixed-pair revision', 'structure_revision_20261008/correction_en.tex', 'correction'),
    ('SI: Brooklyn regional metrics', 'thesis_revision_20261006/primary_regional_brooklyn_en.tex', 'primary:Brooklyn'),
    ('SI: Dandong regional metrics', 'thesis_revision_20261006/primary_regional_dandong_en.tex', 'primary:DanDong'),
    ('SI: Guangzhou regional metrics', 'thesis_revision_20261006/primary_regional_guangzhou_en.tex', 'primary:GuangZhou'),
    ('SI: fixed initial references (P1)', 'strengthening_20261007/fixed_inventory_en.tex', 'fixed_inventory'),
    ('SI: completion of missing references', 'revision_20261006/final_completion_en.tex', 'final_completion'),
    ('SI: ablation components', 'review_revision_20261007_v2/ablation_components_en.tex', 'ablation'),
    ('SI: reference units and grouping', 'thesis_revision_20261006/final_truth_units_en.tex', 'truth_units'),
]


def table_rows(path):
    rows = []
    for line in path.read_text(encoding='utf8').splitlines():
        line = line.strip()
        if line.startswith('\\multicolumn') and re.search(r'\\textit\{(Brooklyn|Dandong|Guangzhou)\}', line):
            rows.append([line])
        elif ' & ' in line and line.endswith('\\\\') and not line.startswith(('%', 'Method', 'Region', 'Family', '&')):
            rows.append([cell.strip() for cell in line[:-2].split(' & ')])
    return rows


def expected_rows(data, kind, rows):
    """Yield (row label, data cells, expected values) for each parsed data row."""
    region = None
    for cells in rows:
        head = clean(cells[0])
        if kind == 'regional_summary':
            if cells[0].startswith('\\multicolumn'):
                region = REGIONS[re.search(r'\\textit\{(\w+)\}', cells[0]).group(1)]
                continue
            if 'Delta' in cells[0]:
                yield f'{region} delta', cells[1:4], regional_delta(data, region)
                continue
            yield f'{region} {head}', cells[1:], regional_summary(data, region, cells)
        elif kind in ('correction', 'final_completion', 'ablation', 'truth_units'):
            region = REGIONS[head]
            builder = {'correction': correction, 'final_completion': final_completion,
                       'ablation': ablation, 'truth_units': truth_units}[kind]
            start = 3 if kind == 'truth_units' else 2
            yield f'{head} {" / ".join(clean(c) for c in cells[1:start])}', cells[start:], builder(data, region, cells)
        elif kind.startswith('primary:'):
            yield head, cells[1:], primary_regional(data, kind.split(':')[1], cells)
        elif kind == 'fixed_inventory':
            yield head, cells[1:], fixed_inventory(data, cells)


def compare(cells, values):
    tokens = NUMBER.findall(' '.join(clean(c) for c in cells))
    if len(tokens) != len(values):
        return False, f'{len(tokens)} printed numbers vs {len(values)} recomputed'
    for token, value in zip(tokens, values):
        digits = len(token.split('.')[1]) if '.' in token else 0
        printed = float(token)
        recomputed = round(float(value), digits)
        if abs(printed - recomputed) > 0.5 * 10 ** -digits + 1e-12 and not (printed == 0 and abs(recomputed) < 10 ** -digits):
            return False, f'printed {token} vs recomputed {value:.{digits + 2}f}'
    return True, ''


def print_defaults(data):
    """Print main Tables 3 and 4 in the paper's row order (no manuscript files needed)."""
    print('Table 3: Area F1 | Obj. F1 | BF1 (%) | P1 retention (%) | P1 mean IoU')
    for name, region in REGIONS.items():
        print(f'  {name}')
        for label in ('Raw OSM', 'OSM + SAM 3', 'SAM 3', 'He et al.', 'GAMOF'):
            values = regional_summary(data, region, [label])
            print(f'    {label:<14}' + ''.join(f'{v:>9.2f}' for v in values[:3]) + f'{values[3]:>9.1f}{values[4]:>9.4f}')
        print(f'    {"Delta":<14}' + ''.join(f'{v:>+9.2f}' for v in regional_delta(data, region)))
    print('\nTable 4: N | mean IoU | deleted | improved | degraded | gain n (%) | loss n (%) | undetected')
    for name, region in REGIONS.items():
        for label in ('Raw OSM', 'He et al.', 'Vargas-Munoz et al.', 'GAMOF'):
            v = correction(data, region, [name, label])
            print(f'  {name:<10}{label:<21}{v[0]:>6.0f}{v[1]:>8.4f}{v[2]:>6.0f}{v[3]:>6.0f}{v[4]:>6.0f}'
                  f'{v[5]:>6.0f} ({v[6]:.1f}){v[7]:>6.0f} ({v[8]:.1f}){v[9]:>6.0f}')
    print('\nPass --paper-tables <manuscript tables/ directory> to check every SI table value as well.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, required=True, help='Unpacked GAMOF_public_data_v1.0 directory')
    parser.add_argument('--paper-tables', type=Path, help='Manuscript tables/ directory to compare against')
    args = parser.parse_args(argv)
    data = Data(args.data_root)
    if args.paper_tables is None:
        print_defaults(data)
        return 0
    failures = total = 0
    for label, relative, kind in TABLES:
        print(f'\n== {label}')
        path = args.paper_tables / relative if args.paper_tables else None
        if path is None or not path.is_file():
            print(f'   (table file not available: {relative}; values printed without comparison)')
            continue
        for name, cells, values in expected_rows(data, kind, table_rows(path)):
            ok, message = compare(cells, values)
            total += 1
            failures += not ok
            shown = ', '.join(f'{v:.4f}'.rstrip('0').rstrip('.') for v in values)
            print(f'   [{"OK" if ok else "MISMATCH"}] {name}: {shown}' + (f'  <-- {message}' if message else ''))
    if args.paper_tables is not None:
        print(f'\nCompared {total} table rows: {total - failures} match, {failures} mismatch.')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
