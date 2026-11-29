"""Verified bilingual publication tables from the complete transfer package.

This script formats existing exported results. It does not run model inference,
training, regional evaluation, or resampling, and all experiment inputs are read-only.
"""
from __future__ import annotations
import json
import re
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

def _metadata_file(path):
    path = Path(path)
    if path.exists():
        return path
    old = path.with_name(path.name.replace('_metadata.json', '_audit.json'))
    if old.exists():
        return old
    old = path.with_name(path.name.replace('_metadata.json', '_audit_manifest.json'))
    return old if old.exists() else path
ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'Archive/external_experiment_transfer_20261005'
INPUT = BUNDLE / 'external_comparison/final_handoff_20261004'
OUT = ROOT / 'Paper/GAMOF_Builiding/figs/external_v2_20261005'
FROZEN = ROOT / 'results/M1_final_20260930'
REGIONS = ['Brooklyn', 'DanDong', 'GuangZhou']
STEMS = ['brooklyn', 'dandong', 'guangzhou']
NAMES = {'en': ['Brooklyn', 'Dandong', 'Guangzhou'], 'zh': ['布鲁克林', '丹东', '广州']}
METRICS = ['area_precision', 'area_recall', 'area_f1', 'global_iou', 'object_precision', 'object_recall', 'object_f1']
METHODS = ['M0', 'M1_final', 'rsbuilding', 'sam3', 'skysense_o', 'cbrnet', 'hdnet', 'hisup', 'deeplabv3plus', 'unet', 'ffl', 'polyworld', 'he2023_reproduction', 'vargas2019_reproduction']
LABEL = dict(zip(METHODS, ['M0', 'GAMOF', 'RSBuilding', 'SAM3', 'SkySense-O', 'CBRNet', 'HD-Net', 'HiSup', 'DeepLabV3+', 'U-Net', 'FFL', 'PolyWorld', 'He et al.$^{\\dagger}$', 'Vargas et al.$^{\\dagger}$']))
DATA_FILES = ['primary_macro.csv', 'primary_regional.csv', 'all_regions_all_truth.csv', 'macro_all_truth.csv', 'fixed_correction.csv', 'fixed_missing.csv', 'matched_geometry_all_truth.csv', 'paired_spatial_intervals.csv']

def value(x, *, percent=False, places=2):
    return 'N/A' if pd.isna(x) else f'{float(x) * (100 if percent else 1):.{places}f}'

def best(x, maximum, *, percent=False, places=2):
    text = value(x, percent=percent, places=places)
    return '\\textbf{' + text + '}' if np.isclose(float(x), float(maximum), atol=1e-12, rtol=0) else text

def audit_inputs():
    gpkg_checks = []
    for path in sorted(BUNDLE.rglob('*.gpkg')):
        connection = sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True)
        integrity = connection.execute('PRAGMA integrity_check').fetchone()[0]
        layers = []
        for table, crs in connection.execute("SELECT table_name,srs_id FROM gpkg_contents WHERE data_type='features'").fetchall():
            count = connection.execute('SELECT count(*) FROM "' + table.replace('"', '""') + '"').fetchone()[0]
            layers.append({'layer': table, 'srs_id': crs, 'raw_feature_count': count})
        connection.close()
        if integrity != 'ok':
            raise ValueError(f'Invalid SQLite integrity: {path}')
        gpkg_checks.append({'path': path.relative_to(BUNDLE).as_posix(), 'size_bytes': path.stat().st_size, 'integrity': integrity, 'layers': layers})
    external = [p for p in gpkg_checks if p['path'].startswith('external_comparison/')]
    if len(gpkg_checks) != 48 or len(external) != 36:
        raise ValueError('Expected 48 GPKGs and 36 external regional outputs.')
    scope = json.loads(_metadata_file(INPUT / 'final_scope.json').read_text(encoding='utf-8'))
    if set(scope['active_methods']['A'] + scope['active_methods']['B'] + ['M0', 'M1_final']) != set(METHODS):
        raise ValueError('Method scope mismatch.')
    checks = {}
    data = {name[:-4]: pd.read_csv(INPUT / name) for name in DATA_FILES}
    all_regions = data['all_regions_all_truth']
    if len(all_regions) != 126 or len(data['primary_regional']) != 42 or len(data['primary_macro']) != 14:
        raise ValueError('Unexpected result-row counts.')
    json_checks, instance_checks = ([], [])
    fields = METRICS + ['n_gt', 'n_final_unique', 'n_matched', 'n_fp', 'n_fn', 'tp_area', 'fp_area', 'fn_area']
    for _, row in all_regions.iterrows():
        path = BUNDLE / row['source']
        record = json.loads(_metadata_file(path).read_text(encoding='utf-8'))
        for key in fields:
            if not np.isclose(float(row[key]), float(record[key]), atol=1e-10, rtol=1e-12):
                raise ValueError(f'Underlying JSON mismatch: {path}, {key}')
        instances = path.with_name(path.name.replace('_metrics.json', '_instances.csv'))
        statuses = pd.read_csv(instances).object_status.value_counts().to_dict()
        for key, status in [('n_matched', 'TP'), ('n_fp', 'FP'), ('n_fn', 'FN')]:
            if int(row[key]) != int(statuses.get(status, 0)):
                raise ValueError(f'Instance denominator mismatch: {instances}, {status}')
        json_checks.append({'path': path.relative_to(BUNDLE).as_posix(), 'fields_checked': fields})
        instance_checks.append({'path': instances.relative_to(BUNDLE).as_posix(), 'statuses': statuses})
    means = data['primary_regional'].groupby('method')[METRICS].mean()
    reported = data['primary_macro'].set_index('method')[METRICS].loc[means.index]
    if not np.allclose(means.to_numpy(), reported.to_numpy(), atol=1e-12, rtol=1e-12):
        raise ValueError('Equal-region means disagree.')
    supplemental_paths = [FROZEN / 'tables/test/fixed_correction_summary.csv', FROZEN / 'tables/test/completion_summary.csv', ROOT / 'results/study_20260929/tables/test/primary_region_metrics.csv']
    frozen_correction = pd.read_csv(supplemental_paths[0]).query("variant == 'M1_final'").set_index('region')
    fixed = data['fixed_correction'].set_index(['method', 'region'])
    frozen_completion = pd.read_csv(supplemental_paths[1]).query("variant == 'M1_final'").set_index('region')
    missing = data['fixed_missing'].set_index(['method', 'region'])
    for region in REGIONS:
        local, imported = (frozen_correction.loc[region], fixed.loc['M1_final', region])
        if int(local.n) != int(imported.fixed_pairs) or int(local.retained) != int(imported.fixed_pairs - imported.deleted_pairs):
            raise ValueError(f'Frozen correction denominator mismatch: {region}')
        if not np.isclose(local.mean_final_iou, imported.mean_iou, atol=1e-12, rtol=0):
            raise ValueError(f'Frozen correction mean mismatch: {region}')
        if not np.isclose(local.mean_baseline_iou, fixed.loc[('M0', region), 'mean_iou'], atol=1e-12, rtol=0):
            raise ValueError(f'Frozen baseline correction mean mismatch: {region}')
        local, imported = (frozen_completion.loc[region], missing.loc['M1_final', region])
        for local_key, imported_key in [('n_new', 'n_new'), ('n_missing_truth', 'fixed_missing_truth'), ('n_missing_recovered', 'fixed_missing_recovered')]:
            if int(local[local_key]) != int(imported[imported_key]):
                raise ValueError(f'Frozen completion denominator mismatch: {region}, {local_key}')
        if not np.isclose(local.new_precision, float(imported.new_object_precision), atol=1e-12, rtol=0):
            raise ValueError(f'Frozen completion precision mismatch: {region}')
    return (data, {'operation': 'Read-only package verification and CSV-to-TeX publication formatting.', 'gpkg_count': len(gpkg_checks), 'feature_layer_count': sum((len(p['layers']) for p in gpkg_checks)), 'external_regional_gpkg_count': len(external), 'external_nonempty_feature_layers': sum((q['raw_feature_count'] > 0 for p in external for q in p['layers'])), 'gpkg_integrity_checks': gpkg_checks, 'formal_scope': scope, 'underlying_metric_json_checks': json_checks, 'underlying_instance_csv_checks': instance_checks, 'frozen_summary_comparison_to_imported_cohorts': 'pass for all three regions', 'primary_equal_mean_max_abs_error': float(np.max(np.abs(means.to_numpy() - reported.to_numpy()))), 'denominator_note': 'Raw GPKG counts include objects outside the evaluation ROI. Main tables use the archived n_final_unique/n_gt counts and regional metrics.', 'table_highlighting': 'Bold marks the largest unrounded metric within each region and comparison population. Counts and region-to-region magnitudes are not ranked.', 'undefined_values_policy': 'N/A retained; precision without admitted additions is not assigned zero.'})

def write_table(name, language, caption, label, alignment, headings, rows, *, wide=False, font=9, note='', comment=''):
    environment = 'table*' if wide else 'table'
    position = 'htb' if name in {'fixed_correction', 'fixed_missing', 'final_regularization', 'final_truth_units'} else 't'
    lines = ['% 由完整移交包既有结果生成；仅验证文件与数值，不执行实验。', '% ' + comment, f'\\begin{{{environment}}}[pos={position}]', '\\centering', '\\caption{' + caption + '}', '\\label{' + label + '}', '\\begingroup', f'\\fontsize{{{font}}}{{{font * 1.18:.2f}}}\\selectfont', '\\setlength{\\tabcolsep}{1.6pt}', '\\renewcommand{\\arraystretch}{1.08}', '\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}' + alignment + '@{}}', '\\toprule', *headings, '\\midrule', *rows, '\\bottomrule', '\\end{tabular*}']
    if note:
        lines += ['\\par\\vspace{2pt}', '{\\fontsize{7}{8.2}\\selectfont ' + note + '\\par}']
    lines += ['\\endgroup', f'\\end{{{environment}}}', '']
    (OUT / f'{name}_{language}.tex').write_text('\n'.join(lines), encoding='utf-8')

def method_rows(cells):
    lines = []
    for i, method in enumerate(METHODS):
        if i in [2, 12]:
            lines.append('\\addlinespace[2pt]')
        lines.append(' & '.join(cells[method]) + '\\\\')
    return lines

def regional_tables(data, language):
    en = language == 'en'
    selected = ['global_iou', 'area_f1', 'object_precision', 'object_recall', 'object_f1']
    note = 'Bold: best per column. M0: raw OSM. $^{\\dagger}$ Independent reproduction.' if en else '粗体：各列最优。M0：原始OSM。$^{\\dagger}$ 独立复现。'
    for region, stem, display in zip(REGIONS, STEMS, NAMES[language]):
        frame = data['primary_regional'].query('region == @region').set_index('method')
        maxima = frame[selected].max()
        cells = {method: [LABEL[method]] + [best(frame.at[method, key], maxima[key], percent=True) for key in selected] for method in METHODS}
        headings = [('Method' if en else '方法') + ' & \\multicolumn{2}{c}{' + ('Area' if en else '面积') + '} & \\multicolumn{3}{c}{' + ('Object' if en else '对象') + '}\\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}', ' & IoU & F1 & P & R & F1\\\\']
        write_table('primary_regional_' + stem, language, f'Comparison in {display} (\\%).' if en else f'{display}的定量比较（\\%）。', 'tab:external_' + stem, 'lrrrrr', headings, method_rows(cells), note=note, comment='每一指标来自对应地区T_auto拼接地图；粗体按未舍入值比较十四种方法。')
        cells = {method: [LABEL[method]] + [best(frame.at[method, key], frame[key].max(), percent=True) for key in METRICS] + [str(int(frame.at[method, key])) for key in ['n_matched', 'n_fp', 'n_fn']] for method in METHODS}
        headings = [('Method' if en else '方法') + ' & \\multicolumn{4}{c}{' + ('Area (\\%)' if en else '面积（\\%）') + '} & \\multicolumn{3}{c}{' + ('Object (\\%)' if en else '对象（\\%）') + '} & TP & FP & FN\\\\', '\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}', ' & P & R & F1 & IoU & P & R & F1 & & & \\\\']
        write_table('full_regional_' + stem, language, f'Full regional results in {display}.' if en else f'{display}的完整地区结果。', 'tab:external_full_' + stem, 'lrrrrrrrrrr', headings, method_rows(cells), wide=True, font=8.5, note=note)

def cohort_tables(data, language):
    en = language == 'en'
    correction = data['fixed_correction'].set_index(['method', 'region'])
    subset = ['M0', 'M1_final', 'he2023_reproduction', 'vargas2019_reproduction']
    lines = []
    for method in subset:
        cells = [LABEL[method]]
        for region in REGIONS:
            q = correction.loc[method, region]
            maximum = correction.loc[(slice(None), region), 'mean_iou'].max()
            cells += [best(q.mean_iou, maximum, places=4), str(int(q.deleted_pairs))]
        lines.append(' & '.join(cells) + '\\\\')
    headings = [('Method' if en else '方法') + ' & ' + ' & '.join(('\\multicolumn{2}{c}{' + display + f' ($n={n}$)' + '}' for display, n in zip(NAMES[language], [2151, 12, 51]))) + '\\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}', ' & ' + ' & '.join(['IoU & ' + ('Deleted' if en else '删除')] * 3) + '\\\\']
    write_table('supplemental_fixed_correction', language, 'Correction of fixed OSM pairs.' if en else '固定OSM配对的校正结果。', 'tab:external_supplemental_fixed_correction', 'lrrrrrr', headings, lines, wide=True, note='Bold: best IoU per region; deleted pairs retain zero IoU.' if en else '粗体：各地区最优IoU；删除配对以零IoU保留。', comment='固定原始匹配身份；每地区在四种可比的先验更新方法中标记最大IoU。')
    compact_rows = []
    for method in subset:
        cells = [LABEL[method]]
        for region in REGIONS:
            q = correction.loc[method, region]
            maximum = correction.loc[(slice(None), region), 'mean_iou'].max()
            cells.append(best(q.mean_iou, maximum, places=4) + f' ({int(q.deleted_pairs)})')
        compact_rows.append(' & '.join(cells) + '\\\\')
    write_table('fixed_correction', language, 'Correction of fixed OSM pairs.' if en else '固定OSM配对的校正结果。', 'tab:external_fixed_correction', 'lccc', [('Method' if en else '方法') + ' & ' + ' & '.join(NAMES[language]) + '\\\\'], compact_rows, font=8.5, note='Cells: mean IoU (deleted); pairs: 2,151/12/51. Bold: best IoU.' if en else '单元格：平均IoU（删除数）；配对数：2,151/12/51。粗体：最优IoU。', comment='合并均值与删除计数，保留原始固定分母及全部数值；删除配对保留零IoU。')
    missing = data['fixed_missing'].set_index(['method', 'region'])
    cells = {}
    for method in METHODS:
        row = [LABEL[method]]
        for region in REGIONS:
            q = missing.loc[method, region]
            text = f'{int(q.fixed_missing_recovered)} ({value(q.missing_recall, percent=True)})'
            maximum = missing.loc[(slice(None), region), 'missing_recall'].max()
            row.append('\\textbf{' + text + '}' if np.isclose(q.missing_recall, maximum, atol=1e-12, rtol=0) else text)
        cells[method] = row
    write_table('fixed_missing', language, 'Recovery of missing reference buildings.' if en else '缺失参考建筑的恢复情况。', 'tab:external_fixed_missing', 'lccc', [('Method' if en else '方法') + ' & ' + ' & '.join(NAMES[language]) + '\\\\'], method_rows(cells), font=8.5, note='Cells: recovered (recall, \\%); cohort sizes: 409/588/111. Bold: highest recall.' if en else '单元格：恢复数（召回，\\%）；队列大小：409/588/111。粗体：最高召回。', comment='A类为全量提取输出对相同缺失队列的覆盖；M0/GAMOF/B类使用相同固定缺失身份。')

def protocol_table(language):
    en = language == 'en'
    implementations = ['Existing OSM inventory', 'OSM + RSBuilding', 'Author checkpoint', 'Official pretrained checkpoint', 'Official pretrained checkpoint', 'Author network; ImageNet initialisation', 'Author checkpoint', 'Author checkpoint', 'VainF; ImageNet initialisation', 'Luo-Z13; random initialisation', 'Author network and polygonisation', 'Author checkpoint and polygonisation', 'Independent registration reproduction', 'Independent CNN/MRF reproduction'] if en else ['既有OSM清单', 'OSM + RSBuilding', '作者发布权重', '官方预训练权重', '官方预训练权重', '作者网络；ImageNet初始化', '作者发布权重', '作者发布权重', 'VainF；ImageNet初始化', 'Luo-Z13；随机初始化', '作者网络与多边形生成', '作者权重与多边形生成', '配准部分独立复现', 'CNN/MRF独立复现']
    domains = ['OSM map prior', 'OSM prior; WHU extraction model', 'WHU', 'Zero-shot transfer', 'Zero-shot transfer', 'WHU train/validation', 'WHU', 'Inria', 'WHU train/validation', 'WHU train/validation', 'Inria', 'CrowdAI', 'OSM prior; no neural training', 'WHU train/validation'] if en else ['OSM地图先验', 'OSM先验；WHU提取模型', 'WHU', '零样本迁移', '零样本迁移', 'WHU训练/验证', 'WHU', 'Inria', 'WHU训练/验证', 'WHU训练/验证', 'Inria', 'CrowdAI', 'OSM先验；无需神经网络训练', 'WHU训练/验证']
    cells = {method: [LABEL[method], implementations[i], domains[i]] for i, method in enumerate(METHODS)}
    write_table('protocol', language, 'Comparison methods and model sources.' if en else '对比方法与模型来源。', 'tab:external_protocol', 'p{0.22\\linewidth}p{0.39\\linewidth}p{0.34\\linewidth}', ['Method & Implementation / weights & Training domain / transfer\\\\' if en else '方法 & 实现/权重 & 训练数据域/迁移方式\\\\'], method_rows(cells), wide=True, note='$^{\\dagger}$ Independent paper reproduction.' if en else '$^{\\dagger}$ 独立论文复现。', comment='按已完成模型合同报告来源；预训练数据域保持逐方法明确。')

def final_tables(data, language):
    en = language == 'en'
    primary = data['primary_regional'].set_index(['method', 'region'])
    rows = []
    for region, display in zip(REGIONS, NAMES[language]):
        for method in ['M0', 'M1_final']:
            q = primary.loc[method, region]
            maxima = primary.loc[(['M0', 'M1_final'], region), METRICS].max()
            cells = [display, 'OSM' if method == 'M0' else 'GAMOF'] + [best(q[key], maxima[key], percent=True) for key in METRICS if key != 'global_iou']
            cells += [' / '.join((str(int(q[key])) for key in ['n_matched', 'n_fp', 'n_fn']))]
            rows.append(' & '.join(cells) + '\\\\')
    headings = [('Region & Map' if en else '地区 & 地图') + ' & \\multicolumn{3}{c}{' + ('Area (\\%)' if en else '面积（\\%）') + '} & \\multicolumn{3}{c}{' + ('Object (\\%)' if en else '对象（\\%）') + '} & TP / FP / FN\\\\', '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}', ' & & P & R & F1 & P & R & F1 & \\\\']
    write_table('final_regional', language, 'Regional accuracy of OSM and GAMOF.' if en else 'OSM与GAMOF的区域精度。', 'tab:regional', 'llrrrrrrl', headings, rows, wide=True, note='Bold: better result within each regional pair.' if en else '粗体：每地区配对比较中的较优结果。')
    correction = pd.read_csv(FROZEN / 'tables/test/fixed_correction_summary.csv').query("variant == 'M1_final'").set_index('region')
    rows = []
    for region, display in zip(REGIONS, NAMES[language]):
        q = correction.loc[region]
        maximum = max(q.mean_baseline_iou, q.mean_final_iou)
        rows.append(' & '.join([display, str(int(q.n)), best(q.mean_baseline_iou, maximum, places=4), best(q.mean_final_iou, maximum, places=4), str(int(q.improved)), str(int(q.degraded))]) + '\\\\')
    heading = 'Region & N & OSM & GAMOF & Imp. & Deg.\\\\' if en else '地区 & N & OSM & GAMOF & 改善 & 退化\\\\'
    write_table('final_correction', language, 'IoU of fixed OSM reference pairs.' if en else '固定OSM参考配对的IoU。', 'tab:correction', 'lrrrrr', [heading], rows, font=8.5, note='N: initial pairs; OSM/GAMOF: mean IoU; Imp./Deg.: counts.' if en else 'N：初始配对数；OSM/GAMOF：平均IoU；改善/退化：计数。')
    completion = pd.read_csv(FROZEN / 'tables/test/completion_summary.csv').query("variant == 'M1_final'").set_index('region')
    rows = []
    for region, display in zip(REGIONS, NAMES[language]):
        q = completion.loc[region]
        rows.append(' & '.join([display, str(int(q.n_missing_truth)), str(int(q.n_new)), str(int(q.n_missing_recovered)), value(q.new_precision, percent=True), value(q.missing_recall, percent=True), value(q.missing_f1, percent=True)]) + '\\\\')
    heading = 'Region & Missing & Added & Found & New P & R & F1\\\\' if en else '地区 & 缺失 & 新增 & 恢复 & 新增P & R & F1\\\\'
    write_table('final_completion', language, 'Completion of missing reference buildings.' if en else '缺失参考建筑的补全结果。', 'tab:completion', 'lrrrrrr', [heading], rows, note='P/R/F1 in \\%; R and F1 refer to the missing cohort.' if en else 'P/R/F1单位为\\%；R与F1对应固定缺失队列。', comment='不跨地区标记最高精度：三个地区的缺失队列与先验完整度不同。')
    old = pd.read_csv(ROOT / 'results/study_20260929/tables/test/primary_region_metrics.csv').query("variant == 'M1'").set_index('region')
    rows = []
    for region, display in zip(REGIONS, NAMES[language]):
        q = primary.loc['M1_final', region]
        rows.append(' & '.join([display] + [f'{100 * (q[key] - old.loc[region, key]):+.4f}' for key in ['area_precision', 'area_recall', 'area_f1', 'object_f1']]) + '\\\\')
    headings = [('Region' if en else '地区') + ' & \\multicolumn{3}{c}{' + ('Area' if en else '面积') + '} & ' + ('Object' if en else '对象') + '\\\\', '\\cmidrule(lr){2-4}', ' & $\\Delta$P & $\\Delta$R & $\\Delta$F1 & $\\Delta$F1\\\\']
    write_table('final_regularization', language, 'Effect of DL regularisation (pp).' if en else 'DL规整化的影响（百分点）。', 'tab:regularization', 'lrrrr', headings, rows, font=8.5, comment='相同地区前后差值，不将不同地区间的变化幅度排名。')
    sensitivity = data['all_regions_all_truth'].set_index(['method', 'region', 'truth'])
    rows = []
    for region, display in zip(REGIONS, NAMES[language]):
        for truth in ['T_part', 'T_auto', 'T_existing']:
            osm = sensitivity.loc[('M0', region, truth), 'object_f1']
            gamof = sensitivity.loc[('M1_final', region, truth), 'object_f1']
            maximum = max(osm, gamof)
            symbol = '$T_{' + truth.split('_')[1] + '}$'
            rows.append(' & '.join([display, symbol, best(osm, maximum, percent=True), best(gamof, maximum, percent=True), f'{100 * (gamof - osm):+.2f}']) + '\\\\')
    write_table('final_truth_units', language, 'Object F1 by reference unit (\\%).' if en else '不同参考单元下的对象F1（\\%）。', 'tab:truth_units', 'llrrr', ['Region & Units & OSM & GAMOF & Gain\\\\' if en else '地区 & 单元 & OSM & GAMOF & 增益\\\\'], rows, note='Gain in pp; bold: better within each regional pair.' if en else '增益单位为百分点；粗体：每地区配对中的较优值。')

def main():
    raise RuntimeError("Historical full-region statistics are retired. Use the current selected-owner statistics in results/20261015_owner_restatistics_v1; do not regenerate publication tables from old metrics.")
    data, audit = audit_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    for language in ['en', 'zh']:
        protocol_table(language)
        regional_tables(data, language)
        cohort_tables(data, language)
        final_tables(data, language)
    row_ending_checks = {}
    for path in sorted(OUT.glob('*.tex')):
        for line in _metadata_file(path).read_text(encoding='utf-8').splitlines():
            if ' & ' in line and (not line.rstrip().endswith('\\\\')):
                raise ValueError(f'Table row needs a double-backslash ending: {path.name}: {line}')
        row_ending_checks[path.name] = 'pass'
    audit['all_table_row_ending_checks'] = row_ending_checks

    def numeric_body(path):
        body = _metadata_file(path).read_text(encoding='utf-8').split('\\midrule', 1)[1].split('\\bottomrule', 1)[0]
        body = re.sub('\\\\addlinespace\\[.*?\\]', '', body)
        return re.findall('(?<![A-Za-z])[-+]?\\d+(?:\\.\\d+)?', body)
    paired_checks = {}
    for english in sorted(OUT.glob('*_en.tex')):
        chinese = english.with_name(english.name.replace('_en.tex', '_zh.tex'))
        if numeric_body(english) != numeric_body(chinese):
            raise ValueError(f'Bilingual numeric mismatch: {english.name}')
        paired_checks[english.name.removesuffix('_en.tex')] = 'pass'
    audit['bilingual_numeric_body_checks'] = paired_checks
    audit['main_tables'] = [f'{name}_{language}.tex' for name in ['protocol', 'primary_regional_brooklyn', 'primary_regional_dandong', 'primary_regional_guangzhou', 'fixed_correction', 'fixed_missing', 'final_regional', 'final_correction', 'final_completion', 'final_regularization', 'final_truth_units'] for language in ['en', 'zh']]
    (OUT / 'table_metadata.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"Built {len(audit['generated_files'])} bilingual tables in {OUT}")
if __name__ == '__main__':
    main()
