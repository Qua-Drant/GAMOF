"""Summarize shared mapping interfaces without reading truth or OSM geometry.

Completed interface files are immutable inputs. Counts precede GAMOF quality,
registration and refinement. Policy intersections compare stable UID and exact
active ground WKB; an export WKB mismatch is reported as an I/O violation.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import geopandas as gpd
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.experiment import require_output_path






def load_policy(root, policy, *, allow_serialization_diagnostics=False):
    root = Path(root)
    rows, candidates, identities, raw_mapped, failures = [], {}, {}, {}, {}
    incomplete = []
    for tile in sorted(path for path in root.iterdir() if path.is_dir() and path.name != 'logs'):
        status_path = tile / 'status.json'
        if not status_path.is_file():
            incomplete.append(tile.name); continue
        status = json.loads(status_path.read_text(encoding='utf8'))
        if status.get('state') not in {'interface_complete', 'tile_development_complete'}:
            incomplete.append(tile.name); continue
        common = tile / 'common'
        paths = [status_path, common / 'native_candidate_provenance.json',
                 common / 'native_candidate_audit.jsonl', common / 'sam3_standalone.gpkg']
        if not all(path.is_file() for path in paths):
            raise ValueError(f'{tile.name}: completed interface lacks required artifacts')
        provenance = json.loads(paths[1].read_text(encoding='utf8'))
        audit = [json.loads(line) for line in paths[2].read_text(encoding='utf8').splitlines() if line.strip()]
        frame = gpd.read_file(paths[3])
        if provenance.get('tile_id') != tile.name or provenance.get('mapping', {}).get('policy') != policy:
            raise ValueError(f'{tile.name}: tile identity or mapping policy mismatch')
        if not frame.building_id.astype(str).is_unique:
            raise ValueError(f'{tile.name}: repeated shared candidate identity')
        original_attribute_mismatches = (sum(str(row.native_ground_geometry_wkb) != row.geometry.wkb_hex
                                            for row in frame.itertuples())
                                        if 'native_ground_geometry_wkb' in frame else 0)
        serialized_ok = original_attribute_mismatches == 0
        if not serialized_ok and not allow_serialization_diagnostics:
            raise ValueError(f'{tile.name}: active exported geometry WKB differs from mapped provenance')
        by_reason = Counter((row.get('stage'), row.get('reason')) for row in audit)
        mapped_rows = [row for row in audit if row.get('stage') == 'native_rpc'
                       and row.get('reason') in {'mapped', 'mapped_with_height_fallback'}]
        rejected_rows = [row for row in audit if row.get('stage') == 'native_rpc'
                         and row.get('reason') == 'rejected_mapping_support']
        mapped = {str(row['candidate_uid']): row['mapped_original_geometry_wkb'] for row in mapped_rows}
        rejected = {str(row['candidate_uid']): row for row in rejected_rows}
        # The unusable DEM snapshot and a coherent survivor describe the same
        # original DEM attempt. Count its vertex fallback once per UID.
        dem_attempts = {str(row['candidate_uid']): row for row in audit
                        if row.get('stage') == 'native_rpc' and row.get('reason') in
                        {'dem_mapping_unusable', 'mapped', 'mapped_with_height_fallback'}}
        mapping = provenance['mapping']; whitelist = provenance.get('whitelist', {})
        window = provenance['window_dedup']
        counts = {
            'tile_id': tile.name, 'policy': policy, 'producer_state': provenance['state'],
            'common_state': provenance['common_state'],
            'raw_native_masks': provenance.get('raw_native_mask_count', provenance['native_instance_count']),
            'native_polygon_instances': provenance['native_instance_count'],
            'producer_rejections': provenance.get('producer_rejected_count', 0),
            'image_supported_instances': provenance['supported_instance_count'],
            'image_support_rejections': by_reason['native_support', 'rejected_invalid_image_support'],
            'score_rejections': by_reason['native_support', 'rejected_score'],
            'dem_unusable_instances': mapping['dem_unusable_count'],
            'dem_vertex_height_fallback_instances': sum(row.get('fallback_vertices', 0) > 0
                                                        for row in dem_attempts.values()),
            'dem_vertex_height_fallback_vertices': sum(row.get('fallback_vertices', 0)
                                                       for row in dem_attempts.values()),
            'mapping_rejections': mapping['rejected_candidate_count'],
            'coherent_roof_fallback_attempted': mapping['dem_unusable_count']
                                               if policy == 'coherent_roof_fallback_v1' else 0,
            'coherent_roof_fallback_accepted': mapping['coherent_roof_fallback_accepted_count'],
            'mapped_instances_before_window_dedup': mapping['mapped_candidate_count'],
            'window_dedup_suppressed': by_reason['native_window_dedup', 'suppressed'],
            'window_dedup_retained': window['retained_count_before_region_lock'],
            'window_edge_touching_mapped': window['edge_touching_input_count'],
            'possible_truncated_survivors': window['possible_truncated_survivor_count'],
            'shared_region_whitelist_rejections': whitelist.get('rejected_count', 0),
            'common_candidate_count': len(frame),
            'export_geometry_wkb_pass': serialized_ok,
            'export_original_attribute_wkb_mismatch_count': original_attribute_mismatches,
        }
        if (len(mapped_rows) != len(mapped) or len(rejected_rows) != len(rejected)
                or set(mapped) & set(rejected)
                or len(mapped) != mapping['mapped_candidate_count'] or len(rejected) != mapping['rejected_candidate_count']
                or mapping['input_candidate_count'] != len(mapped) + len(rejected)
                or mapping['input_candidate_count'] != provenance['supported_instance_count']
                or provenance['native_instance_count'] != (by_reason['native_support', 'accepted']
                    + counts['image_support_rejections'] + counts['score_rejections'])
                or counts['window_dedup_retained'] + counts['window_dedup_suppressed'] != len(mapped)
                or counts['common_candidate_count'] != provenance['common_candidate_count']):
            raise ValueError(f'{tile.name}: audit/provenance candidate denominators disagree')
        rows.append(counts)
        candidates[tile.name] = {str(row.building_id): row.geometry.wkb_hex for row in frame.itertuples()}
        raw_mapped[tile.name], failures[tile.name] = mapped, rejected
        identities[tile.name] = {'cache_path': provenance.get('cache_path'),
                                 'model': {key: value for key, value in provenance['model'].items()
                                           if not key.endswith('sha256')},
                                 'inputs': [str(path.resolve()) for path in paths]}
    return {'rows': rows, 'candidates': candidates, 'raw_mapped': raw_mapped, 'rejections': failures,
            'identities': identities, 'incomplete_tiles': incomplete}


def summarize(reject_root, coherent_root, output, *, allow_serialization_diagnostics=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a new mapping summary output directory')
    reject = load_policy(reject_root, 'reject_invalid', allow_serialization_diagnostics=allow_serialization_diagnostics)
    coherent = load_policy(coherent_root, 'coherent_roof_fallback_v1', allow_serialization_diagnostics=allow_serialization_diagnostics)
    paired = sorted(set(reject['candidates']) & set(coherent['candidates']))
    comparisons = []
    for tile in paired:
        if (reject['identities'][tile]['cache_path'] != coherent['identities'][tile]['cache_path']
                or reject['identities'][tile]['model'] != coherent['identities'][tile]['model']):
            raise ValueError(f'{tile}: policies did not share the same neural cache/source')
        left, right = reject['candidates'][tile], coherent['candidates'][tile]
        shared = sorted(set(left) & set(right))
        raw_left, raw_right = reject['raw_mapped'][tile], coherent['raw_mapped'][tile]
        shared_raw = sorted(set(raw_left) & set(raw_right))
        restored = sorted(set(reject['rejections'][tile]) & set(raw_right))
        comparisons.append({
            'tile_id': tile, 'reject_common_count': len(left), 'coherent_common_count': len(right),
            'common_uid_intersection': len(shared),
            'common_exact_geometry_equal': sum(left[uid] == right[uid] for uid in shared),
            'common_geometry_changed_uids': [uid for uid in shared if left[uid] != right[uid]],
            'reject_only_common_uids': sorted(set(left) - set(right)),
            'coherent_only_common_uids': sorted(set(right) - set(left)),
            'pre_dedup_mapped_uid_intersection': len(shared_raw),
            'pre_dedup_exact_geometry_equal': sum(raw_left[uid] == raw_right[uid] for uid in shared_raw),
            'pre_dedup_geometry_changed_uids': [uid for uid in shared_raw if raw_left[uid] != raw_right[uid]],
            'original_mapping_rejections_restored_by_coherent': len(restored),
            'restored_raw_uids': restored,
            'rejection_reasons_remaining_under_coherent': Counter(
                (row.get('coherent_fallback') or {}).get('rejection_reason', row.get('failure_reason'))
                for row in coherent['rejections'][tile].values()),
        })
    rows = reject['rows'] + coherent['rows']
    totals = {}
    numeric = [key for key in (rows[0] if rows else {})
               if key not in {'tile_id', 'policy', 'producer_state', 'common_state', 'export_geometry_wkb_pass'}]
    for policy, data in [('reject_invalid', reject), ('coherent_roof_fallback_v1', coherent)]:
        totals[policy] = {key: sum(row[key] for row in data['rows']) for key in numeric}
        totals[policy].update(completed_tiles=len(data['rows']), common_state_counts=dict(Counter(row['common_state'] for row in data['rows'])),
                              export_geometry_wkb_all_pass=all(row['export_geometry_wkb_pass'] for row in data['rows']))
    report = {'scope': 'shared mapping interface only; no truth or OSM geometry read; no accuracy claim',
              'paired_completed_tiles': paired,
              'completed_unpaired_reject_tiles': sorted(set(reject['candidates']) - set(coherent['candidates'])),
              'completed_unpaired_coherent_tiles': sorted(set(coherent['candidates']) - set(reject['candidates'])),
              'incomplete_reject_tiles': reject['incomplete_tiles'], 'incomplete_coherent_tiles': coherent['incomplete_tiles'],
              'totals': totals, 'comparisons': comparisons,
              'input_sources': {'reject': reject['identities'], 'coherent': coherent['identities']},
              'interpretation': 'Coherent recovery changes the pre-dedup population; differing common membership can result from the same window dedup rules. Valid original DEM geometry must remain exact before dedup.'}
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(output / 'mapping_counts.csv', index=False)
    (output / 'mapping_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reject-root', type=Path, required=True)
    parser.add_argument('--coherent-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-serialization-diagnostics', action='store_true')
    args = parser.parse_args()
    args.output = require_output_path(args.output, inputs=[args.reject_root, args.coherent_root], allow_existing=False)
    report = summarize(args.reject_root, args.coherent_root, args.output,
                       allow_serialization_diagnostics=args.allow_serialization_diagnostics)
    print(json.dumps({'paired_completed_tiles': len(report['paired_completed_tiles']), 'totals': report['totals']}, indent=2))


if __name__ == '__main__':
    main()
