"""Generate one native cache per selected tile, reusing one model."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.windows import Window

if __package__:
    from .produce_native_cache import ROOT, official_predictor, positions, write_tile_cache
    from .prepare_upgrade import write_json
else:
    from produce_native_cache import ROOT, official_predictor, positions, write_tile_cache
    from prepare_upgrade import write_json


def selected_tiles(phase, tiles=None):
    metadata = pd.read_csv(ROOT / "Dataset/metadata.csv")
    selection = metadata.loc[metadata.split.eq("brooklyn_dev") if phase == "development" else ~metadata.split.eq("brooklyn_dev")]
    if tiles:
        if not set(tiles) <= set(selection.tile_id):
            raise ValueError("Requested tiles lie outside the selected phase")
        selection = selection.loc[selection.tile_id.isin(tiles)]
    return selection


def time_cached_tile(tile, tile_id, cache, predictor, synchronize=lambda: None):
    """Time the original predictor without rewriting any existing cache."""
    started = time.perf_counter()
    payload = json.loads(Path(cache).read_text(encoding='utf8'))
    if (payload.get('tile_id') != tile_id or payload.get('state') not in {'success', 'empty'}
            or payload.get('candidate_protocol_id') != 'sam3-native-w512-stride384-v1'):
        raise ValueError('Only the complete original tile cache can be timed')
    totals = {'image_preparation_s': 0., 'neural_forward_s': 0., 'cache_read_compare_s': 0.,
              'windows_n': len(payload['windows']), 'model_calls_n': 0, 'raw_instances_n': 0}
    with rasterio.open(Path(tile) / 'image.tif') as image:
        expected = {(x, y, 512, 512) for y in positions(image.height) for x in positions(image.width)}
        if ({tuple(w['pixel_window']) for w in payload['windows']} != expected
                or len(payload['windows']) != len(expected) or image.count != 1
                or image.dtypes != ('uint8',)):
            raise ValueError('Timing input differs from the declared original window protocol')
        for window in payload['windows']:
            before = time.perf_counter()
            box = Window(*window['pixel_window'])
            data = image.read(1, window=box, boundless=True, fill_value=0)
            valid = image.read_masks([1], window=box, boundless=True).all(axis=0)
            rgb = Image.fromarray(np.repeat(data[:, :, None], 3, axis=2))
            totals['image_preparation_s'] += time.perf_counter() - before
            if not valid.any():
                if window.get('native_masks') is not None:
                    raise ValueError('An originally inferred window now has no image support')
                continue
            synchronize()
            before = time.perf_counter()
            masks, scores = predictor(rgb)
            synchronize()
            totals['neural_forward_s'] += time.perf_counter() - before
            totals['model_calls_n'] += 1
            before = time.perf_counter()
            record = window.get('native_masks')
            if record is None:
                raise ValueError('A supported original window has no saved raw masks')
            with np.load(Path(cache).parent / record['path'], allow_pickle=False) as saved:
                same_masks = np.array_equal(np.asarray(masks), saved['masks'])
                same_scores = np.array_equal(np.asarray(scores), saved['scores'])
                totals['raw_instances_n'] += len(saved['scores'])
            totals['cache_read_compare_s'] += time.perf_counter() - before
            if not same_masks or not same_scores:
                raise ValueError(f'Readonly inference replay differs: {tile_id}/{window["window_id"]}; '
                                 f'masks_equal={same_masks}, scores_equal={same_scores}')
    return {'tile_id': tile_id, 'state': 'complete', **totals,
            'replay_wall_s': time.perf_counter() - started, 'raw_masks_scores_exact': True,
            'cache_rewritten': False, 'cache_creation_write_s': None,
            'timing_scope': 'readonly inference replay; no polygonization or cache write; model load separate'}


def run_readonly_timing(args):
    protocol = json.loads(args.timing_protocol.read_text(encoding='utf8'))
    selected = selected_tiles('test')
    if (args.phase != 'test' or args.tiles or protocol.get('phase') != 'formal'
            or protocol.get('allow_formal_execution') is not True
            or set(protocol.get('tiles', [])) != set(selected.tile_id) or len(selected) != 153):
        raise ValueError('Readonly formal timing requires exactly the authorized original 153 tiles')
    if __package__:
        from .development_v2 import artifact
    else:
        from development_v2 import artifact
    cache_root = artifact(str(args.compare_cache_root))
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path, table_path = output / 'progress.json', output / 'tile_timing.csv'
    state = json.loads(state_path.read_text(encoding='utf8')) if state_path.exists() else {
        'phase': 'formal', 'state': 'running', 'protocol': protocol, 'sessions': []}
    if state.get('protocol') != protocol:
        raise ValueError('Timing protocol cannot change between resumed sessions')
    records = pd.read_csv(table_path).to_dict('records') if table_path.exists() else []
    completed = {str(row['tile_id']) for row in records if row['state'] == 'complete'
                 and row['raw_masks_scores_exact'] is True}
    if len(completed) != len(records) or not completed <= set(selected.tile_id):
        raise ValueError('Existing timing rows must be unique complete formal observations')
    pending = selected.loc[~selected.tile_id.isin(completed)]
    if pending.empty:
        print('All 153 readonly extraction timings are complete; no model loaded.', flush=True)
        return
    state.update(state='running', completed_tiles=sorted(completed), failed_tile=None)
    write_json(state_path, state)
    before = time.perf_counter()
    predictor, runtime = official_predictor(args.sam3_repo, args.checkpoint)
    load_seconds = time.perf_counter() - before
    import torch
    state['sessions'].append({'model_load_s': load_seconds, 'runtime': runtime})
    write_json(state_path, state)
    try:
        for row in pending.itertuples():
            cache = cache_root / row.tile_id / 'cache.json'
            payload = json.loads(cache.read_text(encoding='utf8'))
            if payload['model']['source_commit'] != runtime['source_commit']:
                raise ValueError('The installed predictor source differs from the saved native cache')
            result = time_cached_tile(ROOT / 'Dataset' / row.dataset_path, row.tile_id, cache,
                                      predictor, torch.cuda.synchronize)
            records.append(result | {'region': row.region, 'source_commit': runtime['source_commit']})
            pd.DataFrame(records).to_csv(table_path, index=False)
            completed.add(row.tile_id)
            state.update(completed_tiles=sorted(completed), last_tile=row.tile_id)
            write_json(state_path, state)
            print(f'Extraction timing {len(completed)}/153: {row.tile_id}', flush=True)
        state.update(state='complete', completed_tiles=sorted(completed), original_cache_unchanged=True)
        write_json(state_path, state)
    except Exception as exc:
        state.update(state='failed', failed_tile=row.tile_id if 'row' in locals() else None,
                     error=f'{type(exc).__name__}: {exc}')
        write_json(state_path, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["development", "test"], required=True)
    parser.add_argument("--tiles", nargs="+")
    parser.add_argument("--sam3-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-lock", type=Path, help="Accepted for older commands; no integrity checks are performed")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true')
    parser.add_argument('--compare-cache-root', type=Path)
    parser.add_argument('--timing-protocol', type=Path)
    args = parser.parse_args()
    from Code.experiment import require_output_path
    args.output_root = require_output_path(args.output_root, inputs=[args.sam3_repo, args.checkpoint, ROOT / "Dataset"], allow_existing=True)
    if args.timing_only:
        if args.compare_cache_root is None or args.timing_protocol is None:
            parser.error('Readonly timing requires --compare-cache-root and --timing-protocol')
        run_readonly_timing(args)
        return
    selected = selected_tiles(args.phase, args.tiles)
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / (args.phase + "_progress.json")
    if state_path.is_file():
        previous = json.loads(state_path.read_text(encoding="utf8"))
        if previous.get("state") == "cache_generation_complete" and set(selected.tile_id) <= set(previous.get("completed_tiles", [])):
            print("Requested tile caches are complete; reuse them or choose a new directory for changed imagery/model.", flush=True)
            return
    jobs, completed = [], []
    for row in selected.itertuples():
        tile = ROOT / "Dataset" / row.dataset_path
        cache = output / row.tile_id / "cache.json"
        if cache.exists():
            payload = json.loads(cache.read_text(encoding="utf-8"))
            completion = json.loads((cache.parent / "completion.json").read_text(encoding="utf-8"))
            if (payload.get("state") not in {"success", "empty"} or completion.get("state") != "cache_written"
                    or payload.get("tile_id") != row.tile_id
                    or payload.get("candidate_protocol_id") != "sam3-native-w512-stride384-v1"):
                raise RuntimeError(f"Existing tile cache invalid; use a new version: {row.tile_id}")
            completed.append(row.tile_id)
        else:
            jobs.append((row, tile))
    started = time.time()
    status = {"phase": args.phase, "total": len(selected), "completed_tiles": completed,
              "state": "running", "errors": []}
    write_json(state_path, status)
    try:
        if jobs:
            predictor, runtime = official_predictor(args.sam3_repo, args.checkpoint)
            for row, tile in jobs:
                begin = time.perf_counter()
                path = write_tile_cache(tile / "image.tif", tile / "dsm.tif", row.tile_id, output / row.tile_id,
                                        predictor, runtime=runtime)
                completed.append(row.tile_id)
                status.update(completed_tiles=completed, elapsed_s=time.time() - started,
                              last_tile=row.tile_id)
                write_json(state_path, status)
                print(f"{args.phase}: {len(completed)}/{len(selected)} cache complete; {row.tile_id}; {time.perf_counter()-begin:.2f}s", flush=True)
        status.update(state="cache_generation_complete", elapsed_s=time.time() - started)
        write_json(state_path, status)
    except Exception as error:
        status.update(state="failed", errors=[repr(error)], elapsed_s=time.time() - started)
        write_json(state_path, status)
        raise


if __name__ == "__main__":
    main()
