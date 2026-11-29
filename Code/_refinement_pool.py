"""Spawn workers for complete ACM tiles, retaining each tile's neighbor halo."""
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import _alignment_pool as raster_worker
from .progress import write_progress


def _initialize(*args):
    raster_worker._initialize(*args)
    cv2.setNumThreads(1)


def _refine(task):
    from .refinement import _refine_buildings
    tile, neighbors, config, skip_unsupported, collect, registration_config = task
    reports = [] if collect else None
    result = _refine_buildings(
        tile, raster_worker._dsm, raster_worker._gradient, raster_worker._project,
        config=config, skip_unsupported=skip_unsupported,
        diagnostics=reports, logger=None, neighbors=neighbors,
        registration_config=registration_config)
    return result, reports


def refine_processes(tasks, total, dsm_path, gradient, crs, metadata, workers):
    with TemporaryDirectory(prefix='building-acm-') as directory:
        path = Path(directory) / 'gradient.npy'
        np.save(path, gradient)
        with ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=_initialize,
                initargs=(dsm_path, str(path), crs, metadata)) as pool:
            terminal = sys.stderr if sys.stderr.isatty() else None
            completed = []
            try:
                for i, result in enumerate(pool.map(_refine, tasks), 1):
                    completed.append(result)
                    if terminal is not None:
                        write_progress(terminal, i / total if total else 1.0, 24,
                                       label='ACM', completed=i, total=total,
                                       frame=i)
            finally:
                if terminal is not None:
                    terminal.write('\n')
                    terminal.flush()
    return completed
