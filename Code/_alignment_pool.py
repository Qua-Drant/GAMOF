"""Spawn-safe registration workers; large gradients are shared through a read-only map."""
import atexit
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import RPCTransformer

from .progress import write_progress


def _initialize(dsm_path, gradient_path, crs, metadata):
    global _dsm, _gradient, _project
    _dsm = rasterio.open(dsm_path)
    atexit.register(_dsm.close)
    _gradient = np.load(gradient_path, mmap_mode='r')
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
    try:
        from ._rpc_cpu import rpc_projector
        forward = rpc_projector(metadata)
    except ImportError:
        from .raster import rpc_pixels
        rpc = RPCTransformer(metadata)
        atexit.register(rpc.close)
        forward = lambda points: rpc_pixels(rpc, points)

    def project(xy, z):
        lon, lat = to_ll.transform(*np.asarray(xy).T)
        return forward(np.column_stack((lon, lat, np.broadcast_to(z, len(lon)))))
    _project = project


def _register(task):
    from .alignment import align_buildings
    chunk, config, collect = task
    diagnostics = [] if collect else None
    result = align_buildings(chunk, _dsm, _gradient, _project,
                             config=config, diagnostics=diagnostics)
    return result, diagnostics


def register_processes(chunks, dsm_path, gradient, crs, metadata, config, workers,
                       collect, logger):
    # The executor exits before TemporaryDirectory removes the mapped file (Windows).
    with TemporaryDirectory(prefix='building-align-') as directory:
        path = Path(directory) / 'gradient.npy'
        np.save(path, gradient)
        with ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=_initialize,
                initargs=(dsm_path, str(path), crs, metadata)) as pool:
            tasks = ((chunk, config, collect) for chunk in chunks)
            parts, reports = [], []
            # Write directly to the terminal, never to the run logger or redirected files.
            terminal = sys.stderr if sys.stderr.isatty() else None
            total = len(chunks)

            def progress(completed):
                if terminal is not None:
                    fraction = completed / total if total else 1.
                    write_progress(terminal, fraction, 24, label='Registration',
                                   completed=completed, total=total,
                                   frame=completed)

            progress(0)
            try:
                for i, (part, report) in enumerate(pool.map(_register, tasks), 1):
                    parts.append(part)
                    if report is not None:
                        reports.extend(report)
                    progress(i)
            finally:
                if terminal is not None:
                    terminal.write('\n')
                    terminal.flush()
    return parts, reports
