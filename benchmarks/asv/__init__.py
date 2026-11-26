"""asv microbenchmarks for the torchspreg kernels.

The kernels timed here are the building blocks of every fit: products with
``W`` and ``W'`` (:mod:`.bench_operators`), the exact traces
(:mod:`.bench_operators`), the log-determinant setup and one evaluation
(:mod:`.bench_logdet`), and the solves and information-matrix traces
(:mod:`.bench_solve`). End-to-end fits are timed separately by
``benchmarks/california.py`` and ``benchmarks/raster_scale.py``.

Every benchmark is parameterized over the operator (``"sparse"``: a CSR
:class:`~torchspreg.SparseWeights`; ``"raster"``: the
:class:`~torchspreg.RasterWeights` stencil; both hold the same row-standardized
rook ``W`` on a full ``side x side`` grid), the device (``"cpu"``, ``"mps"``,
``"cuda"``; unavailable devices are skipped) and the grid side
(``n = side**2``, about 10^4, 10^5 and 10^6).

Run from the repository root (see ``asv.conf.json``)::

    asv run --python=same --quick --show-stderr
    asv check --python=same

Threads are not pinned here; set ``OMP_NUM_THREADS`` (and the BLAS variables)
before ``asv run`` to time a fixed thread count.
"""
