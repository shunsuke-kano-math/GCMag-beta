"""Small wrapper around joblib for the embarrassingly parallel pipeline steps.

Every step that loops over independent graphs, datasets, or distance-matrix
rows calls :func:`run_parallel` or :func:`iter_parallel`. ``n_jobs == 1`` (or a
single task) runs inline in the current process, which keeps debugging and
test output deterministic; anything else dispatches to joblib's ``loky``
process pool. joblib pickles the callable with cloudpickle, so the numbered
step scripts work even though they are not importable modules.
"""

import os

from config import N_JOBS

try:
    from joblib import Parallel, delayed

    JOBLIB_AVAILABLE = True
except ImportError:  # pragma: no cover - joblib ships with scikit-learn
    JOBLIB_AVAILABLE = False


def resolve_n_jobs(n_jobs=None, n_tasks=None):
    """Turn ``None``/negative joblib conventions into a concrete worker count."""
    if n_jobs is None:
        n_jobs = N_JOBS
    n_jobs = int(n_jobs)
    cpu = os.cpu_count() or 1
    if n_jobs < 0:
        n_jobs = max(1, cpu + 1 + n_jobs)  # -1 -> all cores, -2 -> all but one
    if n_jobs == 0:
        raise ValueError("n_jobs must be nonzero")
    if n_tasks is not None:
        n_jobs = max(1, min(n_jobs, n_tasks))
    if not JOBLIB_AVAILABLE:
        return 1
    return n_jobs


def run_parallel(function, args_list, n_jobs=None):
    """Return ``[function(*args) for args in args_list]``, computed in parallel."""
    args_list = list(args_list)
    workers = resolve_n_jobs(n_jobs, len(args_list))
    if workers == 1:
        return [function(*args) for args in args_list]
    return Parallel(n_jobs=workers, prefer="processes")(
        delayed(function)(*args) for args in args_list
    )


def iter_parallel(function, args_list, n_jobs=None):
    """Yield ``function(*args)`` in input order, without holding all results in memory."""
    args_list = list(args_list)
    workers = resolve_n_jobs(n_jobs, len(args_list))
    if workers == 1:
        for args in args_list:
            yield function(*args)
        return
    try:
        parallel = Parallel(n_jobs=workers, prefer="processes", return_as="generator")
    except (TypeError, ValueError):  # joblib < 1.3 has no streaming results
        parallel = Parallel(n_jobs=workers, prefer="processes")
    yield from parallel(delayed(function)(*args) for args in args_list)
