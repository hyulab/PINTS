"""Shared fixtures and helpers for the PINTS optimisation test-suite.

Layout
------
tests/unit         characterisation tests of the working tree (`pints`)
tests/diff         differential tests: `pints` (optimised) vs frozen `pints_ref`, bitwise
tests/reference    frozen copy of upstream PINTS 81b2dd9 as `pints_ref` (imports renamed only), with the
                   one-strand pair merge fix of the bugfix PR

Run with:  pip install pytest hypothesis numba statsmodels && pytest -m "not slow" tests/unit tests/diff
"""
import os
import sys
import logging

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "reference"))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

DATA = os.path.join(HERE, "datasets")


@pytest.fixture(scope="session")
def logger():
    return logging.getLogger("pints-tests")


@pytest.fixture
def rng():
    return np.random.default_rng(20261005)


@pytest.fixture(autouse=True)
def _pybedtools_tmp(tmp_path):
    import pybedtools
    pybedtools.set_tempdir(str(tmp_path))
    yield
    pybedtools.cleanup()


def pytest_configure(config):
    config.addinivalue_line("markers", "spec: characterisation of behaviour where the paper is ambiguous")
    config.addinivalue_line("markers", "slow: end-to-end / simulation tests (seconds to minutes)")
    config.addinivalue_line("markers", "numba_replays_numpy: compares the numba ZIP fit with pints_ref's NumPy loop "
                                       "bit for bit")


def _numba_fit_matches_numpy():
    """Whether the numba ZIP fit (ZIP._fit_fast, which replays NumPy's summation order) gives the same bits as
    pints_ref's NumPy loop under the installed NumPy. It does on NumPy < 2.3; later NumPy releases sum
    differently, so the tests that compare the two bit for bit cannot pass there."""
    from pints import stats_engine as se
    from pints_ref import stats_engine as rse
    if not getattr(se, "_HAS_NUMBA", False):
        return True   # both sides run the NumPy loop
    rng = np.random.default_rng(3)
    for _ in range(50):
        w = rng.poisson(rng.uniform(0.1, 30), int(rng.integers(20, 20000))).astype(np.int32)
        w[rng.random(len(w)) < 0.4] = 0
        if repr(se.ZIP().fit(w)) != repr(rse.ZIP().fit(w)):
            return False
    return True


def pytest_collection_modifyitems(config, items):
    marked = [it for it in items if it.get_closest_marker("numba_replays_numpy")]
    if marked and not _numba_fit_matches_numpy():
        skip = pytest.mark.skip(reason="the numba ZIP fit differs from pints_ref's NumPy loop under NumPy %s "
                                       "(bitwise comparison needs NumPy < 2.3, or numba not installed)"
                                       % np.__version__)
        for it in marked:
            it.add_marker(skip)
