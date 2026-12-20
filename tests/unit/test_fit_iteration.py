"""The single-call EM iteration of `ZIP._fit_fast` gives bit-identical fits: its masked sums equal `_masked_sum`,
`_unique_counts` equals `np.unique`, and whole fits equal those of the previous loop (kept below)."""
import random

import numpy as np
import pytest

from pints import stats_engine as se

pytestmark = pytest.mark.skipif(not se._HAS_NUMBA, reason="needs numba")

# lengths below, at and above every boundary of the summation tree: < 8, the 8-wide unrolled leaves (<= 128),
# the pairwise split, and the 8192-element blocks
LENGTHS = [1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 120, 127, 128, 129, 136, 255, 256, 257, 1000, 4999, 8191, 8192,
           8193, 16384, 16391, 20000]


def _hexbits(x):
    return x if isinstance(x, (bool, type(None))) else (type(x).__name__, np.float64(x).hex())


@pytest.mark.parametrize("n", LENGTHS)
def test_masked_sums_equal_masked_sum(n):
    rng = np.random.default_rng(n)
    for density in (0.0, 0.03, 0.5, 0.97, 1.0):
        mask = rng.random(n) < density
        pref, lane = se._zero_counts(mask)
        m8 = mask.view(np.uint8)
        for a in (0.0, 1.0, 0.5, 1 / 3, rng.random(), rng.random() * 1e-12, 1 - 1e-16):
            assert se._masked_sum_zero(pref, lane, a) == se._masked_sum(mask, a, 0.)
            b = rng.random() * 3
            assert se._masked_sum_indexed(m8, a, b) == se._masked_sum(mask, a, b)
            assert se._masked_sum_indexed(m8, 1 - a, 1.) == se._masked_sum(mask, 1 - a, 1.)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64])
def test_unique_counts_equals_np_unique(dtype):
    rng = np.random.default_rng(7)
    for n in (1, 5, 300, 5000):
        for hi in (1, 3, 40, 120):
            w = rng.integers(0, hi + 1, n).astype(dtype)
            u, c = se._unique_counts(w)
            eu, ec = np.unique(w, return_counts=True)
            assert u.dtype == eu.dtype and c.dtype == ec.dtype
            assert np.array_equal(u, eu) and np.array_equal(c, ec)


@pytest.mark.parametrize("w", [np.array([], dtype=np.int16), np.array([-1, 0, 3, 3], dtype=np.int16),
                               np.array([0., 2.5, 2.5]), np.array([[0, 1], [1, 2]], dtype=np.int32),
                               np.array([0, 3, 1 << 20, 3], dtype=np.int64),
                               np.array([0, 3, 2 ** 63 + 5, 3], dtype=np.uint64)])
def test_unique_counts_falls_back_to_np_unique(w):
    u, c = se._unique_counts(w)
    eu, ec = np.unique(w, return_counts=True)
    assert u.dtype == eu.dtype and np.array_equal(u, eu) and np.array_equal(c, ec)


def _previous_fit_fast(self, window, zero_elements, u_ele, c_ele, I, lamb, pi):
    """`ZIP._fit_fast` before the single-call iteration."""
    sum_w = window.astype(np.float64).sum()
    if not np.isfinite(sum_w) or not se._LLCache.supported(u_ele):
        return None
    llc = se._LLCache(u_ele, c_ele)
    mask = np.ascontiguousarray(zero_elements)
    n_iter = 0
    prev_likelihood = 0.
    while True:
        v = pi / (pi + np.exp(-lamb) * (1 - pi))
        if not (0. <= v <= 1.):
            return None
        pi = np.float64(se._masked_sum(mask, float(v), 0.)) / I
        lamb = sum_w / np.float64(se._masked_sum(mask, float(1 - v), 1.))
        if not (lamb >= 0):
            return None
        likelihood = llc.log_likelihood(pi, lamb)
        if n_iter > 0:
            if abs(likelihood - prev_likelihood) < self.stop_diff:
                return lamb, lamb, pi, likelihood, True
            if n_iter > self.max_iter:
                return lamb, lamb, pi, likelihood, False
        prev_likelihood = likelihood
        n_iter += 1


def _windows(seed, count):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    for _ in range(count):
        n = rng.choice(LENGTHS[3:] + [5000] * 6)
        pi = rng.choice([0.05, 0.3, 0.6, 0.9, 0.99])
        lam = rng.choice([0.05, 0.4, 1.5, 6, 30, 200])
        w = np.where(nrng.random(n) < pi, 0, nrng.poisson(lam, n))
        yield w.astype(rng.choice([np.int16, np.int32, np.int64, np.uint16]))


def test_fits_equal_previous_loop(monkeypatch):
    z = se.ZIP()
    new = [[_hexbits(x) for x in z.fit(w)] for w in _windows(11, 400)]
    monkeypatch.setattr(se.ZIP, "_fit_fast", _previous_fit_fast)
    old = [[_hexbits(x) for x in z.fit(w)] for w in _windows(11, 400)]
    assert new == old


def test_fits_without_zero_count_or_with_one_value(monkeypatch):
    """u_ele without 0 (zero_first false is unreachable from fit, which returns early without zeros), a single
    non-zero value, and stop_diff / max_iter edge settings."""
    z = se.ZIP(max_iter=3)
    ws = [np.array([0, 0, 0, 5], dtype=np.int16), np.array([0] * 100 + [1], dtype=np.int32),
          np.array([0, 7] * 50, dtype=np.int64), np.array([0] * 9000 + [2] * 9000, dtype=np.int16)]
    new = [[_hexbits(x) for x in z.fit(w)] for w in ws]
    monkeypatch.setattr(se.ZIP, "_fit_fast", _previous_fit_fast)
    old = [[_hexbits(x) for x in z.fit(w)] for w in ws]
    assert new == old
