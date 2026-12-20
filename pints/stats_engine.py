#!/usr/bin/env python
# coding=utf-8
# Created by: Li Yao (ly349@cornell.edu)
# Created on: 2019-08-07
#
# PINTS: Peak Identifier for Nascent Transcript Starts
# Copyright (C) 2019-2025 Yu Lab.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
import math
import sys

try:
    import pysam
    import math
    import numpy as np
    from scipy.stats import poisson, chi2
    from scipy.special import gamma, digamma, polygamma, gammaln, psi, factorial, xlogy, pdtrc
    from scipy.optimize import fmin_l_bfgs_b as BFGS
    from abc import ABC, abstractmethod
    from collections import defaultdict
except ImportError as e:
    missing_package = str(e).replace("No module named '", "").replace("'", "")
    sys.exit("Please install %s first!" % missing_package)

__CACHE_KEY_FORMAT__ = "%d-%d"

# Options of `peak_calling` that set state of this module used inside the statistical tests. Each is registered
# next to the code it controls. `peak_calling` applies them before any worker process exists, and the pool passes
# the same values to every worker (so they do not rely on inheritance at fork).
_OPTIONS = {}
_ACTIVE_OPTIONS = {}


def register_option(name, default, apply):
    """Register keyword argument `name` of `peak_calling`. `apply(value)` sets the module state; it returns None or
    a warning message for the log."""
    _OPTIONS[name] = (default, apply)


def configure_options(values):
    """Apply every registered option from `values` (a dict; missing names take their defaults). Returns the
    warning messages of the options."""
    _ACTIVE_OPTIONS.clear()
    messages = []
    for name, (default, apply) in _OPTIONS.items():
        value = values.get(name, default)
        _ACTIVE_OPTIONS[name] = value
        message = apply(value)
        if message:
            messages.append(message)
    return messages


def active_options():
    """The option values last applied by `configure_options`, for handing to worker processes."""
    return dict(_ACTIVE_OPTIONS)


def ler_candidate_background(coverage_info, b, s, query_end_left, query_start_right):
    """Background of a LER candidate [b, s): 2.5 kb on each side, with the peak under test masked.

    `coverage_info[b - 2500:b]` is empty when b < 2500 (negative slice start), and the mask offsets are only valid
    when the tested peak lies inside the candidate's flank; otherwise they mask an unrelated part of the right flank.
    """
    background_window = np.concatenate((coverage_info[b - 2500:b], coverage_info[s:s + 2500]), axis=None)
    # mask original peak in question
    # this is important to assays which have clean bg/sequenced shallowly
    if query_start_right < b:
        rs = query_end_left - (b - 2500)
        re = query_start_right - (b - 2500)
        background_window[rs:re] = -1
    elif s < query_end_left:
        rs = query_end_left - (s - 2500)
        re = query_start_right - (s - 2500)
        background_window[rs:re] = -1
    return background_window[background_window >= 0]


def pval_dist(pval_list, logger, output_diagnostics=True, output_to=None):
    """
    Plot pval distribution (histogram)

    Parameters
    ----------
    pval_list : array-like
        p-values
    logger : Python Logger Objects
        Logger for recording errors / info
    output_diagnostics : bool
        Whether to generate the histogram
    output_to : str or None
        Path for the output file

    Returns
    -------

    """
    pval_list_filtered = pval_list[np.logical_and(pval_list >= 0.0, pval_list <= 1)]
    if output_diagnostics and output_to is not None:
        if len(pval_list_filtered) < 20:
            logger.error("Cannot get enough p-values for binning")
            return
        import matplotlib.pyplot as plt
        plt.hist(pval_list_filtered, bins=20, range=(0, 1), density=True, color="powderblue", )
        plt.xlabel("$p$-value")
        plt.ylabel("Density")
        plt.xlim((0, 1))
        plt.tight_layout()
        plt.savefig(output_to, transparent=True, bbox_inches="tight")
        plt.close()
        logger.info("Diagnostic plot for p-values was wrote to %s" % output_to)


def _poisson_pmf(k, mu):
    """Bit-exact replica of ``scipy.stats.poisson.pmf(k, mu)`` for integer ``k`` >= 0 and scalar ``mu``.

    scipy's generic rv_discrete.pmf wrapper (argument parsing, support checks, argsreduce, place) costs
    ~50 us per call; the arithmetic below is the identical sequence of ufunc calls
    (k is promoted to int64 exactly as ``asarray(k) - asarray(loc)`` does in scipy).
    Falls back to scipy for anything outside that contract.
    """
    k = np.asarray(k)
    if k.ndim != 1 or k.dtype.kind not in "iu" or np.ndim(mu) != 0:
        return poisson.pmf(k, mu)
    k = k - np.asarray(0)
    if not (mu >= 0):
        return np.full(k.shape, np.nan)
    if k.shape[0] == 0 or k.min() < 0:
        return poisson.pmf(k, mu)
    mu_b = np.broadcast_to(np.asarray(mu), k.shape).ravel()
    return np.clip(np.exp(xlogy(k, mu_b) - gammaln(k + 1) - mu_b), 0, 1)


# ---------------------------------------------------------------------------------------------------
# Exact EM helpers. numpy reduces a contiguous float64 array in buffered blocks of 8192 elements, each
# block summed pairwise (8 accumulators, blocks <= 128 unrolled, split point n/2 rounded down to a
# multiple of 8), starting from 0.0. `_masked_sum` reproduces that summation tree for an array that is
# `a` where mask is True and `b` elsewhere, without materialising it, so the result is bit-identical to
# ``np.where(mask, a, b).sum()``.
# ---------------------------------------------------------------------------------------------------
# --fast-math certification tolerances (relative), far above the kernel's measured drift (~1e-11), see `_zip_em_nb`
_STOP_TOL = 1e-12
_INIT_TOL = 1e-9
_LER_TOL = 1e-8

try:
    import math
    import numba as _nb

    @_nb.njit(cache=True)
    def _pw_masked(mask, lo, n, a, b):
        if n < 8:
            res = 0.0
            for i in range(lo, lo + n):
                res += a if mask[i] else b
            return res
        elif n <= 128:
            r0 = a if mask[lo] else b
            r1 = a if mask[lo + 1] else b
            r2 = a if mask[lo + 2] else b
            r3 = a if mask[lo + 3] else b
            r4 = a if mask[lo + 4] else b
            r5 = a if mask[lo + 5] else b
            r6 = a if mask[lo + 6] else b
            r7 = a if mask[lo + 7] else b
            i = 8
            m = n - (n % 8)
            while i < m:
                r0 += a if mask[lo + i] else b
                r1 += a if mask[lo + i + 1] else b
                r2 += a if mask[lo + i + 2] else b
                r3 += a if mask[lo + i + 3] else b
                r4 += a if mask[lo + i + 4] else b
                r5 += a if mask[lo + i + 5] else b
                r6 += a if mask[lo + i + 6] else b
                r7 += a if mask[lo + i + 7] else b
                i += 8
            res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
            while i < n:
                res += a if mask[lo + i] else b
                i += 1
            return res
        else:
            n2 = n // 2
            n2 -= n2 % 8
            return _pw_masked(mask, lo, n2, a, b) + _pw_masked(mask, lo + n2, n - n2, a, b)

    @_nb.njit(cache=True)
    def _masked_sum(mask, a, b):
        res = 0.0
        n = mask.shape[0]
        lo = 0
        while lo < n:
            m = min(8192, n - lo)
            res += _pw_masked(mask, lo, m, a, b)
            lo += m
        return res

    # -----------------------------------------------------------------------------------------------
    # --fast-math (drift-tolerant, opt-in): the whole ZIP EM loop in one compiled
    # function. Same iteration, initialisation and stopping rule as `ZIP.fit`, but hat_z sums are
    # closed-form (n_zero * v), and exp/log come from LLVM's libm instead of numpy's SIMD kernels, so
    # results agree to ~1e-15 relative per iteration rather than bit for bit.
    #
    # The certainty flags are False when a branch of the exact fit could go the other way under that
    # drift: the moment initialisation's m >= s2 within _INIT_TOL (a near-tie: pi starts at 0, which EM
    # never leaves, on one side and at a tiny positive value on the other), or a stopping test
    # |ll - prev| < stop_diff within _STOP_TOL (relative to |ll|; the measured ll error is ~2e-14). They
    # don't change the returned values; callers whose results feed discrete decisions (LER) use them to
    # fall back to the exact fit, or for an init tie pass in numpy's exact moments (m_in, s2_in).
    # -----------------------------------------------------------------------------------------------
    @_nb.njit(cache=True, fastmath=False)
    def _zip_em_nb(k, logfact, counts, zero_first, n_zero, n_total, sum_w, lamb, pi, stop_diff, max_iter, eps):
        n_iter = 0
        prev = 0.
        certain = True
        nz = float(n_zero)
        nn = float(n_total - n_zero)
        m = k.shape[0]
        while True:
            v = pi / (pi + np.exp(-lamb) * (1 - pi))
            pi = nz * v / n_total
            lamb = sum_w / (nz * (1 - v) + nn)
            ll = 0.
            for j in range(m):
                kj = k[j]
                if kj == 0:
                    t = -lamb
                else:
                    t = kj * np.log(lamb) - logfact[j] - lamb
                p = (1 - pi) * min(np.exp(t), 1.)
                if j == 0 and zero_first:
                    p += pi
                ll += np.log(max(p, eps)) * counts[j]
            if n_iter > 0:
                d = abs(ll - prev)
                if abs(d - stop_diff) <= _STOP_TOL * (abs(ll) + abs(prev)):
                    certain = False
                if d < stop_diff:
                    return lamb, pi, ll, True, certain
                if n_iter > max_iter:
                    return lamb, pi, ll, False, certain
            prev = ll
            n_iter += 1

    @_nb.njit(cache=True)
    def _zip_fit_window_nb(window, stop_diff, max_iter, eps, max_hist, m_in, s2_in):
        """Whole `ZIP.fit` for a 1-D integer window (default initialisation; moments m_in, s2_in unless NaN).

        Returns (status, lamb, pi, ll, converged, init_certain, stop_certain); status 0 = all zeros,
        1 = no zeros (mean), 2 = EM result, -1 = unsupported (negative or very large counts) -> caller uses
        the exact path.
        """
        n = window.shape[0]
        n_zero = 0
        s = 0.
        mx = 0
        for i in range(n):
            x = window[i]
            if x < 0:
                return -1, 0., 0., 0., False, False, False
            if x == 0:
                n_zero += 1
            if x > mx:
                mx = x
            s += x
        if n_zero == n:
            return 0, 0., 0., 0., True, True, True
        if m_in == m_in:
            m, s2, certain = m_in, s2_in, True
        else:
            m = s / n
            # moment estimators (ZIP.zip_moment_estimators)
            ss = 0.
            for i in range(n):
                d = window[i] - m
                ss += d * d
            s2 = ss / n
            certain = abs(m - s2) > _INIT_TOL * max(m, s2)
        if m >= s2:
            pi = 0.
            lamb = m
        else:
            lamb = (s2 + m * m) / m - 1
            pi = (s2 - m) / (s2 + m * m - m)
        if n_zero == 0:
            return 1, s / n, 0., np.nan, True, True, True
        if mx > max_hist:
            return -1, 0., 0., 0., False, False, False
        hist = np.zeros(mx + 1, dtype=np.int64)
        for i in range(n):
            hist[window[i]] += 1
        nu = 0
        for v in range(mx + 1):
            if hist[v] > 0:
                nu += 1
        k = np.empty(nu, dtype=np.float64)
        logfact = np.empty(nu, dtype=np.float64)
        counts = np.empty(nu, dtype=np.float64)
        j = 0
        for v in range(mx + 1):
            if hist[v] > 0:
                k[j] = v
                logfact[j] = math.lgamma(v + 1.)
                counts[j] = hist[v]
                j += 1
        lamb, pi, ll, conv, c = _zip_em_nb(k, logfact, counts, True, n_zero, n, s, lamb, pi, stop_diff, max_iter,
                                           eps)
        return 2, lamb, pi, ll, conv, certain, c

    @_nb.njit(cache=True)
    def _zip_fit_counts_nb(k, logfact, cnt, n, stop_diff, max_iter, eps):
        """`ZIP.fit` (default initialisation) from a histogram: values k (sorted, k[0] == 0, float64), their
        counts cnt (may contain zeros) and n = cnt.sum(). Returns (status, lamb, pi, certain) with the
        statuses of `_zip_fit_window_nb`; status 0 (all zeros, or an empty window, which `fit` also treats
        as all zeros) returns lamb = 0."""
        n_zero = cnt[0]
        if n_zero == n:
            return 0, 0., 0., True
        s = 0.
        for j in range(k.shape[0]):
            s += k[j] * cnt[j]
        m = s / n
        if n_zero == 0:
            return 1, m, 0., True
        ss = 0.
        for j in range(k.shape[0]):
            d = k[j] - m
            ss += cnt[j] * d * d
        s2 = ss / n
        certain = abs(m - s2) > _INIT_TOL * max(m, s2)
        if m >= s2:
            pi = 0.
            lamb = m
        else:
            lamb = (s2 + m * m) / m - 1
            pi = (s2 - m) / (s2 + m * m - m)
        lamb, pi, ll, conv, c = _zip_em_nb(k, logfact, cnt, True, n_zero, n, s, lamb, pi, stop_diff, max_iter, eps)
        return 2, lamb, pi, certain and c

    @_nb.njit(cache=True)
    def _ler_mus_nb(env_a, env_b, starts, ends, stop_diff, max_iter, eps, max_hist):
        """ZIP lambda of ``concatenate((env_a with [starts[c], ends[c]) removed, env_b))`` for every candidate
        c, from one histogram of env_a + env_b minus each candidate's segment. Returns (mus, status,
        certain, exact): status -1 everywhere if the inputs are unsupported (negative or very large values);
        exact[c] when the result is bit-identical to `ZIP.fit`'s (status 0 or 1, or pi = 0 throughout,
        where lambda is sum / n as in `fit`)."""
        nc = starts.shape[0]
        mus = np.zeros(nc)
        status = np.full(nc, -1, dtype=np.int64)
        certain = np.zeros(nc, dtype=np.bool_)
        exact = np.zeros(nc, dtype=np.bool_)
        mx = 0
        for x in env_a:
            if x < 0:
                return mus, status, certain, exact
            mx = max(mx, x)
        for x in env_b:
            if x < 0:
                return mus, status, certain, exact
            mx = max(mx, x)
        if mx > max_hist:
            return mus, status, certain, exact
        hist = np.zeros(mx + 1, dtype=np.int64)
        for x in env_a:
            hist[x] += 1
        for x in env_b:
            hist[x] += 1
        idx = np.full(mx + 1, -1, dtype=np.int64)
        nu = 0
        for v in range(mx + 1):
            if hist[v] > 0 or v == 0:  # value 0 always present, so k[0] == 0
                idx[v] = nu
                nu += 1
        k = np.empty(nu)
        logfact = np.empty(nu)
        full = np.empty(nu)
        for v in range(mx + 1):
            j = idx[v]
            if j >= 0:
                k[j] = v
                logfact[j] = math.lgamma(v + 1.)
                full[j] = hist[v]
        n_full = env_a.shape[0] + env_b.shape[0]
        for c in range(nc):
            cnt = full.copy()
            a, b = starts[c], ends[c]
            for i in range(a, b):
                cnt[idx[env_a[i]]] -= 1
            st, lamb, pi, cert = _zip_fit_counts_nb(k, logfact, cnt, n_full - (b - a), stop_diff, max_iter, eps)
            mus[c] = lamb
            status[c] = st
            certain[c] = cert
            exact[c] = st == 0 or st == 1 or pi == 0.
        return mus, status, certain, exact


    # ---- one EM iteration of `ZIP._fit_fast` in a single call, bit-identical to the numpy version ------------
    # First sum, (v where zero else 0.0): adding 0.0 changes nothing, so each of _pw_masked's partial sums is v
    # added to itself as many times as its range has zeros. With per-lane zero counts (the leaves of the tree
    # start at multiples of 8, so lane j is index j mod 8), every leaf is a lookup in a table of repeated
    # additions of v, combined in _pw_masked's order.
    @_nb.njit(cache=True)
    def _zero_counts(mask):
        n = mask.shape[0]
        pref = np.zeros(n + 1, np.int32)
        lane = np.zeros((8, n // 8 + 2), np.int32)
        for i in range(n):
            pref[i + 1] = pref[i] + (1 if mask[i] else 0)
        for r in range(8):
            q = 0
            for i in range(r, n, 8):
                lane[r, q + 1] = lane[r, q] + (1 if mask[i] else 0)
                q += 1
            while q + 1 < lane.shape[1]:
                lane[r, q + 1] = lane[r, q]
                q += 1
        return pref, lane

    @_nb.njit(cache=True)
    def _pw_counted(pref, lane, tab, lo, n):
        if n < 8:
            return tab[pref[lo + n] - pref[lo]]
        elif n <= 128:
            m = n - (n % 8)
            q0 = lo // 8
            q1 = (lo + m) // 8
            r0 = tab[lane[0, q1] - lane[0, q0]]
            r1 = tab[lane[1, q1] - lane[1, q0]]
            r2 = tab[lane[2, q1] - lane[2, q0]]
            r3 = tab[lane[3, q1] - lane[3, q0]]
            r4 = tab[lane[4, q1] - lane[4, q0]]
            r5 = tab[lane[5, q1] - lane[5, q0]]
            r6 = tab[lane[6, q1] - lane[6, q0]]
            r7 = tab[lane[7, q1] - lane[7, q0]]
            res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
            a = tab[1]
            for _ in range(pref[lo + n] - pref[lo + m]):
                res += a
            return res
        else:
            n2 = n // 2
            n2 -= n2 % 8
            return _pw_counted(pref, lane, tab, lo, n2) + _pw_counted(pref, lane, tab, lo + n2, n - n2)

    @_nb.njit(cache=True)
    def _masked_sum_zero(pref, lane, a):
        """`_masked_sum(mask, a, 0.)` for a >= 0, from `_zero_counts(mask)`."""
        tab = np.empty(17)
        tab[0] = 0.0
        for c in range(1, 17):
            tab[c] = tab[c - 1] + a
        res = 0.0
        n = pref.shape[0] - 1
        lo = 0
        while lo < n:
            m = min(8192, n - lo)
            res += _pw_counted(pref, lane, tab, lo, m)
            lo += m
        return res

    # Second sum, ((1 - v) where zero else 1.0): the same additions as _pw_masked, the value picked by indexing
    # instead of a branch (the mask is random, so the branch is mispredicted about half the time).
    @_nb.njit(cache=True)
    def _pw_indexed(m8, lo, n, ab):
        if n < 8:
            res = 0.0
            for i in range(lo, lo + n):
                res += ab[m8[i]]
            return res
        elif n <= 128:
            r0 = ab[m8[lo]]
            r1 = ab[m8[lo + 1]]
            r2 = ab[m8[lo + 2]]
            r3 = ab[m8[lo + 3]]
            r4 = ab[m8[lo + 4]]
            r5 = ab[m8[lo + 5]]
            r6 = ab[m8[lo + 6]]
            r7 = ab[m8[lo + 7]]
            i = 8
            m = n - (n % 8)
            while i < m:
                r0 += ab[m8[lo + i]]
                r1 += ab[m8[lo + i + 1]]
                r2 += ab[m8[lo + i + 2]]
                r3 += ab[m8[lo + i + 3]]
                r4 += ab[m8[lo + i + 4]]
                r5 += ab[m8[lo + i + 5]]
                r6 += ab[m8[lo + i + 6]]
                r7 += ab[m8[lo + i + 7]]
                i += 8
            res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
            while i < n:
                res += ab[m8[lo + i]]
                i += 1
            return res
        else:
            n2 = n // 2
            n2 -= n2 % 8
            return _pw_indexed(m8, lo, n2, ab) + _pw_indexed(m8, lo + n2, n - n2, ab)

    @_nb.njit(cache=True)
    def _masked_sum_indexed(m8, a, b):
        """`_masked_sum(mask, a, b)` with `m8 = mask.view(np.uint8)`."""
        ab = np.empty(2)
        ab[0] = b
        ab[1] = a
        res = 0.0
        n = m8.shape[0]
        lo = 0
        while lo < n:
            m = min(8192, n - lo)
            res += _pw_indexed(m8, lo, m, ab)
            lo += m
        return res

    @_nb.njit(cache=True)
    def _em_step(pref, lane, m8, v, n_obs, sum_w, kf, logfact, buf):
        """M-step and the log-likelihood terms before exp: buf[:-1] = xlogy(k, lamb) - logfact - lamb, and
        buf[-1] = -lamb for the next E-step. math.log is the C library's log, as in scipy's xlogy."""
        pi = _masked_sum_zero(pref, lane, v) / n_obs
        lamb = sum_w / _masked_sum_indexed(m8, 1 - v, 1.)
        if not (lamb >= 0):
            return pi, lamb, False
        log_lamb = math.log(lamb) if lamb > 0 else -math.inf
        n = kf.shape[0]
        for i in range(n):
            x = kf[i] * log_lamb if kf[i] != 0 else 0.0  # xlogy: 0 where k == 0
            buf[i] = (x - logfact[i]) - lamb
        buf[n] = -lamb
        return pi, lamb, True

    @_nb.njit(cache=True)
    def _ll_clip(t, pi, zero_first, eps):
        """(1 - pi) * minimum(exp_terms, 1), pi added to the count-0 term, then maximum(., eps): in place."""
        q = 1 - pi
        for i in range(t.shape[0]):
            e = t[i]
            t[i] = q * (e if e < 1. else 1.)
        if zero_first:
            t[0] += pi
        for i in range(t.shape[0]):
            if not (t[i] > eps):
                t[i] = eps

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

# `--fast-math` switch; `configure_fast_math` is called by `peak_calling` before any worker process is
# created (workers inherit/receive the same setting).
FAST_MATH = False


def configure_fast_math(enabled):
    """Turn the --fast-math kernels on or off. Without numba they stay off, so results are exact. Returns the active
    setting."""
    global FAST_MATH
    FAST_MATH = bool(enabled) and _HAS_NUMBA
    return FAST_MATH


def _apply_fast_math(enabled):
    """`register_option` hook for `peak_calling(fast_math=...)` / `--fast-math`."""
    if not configure_fast_math(enabled) and enabled:
        return "--fast-math needs numba, which could not be imported; using the exact fits instead."
    return None


register_option("fast_math", False, _apply_fast_math)


def numba_warmup():
    """Initialise/compile the Numba kernels once, so forked pool workers inherit them instead of each
    paying the compiler start-up (~2-3 s per process). No effect on results."""
    if _HAS_NUMBA:
        m = np.zeros(300, dtype=bool)
        m[::3] = True
        _masked_sum(m, 0.5, 1.0)
        if FAST_MATH:
            for dt in (np.int8, np.int16, np.int32, np.int64):
                _zip_fit_window_nb(np.array([0, 1, 2, 0], dtype=dt), 1e-4, 1000, np.finfo(float).eps, 1 << 20, np.nan,
                                   np.nan)
            k = np.arange(3, dtype=np.float64)
            _zip_em_nb(k, gammaln(k + 1), np.ones(3, dtype=np.float64), True, 1, 3, 3., 1., 0.3, 1e-4, 1000,
                       np.finfo(float).eps)
            se = np.array([0, 1], dtype=np.int64)
            for dt in (np.int8, np.int16, np.int32, np.int64):
                e = np.array([0, 1, 2, 0, 3], dtype=dt)
                _ler_mus_nb(e, e, se, se + 1, 1e-4, 1000, np.finfo(float).eps, 1 << 20)


_EPS = np.finfo(float).eps


def _unique_counts(window):
    """``np.unique(window, return_counts=True)``; for non-negative integer windows from a bincount, which gives the
    same values, counts and dtypes without sorting the window. Windows with counts of 2^20 or more (the bincount
    would allocate one slot per value up to the largest) and uint64 windows (which ``np.bincount`` rejects before
    NumPy 2.1) use ``np.unique``."""
    if (window.ndim == 1 and window.dtype.kind in "iu" and window.dtype != np.uint64 and window.shape[0]
            and window.min() >= 0 and window.max() < 1 << 20):
        bc = np.bincount(window)
        u = np.flatnonzero(bc)
        return u.astype(window.dtype), bc[u]
    return np.unique(window, return_counts=True)


class _LLCache:
    """Per-fit invariants of the ZIP log-likelihood over the unique counts of a window."""
    __slots__ = ("k", "logfact", "counts", "zero_first")

    def __init__(self, u_ele, c_ele):
        self.k = u_ele - np.asarray(0)   # same promotion as scipy's ``asarray(k) - asarray(loc)``
        self.logfact = gammaln(self.k + 1)
        self.counts = c_ele
        self.zero_first = u_ele[0] == 0  # u_ele is sorted and unique

    @staticmethod
    def supported(u_ele):
        return u_ele.ndim == 1 and u_ele.dtype.kind in "iu" and u_ele.shape[0] > 0 and u_ele[0] >= 0

    def log_likelihood(self, pi, lamb):
        """Bit-identical to ``ZIP._log_likelihood_core(u_ele, c_ele, pi, lamb)`` for lamb >= 0."""
        u_pmf = (1 - pi) * np.minimum(np.exp(xlogy(self.k, lamb) - self.logfact - lamb), 1.)
        if self.zero_first:
            u_pmf[0] += pi
        return (np.log(np.maximum(u_pmf, _EPS)) * self.counts).sum()


class StatModel(ABC):
    def __init__(self, init_mu=None, init_variance=None, init_pi=None, max_iter=1000, stop_diff=0.0001, debug=False,
                 output_to=""):
        self.init_mu = init_mu
        self.init_variance = init_variance
        self.init_pi = init_pi
        self.max_iter = max_iter
        self.stop_diff = stop_diff
        self.debug = debug
        self.output_to = output_to
        self.infinitesimal = np.finfo(float).eps
        super().__init__()

    @abstractmethod
    def fit(self, window):
        pass

    @abstractmethod
    def sf(self, peak_mu, peak_var, peak_pi, le_mu, le_var, le_pi):
        pass

    @abstractmethod
    def lrt(self, group_1_obs, group_2_obs):
        pass


class Poisson(StatModel):
    def fit(self, window):
        """

        Returns
        -------
        mu : float

        var : float

        pi : None

        llc : float

        convergence : bool

        """
        m = np.mean(window)
        return m, m, 0, None, True

    def sf(self, peak_mu, peak_var, peak_pi, le_mu, le_var, le_pi):
        """

        Parameters
        ----------
        peak_mu
        peak_var
        peak_pi
        le_mu
        le_var
        le_pi

        Returns
        -------

        """
        from scipy.stats import poisson
        return poisson.sf(peak_mu, le_mu)

    @staticmethod
    def _max_log_likelihood(obs):
        obs = np.asarray(obs, dtype=float)
        if obs.size == 0:
            return 0.
        m = obs.mean()
        if m <= 0:
            return 0.
        return float(np.sum(poisson.logpmf(obs, m)))

    def lrt(self, group_1_obs, group_2_obs):
        """
        Likelihood ratio test: separate Poisson rates vs one shared rate (chi-square, 1 df).

        Returns
        -------
        statistic : float
        p_value : float
        """
        g1 = np.asarray(group_1_obs)
        g2 = np.asarray(group_2_obs)
        statistic = 2 * (Poisson._max_log_likelihood(g1) + Poisson._max_log_likelihood(g2)
                         - Poisson._max_log_likelihood(np.concatenate((g1, g2))))
        statistic = max(statistic, 0.)
        return statistic, chi2.sf(statistic, df=1)


class ZIP(StatModel):
    @staticmethod
    def zip_moment_estimators(windows):
        """
        Moments estimators of ZIP
        :param windows: array-like
        :return: Corrected MMEs (lambda, pi)
        """
        s2 = windows.var()
        m = windows.mean()
        m2 = m ** 2
        if m >= s2:
            pi_mo = 0
            lamb_mo = m
        else:
            lamb_mo = (s2 + m2) / m - 1
            pi_mo = (s2 - m) / (s2 + m2 - m)

        return lamb_mo, pi_mo

    @staticmethod
    def _log_likelihood_core(count, count_numbers, pi, lamb):
        smallest = np.finfo(float).eps
        # estimate log likelihood
        # compute the Poisson PMF scaled by the non-zero-inflation component (i.e., the "Poisson part").
        u_pmf = (1 - pi) * _poisson_pmf(count, lamb)
        # handle the zero-inflation part correctly
        u_pmf[np.where(count == 0)] += pi
        u_pmf[u_pmf < smallest] = smallest
        likelihood = (np.log(u_pmf) * count_numbers).sum()
        return likelihood

    @staticmethod
    def log_likelihood(observations, pi, lamb):
        """
        Compute the log-likelihood of a zero-inflated Poisson (ZIP) model
        given observed count data.

        Parameters
        ----------
        observations : array-like
            A 1D array or list of observed count data (non-negative integers).
        pi : float
            The zero-inflation probability (0 <= pi <= 1), representing the probability
            of structural zeros in the ZIP model.
        lamb : float
            The Poisson mean (lambda > 0) for the count-generating part of the model.

        Returns
        -------
        float
            The total log-likelihood of the observed data under the specified zero-inflated Poisson model.

        Notes
        -----
            The ZIP model assumes that the probability mass function is:
                P(X=0) = pi + (1 - pi) * exp(-lambda)
                P(X=k) = (1 - pi) * Poisson(lambda) for k > 0

        """
        # extract unique observed values (e.g., 0, 1, 2, ...) and their frequencies
        u_ele, c_ele = np.unique(observations, return_counts=True)
        # estimate log likelihood
        return ZIP._log_likelihood_core(u_ele, c_ele, pi, lamb)

    def fit(self, window):
        """
        EM for Zero-inflated Poisson

        Parameters
        ----------
        window :
            array-like

        Returns
        -------
        mu : float

        var : float
            placeholder, the value is equal to mu
        pi : float

        llc : float

        convergence : bool

        """
        zero_elements = window == 0
        zs = zero_elements.sum()

        # if there's no non-zero observation
        if zs == window.shape[0]:
            return 0, 0, 0, 0, True

        if self.init_mu is None or self.init_pi is None:
            init_lamb, init_pi = ZIP.zip_moment_estimators(windows=window)
        else:
            init_lamb = self.init_mu
            init_pi = 0.8
        lamb = init_lamb
        pi = init_pi
        n_iter = 0
        hat_z = np.zeros(len(window))

        if zs == 0:
            m = window.mean()
            return m, m, 0, np.nan, True

        I = len(window)
        prev_likelihood = 0.
        likelihoods = []
        u_ele, c_ele = _unique_counts(window)
        if _HAS_NUMBA and not self.debug and window.ndim == 1:
            fast = self._fit_fast(window, zero_elements, u_ele, c_ele, I, lamb, pi)
            if fast is not None:
                return fast
        while True:
            # expectation
            hat_z[zero_elements] = pi / (pi + np.exp(-lamb) * (1 - pi))
            # maximization
            pi = hat_z.sum() / I
            indicator = 1 - hat_z
            lamb = (indicator * window).sum() / indicator.sum()
            # estimate likelihood
            likelihood = ZIP._log_likelihood_core(u_ele, c_ele, pi, lamb)
            likelihoods.append(likelihood)
            if n_iter > 0:
                if abs(likelihood - prev_likelihood) < self.stop_diff:
                    if self.debug and self.output_to != "":
                        import matplotlib.pyplot as plt
                        plt.plot(likelihoods)
                        plt.ylabel('Log-likelihood')
                        plt.xlabel('Iteration')
                        plt.tight_layout()
                        plt.savefig(self.output_to, bbox_inches="tight", transparent=True)
                    return lamb, lamb, pi, likelihood, True
                if n_iter > self.max_iter:
                    return lamb, lamb, pi, likelihood, False
            prev_likelihood = likelihood
            n_iter += 1

    def fit_fast_math(self, window):
        """--fast-math: `fit` computed by one compiled kernel; agrees with `fit` to ~1e-12 relative, not
        bit for bit. Used for the final local background of a tested window, whose fit feeds continuous
        quantities. Discrete decisions (LER masking) use the kernel only where `_ler_fast_ok` and the
        certified LER paths below prove the decision equals the exact fit's; thresholds always use `fit`.
        Falls back to `fit` when unsupported."""
        if _HAS_NUMBA and not self.debug and (self.init_mu is None or self.init_pi is None) \
                and isinstance(window, np.ndarray) and window.ndim == 1 and window.dtype.kind in "iu" \
                and window.shape[0] > 0:
            st, lamb, pi, ll, conv, _, _ = _zip_fit_window_nb(window, float(self.stop_diff), int(self.max_iter),
                                                              _EPS, 1 << 20, np.nan, np.nan)
            if st == 0:
                return 0, 0, 0, 0, True
            if st == 1:
                return lamb, lamb, 0, np.nan, True
            if st == 2:
                return lamb, lamb, pi, ll, conv
        return self.fit(window)

    def _fit_fast(self, window, zero_elements, u_ele, c_ele, I, lamb, pi):
        """
        Same EM iterations as `fit`, without materialising hat_z / indicator arrays.

        hat_z is v on zero positions and 0 elsewhere, indicator = 1 - hat_z, so their sums are masked
        sums with numpy's summation tree, and for 0 <= v <= 1 (indicator * window) equals the float64
        cast of window bit for bit. Returns None (caller runs the original loop from the start) whenever
        a precondition does not hold, so results are always identical to the original implementation.

        Each iteration is one compiled call (`_em_step`: both masked sums, the M-step and the log-likelihood
        terms before exp) plus numpy's exp and log, the only operations whose results depend on the
        implementation. Everything else is correctly rounded arithmetic in the same order as the numpy code.
        The next E-step's exp(-lamb) is computed in the same np.exp call as the log-likelihood terms.
        """
        sum_w = window.astype(np.float64).sum()
        if not np.isfinite(sum_w) or not _LLCache.supported(u_ele):
            return None
        k = u_ele - np.asarray(0)   # same promotion as scipy's ``asarray(k) - asarray(loc)``
        kf = k.astype(np.float64)
        logfact = gammaln(k + 1)
        zero_first = bool(u_ele[0] == 0)  # u_ele is sorted and unique
        n_u = k.shape[0]
        buf = np.empty(n_u + 1)
        terms = buf[:n_u]
        mask = np.ascontiguousarray(zero_elements)
        pref, lane = _zero_counts(mask)
        m8 = mask.view(np.uint8)
        exp_neg_lamb = np.exp(-lamb)
        n_iter = 0
        prev_likelihood = 0.
        while True:
            v = pi / (pi + exp_neg_lamb * (1 - pi))
            if not (0. <= v <= 1.):
                return None
            pi_f, lamb_f, ok = _em_step(pref, lane, m8, float(v), I, float(sum_w), kf, logfact, buf)
            pi, lamb = np.float64(pi_f), np.float64(lamb_f)
            if not ok:
                return None
            np.exp(buf, out=buf)
            exp_neg_lamb = buf[n_u]
            _ll_clip(terms, pi_f, zero_first, _EPS)
            np.log(terms, out=terms)
            likelihood = (terms * c_ele).sum()
            if n_iter > 0:
                if abs(likelihood - prev_likelihood) < self.stop_diff:
                    return lamb, lamb, pi, likelihood, True
                if n_iter > self.max_iter:
                    return lamb, lamb, pi, likelihood, False
            prev_likelihood = likelihood
            n_iter += 1

    def lrt(self, group_1_obs, group_2_obs):
        """
        Perform a likelihood ratio test (LRT) to compare two zero-inflated Poisson populations.

        This method tests the null hypothesis that both groups share the same
        ZIP parameters (lambda and pi) versus the alternative that each group
        has its own parameters.

        Parameters
        ----------
        group_1_obs : array-like
            Observed count data for group 1 (non-negative integers).
        group_2_obs : array-like
            Observed count data for group 2 (non-negative integers).

        Returns
        -------
        statistic : float
            The LRT statistic, computed as:
                W = 2 * (logL_group1 + logL_group2 - logL_pooled)
        p_value : float
            The p-value from the chi-square distribution with 2 degrees of freedom.
        """
        # convert input to NumPy arrays for consistent numerical operations
        group_1_obs = np.asarray(group_1_obs)
        group_2_obs = np.asarray(group_2_obs)

        # estimate ZIP parameters for each group using self.fit()
        lamb1, _, pi1, _, _ = self.fit(group_1_obs)
        lamb2, _, pi2, _, _ = self.fit(group_2_obs)

        # compute log-likelihoods under the unrestricted model (each group has its own params)
        loglik1 = ZIP.log_likelihood(group_1_obs, pi1, lamb1)
        loglik2 = ZIP.log_likelihood(group_2_obs, pi2, lamb2)

        # combine both groups and fit a common ZIP model (under H0)
        merged_obs = np.concatenate((group_1_obs, group_2_obs))
        lamb0, _, pi0, _, _ = self.fit(np.asarray(merged_obs))

        # compute log-likelihood under the null hypothesis (shared parameters)
        loglik_null = ZIP.log_likelihood(merged_obs, pi0, lamb0)

        # likelihood ratio test statistic
        statistic = 2 * (loglik1 + loglik2 - loglik_null)

        # compute p-value from chi-square distribution with 2 degrees of freedom
        p_value = chi2.sf(statistic, df=2)
        return statistic, p_value

    def lrt_fast_math(self, group_1_obs, group_2_obs):
        """--fast-math: `lrt` with the three fits from the compiled kernel, which also returns
        the log-likelihood at the fitted parameters (the exact `log_likelihood` is used where it doesn't:
        windows without zeros, or kernel fallbacks). The fits sit at the likelihood optimum, so the
        statistic is insensitive to first order to the kernel's ~1e-11 parameter drift. Falls back to `lrt`
        when the kernel can't be used."""
        g1, g2 = np.asarray(group_1_obs), np.asarray(group_2_obs)
        if not (_HAS_NUMBA and not self.debug and (self.init_mu is None or self.init_pi is None)
                and g1.ndim == 1 and g2.ndim == 1 and g1.dtype.kind in "iu" and g2.dtype.kind in "iu"
                and g1.shape[0] > 0 and g2.shape[0] > 0):
            return self.lrt(group_1_obs, group_2_obs)
        sd, mi = float(self.stop_diff), int(self.max_iter)

        def loglik(obs):
            r = _zip_fit_window_nb(obs, sd, mi, _EPS, 1 << 20, np.nan, np.nan)
            if r[0] == 0:
                return 0.  # all zeros: lamb = pi = 0 and every pmf is 1
            if r[0] == 2:
                return r[3]
            lamb, _, pi, _, _ = self.fit(obs) if r[0] < 0 else (r[1], r[1], 0., 0., True)
            return ZIP.log_likelihood(obs, pi, lamb)

        statistic = 2 * (loglik(g1) + loglik(g2) - loglik(np.concatenate((g1, g2))))
        return statistic, _chi2_sf_df2(statistic)

    @staticmethod
    def zip_cdf(x, pi, lambda_):
        """

        Parameters
        ----------
        x
        pi
        lambda_

        Returns
        -------

        """
        assert x >= 0, "zip_cdf, x should > 0 (x=%f)" % x
        p = pi + (1 - pi) * poisson.cdf(x, lambda_)
        if p > 1:
            p = 1
        elif p < 0:
            p = 0
        return p

    def sf(self, peak_mu, peak_var, peak_pi, le_mu, le_var, le_pi):
        from scipy.stats import poisson
        return poisson.sf(peak_mu, le_mu)


def _chi2_sf_df2(x):
    """chi2.sf(x, df=2) without scipy's per-call overhead: exp(-x / 2) on the support x >= 0 (within 1e-12
    relative of scipy), 1 below it, and 0 once exp(-x / 2) leaves the normal range (scipy returns 0 from
    x ~ 1432.7 and subnormals just below; either way p < 1e-307)."""
    if x != x:
        return np.nan
    if x <= 0:
        return 1.
    return 0. if x / 2 > 7.09782712893383996843e2 else math.exp(-x / 2)


def lrt_background(stat_tester, window, background):
    """LRT of a tested window against its local background: compiled kernel with --fast-math."""
    if FAST_MATH and isinstance(stat_tester, ZIP):
        return stat_tester.lrt_fast_math(window, background)
    return stat_tester.lrt(window, background)


def fit_background(stat_tester, window):
    """Final local-background fit of a tested window: compiled kernel with --fast-math, exact otherwise."""
    if FAST_MATH and isinstance(stat_tester, ZIP):
        return stat_tester.fit_fast_math(window)
    return stat_tester.fit(window)


# ---------------------------------------------------------------------------------------------------
# --fast-math in LER: the local-environment refinement only keeps discrete decisions (mask a sub-peak or
# not), so its fits may come from the kernel as long as every decision is certified to equal the exact
# fit's. A decision is certified when the compared quantities are further from their cutoff than the
# kernel's error bound (_LER_TOL relative; exact zeros carry no error); otherwise the caller redoes the
# exact fits. LER output is then identical to the exact path's, and only `fit_background` drifts.
# ---------------------------------------------------------------------------------------------------
def _ler_fast_ok(stat_tester, *windows):
    return FAST_MATH and _HAS_NUMBA and isinstance(stat_tester, ZIP) and not stat_tester.debug \
        and (stat_tester.init_mu is None or stat_tester.init_pi is None) \
        and all(isinstance(w, np.ndarray) and w.ndim == 1 and w.dtype.kind in "iu" for w in windows)


def _certified_ler_mus(stat_tester, env_l, env_r, se_l, se_r):
    """`bg_mus` of bgIQR's many-candidate LER (candidates in se_l, then se_r), or None when any
    ``v < outlier_t`` decision could differ from the exact fits'.

    Kernel values carry a relative error bound (_LER_TOL), bit-exact ones none, and the threshold
    (q1 - IQR) moves by at most 3x the largest bound. Ties are common here (masking sub-peaks with the
    same counts leaves identical histograms), and only exact values can resolve them, so those calls fall
    back to the exact fits; refitting just the candidates near the threshold's order statistics refits
    almost all of them.
    """
    if not _ler_fast_ok(stat_tester, env_l, env_r):
        return None
    mus, errs = [], []
    for env_a, env_b, coords in ((env_l, env_r, se_l), (env_r, env_l, se_r)):
        if not coords:
            continue
        st = np.array([b for b, _ in coords], dtype=np.int64)
        en = np.array([e for _, e in coords], dtype=np.int64)
        if (st < 0).any() or (en < st).any():
            return None
        en = np.minimum(en, env_a.shape[0])
        st = np.minimum(st, en)
        m, status, cert, exact = _ler_mus_nb(np.ascontiguousarray(env_a), np.ascontiguousarray(env_b), st, en,
                                             float(stat_tester.stop_diff), int(stat_tester.max_iter), _EPS, 1 << 20)
        if (status < 0).any() or not cert.all() or not np.isfinite(m).all():
            return None
        mus.append(m)
        errs.append(np.where(exact, 0., _LER_TOL * np.abs(m)))
    mus, errs = np.concatenate(mus), np.concatenate(errs)
    if errs.max() > 0:
        outlier_t, _ = IQR.get_outlier_threshold(list(mus))
        if not (np.abs(mus - outlier_t) > errs + 3 * errs.max()).all():
            return None
    return list(mus)


def _kernel_mu_is_exact(r):
    """A `_zip_fit_window_nb` result whose lambda is bit-identical to `ZIP.fit`'s: all zeros, no zeros
    (mean), or pi = 0 throughout (lambda = sum / n; pi starts at 0 from the moments and EM keeps it)."""
    return r[0] in (0, 1) or r[2] == 0.


def _certified_fit(stat_tester, window):
    """Kernel fit whose stopping decisions match the exact fit's, or None. An initialisation near-tie is
    resolved with numpy's moments, which are bit-identical to `ZIP.zip_moment_estimators`'s."""
    sd, mi = float(stat_tester.stop_diff), int(stat_tester.max_iter)
    r = _zip_fit_window_nb(window, sd, mi, _EPS, 1 << 20, np.nan, np.nan)
    if r[0] >= 0 and not r[5]:
        r = _zip_fit_window_nb(window, sd, mi, _EPS, 1 << 20, float(window.mean()), float(window.var()))
    return r if r[0] >= 0 and r[5] and r[6] else None


def _certified_ler_single(stat_tester, peak_window, background_window, fdr_target, enable_eler, peak_threshold):
    """The few-candidate LER decision ``sf(mu_pk, mu_bg) < fdr_target or (enable_eler and mu_pk >
    peak_threshold)`` from kernel fits, or None when it could differ from the exact fits' decision."""
    if not _ler_fast_ok(stat_tester, peak_window, background_window):
        return None
    pk, bg = _certified_fit(stat_tester, peak_window), _certified_fit(stat_tester, background_window)
    if pk is None or bg is None:
        return None
    mu_pk, mu_bg = pk[1], bg[1]
    e_pk = 0. if _kernel_mu_is_exact(pk) else _LER_TOL * abs(mu_pk)
    if enable_eler:
        if abs(mu_pk - peak_threshold) <= e_pk:
            return None
        if mu_pk > peak_threshold:
            return True
    if bg[0] == 0 or not mu_bg > 0:  # degenerate background: leave it to the exact path
        return None
    k = math.floor(mu_pk)  # poisson.sf(mu_pk, mu_bg) == pdtrc(floor(mu_pk), mu_bg) for mu_pk >= 0
    if e_pk > 0 and min(mu_pk - k, k + 1 - mu_pk) <= e_pk:
        return None
    p = pdtrc(k, mu_bg)
    if not abs(p - fdr_target) > 1e-3 * fdr_target:
        return None
    return bool(p < fdr_target)


class IQR(ABC):
    @staticmethod
    def get_outlier_threshold(data, direction=-1):
        """
        Get outlier threshold

        Parameters
        ----------
        data :
        direction : int
            Which direction of outlier threshold to be returned. 1 for upper, 0 for both, -1 for lower
        Returns
        -------
        lower_bound : int or None
            Lower threshold for outlier detection
        upper_bound : int or None
            Upper threshold for outlier detection
        """
        q1 = np.quantile(data, 0.25)
        q3 = np.quantile(data, 0.75)
        iqr = q3 - q1
        scale = 1.
        if direction == 1:
            return None, q3 + scale * iqr
        elif direction == -1:
            return q1 - scale * iqr, None
        else:
            return q1 - scale * iqr, q3 + scale * iqr

    @staticmethod
    def atom_ler(bed_handler, chromosome, query_start, query_end, queried_peaks,
                 small_window_threshold=4, peak_in_bg_threshold=1, offset=0):
        """
        Atom operation for local env refinement

        Parameters
        ----------
        bed_handler : pysam.TabixFile
            pysam.TabixFile handler to the bed file which stores information about all peaks
        chromosome : str
            Name of the chromosome / contig
        query_start : int
            0-based start coordinate
        query_end : int
            0-based end coordinate
        queried_peaks :

        small_window_threshold : int
            Candidate peaks with lengths shorter than this value will be skipped
        peak_in_bg_threshold : float
            Candidate peaks with density higher than this value will be removed from the local environment
        offset : int


        Returns
        -------
        se_coords : list of tuples
            List of peak coordinates (relative, tuple)
        re_coords : list of tuples
            List of peak coordinates (absolute, tuple)
        densities : List of floats
            List of peak densities
        """
        se_coords = []
        re_coords = []
        densities = []

        query_start = query_start if query_start >= 0 else 0
        for sub_peak in bed_handler.fetch(chromosome, query_start, query_end, parser=pysam.asTuple()):
            sp_start = int(sub_peak[1])
            sp_start = sp_start if sp_start >= 0 else 0
            sp_end = int(sub_peak[2])
            k = "{l}-{d}".format(l=sp_end - sp_start, d=sub_peak[4])
            if sp_start < query_start:
                sp_start = query_start
            if sp_end > query_end:
                sp_end = query_end
            # if sp_end - sp_start < small_window_threshold:
            #     continue
            peak_dens = float(sub_peak[4])
            queried_peaks[k] += 1

            if peak_dens >= peak_in_bg_threshold:
                a = sp_start - query_start
                b = sp_end - query_start
                se_coords.append((a + offset, b + offset))
                re_coords.append((sp_start, sp_end))
                densities.append(peak_dens)

        return se_coords, re_coords, densities

    @staticmethod
    @abstractmethod
    def remove_peaks_in_local_env(stat_tester, bed_handler, chromosome, query_start_left,
                                  query_end_left, query_start_right, query_end_right,
                                  small_window_threshold, peak_in_bg_threshold,
                                  coverage_info, fdr_target, cache, disable_ler=False,
                                  enable_eler=True, peak_threshold=None):
        """
        LER-based local environment refinement

        Parameters
        ----------
        stat_tester :

        bed_handler : pysam.TabixFile
            pysam.TabixFile handler to the bed file which stores information about all peaks
        chromosome : str
            Name of the chromosome / contig
        query_start_left : int
            0-based start coordinate for left-side local environment
        query_end_left : int
            0-based end coordinate for left-side local environment
        query_start_right : int
            0-based start coordinate for right-side local environment
        query_end_right : int
            0-based end coordinate for right-side local environment
        small_window_threshold : int
            Candidate peaks with lengths shorter than this value will be skipped
        peak_in_bg_threshold : float
            Candidate peaks with density higher than this value will be removed from the local environment
        coverage_info : np.array
            array which stores coverage info
        fdr_target : float
            fdr target
        cache : dict
            Cache for LER
        disable_ler : bool
            Set it to True to disable LER
        enable_eler : bool
            Set it to False to disable empirical LER
        peak_threshold : None or numeric
            Only applicable to pkIQR, the `min(outlier_t, peak_threshold)`
            will be used as the final `outlier_t`

        Returns
        -------
        local_env : array-like
            Corrected local environment
        n_real_peaks_corrected : int
            Number of real peaks detected in local environment
        """
        pass


class bgIQR(IQR):
    @staticmethod
    def remove_peaks_in_local_env(stat_tester, bed_handler, chromosome, query_start_left,
                                  query_end_left, query_start_right, query_end_right,
                                  small_window_threshold, peak_in_bg_threshold,
                                  coverage_info, fdr_target, cache, disable_ler=False,
                                  enable_eler=True, peak_threshold=None):
        ler_count = 0
        bg_mus = []
        local_env_left = coverage_info[query_start_left:query_end_left]
        local_env_right = coverage_info[query_start_right:query_end_right]
        local_cache = defaultdict(int)
        se_l, re_l, dens_l = bgIQR.atom_ler(bed_handler=bed_handler, chromosome=chromosome,
                                            query_start=query_start_left, query_end=query_end_left,
                                            queried_peaks=local_cache, small_window_threshold=small_window_threshold,
                                            peak_in_bg_threshold=peak_in_bg_threshold)
        se_r, re_r, dens_r = bgIQR.atom_ler(bed_handler=bed_handler, chromosome=chromosome,
                                            query_start=query_start_right, query_end=query_end_right,
                                            queried_peaks=local_cache, small_window_threshold=small_window_threshold,
                                            peak_in_bg_threshold=peak_in_bg_threshold)
        coord_offset = len(local_env_left)
        new_local_env = np.concatenate((local_env_left, local_env_right), axis=None)

        if disable_ler:
            return new_local_env, ler_count

        uncertain_se_l = []
        uncertain_re_l = []
        uncertain_se_r = []
        uncertain_re_r = []
        all_dens = []

        for k, (b, s) in enumerate(re_l):
            cache_key = __CACHE_KEY_FORMAT__ % (b, s)
            if cache_key in cache:
                if cache[cache_key] == 1:
                    new_local_env[se_l[k][0]:se_l[k][1]] = -1
                    ler_count += 1
            else:
                uncertain_re_l.append(re_l[k])
                uncertain_se_l.append(se_l[k])
                all_dens.append(dens_l[k])
        for k, (b, s) in enumerate(re_r):
            cache_key = __CACHE_KEY_FORMAT__ % (b, s)
            if cache_key in cache:
                if cache[cache_key] == 1:
                    new_local_env[se_r[k][0] + coord_offset:se_r[k][1] + coord_offset] = -1
                    ler_count += 1
            else:
                uncertain_re_r.append(re_r[k])
                uncertain_se_r.append(se_r[k])
                all_dens.append(dens_r[k])

        se_coords = []
        se_coords.extend(uncertain_se_l)
        se_coords.extend([(b + coord_offset, s + coord_offset) for b, s in uncertain_se_r])

        re_coords = []
        re_coords.extend(uncertain_re_l)
        re_coords.extend(uncertain_re_r)

        n_candidate = len(uncertain_se_l) + len(uncertain_se_r)
        if n_candidate > 3:
            fast_mus = _certified_ler_mus(stat_tester, local_env_left, local_env_right, uncertain_se_l,
                                          uncertain_se_r) if FAST_MATH else None
            if fast_mus is not None:
                bg_mus = fast_mus
            else:
                for b, s in uncertain_se_l:
                    le = np.copy(local_env_left)
                    le[b:s] = -1
                    background_window = np.concatenate((le, local_env_right), axis=None)

                    mu_, var_, pi_, llc_, _ = stat_tester.fit(background_window[background_window >= 0])
                    bg_mus.append(mu_)

                for b, s in uncertain_se_r:
                    le = np.copy(local_env_right)
                    le[b:s] = -1
                    background_window = np.concatenate((le, local_env_left), axis=None)

                    mu_, var_, pi_, llc_, _ = stat_tester.fit(background_window[background_window >= 0])
                    bg_mus.append(mu_)

            outlier_t, _ = bgIQR.get_outlier_threshold(bg_mus)
            for k, v in enumerate(bg_mus):
                cache_key = __CACHE_KEY_FORMAT__ % (re_coords[k][0], re_coords[k][1])
                if v < outlier_t or (
                        enable_eler and all_dens[k] > peak_threshold):
                    ler_count += 1
                    new_local_env[se_coords[k][0]:se_coords[k][1]] = -1
                    cache[cache_key] = 1
                else:
                    cache[cache_key] = 0
            return new_local_env[new_local_env >= 0], ler_count
        elif n_candidate > 0:
            uncertain_re_l.extend(uncertain_re_r)

            for k, (b, s) in enumerate(uncertain_re_l):
                cache_key = __CACHE_KEY_FORMAT__ % (re_coords[k][0], re_coords[k][1])
                background_window = ler_candidate_background(coverage_info, b, s, query_end_left,
                                                             query_start_right)
                masked = _certified_ler_single(stat_tester, coverage_info[b:s], background_window, fdr_target,
                                               enable_eler, peak_threshold) if FAST_MATH else None
                if masked is None:
                    mu_pk, var_pk, pi_pk, llc_pk, _ = stat_tester.fit(coverage_info[b:s])
                    mu_bg, var_bg, pi_bg, llc_bg, _ = stat_tester.fit(background_window)

                    p_val_formal = stat_tester.sf(mu_pk, var_pk, pi_pk, mu_bg, var_bg, pi_bg)
                    masked = p_val_formal < fdr_target or (enable_eler and mu_pk > peak_threshold)
                if masked:
                    new_local_env[se_coords[k][0]:se_coords[k][1]] = -1
                    ler_count += 1
                    cache[cache_key] = 1
                else:
                    cache[cache_key] = 0

            return new_local_env[new_local_env >= 0], ler_count
        else:
            return new_local_env[new_local_env >= 0], ler_count


class pkIQR(IQR):
    @staticmethod
    def remove_peaks_in_local_env(stat_tester, bed_handler, chromosome, query_start_left, 
                                  query_end_left, query_start_right, query_end_right, 
                                  small_window_threshold, peak_in_bg_threshold, 
                                  coverage_info, fdr_target, cache, disable_ler=False, 
                                  enable_eler=True, peak_threshold=5.):
        ler_count = 0
        local_env_left = coverage_info[query_start_left:query_end_left]
        local_env_right = coverage_info[query_start_right:query_end_right]
        coord_offset = len(local_env_left)
        local_cache = defaultdict(int)
        se_l, re_l, dens_l = pkIQR.atom_ler(bed_handler=bed_handler, chromosome=chromosome,
                                            query_start=query_start_left,
                                            query_end=query_end_left, queried_peaks=local_cache,
                                            small_window_threshold=small_window_threshold,
                                            peak_in_bg_threshold=peak_in_bg_threshold)
        se_r, re_r, dens_r = pkIQR.atom_ler(bed_handler=bed_handler, chromosome=chromosome,
                                            query_start=query_start_right,
                                            query_end=query_end_right, queried_peaks=local_cache,
                                            small_window_threshold=small_window_threshold,
                                            peak_in_bg_threshold=peak_in_bg_threshold, offset=coord_offset)

        new_local_env = np.concatenate((local_env_left, local_env_right), axis=None)

        if disable_ler:
            return new_local_env, ler_count

        all_dens = dens_l + dens_r
        if len(all_dens) >= 3:
            _, outlier_t = pkIQR.get_outlier_threshold(all_dens, 1)
            if outlier_t > peak_threshold:
                outlier_t = peak_threshold
            for i, se in enumerate(se_l):
                if dens_l[i] >= outlier_t:
                    new_local_env[se[0]:se[1]] = -1
                    ler_count += 1
            for i, se in enumerate(se_r):
                if dens_r[i] >= outlier_t:
                    new_local_env[se[0]:se[1]] = -1
                    ler_count += 1
        elif len(all_dens) > 0:
            re_l.extend(re_r)
            se_l.extend(se_r)
            for k, (b, s) in enumerate(re_l):
                background_window = ler_candidate_background(coverage_info, b, s, query_end_left,
                                                             query_start_right)
                masked = _certified_ler_single(stat_tester, coverage_info[b:s], background_window, fdr_target,
                                               enable_eler, peak_threshold) if FAST_MATH else None
                if masked is None:
                    mu_pk, var_pk, pi_pk, llc_pk, _ = stat_tester.fit(coverage_info[b:s])
                    mu_bg, var_bg, pi_bg, llc_bg, _ = stat_tester.fit(background_window)

                    p_val_formal = stat_tester.sf(mu_pk, var_pk, pi_pk, mu_bg, var_bg, pi_bg)
                    masked = p_val_formal < fdr_target or (enable_eler and mu_pk > peak_threshold)
                if masked:
                    new_local_env[se_l[k][0]:se_l[k][1]] = -1
                    ler_count += 1
        return new_local_env[new_local_env >= 0], ler_count


def _bh_sorted(pvals_sorted, alpha):
    """Benjamini-Hochberg on ascending p-values: (reject, padj), as statsmodels' fdrcorrection(is_sorted=True)"""
    ecdffactor = np.arange(1, len(pvals_sorted) + 1) / float(len(pvals_sorted))
    reject = pvals_sorted <= ecdffactor * alpha
    if reject.any():
        reject[:max(np.nonzero(reject)[0])] = True
    pvals_corrected = np.minimum.accumulate((pvals_sorted / ecdffactor)[::-1])[::-1]
    pvals_corrected[pvals_corrected > 1] = 1
    return reject, pvals_corrected


def adjust_pvalues(pvals, alpha=0.05, method="fdr_bh"):
    """
    Adjusted p-values for multiple testing, in the input order. The same operations as
    ``statsmodels.stats.multitest.multipletests(pvals, alpha, method)[1]`` (statsmodels 0.12-0.14), so the
    results are bit-identical, for the methods pints_caller offers.

    Parameters
    ----------
    pvals : array-like
        p-values
    alpha : float
        FDR target (used by the two-stage methods)
    method : str
        fdr_bh (Benjamini-Hochberg), bonferroni, fdr_tsbh (two-stage BH) or fdr_tsbky (Benjamini, Krieger
        and Yekutieli 2006, Definition 6)

    Returns
    -------
    padj : np.ndarray

    Raises
    ------
    ZeroDivisionError
        For no p-values, as statsmodels does
    """
    pvals = np.asarray(pvals)
    ntests = len(pvals)
    if ntests == 0:  # statsmodels fails here too (computing the Sidak level), and the callers rely on it
        raise ZeroDivisionError("no p-values to adjust")
    sortind = np.argsort(pvals)
    pvals = np.take(pvals, sortind)
    method = method.lower()
    if method == "bonferroni":
        pvals_corrected = pvals * float(ntests)
    elif method == "fdr_bh":
        pvals_corrected = _bh_sorted(pvals, alpha)[1]
    elif method in ("fdr_tsbh", "fdr_tsbky"):  # statsmodels' fdrcorrection_twostage with maxiter=1
        fact = (1. + alpha) if method == "fdr_tsbky" else 1.
        alpha_prime = alpha / fact if method == "fdr_tsbky" else alpha
        rej, pvals_corrected = _bh_sorted(pvals, alpha_prime)
        r1 = rej.sum()
        if r1 == 0 or r1 == ntests:
            pvals_corrected *= fact
        else:
            ntests0 = 1.0 * ntests - r1
            rej, pvals_corrected = _bh_sorted(pvals, alpha_prime * ntests / ntests0)
            pvals_corrected *= ntests0 * 1.0 / ntests
            if method == "fdr_tsbky":
                pvals_corrected *= (1. + alpha)
        pvals_corrected[pvals_corrected > 1] = 1
    else:
        raise ValueError("method not recognized: %s" % method)
    pvals_corrected[pvals_corrected > 1] = 1
    out = np.empty_like(pvals_corrected)
    out[sortind] = pvals_corrected
    return out


def independent_filtering(df, fdr_target=0.1, output_to=None, logger=None, **kwargs):
    """
    Independent filtering

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe of peak candidates (bed-like format)
    fdr_target : float
        FDR target. Default 0.1.
    output_to : str or None, optional
        Path for the output
    logger : None or a logger
        A logger to write logs
    **kwargs :
        Keyword arguments, adjust_method (str, default fdr_bh)
                           and output_diagnostics (bool, default True) is effective
    Returns
    -------
    final_df : pd.DataFrame
        DataFrame with adjusted p-values

    Refs
    ----
    Bourgon, R., Gentleman, R. & Huber, W.
         Independent filtering increases detection power for high-throughput experiments.
         PNAS 107, 9546–9551 (2010).
    """
    from pints.io_engine import log_assert
    import pandas as pd

    adjust_method = kwargs.get("adjust_method", "fdr_bh")
    log_assert(isinstance(df, pd.DataFrame), "df needs to be pd.DataFrame", logger)
    log_assert("reads" in df.columns, "Please provide read counts (reads) in df", logger)
    quantiles_tested = []
    windows_remain = []
    windows_rejected = []
    adjusted_df = None
    select_probe = None
    read_counts_threshold = 0
    try:
        direct_padj = adjust_pvalues(df["pval"], alpha=fdr_target, method=adjust_method)
    except ZeroDivisionError:
        direct_padj = df["pval"] * df.shape[0]
    # Every quantile threshold defines a subset; identical thresholds give identical subsets, so the
    # multiple-testing correction is computed once per distinct threshold. Only the selected subset is
    # materialised as a DataFrame (same construction as before, so the result is identical).
    def _materialise(probe, read_out):
        filtered = df.loc[probe, :].copy()
        filtered["padj"] = read_out
        filtered["name"] = "."
        return filtered.loc[:, ("chromosome", "start", "end", "name", "padj", "strand", "reads")]

    reads_col = df["reads"]
    pval_col = df["pval"]
    per_threshold = {}
    selected = None
    # all thresholds from one quantile call: pandas computes a scalar quantile as the list [q], so each value
    # is bitwise the one a separate call returns
    quantiles = np.arange(0, 1, 0.005)
    for quantile, threshold in zip(quantiles, reads_col.quantile(quantiles).to_numpy()):
        hit = per_threshold.get(threshold) if threshold == threshold else None
        if hit is None:
            tmp_probe = reads_col > threshold
            sub_p = pval_col.loc[tmp_probe]
            try:
                read_out = adjust_pvalues(sub_p, alpha=fdr_target, method=adjust_method)
            except ZeroDivisionError:
                # if we cannot run BH, then we use Bonferroni correction
                read_out = sub_p * sub_p.shape[0]
            hit = (tmp_probe, read_out, int(sub_p.shape[0]), sum(read_out < fdr_target))
            if threshold == threshold:
                per_threshold[threshold] = hit
        tmp_probe, read_out, n_remain, n_rejected = hit
        quantiles_tested.append(quantile)
        windows_remain.append(n_remain)
        windows_rejected.append(n_rejected)

        if windows_rejected[-1] >= max(windows_rejected):
            selected = (tmp_probe, read_out)
            select_probe = tmp_probe
            read_counts_threshold = threshold
    if selected is not None:
        adjusted_df = _materialise(*selected)

    optimized_threshold = np.argmax(windows_rejected)
    logger.info("Optimized filters from independent filtering: percentile %f, rejection %d" % (
        quantiles_tested[optimized_threshold], windows_rejected[optimized_threshold]))

    final_df = df.copy()
    final_df["padj"] = direct_padj
    final_df.loc[select_probe, "padj"] = adjusted_df["padj"]
    quantiles_tested_arr = np.asarray(quantiles_tested)
    windows_rejected_arr = np.asarray(windows_rejected)
    if kwargs.get("output_diagnostics", False) and output_to is not None:
        import matplotlib.pyplot as plt
        fig, ax1 = plt.subplots(figsize=(5.5, 5.5))
        ax2 = ax1.twinx()
        ax1.scatter(quantiles_tested, windows_remain, facecolors="none", edgecolors="#0571b0",
                    label="Windows remain")
        ax2.scatter(quantiles_tested, windows_rejected, facecolors="none", edgecolors="#ca0020", label="Rejections")
        ax2.annotate("Read counts: %d" % read_counts_threshold,
                     xy=(quantiles_tested_arr[np.argmax(windows_rejected_arr)], np.max(windows_rejected_arr)))
        ax1.set_xlabel("Quantile of filter")
        ax1.set_ylabel("Windows remain", color="#0571b0")
        ax1.tick_params(axis='y', labelcolor="#0571b0")
        ax2.set_ylabel("Rejections", color="#ca0020")
        ax2.tick_params(axis='y', labelcolor="#ca0020")
        plt.tight_layout()
        plt.savefig(output_to, transparent=True, bbox_inches="tight")
        plt.close()
        logger.info("Diagnostic plot for independent filtering was written to %s" % output_to)
    return final_df


def get_elbow(X, Y):
    """
    Find the elbow points by finding the point that's the furthest
    from the extreme line, which passes the two boundary points (edge points)
    ref: DOI: 10.1007/BF01195985

    Parameters
    ----------
    X : np.array

    Y : np.array

    Returns
    -------
    elbow_x : float or np.nan
        X coordinate of the elbow/knee point. If the alg fails to find the point, it returns np.nan
    elbow_y : float or np.nan
        Y coordinate of the elbow/knee point. If the alg fails to find the point, it returns np.nan
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.shape[0] < 3 or X.shape[0] != Y.shape[0]:
        return np.nan, np.nan

    sort_index = X.argsort()
    X_s = X[sort_index]
    Y_s = Y[sort_index]

    p1 = np.array([X_s[0], Y_s[0]])
    p2 = np.array([X_s[-1], Y_s[-1]])
    P3 = np.column_stack((X_s, Y_s))

    # z component of the cross product (np.cross no longer takes 2-D vectors since NumPy 2.5); same arithmetic
    d1, d3 = p2 - p1, P3 - p1
    D = np.abs((d1[0] * d3[:, 1] - d1[1] * d3[:, 0]) / np.linalg.norm(d1))
    tmp = np.where(D == np.nanmax(D))[0]
    if len(tmp) > 0:
        midx = tmp[-1]
        X_e = X_s[midx]
        Y_e = Y_s[midx]
    else:
        X_e = np.nan
        Y_e = np.nan
    return X_e, Y_e
