"""Shared helpers: Bjøntegaard delta rate (pure Python)."""
import math


def _solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def _polyfit3(x, y):
    a = [[sum(xi ** (i + j) for xi in x) for j in range(4)] for i in range(4)]
    b = [sum(yi * xi ** i for xi, yi in zip(x, y)) for i in range(4)]
    return _solve(a, b)


def _integral(c, lo, hi):
    F = lambda t: sum(ci * t ** (i + 1) / (i + 1) for i, ci in enumerate(c))
    return F(hi) - F(lo)


def bd_rate(ref, test):
    """BD-rate (%) of `test` vs `ref`; each a list of (kbps, quality) points.
    Negative = test needs fewer bits at equal quality. NaN if no overlap."""
    rq, rr = [q for _, q in ref], [math.log10(r) for r, _ in ref]
    tq, tr = [q for _, q in test], [math.log10(r) for r, _ in test]
    lo, hi = max(min(rq), min(tq)), min(max(rq), max(tq))
    if lo >= hi:
        return float("nan")
    cr, ct = _polyfit3(rq, rr), _polyfit3(tq, tr)
    avg = (_integral(ct, lo, hi) - _integral(cr, lo, hi)) / (hi - lo)
    return (10 ** avg - 1) * 100
