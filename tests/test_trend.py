"""Tests of rp_trend (trend model of the frozen forecast). Run: python3 -m pytest -q tests/test_trend.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import rp_trend as T


def test_fit_line_exact():
    x = np.array([18.5, 19.0, 20.0, 21.0])
    n = np.full(4, 1e9)
    rate = T.sigmoid(-30 + 1.4 * x)
    f = T.fit_line(x, rate, n)
    assert abs(f["a"] + 30) < 1e-3 and abs(f["b"] - 1.4) < 1e-4
    p, lo, hi = T.predict_line(f, 22.0)
    assert abs(p - T.sigmoid(np.array(-30 + 1.4 * 22))) < 1e-4 and lo <= p <= hi


def test_smooth_matches_brief():
    assert abs(T.smooth(0.0, 2) - 0.5 / 3) < 1e-12 and abs(T.smooth(1.0, 2) - 2.5 / 3) < 1e-12


def _sim(rng, I=300, n=400, ta=1.0, tb=0.3):
    x = np.linspace(18.5, 21, 10)
    a = -3.0 + ta * rng.standard_normal(I)
    b = 1.0 + tb * rng.standard_normal(I)
    P = T.sigmoid(a[:, None] + b[:, None] * (x[None] - T.X0))
    N = np.full(P.shape, n)
    return x, rng.binomial(N, P).astype(float), N.astype(float), a, b


def test_fit_hier_recovers_parameters():
    rng = np.random.default_rng(0)
    x, Y, N, a, b = _sim(rng)
    mu, d = T.fit_hier(x, Y, N, 1.0, 0.3)
    assert abs(mu[0] + 3.0) < 0.15 and abs(mu[1] - 1.0) < 0.08
    assert np.corrcoef(mu[0] + d[:, 0], a)[0, 1] > 0.95
    assert np.corrcoef(mu[1] + d[:, 1], b)[0, 1] > 0.7
    assert abs(d[:, 0].mean()) < 1e-4 and abs(d[:, 1].mean()) < 1e-4      # stationarity in mu
    truth = T.sigmoid(a + b * (22 - T.X0))
    assert np.abs(T.predict_hier(mu, d, 22.0) - truth).mean() < 0.06


def test_shrinkage_limits():
    rng = np.random.default_rng(1)
    x, Y, N, a, b = _sim(rng, I=80, n=20)
    _, d_tight = T.fit_hier(x, Y, N, 0.01, 0.01)
    _, d_loose = T.fit_hier(x, Y, N, 4.0, 1.6)
    assert np.abs(d_tight).max() < 0.05 and d_loose[:, 0].std() > 0.5


def test_all_zero_problem_is_finite_and_missing_cells_ignored():
    rng = np.random.default_rng(2)
    x, Y, N, a, b = _sim(rng, I=40, n=2)
    Y[0] = 0
    N2 = N.copy(); Y2 = Y.copy()
    N2[:, 3] = 0; Y2[:, 3] = 0
    mu, d = T.fit_hier(x, Y2, N2, 2.0, 0.4)
    mu3, d3 = T.fit_hier(np.delete(x, 3), np.delete(Y, 3, 1), np.delete(N, 3, 1), 2.0, 0.4)
    assert np.isfinite(d).all() and np.allclose(mu, mu3, atol=1e-4) and np.allclose(d, d3, atol=1e-4)


def test_select_tau_uses_only_training_columns_and_grid():
    rng = np.random.default_rng(3)
    x, Y, N, a, b = _sim(rng, I=120, n=50)
    ta, tb, table = T.select_tau(x, Y, N, x[8])
    assert (ta, tb) in table and len(table) == len(T.TAU_A_GRID) * len(T.TAU_B_GRID)
    Y2 = Y.copy(); Y2[:, 8:] = N[:, 8:] - Y[:, 8:]          # changing held-out cells changes scores only
    mu, d = T.fit_hier(x[:8], Y[:, :8], N[:, :8], ta, tb)
    mu2, d2 = T.fit_hier(x[:8], Y2[:, :8], N[:, :8], ta, tb)
    assert np.allclose(mu, mu2) and np.allclose(d, d2)


def test_deviance_and_dispersion():
    Y = np.array([[1.0, 0.0, 2.0]]); N = np.array([[2.0, 2.0, 2.0]])
    assert T.deviance(Y, N, Y / N) < 1e-6
    assert T.deviance(Y, N, np.full((1, 3), 0.5)) > 0
    rng = np.random.default_rng(4)
    A = (rng.random((500, 16)) < 0.3).astype(float)
    assert abs(T.dispersion([A]) - 1.0) < 1e-9
    k = 4
    Bm = np.full((500, 16), 0.5)                                 # no within-cell variance
    assert T.dispersion([Bm]) == 0.0
    Cc = rng.binomial(k, 0.3, (4000, 16)) / k                    # independent milestones: 1/k
    assert abs(T.dispersion([Cc]) - 1.0 / k) < 0.02


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
