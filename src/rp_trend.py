"""Trend model of the frozen forecast (PLAN_v6 4.6 step 1), numpy only.

Two fits, both on the logit scale against x = log10(compute):

1. checkpoint level   logit(smooth(rate_c)) = a + b x          ordinary least squares
2. problem level      logit rate_i(x) = (mu_a + da_i) + (mu_b + db_i)(x - X0)
                      da_i ~ N(0, tau_a^2), db_i ~ N(0, tau_b^2)     partial pooling
   Fitted as a penalised (MAP) quasi-binomial regression on the raw cell counts
   (y successes out of n trials per (problem, checkpoint) cell; y may be fractional, as for
   G = mean g).  No per-cell smoothing and no logit of a cell rate is taken, so cells with
   n = 2 and y = 0 are handled by the likelihood instead of by the (x n + 0.5)/(n + 1) offset.
   (tau_a, tau_b) are chosen on a fixed grid by forward-chaining validation inside the fitting
   range: fit on the lower tiers, score the held-out upper fitting tiers by quasi-binomial
   deviance.  Nothing above the fitting range is ever read.
"""
import math

import numpy as np

X0 = 20.0
TAU_A_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
TAU_B_GRID = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def logit(p):
    return np.log(p / (1.0 - p))


def smooth(rate, n):
    return (rate * n + 0.5) / (n + 1.0)


# ---------------------------------------------------------------- checkpoint level
def fit_line(x, rate, n):
    """OLS of logit(smooth(rate, n)) on x. Returns dict with coefficients and what a t prediction
    interval needs."""
    x = np.asarray(x, float)
    z = logit(smooth(np.asarray(rate, float), np.asarray(n, float)))
    m = len(x)
    xb = x.mean()
    sxx = ((x - xb) ** 2).sum()
    b = ((x - xb) * (z - z.mean())).sum() / sxx
    a = z.mean() - b * xb
    res = z - (a + b * x)
    s2 = (res ** 2).sum() / (m - 2) if m > 2 else float("nan")
    return {"a": a, "b": b, "s2": s2, "m": m, "xbar": xb, "sxx": sxx}


def predict_line(f, x, level=0.95):
    """Point forecast and t prediction interval on the probability scale."""
    from scipy import stats
    z = f["a"] + f["b"] * x
    if f["m"] > 2:
        se = math.sqrt(f["s2"] * (1 + 1.0 / f["m"] + (x - f["xbar"]) ** 2 / f["sxx"]))
        t = stats.t.ppf(0.5 + level / 2, f["m"] - 2)
        lo, hi = z - t * se, z + t * se
    else:
        lo = hi = float("nan")
    s = lambda v: float(sigmoid(np.array(v)))
    return s(z), (s(lo) if lo == lo else float("nan")), (s(hi) if hi == hi else float("nan"))


# ---------------------------------------------------------------- problem level
def fit_hier(x, Y, N, tau_a, tau_b, init=None, max_outer=400, tol=1e-7):
    """x (m,), Y and N (I, m) with N = 0 for a missing cell.
    Returns mu (2,), delta (I, 2). Block coordinate ascent with Newton steps; the objective is
    strictly concave."""
    xc = np.asarray(x, float) - X0
    Y = np.asarray(Y, float)
    N = np.asarray(N, float)
    I = Y.shape[0]
    if init is None:
        tot = Y.sum() / max(N.sum(), 1.0)
        tot = min(max(tot, 1e-4), 1 - 1e-4)
        mu = np.array([math.log(tot / (1 - tot)), 0.0])
        d = np.zeros((I, 2))
    else:
        mu, d = init[0].copy(), init[1].copy()
    pa, pb = 1.0 / tau_a ** 2, 1.0 / tau_b ** 2
    for _ in range(max_outer):
        mu_old, d_old = mu.copy(), d.copy()
        # mu step (two Newton steps, delta fixed)
        for _ in range(2):
            p = sigmoid((mu[0] + d[:, :1]) + (mu[1] + d[:, 1:2]) * xc[None, :])
            r = Y - N * p
            w = N * p * (1 - p)
            g = np.array([r.sum(), (r * xc).sum()])
            Hm = np.array([[w.sum(), (w * xc).sum()], [(w * xc).sum(), (w * xc * xc).sum()]])
            Hm += 1e-9 * np.eye(2)
            mu = mu + np.clip(np.linalg.solve(Hm, g), -2, 2)
        # delta step (two Newton steps per problem, vectorised 2x2 solves)
        for _ in range(2):
            p = sigmoid((mu[0] + d[:, :1]) + (mu[1] + d[:, 1:2]) * xc[None, :])
            r = Y - N * p
            w = N * p * (1 - p)
            g0 = r.sum(1) - pa * d[:, 0]
            g1 = (r * xc).sum(1) - pb * d[:, 1]
            h00 = w.sum(1) + pa
            h01 = (w * xc).sum(1)
            h11 = (w * xc * xc).sum(1) + pb
            det = h00 * h11 - h01 ** 2
            s0 = (h11 * g0 - h01 * g1) / det
            s1 = (h00 * g1 - h01 * g0) / det
            d = d + np.clip(np.stack([s0, s1], 1), -2, 2)
        # recentre: (mu + c, delta - c) leaves the likelihood unchanged and lowers the penalty,
        # so this is an ascent step; it removes the slow direction of the block iteration
        mu = mu + d.mean(0)
        d = d - d.mean(0)
        if max(np.abs(mu - mu_old).max(), np.abs(d - d_old).max()) < tol:
            break
    return mu, d


def predict_hier(mu, d, x):
    """(I,) rates at scalar x."""
    return sigmoid((mu[0] + d[:, 0]) + (mu[1] + d[:, 1]) * (x - X0))


def deviance(Y, N, P):
    """Quasi-binomial deviance summed over cells (y may be fractional)."""
    Y = np.asarray(Y, float)
    N = np.asarray(N, float)
    P = np.clip(P, 1e-9, 1 - 1e-9)
    R = np.where(N > 0, Y / np.maximum(N, 1e-12), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(R > 0, R * np.log(R / P), 0.0)
        t2 = np.where(R < 1, (1 - R) * np.log((1 - R) / (1 - P)), 0.0)
    return float(2 * (N * (t1 + t2)).sum())


def select_tau(x, Y, N, holdout_from, grid_a=TAU_A_GRID, grid_b=TAU_B_GRID):
    """Forward-chaining validation: fit on columns with x < holdout_from, score the others.
    Returns (tau_a, tau_b, table) with table[(ta, tb)] = held-out deviance."""
    x = np.asarray(x, float)
    tr = x < holdout_from - 1e-9
    te = ~tr
    if tr.sum() < 2 or te.sum() < 1:
        raise ValueError("forward-chaining split is empty")
    table = {}
    for ta in grid_a:
        for tb in grid_b:
            mu, d = fit_hier(x[tr], Y[:, tr], N[:, tr], ta, tb)
            P = np.stack([predict_hier(mu, d, xv) for xv in x[te]], 1)
            table[(ta, tb)] = deviance(Y[:, te], N[:, te], P)
    best = min(sorted(table), key=lambda k: table[k])
    return best[0], best[1], table


def dispersion(samples):
    """Ratio of the within-cell variance of a per-sample value in [0, 1] to the binomial
    variance, pooled over cells.  samples: list of (I, n) arrays (one per column, n >= 2).
    1 for a binary outcome."""
    sw = sg = swn = 0.0
    for A in samples:
        n = A.shape[1]
        if n < 2:
            continue
        m = A.mean(1)
        sw += A.var(1, ddof=1).sum()
        swn += A.var(1, ddof=1).sum() / n
        sg += (m * (1 - m)).sum()
    den = sg + swn
    return float(sw / den) if den > 0 else 1.0
