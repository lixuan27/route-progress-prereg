#!/usr/bin/env python3
"""rp_g0_analyze.py -- frozen G0 decision script of RouteProgress (PLAN_v6 6.2, 4.5(1)).

Usage:
    python3 rp_g0_analyze.py <base_readouts.csv> <rl_evals.csv>

Prints exactly one JSON verdict on stdout. Exit code 0 for status OK / INCOMPLETE, 2 for ERROR.
The definitions are in routeprog/prereg/g0_analysis_spec.md; every constant is fixed here and
none is a command-line option.

Revision 2 (2026-11-27): the control set gains the dense ability control `nll_ms` (required
column, enters linearly); optional placebo readouts `eq_rate` and `G_null` are reported next to G,
with the paired difference rho_partial(G) - max(rho_partial(placebo)), and never enter a gate. The unit set must be the 98 registered templates (else INCOMPLETE).
"""
import csv
import hashlib
import json
import math
import sys

import numpy as np
from scipy import stats

# ----------------------------------------------------------------------------- frozen constants
BASES = ("1e21_orig", "1e21_seed42", "1e21_seed62746", "C_small", "C_large")
BASE_CKPT = {
    "1e21_orig": "delphi-1e21-3.4Bparams-46.3Btokens",
    "1e21_seed42": "delphi-1e21-3.4Bparams-46.3Btokens-seed42",
    "1e21_seed62746": "delphi-1e21-3.4Bparams-46.3Btokens-seed62746",
    "C_small": "delphi-3e20-1.4Bparams-35.2Btokens",
    "C_large": "delphi-3e20-3.4Bparams-13.9Btokens",
}
PAIRS = (
    ("C_small", "C_large"),
    ("1e21_orig", "1e21_seed42"),
    ("1e21_orig", "1e21_seed62746"),
    ("1e21_seed42", "1e21_seed62746"),
)
SINGLE_SEED_ALLOWED = ("C_large",)       # budget rule of PLAN_v6 6.2
BASE_STEP = 0
REACH_STEPS = (20, 40, 60)
DELTA_STEP = 60
USED_STEPS = (BASE_STEP,) + REACH_STEPS
ALPHA = 0.05
EVF_MIN = 0.10
N_BOOT = 10000
BOOT_SEED = 20261127
CI_LEVEL = 0.95
CONTROLS = ("acc_orig", "acc_sym", "pass8_sym", "p_der", "nll_ms")
K_SET = ("acc_sym", "pass8_sym", "p_der", "nll_ms")
LINEAR_CONTROLS = ("nll_ms",)            # enter as raw values; every other control as a smoothed logit
PLACEBOS = ("eq_rate", "G_null")         # optional report-only readouts; never enter a gate
# Unit templates: the 98 GSM-Symbolic templates with at least one k > 0 instance under rp-cert-1.1
# (template_id of s0/symbolic/template_tags.csv, sha256 ba5a3b1c...57b1c3b8; templates 85 and 87
# have k = 0 on all 50 instances and carry no row).
TEMPLATES_EXCLUDED = ("85", "87")
TEMPLATES = tuple(str(i) for i in range(100) if str(i) not in TEMPLATES_EXCLUDED)
_CHUNK = 250


class InputError(Exception):
    pass


# ----------------------------------------------------------------------------- input
def _int(row, key, where, optional=False):
    v = row.get(key)
    if v is None or (isinstance(v, str) and v.strip() == ""):
        if optional:
            return None
        raise InputError("%s: missing %s" % (where, key))
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise InputError("%s: %s=%r is not a number" % (where, key, v))
    if not math.isfinite(f) or f != int(f):
        raise InputError("%s: %s=%r is not an integer" % (where, key, v))
    return int(f)


def _float(row, key, where, optional=True):
    v = row.get(key)
    if v is None or (isinstance(v, str) and v.strip() == ""):
        if optional:
            return None
        raise InputError("%s: missing %s" % (where, key))
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise InputError("%s: %s=%r is not a number" % (where, key, v))
    if not math.isfinite(f):
        return None if optional else _raise("%s: %s is not finite" % (where, key))
    return f


def _raise(msg):
    raise InputError(msg)


def _count(row, nkey, xkey, where, optional=False):
    n = _int(row, nkey, where, optional)
    x = _int(row, xkey, where, optional)
    if n is None or x is None:
        return None
    if n <= 0:
        raise InputError("%s: %s=%d must be positive" % (where, nkey, n))
    if x < 0 or x > n:
        raise InputError("%s: %s=%d outside [0, %s=%d]" % (where, xkey, x, nkey, n))
    return n, x


def _str(row, key, where):
    v = row.get(key)
    if v is None or str(v).strip() == "":
        raise InputError("%s: missing %s" % (where, key))
    return str(v).strip()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_base(rows):
    """rows of base_readouts -> {(base, template): record}."""
    out = {}
    for i, row in enumerate(rows):
        where = "base_readouts row %d" % (i + 2)
        base = _str(row, "base", where)
        if base not in BASES:
            raise InputError("%s: unknown base %r" % (where, base))
        tmpl = _str(row, "template", where)
        if (base, tmpl) in out:
            raise InputError("%s: duplicate (%s, %s)" % (where, base, tmpl))
        n_sym, x_sym = _count(row, "n_sym", "x_sym", where)
        n_inst, x_pass8 = _count(row, "n_inst", "x_pass8", where)
        n_orig, x_orig = _count(row, "n_orig", "x_orig", where)
        x_der = _int(row, "x_der", where)
        x_unsup = _int(row, "x_unsup", where, optional=True)
        if x_der < 0 or x_der > x_sym:
            raise InputError("%s: x_der=%d outside [0, x_sym=%d]" % (where, x_der, x_sym))
        if x_unsup is not None and (x_unsup < 0 or x_unsup + x_der > x_sym):
            raise InputError("%s: x_unsup + x_der exceeds x_sym" % where)
        rec = dict(n_sym=n_sym, x_sym=x_sym, n_inst=n_inst, x_pass8=x_pass8, n_orig=n_orig,
                   x_orig=x_orig, x_der=x_der, x_unsup=x_unsup)
        for key in ("G", "G_orig"):
            g = _float(row, key, where)
            if g is not None and not (0.0 <= g <= 1.0):
                raise InputError("%s: %s=%r outside [0, 1]" % (where, key, g))
            rec[key] = g
        rec["nll_ms"] = _float(row, "nll_ms", where, optional=False)
        for key in PLACEBOS:
            v = _float(row, key, where)
            if v is not None and not (0.0 <= v <= 1.0):
                raise InputError("%s: %s=%r outside [0, 1]" % (where, key, v))
            rec[key] = v
        out[(base, tmpl)] = rec
    return out


def build_rl(rows):
    """rows of rl_evals -> {base: {rl_seed: {step: {template: record}}}} (used steps only)."""
    out = {}
    for i, row in enumerate(rows):
        where = "rl_evals row %d" % (i + 2)
        base = _str(row, "base", where)
        if base not in BASES:
            raise InputError("%s: unknown base %r" % (where, base))
        seed = _str(row, "rl_seed", where)
        step = _int(row, "step", where)
        tmpl = _str(row, "template", where)
        if step not in USED_STEPS:
            continue
        n_sym, x_sym = _count(row, "n_sym", "x_sym", where)
        orig = _count(row, "n_orig", "x_orig", where, optional=True)
        ss = row.get("sampler_seed")
        ss = None if ss is None or str(ss).strip() == "" else str(ss).strip()
        d = out.setdefault(base, {}).setdefault(seed, {}).setdefault(step, {})
        if tmpl in d:
            raise InputError("%s: duplicate (%s, %s, %d, %s)" % (where, base, seed, step, tmpl))
        d[tmpl] = dict(n_sym=n_sym, x_sym=x_sym, orig=orig, sampler_seed=ss)
    for base, seeds in out.items():
        if len(seeds) > 2:
            raise InputError("base %s has %d RL seeds (at most 2)" % (base, len(seeds)))
        ref = None
        for seed in sorted(seeds):
            for step in sorted(seeds[seed]):
                tset = frozenset(seeds[seed][step])
                if ref is None:
                    ref = tset
                elif tset != ref:
                    raise InputError("base %s: template set of (rl_seed %s, step %d) differs from "
                                     "the base's other evaluations" % (base, seed, step))
    return out


# ----------------------------------------------------------------------------- helpers
def smoothed_logit(x, n):
    p = (np.asarray(x, float) + 0.5) / (np.asarray(n, float) + 1.0)
    return np.log(p) - np.log1p(-p)


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj


def complete_seeds(rl, base):
    """RL seeds of `base` that have every used step, sorted as strings."""
    seeds = rl.get(base, {})
    return sorted(s for s in seeds if all(st in seeds[s] for st in USED_STEPS))


def _acc(step_rows):
    n = sum(r["n_sym"] for r in step_rows.values())
    x = sum(r["x_sym"] for r in step_rows.values())
    return x / n


# ----------------------------------------------------------------------------- G0-i
def g0_i(rl):
    reach, per_base, d2, incomplete = {}, {}, [], []
    for base in BASES:
        seeds = complete_seeds(rl, base)
        need = 1 if base in SINGLE_SEED_ALLOWED else 2
        if len(seeds) < need:
            incomplete.append("base %s has %d complete RL seed(s), needs %d"
                              % (base, len(seeds), need))
        if not seeds:
            continue
        rs = {}
        for s in seeds:
            accs = {st: _acc(rl[base][s][st]) for st in USED_STEPS}
            rs[s] = dict(acc_sym={str(st): accs[st] for st in USED_STEPS},
                         reach_sym=max(accs[st] for st in REACH_STEPS))
        vals = [rs[s]["reach_sym"] for s in seeds]
        reach[base] = (float(np.mean(vals)), len(vals))
        per_base[base] = dict(reach_sym=reach[base][0], n_rl_seeds=len(vals), seeds=rs)
        if len(vals) == 2:
            per_base[base]["d"] = vals[0] - vals[1]
            d2.append((vals[0] - vals[1]) ** 2 / 2.0)
    df = len(d2)
    sigma = math.sqrt(float(np.mean(d2))) if df > 0 else None
    pairs, pvals = [], []
    for a, b in PAIRS:
        rec = dict(a=a, b=b)
        if a in reach and b in reach and df > 0:
            diff = reach[a][0] - reach[b][0]
            se = sigma * math.sqrt(1.0 / reach[a][1] + 1.0 / reach[b][1])
            if se > 0:
                t = diff / se
                p = float(2.0 * stats.t.sf(abs(t), df))
            else:
                t = 0.0 if diff == 0 else math.copysign(math.inf, diff)
                p = 1.0 if diff == 0 else 0.0
            rec.update(diff=diff, se=se, t=t, p=p)
            pvals.append(p)
        else:
            rec.update(diff=None, se=None, t=None, p=None)
            incomplete.append("pair (%s, %s) cannot be tested" % (a, b))
        pairs.append(rec)
    min_adj = None
    if len(pvals) == len(PAIRS):
        adj = holm(pvals)
        for rec, a in zip(pairs, adj):
            rec["p_holm"] = float(a)
        min_adj = float(np.min(adj))
    passed = bool(min_adj is not None and min_adj < ALPHA)
    return dict(passed=passed, min_p_holm=min_adj, sigma_rl=sigma, df=df, reach=per_base,
                pairs=pairs), incomplete


# ----------------------------------------------------------------------------- bootstrap engine
def _unit_matrix(tmpl_idx, n_templates):
    """(T, width) matrix of unit indices per template, padded with -1."""
    groups = [[] for _ in range(n_templates)]
    for u, t in enumerate(tmpl_idx):
        groups[t].append(u)
    width = max(1, max(len(g) for g in groups))
    U = -np.ones((n_templates, width), dtype=np.int64)
    for t, g in enumerate(groups):
        U[t, :len(g)] = g
    return U


def _gather(U, draws):
    units = U[draws].reshape(draws.shape[0], -1)
    w = (units >= 0).astype(float)
    return np.where(units >= 0, units, 0), w


def _mrank(v, w):
    """Mid-ranks along axis 1; padded entries (w == 0) are pushed to the top and zeroed."""
    r = stats.rankdata(np.where(w > 0, v, np.inf), axis=1)
    return r * w


def _wcorr(a, b, w):
    n = w.sum(axis=1)
    n = np.where(n > 0, n, 1.0)
    a = (a - ((a * w).sum(1) / n)[:, None]) * w
    b = (b - ((b * w).sum(1) / n)[:, None]) * w
    saa, sbb, sab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    ok = (saa > 1e-9 * n) & (sbb > 1e-9 * n)
    out = np.full(a.shape[0], np.nan)
    out[ok] = sab[ok] / np.sqrt(saa[ok] * sbb[ok])
    return out


def _partial_batch(y, s, X, units, w, rank_cols=None):
    """Partial rank correlation of y and s given the columns of X, per resample (row)."""
    yr = _mrank(y[units], w)
    sr = _mrank(s[units], w)
    Xb = X[units] * w[:, :, None]
    if rank_cols is not None:                      # report-only: rank-transform the controls
        Xb = Xb.copy()
        for j in rank_cols:
            Xb[:, :, j] = _mrank(X[:, j][units], w)
    # unit root-mean-square columns: the projection is unchanged, and the cut-off of the
    # pseudo-inverse no longer depends on the unit of a linear control (nll_ms in nats or bits)
    sc = np.sqrt((Xb * Xb).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)[:, None])
    Xb = Xb / np.where(sc > 0, sc, 1.0)[:, None, :]
    A = np.einsum("cmi,cmj->cij", Xb, Xb)
    with np.errstate(all="ignore"):               # Accelerate BLAS raises spurious FP flags
        Ainv = np.linalg.pinv(A, rcond=1e-10, hermitian=True)   # default 1e-15 keeps noise modes
    P = np.einsum("cij,cmj->cmi", Ainv, Xb)       # (c, M, p): rows of A^+ X'
    ey = (yr - np.einsum("cmi,ci->cm", Xb, np.einsum("cmi,cm->ci", P, yr))) * w
    es = (sr - np.einsum("cmi,ci->cm", Xb, np.einsum("cmi,cm->ci", P, sr))) * w
    n = w.sum(axis=1)
    syy, sss, sys_ = (ey * ey).sum(1), (es * es).sum(1), (ey * es).sum(1)
    ok = (syy > 1e-7 * n) & (sss > 1e-7 * n)
    out = np.full(units.shape[0], np.nan)
    out[ok] = sys_[ok] / np.sqrt(syy[ok] * sss[ok])
    return np.clip(out, -1.0, 1.0)


def _demean(v, D, units, w):
    x = v[units] * w
    Db = D[units] * w[:, :, None]
    cnt = Db.sum(axis=1)
    mean = np.einsum("cm,cmb->cb", x, Db) / np.where(cnt > 0, cnt, 1.0)
    return np.round(x - np.einsum("cmb,cb->cm", Db, mean), 12)


def _evf_batch(d1, d2, signals, D, units, w):
    """Per resample: r12 and, per signal, (rho_mean, rho_1, rho_2). De-meaned within base."""
    a1 = _demean(d1, D, units, w)
    a2 = _demean(d2, D, units, w)
    r1, r2, rm = _mrank(a1, w), _mrank(a2, w), _mrank(_demean((d1 + d2) / 2.0, D, units, w), w)
    out = {"r12": _wcorr(r1, r2, w)}
    for name, s in signals.items():
        sr = _mrank(_demean(s, D, units, w), w)
        out[name] = (_wcorr(rm, sr, w), _wcorr(r1, sr, w), _wcorr(r2, sr, w))
    return out


def _evf_from(r12, rho):
    """Vectorised: reliability R, evf, signed evf; NaN where r12 <= 0 or undefined."""
    r12 = np.asarray(r12, float)
    rho = np.asarray(rho, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.where(r12 > 0, 2.0 * r12 / (1.0 + r12), np.nan)
        evf = rho * rho / R
    return R, evf, np.sign(rho) * evf


def _ci(samples):
    x = np.asarray(samples, float)
    fin = x[np.isfinite(x)]
    n_undef = int(x.size - fin.size)
    if fin.size == 0:
        return None, None, n_undef
    lo, hi = np.percentile(fin, [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2])
    return float(lo), float(hi), n_undef


def _stat(point, samples, undefined_as=None):
    x = np.asarray(samples, float)
    n_undef = int((~np.isfinite(x)).sum())
    if undefined_as is not None:
        x = np.where(np.isfinite(x), x, undefined_as)
    lo, hi, _ = _ci(x) if x.size else (None, None, 0)
    return dict(value=_num(point), lo=lo, hi=hi, n_undefined=n_undef)


def _num(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


# ----------------------------------------------------------------------------- G0-ii
def _delta(rl, base, seed, tmpl):
    a = rl[base][seed][DELTA_STEP][tmpl]
    b = rl[base][seed][BASE_STEP][tmpl]
    return a["x_sym"] / a["n_sym"] - b["x_sym"] / b["n_sym"]


def g0_ii(base, rl, n_boot=N_BOOT, boot_seed=BOOT_SEED, report_only=True, controls=None,
          k_set=None, placebo=None, templates=None):
    """`controls`, `k_set`, `placebo` and `templates` exist for the simulations and tests only
    (before/after comparison of the control set; synthetic template ids, `templates=False`); the
    command line always runs the frozen CONTROLS, K_SET, TEMPLATES and all reports."""
    templates = TEMPLATES if templates is None else templates
    controls = CONTROLS if controls is None else tuple(controls)
    k_set = K_SET if k_set is None else tuple(k_set)
    placebo = report_only if placebo is None else placebo
    warnings, incomplete = [], []
    seeds = {b: complete_seeds(rl, b) for b in BASES}
    for b in BASES:
        if not any(k[0] == b for k in base):
            incomplete.append("base %s has no rows in base_readouts" % b)
    # ---- units
    keys, n_nog, n_norl = [], 0, 0
    for (b, t) in sorted(base):
        if base[(b, t)]["G"] is None:
            n_nog += 1
            continue
        if not seeds[b] or t not in rl[b][seeds[b][0]][DELTA_STEP]:
            n_norl += 1
            continue
        keys.append((b, t))
    if n_nog:
        warnings.append("%d (base, template) units excluded: empty G" % n_nog)
    if n_norl:
        warnings.append("%d (base, template) units excluded: no RL evaluation" % n_norl)
    res = dict(passed=False, n_units=len(keys), n_units_no_G=n_nog, n_units_no_rl=n_norl)
    if templates is not False:
        want = set(templates)
        for b in BASES:
            rows = {t for bb, t in base if bb == b}
            have = {t for bb, t in keys if bb == b}
            if rows != want or have != want:
                incomplete.append(
                    "base %s: units are not the %d registered templates (%d registered templates "
                    "without a unit, %d rows of unregistered templates)"
                    % (b, len(want), len(want - have), len(rows - want)))
    if len(keys) < 20:
        incomplete.append("fewer than 20 units for G0-ii")
        return res, warnings, incomplete
    templates = sorted({t for _, t in keys})
    t_index = {t: i for i, t in enumerate(templates)}
    bases_present = [b for b in BASES if any(k[0] == b for k in keys)]
    b_index = {b: i for i, b in enumerate(bases_present)}
    N, T = len(keys), len(templates)
    rec = [base[k] for k in keys]
    tmpl_idx = np.array([t_index[t] for _, t in keys])
    base_idx = np.array([b_index[b] for b, _ in keys])
    D = np.zeros((N, len(bases_present)))
    D[np.arange(N), base_idx] = 1.0
    Y = np.array([np.mean([_delta(rl, b, s, t) for s in seeds[b]]) for b, t in keys])
    G = np.array([r["G"] for r in rec], float)
    rate = {
        "acc_orig": np.array([r["x_orig"] / r["n_orig"] for r in rec]),
        "acc_sym": np.array([r["x_sym"] / r["n_sym"] for r in rec]),
        "pass8_sym": np.array([r["x_pass8"] / r["n_inst"] for r in rec]),
        "p_der": np.array([r["x_der"] / r["n_sym"] for r in rec]),
        "nll_ms": np.array([r["nll_ms"] for r in rec], float),
    }
    xctl = {                                   # the form in which a control enters the regression
        "acc_orig": smoothed_logit([r["x_orig"] for r in rec], [r["n_orig"] for r in rec]),
        "acc_sym": smoothed_logit([r["x_sym"] for r in rec], [r["n_sym"] for r in rec]),
        "pass8_sym": smoothed_logit([r["x_pass8"] for r in rec], [r["n_inst"] for r in rec]),
        "p_der": smoothed_logit([r["x_der"] for r in rec], [r["n_sym"] for r in rec]),
        "nll_ms": np.array([r["nll_ms"] for r in rec], float),
    }
    res.update(n_templates=T, bases=bases_present,
               units_per_base={b: int((base_idx == b_index[b]).sum()) for b in bases_present})

    draws = np.random.default_rng(boot_seed).integers(0, T, size=(n_boot, T))
    ident_u, ident_w = np.arange(N)[None, :], np.ones((1, N))
    U = _unit_matrix(tmpl_idx, T)

    def partial_raw(signal, ctrls, rank_controls=False, boot=True, mask=None):
        """(point, per-resample values); undefined entries are NaN."""
        idx = np.arange(N) if mask is None else np.flatnonzero(mask)
        X = np.concatenate([D[idx]] + [xctl[c][idx][:, None] for c in ctrls], axis=1)
        rc = list(range(D.shape[1], X.shape[1])) if rank_controls else None
        y, s = Y[idx], signal[idx]
        if mask is None:
            Um, iu, iw = U, ident_u, ident_w
        else:
            Um = _unit_matrix(tmpl_idx[idx], T)
            iu, iw = np.arange(len(idx))[None, :], np.ones((1, len(idx)))
        point = _partial_batch(y, s, X, iu, iw, rc)[0]
        samples = []
        if boot:
            for i in range(0, n_boot, _CHUNK):
                units, w = _gather(Um, draws[i:i + _CHUNK])
                samples.append(_partial_batch(y, s, X, units, w, rc))
        samples = np.concatenate(samples) if samples else np.array([])
        return point, samples

    def partial(signal, ctrls, **kw):
        point, samples = partial_raw(signal, ctrls, **kw)
        return _stat(point, samples, undefined_as=0.0)

    # ---- gate statistic 1: partial Spearman of Y and G
    g_point, g_samples = partial_raw(G, controls)
    ps = _stat(g_point, g_samples, undefined_as=0.0)
    res["partial_spearman"] = ps

    # ---- gate statistic 2: EVF on bases with two RL seeds
    dual = [b for b in bases_present if len(seeds[b]) == 2]
    evf_res = dict(bases=dual, n_units=0, r12=None, reliability=None, ceiling=None, G=None)
    baseline_shared = []
    for b in dual:
        s1, s2 = seeds[b]
        r0a, r0b = rl[b][s1][BASE_STEP], rl[b][s2][BASE_STEP]
        same_counts = all(r0a[t]["x_sym"] == r0b[t]["x_sym"] and r0a[t]["n_sym"] == r0b[t]["n_sym"]
                          for t in r0a)
        ssa = {r["sampler_seed"] for r in r0a.values()}
        ssb = {r["sampler_seed"] for r in r0b.values()}
        same_seed = None not in ssa and None not in ssb and ssa == ssb and len(ssa) == 1
        if same_counts or same_seed:
            baseline_shared.append(b)
    if baseline_shared:
        warnings.append("step-0 baseline is shared between the two RL seeds of: %s (the "
                        "independent-baseline design of the spec is violated; reliability and "
                        "EVF are biased)" % ", ".join(baseline_shared))
    res["baseline_shared"] = baseline_shared
    evf_signed_G = None
    boot_evf = None
    if dual:
        m = np.array([k[0] in dual for k in keys])
        idx = np.flatnonzero(m)
        ek = [keys[i] for i in idx]
        d1 = np.array([_delta(rl, b, seeds[b][0], t) for b, t in ek])
        d2 = np.array([_delta(rl, b, seeds[b][1], t) for b, t in ek])
        De = D[idx][:, [b_index[b] for b in dual]]
        sigs = {"G": G[idx]}
        for c in k_set:
            sigs[c] = rate[c][idx]
        Ue = _unit_matrix(tmpl_idx[idx], T)
        n_e = len(idx)
        pt = _evf_batch(d1, d2, sigs, De, np.arange(n_e)[None, :], np.ones((1, n_e)))
        acc = {k: ([] if k == "r12" else ([], [], [])) for k in pt}
        for i in range(0, n_boot, _CHUNK):
            units, w = _gather(Ue, draws[i:i + _CHUNK])
            o = _evf_batch(d1, d2, sigs, De, units, w)
            acc["r12"].append(o["r12"])
            for name in sigs:
                for j in range(3):
                    acc[name][j].append(o[name][j])
        cat = lambda xs: np.concatenate(xs) if xs else np.array([])
        r12_b = cat(acc["r12"])
        r12_p = pt["r12"][0]
        R_p = _evf_from(r12_p, 0.0)[0]
        R_b = _evf_from(r12_b, np.zeros_like(r12_b))[0]
        evf_res.update(n_units=n_e, r12=_stat(r12_p, r12_b), reliability=_stat(R_p, R_b),
                       ceiling=_stat(np.sqrt(R_p), np.sqrt(R_b)))
        boot_evf = {}
        for name in sigs:
            rho_p, rho1_p, rho2_p = (x[0] for x in pt[name])
            rho_b, rho1_b, rho2_b = (cat(x) for x in acc[name])
            _, evf_p, evfs_p = _evf_from(r12_p, rho_p)
            _, evf_b, evfs_b = _evf_from(r12_b, rho_b)
            with np.errstate(invalid="ignore", divide="ignore"):
                prod_p = rho1_p * rho2_p / r12_p if r12_p > 0 else np.nan
                prod_b = np.where(r12_b > 0, rho1_b * rho2_b / r12_b, np.nan)
            boot_evf[name] = (float(evf_p), evf_b, float(evfs_p), evfs_b)
            evf_res[name] = dict(rho_mean=_stat(rho_p, rho_b), evf=_stat(evf_p, evf_b),
                                 evf_signed=_stat(evfs_p, evfs_b),
                                 evf_product=_stat(prod_p, prod_b))
        evf_signed_G = _num(boot_evf["G"][2])
        # Delta EVF = signed EVF(G) - max_c unsigned EVF(c), paired over resamples
        cp = np.array([boot_evf[c][0] for c in k_set])
        cb = np.stack([boot_evf[c][1] for c in k_set]) if n_boot else np.zeros((len(k_set), 0))
        d_p = boot_evf["G"][2] - np.max(cp) if np.all(np.isfinite(cp)) else np.nan
        d_b = boot_evf["G"][3] - np.max(cb, axis=0)
        evf_res["delta_evf"] = _stat(d_p, d_b)
        evf_res["best_control"] = (k_set[int(np.argmax(cp))] if np.all(np.isfinite(cp)) else None)
    else:
        incomplete.append("no base with two complete RL seeds: EVF undefined")
    res["evf"] = evf_res

    lo_ok = ps["value"] is not None and ps["lo"] is not None and ps["lo"] > 0
    evf_ok = evf_signed_G is not None and evf_signed_G >= EVF_MIN
    res["criteria"] = dict(partial_lower_bound_gt_0=bool(lo_ok), evf_G_ge_min=bool(evf_ok))
    res["passed"] = bool(lo_ok and evf_ok)

    # ---- report-only: placebo readouts (same controls, same resamples as G; never gated)
    pl, pl_raw, pl_max = {}, {}, None
    if placebo:
        for name in PLACEBOS:
            v = np.array([np.nan if r[name] is None else r[name] for r in rec], float)
            m = np.isfinite(v)
            if not m.any():
                continue                       # column absent or empty: no report
            if m.sum() < 20:
                warnings.append("placebo %s has fewer than 20 units: not reported" % name)
                continue
            full = bool(m.all())
            p_point, p_samples = partial_raw(np.where(m, v, 0.0), controls, mask=None if full else m)
            if full:
                gp, gs = g_point, g_samples
            else:                              # G on the placebo's units, so the difference is paired
                gp, gs = partial_raw(G, controls, mask=m)
            und = ~(np.isfinite(gs) & np.isfinite(p_samples))
            dsamp = np.where(np.isfinite(gs), gs, 0.0) - np.where(np.isfinite(p_samples), p_samples, 0.0)
            dstat = _stat(gp - p_point, dsamp)
            dstat["n_undefined"] = int(und.sum())
            pl[name] = dict(n_units=int(m.sum()),
                            partial_spearman=_stat(p_point, p_samples, undefined_as=0.0),
                            partial_spearman_G_same_units=_stat(gp, gs, undefined_as=0.0),
                            diff_G_minus_placebo=dstat)
            pl_raw[name] = (v, m, p_point, p_samples)
        if pl_raw:
            # rho_partial(G) - max over the reported placebos, paired, on their common units
            mc = np.all([x[1] for x in pl_raw.values()], axis=0)
            if mc.sum() < 20:
                warnings.append("placebos share fewer than 20 units: no maximum difference")
            else:
                if mc.all():
                    gp, gs = g_point, g_samples
                    pts = {n_: (x[2], x[3]) for n_, x in pl_raw.items()}
                else:
                    gp, gs = partial_raw(G, controls, mask=mc)
                    pts = {n_: partial_raw(np.where(x[1], x[0], 0.0), controls, mask=mc)
                           for n_, x in pl_raw.items()}
                names = list(pts)
                z0 = lambda a: np.where(np.isfinite(a), a, 0.0)
                pmax = np.max(np.stack([z0(pts[n_][1]) for n_ in names]), axis=0)
                ppt = np.array([pts[n_][0] for n_ in names], float)
                und = ~np.isfinite(gs) | np.any(np.stack([~np.isfinite(pts[n_][1]) for n_ in names]),
                                                axis=0)
                ok = bool(np.isfinite(gp) and np.all(np.isfinite(ppt)))
                pl_max = _stat(gp - np.max(ppt) if ok else np.nan, z0(gs) - pmax)
                pl_max["n_undefined"] = int(und.sum())
                pl_max.update(n_units=int(mc.sum()), placebos=names,
                              max_placebo=names[int(np.argmax(ppt))] if ok else None,
                              lower_bound_gt_0=bool(ok and pl_max["lo"] is not None
                                                    and pl_max["lo"] > 0))
        res["report_only"] = dict(placebo=pl, placebo_max_diff=pl_max)

    # ---- report-only
    if report_only:
        ro = res.setdefault("report_only", {})
        ro.setdefault("placebo", pl)
        ro.setdefault("placebo_max_diff", pl_max)
        ro["partial_spearman_rank_controls"] = partial(G, controls, rank_controls=True)
        ro["partial_spearman_controls"] = {
            c: partial(rate[c], [k for k in controls if k != c]) for c in k_set}
        ro["spearman_Y_G_raw"] = _num(stats.spearmanr(Y, G)[0]) if np.ptp(G) > 0 and np.ptp(Y) > 0 else None
        go = np.array([np.nan if r["G_orig"] is None else r["G_orig"] for r in rec], float)
        mo = np.isfinite(go)
        if mo.sum() >= 20:
            ro["G_orig"] = dict(n_units=int(mo.sum()),
                                partial_spearman=partial(np.where(mo, go, 0.0), controls, mask=mo))
        else:
            ro["G_orig"] = None
        ro["means_by_base"] = {
            b: dict(Y=float(Y[base_idx == b_index[b]].mean()), G=float(G[base_idx == b_index[b]].mean()),
                    **{c: float(rate[c][base_idx == b_index[b]].mean()) for c in CONTROLS})
            for b in bases_present}
    return res, warnings, incomplete


# ----------------------------------------------------------------------------- top level
def analyze(base_rows, rl_rows, n_boot=N_BOOT, boot_seed=BOOT_SEED, report_only=True,
            templates=None):
    base = build_base(base_rows)
    rl = build_rl(rl_rows)
    gi, inc_i = g0_i(rl)
    gii, warnings, inc_ii = g0_ii(base, rl, n_boot=n_boot, boot_seed=boot_seed,
                                  report_only=report_only, templates=templates)
    incomplete = inc_i + inc_ii
    status = "INCOMPLETE" if incomplete else "OK"
    i_pass = bool(gi.pop("passed") and status == "OK")
    ii_pass = bool(gii.pop("passed") and status == "OK")
    out = dict(status=status, g0_pass=bool(i_pass and ii_pass),
               g0_i=dict(**{"pass": i_pass}, **gi),
               g0_ii=dict(**{"pass": ii_pass}, **gii),
               incomplete=incomplete, warnings=warnings,
               constants=dict(bases=BASE_CKPT, pairs=[list(p) for p in PAIRS],
                              reach_steps=list(REACH_STEPS), delta_step=DELTA_STEP,
                              base_step=BASE_STEP, alpha=ALPHA, evf_min=EVF_MIN, n_boot=n_boot,
                              boot_seed=boot_seed, ci_level=CI_LEVEL, controls=list(CONTROLS),
                              K=list(K_SET), linear_controls=list(LINEAR_CONTROLS),
                              placebos=list(PLACEBOS), n_templates_required=len(TEMPLATES),
                              templates_excluded=list(TEMPLATES_EXCLUDED)))
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv):
    if len(argv) != 3:
        print(json.dumps(dict(status="ERROR",
                              error="usage: rp_g0_analyze.py <base_readouts.csv> <rl_evals.csv>")))
        return 2
    try:
        out = analyze(read_csv(argv[1]), read_csv(argv[2]))
        out["inputs"] = dict(base_sha256=_sha256(argv[1]), rl_sha256=_sha256(argv[2]))
        out["script_sha256"] = _sha256(__file__)
    except (InputError, OSError) as e:
        print(json.dumps(dict(status="ERROR", g0_pass=False, error=str(e))))
        return 2
    print(json.dumps(_clean(out), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
