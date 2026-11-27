"""Tests of rp_g0_analyze.py on synthetic data.

    /usr/bin/python3 -m pytest routeprog/tests/test_g0_analyze.py -q ; echo rc=$?

The simulation tests (marked by the `sim_` prefix) use 200 datasets each with 2,000 bootstrap
resamples; the full table with 10,000 resamples is produced by tests/sim_g0.py.
"""
import copy
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pytest
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import rp_g0_analyze as A  # noqa: E402
import sim_g0 as S  # noqa: E402

SCRIPT = os.path.join(os.path.dirname(HERE), "src", "rp_g0_analyze.py")
NB = 300          # bootstrap resamples in the fast unit tests


@pytest.fixture(scope="module")
def pool():
    with Pool(8) as p:
        yield p


def AN(*a, **k):
    """analyze() on synthetic template ids: the registered-template rule is switched off."""
    k.setdefault("templates", False)
    return A.analyze(*a, **k)


@pytest.fixture(scope="module")
def planted():
    return S.make_dataset(7, delta=0.4)


@pytest.fixture(scope="module")
def planted98():
    """98 templates carrying the registered ids, as the command line requires."""
    b, r = S.make_dataset(7, delta=0.4, n_templates=98)
    return S.real_ids(b), S.real_ids(r)


# ----------------------------------------------------------------------------- small pieces
def test_holm_known_values():
    adj = A.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(A.holm([0.5, 0.5, 0.5, 0.5]), [1, 1, 1, 1])
    assert np.allclose(A.holm([0.0, 1.0, 1.0, 1.0]), [0, 1, 1, 1])


def test_smoothed_logit():
    assert math.isclose(float(A.smoothed_logit(0, 400)), math.log((0.5 / 401) / (1 - 0.5 / 401)))
    assert math.isclose(float(A.smoothed_logit(400, 400)), -float(A.smoothed_logit(0, 400)))
    # (x*n + 0.5)/(n + 1) with x the rate
    x, n = 0.0325, 400
    p = (x * n + 0.5) / (n + 1)
    assert math.isclose(float(A.smoothed_logit(13, 400)), math.log(p / (1 - p)))


def _rl_rows(reach, n=100000):
    """reach: {base: [reach_seed0, reach_seed1?]} -> rows with one template; max sits at step 40."""
    rows = []
    for b, vals in reach.items():
        for s, v in enumerate(vals):
            for step, f in ((0, 0.3), (20, 0.8), (40, 1.0), (60, 0.9)):
                rows.append(dict(base=b, rl_seed="s%d" % s, step=step, template="t0", n_sym=n,
                                 x_sym=int(round(n * v * f))))
    return rows


def test_g0_i_hand_computed():
    reach = {"1e21_orig": [0.10, 0.12], "1e21_seed42": [0.11, 0.11], "1e21_seed62746": [0.13, 0.11],
             "C_small": [0.05, 0.06], "C_large": [0.20, 0.22]}
    res, inc = A.g0_i(A.build_rl(_rl_rows(reach)))
    assert inc == []
    d = [-0.02, 0.0, 0.02, -0.01, -0.02]
    sigma = math.sqrt(np.mean([x * x / 2 for x in d]))
    assert res["df"] == 5 and math.isclose(res["sigma_rl"], sigma, rel_tol=1e-9)
    assert math.isclose(res["reach"]["C_large"]["reach_sym"], 0.21, rel_tol=1e-9)
    assert math.isclose(res["reach"]["1e21_orig"]["seeds"]["s0"]["reach_sym"], 0.10, rel_tol=1e-9)
    t = (0.055 - 0.21) / (sigma * math.sqrt(1.0))
    p = 2 * stats.t.sf(abs(t), 5)
    pc = res["pairs"][0]
    assert (pc["a"], pc["b"]) == ("C_small", "C_large")
    assert math.isclose(pc["t"], t, rel_tol=1e-9) and math.isclose(pc["p"], p, rel_tol=1e-9)
    ps = [r["p"] for r in res["pairs"]]
    assert np.allclose([r["p_holm"] for r in res["pairs"]], A.holm(ps))
    assert res["passed"] and res["min_p_holm"] < 0.05


def test_g0_i_budget_rule_one_seed_for_C_large():
    reach = {"1e21_orig": [0.10, 0.12], "1e21_seed42": [0.11, 0.11], "1e21_seed62746": [0.13, 0.11],
             "C_small": [0.05, 0.06], "C_large": [0.21]}
    res, inc = A.g0_i(A.build_rl(_rl_rows(reach)))
    assert inc == [] and res["df"] == 4
    d = [-0.02, 0.0, 0.02, -0.01]
    sigma = math.sqrt(np.mean([x * x / 2 for x in d]))
    t = (0.055 - 0.21) / (sigma * math.sqrt(1 / 2 + 1 / 1))
    assert math.isclose(res["pairs"][0]["t"], t, rel_tol=1e-9)
    assert math.isclose(res["pairs"][0]["p"], 2 * stats.t.sf(abs(t), 4), rel_tol=1e-9)


def test_g0_i_missing_seed_elsewhere_is_incomplete():
    reach = {"1e21_orig": [0.10], "1e21_seed42": [0.11, 0.11], "1e21_seed62746": [0.13, 0.11],
             "C_small": [0.05, 0.06], "C_large": [0.20, 0.22]}
    rows = _rl_rows(reach)
    res, inc = A.g0_i(A.build_rl(rows))
    assert any("1e21_orig" in m for m in inc)
    b, _ = S.make_dataset(3)
    out = AN(b, rows, n_boot=50, report_only=False)
    assert out["status"] == "INCOMPLETE" and out["g0_pass"] is False
    assert out["g0_i"]["pass"] is False and out["g0_ii"]["pass"] is False


def test_g0_i_zero_noise():
    reach = {b: [0.1, 0.1] for b in A.BASES}
    res, _ = A.g0_i(A.build_rl(_rl_rows(reach)))
    assert res["sigma_rl"] == 0 and not res["passed"] and res["min_p_holm"] == 1.0
    reach["C_large"] = [0.2, 0.2]
    res, _ = A.g0_i(A.build_rl(_rl_rows(reach)))
    assert res["passed"] and res["pairs"][0]["p"] == 0.0


# ----------------------------------------------------------------------------- G0-ii vs reference
FIVE = ("acc_orig", "acc_sym", "pass8_sym", "p_der", "nll_ms")


def _reference(base_rows, rl_rows, signal="G", ctrl=FIVE):
    """Independent, loop-free-of-the-script recomputation of the two gate statistics.

    `signal` names the readout that takes the place of G in the partial correlation (units need a
    non-empty G and a non-empty `signal`); `ctrl` lists the controls: four smoothed logits and the
    raw nll_ms."""
    base, rl = A.build_base(base_rows), A.build_rl(rl_rows)
    keys = sorted(k for k in base if base[k]["G"] is not None and base[k][signal] is not None)
    bases = [b for b in A.BASES if any(k[0] == b for k in keys)]

    def acc(b, s, step, t):
        r = rl[b][s][step][t]
        return r["x_sym"] / r["n_sym"]

    d = {k: [acc(k[0], s, 60, k[1]) - acc(k[0], s, 0, k[1]) for s in sorted(rl[k[0]])] for k in keys}
    Y = np.array([np.mean(d[k]) for k in keys])
    G = np.array([base[k][signal] for k in keys])

    def lg(x, n):
        p = (x + 0.5) / (n + 1)
        return math.log(p / (1 - p))
    col = {"acc_orig": lambda r: lg(r["x_orig"], r["n_orig"]),
           "acc_sym": lambda r: lg(r["x_sym"], r["n_sym"]),
           "pass8_sym": lambda r: lg(r["x_pass8"], r["n_inst"]),
           "p_der": lambda r: lg(r["x_der"], r["n_sym"]),
           "nll_ms": lambda r: r["nll_ms"]}                       # linear, not logit
    C = np.array([[col[c](base[k]) for c in ctrl] for k in keys])
    D = np.array([[1.0 if k[0] == b else 0.0 for b in bases] for k in keys])
    X = np.hstack([D, C])
    ry, rg = stats.rankdata(Y), stats.rankdata(G)
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    eg = rg - X @ np.linalg.lstsq(X, rg, rcond=None)[0]
    rho = float(np.corrcoef(ey, eg)[0, 1])
    dual = [k for k in keys if len(d[k]) == 2]
    d1, d2, g = (np.array([d[k][0] for k in dual]), np.array([d[k][1] for k in dual]),
                 np.array([base[k]["G"] for k in dual]))
    for b in bases:
        m = np.array([k[0] == b for k in dual])
        if m.any():
            d1[m] -= d1[m].mean()
            d2[m] -= d2[m].mean()
            g[m] -= g[m].mean()
    d1, d2, g = np.round(d1, 12), np.round(d2, 12), np.round(g, 12)
    r12 = stats.spearmanr(d1, d2)[0]
    rm = stats.spearmanr(np.round((d1 + d2) / 2, 12), g)[0]
    R = 2 * r12 / (1 + r12)
    prod = stats.spearmanr(d1, g)[0] * stats.spearmanr(d2, g)[0] / r12
    return rho, r12, R, rm, rm * rm / R, prod


def test_g0_ii_matches_reference(planted):
    b, r = planted
    out = AN(b, r, n_boot=NB)
    rho, r12, R, rm, evf, prod = _reference(b, r)
    ii = out["g0_ii"]
    assert ii["n_units"] == 500
    assert math.isclose(ii["partial_spearman"]["value"], rho, abs_tol=1e-8)
    assert math.isclose(ii["evf"]["r12"]["value"], r12, abs_tol=1e-9)
    assert math.isclose(ii["evf"]["reliability"]["value"], R, abs_tol=1e-9)
    assert math.isclose(ii["evf"]["G"]["rho_mean"]["value"], rm, abs_tol=1e-9)
    assert math.isclose(ii["evf"]["G"]["evf"]["value"], evf, abs_tol=1e-9)
    assert math.isclose(ii["evf"]["G"]["evf_product"]["value"], prod, abs_tol=1e-9)
    ps = ii["partial_spearman"]
    assert ps["lo"] < ps["value"] < ps["hi"]
    assert ii["pass"] and ii["criteria"] == dict(partial_lower_bound_gt_0=True, evf_G_ge_min=True)
    assert set(ii["report_only"]["partial_spearman_controls"]) == set(A.K_SET)
    assert ii["evf"]["delta_evf"]["value"] is not None
    assert A.CONTROLS == FIVE and A.K_SET == FIVE[1:] and A.LINEAR_CONTROLS == ("nll_ms",)
    assert out["constants"]["controls"] == list(FIVE) and out["constants"]["K"] == list(FIVE[1:])


def test_five_control_cross_check_and_old_set(planted):
    """lstsq / spearmanr cross-check with 5 controls; the revision-1 set through the same engine;
    EVF of nll_ms and Delta EVF over K+ against scipy."""
    b, r = planted
    base, rl = A.build_base(b), A.build_rl(r)
    res5, _, _ = A.g0_ii(base, rl, n_boot=20, report_only=False, templates=False)
    res4, _, _ = A.g0_ii(base, rl, n_boot=20, report_only=False, templates=False, controls=S.OLD_CONTROLS,
                         k_set=S.OLD_K)
    rho5 = _reference(b, r)[0]
    rho4 = _reference(b, r, ctrl=S.OLD_CONTROLS)[0]
    assert math.isclose(res5["partial_spearman"]["value"], rho5, abs_tol=1e-8)
    assert math.isclose(res4["partial_spearman"]["value"], rho4, abs_tol=1e-8)
    assert abs(rho5 - rho4) > 1e-6                      # nll_ms really is in the regression
    # unsigned EVF of every control in K+ and Delta EVF, recomputed with scipy
    keys = sorted(base)
    d = {k: [A._delta(rl, k[0], s, k[1]) for s in sorted(rl[k[0]])] for k in keys}
    bidx = np.array([A.BASES.index(k[0]) for k in keys])

    def dm(v):
        v = np.array(v, float)
        for i in range(len(A.BASES)):
            v[bidx == i] -= v[bidx == i].mean()
        return np.round(v, 12)
    d1, d2 = dm([d[k][0] for k in keys]), dm([d[k][1] for k in keys])
    ybar = dm([(d[k][0] + d[k][1]) / 2 for k in keys])
    r12 = stats.spearmanr(d1, d2)[0]
    R = 2 * r12 / (1 + r12)
    sig = {"acc_sym": [base[k]["x_sym"] / base[k]["n_sym"] for k in keys],
           "pass8_sym": [base[k]["x_pass8"] / base[k]["n_inst"] for k in keys],
           "p_der": [base[k]["x_der"] / base[k]["n_sym"] for k in keys],
           "nll_ms": [base[k]["nll_ms"] for k in keys]}
    evf = {c: stats.spearmanr(ybar, dm(v))[0] ** 2 / R for c, v in sig.items()}
    for c in A.K_SET:
        assert math.isclose(res5["evf"][c]["evf"]["value"], evf[c], abs_tol=1e-9)
    rg = stats.spearmanr(ybar, dm([base[k]["G"] for k in keys]))[0]
    assert math.isclose(res5["evf"]["delta_evf"]["value"],
                        np.sign(rg) * rg * rg / R - max(evf.values()), abs_tol=1e-9)
    assert res5["evf"]["best_control"] == max(evf, key=evf.get)
    assert "nll_ms" not in res4["evf"]
    assert math.isclose(res4["evf"]["delta_evf"]["value"],
                        np.sign(rg) * rg * rg / R - max(evf[c] for c in S.OLD_K), abs_tol=1e-9)


def test_nll_ms_enters_linearly(planted):
    b, r = planted
    rho = AN(b, r, n_boot=10, report_only=False)["g0_ii"]["partial_spearman"]["value"]
    assert math.isclose(rho, _reference(b, r)[0], abs_tol=1e-8)
    for a, c in ((3.0, 1.0), (1.0 / math.log(2.0), 0.0), (1e6, -40.0), (1e-6, 0.0), (-1.0, 0.0)):
        b2 = [dict(x, nll_ms=a * x["nll_ms"] + c) for x in b]   # affine map / change of unit
        out = AN(b2, r, n_boot=10, report_only=False)["g0_ii"]
        assert math.isclose(rho, out["partial_spearman"]["value"], abs_tol=1e-7), (a, c)
    b3 = [dict(x, nll_ms=math.exp(2.0 * x["nll_ms"])) for x in b]   # monotone, non-linear
    rho3 = AN(b3, r, n_boot=10, report_only=False)["g0_ii"]["partial_spearman"]["value"]
    assert abs(rho - rho3) > 1e-6
    assert math.isclose(rho3, _reference(b3, r)[0], abs_tol=1e-8)


def test_nll_ms_parsing(planted):
    b, r = copy.deepcopy(planted[0]), planted[1]
    for x in b:
        x["nll_ms"] = "%.6f" % x["nll_ms"]               # strings, as read from a CSV
    b[0]["nll_ms"] = " 1.25 "
    rec = A.build_base(b)
    assert rec[(b[0]["base"], b[0]["template"])]["nll_ms"] == 1.25
    assert all(isinstance(v["nll_ms"], float) and math.isfinite(v["nll_ms"]) for v in rec.values())
    b[0]["nll_ms"] = "-0.5"                              # only finiteness is validated
    assert A.build_base(b)[(b[0]["base"], b[0]["template"])]["nll_ms"] == -0.5


@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "-inf", "", "  ", "abc", None, float("nan"),
                                 float("inf")])
def test_nll_ms_validation(tmp_path, planted98, bad):
    b, r = copy.deepcopy(planted98[0]), planted98[1]
    b[7]["nll_ms"] = bad
    with pytest.raises(A.InputError, match="nll_ms"):
        AN(b, r, n_boot=10, report_only=False)
    bp, rp = str(tmp_path / "base.csv"), str(tmp_path / "rl.csv")
    S.write_csv(bp, b, S.BASE_COLS)
    S.write_csv(rp, r, S.RL_COLS)
    run = subprocess.run([sys.executable, SCRIPT, bp, rp], capture_output=True, text=True)
    out = json.loads(run.stdout)
    assert run.returncode == 2 and out["status"] == "ERROR" and "nll_ms" in out["error"]


def test_nll_ms_column_missing_is_an_error(tmp_path, planted98):
    b, r = copy.deepcopy(planted98[0]), planted98[1]
    for x in b:
        del x["nll_ms"]
    with pytest.raises(A.InputError, match="missing nll_ms"):
        AN(b, r, n_boot=10, report_only=False)
    bp, rp = str(tmp_path / "base.csv"), str(tmp_path / "rl.csv")
    S.write_csv(bp, b, [c for c in S.BASE_COLS if c != "nll_ms"])
    S.write_csv(rp, r, S.RL_COLS)
    run = subprocess.run([sys.executable, SCRIPT, bp, rp], capture_output=True, text=True)
    assert run.returncode == 2 and json.loads(run.stdout)["status"] == "ERROR"


# ----------------------------------------------------------------------------- placebo reports
def _gate_view(out):
    ii = out["g0_ii"]
    return json.dumps(A._clean(dict(g0_pass=out["g0_pass"], status=out["status"], p=ii["pass"],
                                    ps=ii["partial_spearman"], evf=ii["evf"],
                                    crit=ii["criteria"], gi=out["g0_i"])), sort_keys=True)


def test_placebo_present(planted):
    b, r = planted
    out = AN(b, r, n_boot=NB)
    pl = out["g0_ii"]["report_only"]["placebo"]
    assert set(pl) == {"eq_rate", "G_null"} and out["constants"]["placebos"] == ["eq_rate", "G_null"]
    rho_g = _reference(b, r)[0]
    for name in ("eq_rate", "G_null"):
        blk = pl[name]
        rho_p = _reference(b, r, signal=name)[0]
        assert blk["n_units"] == 500
        assert math.isclose(blk["partial_spearman"]["value"], rho_p, abs_tol=1e-8)
        assert blk["partial_spearman_G_same_units"] == out["g0_ii"]["partial_spearman"]
        d = blk["diff_G_minus_placebo"]
        assert math.isclose(d["value"], rho_g - rho_p, abs_tol=1e-8)
        assert d["lo"] < d["value"] < d["hi"] and d["n_undefined"] == 0
        assert blk["partial_spearman"]["lo"] < blk["partial_spearman"]["hi"]
    # the planted effect is on G only: G beats both placebos
    assert pl["eq_rate"]["diff_G_minus_placebo"]["lo"] > 0
    assert pl["G_null"]["diff_G_minus_placebo"]["lo"] > 0
    pm = out["g0_ii"]["report_only"]["placebo_max_diff"]
    rp = {n: _reference(b, r, signal=n)[0] for n in ("eq_rate", "G_null")}
    assert math.isclose(pm["value"], rho_g - max(rp.values()), abs_tol=1e-8)
    assert pm["max_placebo"] == max(rp, key=rp.get) and pm["placebos"] == ["eq_rate", "G_null"]
    assert pm["n_units"] == 500 and pm["n_undefined"] == 0
    assert pm["lo"] < pm["value"] < pm["hi"] and pm["lower_bound_gt_0"] is True
    assert pm["lo"] <= min(pl[n]["diff_G_minus_placebo"]["lo"] for n in pl) + 1e-12


def test_placebo_same_draws_as_G(planted):
    """The interval of the difference is the percentile interval of per-resample differences taken
    on the resamples of the gate statistic."""
    b, r = planted
    base, rl = A.build_base(b), A.build_rl(r)
    nb = 40
    res, _, _ = A.g0_ii(base, rl, n_boot=nb, report_only=False, templates=False, placebo=True)
    keys = sorted(base)
    templates = sorted({k[1] for k in keys})
    t_index = {t: i for i, t in enumerate(templates)}
    draws = np.random.default_rng(A.BOOT_SEED).integers(0, len(templates), size=(nb, len(templates)))
    U = A._unit_matrix(np.array([t_index[k[1]] for k in keys]), len(templates))
    units, w = A._gather(U, draws)
    Y = np.array([np.mean([A._delta(rl, k[0], s, k[1]) for s in sorted(rl[k[0]])]) for k in keys])
    D = np.array([[1.0 if k[0] == bb_ else 0.0 for bb_ in A.BASES] for k in keys])
    C = np.column_stack([A.smoothed_logit([base[k][x] for k in keys], [base[k][n] for k in keys])
                         for x, n in (("x_orig", "n_orig"), ("x_sym", "n_sym"),
                                      ("x_pass8", "n_inst"), ("x_der", "n_sym"))]
                        + [np.array([base[k]["nll_ms"] for k in keys])])
    X = np.hstack([D, C])
    g = A._partial_batch(Y, np.array([base[k]["G"] for k in keys]), X, units, w)
    both = np.stack([A._partial_batch(Y, np.array([base[k][n_] for k in keys]), X, units, w)
                     for n_ in ("eq_rate", "G_null")])
    lo, hi = np.percentile(g - both.max(axis=0), [2.5, 97.5])
    pm = res["report_only"]["placebo_max_diff"]
    assert math.isclose(pm["lo"], lo, abs_tol=1e-10) and math.isclose(pm["hi"], hi, abs_tol=1e-10)
    assert pm["lower_bound_gt_0"] == bool(lo > 0)
    for name in ("eq_rate", "G_null"):
        p = A._partial_batch(Y, np.array([base[k][name] for k in keys]), X, units, w)
        lo, hi = np.percentile(g - p, [2.5, 97.5])
        d = res["report_only"]["placebo"][name]["diff_G_minus_placebo"]
        assert math.isclose(d["lo"], lo, abs_tol=1e-10) and math.isclose(d["hi"], hi, abs_tol=1e-10)
        lo, hi = np.percentile(p, [2.5, 97.5])
        q = res["report_only"]["placebo"][name]["partial_spearman"]
        assert math.isclose(q["lo"], lo, abs_tol=1e-10) and math.isclose(q["hi"], hi, abs_tol=1e-10)


def test_placebo_absent_and_never_gated(tmp_path, planted98):
    b, r = planted98
    full = AN(b, r, n_boot=NB)
    none = [{k: v for k, v in x.items() if k not in A.PLACEBOS} for x in b]
    out = AN(none, r, n_boot=NB)
    assert out["status"] == "OK" and out["g0_ii"]["report_only"]["placebo"] == {}
    assert out["g0_ii"]["report_only"]["placebo_max_diff"] is None
    assert _gate_view(out) == _gate_view(full)           # the gate does not see the placebos
    one = [{k: v for k, v in x.items() if k != "G_null"} for x in b]
    out = AN(one, r, n_boot=NB)
    assert set(out["g0_ii"]["report_only"]["placebo"]) == {"eq_rate"}
    pm, pe = (out["g0_ii"]["report_only"]["placebo_max_diff"],
              out["g0_ii"]["report_only"]["placebo"]["eq_rate"]["diff_G_minus_placebo"])
    assert pm["placebos"] == ["eq_rate"] and (pm["value"], pm["lo"], pm["hi"]) == \
        (pe["value"], pe["lo"], pe["hi"])
    assert out["g0_ii"]["report_only"]["placebo"]["eq_rate"] == \
        full["g0_ii"]["report_only"]["placebo"]["eq_rate"]
    empty = [dict(x, eq_rate="", G_null="") for x in b]  # columns present, cells empty
    out = AN(empty, r, n_boot=NB)
    assert out["g0_ii"]["report_only"]["placebo"] == {} and _gate_view(out) == _gate_view(full)
    # a placebo that would "pass" cannot change the verdict: copy Y's best friend into eq_rate
    cheat = [dict(x, eq_rate=x["G"], G_null=1.0 - x["G"]) for x in b]
    out = AN(cheat, r, n_boot=NB)
    assert _gate_view(out) == _gate_view(full)
    d = out["g0_ii"]["report_only"]["placebo"]["eq_rate"]["diff_G_minus_placebo"]
    assert d["value"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0
    pm = out["g0_ii"]["report_only"]["placebo_max_diff"]
    assert pm["value"] == 0.0 and pm["lo"] == 0.0 and pm["lower_bound_gt_0"] is False
    # CLI without the placebo columns
    bp, rp = str(tmp_path / "base.csv"), str(tmp_path / "rl.csv")
    S.write_csv(bp, none, [c for c in S.BASE_COLS if c not in A.PLACEBOS])
    S.write_csv(rp, r, S.RL_COLS)
    run = subprocess.run([sys.executable, SCRIPT, bp, rp], capture_output=True, text=True)
    o = json.loads(run.stdout)
    assert run.returncode == 0 and o["g0_ii"]["report_only"]["placebo"] == {}


def test_placebo_partly_missing_and_range(planted):
    b, r = copy.deepcopy(planted[0]), planted[1]
    for x in b:
        if x["template"] in ("t003", "t004"):
            x["eq_rate"] = ""
    out = AN(b, r, n_boot=NB)
    blk = out["g0_ii"]["report_only"]["placebo"]["eq_rate"]
    assert blk["n_units"] == 490 and out["g0_ii"]["n_units"] == 500
    sub = [x for x in b if x["template"] not in ("t003", "t004")]
    rsub = [x for x in r if x["template"] not in ("t003", "t004")]
    rho_p, rho_g = _reference(sub, rsub, signal="eq_rate")[0], _reference(sub, rsub)[0]
    assert math.isclose(blk["partial_spearman"]["value"], rho_p, abs_tol=1e-8)
    assert math.isclose(blk["partial_spearman_G_same_units"]["value"], rho_g, abs_tol=1e-8)
    assert math.isclose(blk["diff_G_minus_placebo"]["value"], rho_g - rho_p, abs_tol=1e-8)
    assert out["g0_ii"]["report_only"]["placebo"]["G_null"]["n_units"] == 500
    pm = out["g0_ii"]["report_only"]["placebo_max_diff"]         # common units of both placebos
    rho_n = _reference(sub, rsub, signal="G_null")[0]
    assert pm["n_units"] == 490
    assert math.isclose(pm["value"], rho_g - max(rho_p, rho_n), abs_tol=1e-8)
    for key, v in (("eq_rate", 1.2), ("G_null", -0.1), ("eq_rate", "x")):
        bad = copy.deepcopy(b)
        bad[0][key] = v
        with pytest.raises(A.InputError):
            AN(bad, r, n_boot=10, report_only=False)


def test_bootstrap_matches_explicit_resampling(planted):
    """The vectorised cluster bootstrap equals a literal row-duplicating resample."""
    b, r = planted
    base, rl = A.build_base(b), A.build_rl(r)
    res, _, _ = A.g0_ii(base, rl, n_boot=40, report_only=False, templates=False)
    templates = sorted({k[1] for k in base})
    draws = np.random.default_rng(A.BOOT_SEED).integers(0, len(templates), size=(40, len(templates)))
    vals = []
    for row in draws[:6]:
        bb, rr = [], []
        for j, ti in enumerate(row):
            t = templates[ti]
            for x in b:
                if x["template"] == t:
                    bb.append(dict(x, template="d%03d" % j))
            for x in r:
                if x["template"] == t:
                    rr.append(dict(x, template="d%03d" % j))
        vals.append(_reference(bb, rr)[0])
    # recompute the same six replicates through the engine
    keys = sorted(base)
    t_index = {t: i for i, t in enumerate(templates)}
    U = A._unit_matrix(np.array([t_index[k[1]] for k in keys]), len(templates))
    units, w = A._gather(U, draws[:6])
    Y = np.array([np.mean([A._delta(rl, k[0], s, k[1]) for s in sorted(rl[k[0]])]) for k in keys])
    G = np.array([base[k]["G"] for k in keys])
    D = np.array([[1.0 if k[0] == bb_ else 0.0 for bb_ in A.BASES] for k in keys])
    C = np.column_stack([A.smoothed_logit([base[k][x] for k in keys], [base[k][n] for k in keys])
                         for x, n in (("x_orig", "n_orig"), ("x_sym", "n_sym"),
                                      ("x_pass8", "n_inst"), ("x_der", "n_sym"))]
                        + [np.array([base[k]["nll_ms"] for k in keys])])
    got = A._partial_batch(Y, G, np.hstack([D, C]), units, w)
    assert np.allclose(got, vals, atol=1e-8)
    assert res["partial_spearman"]["lo"] is not None


def test_deterministic_and_cli(tmp_path, planted98):
    planted = planted98
    b, r = planted
    bp, rp = str(tmp_path / "base.csv"), str(tmp_path / "rl.csv")
    S.write_csv(bp, b, S.BASE_COLS)
    S.write_csv(rp, r, S.RL_COLS)
    runs = [subprocess.run([sys.executable, SCRIPT, bp, rp], capture_output=True, text=True)
            for _ in range(2)]
    assert runs[0].returncode == 0, runs[0].stderr
    assert runs[0].stdout == runs[1].stdout
    assert runs[0].stdout.count("\n") == 1
    out = json.loads(runs[0].stdout)
    assert out["status"] == "OK" and out["constants"]["n_boot"] == 10000
    assert len(out["script_sha256"]) == 64 and len(out["inputs"]["rl_sha256"]) == 64
    assert out["g0_ii"]["pass"] is True
    # row order must not matter
    rng = np.random.default_rng(0)
    b2 = [b[i] for i in rng.permutation(len(b))]
    r2 = [r[i] for i in rng.permutation(len(r))]
    o1 = AN(b, r, n_boot=NB)
    o2 = AN(b2, r2, n_boot=NB)
    assert json.dumps(A._clean(o1), sort_keys=True) == json.dumps(A._clean(o2), sort_keys=True)


def test_cli_errors(tmp_path, planted98):
    planted = planted98
    b, r = planted
    bad = copy.deepcopy(b)
    bad[3]["x_sym"] = 999
    bp, rp = str(tmp_path / "base.csv"), str(tmp_path / "rl.csv")
    S.write_csv(bp, bad, S.BASE_COLS)
    S.write_csv(rp, r, S.RL_COLS)
    run = subprocess.run([sys.executable, SCRIPT, bp, rp], capture_output=True, text=True)
    assert run.returncode == 2 and json.loads(run.stdout)["status"] == "ERROR"
    run = subprocess.run([sys.executable, SCRIPT, bp], capture_output=True, text=True)
    assert run.returncode == 2 and json.loads(run.stdout)["status"] == "ERROR"
    run = subprocess.run([sys.executable, SCRIPT, bp, str(tmp_path / "nope.csv")],
                         capture_output=True, text=True)
    assert run.returncode == 2 and json.loads(run.stdout)["status"] == "ERROR"


@pytest.mark.parametrize("mutate", [
    lambda b, r: b.append(dict(b[0])),                               # duplicate base row
    lambda b, r: r.append(dict(r[0])),                               # duplicate rl row
    lambda b, r: b[0].update(base="2e21"),                           # unknown base
    lambda b, r: b[0].update(G=1.5),                                 # G out of range
    lambda b, r: b[0].update(n_sym=0),                               # n <= 0
    lambda b, r: r[0].update(x_sym=-1),                              # negative count
    lambda b, r: r[0].update(x_sym="3.5"),                           # non-integer count
    lambda b, r: r.pop(5),                                           # ragged template set
    lambda b, r: r.extend(dict(x, rl_seed="rl9") for x in r[:400]),  # a third RL seed
    lambda b, r: b[0].update(x_der=b[0]["x_sym"] + 1),               # x_der > x_sym
])
def test_validation_errors(planted, mutate):
    b, r = copy.deepcopy(planted[0]), copy.deepcopy(planted[1])
    mutate(b, r)
    with pytest.raises(A.InputError):
        AN(b, r, n_boot=10, report_only=False)


# ----------------------------------------------------------------------------- registered templates
def test_registered_template_set(tmp_path, planted98):
    assert len(A.TEMPLATES) == 98 and "85" not in A.TEMPLATES and "87" not in A.TEMPLATES
    assert set(A.TEMPLATES) | {"85", "87"} == {str(i) for i in range(100)}
    tags = os.path.join(os.path.dirname(HERE), "s0", "symbolic", "template_tags.csv")
    if os.path.exists(tags):                      # the constant equals the certificate's table
        rows = A.read_csv(tags)
        assert {x["template_id"] for x in rows if int(x["k_cert_inst_zero"]) < int(x["inst_route_A"])} \
            == set(A.TEMPLATES)
    b, r = planted98
    out = A.analyze(b, r, n_boot=NB, report_only=False)
    assert out["status"] == "OK" and out["incomplete"] == [] and out["g0_ii"]["n_units"] == 490
    assert out["g0_ii"]["pass"] is True and out["constants"]["n_templates_required"] == 98
    # the same data under synthetic ids: every base is flagged
    sb, sr = S.make_dataset(7, delta=0.4, n_templates=98)
    out = A.analyze(sb, sr, n_boot=50, report_only=False)
    assert out["status"] == "INCOMPLETE" and out["g0_pass"] is False and out["g0_ii"]["pass"] is False
    assert sum("registered templates" in m for m in out["incomplete"]) == 5

    def run(bb, rr):
        return A.analyze(bb, rr, n_boot=50, report_only=False)
    # one registered template missing from one base
    out = run([x for x in b if not (x["base"] == "C_small" and x["template"] == "12")], r)
    assert out["status"] == "INCOMPLETE" and not out["g0_pass"]
    assert [m for m in out["incomplete"] if "registered" in m] == [
        "base C_small: units are not the 98 registered templates (1 registered templates without "
        "a unit, 0 rows of unregistered templates)"]
    # missing from every base (97 templates, still far more than 20 units)
    out = run([x for x in b if x["template"] != "12"], [x for x in r if x["template"] != "12"])
    assert out["status"] == "INCOMPLETE" and out["g0_ii"]["n_units"] == 485
    assert out["g0_ii"]["pass"] is False and out["g0_i"]["pass"] is False
    # an unregistered template (85) present
    eb = [dict(x, template="85") for x in b if x["template"] == "84"]
    er = [dict(x, template="85") for x in r if x["template"] == "84"]
    out = run(b + eb, r + er)
    assert out["status"] == "INCOMPLETE" and out["g0_ii"]["n_units"] == 495
    # a registered template with an empty G, or without RL evaluations
    out = run([dict(x, G="") if x["template"] == "3" else x for x in b], r)
    assert out["status"] == "INCOMPLETE" and out["g0_ii"]["n_units"] == 485
    out = run(b, [x for x in r if x["template"] != "3"])
    assert out["status"] == "INCOMPLETE"
    # command line: exit code 0, status INCOMPLETE, no pass
    bp, rp = str(tmp_path / "base.csv"), str(tmp_path / "rl.csv")
    S.write_csv(bp, [x for x in b if x["template"] != "12"], S.BASE_COLS)
    S.write_csv(rp, [x for x in r if x["template"] != "12"], S.RL_COLS)
    p = subprocess.run([sys.executable, SCRIPT, bp, rp], capture_output=True, text=True)
    o = json.loads(p.stdout)
    assert p.returncode == 0 and o["status"] == "INCOMPLETE" and o["g0_pass"] is False


# ----------------------------------------------------------------------------- edge cases
def test_edge_missing_rl_seed_for_C_large():
    b, r = S.make_dataset(11, delta=0.4, seeds_per_base={"C_large": 1})
    out = AN(b, r, n_boot=NB)
    assert out["status"] == "OK" and out["g0_i"]["df"] == 4
    assert out["g0_ii"]["n_units"] == 500
    assert out["g0_ii"]["evf"]["n_units"] == 400 and "C_large" not in out["g0_ii"]["evf"]["bases"]
    rho, r12, R, rm, evf, prod = _reference(b, r)
    assert math.isclose(out["g0_ii"]["partial_spearman"]["value"], rho, abs_tol=1e-8)
    assert math.isclose(out["g0_ii"]["evf"]["G"]["evf"]["value"], evf, abs_tol=1e-9)


def test_edge_run_without_step_60_is_not_complete():
    b, r = S.make_dataset(12)
    r = [x for x in r if not (x["base"] == "C_large" and x["rl_seed"] == "rl1" and x["step"] == 60)]
    out = AN(b, r, n_boot=50, report_only=False)
    assert out["status"] == "OK" and out["g0_i"]["reach"]["C_large"]["n_rl_seeds"] == 1
    r = [x for x in r if not (x["base"] == "C_small" and x["rl_seed"] == "rl1" and x["step"] == 0)]
    out = AN(b, r, n_boot=50, report_only=False)
    assert out["status"] == "INCOMPLETE" and not out["g0_pass"]


def test_edge_ties_and_all_zero_template():
    b, r = S.make_dataset(13, delta=0.4)
    for x in b:
        x["G"] = round(x["G"] * 4) / 4                    # heavy ties in G
        if x["template"] in ("t000", "t001"):             # templates nobody ever solves
            x.update(x_sym=0, x_pass8=0, x_der=0, x_unsup=0, x_orig=0, G=0.0)
    for x in r:
        if x["template"] in ("t000", "t001"):
            x["x_sym"] = 0
    out = A._clean(AN(b, r, n_boot=NB))
    json.dumps(out, allow_nan=False)
    ii = out["g0_ii"]
    assert out["status"] == "OK" and ii["n_units"] == 500
    rho = _reference(b, r)[0]
    assert math.isclose(ii["partial_spearman"]["value"], rho, abs_tol=1e-8)
    assert ii["partial_spearman"]["n_undefined"] == 0


def test_edge_constant_columns():
    b, r = S.make_dataset(14, delta=0.4)
    for x in b:                                           # p_der and acc_orig constant
        x.update(x_der=0, x_unsup=x["x_sym"], x_orig=0)
    out = A._clean(AN(b, r, n_boot=NB))
    json.dumps(out, allow_nan=False)
    assert out["status"] == "OK" and out["g0_ii"]["partial_spearman"]["value"] is not None
    assert math.isclose(out["g0_ii"]["partial_spearman"]["value"], _reference(b, r)[0], abs_tol=1e-8)
    assert out["g0_ii"]["evf"]["p_der"]["evf"]["value"] is None      # constant signal: undefined
    assert out["g0_ii"]["evf"]["delta_evf"]["value"] is None
    for x in b:                                           # constant G: undefined, cannot pass
        x["G"] = 0.25
    out = A._clean(AN(b, r, n_boot=NB))
    json.dumps(out, allow_nan=False)
    ps = out["g0_ii"]["partial_spearman"]
    assert ps["value"] is None and ps["n_undefined"] == NB and ps["lo"] == 0.0
    assert out["g0_ii"]["pass"] is False and out["g0_pass"] is False


def test_edge_constant_gain_gives_undefined_reliability():
    b, r = S.make_dataset(15)
    for x in r:
        x["x_sym"] = 40
    out = A._clean(AN(b, r, n_boot=NB))
    json.dumps(out, allow_nan=False)
    assert out["g0_ii"]["evf"]["r12"]["value"] is None
    assert out["g0_ii"]["pass"] is False and out["g0_i"]["pass"] is False


def test_edge_empty_G_excludes_unit_and_missing_base_is_incomplete():
    b, r = S.make_dataset(16)
    for x in b:
        if x["template"] == "t005":
            x["G"] = ""
    out = AN(b, r, n_boot=50, report_only=False)
    assert out["status"] == "OK" and out["g0_ii"]["n_units"] == 495
    assert out["g0_ii"]["n_templates"] == 99 and any("empty G" in w for w in out["warnings"])
    b2 = [x for x in b if x["base"] != "C_small"]
    out = AN(b2, r, n_boot=50, report_only=False)
    assert out["status"] == "INCOMPLETE" and out["g0_pass"] is False


def test_edge_98_templates_with_varying_n():
    """rp-cert-1.1: 98 templates have a k>0 instance; n_sym and n_inst count k>0 instances only and
    differ between templates. Nothing in the script assumes 100, 400 or 50."""
    b, r = S.make_dataset(19, delta=0.4, n_templates=98)
    rng = np.random.default_rng(5)
    ninst = {"t%03d" % t: int(rng.integers(3, 51)) for t in range(98)}
    for x in b:
        ni = ninst[x["template"]]
        ns = 8 * ni
        xs = min(x["x_sym"], ns)
        xd = min(x["x_der"], xs)
        x.update(n_inst=ni, n_sym=ns, x_sym=xs, x_der=xd, x_unsup=xs - xd,
                 x_pass8=min(x["x_pass8"], ni, xs))
    for x in r:
        ns = 8 * ninst[x["template"]]
        x.update(n_sym=ns, x_sym=min(x["x_sym"], ns))
    out = A._clean(AN(b, r, n_boot=NB))
    json.dumps(out, allow_nan=False)
    ii = out["g0_ii"]
    assert out["status"] == "OK" and out["incomplete"] == [] and out["warnings"] == []
    assert ii["n_units"] == 490 and ii["n_templates"] == 98
    assert ii["units_per_base"] == {bb: 98 for bb in A.BASES}
    rho, r12, R, rm, evf, prod = _reference(b, r)
    assert math.isclose(ii["partial_spearman"]["value"], rho, abs_tol=1e-8)
    assert math.isclose(ii["evf"]["G"]["evf"]["value"], evf, abs_tol=1e-9)
    # acc_sym of a run is the pooled ratio over the templates' own n_sym
    rl = A.build_rl(r)
    tot = sum(v["x_sym"] for v in rl["C_small"]["rl0"][40].values()) / \
        sum(v["n_sym"] for v in rl["C_small"]["rl0"][40].values())
    assert math.isclose(out["g0_i"]["reach"]["C_small"]["seeds"]["rl0"]["acc_sym"]["40"], tot,
                        rel_tol=1e-12)


def test_edge_shared_baseline_is_flagged():
    b, r = S.make_dataset(17, shared_baseline=True)
    out = AN(b, r, n_boot=50, report_only=False)
    assert set(out["g0_ii"]["baseline_shared"]) == set(A.BASES)
    assert any("baseline" in w for w in out["warnings"])
    b, r = S.make_dataset(17)
    assert AN(b, r, n_boot=50, report_only=False)["g0_ii"]["baseline_shared"] == []


def test_negative_association_cannot_pass():
    b, r = S.make_dataset(18, delta=-0.8, lam=0.0)
    out = AN(b, r, n_boot=NB, report_only=False)
    ii = out["g0_ii"]
    assert ii["evf"]["G"]["evf"]["value"] > 0.10 and ii["evf"]["G"]["evf_signed"]["value"] < 0
    assert ii["partial_spearman"]["hi"] < 0 and ii["pass"] is False


# ----------------------------------------------------------------------------- simulations
N_SIM, NB_SIM = 200, 2000


def test_sim_g0_ii_pure_null_false_pass(pool):
    r = S.rate_ii(N_SIM, NB_SIM, S.II_WORLDS["null_exact"], pool)
    print("\nG0-ii pure null:", json.dumps(r))
    assert r["pass_rate"] <= 0.05             # joint gate
    assert r["lower_bound_gt0_rate"] <= 0.10  # nominal one-sided 2.5%; 12/200 at these seeds


def test_sim_g0_ii_null_without_shared_gain(pool):
    r = S.rate_ii(N_SIM, NB_SIM, S.II_WORLDS["null_exact_no_shared_gain"], pool)
    print("\nG0-ii null, tau=0:", json.dumps(r))
    assert r["pass_rate"] <= 0.06


def test_sim_g0_ii_null_one_seed(pool):
    r = S.rate_ii(N_SIM, NB_SIM, S.II_WORLDS["null_exact_one_seed_C_large"], pool)
    print("\nG0-ii pure null, one seed for C_large:", json.dumps(r))
    assert r["pass_rate"] <= 0.06


def test_sim_g0_ii_null_ability_drives_gain(pool):
    """G independent of the gain given the measured acc_sym, gain driven by the latent ability."""
    r = S.rate_ii(N_SIM, NB_SIM, S.II_WORLDS["null_exact_ability_drives_gain"], pool)
    print("\nG0-ii exact null, ability drives gain:", json.dumps(r))
    assert r["pass_rate"] <= 0.09


def test_sim_g0_ii_power(pool):
    r3 = S.rate_ii(N_SIM, NB_SIM, S.II_WORLDS["planted_delta_0.3"], pool)
    r5 = S.rate_ii(N_SIM, NB_SIM, S.II_WORLDS["planted_delta_0.5"], pool)
    rn = S.rate_ii(N_SIM, NB_SIM, S.II_WORLDS["planted_negative_delta_0.5"], pool)
    print("\nG0-ii planted 0.3:", json.dumps(r3), "\nG0-ii planted 0.5:", json.dumps(r5),
          "\nG0-ii planted -0.5:", json.dumps(rn))
    assert r5["pass_rate"] >= 0.95 and r3["pass_rate"] >= 0.80
    assert rn["pass_rate"] == 0.0


def test_sim_g0_ii_proxy_dependence_on_nll_reliability(pool):
    """Proxy world (no route-specific effect): the false-pass rate before nll_ms, with nll_ms at
    reliability 0.8, and with a perfect nll_ms. Only the ordering of the extremes is asserted."""
    r = S.rate_ii_multi(N_SIM, NB_SIM, S.II_WORLDS["proxy_lam0.5_no_shared_gain"], pool,
                        labels=("before", "after_rel0.8", "after_rel1.0"))
    print("\nG0-ii proxy, tau=0:", json.dumps(r))
    assert r["before"]["pass_rate"] == 0.485               # revision-1 number, same seeds
    assert r["after_rel1.0"]["pass_rate"] < r["after_rel0.8"]["pass_rate"] <= r["before"]["pass_rate"]
    assert r["after_rel1.0"]["pass_rate"] <= 0.15
    pe = r["after_rel0.8"]["placebo_eq_rate"]
    assert pe["diff_lower_bound_gt0_rate"] <= 0.10         # G does not beat an equally able placebo
    assert r["after_rel0.8"]["placebo_max_diff"]["lower_bound_gt0_rate"] <= 0.05


def test_sim_g0_ii_placebo_max_diff_at_the_floor(pool):
    """Floor-realistic worlds (acc_sym near 0.015, p_der near 0.005): the report-only criterion
    'lower bound of rho_partial(G) - max placebo > 0' in a proxy world and under a planted effect."""
    lab = ("after_rel0.8",)
    px = S.rate_ii_multi(N_SIM, NB_SIM, S.II_WORLDS["floor_proxy_lam0.5_no_shared_gain"], pool,
                         labels=lab)["after_rel0.8"]
    pt = S.rate_ii_multi(N_SIM, NB_SIM, S.II_WORLDS["floor_planted_delta_0.5"], pool,
                         labels=lab)["after_rel0.8"]
    print("\nfloor proxy:", json.dumps(px), "\nfloor planted 0.5:", json.dumps(pt))
    assert px["placebo_max_diff"]["lower_bound_gt0_rate"] <= 0.05
    assert pt["placebo_max_diff"]["lower_bound_gt0_rate"] >= 0.80


def test_sim_g0_i_null_fwer(pool):
    for name in ("null_gauss", "null_gauss_one_seed_C_large", "null_binom"):
        r = S.rate_i(4000, S.I_WORLDS[name], pool)
        print("\nG0-i", name, json.dumps(r))
        assert r["pass_rate"] <= 0.062        # FWER <= 5%; 4,000 datasets, 3.5 sigma slack


def test_sim_g0_i_power(pool):
    r8 = S.rate_i(2000, S.I_WORLDS["alt_gauss_C_8sigma"], pool)
    r3 = S.rate_i(2000, S.I_WORLDS["alt_gauss_C_3sigma"], pool)
    print("\nG0-i 8 sigma:", json.dumps(r8), "\nG0-i 3 sigma:", json.dumps(r3))
    assert r8["pass_rate"] >= 0.90 and r8["pass_rate"] > r3["pass_rate"] > 0.05
