#!/usr/bin/env python3
"""Synthetic worlds for rp_g0_analyze.py (sample-level generator + rate estimation).

Run as a script to produce routeprog/s0/g0-analysis/sim_results_v2_n<N>_boot<B>.json:
    python3 sim_g0.py [n_datasets] [n_boot] [n_workers] [world,world,...|all] [label,...|main] [g0i]
Results of successive invocations with the same N and B are merged into the same file.

Revision 2 (2026-11-27): every world also generates the dense ability control `nll_ms` and the
placebo readouts `eq_rate` and `G_null`. They are drawn from a second generator, so every column
of revision 1 is bit-identical for a given seed. Each G0-ii world is analysed three times on the
same datasets: with the revision-1 control set ("before"), and with the frozen control set at
nll_ms reliability 0.8 and 0.5 (labels "main"); reliabilities 0.95 and 1.0 are available as extra
labels.
"""
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import rp_g0_analyze as A  # noqa: E402

STEP_FRAC = {0: 0.0, 20: 0.5, 40: 0.8, 60: 1.0}
BASE_COLS = ["base", "template", "n_sym", "x_sym", "n_inst", "x_pass8", "x_der", "x_unsup", "G",
             "n_orig", "x_orig", "G_orig", "nll_ms", "eq_rate", "G_null"]
OLD_CONTROLS = ("acc_orig", "acc_sym", "pass8_sym", "p_der")      # revision-1 control set
OLD_K = ("acc_sym", "pass8_sym", "p_der")
RL_COLS = ["base", "rl_seed", "step", "template", "n_sym", "x_sym", "n_orig", "x_orig",
           "sampler_seed"]


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_dataset(seed, n_templates=100, n_inst=50, n_per=8, n_orig=256, mu=-3.0, sd_t=1.0,
                 sd_bt=0.5, sd_inst=0.7, lam=0.5, tau=0.7, kappa=0.0, delta=0.0, sd_seed=0.3,
                 run_sd=0.1, base_gain=1.0, base_level=None, base_g0=None, seeds_per_base=None,
                 shared_baseline=False, g_link=0.9, nll_rel=0.8, nll_mean=1.2, nll_sd=0.25,
                 lam_eq=None, placebos=True, der_logit=0.5):
    """One synthetic G0 dataset. Returns (base_rows, rl_rows) as lists of dicts.

    kappa : effect of the latent (true) ability on the logit gain   -> confounded null
    delta : effect of the route latent orthogonal to ability        -> planted G effect
    lam   : correlation of the route latent with the latent ability
    tau   : sd of a template-level gain component shared by bases and RL seeds
    nll_rel : minus the correlation of nll_ms with the latent ability z across (base, template)
              units within a base. nll_ms = nll_mean - 0.3 level_b
                                            - nll_sd (nll_rel z + sqrt(1 - nll_rel^2) w),
              w = (w_t + w_bt)/sqrt(2) a wording component (half shared by the bases of a
              template) that is independent of the gain and of the route latent.
    lam_eq  : correlation with z of the latent behind both placebos (default: lam, so the
              placebos are thermometers of ability exactly as strong as G); the rest of that
              latent is independent of the route latent and of the gain. eq_rate mirrors the
              construction of G (0.98 on correct samples, sigmoid(latent) on wrong ones);
              G_null is a rare value coincidence, sigmoid(-3 + 0.5 latent + 0.3 noise).
    der_logit : logit of the share of correct samples that count as derived (p_der = share x acc)
    nll_ms, eq_rate and G_null come from a second generator: the other columns do not depend
    on these arguments.
    """
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng([int(seed), 2])
    bases = A.BASES
    B, T = len(bases), n_templates
    level = np.array([(base_level or {}).get(b, 0.0) for b in bases])
    g0 = np.array([(base_g0 or {}).get(b, 0.0) for b in bases])
    nseeds = [(seeds_per_base or {}).get(b, 2) for b in bases]
    a_t = rng.normal(0, sd_t, T)
    e_bt = rng.normal(0, sd_bt, (B, T))
    z = (a_t[None, :] + e_bt) / np.sqrt(sd_t ** 2 + sd_bt ** 2)
    theta = mu + level[:, None] + a_t[None, :] + e_bt
    g_perp = rng.normal(0, 1, (B, T))
    gamma = lam * z + np.sqrt(1 - lam ** 2) * g_perp
    k = rng.integers(1, 5, T)
    inst = theta[:, :, None] + rng.normal(0, sd_inst, (B, T, n_inst))
    # ---- base readout (G0-R)
    c = rng.binomial(n_per, _sig(inst))
    x_sym = c.sum(-1)
    x_pass8 = (c > 0).sum(-1)
    n_sym = n_inst * n_per
    h = _sig(-1.5 + gamma)
    hits = rng.binomial(k[None, :] * x_sym, g_link) + rng.binomial(k[None, :] * (n_sym - x_sym), h)
    G = hits / (k[None, :] * n_sym)
    x_der = rng.binomial(x_sym, _sig(der_logit + 0.7 * rng.normal(0, 1, (B, T))))
    x_orig = rng.binomial(n_orig, _sig(theta + 0.8 * rng.normal(0, 1, (B, T))))
    hits_o = rng.binomial(k[None, :] * x_orig, g_link) + rng.binomial(k[None, :] * (n_orig - x_orig), h)
    G_orig = hits_o / (k[None, :] * n_orig)
    # ---- revision 2: dense ability control and placebos (second generator, fixed draw order)
    word = (rng2.normal(0, 1, T)[None, :] + rng2.normal(0, 1, (B, T))) / np.sqrt(2.0)
    q_perp = rng2.normal(0, 1, (B, T))
    gn_noise = rng2.normal(0, 1, (B, T))
    nll = np.maximum(nll_mean - 0.3 * level[:, None]
                     - nll_sd * (nll_rel * z + np.sqrt(1 - nll_rel ** 2) * word), 0.02)
    le = lam if lam_eq is None else lam_eq
    gamma_eq = le * z + np.sqrt(1 - le ** 2) * q_perp
    eq_rate = (rng2.binomial(x_sym, 0.98) + rng2.binomial(n_sym - x_sym, _sig(gamma_eq))) / n_sym
    G_null = rng2.binomial(k[None, :] * n_sym, _sig(-3.0 + 0.5 * gamma_eq + 0.3 * gn_noise)) \
        / (k[None, :] * n_sym)
    base_rows = []
    for bi, b in enumerate(bases):
        for t in range(T):
            row = dict(base=b, template="t%03d" % t, n_sym=n_sym, x_sym=int(x_sym[bi, t]),
                       n_inst=n_inst, x_pass8=int(x_pass8[bi, t]),
                       x_der=int(x_der[bi, t]), x_unsup=int(x_sym[bi, t] - x_der[bi, t]),
                       G=float(G[bi, t]), n_orig=n_orig, x_orig=int(x_orig[bi, t]),
                       G_orig=float(G_orig[bi, t]), nll_ms=float(nll[bi, t]))
            if placebos:
                row.update(eq_rate=float(eq_rate[bi, t]), G_null=float(G_null[bi, t]))
            base_rows.append(row)
    # ---- RL evaluations
    u_t = rng.normal(0, 1, T)
    eta = base_gain + g0[:, None] + tau * u_t[None, :] + kappa * z + delta * g_perp
    rl_rows = []
    for bi, b in enumerate(bases):
        for s in range(nseeds[bi]):
            shift = eta[bi] + rng.normal(0, sd_seed, T) + rng.normal(0, run_sd)
            for step in A.USED_STEPS:
                if step == 0 and shared_baseline:
                    xs = x_sym[bi]
                else:
                    p = _sig(inst[bi] + STEP_FRAC[step] * shift[:, None])
                    xs = rng.binomial(n_per, p).sum(-1)
                for t in range(T):
                    rl_rows.append(dict(base=b, rl_seed="rl%d" % s, step=step, template="t%03d" % t,
                                        n_sym=n_sym, x_sym=int(xs[t]), n_orig="", x_orig="",
                                        sampler_seed=("ro" if (step == 0 and shared_baseline)
                                                      else "%d-%d" % (s, step))))
    return base_rows, rl_rows


def make_reach_dataset(seed, mode="gauss", sigma=0.01, means=None, seeds_per_base=None,
                       n_templates=100, n_sym=400):
    """RL rows only, for G0-i. mode 'gauss': reach = mean + N(0, sigma) realised exactly through
    one pseudo-template with a huge n; mode 'binom': template-level binomial evaluation noise on
    top of an RL-seed effect of sd `sigma` (logit scale), max over three checkpoints."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in A.BASES:
        m = (means or {}).get(b, 0.10)
        for s in range((seeds_per_base or {}).get(b, 2)):
            if mode == "gauss":
                n = 10 ** 9
                target = min(max(m + rng.normal(0, sigma), 0.0), 1.0)
                for step, f in STEP_FRAC.items():
                    rows.append(dict(base=b, rl_seed="rl%d" % s, step=step, template="t0", n_sym=n,
                                     x_sym=int(round(n * target * (0.25 + 0.75 * f)))))
            else:
                lt = np.log(m / (1 - m)) + rng.normal(0, 1.0, n_templates)
                run = rng.normal(0, sigma)
                for step, f in STEP_FRAC.items():
                    p = _sig(lt - 1.0 + f * (1.0 + run) + rng.normal(0, sigma / 2))
                    xs = rng.binomial(n_sym, p)
                    for t in range(n_templates):
                        rows.append(dict(base=b, rl_seed="rl%d" % s, step=step,
                                         template="t%03d" % t, n_sym=n_sym, x_sym=int(xs[t])))
    return rows


def real_ids(rows):
    """Rename the synthetic template ids t000.. to the registered ids (needs 98 templates)."""
    return [dict(x, template=A.TEMPLATES[int(x["template"][1:])]) for x in rows]


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ----------------------------------------------------------------------------- rate estimation
CONFIGS = {                        # label -> (make_dataset overrides, g0_ii overrides)
    "before": (dict(), dict(controls=OLD_CONTROLS, k_set=OLD_K, placebo=False)),
    "after_rel0.8": (dict(nll_rel=0.8), dict(placebo=True)),
    "after_rel0.5": (dict(nll_rel=0.5), dict(placebo=True)),
    "after_rel0.95": (dict(nll_rel=0.95), dict(placebo=False)),
    "after_rel1.0": (dict(nll_rel=1.0), dict(placebo=False)),
}
MAIN_LABELS = ("before", "after_rel0.8", "after_rel0.5")


def _summ(res, inc):
    ps, ev = res["partial_spearman"], res["evf"]
    g = ev.get("G") or {}
    de = ev.get("delta_evf") or {}
    out = dict(passed=bool(res["passed"] and not inc), rho=ps["value"], lo=ps["lo"], hi=ps["hi"],
               lo_ok=res["criteria"]["partial_lower_bound_gt_0"],
               evf_ok=res["criteria"]["evf_G_ge_min"],
               evf=(g.get("evf_signed") or {}).get("value"),
               r12=(ev.get("r12") or {}).get("value"),
               delta_evf=de.get("value"),
               delta_evf_lo_ok=bool(de.get("lo") is not None and de["lo"] > 0),
               best_control=ev.get("best_control"))
    for name, blk in ((res.get("report_only") or {}).get("placebo") or {}).items():
        p, d = blk["partial_spearman"], blk["diff_G_minus_placebo"]
        out["pl_" + name] = dict(rho=p["value"], lo_ok=bool(p["lo"] is not None and p["lo"] > 0),
                                 diff=d["value"], diff_lo_ok=bool(d["lo"] is not None and d["lo"] > 0))
    pm = (res.get("report_only") or {}).get("placebo_max_diff")
    if pm:
        out["pl_max"] = dict(diff=pm["value"], lo_ok=bool(pm["lower_bound_gt_0"]))
    return out


def _one_ii(args):
    seed, n_boot, kw = args
    b, r = make_dataset(seed, **kw)
    base, rl = A.build_base(b), A.build_rl(r)
    res, _, inc = A.g0_ii(base, rl, n_boot=n_boot, report_only=False, templates=False)
    return _summ(res, inc)


def _one_ii_multi(args):
    """One dataset per seed, analysed under every configuration (same seed, same resamples)."""
    seed, n_boot, kw, labels = args
    out = {}
    for lab in labels:
        dkw, akw = CONFIGS[lab]
        b, r = make_dataset(seed, **dict(kw, **dkw))
        res, _, inc = A.g0_ii(A.build_base(b), A.build_rl(r), n_boot=n_boot, report_only=False,
                              templates=False, **akw)
        out[lab] = _summ(res, inc)
    return out


def _one_i(args):
    seed, kw = args
    res, inc = A.g0_i(A.build_rl(make_reach_dataset(seed, **kw)))
    return dict(passed=bool(res["passed"] and not inc), min_p=res["min_p_holm"], df=res["df"])


def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def _agg(out, n, n_boot, kw):
    de = [o["delta_evf"] for o in out if o["delta_evf"] is not None]
    bc = {}
    for o in out:
        bc[str(o["best_control"])] = bc.get(str(o["best_control"]), 0) + 1
    r = dict(n=n, n_boot=n_boot, params=kw,
             pass_rate=float(np.mean([o["passed"] for o in out])),
             lower_bound_gt0_rate=float(np.mean([o["lo_ok"] for o in out])),
             evf_ge_min_rate=float(np.mean([o["evf_ok"] for o in out])),
             median_rho=_med([o["rho"] for o in out]), median_evf_G=_med([o["evf"] for o in out]),
             median_r12=_med([o["r12"] for o in out]),
             median_delta_evf=_med([o["delta_evf"] for o in out]),
             delta_evf_gt0_rate=float(np.mean([d > 0 for d in de])) if de else None,
             delta_evf_lower_bound_gt0_rate=float(np.mean([o["delta_evf_lo_ok"] for o in out])),
             best_control_counts=bc)
    if n > 200:                    # the first 200 seeds are the datasets of the 200-dataset runs
        r["pass_rate_first200"] = float(np.mean([o["passed"] for o in out[:200]]))
    for name in A.PLACEBOS:
        pl = [o["pl_" + name] for o in out if ("pl_" + name) in o]
        if pl:
            r["placebo_" + name] = dict(
                median_rho=_med([p["rho"] for p in pl]),
                lower_bound_gt0_rate=float(np.mean([p["lo_ok"] for p in pl])),
                median_diff_G_minus_placebo=_med([p["diff"] for p in pl]),
                diff_lower_bound_gt0_rate=float(np.mean([p["diff_lo_ok"] for p in pl])))
    pm = [o["pl_max"] for o in out if "pl_max" in o]
    if pm:
        r["placebo_max_diff"] = dict(median=_med([p["diff"] for p in pm]),
                                     lower_bound_gt0_rate=float(np.mean([p["lo_ok"] for p in pm])),
                                     point_gt0_rate=float(np.mean([p["diff"] is not None
                                                                   and p["diff"] > 0 for p in pm])))
        # candidate G1-a: [partial-correlation LB > 0] AND [placebo_max_diff LB > 0] AND
        # [signed EVF(G) >= 0.10]; "_point" replaces the middle term by its point estimate > 0
        full = [o for o in out if "pl_max" in o]
        r["g1a_candidate_rate"] = float(np.mean(
            [o["lo_ok"] and o["evf_ok"] and o["pl_max"]["lo_ok"] for o in full]))
        r["g1a_candidate_point_rate"] = float(np.mean(
            [o["lo_ok"] and o["evf_ok"] and o["pl_max"]["diff"] is not None
             and o["pl_max"]["diff"] > 0 for o in full]))
        r["g1a_no_evf_rate"] = float(np.mean([o["lo_ok"] and o["pl_max"]["lo_ok"] for o in full]))
    return r


def rate_ii(n, n_boot, kw, pool, seed0=1000):
    """Frozen control set (nll_ms at the generator's default reliability 0.8), no placebo."""
    out = pool.map(_one_ii, [(seed0 + i, n_boot, kw) for i in range(n)])
    return _agg(out, n, n_boot, kw)


def rate_ii_multi(n, n_boot, kw, pool, seed0=1000, labels=MAIN_LABELS, records=None):
    """`records`: a path; the per-dataset outcomes are appended there as one JSON line."""
    out = pool.map(_one_ii_multi, [(seed0 + i, n_boot, kw, tuple(labels)) for i in range(n)],
                   chunksize=1)
    if records:
        with open(records, "a") as fh:
            fh.write(json.dumps(dict(params=kw, seed0=seed0, n=n, n_boot=n_boot, datasets=out),
                                default=str) + "\n")
    return {lab: _agg([o[lab] for o in out], n, n_boot, kw) for lab in labels}


def rate_i(n, kw, pool, seed0=5000):
    out = pool.map(_one_i, [(seed0 + i, kw) for i in range(n)])
    return dict(n=n, params=kw, pass_rate=float(np.mean([o["passed"] for o in out])),
                df=out[0]["df"])


# Exact nulls: lam = 0, so G depends on the latent ability only through the measured x_sym and
# G is independent of the gain given the controls. "proxy" worlds: lam > 0, the route latent is
# correlated with the latent ability, so G is a second noisy thermometer of the same ability that
# the count-based controls measure with error; no route-specific effect on the gain (delta = 0).
FLOOR = dict(mu=-5.0, der_logit=-0.7)
II_WORLDS = {
    "null_exact": dict(lam=0.0),
    "null_exact_ability_drives_gain": dict(lam=0.0, kappa=0.5),
    "null_exact_no_shared_gain": dict(lam=0.0, tau=0.0),
    "null_exact_one_seed_C_large": dict(lam=0.0, seeds_per_base={"C_large": 1}),
    "null_exact_shared_baseline": dict(lam=0.0, shared_baseline=True),
    "proxy_lam0.5": dict(lam=0.5),
    "proxy_lam0.5_no_shared_gain": dict(lam=0.5, tau=0.0),
    "proxy_lam0.5_ability_drives_gain": dict(lam=0.5, kappa=0.5),
    "proxy_lam0.5_shared_baseline": dict(lam=0.5, shared_baseline=True),
    "planted_delta_0.15": dict(lam=0.0, delta=0.15),
    "planted_delta_0.3": dict(lam=0.0, delta=0.3),
    "planted_delta_0.5": dict(lam=0.0, delta=0.5),
    "planted_delta_0.3_one_seed_C_large": dict(lam=0.0, delta=0.3, seeds_per_base={"C_large": 1}),
    "planted_negative_delta_0.5": dict(lam=0.0, delta=-0.5),
    # revision 2, floor realism: the measured 1e21 floor is acc_sym near 0.015 and p_der near
    # 0.005 (about 2 derived-correct samples per template among 400); mu = -5.0 and
    # der_logit = -0.7 reproduce both (see sim_results_v2_thermometers.json)
    "floor_null_exact": dict(lam=0.0, **FLOOR),
    "floor_proxy_lam0.5": dict(lam=0.5, **FLOOR),
    "floor_proxy_lam0.5_shared_baseline": dict(lam=0.5, shared_baseline=True, **FLOOR),
    "floor_proxy_lam0.5_ability_drives_gain": dict(lam=0.5, kappa=0.5, **FLOOR),
    "floor_proxy_lam0.5_no_shared_gain": dict(lam=0.5, tau=0.0, **FLOOR),
    "floor_planted_delta_0.15": dict(lam=0.0, delta=0.15, **FLOOR),
    "floor_planted_delta_0.3": dict(lam=0.0, delta=0.3, **FLOOR),
    "floor_planted_delta_0.5": dict(lam=0.0, delta=0.5, **FLOOR),
    # sensitivity of the placebo difference: placebos that load on ability less than G does
    "floor_proxy_lam0.5_placebo_lam0.25": dict(lam=0.5, lam_eq=0.25, **FLOOR),
    "floor_proxy_lam0.5_placebo_lam0": dict(lam=0.5, lam_eq=0.0, **FLOOR),
    "floor_proxy_lam0.5_no_shared_gain_placebo_lam0.25": dict(lam=0.5, lam_eq=0.25, tau=0.0, **FLOOR),
}
_LV = {"C_small": 0.06, "C_large": 0.06}
I_WORLDS = {
    "null_gauss": dict(mode="gauss", sigma=0.01, means=_LV),
    "null_gauss_one_seed_C_large": dict(mode="gauss", sigma=0.01, means=_LV,
                                        seeds_per_base={"C_large": 1}),
    "null_binom": dict(mode="binom", sigma=0.15, means=_LV),
    "alt_gauss_C_3sigma": dict(mode="gauss", sigma=0.01, means={"C_small": 0.06, "C_large": 0.09}),
    "alt_gauss_C_5sigma": dict(mode="gauss", sigma=0.01, means={"C_small": 0.06, "C_large": 0.11}),
    "alt_gauss_C_8sigma": dict(mode="gauss", sigma=0.01, means={"C_small": 0.06, "C_large": 0.14}),
    "alt_gauss_C_8sigma_one_seed": dict(mode="gauss", sigma=0.01,
                                        means={"C_small": 0.06, "C_large": 0.14},
                                        seeds_per_base={"C_large": 1}),
}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_boot = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    which = sys.argv[4] if len(sys.argv) > 4 else "all"
    names = list(II_WORLDS) if which == "all" else [w for w in which.split(",") if w]
    lab = sys.argv[5] if len(sys.argv) > 5 else "main"
    labels = MAIN_LABELS if lab == "main" else tuple(x for x in lab.split(",") if x)
    out_dir = os.path.join(os.path.dirname(HERE), "s0", "g0-analysis")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sim_results_v2_n%d_boot%d.json" % (n, n_boot))
    res = json.load(open(out_path)) if os.path.exists(out_path) else dict(g0_ii={}, g0_i={})
    res.setdefault("runs", []).append(dict(started=time.strftime("%Y-%m-%d %H:%M:%S %z"),
                                           worlds=names, labels=list(labels),
                                           script_sha256=A._sha256(A.__file__)))
    with Pool(workers) as pool:
        if "g0i" in sys.argv[6:]:
            for name, kw in I_WORLDS.items():
                res["g0_i"][name] = rate_i(5000, kw, pool)
                print("G0-i", name, res["g0_i"][name]["pass_rate"], flush=True)
                json.dump(res, open(out_path, "w"), indent=1)
        for name in names:
            t0 = time.time()
            new = rate_ii_multi(n, n_boot, II_WORLDS[name], pool, labels=labels,
                                records=out_path.replace("sim_results", "sim_records") + "l")
            res["g0_ii"].setdefault(name, {}).update(new)
            for lab, r in new.items():
                print("G0-ii", name, lab, "pass", r["pass_rate"], "lo>0", r["lower_bound_gt0_rate"],
                      "evf>=min", r["evf_ge_min_rate"], "rho", r["median_rho"], "evf",
                      r["median_evf_G"], "dEVF", r["median_delta_evf"], "dEVF_lo>0",
                      r["delta_evf_lower_bound_gt0_rate"], "placebo",
                      {k: v for k, v in r.items() if k.startswith("placebo_")}, "G1a",
                      r.get("g1a_candidate_rate"), "G1a_point", r.get("g1a_candidate_point_rate"),
                      "%.0fs" % (time.time() - t0), flush=True)
            json.dump(res, open(out_path, "w"), indent=1)
    res["runs"][-1]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
