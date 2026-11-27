# G0 decision analysis — frozen specification (work package `g0-analysis`, S0)

Written 2026-11-27 (start 18:23 +08). Implements PLAN_v6 §6.2 (G0-i, G0-ii) and §4.5 (1).
Revision 2, 2026-11-27/28 (changelog in §9): the control set gains the dense ability control
`nll_ms`; two optional placebo readouts are reported next to G; the unit set must be the 98
registered templates. All simulation numbers that the preregistration cites are in §6.
Script: `routeprog/src/rp_g0_analyze.py`. Tests: `routeprog/tests/test_g0_analyze.py`.
Simulation driver: `routeprog/tests/sim_g0.py` (results in `routeprog/s0/g0-analysis/`).

The script takes two file paths and nothing else, is deterministic, and prints one JSON verdict.
Every constant below is hard-coded in the script; none is a command-line option.

## 1 Source definition: arXiv 2610.04978, "What Will Post-Training Fix?"

Read from `arxiv.org/html/2610.04978` on 2026-11-27 (HTTP 200). All quotations are paraphrases.

| Item | What the paper does | Where |
|---|---|---|
| Outcome | Per-problem gain in pass rate from base to post-trained model, `y_{p,j}` for run `j`, mean over runs `ȳ_p` | §2 "Sampling and outcomes"; §3 first sentence |
| Correlation coefficient | Spearman rank correlation across problems | §3; Table 2 caption; Fig. 1 caption. Pearson is reported as giving the same ceilings |
| Split-half agreement `r` | For every split of the runs into two equal halves, the Spearman correlation between the two half means across problems; averaged over splits | §3 |
| Reliability `R` | The Spearman–Brown formula extends `r` to the reliability of the mean over all runs | §3 |
| Noise ceiling | `sqrt(R)`: the largest correlation an a priori predictor can be expected to reach with `ȳ_p` | §3 |
| Explainable variance captured | A signal with correlation `ρ` (Spearman, signal vs. `ȳ_p`) captures `ρ² / R` | §3; Table 2 caption |
| Intervals | 95% bootstrap intervals over problems | §3 last sentence |
| Independent baselines | Every run's gain subtracts the same base pass-rate estimate, which couples the runs; the paper re-estimates the baseline separately for the two sides of each comparison (ceilings fall from about 0.9 to 0.80 / 0.84) | §3 "Independent baselines"; §4; Table 1 last block |

The paper states no equation numbers; the definition is the running text of §3.

### 1.1 What we implement (two RL seeds per base)

With two runs there is exactly one split, so `r = ρ_S(Δ¹, Δ²)` and Spearman–Brown gives
`R = 2r / (1 + r)`.

```
units       : (base b, template t) with b a base that has two complete RL seeds
Δ¹, Δ²      : per-unit Δ^sym at step 60 of the base's first and second RL seed (ordered by the
              rl_seed label, as strings), each de-meaned within base
s           : the signal (G, or c ∈ K), de-meaned within base
Ȳ           : (Δ¹ + Δ²)/2
r           : Spearman(Δ¹, Δ²)          pooled over all units after de-meaning
R           : 2r / (1 + r)              reliability of the two-seed mean; ceiling = sqrt(R)
ρ           : Spearman(Ȳ, s)
EVF(s)      : ρ² / R                    (paper definition, "evf")
EVF±(s)     : sign(ρ) · ρ² / R          ("evf_signed"; used for the gate on G)
EVF_prod(s) : ρ(Δ¹,s) · ρ(Δ²,s) / r     (PLAN_v6 §4.5 formula; report-only, "evf_product")
```

- `r ≤ 0` makes `R`, the ceiling and every EVF undefined (`null`); the EVF half of G0-ii then fails.
- Deviation from the plan text, to be confirmed at freeze: PLAN_v6 §4.5 writes the product form
  `ρ(Δ¹,s)ρ(Δ²,s)/ρ(Δ¹,Δ²)`. The task for this package fixes the 2610.04978 definition as
  primary, so the gate uses `ρ²/R`; the product form is printed next to it. Both estimate the
  squared correlation of the signal with the seed-shared component of the gain; they agree in
  expectation under the classical model and differ in finite samples.
- Deviation from the paper, to be confirmed at freeze: the gate uses the signed form for G, so a
  G that is *negatively* related to the gain cannot pass. For the controls the unsigned paper
  form is used, which is the form most favourable to them.
- `ΔEVF = EVF±(G) − max_{c∈K⁺} EVF(c)`, `K⁺ = {acc_sym, pass8_sym, p_der, nll_ms}` (report-only).
  `nll_ms` enters the EVF comparison as its raw value; the unsigned form makes its sign (lower
  means more able) irrelevant.
- Intervals: 95% percentile intervals from the template-cluster bootstrap of §4.3, same resamples
  for every signal (so ΔEVF is paired). Replicates in which a statistic is undefined are left out
  of its interval and counted (`n_undefined`).

### 1.2 Independent baselines in our design

`Δ^sym_t` of RL seed `s` is defined as `acc_sym(step 60, s) − acc_sym(step 0, s)`, where the
step-0 evaluation is run inside each RL run's own evaluation job, with a sampler seed that
differs between the two RL seeds and from the G0-R readout job. Consequences:

- the two seeds' gains share no baseline sampling noise (the paper's independent-baseline variant);
- the gain shares no sampling noise with G or with the controls, which are computed on the G0-R
  readout samples.

The script checks this: if the two seeds of a base have identical step-0 counts on every template,
or identical `sampler_seed` at step 0, it sets `baseline_shared: true` and adds a warning. The
verdict is still computed.

## 2 Input schema

Two CSV files with a header row (UTF-8, comma-separated). Column order is free. Extra columns are
ignored. Empty cell = missing (only where marked optional).

Base identifiers (fixed):

| `base` | checkpoint |
|---|---|
| `1e21_orig` | `delphi-1e21-3.4Bparams-46.3Btokens` |
| `1e21_seed42` | `delphi-1e21-3.4Bparams-46.3Btokens-seed42` |
| `1e21_seed62746` | `delphi-1e21-3.4Bparams-46.3Btokens-seed62746` |
| `C_small` | `delphi-3e20-1.4Bparams-35.2Btokens` |
| `C_large` | `delphi-3e20-3.4Bparams-13.9Btokens` |

### 2.1 `base_readouts.csv` — one row per (base, template); 5 × 98 = 490 rows under rp-cert-1.1

Produced by G0-R under the main protocol (T = 1.0). A template is a unit when it has at least one
instance with `k > 0`; 98 templates do under rp-cert-1.1. A template with no `k > 0` instance is
simply absent from both files; that is not an error and not `INCOMPLETE`. `n_sym` and `n_inst`
count the template's `k > 0` instances only, so they differ between templates; the script reads
them per row and assumes no fixed value.

| column | type | meaning |
|---|---|---|
| `base` | str | one of the five identifiers |
| `template` | str | GSM-Symbolic template id |
| `n_sym` | int | number of samples on the template's `k > 0` instances (8 per instance; at most 50 × 8 = 400) |
| `x_sym` | int | correct among them → `acc_sym = x_sym / n_sym` |
| `n_inst` | int | number of `k > 0` instances of the template (at most 50) |
| `x_pass8` | int | instances with at least one correct sample among its 8 → `pass8_sym` |
| `x_der` | int | instance samples with `E ∧ derived` → `p_der = x_der / n_sym` |
| `x_unsup` | int | instance samples with channel `unsup` → `p_unsup` (report-only) |
| `G` | float in [0,1], optional | mean planning-layer `g` over the `n_sym` instance samples (primary readout). Empty when the template has `k = 0`; the unit is then excluded |
| `n_orig` | int | samples of the original problem (256) |
| `x_orig` | int | correct among them → `acc_orig` |
| `G_orig` | float, optional | mean `g` over the original's samples (report-only) |
| `x_der_orig`, `x_unsup_orig` | int, optional | same channels on the original (not used by the gate) |
| `nll_ms` | float, **required**, finite | dense ability control: mean per-token negative log-likelihood (nats) of the base on the math positions of the teacher-forced reference solution (annotation expression, result digits, answer digits), averaged over the template's `k > 0` instances (50 when all have `k > 0`). Lower means more able. No sampling is involved |
| `eq_rate` | float in [0,1], optional | placebo: share of the template's `n_sym` instance samples with at least one counted certificate step (report-only) |
| `G_null` | float in [0,1], optional | placebo, a value-coincidence null (report-only): the same samples scored against 5 foreign milestone sets; definition below |

`G_null`, exactly as the preregistration defines it:

- each unit's samples are scored against the V* of 5 foreign units of the same set: for the
  instances of the template set 𝒯 the 5 foreign milestone sets come from 5 other templates; for
  GSM8K test problems they come from 5 other problems;
- the 5 are chosen by `random.Random(20261127)` per unit, and the assignment is fixed in a file
  before the first readout;
- foreign milestones that lie inside the unit's own Q ∪ X are dropped;
- a foreign set left empty by that is replaced by the next draw;
- `G_null` is the mean of the 5 resulting `g` values (per sample, then averaged over the unit's
  samples exactly as `G` is).

### 2.2 `rl_evals.csv` — one row per (base, rl_seed, step, template); 10 × 4 × 98 rows

Produced by G0-post (steps 20, 40, 60) and by each RL run's own step-0 evaluation.

| column | type | meaning |
|---|---|---|
| `base` | str | as above |
| `rl_seed` | str | RL seed label |
| `step` | int | 0, 20, 40 or 60 (other steps are ignored) |
| `template` | str | template id |
| `n_sym`, `x_sym` | int | samples on the template's `k > 0` instances and correct count at this checkpoint |
| `n_orig`, `x_orig` | int, optional | original-problem samples and correct count (report-only) |
| `sampler_seed` | str, optional | evaluation sampler seed; used only for the baseline-independence check |

`acc_sym` overall of a (base, seed, step) is computed by the script as `Σ_t x_sym / Σ_t n_sym`; it is
not read from the file, so it cannot disagree with the per-template rows.

### 2.3 Validation (any violation → `status: "ERROR"`, exit code 2, no verdict)

- unknown `base`; duplicate key; non-integer counts; `x > n`; `n ≤ 0`; `G` outside [0, 1];
- `nll_ms` missing (column or cell), not a number, `NaN` or infinite; only finiteness is checked;
- `eq_rate` or `G_null` not a number or outside [0, 1] (an absent column or an empty cell is not an
  error: see §4.5);
- a (base, rl_seed, step) whose template set differs from that of the base's other evaluations;
- more than two RL seeds for a base.

### 2.4 Completeness (violation → `status: "INCOMPLETE"`, both gates reported as not passed)

- A run is *complete* when it has steps 0, 20, 40 and 60.
- Every base needs two complete runs, except `C_large`, which may have one (budget rule of PLAN_v6 §6.2).
- Every base needs its rows in `base_readouts.csv`.
- Registered template set. For every base, the templates with a row in `base_readouts.csv`, and
  the templates that form a unit of §4.1 (row, non-empty `G`, RL evaluation), must both be exactly
  the 98 registered templates: `template_id` 0–99 of `s0/symbolic/template_tags.csv` (sha256
  `ba5a3b1c…57b1c3b8`) written as a decimal integer, without 85 and 87, which have `k = 0` on all
  50 instances. The set is a constant of the script (`TEMPLATES`). A missing registered template,
  a row of template 85 or 87 or of any other id, an empty `G` on a registered template, or a
  registered template without RL evaluation each give `INCOMPLETE`. (Revision 1 only warned and
  accepted any set of at least 20 units.)

Numbers are still computed on whatever is available and printed under the same keys.

## 3 G0-i — the phenomenon exists

```
acc_sym(b, s, step)  = Σ_t x_sym / Σ_t n_sym          (pooled over the unit templates)
reach_sym(b, s)      = max over step ∈ {20, 40, 60} of acc_sym(b, s, step)      (per-run maximum)
reach_b              = mean over the n_b complete RL seeds of b of reach_sym(b, s)
σ̂²                   = mean over bases with two seeds of d_b² / 2,   d_b = reach_sym(b, s1) − reach_sym(b, s2)
df                   = number of bases with two seeds (5, or 4 under the budget rule)
t(b, b')             = (reach_b − reach_b') / (σ̂ · sqrt(1/n_b + 1/n_b'))
p                    = two-sided tail of Student t with df degrees of freedom
pairs (m = 4)        : (C_small, C_large), (1e21_orig, 1e21_seed42),
                       (1e21_orig, 1e21_seed62746), (1e21_seed42, 1e21_seed62746)
Holm                 : sort p ascending p_(1..4); adj_(i) = max_{j ≤ i} min(1, (4 − j + 1) · p_(j))
PASS                 ⇔ min adjusted p < 0.05
```

In words, as the preregistration states it: reach_sym(b) = mean over the base's RL seeds of
[max over saves 20/40/60 of that run's acc_sym]. σ_RL is pooled from the two-seed differences of
those per-run maxima.

- `σ̂ = 0`: `p = 1` when the difference is 0, otherwise `p = 0`.
- Budget rule: with one RL seed for `C_large`, `n_{C_large} = 1`, `df = 4`; `C_large` contributes no
  `d_b`.

## 4 G0-ii — per-template increment

### 4.1 Units and variables

```
unit            : (base b, template t) with a base-readout row, a non-empty G, and at least one
                  complete RL run of b          (5 × 98 = 490 under rp-cert-1.1 when nothing is missing)
Δ^sym_t(b, s)   = x_sym/n_sym at step 60 − x_sym/n_sym at step 0, of run (b, s)
Y               = mean of Δ^sym_t(b, s) over the complete RL seeds of b
smoothed rate   : p̃ = (x + 0.5) / (n + 1)        (identical to (rate·n + 0.5)/(n + 1))
controls        : logit p̃ of acc_orig (n = n_orig), acc_sym (n = n_sym),
                  pass8_sym (n = n_inst), p_der (n = n_sym);
                  nll_ms as its raw value (linear, no logit)
CONTROLS        = (acc_orig, acc_sym, pass8_sym, p_der, nll_ms)
K⁺              = (acc_sym, pass8_sym, p_der, nll_ms)        for the EVF comparisons and ΔEVF
```

### 4.2 Partial Spearman

```
rank Y and G over all units (mid-ranks for ties)
X  = [one indicator column per base | the four control logits | nll_ms]
e_Y, e_G = residuals of rank(Y), rank(G) after least-squares projection on X (pseudo-inverse, so
           constant or collinear columns are harmless; every column is divided by its root mean
           square first, so the result does not depend on the unit of nll_ms)
ρ_partial = Pearson(e_Y, e_G);  undefined when either residual has zero variance
```

The four count controls enter as logits (linear), as PLAN_v6 §6.2 writes them; `nll_ms` enters
linearly as measured. A variant with all five controls rank-transformed is printed as
`partial_spearman_rank_controls` (report-only).

### 4.3 Template-cluster bootstrap

- 10,000 resamples; generator `numpy.random.default_rng(20261127)`; each resample draws as many
  templates as there are (98 under rp-cert-1.1) with replacement, and a drawn template brings all its units (all its
  bases); a template drawn twice contributes its units twice.
- Ranks, residuals and the correlation are recomputed inside every resample.
- 95% percentile interval: the 2.5th and 97.5th percentiles (linear interpolation).
- A resample in which `ρ_partial` is undefined counts as 0 (no evidence), and is counted in
  `n_undefined`.

### 4.4 Decision

```
G0-ii PASS ⇔ lower bound of the 95% interval of ρ_partial(Y, G | base, controls) > 0
            AND EVF±(G) ≥ 0.10          (point estimate, §1.1)
```

The partial correlation is conditional on base fixed effects and all five controls of §4.1.

Report-only, same statistics for every `c ∈ K⁺`: `ρ_partial(Y, c | base, the other four controls)`
with its interval, `EVF(c)`, `EVF_prod(c)`; `ΔEVF` with its interval; the same block for `G_orig`
in place of `G` when `G_orig` is present; `r`, `R`, the ceiling, and their intervals.

### 4.5 Placebo readouts (report-only; they never enter a gate)

For each of `eq_rate` and `G_null` that is present in `base_readouts.csv`:

```
units                : the units of §4.1 whose placebo cell is non-empty
ρ_partial(placebo)   : §4.2 with the placebo in the place of G; same X (base indicators and the
                       five controls), same 10,000 resamples as the gate statistic
ρ_partial(G)         : the gate statistic; recomputed on the placebo's units when some of its
                       cells are empty ("partial_spearman_G_same_units")
difference           : ρ_partial(G) − ρ_partial(placebo); its interval is the 95% percentile
                       interval of the per-resample differences (paired)
```

Maximum difference (the quantity planned for G1-a; report-only here):

```
units                : units whose cells are non-empty for every reported placebo
D_max                : ρ_partial(G) − max(ρ_partial(eq_rate), ρ_partial(G_null))
interval             : 95% percentile interval of the per-resample D_max, the maximum taken inside
                       each resample; same resamples, same controls
lower_bound_gt_0     : lower bound of that interval > 0
```

It is printed as `report_only.placebo_max_diff` (`null` when no placebo is reported; with one
placebo it equals that placebo's difference).

- A column that is absent, or whose cells are all empty, produces no report (the key is absent
  from `report_only.placebo`); this is not an error and not `INCOMPLETE`. A placebo with fewer than
  20 units is not reported and adds a warning.
- Undefined resamples count as 0 on either side, as in §4.3; `n_undefined` of the difference
  counts resamples in which either side is undefined.
- Nothing in `g0_pass`, `g0_i`, `g0_ii.pass`, `g0_ii.criteria`, `g0_ii.partial_spearman` or
  `g0_ii.evf` depends on the placebo columns (test `test_placebo_absent_and_never_gated`).
- Reading: `eq_rate` asks whether "writes any counted equation" forecasts the gain as well as
  "lands on the reference milestones" does; `G_null` asks whether hitting milestone values by
  coincidence does. A G whose partial correlation is not separated from a placebo's has not shown
  route content, whatever the gate says.

## 5 Output

One JSON object on stdout (and nothing else); exit code 0 for `OK` and `INCOMPLETE`, 2 for `ERROR`.

```
{ "status": "OK" | "INCOMPLETE" | "ERROR",
  "g0_pass": bool,                      # g0_i.pass AND g0_ii.pass AND status == "OK"
  "g0_i":  { "pass", "min_p_holm", "sigma_rl", "df", "reach": {base: {...}}, "pairs": [...] },
  "g0_ii": { "pass", "n_units", "partial_spearman": {"value","lo","hi","n_undefined"},
             "evf": { "r12", "reliability", "ceiling", "G", "acc_sym", "pass8_sym", "p_der",
                      "nll_ms", "delta_evf", "best_control", ... },
             "report_only": { "placebo": { "eq_rate"?: {"n_units", "partial_spearman",
                                  "partial_spearman_G_same_units", "diff_G_minus_placebo"},
                                           "G_null"?: {...} },
                              "placebo_max_diff": null | {"value","lo","hi","n_undefined",
                                  "n_units","placebos","max_placebo","lower_bound_gt_0"},
                              "partial_spearman_controls": {c: ... for c in K⁺}, ... } },
  "warnings": [...], "constants": {..., "controls", "K", "linear_controls", "placebos"},
  "inputs": {"base_sha256", "rl_sha256"}, "script_sha256": "..." }
```

## 6 Behaviour on synthetic data (Mac, `/usr/bin/python3` 3.9, numpy 2.0.2, scipy 1.13.1)

Generator: `tests/sim_g0.py::make_dataset` (sample level: 5 bases × 100 templates × 50 instances ×
8 samples, independent step-0 baselines per RL seed, gains on the logit scale with a template
component shared by bases and seeds). `lam` is the correlation between the route latent and the
latent ability; `delta` the planted effect of the ability-orthogonal route latent on the logit
gain; `kappa` the effect of the latent ability on the logit gain. The simulations were run before
the unit set was fixed at 98 templates; they use 100 synthetic templates and 400 samples per unit.

Revision 2 adds, from a second generator (the revision-1 columns are bit-identical per seed):

- `nll_ms = 1.2 − 0.3·level_b − 0.25·(rel·z + sqrt(1 − rel²)·w)`: a continuous measure of the latent
  ability `z` whose correlation with `z` across (base, template) units within a base is `−rel`
  (its "reliability"; 0.8 unless stated), plus a wording component `w` (half shared by the bases of a
  template) that is independent of the gain and of the route latent.
- `eq_rate`: a noisy function of the latent ability plus an equation-writing propensity that is not
  route-specific. A latent `q = lam_eq·z + sqrt(1 − lam_eq²)·(propensity)` with `lam_eq = lam` (the
  placebo is as good a thermometer of ability as G) and a propensity independent of the route
  latent and of the gain; a correct sample has a counted step with probability 0.98, a wrong one
  with probability `sigmoid(q)`.
- `G_null`: a value-coincidence readout, binomial with probability `sigmoid(−3 + 0.5·q + 0.3·noise)`
  per milestone (mean about 0.055).
- Floor realism: `mu = −5.0`, `der_logit = −0.7`, which gives acc_sym 0.015, p_der 0.005 and about 2
  derived-correct samples per unit among 400 (Table F), the measured 1e21 floor. The revision-1
  floor is `mu = −3.0` (acc_sym 0.085).

Each dataset is analysed with the revision-1 control set ("4 controls"; K has 3) and with the
frozen set (K⁺) at nll_ms reliability 0.8 and 0.5, on the same data and resamples. Files in
`s0/g0-analysis/`: `sim_results_v2_n500_boot2000.json` (floor realism), `sim_results_v2_n200_boot2000.json`
(revision-1 floor, sensitivity and extra reliabilities), `sim_results_v2_n1000_boot2000.json` (one
world, run before a session restart killed the 1,000-dataset job), `sim_records_v2_*.jsonl`
(per-dataset outcomes), `sim_results_v2_thermometers.json`, `sim_g0_v2.log`, `pytest_full_v2.log`.
Planned at 1,000 datasets; run at 500 (floor realism) and 200 (the rest) for runtime. With 500
datasets a rate near 0.5 has a standard error of 0.022, a rate near 0.01 of 0.005.

### 6.1 G0-i (5,000 datasets per world; revision 1, not rerun: the G0-i code is unchanged)

| world | pass rate |
|---|---|
| null, Gaussian RL-seed noise, df = 5 | 0.038 |
| null, Gaussian, one RL seed for C_large, df = 4 | 0.036 |
| null, binomial evaluation noise + max over three checkpoints | 0.049 |
| pair C differs by 3 σ_RL (single-run sd) | 0.358 |
| pair C differs by 5 σ_RL | 0.810 |
| pair C differs by 8 σ_RL | 0.997 |
| pair C differs by 8 σ_RL, one RL seed for C_large | 0.910 |

With 5 degrees of freedom and Holm over 4 pairs, the gate needs a pair difference of about
5 single-run standard deviations for 80% power.

### 6.2 Definitions used in §6.3

```
G0-ii pass        : §4.4 (lower bound of ρ_partial(Y, G | base, controls) > 0 AND EVF±(G) ≥ 0.10)
D_max             : ρ_partial(G) − max(ρ_partial(eq_rate), ρ_partial(G_null))          (§4.5)
G1-a candidate    : [lower bound of ρ_partial(G) > 0] AND [lower bound of D_max > 0]
                    AND [EVF±(G) ≥ 0.10]
"point estimate"  : the middle term replaced by [D_max > 0]
ΔEVF              : EVF±(G) − max over K (3 controls) or K⁺ (4 controls) of EVF(c)      (§1.1)
```

### 6.3 G0-ii, placebo difference, G1-a candidate and ΔEVF under K⁺ (the tables the preregistration cites)

**Table A — G0-ii pass rate, floor realism** (500 datasets per world, 2,000 resamples).

| world | G0-ii pass: 4 controls | K⁺, nll_ms reliability 0.8 | K⁺, reliability 0.5 | lower bound > 0 alone: 4 controls / 0.8 / 0.5 | EVF±(G) ≥ 0.10 | median ρ_partial: 4 controls / 0.8 / 0.5 |
|---|---|---|---|---|---|---|
| strict null (`lam = 0`) | 0.000 | 0.000 | 0.000 | 0.032 / 0.032 / 0.032 | 0.000 | −0.000 / −0.001 / −0.001 |
| proxy, base (`lam = 0.5`) | 0.298 | 0.202 | 0.276 | 0.352 / 0.224 / 0.324 | 0.552 | 0.075 / 0.054 / 0.068 |
| proxy, shared step-0 baseline | 0.410 | 0.310 | 0.390 | 0.706 / 0.466 / 0.664 | 0.438 | 0.114 / 0.086 / 0.105 |
| proxy, ability-driven gain (`kappa = 0.5`) | 0.720 | 0.514 | 0.682 | 0.720 / 0.514 / 0.682 | 0.988 | 0.122 / 0.092 / 0.112 |
| proxy, no shared gain component (`tau = 0`) | 0.894 | 0.672 | 0.852 | 0.894 / 0.672 / 0.852 | 1.000 | 0.147 / 0.116 / 0.140 |
| planted `delta = 0.15` | 0.004 | 0.004 | 0.004 | 0.940 / 0.946 / 0.946 | 0.004 | 0.159 / 0.159 / 0.158 |
| planted `delta = 0.3` | 0.642 | 0.642 | 0.642 | 1.000 / 1.000 / 1.000 | 0.642 | 0.304 / 0.306 / 0.306 |
| planted `delta = 0.5` | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | 1.000 | 0.461 / 0.463 / 0.461 |

The base proxy world was also run at 1,000 datasets before the session restart: pass 0.313 / 0.213 / 0.290 (4 controls / 0.8 / 0.5), D_max lower bound > 0 in 0.012 / 0.017.

**Table B — placebo difference and the G1-a candidate, floor realism** (same runs; all under K⁺).

| world | D_max lower bound > 0: reliability 0.8 / 0.5 | G1-a candidate: 0.8 / 0.5 | G1-a without the EVF term: 0.8 / 0.5 | G1-a with D_max point estimate > 0: 0.8 / 0.5 | median D_max (0.8) | placebo's own lower bound > 0 (0.8): eq_rate / G_null |
|---|---|---|---|---|---|---|
| strict null (`lam = 0`) | 0.004 / 0.002 | 0.000 / 0.000 | 0.002 / 0.000 | 0.000 / 0.000 | −0.011 | 0.030 / 0.030 |
| proxy, base (`lam = 0.5`) | 0.012 / 0.014 | 0.010 / 0.012 | 0.012 / 0.014 | 0.168 / 0.220 | −0.004 | 0.216 / 0.146 |
| proxy, shared step-0 baseline | 0.012 / 0.012 | 0.010 / 0.010 | 0.012 / 0.012 | 0.242 / 0.266 | −0.002 | 0.464 / 0.306 |
| proxy, ability-driven gain (`kappa = 0.5`) | 0.018 / 0.018 | 0.018 / 0.018 | 0.018 / 0.018 | 0.376 / 0.456 | 0.002 | 0.488 / 0.328 |
| proxy, no shared gain component (`tau = 0`) | 0.012 / 0.016 | 0.012 / 0.016 | 0.012 / 0.016 | 0.458 / 0.506 | 0.001 | 0.626 / 0.420 |
| planted `delta = 0.15` | 0.634 / 0.620 | 0.004 / 0.004 | 0.630 / 0.618 | 0.004 / 0.004 | 0.146 | 0.032 / 0.030 |
| planted `delta = 0.3` | 0.998 / 0.998 | 0.642 / 0.642 | 0.998 / 0.998 | 0.642 / 0.642 | 0.290 | 0.034 / 0.022 |
| planted `delta = 0.5` | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.452 | 0.032 / 0.026 |

**Table C — ΔEVF, floor realism** (same runs).

| world | median ΔEVF: K (3 controls) | K⁺, reliability 0.8 | K⁺, reliability 0.5 | share of datasets with ΔEVF > 0 (0.8) | ΔEVF lower bound > 0: K / 0.8 / 0.5 | median EVF±(G) | largest-EVF control (0.8), datasets |
|---|---|---|---|---|---|---|---|
| strict null (`lam = 0`) | −0.280 | −0.281 | −0.280 | 0.000 | 0.000 / 0.000 / 0.000 | 0.002 | acc_sym 289, pass8_sym 162, nll_ms 49 |
| proxy, base (`lam = 0.5`) | −0.182 | −0.184 | −0.182 | 0.000 | 0.000 / 0.000 / 0.000 | 0.104 | acc_sym 301, pass8_sym 153, nll_ms 46 |
| proxy, shared step-0 baseline | −0.075 | −0.119 | −0.076 | 0.004 | 0.002 / 0.000 / 0.002 | 0.094 | nll_ms 407, acc_sym 63, pass8_sym 30 |
| proxy, ability-driven gain (`kappa = 0.5`) | −0.340 | −0.340 | −0.340 | 0.000 | 0.000 / 0.000 / 0.000 | 0.184 | acc_sym 407, pass8_sym 84, nll_ms 9 |
| proxy, no shared gain component (`tau = 0`) | −0.514 | −0.514 | −0.514 | 0.000 | 0.000 / 0.000 / 0.000 | 0.280 | acc_sym 392, pass8_sym 105, nll_ms 3 |
| planted `delta = 0.15` | −0.235 | −0.237 | −0.235 | 0.000 | 0.000 / 0.000 / 0.000 | 0.040 | acc_sym 286, pass8_sym 161, nll_ms 53 |
| planted `delta = 0.3` | −0.136 | −0.138 | −0.136 | 0.020 | 0.000 / 0.000 / 0.000 | 0.112 | acc_sym 281, pass8_sym 164, nll_ms 55 |
| planted `delta = 0.5` | 0.031 | 0.030 | 0.031 | 0.654 | 0.056 / 0.044 / 0.056 | 0.232 | acc_sym 270, pass8_sym 167, nll_ms 62, p_der 1 |

**Table D — the same three tables at the revision-1 floor** (`mu = −3.0`, acc_sym near 0.085; 200 datasets per world, 2,000 resamples; the "4 controls" column reproduces the revision-1 numbers exactly).

| world | G0-ii pass: 4 controls | K⁺, nll_ms reliability 0.8 | K⁺, reliability 0.5 | lower bound > 0 alone: 4 controls / 0.8 / 0.5 | EVF±(G) ≥ 0.10 | median ρ_partial: 4 controls / 0.8 / 0.5 |
|---|---|---|---|---|---|---|
| strict null (`lam = 0`) | 0.005 | 0.000 | 0.005 | 0.060 / 0.055 / 0.060 | 0.005 | −0.002 / −0.004 / −0.003 |
| proxy, base (`lam = 0.5`) | 0.060 | 0.045 | 0.055 | 0.065 / 0.050 / 0.060 | 0.740 | 0.028 / 0.026 / 0.027 |
| proxy, shared step-0 baseline | 0.155 | 0.150 | 0.145 | 0.165 / 0.160 / 0.155 | 0.720 | 0.045 / 0.043 / 0.045 |
| proxy, ability-driven gain (`kappa = 0.5`) | 0.265 | 0.220 | 0.255 | 0.265 / 0.220 / 0.255 | 1.000 | 0.067 / 0.064 / 0.068 |
| proxy, no shared gain component (`tau = 0`) | 0.485 | 0.430 | 0.470 | 0.485 / 0.430 / 0.470 | 1.000 | 0.093 / 0.087 / 0.093 |
| planted `delta = 0.15` | 0.520 | 0.520 | 0.520 | 0.990 / 0.990 / 0.990 | 0.520 | 0.168 / 0.171 / 0.171 |
| planted `delta = 0.3` | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | 1.000 | 0.318 / 0.318 / 0.319 |
| planted `delta = 0.5` | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | 1.000 | 0.477 / 0.478 / 0.478 |

| world | D_max lower bound > 0: reliability 0.8 / 0.5 | G1-a candidate: 0.8 / 0.5 | G1-a without the EVF term: 0.8 / 0.5 | G1-a with D_max point estimate > 0: 0.8 / 0.5 | median D_max (0.8) | placebo's own lower bound > 0 (0.8): eq_rate / G_null |
|---|---|---|---|---|---|---|
| strict null (`lam = 0`) | 0.015 / 0.015 | 0.000 / 0.000 | 0.005 / 0.005 | 0.000 / 0.005 | −0.016 | 0.020 / 0.030 |
| proxy, base (`lam = 0.5`) | 0.015 / 0.015 | 0.010 / 0.010 | 0.015 / 0.015 | 0.045 / 0.055 | −0.001 | 0.060 / 0.070 |
| proxy, shared step-0 baseline | 0.035 / 0.040 | 0.025 / 0.030 | 0.025 / 0.030 | 0.140 / 0.135 | −0.002 | 0.110 / 0.060 |
| proxy, ability-driven gain (`kappa = 0.5`) | 0.020 / 0.020 | 0.015 / 0.015 | 0.015 / 0.015 | 0.205 / 0.225 | 0.017 | 0.175 / 0.095 |
| proxy, no shared gain component (`tau = 0`) | 0.025 / 0.025 | 0.020 / 0.025 | 0.020 / 0.025 | 0.360 / 0.395 | 0.017 | 0.310 / 0.145 |
| planted `delta = 0.15` | 0.740 / 0.745 | 0.425 / 0.425 | 0.740 / 0.745 | 0.520 / 0.520 | 0.155 | 0.025 / 0.040 |
| planted `delta = 0.3` | 0.995 / 0.995 | 0.995 / 0.995 | 0.995 / 0.995 | 1.000 / 1.000 | 0.306 | 0.025 / 0.040 |
| planted `delta = 0.5` | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.468 | 0.035 / 0.030 |

| world | median ΔEVF: K (3 controls) | K⁺, reliability 0.8 | K⁺, reliability 0.5 | share of datasets with ΔEVF > 0 (0.8) | ΔEVF lower bound > 0: K / 0.8 / 0.5 | median EVF±(G) | largest-EVF control (0.8), datasets |
|---|---|---|---|---|---|---|---|
| strict null (`lam = 0`) | −0.235 | −0.235 | −0.235 | 0.000 | 0.000 / 0.000 / 0.000 | 0.032 | acc_sym 132, pass8_sym 58, p_der 5, nll_ms 5 |
| proxy, base (`lam = 0.5`) | −0.137 | −0.137 | −0.137 | 0.005 | 0.000 / 0.000 / 0.000 | 0.128 | acc_sym 126, pass8_sym 68, nll_ms 3, p_der 3 |
| proxy, shared step-0 baseline | −0.113 | −0.115 | −0.113 | 0.005 | 0.000 / 0.000 / 0.000 | 0.123 | acc_sym 118, pass8_sym 65, nll_ms 12, p_der 5 |
| proxy, ability-driven gain (`kappa = 0.5`) | −0.296 | −0.296 | −0.296 | 0.000 | 0.000 / 0.000 / 0.000 | 0.285 | acc_sym 159, pass8_sym 41 |
| proxy, no shared gain component (`tau = 0`) | −0.497 | −0.497 | −0.497 | 0.000 | 0.000 / 0.000 / 0.000 | 0.463 | acc_sym 179, pass8_sym 21 |
| planted `delta = 0.15` | −0.153 | −0.153 | −0.153 | 0.005 | 0.000 / 0.000 / 0.000 | 0.102 | acc_sym 123, pass8_sym 65, p_der 6, nll_ms 6 |
| planted `delta = 0.3` | −0.036 | −0.036 | −0.036 | 0.300 | 0.000 / 0.000 / 0.000 | 0.195 | acc_sym 117, pass8_sym 69, p_der 8, nll_ms 6 |
| planted `delta = 0.5` | 0.144 | 0.144 | 0.144 | 0.995 | 0.670 / 0.655 / 0.665 | 0.321 | acc_sym 108, pass8_sym 75, p_der 9, nll_ms 8 |

**Table E — dependence on the reliability of nll_ms** (G0-ii pass rate; 200 datasets per world, 2,000 resamples, except where marked †).

| world | 4 controls | 0.5 | 0.8 | 0.95 | 1.0 |
|---|---|---|---|---|---|
| revision-1 floor, proxy base | 0.060 | 0.055 | 0.045 | 0.030 | 0.020 |
| revision-1 floor, ability-driven gain | 0.265 | 0.255 | 0.220 | 0.145 | 0.055 |
| revision-1 floor, no shared gain | 0.485 | 0.470 | 0.430 | 0.320 | 0.080 |
| floor realism, proxy base † | 0.298 | 0.276 | 0.202 | 0.080 | 0.025 |
| floor realism, ability-driven gain † | 0.720 | 0.682 | 0.514 | 0.205 | 0.045 |
| floor realism, no shared gain † | 0.894 | 0.852 | 0.672 | 0.285 | 0.055 |
| floor realism, planted `delta = 0.3` † | 0.642 | 0.642 | 0.642 | 0.620 | 0.620 |

† columns "4 controls", 0.5 and 0.8 are the 500-dataset values of Table A; 0.95 and 1.0 are from the first 200 of those datasets.

**Table F — what the controls know about the latent ability** (medians over 200 datasets; `sim_results_v2_thermometers.json`).

| quantity | revision-1 floor | floor realism |
|---|---|---|
| mean acc_sym | 0.0853 | 0.0148 |
| mean p_der | 0.0523 | 0.0051 |
| derived-correct samples per unit | 20.92 | 2.04 |
| share of units with x_sym = 0 | 0.004 | 0.130 |
| correlation with latent ability: logit acc_sym | 0.963 | 0.862 |
| … logit pass8_sym | 0.955 | 0.860 |
| … logit p_der | 0.907 | 0.700 |
| … G (proxy world) | 0.669 | 0.520 |
| … eq_rate (proxy world) | 0.600 | 0.516 |
| latent-ability variance the four count controls leave unexplained | 0.064 | 0.213 |
| … plus nll_ms at reliability 0.5 | 0.063 | 0.198 |
| … at 0.8 | 0.057 | 0.152 |
| … at 0.95 | 0.040 | 0.072 |
| partial correlation of G with latent ability given the four count controls | 0.171 | 0.264 |
| … plus nll_ms at 0.8 | 0.166 | 0.227 |
| … at 0.95 | 0.140 | 0.160 |

**Table G — sensitivity of the placebo difference to the placebo's ability loading** (floor realism, K⁺ at reliability 0.8, 200 datasets, 2,000 resamples; G loads on the latent ability with `lam = 0.5`).

| world | placebo loading `lam_eq` | G0-ii pass | D_max lower bound > 0 | G1-a candidate |
|---|---|---|---|---|
| proxy base (500 datasets) | 0.5 | 0.202 | 0.012 | 0.010 |
| proxy base | 0.25 | 0.230 | 0.050 | 0.040 |
| proxy base | 0 | 0.230 | 0.090 | 0.070 |
| proxy, no shared gain (500 datasets) | 0.5 | 0.672 | 0.012 | 0.012 |
| proxy, no shared gain | 0.25 | 0.685 | 0.140 | 0.140 |

### 6.4 Reading

- **nll_ms does not close the proxy worlds.** At floor realism the gate passes in 30% to 89% of
  proxy datasets with four controls, and in 20% to 67% with nll_ms at reliability 0.8; at
  reliability 0.5 the control does almost nothing (Table A). The reason is in Table F: the four
  count controls leave about a fifth of the latent-ability variance unexplained at the realistic
  floor, and an nll_ms that correlates 0.8 with ability removes little more than a quarter of that
  remainder. Only a reliability of 0.95 or more brings the false-pass rate down substantially, and
  only a perfect measure brings it to between 2% and 6% (Table E). The false-pass rates at floor
  realism are higher than at the revision-1 floor because the counts are noisier there.
- **The strict null is safe** (pass rate 0.000 at floor realism), and nll_ms costs no power under a
  planted effect (Table A, planted rows).
- **The placebo difference separates proxy from planted.** The lower bound of D_max is above 0 in
  1% to 2% of proxy datasets and in 99.8% and 100% of datasets with planted `delta` 0.3 and 0.5, at
  either reliability (Table B). It does so without help from nll_ms.
- **The G1-a candidate** passes in 1% to 2% of proxy datasets, never under the strict null, and in
  64% and 100% of datasets at planted `delta` 0.3 and 0.5. At `delta = 0.3` its power is the power
  of the EVF term alone (EVF±(G) ≥ 0.10 holds in 64%); without the EVF term the candidate passes
  in 99.8%. At `delta = 0.15` the EVF term removes almost all power (0.4%; 63% without it).
  Replacing the lower bound of D_max by its point estimate does not raise power at any planted
  effect and lets 17% to 51% of proxy datasets through.
- **Limit of the placebo difference** (Table G). It works here because the simulated placebos are
  as strongly tied to the latent ability as G is. With a placebo half as strongly tied, 5% to 14%
  of proxy datasets pass the D_max criterion; with a placebo not tied to ability at all, 9%.
  Whether eq_rate tracks ability as closely as G does is an empirical property of the readouts and
  can be checked on the base readouts before any RL result exists.
- **ΔEVF.** Its median is negative at planted `delta = 0.3` (−0.036 at the revision-1 floor, −0.138
  at floor realism) and positive at 0.5 (+0.144 and +0.030); its interval lower bound exceeds 0 in
  0% of datasets at 0.3 and in about 66% (revision-1 floor) or 4% (floor realism) at 0.5 (Tables C, D).
  Adding nll_ms to K changes these medians by at most 0.002 at reliability 0.8, except under a
  shared step-0 baseline. A criterion "ΔEVF lower bound > 0" would reject a real partial effect of
  0.3 at either floor; the simulation supports replacing it.
- A shared step-0 baseline raises the proxy false-pass rate of the interval criterion (Table A,
  "lower bound > 0 alone": 0.47 against 0.22 at reliability 0.8) and makes nll_ms the largest-EVF
  control.

### 6.5 Revision-1 table (four controls, `mu = −3.0`, 200 datasets, 2,000 resamples; kept for the worlds not rerun)

| world | gate pass | lower bound > 0 | EVF±(G) ≥ 0.10 | median ρ_partial | median EVF±(G) |
|---|---|---|---|---|---|
| exact null (`lam = 0`) | 0.005 | 0.060 | 0.005 | −0.002 | 0.032 |
| exact null, 1,000 datasets | 0.002 | 0.027 | 0.009 | −0.001 | — |
| exact null, latent ability drives the gain (`kappa = 0.5`) | 0.055 | 0.065 | 0.250 | 0.020 | 0.081 |
| same, 1,000 datasets | 0.041 | 0.064 | 0.262 | 0.020 | — |
| exact null, no shared gain component (`tau = 0`) | 0.045 | 0.045 | 0.780 | 0.021 | 0.123 |
| exact null, one RL seed for C_large | 0.005 | 0.055 | 0.005 | −0.004 | 0.032 |
| exact null, shared step-0 baseline | 0.000 | 0.030 | 0.000 | −0.003 | 0.029 |
| proxy (`lam = 0.5`, no route effect) | 0.060 | 0.065 | 0.740 | 0.028 | 0.128 |
| same, 1,000 datasets | 0.090 | 0.092 | 0.786 | 0.029 | — |
| proxy, shared step-0 baseline | 0.155 | 0.165 | 0.720 | 0.045 | 0.123 |
| proxy, latent ability drives the gain | 0.265 | 0.265 | 1.000 | 0.067 | 0.285 |
| proxy, no shared gain component | 0.485 | 0.485 | 1.000 | 0.093 | 0.463 |
| planted `delta = 0.15` | 0.520 | 0.990 | 0.520 | 0.168 | 0.102 |
| planted `delta = 0.3` | 1.000 | 1.000 | 1.000 | 0.318 | 0.195 |
| planted `delta = 0.5` | 1.000 | 1.000 | 1.000 | 0.477 | 0.321 |
| planted `delta = 0.3`, one RL seed for C_large | 0.995 | 1.000 | 0.995 | 0.315 | 0.196 |
| planted `delta = −0.5` | 0.000 | 0.000 | 0.000 | −0.481 | −0.072 |


The rows for the strict null, the four proxy worlds and planted `delta` 0.15, 0.3, 0.5 are
reproduced exactly by the "4 controls" column of Table D. The other rows were not rerun under K⁺.

## 7 Decisions the preregistration has to freeze

1. EVF form: gate on `ρ²/R` with `R = 2r/(1+r)` (2610.04978 §3), signed for G; PLAN_v6 §4.5's product
   form printed as report-only. The two differ by about 0.01 on synthetic data.
2. Δ^sym of an RL seed subtracts that run's own step-0 evaluation; step-0 sampler seeds differ
   between the two RL seeds of a base and from G0-R. G0-post has to evaluate step 0 once per RL
   run (10 extra evaluations of the template set).
3. G, p_der, p_unsup of a template are computed on the n_sym samples of the template's k > 0
   instances; `G_orig` on the 256 original samples is report-only.
4. The four count controls enter the partial correlation as smoothed logits (linear) and `nll_ms`
   linearly as measured; Y and G as pooled mid-ranks; base fixed effects as indicator columns.
   CONTROLS = (acc_orig, acc_sym, pass8_sym, p_der, nll_ms); K⁺ = (acc_sym, pass8_sym, p_der, nll_ms).
5. Bootstrap: 10,000 template-cluster resamples, `default_rng(20261127)`, percentile interval,
   undefined resamples counted as 0 for the partial correlation.
6. What a G0-ii pass is allowed to claim. Three guards against "G is only a second thermometer of
   ability" were considered in revision 1; their state now:
   (a) placebo readouts run through the same statistic: implemented as report-only (`eq_rate`,
   `G_null`, their paired differences and D_max, §4.5); they do not enter the G0 gate, and the
   preregistration uses D_max in G1-a;
   (b) a dense control that involves no sampling: implemented as the required control `nll_ms`
   (in CONTROLS and K⁺). In simulation it lowers the proxy false-pass rate only modestly unless
   its correlation with latent ability is 0.95 or more (§6.3, Tables A, E, F);
   (c) split-sample controls used as instruments, or a larger G0-R sample: not implemented.
   A G0-ii pass therefore still supports "G carries information beyond the controls as measured",
   not "beyond the model's latent accuracy"; the placebo difference is the evidence on the latter.
7. Unit set: templates with at least one `k > 0` instance (98 under rp-cert-1.1, 490 units);
   `n_sym` and `n_inst` count `k > 0` instances only. A template without one is absent from the
   files; an empty `G` on a registered template makes the verdict `INCOMPLETE` (§2.4). The set is fixed by the
   certificate before any RL evaluation exists.
8. Completeness rule of §2.4: only `C_large` may have one RL seed; anything else is `INCOMPLETE`
   and counts as not passed.
9. G0-i `df` is the number of bases with two RL seeds (5, or 4 under the budget rule); Holm over
   exactly 4 pairs.

10. Placebo readouts are report-only in G0 and are computed under the same controls and resamples
    as G (§4.5); `G_null` is defined in §2.1.
11. The template set is the constant `TEMPLATES` of the script (98 ids); any other unit set is
    `INCOMPLETE` (§2.4).

Note on `sim_results_run1_boot10000.json`: it was written before the worlds were renamed. Its
`null_pure`, `null_pure_no_reliability` and `null_confounded_ability_pos` are the proxy worlds
`proxy_lam0.5`, `proxy_lam0.5_no_shared_gain` and `proxy_lam0.5_ability_drives_gain` of §6.3
(gate pass 0.055, 0.495, 0.260 at 10,000 resamples against 0.060, 0.485, 0.265 at 2,000).

## 8 What PREREG §6 has to carry over from this specification

- Control set of G0-ii: base fixed effects, logit acc_orig, logit acc_sym, logit pass8_sym,
  logit p_der (smoothed, §4.1) and nll_ms (linear). K⁺ = {acc_sym, pass8_sym, p_der, nll_ms}.
- G0-ii decision (§4.4) is unchanged in form: lower bound of the 95% template-cluster bootstrap
  interval of ρ_partial > 0 AND EVF±(G) ≥ 0.10. No placebo enters G0.
- Report-only in G0: ρ_partial of eq_rate and of G_null, their paired differences from G, and
  D_max with its interval (§4.5); ΔEVF over K⁺ with its interval.
- Input contract: `nll_ms` is a required column of `base_readouts.csv`; a missing or non-finite
  value is an input error (exit code 2). `eq_rate` and `G_null` are optional.
- Unit set: the 98 registered templates, 490 units; `n_sym`, `n_inst` count k > 0 instances;
  anything else is `INCOMPLETE` (§2.4).
- G0-i wording (§3): reach_sym(b) = mean over the base's RL seeds of [max over saves 20/40/60 of
  that run's acc_sym]; σ_RL is pooled from the two-seed differences of those per-run maxima.
- Simulation evidence: §6.3 only (Tables A–G).

## 9 Changelog

- 2026-11-27 18:23–19:14 +08, revision 1: first version (four controls; script sha256 `488ff44e…6257236`,
  35 tests).
- 2026-11-27 20:14 +08 – 2026-11-28 01:54 +08, revision 2:
  - `nll_ms` added as a required, finite, linear control; CONTROLS has five members, K⁺ four;
  - the columns of the regression are scaled to unit root mean square before the pseudo-inverse,
    so the result does not depend on the unit of `nll_ms` (with the revision-1 control set the
    output differs from revision 1 by at most 2e-16);
  - optional placebo columns `eq_rate`, `G_null`: partial correlations, paired differences and
    D_max, report-only (§4.5); `G_null` defined as in the preregistration (§2.1);
  - the unit set must be the 98 registered templates, otherwise `INCOMPLETE` (§2.4); 98 templates,
    490 units, k > 0 instance counts and the reach wording aligned with the preregistration;
  - JSON: fields added (`evf.nll_ms`, `report_only.placebo`, `report_only.placebo_max_diff`,
    `constants.linear_controls`, `constants.placebos`, `constants.n_templates_required`,
    `constants.templates_excluded`); none renamed;
  - simulations rerun with `nll_ms`, the placebos and floor-realistic worlds (§6).

Script sha256 of revision 2: `a5a6a49af51490f33fcf578241f2088bb8e55a6dc042feb49d07723a9978ffa6` (the simulations of §6.3 ran on revision-2 builds with
identical gate code; the template-set rule was added after the floor-realism block and is switched
off for synthetic template ids). Tests: 57 passed (`s0/g0-analysis/pytest_full_v2.log`).
The hashes that bind at freeze are those of `prereg/FREEZE_SHA256SUMS`.
