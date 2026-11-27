# precheck-6279 findings (RouteProgress S0)

Started 2026-11-27 19:54 +0800 (`date`). Written incrementally. Certificate module: `routeprog/src/rp_cert.py`,
rp-cert-1.1, sha256 78644a7f…0b9f1d, unchanged by this package.

## 1 What the HF dataset contains

Dataset `penfever/delphi-rl-scaling-laws-6279-evals`: one tarball
`delphi-rl-scaling-laws-6279_evals_2026-06-20.tar.gz` (231,345,997 bytes; sha256 = lfs.oid
df59148d…a65d401, verified), last modified 2026-06-20. Extracted to `data/rl-scaling-laws-6279/` (2.1 GB,
5,857 entries, no symlinks). Listing: `meta/tar_listing.txt`.

| directory | models | tasks | what is stored |
|---|---|---|---|
| `pass_at_k_sft_evals/gsm8k` | 9 Delphi **base** (3e18, 9e18, 2e19, 3e19, 9e19, 2e20, 3e20, 1e21, 1e22) and 8 **midtrain p33m67** (3e18…1e21; the 1e22 midtrain cell has only `meta.env`); plus Qwen3 references | GSM8K test, 1,319 problems | `passatk_results.json` (pass@1/8/32/128, strict and flex) and `samples.jsonl` = per problem `gold`, `n`, strict count `c`, flex count `c_flex`, and the 128 **strict-extracted answers** |
| `pass_at_k_sft_evals/{MATH500,AIME24}` | same 9 base, 9 midtrain p33m67 | MATH-500, AIME24 | same format, boxed grader |
| `base_sft_evals` | 17 base→SFT models (9 tiers × {magpie, wc386k}; 1e22 magpie missing from the archive) | MATH-500, AIME24 (10 seeds), GSM8K | lm-eval `results_*.json` (aggregates); response texts only for MATH-500/AIME24 (`.resume/**/manifest.jsonl`) |
| `main_sft_evals` | 54 midtrain→SFT models (9 tiers × 3 mixes × 2 SFT recipes) | same | same |
| `coldstart_grid_evals` | 19 SFT recipe-screen cells on 9e19 p33m67 | same | aggregates |
| `main_rl_evals` | 6 RL cells, all on **1e22 midtrain→SFT(wc386k)** starts (D1 rlvr_math, D2 ifeval, D3 dapo_math, D4 math500) | MATH-500, AIME24, GSM8K, IFEval | aggregates; MATH-500/AIME24 texts |
| `nlp_evals`, `baseline_evals` | Delphi-1e22 SFT and Qwen3/Llama/Gemma references | classic NLP | aggregates |

**There is no GSM8K response text anywhere in the archive.** For base and midtrain checkpoints the GSM8K
`samples.jsonl` keeps only the strict-match extraction (`#### n`), which is `[invalid]` for essentially every
sample, plus the per-problem correct counts. The certificate needs the generated text, so **G cannot be
computed on the #6279 base/midtrain GSM8K samples**. (PLAN_v6 §2.5 / §6.1 assumed "全部样本" were public; what
is public is counts, not texts.)

Sampling settings of the base/midtrain pass@k cells (`passatk_driver.py`, `passatk_results.json`):
**zero-shot** prompt `"Question: {q}\nAnswer:"`, no chat template, n = 128 per problem, T = 0.7, top_p = 1.0,
max_model_len 4096, max_gen_toks 3584. Graders: strict `#### (-?[0-9.,]+)`; flex = last number in the output.
Strict pass@k is 0 for every Delphi base/midtrain cell (no `####` without exemplars), so only the flex counts
carry signal, and flex counts include lucky last-number hits (base pass@1_flex is 1.7–2.4 % at every tier).
X(x) for these samples would be **empty** (zero-shot) — moot, because there is no text.

Post-training outcome numbers in the archive (harvested to `outcomes_long.csv`, `passatk_cells.csv`):
base→SFT and midtrain→SFT GSM8K strict/flex, MATH-500, AIME24 per tier, mix and SFT recipe; RL only at 1e22
on midtrain→SFT starts. SFT-stage GSM8K is lm-eval 0-shot, T = 0.7, one sample per problem
(`EVAL_CONVENTION.md`).

Related public artefacts found via the HF API:
- `laion/delphi-1e23-25b-stageE-rl-eval-artifacts` (2026-07-21): GSM8K **5-shot, greedy, with model_output** for
  the 1e23 midtrain→SFT baseline and its 4 RL cells. Downloaded the 5 GSM8K sample files (sha256 = lfs.oid) to
  `data/stageE_1e23/`. These are the only public Delphi GSM8K texts; they are SFT/RL models, not base/midtrain.
- `penfever/delphi-6279-qwen3-base-passatk-evals` (2026-07-01, 0.8 MB): Qwen3-base pass@k counts; not Delphi.

## 2 What the Marin issues say the runs were

- **#6279** "[delphi] RL scaling laws" (opened 2026-06-08, closed 2026-06-29, last comment 2026-07-30).
  27 midtrained checkpoints (9 tiers × p33m67/p50m50/p67m33, K = 0.20) → SFT from two recipes → evals;
  base→SFT as contrast; RL (GRPO, 100-step probe; later `rlvr7500`, `dapo17k` large runs) only from the
  **1e22 p33m67 wc386k SFT** start and, in the 07-21 addendum, the **1e23** midtrain→SFT start.
  Stated conclusions: midtraining supplies math capability, SFT elicits it, RL adds a modest lift at 1e22
  (MATH-500 +8.4, GSM8K-flex +4.4 for rlvr7500_w1) and nothing significant at 1e23 under the 100-step probe.
  The priority queue lists rows 3 and 4 as **RL-zero** on midtrained and on base checkpoints;
  **no RL-zero result is reported anywhere in the issue**.
- **#6325** (PR, opened 2026-06-11): launcher `exp6279_delphi_rl_math500.py` for the 100-step MATH-500 probe,
  with a registry of the 27 midtrained checkpoints "for RL-zero". **Closed unmerged** by the stale bot on
  2026-07-20 (`merged=false`); one comment asks whether it duplicates the SFT→RL work. No results.
- **#6096** (closed 2026-10-06): base-model BPB on OpenMathReasoning traces vs published SimpleRL-Zoo post-RL
  accuracy, n = 10 external base models (not Delphi). BPB predicts post-RL **level** (r ≈ −0.9) but the
  **RL gain is not predicted** (R² = 0.33); the author lists "sequence-level / correct-vs-incorrect separation"
  as the open next step.
- **#6991** (2026-07-06, closed same day): zero-RL (SimpleRL-Zoo GRPO) on the **base Delphi-25B (1e23)** and a
  1.4B base, on MATH L3–5. Plain prompt collapses; with a 3-shot prompt, T = 0.5 and a stop-token fix, train
  reward rises ~4 %→~29 % and held-out MATH-500 5.2 %→~17 % (peaks near step 70). One checkpoint, no ladder,
  no per-checkpoint gain table, no pre-RL predictor.
- **#8876** (2026-09-03, closed 09-25): proposal to gate the RL start on fixed-budget pass@16 (Snowball chain,
  TailSFT 2608.25756); status "Proposal".
- **#11953** (open, 2026-11-21, updated 11-26): seed noise of eval metrics on the Delphi 1e21/1e22 seed triples
  and DataDecide; includes `logprob_gsm8k_5shot`. No RL, no route readout.

## 3 Certificate readouts

### 3.1 On the #6279 base and midtrain GSM8K samples: not computable
No text is stored (section 1). Nothing was fabricated in its place. What the archive does give per problem for
those checkpoints is the zero-shot flex pass count out of 128 (`passatk_cells.csv` for the cell-level numbers).

### 3.2 Substitute A — our own base-tier samples (O_b; P3 protocol, 5-shot, T = 0.4, 2 per problem)
`base_own_samples_cert_readouts.csv` (script `scripts/cert_ob_own.py`, rp-cert-1.1 unchanged; 223 problems with
k > 0, 446 samples per tier). X(x) = numbers in the P3 5-shot exemplar prefix of each problem.

| tier | G | G on wrong samples | acc | p_ref | p_der | p_unsup |
|---|---|---|---|---|---|---|
| 3e18 | 0.0016 | 0.0016 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 9e18 | 0.0090 | 0.0045 | 0.0045 | 0.0000 | 0.0000 | 0.0045 |
| 2e19 | 0.0056 | 0.0057 | 0.0157 | 0.0000 | 0.0000 | 0.0157 |
| 3e19 | 0.0093 | 0.0095 | 0.0179 | 0.0000 | 0.0000 | 0.0179 |
| 5e19 | 0.0137 | 0.0138 | 0.0045 | 0.0000 | 0.0000 | 0.0045 |
| 9e19 | 0.0396 | 0.0376 | 0.0067 | 0.0000 | 0.0000 | 0.0067 |
| 2e20 | 0.0325 | 0.0319 | 0.0157 | 0.0000 | 0.0022 | 0.0135 |
| 3e20 | 0.0405 | 0.0398 | 0.0112 | 0.0000 | 0.0000 | 0.0112 |
| 6e20 | 0.0630 | 0.0596 | 0.0179 | 0.0022 | 0.0022 | 0.0157 |
| 1e21 | 0.0937 | 0.0895 | 0.0157 | 0.0045 | 0.0090 | 0.0067 |
| 1e22 | 0.2004 | 0.1644 | 0.0650 | 0.0381 | 0.0583 | 0.0067 |
| 1e23 | 0.3942 | 0.2441 | 0.2601 | 0.1906 | 0.2332 | 0.0269 |

Development numbers on 446 samples per tier, not official rates. The cert-review package measured a
value-coincidence null of roughly 20–30 % of G at ≤3e19.

Per-problem readouts on G32 (32 per problem) and O16 (16 per problem) for 6e20, 1e21, 1e22 (three pretraining
seeds each) and 1e23 were computed on the cluster (CPU partition) and are in
`per_problem_g_own_g32_o16.csv` (4,460 rows).

### 3.3 Substitute B — the only public Delphi GSM8K texts: 1e23 midtrain→SFT baseline and its 4 RL cells
`stageE_1e23_cert_readouts.csv`, `stageE_1e23_cert_per_problem.csv` (script `scripts/cert_stageE.py`).
Samples: lm-eval GSM8K, **5-shot** (five train exemplars drawn per problem, 1,319 distinct prefixes), greedy,
one sample per problem, max 2,048 new tokens, chat template. X(x) = numbers in that problem's five exemplars.
1,140 of 1,319 problems have k > 0. Two rows per model: `strict` = rp_cert as is (P3 `####` answer rule);
`flexE` = same module, but when the output has no `####` line the lm-eval flex answer (last number) is
appended as `#### n` before certification. The second is a preprocessing variant, not a registered readout.

| model | G | share of samples with a parsed step | exec | acc strict | acc flexE | p_der flexE | p_unsup flexE |
|---|---|---|---|---|---|---|---|
| SFT baseline (pre-RL) | 0.339 | 0.531 | 0.981 | 0.030 | 0.740 | 0.283 | 0.457 |
| D1 rlvr_math | 0.337 | 0.536 | 0.984 | 0.049 | 0.746 | 0.278 | 0.468 |
| D2 ifeval | 0.329 | 0.519 | 0.983 | 0.022 | 0.737 | 0.276 | 0.461 |
| D3 dapo_math | 0.361 | 0.557 | 0.983 | 0.045 | 0.727 | 0.293 | 0.434 |
| D4 math500 (train-on-test) | 0.351 | 0.551 | 0.979 | 0.051 | 0.754 | 0.283 | 0.471 |

Two facts matter for the preregistration:
1. **The certificate under-reads SFT/chat-style outputs.** Only about half of these samples yield any parsed
   step; of the 521 correct-but-unsupported baseline samples, 448 use LaTeX (`\( 4 \times 20 = 80 \)`) and 400
   use markdown, and others put unit words between operands (`3 sprints * 3 times a week = 9`). rp-cert-1.1
   does not parse `\times`, `\(`…`\)`, `\frac`. G = 0.34 here is a lower bound driven by the parser, and
   p_unsup = 0.46 is mostly missed certification, not copying.
2. With that caveat, G does not move across the four 100-step RL cells (0.33–0.36 against 0.34), matching the
   issue's own reading that RL did not move GSM8K at 1e23. This is a one-sample-per-problem greedy readout on a
   model far above the floor; it says nothing about the floor regime.

## 4 Relation between G and the post-training outcomes in the data

What the data allows: (a) tier level, 9 tiers, base-checkpoint readouts against base→SFT, midtrain→SFT and
midtrain zero-shot outcomes; (b) problem level at 1e21, with math midtraining standing in for post-training.
What it does not allow: G on the midtrained checkpoints (no text, no samples of ours), so **the within-tier
comparison of the three math mixes against G cannot be made**; and no relation to RL gain at the floor, because
#6279 ran RL only from 1e22/1e23 SFT starts.

### 4.1 Tier level (`tier_relation.csv`, `tier_relation_spearman.csv`, script `scripts/relate_tier.py`)

| tier | G (base, own) | acc (base, own 5-shot) | base zero-shot flex pass@1 | base→SFT GSM8K-flex | midtrain→SFT GSM8K-flex (6 cells) | midtrain − base after SFT | p33m67 − p67m33 after SFT |
|---|---|---|---|---|---|---|---|
| 3e18 | 0.002 | 0.000 | 0.017 | 0.014 | 0.013 | −0.000 | −0.006 |
| 9e18 | 0.009 | 0.004 | 0.018 | 0.011 | 0.013 | 0.001 | 0.001 |
| 2e19 | 0.006 | 0.016 | 0.018 | 0.013 | 0.016 | 0.002 | 0.003 |
| 3e19 | 0.009 | 0.018 | 0.019 | 0.012 | 0.019 | 0.007 | 0.008 |
| 9e19 | 0.040 | 0.007 | 0.018 | 0.019 | 0.041 | 0.023 | 0.021 |
| 2e20 | 0.033 | 0.016 | 0.019 | 0.020 | 0.080 | 0.060 | 0.058 |
| 3e20 | 0.041 | 0.011 | 0.020 | 0.020 | 0.119 | 0.099 | 0.075 |
| 1e21 | 0.094 | 0.016 | 0.020 | 0.030 | 0.268 | 0.238 | 0.092 |
| 1e22 | 0.200 | 0.065 | 0.024 | 0.110 (wc386k only) | 0.585 | 0.476 | 0.096 |

Spearman over the 8 floor tiers (≤1e21) against the midtrain-minus-base gain after SFT:
log10 compute 1.00; base zero-shot flex pass@128 0.99; pass@8 0.98; **G 0.95**; pass@1 0.95; p_der 0.65;
own 5-shot accuracy 0.49. After removing a linear trend in log10 compute from both sides (logit scale), the
rank correlation of the G residual with the outcome residual is −0.29 (midtrain→SFT), −0.26 (base→SFT),
−0.07 (midtrain zero-shot): no signal beyond compute, with 8 points.

Reading. The ordering is consistent with "higher G → larger later gain": G rises almost monotonically through
tiers whose 5-shot accuracy is flat and non-monotone, and the later gains rise with it. It is **not** evidence
of information beyond compute or beyond a large-n pass@k: log compute orders the outcomes perfectly on a
single-recipe ladder, and zero-shot pass@128 (n = 128, 1,319 problems) does as well as G (2 samples, 223
problems). The outcome here is SFT after math midtraining, not RL.

### 4.2 Problem level at 1e21 (`problem_relation_1e21.csv`, script `scripts/relate_problem.py`)
223 P3 problems with k > 0. Predictors, all from the base 1e21 checkpoint: G, acc, p_der (own G32, 32 samples,
5-shot, T = 0.4) and the #6279 zero-shot flex pass rate (n = 128). Outcome: zero-shot flex pass rate (n = 128)
of the p33m67 midtrained 1e21 checkpoint. Bootstrap over problems, 2,000 draws.

| quantity | value | 95 % interval |
|---|---|---|
| Spearman(base zero-shot rate, outcome) | 0.402 | [0.29, 0.51] |
| Spearman(acc, outcome) | 0.224 | [0.10, 0.34] |
| Spearman(p_der, outcome) | 0.166 | [0.01, 0.30] |
| Spearman(G, outcome) | 0.160 | [0.04, 0.29] |
| partial Spearman(G, outcome ∣ base zero-shot rate) | 0.162 | [0.03, 0.29] |
| partial Spearman(G, outcome ∣ zero-shot rate, acc, p_der) | 0.147 | [0.02, 0.28] |
| partial Spearman(G, outcome ∣ zero-shot rate, acc, p_der, k) | 0.175 | [0.04, 0.30] |
| partial Spearman(acc, outcome ∣ base zero-shot rate) | 0.036 | [−0.08, 0.15] |
| R² of K = {zero-shot rate, acc, p_der} (logit scale) | 0.175 | [0.11, 0.26] |
| ΔR² from adding G | 0.016 | [0.000, 0.058] |

The same partial correlation appears with O16 (0.147), with G read on the two other 1e21 pretraining seeds
(0.124, 0.139) and with G read on 6e20 (0.134). So what G adds is a stable property of the problem, not of the
particular checkpoint. Among the 120 problems whose base zero-shot count is at or below the median (all zero),
the midtrained pass rate is 0.044 / 0.030 / 0.072 in the low / middle / high G terciles — not monotone.

Reading. G carries a small positive per-problem signal about which problems a math-midtrained checkpoint
later solves, over and above the base checkpoint's own accuracy-type readouts, and the 5-shot accuracy
carries none once the zero-shot rate is controlled. The increment is small (ΔR² ≈ 0.02; the interval's lower
end is 0 by construction of nested R², so it is not a test), the outcome is graded by last-number matching on
zero-shot text, and midtraining is not RL. It is a direction check, not a result.

## 5 Preemption check

### 5.1 Marin
- No base→RL-zero study on Delphi reporting per-checkpoint RL gains exists in #6279, #6325 or the issues and PRs
  cross-referenced from them (#6643, #6707, #6915, #7074, #7098, #7127, #7128, #7744, #7786, #7790; repo search
  for "RL-zero delphi", "delphi rl created:>2026-09-01", and four more queries; `meta/issues/search_*.json`).
- #6279 queue rows 3–4 (RL-zero) were never reported; #6325 (the launcher that registered the 27 midtrained
  checkpoints for RL-zero) was closed unmerged on 2026-07-20.
- #6991 is the one zero-RL run on a Delphi base (1e23, plus a 1.4B base that collapsed): single checkpoint,
  MATH L3–5, 3-shot prompt, T = 0.5; no ladder, no predictor.
- Nothing to import into E2 as an external RL-zero control. The 1e23 Stage-E samples (section 3.3) are SFT→RL.
- Still close to our space: #6096 (BPB does not predict RL gain; names correct-vs-incorrect separation as next
  step), #8876 (pass@16 as the RL-start gate; proposal), #11953 (seed noise on the Delphi seed triples; open,
  active 11-26).

### 5.2 arXiv, submitted 2026-11-01 … 2026-11-27
Coverage: monthly listings `arxiv.org/list/{cs.LG,cs.CL,cs.AI,stat.ML}/2026-11` (HTTP 200 on all 9 pages;
totals 4,902 / 2,145 / 5,013 / 626; 9,523 unique ids, max 2611.34942). Two title screens (172 + 182 hits,
`meta/arxiv/title_hits*.json`), abstracts of 59 candidates by `id_list` (one API call, HTTP 200, 146 KB), six
abstract-level API searches restricted to the window (HTTP 200 each; totals 3, 1, 0, 6, 1, 0). The five closest
were verified on `arxiv.org/abs/<id>` (HTTP 200, title and v1 date match).

No paper in the window takes any of the three "still open" claims of PLAN_v6 §3.1. Nearest neighbours:

| id (v1) | title | overlap |
|---|---|---|
| 2611.02747 (11-02) | What Drives the Zero-to-One Jump? Diagnosing and Steering Hard-Prompt Learning in RLVR | Failed rollouts carry a signal (early-generation entropy) separating near-solvable failures from dead ends; prompt-level, measured during RL, used to reweight negatives; no pre-RL checkpoint-level forecast, no route readout, no ladder |
| 2611.11260 (11-08) | Primitives and Paths: Predicting What Post-Training Can Do from What the Base Model Already Has | Already in PLAN §2.5: support × primitive-coverage framework on synthetic composition tasks; no programmatic route readout on failed samples, no seeds or equal-loss pairs, no frozen forecast |
| 2611.02270 (11-01) | Hinted Scaling Laws | Already in PLAN (P3): below-floor forecast of larger Delphi tiers before RL using teacher hints; no RL, no self-sample readout |
| 2611.14467 (11-10) | A Theory of Policy Optimization in Post-Training: Coverage Collapse and Reference Resets | Theory: sample complexity governed by the base model's response coverage; no measured pre-RL readout on failures |
| 2611.02574 (11-02) | RLVR Sharpens the Pencil, Not the Mind | OLMo-2-1B on GSM8K across 13 RL checkpoints: coverage was already there; sharpening account, off the floor, one base |
| 2611.29651 (11-22), 2611.03244 (11-02), 2611.15779 (11-11) | Predicting reward hacking / RLHF response / bluffing before RL | Same "forecast before RL" shape with pre-registered predictions, different target (reward hacking), not capability gain |
| 2611.13552 (11-10) | How Post-Training Influences Verbalized Algorithmic Computation in Language Models | Intermediate-state (carry) readouts across SFT/DPO/RLVR checkpoints of one model; descriptive, not predictive |

Limits of this search: title screening by regular expression over four categories; abstracts read for 59
candidates only; cs.IR/cs.NE/eess not swept; OpenReview not checked.

## 6 Points for the preregistration
1. Drop "compute G on the #6279 public base/midtrain GSM8K samples" from §6.1; the archive has counts only.
   The zero-GPU precheck that the data supports is section 4 (tier level and the 1e21 problem level).
2. State that no external RL-zero result on Delphi exists to merge into E2.
3. The certificate was built on base-model 5-shot text. On SFT/chat-style text it parses about half the samples
   (LaTeX, markdown, unit words between operands). Any post-RL certificate readout (PLAN §4.4 mechanism
   readouts, E4) needs either a frozen normalisation pre-pass (`\times`, `\cdot`, `\div`, `\frac`, `\(`…`\)`,
   `\$`, `**`) decided before any RL sample is seen, or the "share of samples with a parsed step" reported
   beside every G so that style drift is visible. The 1e23 Stage-E files are a ready development set for it.
4. The pass@k answer rule matters: P3 strict (`####`) gave 0 for every zero-shot Delphi cell in #6279. The main
   protocol's 5-shot prefix is what keeps the strict rule usable; this should be said next to the rule.
5. Controls K should include a large-n pass@k of the base (pass@128 ordered the tiers as well as G did), and the
   tier-level analysis must be read against log compute, which orders everything on a single-recipe ladder —
   the seed and equal-loss pairs are the only place G can separate from compute.
6. The per-problem G signal at 1e21 is reproduced from other seeds and from 6e20, so it is a problem property;
   the per-template test in E2 should include a problem-level baseline (G from a different checkpoint) to show
   that G of the checkpoint itself adds something.

Finished 2026-11-27 20:01 +0800 (`date`).
