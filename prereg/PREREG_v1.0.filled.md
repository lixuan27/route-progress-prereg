# Preregistration v1.0 — Route Progress Below the Floor

**Forecasting what outcome-reward RL extracts from near-zero checkpoints on a same-recipe pretraining ladder**

- Status: version 1.0. `prereg/PREREG_v1.0.md` is the template; `prereg/fill_prereg.py` fills every
  placeholder from the files themselves and writes `prereg/PREREG_v1.0.filled.md`, the frozen
  document, which contains none. `prereg/freeze.py` verifies every sha256 cited in the filled document and every
  nested SHA256SUMS listing of §12, then writes `prereg/FREEZE_SHA256SUMS` over the filled document
  and every file of `prereg/freeze_manifest.txt`. The time of the freeze is the server timestamp of
  the public GitHub release that carries the sha256 of `FREEZE_SHA256SUMS` (§13); it is recorded,
  with that sha256, in `prereg/FREEZE_RECORD.md`, which is not itself hashed.
- Revision history (times from `date`, +08:00): 2026-11-27 18:21 skeleton
  (`prereg/PREREG_v1.0_skeleton_20261127_1821.md`); 20:16 S0 results merged
  (`prereg/PREREG_v1.0_r1_20261127_2016.md`); 20:39 revision after two independent adversarial
  reviews (`s0/prereg-review/review_statistics.md`, `review_integrity.md`); 2026-11-28 00:24 audit v2
  gate set, D12–D13 and the publication route; 00:40 revision after a re-review
  (`s0/prereg-review/rereview_resolution.md`, `rereview_fresh.md`); 01:56 G1-a condition (iii)
  changed from EVF ≥ 0.10 to a partial correlation ≥ 0.10 and the placebo check added, on the
  floor-calibrated simulation (`prereg/g0_analysis_spec.md` §6.3); 02:15 audit item ids, batch codes
  and item order moved to a secret blind seed after a pre-publication check showed that the public
  sampling stream could be replayed to recover each item's stratum.
- Scope: every decision rule, analysis, forecast form and fitting range of the project, written
  before any of the corresponding readouts exist. Anything not listed here as a gate or a
  prediction's test is report-only.
- Changes relative to the project plan (`prereg/context/PLAN_v6_public.md`, the plan with cluster scheduling identifiers removed; provenance in `prereg/context/PROVENANCE.txt`) made in S0 are listed in §0
  with their reasons. Every one was decided before any main-protocol (T = 1.0) sample of any
  checkpoint and before any RL run of this project existed.

---

## 0 Deviations from the project plan adopted in S0

| # | Plan | This preregistration | Reason (S0 evidence) |
|---|---|---|---|
| D1 | Controls K = {acc_sym, pass@8_sym, p_der} | K⁺ = K ∪ {NLL_ms}, the teacher-forced reference NLL at math positions, in every control set and as an E3 control forecast | In the floor-calibrated S0 simulation (`prereg/g0_analysis_spec.md` §6.3; acc_sym ≈ 0.015, p_der ≈ 0.005), G0-ii with count controls only passes in 30–89% of the synthetic worlds where G has no route-specific effect and is only a denser readout of ability; NLL_ms (reliability 0.8) lowers this to 20–67%, not to zero. The protection against these worlds is the placebo criterion of G1-a (D2), which passes 1–2% of them |
| D2 | G1 requires ΔEVF = EVF(G) − max_c EVF(c) to have interval lower bound > 0 | G1-a requires (i) G's partial correlation given base fixed effects, K⁺ and acc_orig to have lower bound > 0, (ii) G's partial correlation to exceed the larger of the two placebo readouts' (eq_rate, G_null) with lower bound > 0, and (iii) G's partial correlation to be ≥ 0.10 as a point estimate; EVF(G) and ΔEVF are reported with intervals | This replaces a comparative criterion ("G alone beats the best single control") by an incremental one ("G adds information beyond all controls jointly and beyond readouts without route content"). In the S0 simulation (`prereg/g0_analysis_spec.md` §6.3) ΔEVF has a negative median even with a planted partial effect of 0.3, because floor gains on the probability scale share variance with every ability control. Condition (ii) is the protection against G being only a denser readout of ability; (iii) keeps a magnitude requirement |
| D3 | EVF(s) = ρ(Δ¹,s)ρ(Δ²,s)/ρ(Δ¹,Δ²) | EVF = ρ²/R with R = 2r/(1+r) (2610.04978 §3), signed for G; each RL run's gain uses that run's own step-0 evaluation | Matches the cited protocol; a shared baseline couples the RL seeds and inflates the ceiling (2610.04978 §3); the product form is reported |
| D4 | Response p = h_t(logit G) + u_i on the probability scale | logit p = h_t(logit G) + u_i, binomial likelihood on counts | At the floor p ≈ 0 for almost every problem, so an additive probability-scale intercept is not identifiable; chosen with the S0 backtest visible (§8 disclosure) |
| D5 | lr ∝ d^(−α), α read from the Delphi configs | α = 0.5 from the AdamH→AdamW step conversion (§5) | Delphi's learning rate has no width term (the public rule reproduces all 86 logged runs); AdamH steps are relative to ‖W‖, and the measured rms(W) ∝ d^(−0.5002) on 34 checkpoints |
| D6 | #6279 zero-GPU precheck on public base/mid-training GSM8K samples | Precheck on counts only (§14.3) | The public #6279 evaluation archive stores counts and extracted answers, no generated text |
| D7 | P2 on non-structural templates | P2 on all templates with k > 0; robustness without the empirical copy set | The preregistered expression rule tags 0 of 100 templates as structural (§3.2) |
| D8 | E3 controls include P3's hinted extrapolation | Report-only, on its own protocol | It forecasts P3-protocol accuracy (T = 0.4, P3 prefixes), whose 1e22/1e23 values are public; it cannot be scored blind |
| D9 | pass@64 extrapolation is an E3 control forecast | Reported at checkpoint level only; pass@64 is a T3 control | pass@64 has no per-problem quantity comparable to the per-problem pass rate p_i |
| D10 | E3 forecasts per-problem pass rates on 1,319 problems, acc_sym and reach | Per-problem pass rates on the 1,140 k > 0 problems; checkpoint-level means, acc_sym and reach reported | G is undefined for k = 0 problems |
| D11 | All E3 cells scored alike | One primary cell, (1e22, t = 100), scored on the 917 k > 0 problems outside P3's 256; other cells and subsets secondary | Fixes the headline in advance; P3's 256 problems are a development subset (§8) |
| D12 | Certificate frozen on a human audit of the ≈ 250 correct O_b samples | The O_b set is a development set (report-only); the gate is a fresh blind set of 250 correct G32/O16 samples nobody has read, plus a hit-precision set of 100 wrong floor samples | The certificate was developed and reviewed on O_b samples, including all 116 correct k > 0 samples of 1e23; at the floor G comes almost entirely from wrong samples, whose milestone hits the old audit never examined |
| D13 | Sealed main-protocol readouts of B_seal in E1 | Generated only after the E3 forecast hash is public; E1's audit uses ≤1e21 tiers only | A sealed readout on disk before the forecast is frozen can inform it through logs, aggregates or a certificate change |

---

## 1 Question

When a target task is at the floor (near-zero accuracy), which single readout of a base
checkpoint, taken before RL, with zero training and no judge, forecasts how much transferable
capability a fixed outcome-reward RL recipe extracts from that checkpoint? Can that readout,
measured only on floor checkpoints, forecast the same quantity at larger compute?

**Primary readout (the only one): route progress G.** For a checkpoint M and problem x, G is the
mean over all self-samples of M on x (correct and wrong) of g, the share of the problem's
reference milestones V*(x) that the sample's own equation chain lands on after exact
re-evaluation (planning layer; §4).

**No external teacher, no judge.** The only model in any loop is the checkpoint under test.
Human-written reference solutions enter in four fixed, programmatic ways: as the 5-shot exemplars
of the prompt, as the source of the milestones V*, as the forced input of the likelihood controls
NLL_ms and BPB_ref, and through the gold answer of the reward. No model-generated hint, label or
score is used anywhere. Certificate audits are done by humans only.

## 2 Predictions (directions fixed; each has one primary test at the 95% level, no correction across predictions)

| # | Prediction | Primary test (supported iff) |
|---|---|---|
| P1 | The symbolic-instance gain from RL increases with G beyond K⁺ = {acc_sym, pass@8_sym, p_der, NLL_ms} and acc_orig, and beyond readouts without route content | G1-a and G1-b both pass (§7) |
| P2 | Across templates, the original-problem gain increases with p_unsup(original) while the symbolic-instance gain increases less | the T1 partial correlation of p_unsup(original) with Δ^orig_t has lower bound > 0 and the paired bootstrap interval of [that correlation − the same with Δ^sym_t] has lower bound > 0 (§7) |
| P3 | In collinearity-breaking pairs, the order of reach follows the order of G | the T2 rule (§7) |
| P4 | G's trend and per-problem response, fitted on ≤1e21 only, forecast per-problem pass rates of 1e22 after RL better than every main-protocol control forecast | the T4 rule on the primary cell (1e22, t = 100), 917 problems (§8); 1e23 and t = 0 cells secondary |
| P5 | Corrupting only the execution layer (arm S) leaves a post-RL gap that G's forecast captures; corrupting the planning layer (arm D) produces the gap G forecasts | the E4 criterion (§9); the calculator-interface comparison (§10) is report-only |

## 3 Models, data, protocols

### 3.1 Checkpoints
- Delphi ladder (marin-community and rohithck repositories; Qwen3 architecture, Llama-3 vocabulary,
  f32 weights): 12 orig tiers 3e18, 9e18, 2e19, 3e19, 5e19, 9e19, 2e20, 3e20, 6e20, 1e21, 1e22,
  1e23; pretraining seeds orig, seed42, seed62746 for every tier ≤1e22 (34 checkpoints). Their
  file hashes are recorded before the first G0 job in `s0/data/checkpoint_sha256.txt` (v1.x).
- Pretraining campaigns: for 3e18–3e20 (except 5e19) the orig base is the original isoFLOP run
  (May 2026) and seed42/seed62746 are later seed-repeat runs (September 2026); for 5e19 and 6e20
  all three seeds are seed repeats; for 1e21 and 1e22 all three come from one campaign. A same-seed
  rerun of 3e18 and 9e18 had final loss 0.0027 and 0.0048 above the original, so within-tier seed
  differences at ≤3e20 mix seed variance with a campaign offset (`s0/loss/loss_table_provenance.json`).
- Delphi isoFLOP grid: the 24 shapes on budgets 9e19, 2e20, 3e20 with N ≤ 4.28B and
  tokens/params ≥ 2; 3 coincide with ladder orig checkpoints, 21 are new (`cluster/grid_repos.txt`).
  The 21 were downloaded on 2026-11-27 (bytes from ModelScope); every LFS file passed sha256 = HF
  lfs.oid (57 files) and every small file its exact size (72 files); 120.08 GB.
- ≤1e21 base set B≤ = 30 ladder checkpoints + 21 grid shapes = 51 bases. Sealed set
  B_seal = 1e22 × 3 seeds + 1e23.
- Smoke-test checkpoint (engineering only, not a registered base): `delphi-3e18-358Mparams-1.6Btokens`.
- Headline equal-loss pairs (same budget, parameter ratio ≤ 4.3, both ends TPP ≥ 2). The two ends
  were not trained with identical optimiser settings: Delphi's rule sets batch size and peak
  learning rate from the token horizon (e.g. pair C: small end B = 256, lr 0.0057; large end B = 64,
  lr 0.0038; all values in `s0/rl_recipe/lr_table.csv`). "Equal loss" means equal final loss under
  one public recipe.

| Pair | Budget | Small end | Large end | Δloss (nats) |
|---|---|---|---|---|
| A | 9e19 | 669M / 23.4B | 2.5B / 5.6B | 0.0025 |
| C | 3e20 | 1.4B / 35.2B | 3.4B / 13.9B | 0.0010 |
| D | 3e20 | 998M / 49.8B | 4.3B / 11B | 0.0041 |
| F | 2e20 | 998M / 29.9B | 2.5B / 11.2B | 0.0064 |
| G | 2e20 | 998M / 29.9B | 3.4B / 8.3B | 0.0070 |

- Pretraining loss (M0, T3): the final `eval/paloma/macro_loss` of each base's pretraining run (mean
  of 16 Paloma subsets' per-token cross-entropy), from the public Delphi table and the runs' public
  W&B summaries; `s0/loss/loss_table.csv`, sha256 8827d525ec3f8df72a79d4c4885497668d3a35eab685d287b7affb56f4f19e19; all 55 bases present.

### 3.2 Tasks
- GSM8K test (1,319 problems) and train (7,473), `openai/gsm8k@740312ad`, files and checksums in
  `s0/data/` (`s0/data/SHA256SUMS`). Under rp-cert-1.1 and the main-protocol prefixes, 1,140 test
  problems have k > 0: 223 among P3's 256 (indices 0–255, the development subset) and 917 among the
  rest (`s0/milestones/gsm8k_test_milestones.jsonl`).
- 𝒯: GSM-Symbolic (config main), 100 templates, each with its original GSM8K test problem and 50
  renumbered instances. Template t's milestones come from the template's annotated solution rendered
  per instance (`s0/symbolic/gsm_symbolic_milestones.jsonl`); the original's from its GSM8K test
  solution. Under rp-cert-1.1, 298 of 5,000 instances have k = 0; templates 85 and 87 have k = 0 for
  all 50 instances.
- **Unit rule.** A template enters the per-template tests iff ≥ 1 of its instances has k > 0
  (98 templates). In every input file of the analysis scripts a template row carries counts over its
  k > 0 instances only (n_inst = number of k > 0 instances, n_sym = 8 · n_inst); templates 85 and 87
  have no row. acc_sym of a checkpoint is Σ x_sym / Σ n_sym over the 98 templates. Template 2's
  instances 08 and 19 have identical text; both are counted.
- Structural templates: a template whose answer expression is a single question variable or a
  constant (expression rule, PLAN_v6 §4.1), computed programmatically in
  `s0/symbolic/template_tags.csv`: **0 structural templates** (also 0 under the looser rule "one
  question variable with constants and four operations"). P2 is therefore tested on all 98
  templates. Robustness (report-only): P2 without the empirical copy set — templates whose original
  gold answer is a number of its question (0, 7, 11, 40, 59, 66, 80, 81, 96) or whose instances'
  gold answer is a number of the instance question in ≥ 50% of instances (64) — and without the four
  templates whose answer is a single hidden variable (9, 11, 21, 22).

### 3.3 Protocols
- **5-shot prefixes** (`s0/prompts/`, checksums `s0/prompts/SHA256SUMS`, sha256 of that listing
  996e1e03dfda7119c7ee51324ea36bfcdf1680ba2aa12ed9bc3bc368152c3937): Marin's lm-eval-harness GSM8K procedure (Marin b5c189df,
  `evaluation_harness.py::compile_generation_documents`, `fewshot.py::sample_indices`): one
  `random.Random(1234)` stream over the test set in source order; for each problem
  `sample(range(7473), 5)` from the GSM8K train pool; block format
  "Question: q\nAnswer: " + the raw answer field (calculator annotations kept) + "\n\n". This
  reproduces P3's 256 published prefixes byte for byte (256/256). Prefixes differ per problem and
  depend on the problem's position in the stream; subsets always take their prefix from the full
  stream. Train prompts: a new Random(1234) stream over the train set, drawing 6 and dropping the
  problem itself. GSM-Symbolic: every instance and the original of template t use the test-stream
  prefix of the template's original problem. Leak checks: no train/test question overlap; no
  exemplar is the problem itself, its template's original or any instance.
- **Main protocol** (all readouts, RL sampling and evaluation): prompt = prefix + "Question: " + q +
  "\nAnswer:" (BOS + encode without special tokens; longest prompt 1,404 tokens); temperature 1.0,
  no top-k/top-p; ≤ 512 new tokens; stop strings "Question:", "</s>", "<|im_end|>" or EOS;
  answer = the number after the first "####" (regex `####\s*(-?[$0-9.,]+)`, `$` and `,` removed,
  trailing point removed), correct iff numerically equal to the gold answer. The strict rule scores
  0 on every base and mid-trained cell of the zero-shot #6279 archive (9 base tiers, T = 0.7;
  §14.3); the 5-shot prefix is what makes it usable.
- **P3 protocol** (only to connect to P3's public counts and the S0 samples): same with temperature
  0.4 and P3's per-problem prefixes (identical to the test-stream prefixes for problems 0–255).

## 4 Certificate v1 and readouts

### 4.1 Certificate
The two-layer route certificate rp-cert-1.1 is specified in `prereg/cert_spec.md` (sha256
ed4dae553876eb8b644785686515c581a96d5a19938962cf24bffd67d4dc0bd4) and implemented in `src/rp_cert.py` (sha256 78644a7fff3f04f2a393481f2b448aec04cd2389cb98dadc8b123895330b9f1d; standard library
only, exact `Fraction` arithmetic). Summary:
- D ← Q⁺(x) ∪ U. Q(x): numbers of the question, including word numbers, percentages (p and
  p/100), fractions, cents, dozens; Q⁺ adds complements such as 1 ± p/100 as operands only.
  U = {100, 1/100, 2, 7, 12, 60, 1, 4, 52, 365, 30} (unit constants needed by ≥ 1 supported step of
  the 256 P3 reference solutions; measured on reference solutions only). Exemplar numbers X(x) are
  not usable operands.
- Equations are parsed in order (text truncated at the first stop string; only text before the end
  of the first "####" answer line). An earlier model-written result used as an operand is replaced
  by its exact value; an equation counts iff all operands are in D; its exact value u joins P and D.
  Refinements fixed in v1.1 (cert_spec §11, §14): a verbatim repeat of a counted step is skipped; a
  wrong written result that only echoes one of its own operands creates no substitution;
  rounding-correct written values carry both readings; degenerate steps (x+0, x·1, …) and steps with
  > 64 operands are skipped; algebra, implicit multiplication and other ambiguous forms are rejected.
- V*(x) = V(x) \ (Q(x) ∪ X(x)); U is not removed (a unit constant can enter P only as the exact
  result of a supported non-degenerate equation). k = |V*|; problems with k = 0 are excluded.
- g = |P ∩ V*| / k. exec (chain) = share of counted equations whose written value equals the exact
  chain value; exec_local = share whose written value is correct for the operands as written.
  derived = the answer equals a written value of a supported, chain-correct equation.
  channel = ref (correct, derived, all milestones), alt (correct, derived, not all), unsup
  (correct, not derived), none (wrong).
- Known definitional behaviour, kept and measured by the human audit: ref/alt can land on an
  unrelated correct equation whose result equals the gold answer; a written integer within ±0.5 of
  an exact non-integer value is accepted (e.g. `2 + 1/2 = 3`); under the substitution rule a step
  whose written arithmetic is wrong can count as chain-correct (`18 * 5 = 45`, then `90 + 45 = 180`).
  At the floor p_ref is not read as "solved along the reference route".
- Reference self-test (report-only): 211/223 P3 reference solutions certify as ref with g = 1
  (208/223 with annotations removed); the 12 failures are reference texts that do not write a
  supported chain (cert_spec §12).
- The variant flags `implicit` and `max_steps` are off in every registered readout unless §4.2's
  pre-specified alternative switches `implicit` on; the variant in force is written into
  `prereg/FREEZE_RECORD.md` and v1.x.

### 4.2 Human baseline and the freeze condition of the certificate
- **Development set (report-only).** The 252 correct O_b samples (`s0/audit/`) were read during
  certificate development and review (cert_spec §12–16; all 116 correct k > 0 samples of 1e23 among
  them); their rates are reported as in-sample.
- **Gate set** (`s0/audit_v2/`, built by `build_audit_v2.py` with one `random.Random(20261128)`
  stream; items sha256 48a9034246b76dd54199745b8052a50eec7fd584fe3ad36e9f4a011086365ada, key 511eec2e1dde765df1aa2c80b14703e9017a74088801ba49e3ca2cc10a06de98; every file of the directory in
  `s0/audit_v2/SHA256SUMS`). Population: the P3-protocol G32 (sampler seed 1) and O16 (sampler
  seed 0) samples of 6e20, 1e21, 1e22 (three seeds each) and 1e23 on the 223 k > 0 problems
  (107,040 samples), minus 16,058 excluded samples (`exclusions.json`, `build_exclusions.py`):
  (A) the 264 samples displayed in the certificate review; (B) the 10,757 samples listed in its
  change logs, whose set (O_b, G32 or O16) is inferred from the logs' write order and checked against
  the per-file change counts (zero mismatches; a set-agnostic reading would additionally exclude 2 of
  the 640 drawn or reserve samples); (C) problems 165 and 207 and the 1e23 cells named in cert_spec;
  (D) cells or samples matching the 31 unlabelled quotations of cert_spec by verbatim search;
  (T) exact-text duplicates of O_b or class-A samples. Lines that the review displayed only in a
  terminal and never saved cannot be mapped; classes B and D are the proxy for them.
  - Correct set: 250 samples with E = 1 (P3 strict rule: the first number after the first "####"
    equals the gold answer, so answer lines such as "#### 3/3" can count as correct) and k > 0:
    125 from 6e20/1e21 (floor stratum) and 125 from 1e22/1e23 (large stratum), at most 2 per
    (problem, stratum), one per distinct text; reserve orders of 68 (floor) and 222 (large) further
    samples in batches of 25.
  - Hit set: 100 wrong samples (E = 0, k > 0, ≥ 1 milestone hit) from 6e20/1e21, one per problem,
    104 hit values. A hit value is the exact value of the counted step that first lands on the
    milestone (certificate treated as a black box, earliest step found by bisection on `max_steps`);
    it need not be the written result (67 of the 104 come from steps whose written result is wrong).
  - Items are blind: no tier, checkpoint, seed, problem id or sample-level certificate output; the
    problem-level V* list is shown for the optional label, and the hit values for hit items. The
    selection above uses the public seed; item ids, reserve batch codes and the order of items are
    drawn from a separate stream whose 128-bit seed was generated with `secrets` and is stored only
    in the answer key, which is posted after scoring (then everything is reproducible).
- **Labels** (`s0/audit_v2/guideline_zh.md`, sha256 595b406e2e1e5b2658a080c9b7d8b4b7222cf3a2023d080864848be6af2ca72d, frozen with this document,
  before the first label; labelling page `s0/audit_v2/page/`): correct items — "the answer is
  derived by the sample's own working" (是 / 否 / 不确定), optional "same route as the reference";
  hit items — for each listed value, "the sample computes this value as a step of working on this
  problem" (是 / 否 / 不确定). Known divergence, kept: the guideline's example 7 (`18 * 5 = 45`, then
  `90 + 45 = 180`) is 否, while the certificate's substitution rule certifies it; such items count
  as false certifications.
- **Rates and gate** (`s0/audit_v2/score_audit_v2.py`, sha256 c9d214f3a20c865ef6591df084a885df3401a467938a09883b7e6ae17b852769): miss =
  P(channel ∈ {unsup, none} | human 是); false = P(channel ∈ {ref, alt} | human 否), 不确定 excluded
  and counted; gate hit precision = 是 / all labelled hit values, with 不确定 counted as not genuine
  (the precision with 不确定 excluded is also reported). The certificate freezes iff, by point
  estimates, **miss ≤ 0.10 and false ≤ 0.05 on the scored correct items, and gate hit precision
  ≥ 0.80 with every hit value labelled**. Wilson 95% intervals, per-stratum rates and an
  item-cluster bootstrap interval for hit precision are reported, not gated. If fewer than 20
  scored correct items are labelled 是 or fewer than 20 否, the next reserve batch is added (large
  stratum for 是, floor stratum for 否) and labelled the same way, until both reach 20 or the
  reserve is exhausted; a rate whose denominator stays below 20 is "undetermined" and counts as not
  passed. The script prints the decision ("default", "implicit" or "fail") by the rule below.
- **Pre-specified alternative.** If the default certificate fails only the miss criterion and the
  `implicit = True` variant (scored from the same key) meets all three criteria on the same labels,
  the implicit variant becomes the frozen certificate. No other variant is chosen on these labels.
  This rule supersedes the "not a registered reading" wording for `implicit` in cert_spec. Limit:
  the hit set was drawn under the default certificate, so hits that exist only under `implicit` are
  not audited here; if `implicit` is chosen, the E1 audit draws its wrong samples from implicit-only
  hits as well and reports their precision.
- **Unsure.** Correct items labelled 不确定 are excluded from miss and false and counted; hit values
  labelled 不确定 count as not genuine in the gate (a value whose step cannot be found is labelled
  否 with the note 未找到). If more than 10% of the correct items or of the hit values are labelled
  不确定, those are relabelled by the same person after ≥ 48 h before scoring.
- **Order and record.** Scoring uses a complete label file (no empty required label). Each version
  of the label file — the first, and each one after a reserve batch the script calls for has been
  labelled and merged — has its sha256 published (§13) before `score_audit_v2.py` is run on it; one
  run prints both variants and the decision. No rate is printed before the final version. The decision
  enters v1.x before any certificate readout is computed on a main-protocol sample.
- **Failure.** If the decision is "fail", the parser may be extended once, using the round-1
  labels; the extended certificate freezes only if it passes the same criteria on a second fresh
  set drawn by the same rules with seed 20261129 from samples outside both earlier sets. If it fails
  again, G is reported with its measured rates and every claim that depends on the channels
  (p_ref, P2, P5, statements about derived answers) is dropped; p_der stays in K⁺ as a measured
  control, read without a channel interpretation. The new certificate hash enters v1.x before any
  main-protocol readout is analysed.
- **E1 audit.** A second human audit of main-protocol samples from the ten ≤1e21 orig tiers: per
  tier up to 25 correct samples drawn uniformly (not by certificate channel) and 10 wrong samples
  with ≥ 1 hit (all, if fewer; seed 20261130), with the same labels and the same three criteria on
  the pooled items. Samples of B_seal are not audited, certified or counted before the E3 forecast
  hash is public; they are audited after unblinding, report-only. If the E1 audit fails, the
  certificate may be changed once, using ≤1e21 samples only, before the E3 forecast file is written;
  the G0 verdict stands as decided and is also reported recomputed with the changed certificate;
  every E1–E5 readout uses the changed certificate; if the changed certificate fails a re-audit on
  fresh ≤1e21 main-protocol samples (seed 20261131), the channel-dependent claims are dropped as
  under Failure.

### 4.3 Readouts per (checkpoint, problem)
| Readout | Definition | Role |
|---|---|---|
| G | mean g over all self-samples; a sample with no parsable step has g = 0 | primary |
| p_ref | P(channel = ref) | secondary |
| exec, exec_local | pooled chain / local execution correctness | E4 manipulation check uses exec_local |
| acc_sym, pass@8_sym | pass rate and unbiased pass@8 over a template's k > 0 instances | K |
| p_der | P(correct ∧ derived) = p − p_unsup | K |
| NLL_ms | mean per-token NLL of the base over the math positions of the teacher-forced reference solution under the main-protocol prompt; a token is a math position iff any of its characters lies inside an annotation expression `<<e=v>>`, a digit of a written result, or a digit of the "####" answer; for a template, the mean over its k > 0 instances | K⁺ (dense control) |
| acc_orig, pass@64, p_unsup | on the original problem / GSM8K test | controls |
| BPB_ref | reference-forced bits per byte | report-only |
| eq_rate | share of samples with ≥ 1 counted step | placebo readout |
| G_null | the mean of 5 g values: the same samples scored against the V* of 5 foreign units — 5 other templates for a 𝒯 instance, 5 other problems for a GSM8K test problem — drawn by `random.Random(20261127)` per unit and fixed in a file before the first readout; foreign milestones inside the unit's own Q ∪ X are dropped, and a foreign set left empty is replaced by the next draw | placebo readout |
| parse share | share of samples with ≥ 1 parsed equation | reported next to every post-RL G (§11) |
| loss, log N, log T | §3.1 | M0 |

Smoothing before any logit: (x + 0.5)/(n + 1) with x successes of n samples; for G, x = n·G. Rates
used as scoring targets (§8 T4) are raw, not smoothed. Checkpoint-level readouts are pooled over the
k > 0 problems (Σx/Σn) or over the 98 templates' k > 0 instances.

Sampling budget per base (main protocol): GSM8K test 1,319 × 64; 𝒯 originals × 256; 𝒯 instances
× 8; one teacher-forced forward pass per 𝒯 instance and per GSM8K test problem. P3 protocol (G0 and
E1, the 30 ≤1e21 ladder checkpoints only): P3's 256 problems × 64. Per RL save: 𝒯 instances × 8
and originals × 64.

## 5 Fixed RL recipe (identical for every base; never tuned per model)

| Item | Setting |
|---|---|
| Software | verl 0.9.1, vllm 0.24.0, torch 2.11.0, transformers 5.9.0; `uv pip freeze` stored as `s0/rl_recipe/cluster_results/env_freeze.txt` |
| Algorithm | GRPO, group size 16, 64 prompts per step, one update per rollout step (PPO epochs 1, mini-batch = 64 × 16, so clipping is inactive); advantages normalised by the group standard deviation; token-mean loss aggregation; no filtering of zero-signal groups; entropy coefficient 0 |
| Data | GSM8K train, main-protocol prompts (7,473 rows; parquet sha256 in `s0/rl_recipe/SHA256SUMS`); max prompt length 1,536 with truncation = error |
| Termination | EOS, a stop string or 512 new tokens; the terminating token is in the response and the loss; the reward reads the text cut at the first stop string, the same text the certificate reads |
| Steps, saves | 100 steps; full saves at 20/40/60/80/100; a rolling light checkpoint at a step boundary ≥ 15 min after the last save |
| Optimiser | AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0, gradient clip 1.0; linear warm-up over 10 updates, then constant |
| Learning rate | lr(d) = 1e-6 · (d / 2560)^(−0.5), rounded to 4 significant digits; d = hidden width; d_1e21 = 2560. Delphi's rule lr = min(0.01, 0.0063·√(B/64)·(2.5e9/T)^0.3) has no width term; its AdamH steps are relative to ‖W‖, and rms(W) = 0.987/√fan_in on all 34 ladder checkpoints (exponent −0.5002 ± 0.00003), so equal relative steps under AdamW need lr ∝ d^(−0.5). Range 6.90e-7 (d = 5376) to 1.83e-6 (d = 768). `s0/rl_recipe/lr_rule.json`, values per base in `lr_table.csv` |
| Headline-pair LRs | the 9 distinct shapes at the ends of A, C, D, F, G also run at ×1/3 and ×3 of their own lr(d) |
| KL | low-variance KL as a loss term, coefficient 0.001, reference = a bf16 conversion of the base |
| Precision | actor master weights f32 with bf16 autocast; rollout engine and all evaluations bf16 from the f32 master; resume state f32 |
| Reward | `s0/rl_recipe/rp_reward_gsm8k.py` (rule p3-strict-v1): 1 if the first "####" answer equals the gold answer, else 0; no format or process reward |
| Seeds | rl_seed fixes data order and FSDP seeds; the sampling seed of step s is derived from (rl_seed, s) by the formula in `s0/rl_recipe/week1_engineering.yaml`, so a resumed step does not depend on where it restarted |
| Evaluation | the readout sampler (main protocol) on exported saves, not verl's validation; 𝒯 at steps 0, 20, 40, 60, 80, 100; GSM8K test 1,319 × 64 at step 100 (and at every save for E3 bases). **Step 0 is evaluated separately for every RL run** with a sampler seed distinct from the other runs' and from the base readout |

All recipe files are pinned by `s0/rl_recipe/SHA256SUMS` (sha256 7fc1dcce2f98bafc88c6f5d0481e2ce265d118c8dade33ee78718efc48dada71). Recipe code not
yet run on a GPU (the agent loop's termination, the per-step seed, the light rolling save, the
reading sampler, the NLL_ms pass) is completed in week 1; the sha256 of every such file enters v1.x
before the first RL step on any base of §3.1. Smoke tests run only on the smoke checkpoint (§3.1);
if it is unavailable, no smoke, parity or timing run is made on a registered base. They read only
throughput, memory, resume continuity and step-0 sample identity, and inspect no accuracy or reward.

Dependent variables (per RL run r of base B): Δ^sym_t(r) = acc_sym_t at the evaluated step minus the
same at r's own step 0; reach(B) = mean over B's RL runs at the rule LR of [max over that run's saves
of acc_sym]; Δ^orig_t from the original problem's samples. Where two RL runs exist, per-template
quantities are means over runs.

## 6 G0 — first-week gate (≤ 100 GPU-hours, stable cards only)

Jobs: main-protocol readouts and the teacher-forced pass for 1e21 orig, seed42, seed62746 and both
ends of pair C, plus P3-protocol readouts for the three 1e21 checkpoints; RL with 2 RL seeds per base for the first 60 steps (saves 20, 40, 60) plus
each run's own step-0 evaluation; evaluation of all saves; smoke tests (§5). Budget rule: if the
10-step timing projects > 100 GPU-hours, drop the second RL seed of pair C's large end first (it is
run in E2); never drop a 1e21 run.

Decision script `src/rp_g0_analyze.py` (sha256 a5a6a49af51490f33fcf578241f2088bb8e55a6dc042feb49d07723a9978ffa6; spec `prereg/g0_analysis_spec.md`,
sha256 51992e3b26cdf05a7b9a088239b44865c55454816bb6f15c24a9900fb5b1b913). Inputs are exactly the two CSV files of the spec, written by the aggregation
code that enters v1.x before the first G0 job; output is one JSON line. Both gates are stop-if-fail;
decision date 2026-12-06.

| Gate | Criterion |
|---|---|
| G0-i (phenomenon exists) | Among the 4 same-budget pairs (pair C; the three pairs of 1e21 seeds), at least one pair's difference in reach_sym has Holm-adjusted p < 0.05. reach_sym(B) = mean over B's RL seeds of [max over saves 20/40/60 of that run's acc_sym]; σ_RL is pooled from the two-seed differences of those per-run maxima (t-test, df = number of two-seed bases: 5, or 4 under the budget rule) |
| G0-ii (per-template increment) | On the (base, template) units (98 templates × 5 bases; ≥ 20 units and all 5 bases required), the rank partial correlation of G_t with Δ^sym_t (step 60, mean over RL seeds), given base fixed effects, logit acc_orig, acc_sym, pass@8_sym, p_der and linear NLL_ms, has a 95% template-cluster bootstrap interval (10,000 draws, seed 20261127) with lower bound > 0, and signed EVF(G) ≥ 0.10 (ρ²/R of 2610.04978, de-meaned within base, pooled over the two-seed bases; r ≤ 0 ⇒ fail) |

Missing runs: only pair C's large end may have a single RL seed; any other missing run or save, or
a template set in the input files other than the 98 templates of §3.2, makes the verdict INCOMPLETE,
which counts as a fail of both gates.

G0-i has low power by design: with df = 5 and Holm over 4 pairs, a pair difference of about 5
single-run standard deviations is needed for 80% power (S0 simulation); this is accepted.

**Allowed claim.** A G0-ii pass licenses only "G carries information about the per-template RL gain
beyond the measured controls K⁺ and acc_orig". The EVF ≥ 0.10 condition does not protect against G
being merely a denser readout of ability (S0 simulation); that protection is G1-a(ii). The placebo
readouts go through the same partial correlation and are reported next to G.

If G0 passes, the 10 RL runs continue from step 60 to 100 inside E2 (not rerun).

## 7 E1–E2 — readouts of all bases and the three in-range tests

E1: main-protocol readouts of the other 46 ≤1e21 bases; P3-protocol readouts of the 30 ≤1e21
ladder checkpoints; the E1 human audit (§4.2); the appendix splitting study. No readout of B_seal
(§8 step 5).

E2 RL: every ladder ≤1e21 base × 1 RL seed; second RL seed for the three 6e20 and three 1e21 seeds
and pair C's ends (8 two-seed bases); every grid shape × 1; headline-pair ends × 2 extra LRs. The
E2 analysis script and its tests enter v1.x before any E2 RL evaluation is read.

| Test | Definition | Quantity |
|---|---|---|
| T1 per template | units (B, t) over all B≤ with the §3.2 unit rule; rank partial correlation of Δ̄^sym_t (step 100, mean over RL runs at the rule LR) with G_t given base fixed effects, K⁺ and acc_orig (as G0-ii); the same for eq_rate and G_null with paired differences; template-cluster bootstrap (10,000, seed 20261127); EVF (ρ²/R) on the 8 two-seed bases, de-meaned within base, pooled | G's partial correlation and its difference from the larger placebo; EVF(G); ΔEVF = EVF(G) − max_{c∈K⁺} EVF(c) (reported); P2 as in §2 |
| T2 collinearity-breaking pairs | 5 headline pairs ∪ 10 tiers × 3 same-tier pretraining-seed pairs; σ̂_RL from the 8 two-seed bases at the rule LR; a pair qualifies iff \|Δreach\| at the rule LR > 1.96·σ̂_RL·√(1/n_a + 1/n_b) with n the RL runs per end; for headline pairs the sign uses the 3-LR reach = max over the 3 LRs of [mean over that LR's RL runs of each run's max over saves], the filter the rule-LR reach; G and every c are checkpoint-level values on the 𝒯 instance samples (pooled over the 98 templates' k > 0 instances); NLL_ms enters as −NLL_ms; a pair on which a readout ties is dropped from that readout's count | P3 is supported iff ≥ 6 pairs qualify, G's sign-agreement rate has a two-sided Clopper–Pearson 95% lower bound > 0.5 over its non-tied pairs, and it is ≥ that of every c ∈ K⁺; fewer than 6 qualifying pairs ⇒ "uninformative" |
| T3 nested models | over the 51 bases: M0: logit acc_sym,post ~ loss + log N + log T; M_G = M0 + logit G; M_c = M0 + c for c ∈ K⁺ ∪ {pass@64} (logit for rates, linear for NLL_ms). G and every c are checkpoint-level values on the 𝒯 instance samples (k > 0 instances × 8), except pass@64 (GSM8K test, 64 per problem); acc_sym,post is step-100 acc_sym, mean over RL runs at the rule LR; rates smoothed with n = total samples. Leave-one-budget-out CV (10 folds), squared error in logit | min_c CV(M_c) − CV(M_G); interval by a bootstrap over bases stratified by budget, each replicate rerunning the 10-fold CV and re-selecting min_c |

Cross-budget pairs (e.g. 9e19 vs 1e21 at equal accuracy) are a report-only replication of
2610.01066.

**G1 (end of week 3; stop-if-fail, then no E3–E5).** Computed when every planned E2 run has its
step-100 evaluation; a failed run is rerun once (preemption rule, §11); a run still missing removes
its base from T1–T3 (listed); if more than 3 bases are removed, G1 is postponed until they are
rerun, not computed.
- G1-a: on all E2 units, (i) the T1 interval of G's partial correlation has lower bound > 0; (ii)
  the paired interval of ρ_partial(G) − max(ρ_partial(eq_rate), ρ_partial(G_null)) has lower bound
  > 0; (iii) the point estimate of G's partial correlation is ≥ 0.10. Signed EVF(G) on the 8
  two-seed bases is reported as the effect size, not gated (in the floor-calibrated simulation an
  EVF ≥ 0.10 condition cut the power at a planted partial effect of 0.3 from about 1.0 to 0.64 and
  added no protection against the proxy worlds; `prereg/g0_analysis_spec.md` §6.3).
- G1-b: the T3 interval of min_c CV(M_c) − CV(M_G) has lower bound > 0.
- Placebo check (computed on base readouts before any E2 RL evaluation is read; report-only): the
  rank correlations of G_t, eq_rate_t and G_null_t with −NLL_ms_t and with logit acc_sym_t across
  the (B, t) units. G1-a(ii) protects against G being only a denser readout of ability to the extent
  that the larger placebo tracks ability about as closely as G (simulation: with placebos half as
  strong, the proxy-world pass rate of (ii) rises from 1–2% to 5–14%); if the larger placebo's
  correlation is below half of G's, this is stated next to G1-a.
- Reported next to G1-a: the same quantities without the five G0 bases (their data entered E2
  because G0-ii passed), and EVF on the three 6e20 bases alone.

## 8 E3 — frozen forecast from floor tiers only

All inputs come from B≤. Units: the 1,140 GSM8K test problems with k > 0. Fitting code
`src/rp_trend.py` (sha256 2d4e42d19cb88d9f45efb42606ed6e17c2755dd88a59ab6080ceb11912d0609a) fixes the point fit of the trend; the full E3 pipeline
(intervals, response, controls, forecast file) and its tests enter v1.x before the forecast is
written.

1. **Trend.** For each problem i, logit G_i = a_i + b_i · (x − 20), x = log10 of the tier's nominal
   compute (3e18 … 1e21), fitted on the ten ≤1e21 ladder tiers × 3 seeds (fitting range: all ten
   tiers; scale: logit; linear in x; fixed). Estimation: penalised quasi-binomial likelihood on cell
   counts (n·G_i successes of n samples; effective n = n/φ with φ the within-cell dispersion ratio
   (sample variance of g over the binomial variance) computed by `rp_trend.dispersion` over all
   ≤1e21 cells); population line unpenalised; per-problem deviations with
   Gaussian priors (τ_a, τ_b); joint MAP (`rp_trend.fit_hier`). (τ_a, τ_b) from τ_a ∈
   {0.25, 0.5, 1, 2, 4} × τ_b ∈ {0.05, 0.1, 0.2, 0.4, 0.8, 1.6} by forward validation inside the
   fitting range (fit ≤ 3e20, score quasi-binomial deviance on 6e20 and 1e21; ties → first in grid
   order). Intervals: parametric bootstrap of cells plus a model-error term σ_m: one Gaussian shift
   on logit G per (problem, target) draw, σ_m chosen on a grid of 0.05 steps as the smallest value
   giving ≥ 95% coverage of the per-problem 6e20 and 1e21 cells (jointly) under the ≤ 3e20 fit, and
   held constant in extrapolation distance. The model has no checkpoint-level random effect; in the
   backtest the constant σ_m gave coverage 0.87–0.94 at 1e22 and 0.74 at 1e23, so 1e23 intervals are
   known to be narrow.
2. **Response.** On all 51 B≤ bases fit, for t ∈ {0, 100}, logit p_i^(t)(B) = h_t(z_i(B)) + u_i,
   z = logit of smoothed G_i(B), by binomial likelihood on counts. At t = 0, z_i(B) is computed from
   samples 1–32 of the base readout and the counts from samples 33–64, so that G and the response do
   not share sampling noise; at t = 100, z uses all 64 base samples and the counts of the base's RL
   runs at the rule LR are pooled. h_t: monotone non-decreasing
   cubic I-spline in z, interior knots at the 20th, 40th, 60th and 80th percentiles of the distinct
   values of z among cells with G > 0 (a knot coinciding with another is dropped), boundary knots at
   the minimum and maximum of z, linear continuation beyond the boundary with the boundary slope.
   u_i: Gaussian per-problem intercepts; σ_u from {0.25, 0.5, 1, 2, 4} by 5-fold cross-validation
   over bases (folds by `random.Random(20261127)`, binomial deviance, ties → smaller σ_u). Report
   the share of logit Ĝ_i inside the boundary knots. Known bias: h is fitted on noisy observed z and
   applied to the noiseless trend value, which flattens h and biases forecasts of growth downward;
   the variant using trend-fitted z for ladder bases is reported.
3. **Forecast.** p̂_i^(t) = expit(h_t(logit Ĝ_i) + û_i). Checkpoint level = mean of p̂_i (reported
   with the OLS line of logit(mean G) on x). Intervals by joint propagation of the trend intervals
   and a bootstrap of h_t and u over bases.
4. **Control forecasts** (≤1e21 only, main protocol, same problems):
   - accuracy trend: `fit_hier` with the same τ rule on per-problem correct counts of the 30 ladder
     bases (t = 0) or their pooled post-RL counts (t = 100), extrapolated in x;
   - NLL_ms pipeline: steps 1–3 with z_i(B) replaced by NLL_ms_i(B): a Gaussian hierarchical linear
     trend in x with the same τ rule, and a monotone non-increasing response with the same knot rule
     on its distinct values;
   - M0: logit p_i = M0(loss, log N, log T) + u_i fitted on the 51 bases with σ_u as in step 2, loss
     extrapolated from the Delphi loss law fitted on ≤1e21 (the version with the measured loss of
     1e22/1e23 is report-only);
   - no growth: per problem, the raw pass rate pooled over the three 1e21 bases (t = 0) or their
     rule-LR RL runs (t = 100);
   - report-only: pass@64 extrapolation (checkpoint level); P3's hinted extrapolation refitted on
     P3's public ≤1e21 counts and scored on P3-protocol accuracy (D8).
5. **Freeze.** Write the forecast file, hash it and publish the hash (§13). Only then submit the
   main-protocol readout jobs of B_seal and the E3 RL jobs (1e22 orig with 2 RL seeds, 1e22 seed42
   and seed62746 with 1 each, 1e23 with 2). No main-protocol sample of B_seal exists before the hash
   is public.
6. **T4 (P4).** Per-problem error e_i(f) = (p̂_i − p_i)², p_i the raw pass rate: at t = 100 pooled
   over the RL runs of one pretraining seed, at t = 0 the sealed base readout; e_i is computed per
   pretraining seed and averaged over the tier's seeds with equal weight. A cell is won by G iff, for
   every main-protocol control c (accuracy trend, NLL_ms pipeline, M0 with extrapolated loss, no
   growth), the 95% problem-bootstrap interval (10,000 draws, seed 20261127) of mean_i[e_i(G) −
   e_i(c)] lies entirely below 0 (intersection–union test; no selection of a best control). The
   interval is conditional on the realised RL runs; the between-RL-seed spread of the cell mean is
   reported. **Primary cell: (1e22, t = 100) on the 917 problems outside P3's 256.** Reported with
   the same rule: (1e23, 100), (1e22, 0), (1e23, 0); the development subset (223 problems) and all
   1,140 problems; 95% interval coverage per cell; checkpoint-level error; the decomposition of each
   per-problem error into a trend term (Ĝ_i vs measured G_i) and a response term.

**Disclosure of prior exposure.** Before this preregistration we had seen, for 1e22 and 1e23:
(a) under the P3 protocol (T = 0.4): per-problem accuracy from P3's public counts (3 seeds, 29 hint
levels), and on our own samples (O_b, O16, G32) accuracy, G, p_der, exec and channel shares per
problem under rp-cert-1.1 (`s0/backtest/`, §14.1), plus milestone hit rates of wrong samples and
the on-route share of correct samples (HintProp G0a); (b) teacher-forced reference likelihoods on
P3's 256 problems from the LadderHint/HintProp forward passes, which do not depend on temperature;
(c) the public #6279 archive: per-problem zero-shot counts (T = 0.7, 128 samples) of base 1e22 on
all 1,319 test problems, its other base and mid-train evaluations (MATH-500, AIME24 pass@k), and
results after SFT and after RL from 1e22 mid-train→SFT starts (aggregates, with MATH-500/AIME24
output texts); (d) the public 1e23 Stage-E files: one greedy 5-shot output per test problem for a 1e23
mid-train→SFT model and four RL cells trained from it, on which we computed certificate readouts
(`s0/precheck_6279/findings.md` §3.3); (e) the published #6991 zero-RL curve of base 1e23 (MATH).
We have not seen any main-protocol (T = 1.0) sample of 1e22/1e23 and no result of this project's RL
recipe on any checkpoint.
The trend form (logit scale, all ten ≤1e21 tiers, linear in log10 C) was chosen in the project plan
after a pilot extrapolation that compared it with a log-linear form and a ≥ 9e19 fitting range
against the observed P3-protocol values of 1e22/1e23 (PLAN_v6 Table 2.6). The following were chosen
in S0 with the sample-level backtest visible: the logit link and binomial likelihood of the response
(D4), its spline, knots and σ_u grid; likelihood on counts instead of smoothed rates; the τ grid and
its forward-validation rule; a constant rather than distance-growing model-error term; nominal
rather than measured compute on the x axis; the per-problem mean as the checkpoint-level forecast;
and the set of control forecasts. In the backtest G's trend did not beat "no growth" at 1e22
on the orig seed (per-problem MAE 0.132 against 0.128) and beat it on the other two (0.118 against
0.138, 0.111 against 0.117), its per-problem ranking equalled that of the 1e21 fit (Spearman 0.633 against
0.631 on the orig seed), and its forecast ranked 1e22 accuracy worse than the accuracy and p_der
forecasts (§14.1); no detail was changed to reverse any of these. The 223 k > 0 problems of P3's 256
are the development subset of T4.

## 9 E4 — calibration under a data intervention

Start: final weights of 1e21 orig. Arms (document-aligned, equal token counts): R original
OpenWebMath documents with ≥ 3 exactly evaluable numeric equations; S the same documents with every
equation's result replaced by another equation's result from the same document (operands, operators
and all other text unchanged; execution layer corrupted); D the same documents with the sentences
containing evaluable equations deleted and filled to equal tokens with same-source replay text
(planning layer removed). Continued pretraining: 2B tokens per arm (1B arm + 1B replay from Delphi's
own pretraining mix: non-synthetic Nemotron-CC, starcoderdata, proof-pile-2), AdamW, 1% warm-up,
linear decay to 0, peak LR = 1/10 of the tier's pretraining peak, one data-order seed. The arm
builder enters v1.x before continued pretraining.

**G2 (manipulation check before E4 RL; stop-if-fail):** pairwise held-out replay BPB differences
≤ 0.005 bits/byte; on the 1,140 GSM8K test problems, G(R) − G(D) exceeds 3 paired problem-bootstrap
standard errors and the largest |ΔG| among the three 1e21 pretraining-seed pairs measured in E1;
exec_local(R) − exec_local(S) exceeds 3 paired standard errors and the largest |Δexec_local| among
the three 1e21 pretraining-seed pairs (chain exec reported).

**Freeze, then RL (3 arms × 2 RL seeds).** Mapping for every readout r ∈ {G} ∪ K⁺: the §8 step-2
model at the template level — logit acc_sym,post(B, t) = m_r(r_t(B)) + u_t over the (base, template)
units of all B≤ (step-100 counts, monotone I-spline with the §8 knot rule, template intercepts u_t,
σ_u as in §8) — and an arm's forecast is the mean over templates of the fitted rates at the arm's
measured r_t, with intervals by a bootstrap over bases. The fitting script enters v1.x before the
arms' readouts are computed; the forecasts are hashed and published before the arms' RL.
A gap's forecast interval is the percentile interval of the per-replicate difference of the two
arms' forecasts. **Criterion (P5):** both observed post-RL gaps R−S and R−D (mean over 2 RL seeds)
lie inside G's 95% forecast intervals; G's interval for R−S has half-width ≤ 1.96·σ̂_RL·√2 (σ̂_RL
from E2), so that this half is a test; G's summed absolute error over the two gaps is smaller than
every control's; and G's interval for R−D excludes 0.

## 10 E5 — calculator interface (report-only)

The model stops after writing `<<e=`; the environment evaluates e exactly and appends `v>>`; the
model continues. Exemplars are rewritten into tool format programmatically (the rewriter enters
v1.x before the first E5 sample). The certificate runs with interface = "calc" (only annotation
bodies count; the returned value is exact; no exec; unsup = correct but not the return value of a
supported call). Readouts on all 30 ≤1e21 ladder bases; RL (same recipe, environment in the loop) on
9e19, 3e20, 1e21 × 3 seeds, pair C ends, the three E4 arms, and 1e22 orig (+ a second RL seed on
1e21 orig; 16 runs). T1 (partial correlations only; EVF needs two-seed bases) and T2 on pair C and
same-tier seeds; the R−S gap under the calculator interface compared with E4's; on 1e22 a forecast by
the §8 pipeline with interface-specific trend and response, hashed and published before its RL.

## 11 Integrity rules

- **Blinding:** forecast files (E3, E4, E5) are hashed and published (§13) before the corresponding
  sealed readouts or RL jobs exist; analysis code never reads unfrozen result directories.
- **Output isolation:** every job writes to its own directory containing its job id; aggregation
  reads only shards with a completion marker and de-duplicates by marker.
- **Preemption:** a preempted job is resubmitted no earlier than 10 minutes after it ended, with a
  logged root cause, the checkpoint path and step resumed from, and a `_retryN` job-name suffix;
  after resume, step count, data cursor (the 64 prompt indices per step), learning rate and reward
  curve must be continuous, else the run is discarded and rerun.
- **Style drift after RL:** the parse share is reported next to every post-RL G. A run whose parse
  share at a save falls by more than 10 points below its step-0 value is flagged; its post-RL
  certificate readouts are reported but excluded from the E4/E5 mechanism readouts. No text
  normalisation is added in v1.
- **Code entering later:** code that does not exist at freeze enters v1.x with its sha256 before its
  first use on registered data — the reading sampler, the NLL_ms pass, the G_null assignment file
  and the aggregation that writes the G0 inputs before the first G0 job; the E2 analysis script
  before any E2 RL evaluation is read; the E3 pipeline before the forecast is written; the E4 arm
  builder and mapping script as in §9; the E5 rewriter before the first E5 sample.
- **Deviations:** any change to a frozen file after freezing creates v1.x with a dated changelog
  entry stating what changed, why, and what had been seen at that time; v1.x files are frozen and
  published the same way (§13).
- **Report-only items** (one appendix table): format-valid rate before/after RL; ρ(t), the unsup
  share among rewarded rollouts; direct p_ref; readout resolution (between-tier / within-tier
  variance on ≤1e21); G_null per tier; reachability take-off point; pretraining–RL iso-performance
  lines; cross-budget pairs; p_ref vs G at the deep floor (appendix splitting); the O_b development
  audit rates. There is no external Marin RL-zero readout to include (§14.3).

## 12 Frozen files

The authoritative list is `prereg/freeze_manifest.txt`; every file in it is hashed into
`prereg/FREEZE_SHA256SUMS` by `prereg/freeze.py`, and every nested SHA256SUMS listing in it is
verified line by line. The table groups the same files.

| File | Role |
|---|---|
| prereg/PREREG_v1.0.filled.md, prereg/PREREG_v1.0.md | this document, filled, and its template |
| prereg/fill_prereg.py, prereg/freeze.py, prereg/freeze_manifest.txt, prereg/publish_github.py, tests/test_freeze.py, tests/test_publish_github.py | freeze and publication mechanics |
| prereg/context/PLAN_v6_public.md, prereg/context/PROVENANCE.txt | the project plan cited in §0 and §8 |
| prereg/cert_spec.md, src/rp_cert.py, tests/test_cert.py | certificate rp-cert-1.1 |
| prereg/g0_analysis_spec.md, src/rp_g0_analyze.py, tests/test_g0_analyze.py, tests/sim_g0.py | G0 decision |
| src/rp_trend.py, tests/test_trend.py | E3 trend point fit |
| s0/data/SHA256SUMS, s0/data/tokenizer_sha256.txt | task data and tokenizer |
| s0/prompts/SHA256SUMS, src/rp_prompts.py | prefixes |
| s0/symbolic/SHA256SUMS, src/rp_symbolic.py | template tags and milestones |
| s0/milestones/gsm8k_test_milestones.jsonl, counts.json, build_milestones.py, SHA256SUMS | GSM8K test milestones and the 1,140 / 917 unit sets |
| s0/loss/loss_table.csv | M0 loss |
| s0/rl_recipe/SHA256SUMS | RL recipe files |
| s0/audit_v2/SHA256SUMS, guideline_zh.md, audit_v2_items.json, audit_v2_key.json, audit_v2_labels_template.json, exclusions.json, build_exclusions.py, build_audit_v2.py, score_audit_v2.py, page/index.html, page/audit_v2_page_data.json, tests/test_audit_score_v2.py | certificate gate (reserve batches, pools and cluster scripts through the listing) |
| s0/backtest/tables.md, s0/precheck_6279/findings.md | sources of §8's disclosure and §14 |
| cluster/grid_repos.txt | grid shapes |

## 13 Freeze record and publication

The public location is the GitHub repository `lixuan27/route-progress-prereg`. Publication of any
hash this document requires (the freeze listing, audit label files, forecast files, v1.x changes)
means a GitHub release of that repository whose description carries the hash, created before the
step it gates; the release's server-assigned creation time, not a commit date or a local clock, is
the timestamp. v1.0 is release `prereg-v1.0`; later hashes are posted as further releases by
`prereg/publish_github.py --release <tag> --file <path>`, which publishes the sha256 of the file, not
the file. The repository posts every file of `FREEZE_SHA256SUMS` except the audit answer key
(posted after the labels are scored). Files committed only through a nested listing are not posted:
the RL recipe files (`s0/rl_recipe/SHA256SUMS`; they contain cluster paths and are never posted
verbatim — a copy whose differences are only path and job-id substitutions may be posted with the
results), the audit reserve batches, pools and cluster scripts (`s0/audit_v2/SHA256SUMS`), the
GSM8K data and prompt files (`s0/data/SHA256SUMS`, `s0/prompts/SHA256SUMS`; public sources, rebuilt
by the posted generators), and the GSM-Symbolic derived files (`s0/symbolic/SHA256SUMS`; licence),
whose generator is posted.
`prereg/publish_github.py` performs the posting. The freeze record `prereg/FREEZE_RECORD.md` (not
hashed) keeps the sha256 of `FREEZE_SHA256SUMS`, the release URL and its timestamp, and later v1.x
entries.

## 14 S0 zero-GPU readings that informed this document (descriptive; P3 protocol; not registered results)

### 14.1 Sample-level backtest (`s0/backtest/tables.md`)
Samples: O_b (12 tiers, original seed, 2 per problem); O16 + G32 (6e20, 1e21, 1e22 × 3 seeds and
1e23; 48 per problem). 223 problems with k > 0.

| Tier | Samples | acc | mean G | G_null | p_der | exec |
|---|---|---|---|---|---|---|
| 3e18 | O_b | 0.000 | 0.002 | 0.000 | 0.000 | 0.346 |
| 9e19 | O_b | 0.007 | 0.040 | 0.005 | 0.000 | 0.061 |
| 1e21 | O_b | 0.016 | 0.094 | 0.006 | 0.009 | 0.370 |
| 6e20 | O16+G32, 3 seeds | 0.013 | 0.081 | 0.008 | 0.003 | 0.217 |
| 1e21 | O16+G32, 3 seeds | 0.015 | 0.092 | 0.008 | 0.005 | 0.313 |
| 1e22 | O16+G32, 3 seeds | 0.067 | 0.203 | 0.012 | 0.055 | 0.628 |
| 1e23 | O16+G32 | 0.241 | 0.374 | 0.012 | 0.217 | 0.799 |

Extrapolation from ≤1e21 only (fit B: O_b ten tiers + O16/G32 6e20 and 1e21, three seeds):

| Quantity | 1e22 forecast | 1e22 observed | 1e23 forecast | 1e23 observed |
|---|---|---|---|---|
| G, straight line | 0.304 | 0.197–0.214 | 0.639 | 0.374 |
| G, mean of per-problem forecasts | 0.224 | 0.197–0.214 | 0.419 | 0.374 |
| sample accuracy, straight line | 0.030 | 0.065–0.068 | 0.053 | 0.241 |
| P3 counts accuracy, straight line | 0.036 | 0.073–0.075 | 0.054 | 0.259 |

| Per-problem G forecast (fit B), target | MAE | MAE, no growth | Spearman | Spearman of the 1e21 fit | 95% coverage (with σ_m) |
|---|---|---|---|---|---|
| 1e22 orig | 0.132 | 0.128 | 0.633 | 0.631 | 0.870 |
| 1e22 seed42 | 0.118 | 0.138 | 0.708 | 0.705 | 0.897 |
| 1e22 seed62746 | 0.111 | 0.117 | 0.723 | 0.722 | 0.937 |
| 1e23 | 0.238 | 0.302 | 0.468 | 0.466 | 0.744 |

| Floor forecast of | ρ with 1e22 observed accuracy | ρ with 1e23 observed accuracy |
|---|---|---|
| G | 0.23–0.30 | 0.28 |
| accuracy | 0.36–0.44 | 0.17 |
| p_der | 0.39–0.43 | 0.29 |

### 14.2 Problem-level floor components (P3 counts, 256 problems)
Cuts: answer in the question (18 problems), in the exemplars (79), answer ≤ 12 (48); union 91.

| Share of correct answers on | 2e19 | 1e21 | 1e22 | 1e23 |
|---|---|---|---|---|
| answer-in-question problems (orig / seed42 / seed62746) | 0.83 / 0.84 / 0.78 | 0.26 / 0.20 / 0.19 | 0.055 / 0.055 / 0.056 | — |
| union of the three cuts (seeds pooled) | 0.99 | 0.67 | 0.46 | 0.41 |

### 14.3 Marin #6279 precheck and pre-emption check (`s0/precheck_6279/findings.md`)
- The public archive `penfever/delphi-rl-scaling-laws-6279-evals` (231 MB, sha256 = lfs.oid) holds,
  for 9 base tiers and 8 mid-trained tiers, 128 zero-shot GSM8K samples per problem (T = 0.7) as
  counts and extracted answers only, without text. The strict "####" rule gives 0 on every cell;
  only the last-number rule has signal. Its RL cells start from 1e22 mid-train → SFT; RL from a 1e23
  mid-train → SFT start is public separately (`laion/delphi-1e23-25b-stageE-rl-eval-artifacts`;
  certificate readouts in findings §3.3).
- Tier level (8 floor tiers, gain of mid-train→SFT over base→SFT on GSM8K): Spearman 1.00 for log
  compute, 0.99 for base zero-shot pass@128, 0.95 for G (from O_b), 0.49 for 5-shot accuracy; after
  removing the linear trend in log compute, G's residual correlation is −0.29 to −0.07.
- Problem level at 1e21 (223 problems; outcome = zero-shot last-number pass rate after math
  mid-training, not RL): partial Spearman of G given base pass rate, acc and p_der 0.147, 95%
  interval [0.02, 0.28]; ΔR² 0.016; G from another seed or from 6e20 gives 0.124–0.139.
- Pre-emption (Marin issues #6279, #6325, #6096, #6991, #8876, #11953; arXiv cs.LG, cs.CL, cs.AI,
  stat.ML listings 2026-11-01 to 11-27, 9,523 identifiers): no study reports per-checkpoint
  base→RL-zero gains on the Delphi ladder; #6325 (RL-zero launcher for 27 mid-train checkpoints) was
  closed unmerged on 2026-07-20; #6991 is one 1e23 zero-RL run without a ladder. Nearest papers:
  2611.02747, 2611.11260, 2611.14467, 2611.02574, 2611.13552 (none fills the gap).
