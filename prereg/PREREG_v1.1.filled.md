# Preregistration v1.1 — Route Progress Below the Floor

**Changelog and addendum to v1.0: the code that enters before the first G0 job, the protocol choices it fixes, and the departures found while wiring the frozen recipe**

- Status: version 1.1. `prereg/PREREG_v1.1.md` is the template; `prereg/fill_prereg_v11.py` fills every
  placeholder (file hashes from the files themselves, the numbers of the last engineering smoke from
  `prereg/v11_opsmoke_values.json`) and writes `prereg/PREREG_v1.1.filled.md`, the frozen document, which
  contains none. The frozen `prereg/freeze.py` of v1.0 is run with `--manifest prereg/freeze_manifest_v1.1.txt
  --sums prereg/FREEZE_SHA256SUMS_v1.1 --filled prereg/PREREG_v1.1.filled.md --template prereg/PREREG_v1.1.md`;
  it verifies every sha256 cited in the filled document and the nested listing of §1, then writes
  `prereg/FREEZE_SHA256SUMS_v1.1`. The sha256 of that listing is posted as release `prereg-v1.1` of the public
  repository (v1.0 §13) by `prereg/publish_v11.py`, together with the files of the listing that may be posted
  (§1, Publication); the release's server time is the time of the v1.1 freeze and is recorded in
  `prereg/FREEZE_RECORD.md`.
- Freeze procedure, in this order, each exit code read directly and written into `prereg/FREEZE_RECORD.md`.
  A = the four arguments above, always given together (the defaults of `prereg/freeze.py` are those of v1.0);
  `--force` and `--allow-dry-run-values` are never used in the project tree.

  | Step | Command (from the project root, `/usr/bin/python3 -I`) | Required |
  |---|---|---|
  | 1 | `prereg/freeze.py --root . --check` (the v1.0 listing) | exit 0 |
  | 2 | `prereg/fill_prereg_v11.py` | exit 0 |
  | 3 | `prereg/fill_prereg_v11.py --check` (the filled file is the fill of the values file as it is) | exit 0 |
  | 4 | `prereg/freeze.py --root . A --dry-run` | exit 0 |
  | 5 | `prereg/freeze.py --root . A` | exit 0 |
  | 6 | `prereg/freeze.py --root . A --check`, and step 1 again | exit 0, twice |

  Step 2 refuses, among its other checks, unless `ops/g0/g0_plan.json` evaluates the gate run's step 0 inside
  the gate wave, without waiting for the end of the gate's RL job (§4.1): this version describes that plan, and
  must not be frozen with a plan that lacks it.
  Step 3 is needed because `prereg/freeze.py` does not know where the smoke numbers of the filled document come
  from: it would accept a filled document whose numbers had been changed by hand. Step 3 is valid at the moment
  of the freeze only: it depends on `ops/v11/OP_SMOKE_RUNBOOK.md`, which is not a frozen file (its sha256 at
  the fill is recorded in `prereg/v11_opsmoke_values.json`, which is). After the freeze the check in force is
  step 6; a later correction of the runbook goes into a separate errata file. `prereg/publish_v11.py` repeats
  step 3 before it stages anything, so the runbook stays byte-identical until
  `prereg/publish_result_v1.1.json` is written.
- v1.0 stays in force. No file of the v1.0 listing is changed, and `prereg/freeze.py --check` on that listing
  still passes. The v1.0 listing, release `prereg-v1.0`:
  `prereg/FREEZE_SHA256SUMS`, sha256 dc5c2bfda392cf4c218a55d6100f404de8146aeaac1cf5d5ce515a571d7183b4. v1.1 overrides v1.0 only where a numbered item of
  §0.4 says so; everything else in v1.0, including every gate, test and prediction, is unchanged.
- Revision history (times from `date`, +08:00): 2026-11-28 16:2x working draft started by the main session
  (`ops/v11/PREREG_v1.1_draft.md`); 2026-11-29 04:3x this template drafted from the specs, work logs and smoke
  runbooks named in §5; 2026-11-29 04:55–05:05 revised after three reviews of the draft
  (`ops/v11/review_v11/`), before any number of smoke OP's GPU jobs existed; 2026-11-29 05:1x the two later
  decisions of the main session on the gate (§0.3) put in force, with the rule of §4.3 for the evaluation terms
  and the fill script's check of the plan, again before any number of smoke OP's GPU jobs existed; 2026-11-29
  05:19 the main session fixed the rules of `ops/v11/Q_TODO.md` items 6 to 11 (the gate's evaluation cost rule,
  the gate after a requeue, the E9 failure, the class of the fused kernel, the E4 check, the cap), still before
  any number of J1 was seen; 2026-11-29 07:05 smoke OP handed back (J1 to J3 done, J4 not started); 2026-11-29
  23:49 to 2026-11-30 package Q: the code follow-ups of that list were implemented and tested, and this template
  was rewritten where they change it (Status, §0.2 to §0.4, §1, §2.2, §3.5, §3.8, §3.10, §3.11, §4.1 to §4.5,
  §4.7, §5.4); 2026-11-30 02:04 to 02:5x the findings of the three reviews of package Q
  (`ops/v11/review_Q/`) were fixed in the code and in this template (Status, §0.2 to §0.4, §1, §3.10, §4.1 to
  §4.5, §4.7, §5.4); 2026-11-30 03:10 package Q deployed to the cluster (`cluster/rp_deploy.sh`, status ok);
  2026-11-30 03:51 to 03:55 J4 run on that code (§5.4); 2026-11-30 03:59 its numbers and the smoke totals
  entered into the values file, and the J4 note of §5.4 and this history brought up to date. The class of the fused kernel (§3.5) was read off the rule fixed at 05:19 after J1's
  numbers existed. The places of this version that rest on a number of smoke OP are: the result paragraph and
  the table of §3.5 (J1), the time-limit rule of §4.1 (the signal timing seen in J3), the two counts of §2.2 (taken from the rollout
  dumps of J2), the orientation paragraph of §4.3 (J2's extrapolation), and §5.4; the numbers of
  the tables go through the values file, and those written in the running text are listed in §5.4. The
  enforcement of the budget rule in §4.2 to §4.5 was completed on 2026-11-30 with J2's extrapolation known; it
  removes choices and adds none. 2026-11-30 04:36 to 04:4x the findings of the last review before the freeze
  (`ops/v11/review_v11_final/`) were fixed: in this template (Status, §0.2 to §0.4, §1, §2.8, §2.10, §3.5, §3.8,
  §3.10, §3.11, §4.1 to §4.5, §4.7, §5, §5.4), almost all of them statements that said more, or something else,
  than the code does; in the listing (`s0/rl_recipe/gpu_memory_plan.csv` added, §1); and in the publisher, which
  can now finish a publication whose release call failed after the push (§1) and says why its fill check failed. No file that a smoke job or J4 ran on
  the cluster was changed (the node-side listings are as deployed). 2026-11-30 05:10 the main session, after
  checking that pass, fixed four remaining wording points of the review's final check (R1, R3 to R5 in
  `ops/v11/review_v11_final/final_check_notes.md`) and its R2 case in the text: where a range error is written
  (§4.7), the retired QoS name in the publisher's test (§1, V27), whose total puts the 11-28 extrapolation over
  the cap (§4.3), the source of the page-cache observation (§4.3), and a release whose result file was not
  written (§1). No number and no rule changed. 2026-11-30 about 07:48 the user's answer on the publication set
  was entered in §0.3 and cited in §1.
- Section references of the form "§6 of v1.0" point into `prereg/PREREG_v1.0.filled.md`; a bare "§3" points
  into this document. "week-1 file" means `s0/rl_recipe/week1_engineering.yaml`, pinned by v1.0 through
  `s0/rl_recipe/SHA256SUMS`.

---

## 0 Scope, what had been seen, and the decisions behind this version

### 0.1 Scope

v1.1 does four things.

1. It enters the code and data that §11 of v1.0 ("Code entering later") and §3.1 of v1.0 require before the
   first G0 job: the reading sampler, the NLL_ms pass, the G_null assignment, the aggregation that writes the
   G0 inputs, the verl integration of the RL recipe, the job wrappers and the G0 plan, with the sha256 of each
   (§1), and the file hashes of the checkpoints.
2. It fixes the protocol choices that this code embodies and that v1.0 left open (§2).
3. It records the defects found in frozen recipe files while wiring them, the workaround for each, and the
   deliberate departures from the frozen recipe text, each classified as plumbing, speed switch or recipe (§3).
4. It fixes how G0 is executed: the order of the jobs, the budget projection and the one point at which the
   budget rule of §6 of v1.0 is applied, the QoS per job, and what happens on a stop (§4).

It adds no analysis, changes no gate criterion and no prediction, and decides nothing about the certificate:
the certificate decision enters v1.2 (§7).

### 0.2 What had been seen when this version was written

All work between the v1.0 freeze and this version was engineering work on the smoke checkpoint
`delphi-3e18-358Mparams-1.6Btokens`, which is not a registered base (§3.1 of v1.0), plus CPU work on files.

| Item | State at the time of writing |
|---|---|
| Main-protocol (T = 1.0) samples of a registered base | none exist |
| P3-protocol samples of a registered base drawn by this project after the v1.0 freeze | none |
| RL steps on a registered base | none |
| Registered bases, what was run on them | file hashing of the 56 checkpoint directories (CPU); the bf16 conversion of the five G0 bases by the frozen converter with its 4-prompt logit check, which compares f32 and bf16 logits on four P3 prompts and reads no answer (`s0/assets/bf16_conversions.json`). The numbers of that check (tensor statistics; the maximum logit difference and top-1 agreement between f32 and bf16 arithmetic) were read and are used in §3.12. Nothing else was run on a registered base |
| Smoke checkpoint: quantities read | throughput, wall time, GPU memory and utilisation; token-identity counts between redraws; sha256 of shards and canaries; logit and log-probability differences between engines and precisions (parity checks, including top-1 agreement between two engines on the same prompt); learning rate, step index, data indices and step seeds of the continuity records; gradient cosine and norm differences between two code paths; and, for the E4 check of 2026-11-30 (§2.2, departure V28), the stored response text (`output`) of the 12,288 rollout-dump lines of smoke OP's J2, from which two counts were taken: texts that re-encode and decode to themselves, and texts that hold U+FFFD (in total, per step, and before the first stop string) |
| Smoke checkpoint: termination and parsing counts | the number of samples ending by stop string, by length and by EOS, mean new tokens per sample, and one count with its denominator, hence a share, from the certificate's end-to-end run (records in which nothing was parsed and no answer line was found: 60,740 of 166,400; the runbook also holds this count per set). No correctness, g or channel value was computed from these records. These readings go beyond the list of §5 of v1.0 and the "no rate is read" of the week-1 file's E13 (departure V23) |
| Smoke checkpoint: quantities never read | reward, score, accuracy, pass rate, G, and any certificate quantity other than the one count above. The RL jobs wrote reward-bearing files (rollout dumps with a `score` key; verl's console lines in `train.log`; `rm_scores` inside step records); no tool of this project printed them and no monitoring read them. One tool opened the rollout dumps: the E4 check `cluster/rp_rl_e4_textcheck.py` (CPU job 608036, 2026-11-30) parsed their lines and kept the `output` key and any token-id key; the values of `score` and `gts` are dropped inside the JSON parser's pair hook, before an object that holds them is built, and were neither stored, counted nor printed. `train.log` is never read raw (§2.11) |
| Audit v2 labels (§4.2 of v1.0) | labelling was opened on the user's instruction ("开始标注", 2026-11-28). Checked on 2026-11-29 about 05:1x through the label store, as a count only: the shared label collection `labels_v2` holds 0 documents. Nothing has been scored; no rate of the audit has been printed; the answer key has not been opened. The count was not rechecked before the freeze of 2026-11-30 |
| G0 engine-mode and budget decisions | none recorded (`ops/g0/decisions.json` does not exist) |

The numbers of the engineering smokes that informed this document are summarised in §5 with their job ids.

### 0.3 Decisions of the user (verbatim)

| Date (+08) | Decision, verbatim | Consequence in this document |
|---|---|---|
| 2026-11-28 about 23:20, budget (option label) | "保持 100，超了就停" | the G0 cap stays 100 GPU-hours. The smoke tests count toward it (§6 of v1.0; S of §4.3). At the gate, a projection over the cap even without the droppable run is a stop that goes back to the user; after the gate, a projection over the cap pauses submissions and goes back to the user while the running jobs go on (the main session's reading, `ops/v11/O_SPEC_ADDENDUM.md` item 4; §4.4, §4.5; departure V2) |
| 2026-11-28 about 23:20, cards (option label) | "稳定卡优先，可用 overflow（推荐）" | per-job QoS: the stable QoS first, the preemptible one otherwise (§4.6; departure V1); GPU-hours lost to preemption count toward the cap (§4.7) |
| 2026-11-27; time of day not recorded | "确认，启动 S0" | — |
| 2026-11-27, before the v1.0 freeze; time of day not recorded | "继续推进。你可以直接在 lixuan27 的 github 上创建新仓库，预注册冻结后要公开发布" | the public location named in §13 of v1.0; what is posted for v1.1 is in §1 |
| 2026-11-28; time of day not recorded | "开始标注" | the audit v2 labelling of §0.2 |
| 2026-11-28; time of day not recorded | "继续高质量推进" | — |
| 2026-11-30 about 07:48, publication set (option label) | "可以，按默认发布" | the answer to the main session's question whether v1.1 is posted as §1 states it: 15 of the 44 files of the listing withheld (their sha256 posted), the other 29 posted, among them `prereg/publish_v11.py` and `tests/test_publish_v11.py` with the cluster identifiers in split form that §1 and V27 name; no redacted copies are prepared (§1) |

The four earlier instructions are quoted as the main session passed them on, with the dates it gave on
2026-11-29; their times of day and what each was an answer to are not recorded, so no further consequence is
stated for them here.

Decisions of the main session are cited by their identifiers in the specs: D-R1 to D-R5
(`ops/v11/R2_SPEC.md`), D-O1 to D-O4 (`ops/v11/O_SPEC.md`, `O_SPEC_ADDENDUM.md`), D-P1 to D-P3
(`ops/v11/P_SPEC.md`), and the later ones of 2026-11-29 below (`ops/v11/Q_TODO.md`).

| Later decision of the main session | State in this version |
|---|---|
| dynamic micro-batching is not adopted for G0 | in force (§3.6) |
| the budget rule is applied once, at the timing gate; a later overrun is a pause that goes to the user; no run is dropped after the gate | in force, and enforced by the submitter frozen here: once a job of step c is recorded it refuses a decision with another action, with or without a stated reason, and for every later batch it takes the recorded action instead of computing one; a recorded drop is not undone (§4.4, §4.5) |
| the gate run's step-0 evaluation is part of the gate wave, and its measured cost replaces the assumed evaluation term in the gate projection | in force (§4.1, §4.3); the plan frozen here holds that job, the submitter refuses a gate decision without the measured term, and the fill script refuses to fill this document unless the plan does this (Status) |
| the gate's evaluation cost rule (05:19, before any J1 number): the sacct GPU-hours of that evaluation are the 3.4B term; the 1.4B term is that value × 0.22 / 0.36; the engine start-up of the canary-only jobs is reported only | in force (§4.3). It replaces the rule with start-up terms that the draft of 05:1x had written; one rule, no number made by hand |
| a job that the scheduler restarts under its own job id resumes from the last save; the gate projection uses ten consecutive steps of one start of a job (05:19) | in force and in the code (§4.2, §4.7) |
| an E9 failure in mode bi: one redraw on a different node, then keep and flag; E9 gates no G0 analysis (05:19) | in force and in the code (§3.10) |
| the class of the fused kernel is decided by the rule of §3.5, fixed before J1 was read (05:19) | applied after J1: class R (§3.5) |
| the tool accepts a cap of exactly 100 GPU-hours for registered work and no other value (05:19) | in force and in the code (§4.3) |
| the E4 rollout-text check is made on the rollout dumps of smoke OP's J2 without reading a score (05:19) | made on 2026-11-30; result in §2.2 |

### 0.4 Numbered departures from v1.0

"Seen" refers to §0.2: **A** = nothing beyond S0 and CPU checks of code (no GPU output of this project);
**B** = the engineering outputs on the smoke checkpoint listed in §0.2, plus the conversion records of the
five G0 bases (tensor statistics and the four-prompt logit check that the week-1 file's E11 prescribes);
no other output on a registered base. **B+** marks the one item (V17) whose reason uses those conversion
records.
Class: P = plumbing (how something is run; what is computed is unchanged), S = speed switch (same
computation up to rounding, with the evidence stated), R = recipe (what is computed, or how v1.0's text is
read), X = execution and accounting of G0, I = integrity rule.

| # | Date | v1.0 says | v1.1 | Class | Reason | Seen | Detail |
|---|---|---|---|---|---|---|---|
| V1 | 2026-11-28 | §6: "stable cards only" | per job: the stable QoS when it has free GPUs at submission, else the preemptible QoS | X | the stable pool is 8 GPUs shared by a group; the user's decision (§0.3) | B | §4.6 |
| V2 | 2026-11-28, 11-29; enforcement 2026-11-30 (after J2's extrapolation of §5.4 existed) | §6: budget rule "if the 10-step timing projects > 100 GPU-hours" | the projection has the terms of §4.3 (smoke already spent, registered jobs so far, remainder); besides the 10 RL steps it uses the measured cost of the gate run's step-0 evaluation, run before the gate, for the two evaluation terms; the rule is applied once, at the timing gate; a later overrun pauses submissions and goes to the user; no run is dropped after the gate; over the cap also without the droppable run: stop, back to the user (§6 of v1.0 names no such branch; its "first" is read as this one run and no other) | X | §6 of v1.0 does not say when the rule applies or what the projection contains; the evaluation terms were otherwise estimates from the smoke checkpoint; the user's decision (§0.3) | B | §4.1–§4.5 |
| V3 | 2026-11-28; the RL part (a restart resumes) 2026-11-29 05:19 | §11: a preempted job is resubmitted no earlier than 10 minutes after it ended, with a root cause and a `_retryN` name | unchanged for every resubmission we make. If the scheduler itself restarts a preempted job under its job id, that restart is not a resubmission of ours: it is recorded with its restart count and its GPU-hours count, and the job continues. A reading job goes on with the shards that are left; an RL job resumes from its last save, or starts again at step 0 if it has none, in a job directory of its own | X | the site forces requeue on batch jobs of the account, so a preempted job comes back under its job id; a launcher that refused it would lose the allocation each time and leave the run to a resubmission by hand | B | §4.7 |
| V4 | 2026-11-28 | §5: "linear warm-up over 10 updates, then constant" | read as verl 0.9.1's schedule: update t uses lr · min(t − 1, 10) / 10 | R | this is what the pinned software does; nothing is changed | A | §3.2 |
| V5 | 2026-11-28 | §5 Seeds; week-1 file E8 (b): the same step drawn twice gives identical token ids for all 1,024 trajectories | the request seeds, prompts and data order of a redone step are identical; token identity of rollouts is not required | R | the rollout engine does not reproduce a step token for token | B | §3.9 |
| V6 | 2026-11-28, 11-29 | week-1 file E9: the step-0 export reproduces bit for bit the first 1,024 samples of the base conversion | exact identity in engine mode bi, both draws in that mode; in the fallback mode the tensor identity is the condition and the sample-identity count is recorded without a threshold; a failure in mode bi is redrawn once on another node, a second failure is kept and flagged, and E9 gates no G0 analysis (decided 2026-11-29 05:19, before any registered job) | R | in the engine's default mode two draws from identical weights differ | B | §3.10 |
| V7 | 2026-11-28 | §5 does not name the attention implementation of the actor and reference forward | `sdpa` | R | verl's default needs a package that is not installed | B | §3.4 |
| V8 | 2026-11-28, 11-29 | §5 does not name the log-probability kernel | verl's fused kernel, torch backend | R (the criterion for S of §3.5 is not met in one of its two columns) | adopted for cost: without the switch the measured step was 257.5 s (steps 2–6) against 55.0 s (steps 2–11). The forward log-probabilities are bit-identical in the engine's layout; the backward pass differs by more than twice the rerun noise in 1 − cosine | B | §3.5 |
| V9 | 2026-11-28 | `s0/rl_recipe/gpu_memory_plan.csv`: micro-batch per GPU | the largest divisor of 1024 / GPUs that is ≤ the table's value | P | verl refuses a micro-batch that does not divide a rank's share | B | §3.6 |
| V10 | 2026-11-28 | `s0/rl_recipe/rp_grpo_gsm8k.yaml` (frozen) | launcher overrides: the rollout log-prob micro-batch key (D1), the agent-loop registry entry (D8), per-job rollout dump directory, runtime node `rp_rt` | P | the frozen yaml cannot start as written | A (D1), B | §3.1, §3.3, §3.8 |
| V11 | 2026-11-28 | `s0/rl_recipe/rp_agent_loop.py`, `rp_ckpt.py` (frozen) | a subclass that changes the constructor only (D8); re-pinning and READY repair (D2); step records written by the trainer (D3) | P | frozen-file defects | A (D2, D3), B (D8) | §3.3, §3.7 |
| V12 | 2026-11-28 | — (environment) | `ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` handling; `device_id` passed to `init_process_group` | P | multi-GPU jobs cannot start otherwise | B | §3.8 |
| V13 | 2026-11-28, 11-29 | — | a watchdog and a start-up deadline can end a registered RL job; each start of a job has its own (§3.11) | X | a hung driver held a GPU until cancelled | B | §3.11 |
| V14 | 2026-11-28 | week-1 file `engineering_only`: outputs under `runs/rl/` and `runs/readout/` | also `runs/eval/<run>/` and `runs/nll/`; the canary registry under the stream's root | P | evaluation and NLL shards need their own trees | A | §2.9 |
| V15 | 2026-11-28 | §5 Evaluation: "the readout sampler (main protocol) on exported saves" | the same, in engine mode bi with a paired canary on two engines; eval request seeds extend rp-seed-v1 by one field; one shard budget | R | reproducibility and integrity of the sampled streams | B | §2.1, §2.4, §2.5 |
| V16 | 2026-11-28 | §4.3 G_null, NLL_ms: definitions | implementation details that the definitions leave open (own-V* collisions kept; digits-only marking; fallback location of results) | R | the definitions needed one reading | A | §2.2, §2.3 |
| V17 | 2026-11-28 | week-1 file E2: parity "comparable to the CPU bf16 check (max abs dlogit 0.16)" | compare with the model's own bf16-arithmetic values | R | 0.16 was measured on one small model and four prompts | B+ | §3.12 |
| V18 | 2026-11-28 | week-1 file E8 / E9: the step-0 export is removed after the step-0 evaluation; storage option per run | nothing is deleted without the user's confirmation; the last light save and the bf16 copies are kept until the G0 decision | X | a permanent deletion is the user's step | B | §6 |
| V19 | 2026-11-28 | week-1 file E12: every job starts with a 10-step measurement including "SM utilisation ≥ 60%" | the timing gate reads time and memory; utilisation is recorded, not gated | X | utilisation on shared nodes varied between jobs of the same configuration | B | §4.2 |
| V20 | 2026-11-28 | `tests/test_freeze.py` (frozen) | two of its tests fail by construction after the v1.0 freeze; `tests/test_freeze_v11.py` checks the frozen state | I | they assert that the v1.0 listing does not exist yet | A | §3.13 |
| V21 | 2026-11-28 | §6: decision script `src/rp_g0_analyze.py` | unchanged; it runs on the Mac on the two CSV files written on the cluster | P | the cluster environment has no scipy | A | §2.10 |
| V22 | 2026-11-29 | §11 Preemption: after a resume the "reward curve must be continuous" | the automated continuity check covers step count, data cursor, learning rate, scheduler updates and step seeds. Of the reward it reads only the per-step mean stored in the step record, to test that it is a number in [0, 1] and to list the redone steps whose two copies differ; no reward value is shown by the monitor or used for a decision; see §4.7 for the reward part | I | blindness of the tools during G0 | B | §4.7 |
| V23 | 2026-11-28 (readings); 2026-11-29 (numbered) | §5: the smoke tests "read only throughput, memory, resume continuity and step-0 sample identity"; week-1 file E13: certificate parsing end to end, "no rate is read" | the smokes also read: termination counts and mean new tokens; one certificate count with its denominator (nothing parsed and no answer line); gradient cosine and norm differences between two code paths; logit and log-probability differences between engines and precisions | I | each was needed to decide an engineering question (stop strings and length budget; that the certificate runs on real text; the fused kernel; parity, which the week-1 file's E2 asks for). None is a reward, a correctness value or a registered quantity; all are on the smoke checkpoint | B | §0.2, §5 |
| V24 | 2026-11-28 | week-1 file E12: "every job starts with a 10-step measurement"; "gpu_memory_plan.csv is replaced by the measured numbers" | every RL job records the timing and memory keys and, after its tenth step, writes a projection file; only the gate run's file, chosen by the rule of §4.2, is used for the budget decision (the submitter refuses a file of any other job). The table's micro-batch values are kept and used through the divisor rule of §3.6; they are not replaced by measured numbers | X | D-O3: one gate run gives the projection; the table's values are usable through the rule of §3.6, and no memory measurement at 1.4B or 3.4B exists before G0 | A | §3.6, §4.2 |
| V25 | 2026-11-28 | §11: the aggregation "de-duplicates by marker" | a duplicated shard is an error; only in mode bi are byte-identical duplicates accepted, and they are reported (D-R4) | I | a silent de-duplication would hide two writers on one stream | A | §2.5 |
| V26 | 2026-11-28; the redraw 2026-11-29 05:19 | §6: the list of G0 jobs | two job kinds are added that §6 of v1.0 does not list: the two canary-only jobs (§2.6) and one check-only draw per RL run for E9 (`rp_g0_identity`, §3.10), with at most one more draw for a run, the redraw of §3.10, when its comparison fails in mode bi. Both sample from a registered base at T = 1.0; the canary-only jobs write no shard, the check-only draw writes under `runs/eng/`; neither is scored or enters an analysis, and both count toward the budget | X | the engine-mode decision and the E9 comparison need them | B | §2.6, §3.10, §4.3 |
| V27 | 2026-11-29 23:49 to 2026-11-30 (package Q and its review) | §13: later hashes "are posted as further releases by `prereg/publish_github.py --release <tag> --file <path>`, which publishes the sha256 of the file, not the file"; "The repository posts every file of `FREEZE_SHA256SUMS` except the audit answer key", files committed only through a nested listing excepted | v1.1 is posted by a new script, `prereg/publish_v11.py`: it adds the files of the v1.1 listing to the existing repository as one commit and then creates release `prereg-v1.1` with the sha256 of the listing. 15 files that the listing names directly are not posted (§1): one for the licence of GSM-Symbolic, eleven because they hold cluster paths, three because they hold cluster identifiers (the cluster login name, the host alias, the scheduler account and QoS names, job names of other projects). Their sha256 are in the posted listing | I | the `--release` mode of v1.0's script posts a hash only, and v1.1 is a document with code that a reader should be able to read. §13 of v1.0 itself says of files with cluster paths that they are "never posted verbatim"; the same reason is applied to the cluster identifiers, which v1.0's posted files did not contain. The cost is stated: the code of the budget rule (`cluster/rp_g0_submit.py`, `rl/rp_runlib.py`) and the plan are public as hashes only at the freeze; copies whose differences are only name and path substitutions may be posted with the results. The publisher and its test hold the login name, the scheduler account, the host alias, two QoS names and a retired QoS name in split form and are posted (§1) | B | §1 |
| V28 | 2026-11-30 | week-1 file, E4: "confirm the text equals the reading text on 1,024 rollouts (EOS removed, nothing else)" | not confirmed as worded, and the first registered RL step does not wait for it: the rollout dumps hold no token ids, so the decode of the response ids cannot be compared with the stored text. Two substitute counts on the 12,288 rollouts of smoke OP's J2 are reported instead (§2.2) | R | the literal check needs the response ids, which verl 0.9.1 does not dump; dumping them would change a path of the frozen recipe. The reward's decode is the frozen recipe's and is unchanged; no registered readout uses it | B, and the `output` text of those dumps (§0.2) | §2.2, §5.4 |

Readings of points that v1.0 or the week-1 file leave open, fixed in the section named and not counted as
departures: the trigger of an evaluation is an `afterany` dependency on the job before it plus the hook's own
check of the save's READY marker, where the week-1 file's E9 names "a watcher (or `--dependency=afterok`)"; for
the gate run's step 0 the trigger is the READY marker of its step-0 export, while the RL job runs (§2.8, §4.1); "every save for E3 bases" of §5 of v1.0 (§2.8); the labels 0 and 1 of the two RL seeds (§2.1). One
decision of the main session was withdrawn before it was used: D-P3 named dynamic micro-batching among the
switches to adopt on evidence; it is not adopted (§3.6).

---

## 1 Files entering v1.x

Every file below is hashed into `prereg/FREEZE_SHA256SUMS_v1.1`; the authoritative list is
`prereg/freeze_manifest_v1.1.txt`. The filled document `prereg/PREREG_v1.1.filled.md` is in the listing too
and cannot state its own hash. `prereg/freeze.py` re-hashes every row of this table at the freeze and refuses
a row whose file is not in the manifest.

| File and role | sha256 |
|---|---|
| prereg/PREREG_v1.1.md (this document's template) | c8053873a14044dd02a69cbc7a513e8e6bc13edbc3083018a90039534879b3bd |
| prereg/fill_prereg_v11.py (fill script of this document) | 1c48daae1c33d830a13939955b8f185b4de22481d4b65c2dd4cdcda1efa24732 |
| prereg/v11_opsmoke_values.json (the numbers of smoke OP as typed from its runbook; input of the fill script) | 5a983a693b2031286a386f74da50415b1c8cedc572a97bccee635f270561cb0d |
| prereg/freeze_manifest_v1.1.txt (list of the files frozen by v1.1) | 4701ba71faa4e4c7991581418f12a57fbf08ecdaa2f496fbf8628a613380837b |
| tests/test_freeze_v11.py (checks of the frozen state (v1.0 listing against its posted hash; v1.1 listing)) | c38595f7762339f9ee585da895cf034ebbaaa47e276bb302ff315a87faaf520f |
| tests/test_fill_prereg_v11.py (tests of the fill script) | cc2534aecd3519541bb5f1667ab97e693b0e083d52488eca4b8a2efab8c992b4 |
| prereg/publish_v11.py (publisher of v1.1: stages the upload set, pre-publish scans, one added commit on the existing repository, release prereg-v1.1) | 196887749896ec3e60d2e22286f2b5f442fd4576b96dd574840e5a482eb37665 |
| tests/test_publish_v11.py (tests of that publisher against a fake API and a local repository) | 83696b741fcabf2c584fabda0b849b259dbbfcf86f935bbea2ad17423fc3828d |
| s0/data/checkpoint_sha256.txt (file hashes of the 56 checkpoint directories (v1.0 section 3.1)) | 2af436f58ef0cc23e9a737285a5651c58c404956a4617a8dbe5b33bec69a8062 |
| s0/assets/bf16_conversions.json (bf16 conversion records of seven checkpoints: the smoke checkpoint, the five G0 bases, and delphi-3e18-447Mparams-1.2Btokens as made by an earlier converter revision, the source of the 0.16 of section 3.12 (CONVERT.json and shard hashes, logit checks)) | 3cbb7d7ee7fd768545627f0705539f1833a71d00c07515c136b05039331fb126 |
| src/rp_readout.py (reading sampler: readout and evaluation modes, engine modes, canaries, weight check, stream lock (rp-readout-1.2)) | 80f2aca03998885e06c545efd934566e3d141f28207fd8137753bf793d7eeb91 |
| src/rp_nll_ms.py (teacher-forced NLL_ms pass) | febb297987303becb0c19b6f871cdc1fd84a145af23bcc9d1d586de72f078fd6 |
| src/rp_gnull.py (G_null assignment generator and scoring helper) | 570f6f21db3f76f5b18a8ee98d18aea15eb126dfa5d7d545041c8b6bb0156d07 |
| src/rp_aggregate_g0.py (aggregation that writes the two G0 input files) | edf34bbfb0594698df3cb1a33e63dc0ff0269405bcd81dc250c63a0caf0f5fed |
| src/rp_cert_decision.py (writes the certificate-decision file from the scorer's output (used for v1.2)) | 36b7b2ab0a0a3b7cea90555153a9ef83f55288135895fb98ab645cd8ed67a827 |
| cluster/rp_readout_job.sh (readout job body) | 7d79b2bd6aa701d58cbd291d1086c611f764a17e1156cc40d5f71d05526cf106 |
| s0/gnull/gnull_gsm8k_test.json (G_null assignment, 1,140 GSM8K test units) | 1fe866f94a6108af91aac9076dabdf837dfe0764a0f1be9d8f48b2be8f58e084 |
| s0/gnull/gnull_symbolic.json (G_null assignment, 4,702 instance units) | d957484362c5a7b778ab9831acf390f5003c5072eef3949b393f7556afb4913f |
| s0/gnull/SHA256SUMS (nested listing: the two assignment files and the reading code) | 47eb462dd99895d6d4f7c1b6dcef9c079f40be6dcef145f7f958134e0c77ea0d |
| rl/rp_trainer.py (verl 0.9.1 trainer wrapper: recipe invariants, step records, light saves, stop request, projection file) | ed2a563c37a480ccfae49dfbd68884c6035fabd81665ca84b0080eff9f1e224e |
| rl/rp_runlib.py (launch plan, overrides, micro-batch rule, continuity check, watchdog, projection formula) | b5527fabdfe9a337c0579875cee95fd396ce2c63c04450f07f3497d4b8b7714c |
| rl/launch_rl.sh (launcher of one RL job) | be761cdf31b0d12e58f490179a16a14560d384dcce17e0526e589363c61d13f3 |
| rl/rp_eval_hook.py (evaluation of saves: CPU stage, GPU stage, marker stage, E9 check) | 17aa9632bc181a48917cbf630a0b5072097706412d115acfb87a5ec2a315aa6c |
| rl/rp_preflight.py (all-reduce preflight) | 5a441ec3367f1b1e2e06d12fcbb7d56ecfc0d8e093ce6846e2e71b378284c298 |
| rl/rp_agent_loop_rt.py (constructor-only subclass of the frozen agent loop (D8)) | 36183aa0f34f9b8196d73b9a70626c1eaf0cfe858ae54a1ab73694149a2c25e6 |
| rl/config/rp_agent_loops_rt.yaml (registry entry of that subclass) | ba5c956de337a39009cdc20358d209d837e54dec370a11b8bb2f95107b1de702 |
| rl/SHA256SUMS.rl (node-side listing of rl/ in the cluster layout) | bd2420bb56b8a3bcaa5911e3a0e227bba1eac364e15fce6a772fdd773b6a67d1 |
| s0/rl_recipe/gpu_memory_plan.csv (GPUs and micro-batch per width; rl/gpu_memory_plan.csv on the cluster; not in any v1.0 listing) | a19cc41f584ff14c9a0ec73c74aff76984fdc7239c3c1fe29b5e0174b175ce4a |
| cluster/sbatch/rp_g0_readout.sbatch (registered wrapper for readout, evaluation, NLL and canary-only jobs) | ca82af5015d6ef474da3b46ba14eb080d566bbb3929a03b59ef637954639884a |
| cluster/sbatch/rp_g0_rl.sbatch (registered wrapper for RL jobs) | 288cf2f9b88ebf251eeab22bd3b56185e58d5ad161d67f59bc60f521715683a8 |
| cluster/sbatch/rp_eval_cpu.sbatch (wrapper of the CPU stages of an evaluation) | 8159585c0ddbf44387ad61494787a58d18f999d423c2dcc9932339f657ebf56b |
| cluster/sbatch/rp_g0_SHA256SUMS (node-side listing of the three wrappers and the reading code) | 0def58c820c62108c77ab76b0c7bc3564dbe6e6546aad611e203b2987a095348 |
| ops/g0/g0_plan.json (machine-readable plan of the G0 jobs (rp-g0-plan-3)) | 0c215ab1902b9467722d0ddea11bdf835e4081c9d01cca6511e43494bd953a04 |
| cluster/rp_g0_submit.py (plan builder, checklist, budget accounting and decisions; writes sbatch lines, never submits) | 6718daaec61c41abbfebd6434060c24bdbae3d5dceaf5f784d094e731116ff95 |
| cluster/rp_g0_monitor.py (blind monitor (whitelisted keys only)) | 22f95112028c6b628395d4df11b124b8b91a2e39e702dc3e2b80a4df280105c1 |
| cluster/rp_deploy.sh (deploy helper (refuses while a job that uses the files is queued or running)) | 1d49df98f7657d8d53815fad20b28858f0510cd41d82d95f01f332c5666f8036 |
| cluster/rp_rl_e4_textcheck.py (the E4 text check of section 2.2 on rollout dumps: stored text and token ids only, counts only) | 7489657cb1ce6ef7dbeffa1b017749b731f34601d61aa554c3b37ab64a449db2 |
| tests/test_readout_pipeline.py (tests of the reading code) | 533588c487445b32ff88295c8b37700ba7748fdef3b0b1b9ee828627e4131dfb |
| tests/test_rl_integration.py (tests of the verl integration) | ad4f47dabc4b5c0193b050e0214d7bebee0d8454b8669c8ea68ffaf8a8256312 |
| tests/test_cert_decision.py (tests of the certificate-decision writer) | 6050f067a2af01b455f8ab4756c5df6999baaa4a4b50313abedeb7ecf1e6431b |
| tests/test_o_package.py (tests of the plan, submitter, monitor and deploy helper) | 411d2620c396e6d0fe156ad1489ebe556432e30eb3de32a40ca2f4a67116c8f5 |
| tests/test_p_package.py (tests of the watchdog, record-only canaries, budget accounting) | d08f80736337557c7320ee9d2c16ba712b3fdba32471895f8acfce653913f0ba |
| tests/test_q_package.py (tests of the gate wave, the single budget decision, the cap, restarts of a job, time limits, the E9 redraw, the E4 check) | 624f03d5c47caf9b3861650fc219bba7df218d43bd39d2842211a051a7c9be9b |

Notes on the listings.

- `s0/gnull/SHA256SUMS` is a nested listing in the sense of `prereg/freeze.py` rule 5 and is verified line by
  line at the freeze; it names the two assignment files and the reading code they were built with.
- `rl/SHA256SUMS.rl` and `cluster/sbatch/rp_g0_SHA256SUMS` are listings in the cluster's layout, checked on
  the compute node by every job before anything runs. `prereg/freeze.py` does not treat them as nested
  listings (their names differ), so every file they name is a row of the table, except the nine recipe files
  that `rl/SHA256SUMS.rl` lists under their cluster names (`rp_agent_loop.py`, `rp_ckpt.py`, `rp_seed.py`,
  `rp_stop.py`, `rp_reward_gsm8k.py`, `lr_table.csv`, `gpu_memory_plan.csv`, `config/rp_grpo_gsm8k.yaml`,
  `config/rp_agent_loops.yaml`): eight of them are copies of files pinned by v1.0 through
  `s0/rl_recipe/SHA256SUMS`, with the same sha256; the ninth, `gpu_memory_plan.csv`, was in no listing of v1.0
  and is a row of the table above (`s0/rl_recipe/gpu_memory_plan.csv`). `src/rp_cert.py` in the second listing is the v1.0 file. The lines of these two
  listings are verified against the files by the fill script at the fill, not by `prereg/freeze.py`; the
  v1.0 files they name are held by the v1.0 listing, which is why the freeze procedure checks the v1.0
  listing before and after (steps 1 and 6 of the Status section).
- `ops/g0/g0_plan.json` is the machine-readable plan of the G0 jobs (its field `n_jobs` gives their number).
  `ops/g0/G0_PLAN.md` describes it and is not frozen; where the two or this document differ, this document and
  then the JSON plan hold. The fill script checks one property of the plan against this document: the gate
  run's step-0 evaluation of §4.1.
- Engineering tools used only in the smokes (the bench, the smoke wrappers, the inspection scripts) are not
  frozen; they touch no registered data.
- Publication (§13 of v1.0; the user's instruction of 2026-11-27 and the user's answer of 2026-11-30 on the
  publication set, §0.3). `prereg/publish_v11.py` adds the
  files of `prereg/FREEZE_SHA256SUMS_v1.1` to the existing public repository as one new commit and then creates
  release `prereg-v1.1`, whose description carries the sha256 of that listing; the release's server time is the
  time of the freeze. The commit also holds the listing itself and one file that the script generates and that
  is not in the listing, `README_v1.1.md`: it states the sha256 of the listing and names the files that are not
  posted, with the reason for each. It changes nothing of v1.0: the commit only adds files, and it is refused if a path of v1.1
  exists there with another content or if the repository's v1.0 listing is not the one posted. The frozen
  `prereg/publish_github.py` of v1.0 is not used for this and is unchanged: its `--publish` creates a
  repository and refuses an existing one, and its `--release` works on the existing repository but posts only
  the sha256 of a file, not the file (departure V27).
- Files of the listing that are NOT posted (their sha256 is in the listing; the script refuses to run if one
  of these names is not in the listing, and refuses any other staged file that holds a cluster path or a cluster identifier):

  | Not posted | Reason |
  |---|---|
  | `s0/gnull/gnull_symbolic.json` | it holds milestone values of GSM-Symbolic instances (licence, as for the GSM-Symbolic derived files of §13 of v1.0); `src/rp_gnull.py`, which is posted, regenerates it |
  | `rl/rp_runlib.py`, `rl/launch_rl.sh`, `cluster/rp_readout_job.sh`, `cluster/rp_deploy.sh`, `cluster/rp_rl_e4_textcheck.py`, `cluster/sbatch/rp_g0_readout.sbatch`, `cluster/sbatch/rp_g0_rl.sbatch`, `cluster/sbatch/rp_eval_cpu.sbatch`, `ops/g0/g0_plan.json`, `s0/assets/bf16_conversions.json`, `tests/test_readout_pipeline.py` | they contain cluster paths and are never posted verbatim, as §13 of v1.0 says for the recipe files; a copy whose differences are only path substitutions may be posted with the results |
  | `cluster/rp_g0_submit.py`, `tests/test_o_package.py`, `tests/test_p_package.py` | they contain cluster identifiers (the cluster login name, the host alias, the scheduler account and QoS names, job names of other projects), which no posted file of v1.0 contains; the rule of §13 of v1.0 for cluster paths is applied to them, and a copy whose differences are only substitutions of these names may be posted with the results |

  The audit answer key of v1.0 is not in the v1.1 listing and stays withheld as v1.0 says.
- Before anything is contacted the script builds the exact upload set in a directory (`--stage DIR` does only
  this) and refuses on: a staged copy that differs from its listed sha256; a label, key or credential file
  name; a hit of its secrets scan (token formats, private keys, quoted credential assignments); any e-mail
  address other than the two no-reply forms of the commit; a cluster path; the cluster login name, host alias,
  scheduler account or a QoS name. It also refuses to stage a tree whose values file does not say
  `"dry_run": false` or whose filled document fails `fill_prereg_v11.py --check`, so a copy frozen from dummy
  values in a rehearsal cannot be posted. One node name stands in a comment of `src/rp_readout.py`, which is
  posted; node names are not scanned. The publisher `prereg/publish_v11.py` and its test `tests/test_publish_v11.py`,
  both posted, hold the login name, the scheduler account, the host alias, two QoS names and a third, retired
  QoS name in concatenated form, because the scan has to name what it refuses; the scan does not match them by
  construction, and a reader can reassemble them. The credential comes from the Mac's
  keychain as in v1.0 and is never printed. The script writes `prereg/publish_result_v1.1.json` once the release exists. If the release call fails after
  the push, the same command is run again: it finds the pushed commit, creates the release on it and writes the
  file; the file is never written by hand. If the release exists but the file was not written (the answer to
  the release call was lost), the script refuses; that case goes to the user and is recorded in
  `prereg/FREEZE_RECORD.md`, still without writing the file by hand. Its content is
  copied into `prereg/FREEZE_RECORD.md`, and the submitter refuses every line of G0 without it (§4.1). The publisher is run only on the user's explicit word.

---

## 2 Protocol choices fixed by the new code

### 2.1 Seeds and the shard budget

All seeds belong to the frozen family rp-seed-v1: h63(tag) = the first 8 bytes of sha256(tag), big-endian,
lowest 63 bits. One engine request is made per sample (n = 1), each with its own seed.

| Use | Seed |
|---|---|
| readout, request | h63("readout:{base}:{set}:{unit_id}:{sample_index}") |
| readout, recorded sampler seed of a (base, set) | h63("readout:{base}:{set}") |
| evaluation, sampler seed (frozen) | eval_seed(run, step) = h63("eval:{run}:{step}") |
| evaluation, shard seed (frozen) | eval_shard_seed(run, step, K) = h63("eval:{run}:{step}:{K}") |
| evaluation, request (extension by one field) | h63("eval:{run}:{step}:{K}:{pos}"), pos = position of the request in its shard |
| canary, request | h63("canary:{model_fingerprint}:{unit_id}:{k}") |

K = shard index + 0 for `sym_instances`, + 10000 for `sym_originals`, + 20000 for `gsm8k_test`, so the sets of
one evaluation never share a seed. The prefixes "readout:", "eval:" and "canary:" differ from each other and
from the rollout tags of the recipe, which start with a digit. The evaluation job asserts that its seed
differs from the sampler seed of the base readout of the same base and from every other run's step-0 seed.

Because evaluation request seeds depend on how units are cut into shards, the shard plan is part of the
protocol. **The shard token budget is 3,000,000 token-equivalents (samples × 512 + prompt tokens) for every
G0 stream**: base readouts, RL-save evaluations and the NLL pass, for every base. The value is in the
protocol record of every shard; the code refuses to mix plans within a stream, and the aggregator requires
one budget over the sets of a (run, step) and over all G0 streams. The value was chosen on the smoke timing
with the less favourable scaling (by matmul weights): a worst-case shard at 3.4B, with every sample at 512
tokens, is projected at 1,121 s, under the 20 minutes of the week-1 file.

RL seed labels are 0 and 1 (v1.0 fixes "2 RL seeds", not their labels). Run names are
`<base>__lrx1__s<rl_seed>`.

### 2.2 Decoded text, NLL_ms backend and math positions

- **Text.** `text` is vLLM's detokenisation with `skip_special_tokens = True`, cut at the first stop string;
  this is the text that the certificate and every readout and evaluation read. `token_ids` are stored in
  full. On 25,088 smoke samples the text equalled the tokenizer's own decode for all but 5; those 5 end by
  length inside an incomplete UTF-8 sequence, which the tokenizer renders as U+FFFD and vLLM's detokeniser
  drops. Nothing is normalised. The reward inside RL is computed on another decode: verl decodes the
  response with the tokenizer (`skip_special_tokens = True`) before it calls the frozen reward function. The
  two decodes can differ in the case just named (5 of 25,088 on the smoke checkpoint). The week-1 file's E4
  asks to confirm on 1,024 rollouts that the reward's text equals the reading text. What was done, on
  2026-11-30, on the 12 rollout dumps of smoke OP's J2 (12,288 rollouts of the smoke checkpoint; CPU job
  608036; `cluster/rp_rl_e4_textcheck.py`, which keeps only the stored response text and token ids of a dump
  line and never a score): the dumps hold no token ids — verl 0.9.1 stores the tokenizer's decode of the
  response and nothing else — so "decode of the response ids against the stored text" cannot be evaluated
  from a dump, and E4 as the week-1 file words it stays **not confirmed**. Counted instead: the stored text is
  a fixed point of the tokenizer for all 12,288 rollouts (re-encoding and decoding gives it back), and 54 of
  the 12,288 contain U+FFFD, all 54 before the first stop string. Those 54 are the rollouts of the class in
  which the reward's text and the reading text can differ; whether the difference touched a reward in any of
  them was not looked at (that would read a score). The reward's decode is the frozen recipe's and is not
  changed; the registered readouts never use it.
- **NLL_ms backend.** `hf` (transformers forward on the bf16 conversion, length-sorted batches of 4) for
  every (base, set); backends are never mixed, and the aggregator asserts one backend over all bases and sets.
  On the smoke checkpoint the `hf` and `vllm` backends differed per unit by bf16 noise (§5.1), and each
  reproduced itself exactly between two jobs on two nodes. A duplicated shard of the NLL stream is an error.
- **Math positions** (§4.3 of v1.0). (a) For an annotated step the written result is the literal right after
  `>>`. (b) Reference solutions without a usable annotation (18 GSM8K test problems; 150 instances of
  templates 2, 34 and 85) use the certificate's fallback branch to locate equation results. (c) Only digit
  characters are marked; commas, decimal points and minus signs are not.

### 2.3 G_null

Per-unit generator `random.Random(int.from_bytes(sha256("gnull:20261127:" + unit_id)[:8], "big"))`; foreign
milestone sets are drawn as in §4.3 of v1.0; a foreign milestone inside the unit's Q ∪ X (value or absolute
value) is removed, and an emptied set is replaced by the next draw. A foreign milestone that coincides with
the unit's own V* is kept, because v1.0 removes only Q ∪ X; the number of sets in which this happens (GSM8K
228 of 5,700; instances 473 of 23,510) is reported with G_null. The assignment files are in §1 (1,140 GSM8K
units; 4,702 instance units).

### 2.4 Engine mode

Every G0 readout and every RL-save evaluation runs in **mode bi** (batch-invariant), defined exactly as:

| Setting | bi (registered) | normal (fallback of §2.6 only) |
|---|---|---|
| `VLLM_BATCH_INVARIANT` | 1 | 0 |
| `TORCHINDUCTOR_DETERMINISTIC` | 1 | 0 |
| Inductor options passed through vLLM's compilation config | `deterministic = True`, `combo_kernels = False`, `benchmark_combo_kernel = False` | vLLM's defaults |
| `VLLM_USE_FLASHINFER_SAMPLER` | 0 | 0 |
| attention backend | `FLASH_ATTN`, set explicitly | the same |
| `max_num_seqs`, `gpu_memory_utilization`, prefix caching | 256, 0.90, on | the same |
| dtype, tensor-parallel size, maximum model length | bf16, 1, 2,048 | the same |

Every other inherited variable with the prefix `VLLM_`, `TORCHINDUCTOR_`, `CUBLAS`, `TORCHDYNAMO_`,
`TORCH_COMPILE_` or `TRITON_`, and `NVIDIA_TF32_OVERRIDE`, is removed before the engine starts unless it is
on the code's allow-list of cache, socket, telemetry and tool-chain paths; the code asserts after the start
that the mode's three variables still hold. The mode, these values, the versions of vllm, torch, transformers
and triton, the shard budget and the GPU product are in the protocol record of every shard, hence in its
`protocol_sha256`; a stream never mixes them, and the aggregator requires one engine block over all sample
streams of G0.

Why the two Inductor compile options are needed with the deterministic flag: with the Inductor backend the
RMSNorm reductions are compiled by Inductor and do not go through vLLM's batch-invariant kernel; Inductor
may otherwise keep several Triton configurations for a reduction and pick one by on-device timing. The
deterministic mode leaves one configuration per reduction kernel, and vLLM's default of benchmarked combined
kernels would raise an error under it. This was established by reading the installed code and then run on
GPUs (§5.3). It is established on the smoke checkpoint (hidden size 896) only; the canary-only jobs of §2.6
are the first run at hidden sizes 1,792 and 2,560.

**GPU product.** Every G0 job runs on NVIDIA H200 cards (gres type pinned; the wrapper refuses a job in
which any visible GPU reports another product name).

### 2.5 Canaries, weight check, GPU identity

- **Canary.** The first 32 units of the plan's first set × 4 canary seeds, T = 1.0, at most 64 new tokens,
  all 128 requests in one generate call; its hash is the sha256 of the canonical JSON of
  [(unit_id, k, seed, token_ids)]. Every engine draws it before its first shard (pre), again after the samples
  of every shard and before that shard's data file and marker are written (post), and once more after its
  last shard. A job ended by SIGTERM therefore leaves no marker whose samples were not followed by a canary
  of the same engine. Canary outputs are used for these identity hashes only: they are never scored and
  never enter an analysis, on a registered base or elsewhere.
- **Registered readout and evaluation jobs use two engines on two GPUs** with readable, pairwise different
  GPU UUIDs. No shard is written by an engine whose pre-canary has not been checked. (The NLL pass runs no
  sampling engine and has no canary; it is covered by the weight check and by its exact reproducibility,
  §2.2.)
- **Rule in mode bi: exact.** The two pre-canaries must have the same sha256, and the same sha256 as the
  reference of the per-model registry if one exists; a reference is established when two engines on two GPU
  UUIDs agree. A disagreement writes no shard, keeps the node's compile caches as diagnostics and exits 42.
  A post-canary that differs from the engine's pre-canary: the shard just drawn is not written, the
  engine's earlier markers of that job are renamed `.suspect` and not counted, exit 43.
- **Revocation.** The registry is append-only. A reference that must not be used (for example one
  established by a pair that later proved to deviate) is withdrawn by a `revoke` record written by the main
  session with a reason; every shard whose pre-canary decision rested on it is redrawn; the aggregate
  manifest lists every revocation.
- **Aggregation.** A counted shard needs a passing pre-canary decision of at least two engines on different
  UUIDs for its model, and the passing post-canary record of its own sequence number. A shard whose post
  record is missing from the registry is refused unless the main session accepts that one engine with a
  written reason, which the manifest keeps. Such an acceptance is made before any G0 stream is aggregated;
  its reason may rest only on the job's own records (how the scheduler ended it, the registry, the markers)
  and never on the content of the shard; each one is reported with G0. Duplicate shards are an error, except that in mode bi
  byte-identical duplicates are accepted and reported.
- **Weight check.** Before an engine starts, on the compute node, every weight file of the bf16 directory is
  hashed and compared with the `CONVERT.json` record of the frozen converter; a mismatch or a missing record
  refuses the job. The per-file result is in the marker. `s0/assets/bf16_conversions.json` (§1) holds the
  `CONVERT.json` and shard hashes of the five G0 bases.
- **GPU identity and health.** Before the engine starts and at the end, the marker and the canary record
  take from nvidia-smi: UUID, serial, PCI bus id, product, driver, vbios, corrected and uncorrected ECC
  counts (volatile and aggregate), remapped rows, temperature, power, and the throttle reasons. These are
  records; only an unreadable UUID or a wrong product refuses a registered job.

### 2.6 The first registered jobs and the pre-declared fallback

The first registered jobs are two canary-only jobs (no shard is written): the 3.4B base 1e21 orig and the
1.4B base (pair C small end), two engines each, in mode bi.

- If for either architecture the bi canaries disagree on two attempts on two different nodes, **every** G0
  readout and evaluation stream uses mode normal. The decision rests on canary token ids only, is taken
  before any G0 shard exists, and is written down once (`ops/g0/decisions.json`); the submitter refuses a
  job whose mode differs from it. No other route leads to mode normal. In particular a bi engine that does
  not start or compile at hidden size 1,792 or 2,560 (a failure that is not a canary disagreement) does not
  lead to mode normal: G0 pauses and the case enters a v1.x.
- How the decision is recorded: the main session types the mode into the submitter from the canary registry
  records of the two jobs. The tool checks only that both canary-only jobs are recorded; it does not read
  their result, and it would accept a different later value given with a reason. The rule above is therefore
  a rule of this document: the registry records of the two jobs are reported with G0 next to the recorded
  mode, and the mode is not changed once a G0 shard exists.
- After that point a canary failure in mode bi is treated as a hardware or engine fault: the job is retried
  on another node under the resubmission rule; a second failure for the same model on a different node stops
  the G0 readouts and goes to the main session. What may follow is limited to: finding and repairing the
  cause and retrying under the resubmission rule, and revoking a reference (§2.5). The mode is not changed to
  normal, and anything else enters a v1.x first.

**What the fallback protects, stated plainly.** In mode normal the canaries are drawn and recorded but gate
nothing: no job ends because of a normal-mode identity count, and the decision's result is `record_only`.
The reason is a measurement on the smoke checkpoint (§5.3), in two different conditions that must not be
mixed:

| Condition | Comparison | Identical of 128 |
|---|---|---|
| real canary: one call of 128 requests, alone, on a cold engine (pre) or after a shard (post) | two healthy normal-mode engines, pre against pre (2 comparisons) | 116, 119 |
| real canary | one healthy normal-mode engine, post against its own pre (5 comparisons) | 106–111 |
| blocks of 128 cut out of steady-state shards | healthy normal-mode engines against each other (480 blocks) | 128 in every block |
| blocks of 128 cut out of steady-state shards | the one engine known to deviate against healthy normal-mode engines (192 blocks) | 96–109 |

The canary as designed is the first two rows: a healthy engine reaches there only what the deviating engine
reached in steady state, so the identity count of the canary as designed cannot gate (the value 118
proposed earlier from the steady-state blocks is kept in the code as a record and gates nothing). The
steady-state rows do separate the deviating engine from healthy ones on this one model; a cross-engine
comparison of steady-state blocks is not implemented as a gate of the fallback, has one deviating engine
behind it, and is not measured at 1.4B or 3.4B. In the fallback the integrity of a stream therefore rests on the weight
check, the GPU identity and health records, and the aggregator's consistency checks. **This is weaker than
mode bi: a silently deviating engine, of the kind seen once in the smokes (§5.1), would not be detected in
mode normal.** If the fallback is used, every G0 result is reported with that statement, with the canary
counts per engine, and samples are not reproducible token for token.

### 2.7 Stream discipline

- One code version per stream: a stream is written by one sha256 of the sampler (or of the NLL pass); resuming
  across code versions is refused. The engineering override for this is never used on a registered stream.
- One writer per stream: a lock file per set directory, created together with its content, holding job id,
  host, pid and time; it is taken over only by the same job id (a scheduler requeue) or when the scheduler
  shows the holding job neither pending nor running. The wrapper also refuses a job while another job of the
  same stream is queued or running, and refuses a canary-only job while the sampling job of the same stream
  is queued, and the reverse.
- Options that weaken a check (`--no-canary`, a code-change override, breaking a stale lock, extra
  arguments) are refused for registered runs.
- The registered wrappers (`cluster/sbatch/rp_g0_readout.sbatch` for readout, evaluation and NLL;
  `cluster/sbatch/rp_g0_rl.sbatch`; `cluster/sbatch/rp_eval_cpu.sbatch`) verify on the node that the script
  the scheduler runs and the code it calls are the files of the listings in §1.

### 2.8 Evaluation of saves

- The bf16 conversion of a save, and for step 0 the tensor comparison of the export with the base, run as
  CPU jobs. One GPU job per RL run then evaluates its saves in sequence (steps 0, 20, 40, 60): each save is
  its own model, its own stream and its own canary decision, with two fresh engines per save. The gate run is
  the one exception: its step 0 is evaluated by a GPU job of its own while its RL job runs (§4.1), and one GPU
  job after the RL job evaluates its saves 20, 40 and 60. A marker stage
  per save writes the hook marker only when no shard is left and the canary decision of that save's own
  model exists. The marker of the hook stays the authority for "this save is evaluated". The
  aggregator does not read the hook marker (it reads the completion markers of the shards); the main session
  aggregates only after every save of every run has its hook marker, and reports any save without one.
- Sets per save, as §4.3 and §6 of v1.0 state: `sym_instances` × 8 and `sym_originals` × 64 at steps 0, 20,
  40, 60. GSM8K test is not sampled at G0 saves: "every save for E3 bases" in §5 of v1.0 is read as the E3
  RL jobs of §8 step 5 of v1.0, not the three 1e21 bases of G0.
- Step 0 is evaluated separately for every RL run with that run's own seed, as v1.0 requires.

### 2.9 Output directories

Evaluation shards are written under `runs/eval/<run>/` and NLL shards under `runs/nll/`, in addition to
`runs/rl/` and `runs/readout/` named in the week-1 file. Canary registries live under the stream's root in
`canary/`. Every engineering output, including the check-only draw of §3.10, stays under `runs/eng/`. The
rule "no analysis input from `runs/eng/`" is unchanged and enforced by the aggregator. Every job writes into
a directory that carries its job id (§11 of v1.0).

### 2.10 Aggregation and where the decision script runs

`src/rp_aggregate_g0.py` writes the two CSV files that `src/rp_g0_analyze.py` takes (§6 of v1.0), from shards
with a completion marker only, and records their sha256 in its manifest. `src/rp_g0_analyze.py` needs scipy,
which the cluster environment lacks; it runs on the Mac on those two files. The aggregator computes
certificate readouts only when the certificate-decision file of §2.12 exists with decision "default" or
"implicit"; a file that names a certificate sha256 other than that of `src/rp_cert.py` is refused. The file is
written only by `src/rp_cert_decision.py`, which always writes that sha256; the aggregator does not refuse a
file without it, so a decision file made in any other way is not used (a rule of the main session).

### 2.11 Monitoring during G0

Job state is read only through `cluster/rp_g0_monitor.py`, which prints an anchored whitelist of timing,
memory, throughput, learning-rate and step keys. `train.log` carries verl's console metric lines, scores
included; it is never tailed, searched or copied raw. Rollout dumps (keys `gts`, `input`, `output`, `score`,
`step`, `uid`) are opened by no monitoring tool. `trainer.logger` keeps its frozen value.

### 2.12 Certificate-decision file

`s0/audit_v2/certificate_decision.json` is written only by `src/rp_cert_decision.py` from the `--json`
output of the frozen scorer on the final label file: `{"decision": "default" | "implicit" | "fail",
"cert_sha256", "labels_sha256", ...}`. It does not exist yet. The file and its sha256 enter v1.2 before any
certificate readout is computed on a main-protocol sample (§4.2 of v1.0; §7).

---

## 3 The RL recipe as run: frozen-file defects and deliberate departures

The frozen recipe files are not edited. Each item below is a launcher override, a new file next to the frozen
one, or a reading of v1.0's text. D1 to D11 are the identifiers used in the work logs. Class as in §0.4.

| Item | What | Class |
|---|---|---|
| D1 | missing rollout log-prob micro-batch key in the frozen yaml | P |
| D2 | PINNED / READY written after the tracker: a kill in between loses or blocks a full save | P |
| D3 | `rp_ckpt.py` documents continuity fields it does not write | P |
| D4 | the warm-up schedule of verl 0.9.1 | R (reading; nothing changed) |
| D5, D6 | an ignored yaml key; a wrong entry point in a comment | harmless |
| D7 | attention implementation not fixed by the yaml: `sdpa` | R |
| D8 | the frozen agent loop cannot be constructed by verl 0.9.1 on a Delphi checkpoint | P |
| D9 | plan micro-batch values do not divide a rank's share of the 1,024 trajectories | P |
| D10 | fused log-probability kernels | R (§3.5) |
| D11 | `HIP_VISIBLE_DEVICES` set by vLLM's import breaks every multi-GPU start | P |

### 3.1 D1 — rollout log-prob micro-batch (P)

`rp_grpo_gsm8k.yaml` lacks `actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu`; verl 0.9.1's
`validate_config` refuses to start without it. The launcher sets it on the command line to the actor's
micro-batch (§3.6). It sets how the log-prob pass is batched, not what is computed.

### 3.2 D4 — warm-up (R, reading)

verl 0.9.1's constant-with-warm-up schedule is a `LambdaLR` with 10 warm-up steps, stepped after each update.
**Update t (t = 1, 2, …) uses the rate lr · min(t − 1, 10) / 10.** The first update has rate 0 and leaves the
weights unchanged; update 11 is the first at the full rate; a 60-step run makes 59 effective updates and a
100-step run 99. The rate that verl logs at a step is the rate of the next update. §5 of v1.0, "linear
warm-up over 10 updates, then constant", is read as this schedule; nothing is changed. The continuity record
stores the rate used by each update, and the launcher's tail checks every record against the formula. A
consequence used in §3.9: the rollouts of steps 1 and 2 of a run are drawn from identical weights.

### 3.3 D8 — agent loop (P)

verl 0.9.1's base agent loop builds a chat token builder chosen by the model type; Delphi is of type qwen3
with the Llama-3 vocabulary, and the Qwen builder requires a token the vocabulary lacks, so the constructor
of the frozen `rp_agent_loop.RawCompletionAgentLoop` raises. `rl/rp_agent_loop_rt.py` subclasses it and
defines only `__init__` (it passes no model type to the base constructor, so the generic builder is built);
`run()` is the frozen function object, which never uses that builder. `rl/config/rp_agent_loops_rt.yaml`
registers the subclass and two launcher overrides select it. On CPU, with the real tokenizer, 16 sessions
compared between the subclass and the frozen class (built without its constructor) were identical in the
generate call, prompt ids, response ids, mask, seed and termination.

### 3.4 D7 — attention implementation (R)

The frozen yaml has no key for the attention implementation of the actor and reference forward, and verl's
default (`flash_attention_2`) needs a package that is not installed. The launcher sets
`attn_implementation = sdpa`. This fixes the forward arithmetic of the actor and the reference; no run with
the other implementation exists to compare with. `use_remove_padding` stays false (it needs the same
package). The rollout and reading engines are vLLM's and are not affected.

### 3.5 D10 — fused log-probability kernels (class R by the criterion below)

`actor_rollout_ref.model.use_fused_kernels = true` with `fused_kernel_options.impl_backend = torch`.

- What is the same by construction: entropy, KL, token-mean aggregation and clipping are computed by the
  same code after the kernel.
- The forward. In a plain-model bench (f32 parameters under autocast; not the engine's layout) the per-token
  log-probabilities of the fused and the unfused path were bit-identical on the smoke checkpoint (maximum
  absolute difference 0.0 on 12,277 response tokens, job 599748). In the engine's layout the same difference
  is the last line of the table below.
- What differs: the backward pass (a hand-written backward of the vocabulary projection in chunks, instead
  of autograd through one log-softmax node per token).
- Evidence, stated correctly. The gradient comparison of 2026-11-28 (job 599657) was made in the same
  plain-model layout. verl's engine wraps the model in FSDP with bf16 parameters in the forward and f32
  reduction, so that figure is **not** the engine's difference and is not cited as such. The comparison is
  repeated in the engine's own layout by job J1 of smoke OP (job 602297, §5.4):

| Full gradient, engine layout, smoke checkpoint | 1 − cosine | relative norm difference |
|---|---|---|
| fused vs unfused | 2.26e-05 to 2.34e-05 (three pairings) | 0.673 % to 0.684 % |
| noise floor: unfused, same-setting rerun | 8.27e-06 | 0.407 % |
| noise floor: fused, same-setting rerun | 8.38e-06 | 0.409 % |

  Maximum absolute difference of the forward log-probabilities, fused vs unfused, in the engine layout:
  0.0 (27,684 response tokens). Result of J1 as a job: pass. Every cell was produced by J1;
  none reads "not measured".
- Why the switch is used: without it verl 0.9.1 computes the log-softmax once per token in Python when
  flash-attn is absent; the measured step on the smoke checkpoint was 257.5 s unfused (steps 2–6, job
  599444) against 55.0 s fused (steps 2–11, job 599815). It was switched on on 2026-11-28 on the plain-model
  forward identity, before any engine-layout number existed; D-P3 asks for evidence in the engine's layout.
- **Criterion for class S**, written on 2026-11-29 while J1 was queued and none of the cells above existed.
  All of: (i) each fused-vs-unfused cell of the table is at most 2 × the larger of the two noise-floor cells
  of its column (the factor that the smoke plan set for the other switch examined under D-P3); (ii) the
  engine-layout forward difference is at most 0.098 nats, the largest per-token difference between bf16
  autocast and all-f32 arithmetic measured in the plain-model bench.
- **What follows, fixed in advance.** If (i) and (ii) hold, V8 is class S. If either fails, or a cell needed
  for it reads "not measured", V8 is class R: the fused kernel stays the kernel of the registered recipe
  (the unfused path cannot run G0 inside the cap at the step times above), this document claims no
  equivalence of the two backward passes, D-P3's condition is recorded as not met, and the cells are reported
  as they are. Nothing else depends on the outcome: no run, seed, step count or budget term changes with it.
  For orientation only: in the plain-model layout the 2026-11-28 comparison would not have met (i) (§5.2).
- **Outcome, read off the table after J1** (the rule was confirmed by the main session on 2026-11-29 05:19,
  before any number of J1 was seen). 1 − cosine, fused against unfused, is 2.7 to 2.8 times the larger noise
  floor: above 2, so (i) fails in that column. The relative norm difference is 1.65 to 1.68 times the larger
  floor: within 2. The forward log-probabilities are bit-identical in the engine's layout, so (ii) holds.
  (i) needs both columns: **V8 is class R**, a recipe-level departure. The fused kernel is the kernel of the
  registered recipe, adopted for cost (one full gradient pass of the bench: 4.4 s fused against 32 s unfused);
  no equivalence of the two backward passes is claimed, and D-P3's condition is recorded as not met.
- Known approximation, measured on the smoke checkpoint in the plain-model layout (not the engine's): the
  log-probabilities under bf16 autocast differ from all-f32 arithmetic by 0.013 nats per token on average
  (maximum 0.098).

### 3.6 D9 — micro-batch rule (P), and what is not adopted

`gpu_memory_plan.csv` gives micro-batch sizes per GPU that in general do not divide a rank's share of the
1,024 trajectories, and verl refuses such a value. **Rule: micro-batch = the largest divisor of 1024 / GPUs
that is ≤ the table's value.** For G0: 10 → 8 on 4 GPUs (the four 3.4B bases), 19 → 16 on 2 GPUs (the 1.4B
base).

This changes nothing in the update because verl normalises the loss by the token count of the whole
mini-batch, all-reduced over the ranks, and accumulates gradients over micro-batches; the accumulated
gradient does not depend on the split (in the plain-model bench of smoke V, micro-batch 64 against 32 differed
by no more than a same-setting rerun). The
invariance needs `actor.fsdp_config.use_no_sync_for_gradient_accumulation = false`; the trainer checks this
with the other recipe invariants and refuses to start otherwise.

**Not adopted: dynamic micro-batching** (`use_dynamic_bsz`). It exists in the code as an engineering switch
and is off for registered runs (`rl/rp_runlib.py`, `DYNAMIC_BSZ_ADOPTED = False`). Reason: verl's partition
balances work between micro-batches and pads each to its longest sequence, so memory follows sequences ×
longest length, not the token cap; no cap that keeps more sequences per micro-batch than the fixed rule
bounds the worst-case padded size inside the card at 3.4B, and 3.4B memory cannot be shown on the smoke
model. It is not measured in the last smoke either.

### 3.7 D2, D3, D5, D6 — checkpoints and records (P; harmless)

- D2. `rp_ckpt.py` writes PINNED after verl writes the tracker; a kill in between leaves a full save without
  PINNED, which the next light save would delete. `rl/rp_runlib.py` re-pins full saves at start and before
  each light save; the trainer re-writes a missing READY on resume from a full save and records it
  (`ready_repaired`). Neither repair was triggered in the smokes.
- D3. The per-step continuity records (step, the 64 prompt indices, learning rate, step seed, scheduler
  updates) are written by `rl/rp_trainer.py` into the same file; `rp_ckpt.py` writes only save records.
- D5, D6. `rollout.skip_tokenizer_init: true` is ignored by verl 0.9.1's vLLM server; the yaml header names
  `verl.trainer.main_ppo`, the entry point is `rl/rp_trainer.py`.

### 3.8 Environment and launcher (P)

- **ROCR.** The launcher unsets `ROCR_VISIBLE_DEVICES` before anything runs (the site exports it; the first
  job died of it).
- **D11, HIP.** vLLM 0.24 copies `CUDA_VISIBLE_DEVICES` into `HIP_VISIBLE_DEVICES` at import; Ray then
  narrows `CUDA_VISIBLE_DEVICES` per actor and verl 0.9.1 asserts that the two are equal, so no multi-GPU
  job can start as installed. `rl/rp_trainer.py` wraps verl's check so that `HIP_VISIBLE_DEVICES` is dropped
  on a CUDA build of torch before the comparison. It changes nothing with one GPU.
- **device_id.** verl calls `init_process_group` without `device_id`. A wrapper in every worker adds it; the
  job-start record says per worker how many groups were created and how many got a device id. The NCCL
  variables are set by the wrapper and a 45-second all-reduce preflight runs before the trainer. G0 jobs are
  single-node.
- **Imported code.** Every Ray worker reports the sha256 of the `rp_runlib.py` and `rp_trainer.py` it
  imported; a difference from what the launcher verified refuses the job. `PYTHONDONTWRITEBYTECODE=1`.
- **Output isolation and runtime settings.** `trainer.rollout_data_dir` is `<run>/jobs/<job label>/rollouts`
  instead of the frozen value (job label: the job id, with `_r<k>` for the k-th restart of that job by the
  scheduler, §4.7); a top-level node `rp_rt` carries runtime-only settings; the dataset cache,
  `TMPDIR` and the compile caches are node-local (file locks fail on the shared file system).
- **Signals.** The RL wrapper `exec`s the launcher so that the scheduler's SIGTERM reaches the launcher's own
  trap, which forwards it to the trainer and kills the trainer's process group if it is still alive after 10 s;
  the trainer has no handler of its own. The launcher's tail (continuity check, timing file) runs after any
  ending it can catch.
- What the smokes exercised on GPUs and what they did not is in §5.2 and §5.4; in particular **the first
  4-rank worker group, with the HIP and device_id wrappers, is built by the first registered RL job**.

### 3.9 E8 (b) rewritten — rollouts are not reproducible token for token (R)

The week-1 file's check E8 (b) reads: "the same step drawn twice from the same weights gives identical token
ids for all 1,024 trajectories, also when the step is the first one after a resume". On the real engine
this does not hold: two runs of the smoke checkpoint drew steps 1 and 2 from identical weights (§3.2), with
identical request seeds and prompts, and 982 and 980 of 1,024 trajectories were identical. The rollout
engine is verl's vLLM server in its default mode; nothing was changed to force identity, and the rollout
engine is not switched to the batch-invariant mode of §2.4.

**Criterion in force.** For a step redone after a resume: the 64 prompt indices, the step seed, hence the
1,024 request seeds (rp-seed-v1), the learning rate and the scheduler state are identical to what an
uninterrupted run has at that step; this is checked from the continuity record. Token identity of the
redrawn rollouts is not required and not claimed. "A resumed step does not depend on where it restarted"
(§5 of v1.0) holds for the seeds, the data order and the optimiser state, not for the sampled tokens.
Training is therefore not bit-reproducible, with or without a preemption. This does not touch a registered
quantity: the registered readouts come from the evaluation streams of the saves (§2.8). In mode bi those
streams were byte-reproducible under one shard plan in the smokes (§5.3); reproducibility across shard
compositions is first tested by condition 2 of §3.10, whose failure has the fixed consequence stated there.

A step redone after a preemption has one rollout dump per job; the copy that counts for any later reading
of dumps is that of the job start that wrote the last step record of that step. One gap is known: verl writes the
dump of a step after the step's record and save, so a job killed in between leaves that step without a dump.

### 3.10 E9 rewritten — step-0 identity (R)

The week-1 file's check E9 reads: the run's step-0 export, sampled with the run's step-0 seed, "must
reproduce bit-for-bit the first 1,024 samples" that the bf16 conversion of the base gives under that seed.
In the engine's default mode this failed on the smoke checkpoint with tensors proven identical (956 of 1,024
samples identical, §5.2).

**Criterion in force, per RL run.**
1. Tensor identity: the bf16 conversion of the step-0 export equals the bf16 conversion of the base, tensor
   by tensor (CPU stage). Required in every mode.
2. Sample identity in mode bi: the first 1,024 samples of the step-0 evaluation (128 units × 8 of
   `sym_instances`) are identical, token for token, to a check-only draw from the base conversion under the
   same seed and in the same engine mode. The check-only draw goes through the same wrapper as an
   engineering stream (`runs/eng/step0_identity`, one engine, job name `rp_g0_identity__<run>`), is not a
   readout and enters no analysis.
3. In mode normal (the fallback of §2.6 only): the identity count of 2 is recorded and reported without a
   threshold; condition 1 is the condition.

A save whose condition 1 fails is not a valid step-0 save: the CPU stage fails after the conversion itself (the
bf16 copy and its `CONVERT.json` exist) without writing its own completion record, and the marker stage refuses
to write the hook marker. For the gate run the GPU evaluation job then does not
start. For the other nine runs the per-run GPU job follows the CPU stages whichever way they end and tests only
that the conversion exists, so it still draws that save's shards; they are not used: the run is reported with
a failed E9 condition 1 and its step-0 shards do not enter the aggregation (a step of the main session, §2.8).

The two draws of condition 2 differ in shard composition (a 128-unit shard against the full shard). The
smokes showed byte identity of whole shards drawn under one plan across engines, jobs, nodes and a resume
(§5.3); under the settings of §2.4 G0's own identity jobs are the first comparison across compositions, so a
failure of condition 2 in all runs at once is possible. **What follows such a failure is fixed here and
uses no result quantity.** With condition 1 passed, a failure of condition 2 in mode bi is handled as an
engine fault of the check-only draw:

| Step | Action |
|---|---|
| first failure for a run | the comparison job ends with a non-zero code and its record names the node of the check-only draw; the check-only draw is made once more on a different node (excluded at submission), under the resubmission rule, into its own directory `runs/eng/step0_identity_redraw`, and compared again. The second comparison is refused if the second draw is the first one or ran on the same node |
| second failure for that run | no further draw (the tool refuses a third comparison, and refuses any later comparison that would overwrite the record of the second one). The run's evaluation streams, step 0 included, are kept and enter the analysis as drawn: the weights are proven identical by condition 1 and every stream has its own paired canary (§2.5). The record holds the number of identical samples of the 1,024 for both attempts and a flag; the G0 report lists every flagged run with both counts (`rp_eval_hook.py e9-flags`) and states that samples in mode bi were not reproducible across shard compositions |
| the second comparison is identical | recorded with both counts, no flag |
| never | discarding, rerunning or redrawing an RL run or an evaluation stream because of condition 2; changing the engine mode; removing the step-0 export of that run (§6) |

**E9 gates no G0 analysis**: the second comparison ends with exit code 0 whichever way it comes out, and no
job of the plan depends on it. The comparison is automated; the second draw and the reporting are steps of the
main session, which has no choice in them.

### 3.11 Watchdog and start-up deadline (X)

A registered RL job can be ended by two rules of the launcher. Both constants are part of
`rl/rp_runlib.py` and cannot be changed for a registered run.

| Rule | Condition | Action | Exit code |
|---|---|---|---|
| idle | armed after the job-start record of this start of the job (job id and restart count); then for 1,200 s no GPU of the job shows utilisation above 0 % (a trace that stopped growing counts as idle) and the continuity record does not grow | TERM to the trainer's process group, KILL after 60 s; the launcher's tail runs | 70 |
| start-up deadline | no job-start record of this start of the job 2,400 s after the trainer started (3,600 s for a start that resumes from a save, whether resubmitted by us or restarted by the scheduler; a restart that finds no save is a start at step 0 with 2,400 s) | the same | 71 |

Reason: on 2026-11-28 a task-runner process died and the driver did not exit; the job held an idle GPU
until it was cancelled by hand. The 1,200 s cover a full save at 3.4B down to 45 MB/s; the longest idle
stretch measured in a healthy job was 130 s, at 0.36B. The start-up deadline is 2.6 times the longest
start-up measured (9 to 15.5 minutes at 0.36B). The 3,600 s of a resuming start are the 2,400 s plus about
900 s to read a save back (model and optimizer, 40.6 GB at 3.4B) at 45 MB/s, rounded up; fixed in package P,
before smoke OP. **Neither value is measured at 3.4B.** Before the gate run
is submitted, the seconds the canary-only jobs need to load the 3.4B weights give a read rate; a rate below
the 45 MB/s the deadlines assume goes to the user before the gate run. A job ended by either rule counts
toward the budget, is never resubmitted with the same parameters, and follows the resubmission rule; a
change of either constant is a new `rl/SHA256SUMS.rl` and a v1.x entry.

### 3.12 E2 parity criterion (R)

The week-1 file asks that HF-f32 against vLLM-bf16 be "comparable to the CPU bf16 check (max |dlogit| 0.16,
top-1 ≥ 0.98)". The 0.16 was measured on a 0.447B model with four prompts. On the conversions of the G0
bases the same four-prompt, bf16-arithmetic maximum is 0.28 to 0.44, and on the smoke checkpoint the
maximum grows with the number of positions examined (0.26 on 64 prompts). The criterion in force compares a
model's HF-f32 against vLLM-bf16 differences with the bf16-arithmetic values of its own `CONVERT.json`; the
top-1 condition is unchanged. On the smoke checkpoint vLLM-bf16 was as close to HF-f32 as HF-bf16 is (§5.1).

Related: `models_bf16/delphi-3e18-447Mparams-1.2Btokens` on the cluster was made by an earlier converter
revision; before it is used as a KL reference in E2 it is reconverted with the frozen converter into a new
directory. G0 does not use it.

### 3.13 Two notes on frozen files (I)

- `s0/data/checkpoint_sha256.txt` hashes every file of the 56 checkpoint directories (34 ladder, 21 grid,
  the smoke checkpoint; 425 lines), including the downloader's 56 `DONE.json` files, which hold download
  times and do not exist upstream. Every weight file's sha256 equals the upstream LFS object id.
- `tests/test_freeze.py` (frozen): `test_dry_run_on_temporary_copy_of_real_tree` and
  `test_full_freeze_on_completed_copy_of_real_tree` assert that `prereg/FREEZE_SHA256SUMS` does not exist
  yet and fail by construction since the v1.0 freeze. `tests/test_freeze_v11.py` checks the frozen state
  instead: the v1.0 listing against its posted hash, and the v1.1 listing once it exists.

---

## 4 How G0 is executed

The jobs of G0 are those of §6 of v1.0: main-protocol readouts and the NLL pass for 1e21 orig, seed42,
seed62746 and both ends of pair C; P3-protocol readouts for the three 1e21 checkpoints; RL with 2 RL seeds
per base for 60 steps (saves 20, 40, 60); each run's own step-0 evaluation and the evaluation of its saves;
the E9 check per run. The machine-readable plan is `ops/g0/g0_plan.json` (§1). No tool submits by
itself: `cluster/rp_g0_submit.py` writes the sbatch lines after its checklist and the main session submits
them.

| Base | Role | Hidden size | GPUs per RL job | Micro-batch (table → used) | lr |
|---|---|---|---|---|---|
| delphi-1e21-3.4Bparams-46.3Btokens | 1e21 orig | 2560 | 4 | 10 → 8 | 1e-06 |
| delphi-1e21-3.4Bparams-46.3Btokens-seed42 | 1e21 seed42 | 2560 | 4 | 10 → 8 | 1e-06 |
| delphi-1e21-3.4Bparams-46.3Btokens-seed62746 | 1e21 seed62746 | 2560 | 4 | 10 → 8 | 1e-06 |
| delphi-3e20-1.4Bparams-35.2Btokens | pair C small end | 1792 | 2 | 19 → 16 | 1.195e-06 |
| delphi-3e20-3.4Bparams-13.9Btokens | pair C large end | 2560 | 4 | 10 → 8 | 1e-06 |

### 4.1 Order of the registered jobs

| Step | Jobs | Released when |
|---|---|---|
| 0 | — | v1.1 is frozen and posted: the submitter refuses every line unless `prereg/FREEZE_SHA256SUMS_v1.1` exists, lists `rl/SHA256SUMS.rl`, `cluster/sbatch/rp_g0_SHA256SUMS` and `s0/data/checkpoint_sha256.txt` at their current sha256, `prereg/freeze.py --check` on it passes, and `prereg/publish_result_v1.1.json` records release `prereg-v1.1` with a server creation time and the sha256 of that very listing (the record `prereg/publish_v11.py` writes once the release exists; that the release is there is also checked by the main session and written into `prereg/FREEZE_RECORD.md`) |
| a | two canary-only jobs (1e21 orig; pair C small end), 2 GPUs each | step 0 |
| b | the RL timing gate: one run alone, 1e21 orig, RL seed 0, 4 GPUs, submitted as a batch of its own | both canary-only jobs ended and the engine mode written down (§2.6); the 3.4B read rate compared with the deadline's assumption (§3.11) |
| b′ | the gate run's step-0 evaluation: the CPU stage of step 0 (conversion and tensor comparison), then one GPU job, 2 GPUs, that evaluates step 0 alone in the recorded engine mode, then its marker stage | the gate's RL job is recorded and its step-0 export carries its READY marker (the submitter checks both); none of the three waits for the end of the RL job |
| c | everything else: base readouts and NLL passes, the other 9 RL runs, the evaluations and E9 checks of all 10 runs (for the gate run: its saves 20, 40 and 60, and its E9 check) | the gate decision of §4.4 allows it |

For every run except the gate run, the evaluation follows the end of the run's RL job (CPU conversion of each
save, then one GPU job over the four saves). The gate run's step 0 is evaluated during the gate (step b′) so
that the gate projection holds one measured evaluation (§4.3); it is the same evaluation that v1.0 and §2.8
require for every run (the run's own seed, both sets, two engines, its own canary decision), drawn earlier, and
it is not drawn again in step c. The gate decision is made only when both the projection file of §4.2 exists
and the step-0 evaluation has its marker. A failed attempt of that evaluation is resubmitted under the
resubmission rule, a canary failure as §2.6 says (another node; a second failure for the model stops the
readouts and goes to the main session); the gate waits, and no assumed value stands in for the measurement.
Steps b and b′ together are the gate wave of the plan (its wave 1: four jobs).
Base readouts come after the gate so that a stop wastes as little as possible. An RL job never shares a GPU
with an evaluation. The pre-submission checklist of every batch (v1.0 listing check, both GPU caps of the
account, exclusive output directories, the resubmission rule, the node-side listings equal to the Mac's) is
automated in the submitter and written into the emitted file. A refusal of the submitter on a failed check
means: exit code 4 and a file headed `# NOT SUBMITTABLE` with the failed checks; the lines are still written
for inspection and are not submitted (a malformed call exits with code 2 and writes nothing). The tool itself never submits. The resubmission rule is checked by the submitter when a
line is emitted as a resubmission (`--retry-of`). The tool forces that form only for a job with an output
directory of its own that already exists; for the jobs without one (the gate run's GPU job over its saves 20,
40 and 60, and the CPU conversion, marker and comparison jobs) and for a job that failed before it created its
directory, emitting a recorded job again as a resubmission is a rule of the main session: a job whose key is
already recorded is emitted only with `--retry-of`.

**Time limits.** The two GPU wrappers ask the scheduler for a SIGTERM before the time limit
(`--signal=B:TERM@180`), and the scheduler sends it 180 to 240 s before the limit: in smoke OP a job with an
11-minute limit was signalled after 7 min 54 s. Every GPU job of the plan therefore has a limit of at least
1.25 × its expected high-case wall time + 240 s; the plan states the rule per job and does not build
otherwise, and the emitted line carries the same `--signal`. The expected high case is the top of the range
of the job's cost term (§4.3) divided by its GPUs, and for an RL job the review's high case (4.9 h on 4 GPUs,
3.2 h on 2). The limits: canary-only 1 h, RL 8 h (4 GPUs) and 6 h (2 GPUs), the gate's step-0 evaluation
1 h 30 min, a run's evaluation job 4 h, base readout 4 h, NLL 3 h, E9 draw 40 min.

**Dry run before an RL job.** With every RL line the submitter writes the CPU dry run of the same launcher
arguments. The dry run names the RL job (`--job-name`), so that the launcher checks the retry suffix of that
name against `--retry` exactly as it will in the job; the CPU job's own name never carries a retry suffix.

### 4.2 What the gate run measures

After its tenth step the gate run writes `g0_projection.json` into its job directory, from timing and memory
only: the step wall time (the mean of the nine intervals between its ten step records), per-phase seconds
(generation, old log-prob, reference, actor update; means over the second to the tenth of the ten steps,
because the first step of a job carries warm-up), the start-up wall time, the seconds of the step-0 export
and of the light saves, and peak memory and utilisation per GPU from the trace. No reward, score or loss is
read. Utilisation is recorded and is not a gate (V19). If a job has no per-phase records the whole step is
scaled like the trainer and the file says so.

**Which file is the gate projection.** A start of a job is one job id with one restart count (the scheduler
may restart a job under its id, §4.7). The projection uses ten consecutive step records of ONE start, never
records of two.

| Case | Steps used | Start-up term and step-0 export seconds |
|---|---|---|
| the gate job reaches step 10 without interruption | its steps 1 to 10 | its own launch to its first step record; its own step-0 record |
| the gate job is restarted or resubmitted before a start has ten consecutive steps | the first start, in order, whose first ten step records are ten consecutive steps. While no start has them there is no gate projection. Only the latest start can still add records, so if none has them by the time 20 steps are done, the gate takes the latest start's first ten consecutive steps | from the first start of the gate run's first job that has a step record: the one-off cost of a run's first job is measured where it was paid, not at a resume |

Across job ids of the gate run (a resubmission) the jobs are taken in the order of their first record: the
measured job is the first that has such a start, and the one-off job is the first that has a step record.

The tool enforces this. The projection code takes the records of one start only and refuses steps that are
not consecutive, and the launch time of each start is in its job-start record. Each start writes its own
file after its tenth step, in its own job directory, so a restarted or resubmitted gate job leaves several
files; every file carries the table of the run's jobs and starts it was made from and says whether it is
the one the rule gives (`chosen_by_rule`: its job, its start and its one-off job are the rule's, and no
assumption was changed). The submitter records a gate decision only on that file: it refuses a file that
does not say so, checks the statement again on the file's own table, and refuses a table that holds a job
which is not a recorded job of the gate run. Without an explicit choice the projection command takes, for
the job it is given, the rule's start, and the rule's one-off job. Nothing is chosen among several files.

**A term the job could not measure** (the file lists it as not measured and leaves it out of its totals) is
added to both totals as GPU-hours for all 10 runs, with a written reason, never left out. For the one-off
terms this case arises only when no job of the gate run has both a launch time and a step-0 record (the tool
takes them from the run's first job with a step record by itself). The number is not free: it is computed
with the rows of §4.3 from the same quantity measured by another job of the gate run if there is one, else
from the value of that quantity in smoke V (§5.2) scaled as the row says; the reason names the source job.
This computation is a step of the main session, not of the tool: the tool requires the number and the
reason, adds the number to both totals and writes both into the decisions file, which is reported with G0;
it does not check how the number was made. The tool adds the number at the call that carries it. After the
gate the main session gives the recorded number and reason again on every emit (the tool compares the
projection file and the cap with the recorded decision, not this number), and the `account` command has no
such argument: when a term was accepted this way, the main session adds the recorded number to the total that
`account` prints before comparing it with 100.

The gate run is part of its run (same seeds, same state, as the week-1 file's E12 says); it continues to
step 60 unless §4.5 stops it.

### 4.3 The projection, term by term

What is compared with the cap:

**total = S + R + M**

| Term | Definition | Source |
|---|---|---|
| S | GPU-hours of all engineering smokes: every job named `rp_eng_*` since 2026-11-28, elapsed × GPUs | sacct, summed by the tool and cross-checked against a typed figure (difference above 0.05 GPU-h refuses) |
| R | GPU-hours of every registered job so far (`rp_g0_*`), every incarnation of a requeued job | sacct; a GPU job named `rp_g0_*` that is not in the recorded ids refuses the accounting |
| M | for every planned job that has not finished: max(0, projected cost − what sacct shows for it) | the costs below |

Projected cost of the jobs, from the gate job (size m: 3.4B, 4 GPUs) to a run of size T:

| Quantity | Formula |
|---|---|
| trainer GPU-seconds per step | (old log-prob + reference + actor update)ₘ × GPUsₘ × FLOP_T / FLOPₘ |
| generation GPU-seconds per step | generationₘ × GPUsₘ × params_T / paramsₘ |
| other GPU-seconds per step | (step wall − the four phases − light save)ₘ × GPUsₘ × params_T / paramsₘ |
| step | trainer + generation + other |
| start-up GPU-seconds | (launch → first step record, minus step 1's own phases)ₘ wall × GPUs_T |
| saves, GPU-seconds | (3 × full save + n × light save) × GPUs_T, with full save = step-0 export seconds × 2.0, light save = the longest light save measured in the ten steps (or step-0 export × 1.5 if none), n = floor(60 × step wall_T / 900); the seconds scaled by parameters |
| RL job, GPU-hours | (60 × step + start-up + saves) / 3600 |
| run, GPU-hours | RL job + 4 × evaluation term + E9 term |
| G0 remainder at full design | 8 runs at 3.4B + 2 runs at 1.4B + 5 readout terms + 5 NLL terms + 2 canary-only terms |

| Constant | 1.4B | 3.4B |
|---|---|---|
| forward FLOP per token relative to the smoke checkpoint | 4.64 | 12.10 |
| parameters (billions) | 1.385 | 3.383 |
| GPUs per RL job | 2 | 4 |

Terms that no RL job measures are estimates with a range, flagged as assumed in the file until a measured
value replaces them (GPU-hours):

| Term | Central | Range | Replaced by a measurement when |
|---|---|---|---|
| one evaluation at 3.4B | 0.36 | 0.28–0.50 | at the gate: E₃.₄ below |
| one evaluation at 1.4B | 0.22 | 0.18–0.30 | at the gate: E₃.₄ × 0.22 / 0.36 |
| E9 check-only draw, per run | 0.10 | 0.07–0.15 | not before the gate |
| base readout, per base | 1.04 | 0.60–1.80 | not before the gate |
| NLL pass, per base | 0.10 | 0.04–0.20 | not before the gate |
| canary-only job | 0.15 | 0.10–0.25 | before the gate: both jobs have ended by then, so their sacct cost is in R and the term is no longer in M |

**The two evaluation terms at the gate** (rule fixed by the main session on 2026-11-29 05:19, before any
number of smoke OP's J1 and before any registered job; §0.3). The central values above were estimated from the
smoke checkpoint (`ops/smoke_20261128/review_V/refute_P4_notes.md`). At the gate both are replaced, by one
rule (GPU-hours):

| Term | Value at the gate |
|---|---|
| one evaluation at 3.4B | E₃.₄ = the sacct GPU-hours of the GPU job of step b′ (§4.1), the gate run's step-0 evaluation: elapsed × its 2 GPUs, summed over every record sacct holds for the recorded job ids of that plan job (a restart or a resubmission of it counts in). The job must have ended COMPLETED |
| one evaluation at 1.4B | E₃.₄ × 0.22 / 0.36, the ratio of the two assumed central values |
| engine start-up of the two canary-only jobs (step a) | reported with the decision; it does not enter the projection |

E₃.₄ is a whole job evaluating one save; a save inside a multi-save job shares that job's start and checks
(smoke OP showed no page-cache gain for a second engine start in one job: J3 in
`ops/v11/OP_SMOKE_RUNBOOK.md`), so the term is not expected
to be too low for the later saves. The 3.4B value
is entered with the tool's measured-term option (`projection --measured`), with its source job, in the form
the submitter prints from sacct (`gate-terms`); the 1.4B value is computed by the projection code from it and
cannot be entered. The submitter refuses a gate decision whose projection lacks the measured 3.4B term, whose
term does not name the recorded evaluation job or differs from that job's sacct GPU-hours, or whose evaluation
job has not finished. Both are then measured terms: they take no part in the range over assumed terms. The E9,
readout and NLL terms stay assumed at the gate. No other term is replaced by hand, and the submitter
enforces it: it refuses a gate decision on a projection file in which any assumption (the 60 steps, the four
evaluations per run, the number and size ratios of the saves, the light-save interval, the E9, readout, NLL
and canary terms) differs from the constants of `rl/rp_runlib.py`, in which a term is marked as changed by
hand, or which carries a measured term other than the two evaluation terms. A gate decision is recorded only
with the sacct accounting: the option that skips it (`decide --offline`) shows a decision and records
nothing, and every later batch refuses a recorded decision that carries no accounting. Assumptions stated in
the file: GPU-seconds do not depend on the GPU count (measured efficiency from 1 to 2 GPUs at 0.36B: 0.79–0.80),
the micro-batch size is cost-neutral, the start-up wall time does not depend on the model size. **The
comparison uses the central value of every term still assumed; the total with every assumed term at the top
of its range is computed too and goes to the user with the decision.** The cap of a registered decision is
exactly 100 GPU-hours: the submitter accepts `--cap-gpu-h 100` and refuses every other value, larger or
smaller, without a confirmation option; only a new version of this preregistration could change it.

For orientation, the projection made from the smoke checkpoint alone (2026-11-28, §5.2) put the RL part of
G0 at about 106 GPU-hours (range 82–132) and G0 at about 111 (85–140): above the cap in the central
estimate. The gate exists because of this. The later extrapolation written by smoke OP's J2 (§5.4) gives 125.4
GPU-hours for all runs and 111.9 under the rule, smoke excluded; with S = 8.771 that is
about 134 and 121. Counted as the rule counts them, with S, both extrapolations are over the cap also after
the drop (the 11-28 one only because S is in the total), so on what is known at the freeze
the expected outcome of the gate is the stop of §4.5; the gate measures at 3.4B whether that holds.

### 4.4 The budget rule, applied once

At the gate, with S, R and M as above:

| total, all 10 runs | total without the second RL seed of pair C's large end | Action |
|---|---|---|
| ≤ 100 | — | release step c with all 10 runs |
| > 100 | ≤ 100 | drop `delphi-3e20-3.4Bparams-13.9Btokens__lrx1__s1` (its RL job, its evaluations and E9 jobs) and release step c with 9 runs; never a 1e21 run (§6 of v1.0; G0-i then has df 4) |
| > 100 | > 100 | stop (§4.5) |

The decision is written down once with its inputs (`ops/g0/decisions.json`). **The rule of §6 of v1.0 is
applied at this point and at no other: no run is dropped after the gate.**

This "once" is enforced by the submitter frozen here. While no job of step c is recorded the decision can be
corrected with a stated reason (the gate is still open; every superseded decision stays in the file's
history). Once a job of step c is recorded, a decision with another action than the recorded one, a new drop
above all, is refused with or without a reason. For every later batch that holds a job of step c the submitter takes the recorded action
and computes none: it checks that the projection file and the cap are those of the recorded decision and
that the total of the decided design (all 10 runs after "all"; the 9 remaining runs after "drop") is within
the cap, and otherwise refuses the batch (§4.5). **A drop, once recorded, is not undone:** if later jobs cost
less than projected and the total with all 10 runs comes back under 100, the dropped run stays dropped and
G0 goes on with 9 runs (bringing it back would be a choice made after G0 data were seen); if after "all" the
total passes 100, no run is dropped. The only
decisions that may be recorded after step c has started are a stop (§4.5), the same action again, and a
decision of the user that has first entered a v1.x, taken on cost numbers only. The decisions file is reported
with G0.

### 4.5 Stop at the gate, and overrun during G0

- **Stop at the gate.** The stop is recorded; nothing else is submitted; the gate run is halted at its next
  save by a stop-request file that makes the trainer end cleanly at the first step boundary after a save
  (light or full); the save and every record are kept and nothing is deleted. The projection with every term
  goes to the user. The halted run is not "finished" for the budget; the launcher refuses to start it again
  while the stop request is on file. v1.1 commits to the stop and provides no way to continue over the cap.
  Any continuation is the user's decision and a new version of this preregistration, frozen and posted before
  any further job, which states what had been seen at that time. What goes to the user after a stop is cost
  only (S, R, M and the range of each assumed term); until that version is frozen no reward or score of the
  gate run is read and its step-0 evaluation streams are not scored.
- **During G0.** After every finished job the accounting is recomputed (S + R + M). If it exceeds 100, for
  example through preemption losses, **submissions pause and the numbers go to the user. Running jobs are
  not stopped and no run is dropped:** the submitter refuses every batch of step c while the total of the decided design is
  over 100, and the tool records no drop and no other change of the action (§4.4). The submitter requires the
  projection file, and with it this comparison, for every job of step c. A resubmission of a job of the gate
  wave (the gate run's RL job, its step-0 evaluation jobs) or of a canary-only job is not required by the tool
  to carry the projection file; the main session passes `--projection` on every emit after the gate decision is
  recorded, with which the same comparison is made and the same refusal applies, and submits no such job while
  `account` reports a total over 100. For these jobs the pause is a rule of the main session, not of the tool. Because the running jobs
  go on, the GPU-hours actually spent can pass 100 while the user's answer is awaited; they are counted and
  reported. A total below the projection changes nothing either: the recorded design goes on. An RL job counts as finished only after the main
  session has recorded its job-end reason (last step reached) from the continuity record.
- Under §6 of v1.0 any missing run or save other than the droppable one makes the verdict INCOMPLETE, which
  counts as a fail of both gates. A stop or a pause does not change that rule; whatever the user then decides
  is written into v1.x before it is acted on.

### 4.6 QoS per job (V1)

For each job the submitter reads the stable QoS's pool at submission time and places the job there if it has
enough free GPUs after the jobs of the same batch already placed there; otherwise the job goes to the
preemptible QoS. A pool that cannot be read is a failed check, never a reason to use the preemptible QoS; a
fixed preemptible choice is refused while a job of the batch would fit the stable pool. Every job placed on
the preemptible QoS is written out as a departure line in the emitted file, and the QoS and the restart
count of every job are recorded and reported with G0. When the submitter's pool reading was checked (2026-11-29
about 01:3x) the stable pool had 8 GPUs, 7 in use by others, so most G0 jobs are expected to run on the
preemptible QoS. Both QoS use the same GPU product
(§2.4).

### 4.7 Preemption and continuity (V3, V22)

- GPU-hours lost to preemption count toward the budget: every incarnation of a job is summed from sacct.
- The site forces requeue on batch jobs of the account, so a preempted job is expected to come back under
  its own job id with a restart count; no smoke job was preempted, and the restart count that sacct shows for
  the first preempted job is reported. Both cases are defined:

  | Case | Reading, evaluation or NLL job | RL job |
  |---|---|---|
  | cancelled by the preemption | resubmitted by us under §11 of v1.0; the stream continues with the shards that are left | resubmitted by us under §11 of v1.0; the launcher resumes from the last save |
  | restarted by the scheduler under the same job id | takes over its own lock and continues with the shards that are left (unit-tested; not exercised on a GPU, §5.3) | **resumes from the last save.** A job restarted before its run has any usable save starts again at step 0 instead (the steps it redoes are recorded twice and must agree, §3.9); such a start has the 2,400 s start-up deadline, and the 3,600 s apply only to a start that resumes from a save. The launcher plans the restart as a resume with the arguments of the submission: it is not a resubmission of ours, needs no `_retryN` name and no 10-minute wait, writes into a job directory of its own (`jobs/<job id>_r<restart count>`), and every record it writes carries the restart count. Its watchdog and its start-up deadline count from its own start. Only a second start with the same job id AND the same restart count is refused. The restart passes without a retry on the strength of a job-start record of an earlier start of the same job id; a job restarted before any start of it wrote one takes the ordinary resubmission check with the arguments it was submitted with. Everything else that can refuse a start applies unchanged: a void continuity record, a stop request on file, a tracker and record that disagree (unit-tested with the real launcher and a fake trainer; not exercised on a GPU) |

  A step that a restart redoes is recorded twice and must agree with its first copy (§3.9). Because a restart
  releases the `afterany` successors of a job, the submitter lists successors that started while their
  predecessor was restarted (`recheck`), and those are resubmitted under the resubmission rule. With a restart
  that resumes, this is the ordinary course of a preempted RL job: each restart releases the run's CPU
  conversion jobs, its evaluation job and their markers early. A conversion job that finds no READY save
  fails without writing; the evaluation job evaluates the saves that exist and skips sets already complete;
  the rest (up to about nine jobs per restart) are resubmitted once the RL job has its finish record. No
  data is damaged by it; the steps are in `ops/g0/G0_PLAN.md`.
- Every resubmission made by us follows §11 of v1.0 unchanged: no earlier than 10 minutes after the job
  ended, the first and last 50 lines of its output read, a one-line root cause, at least one change, a
  `_retryN` name. A resubmitted RL job's line carries `--retry N --root-cause "…"` matching that name, and the
  launcher refuses a name and arguments that disagree in either direction (for which jobs the tool forces the
  resubmission form: §4.1).
- After a resume the continuity check must pass, else the run is discarded and rerun (§11 of
  v1.0): contiguous steps, the 64 prompt indices of each step, the learning rate against the formula of
  §3.2, scheduler updates = step − 1, step seeds per rp-seed-v1. The tool enforces it where a job starts: the
  launcher and the trainer refuse to start on a record that fails, with the run's learning rate and seed. At
  the end of every job the launcher writes the result of the same check, made without the run's learning rate
  (so without the comparison against the formula), into `continuity_check.json`; this does not change the
  job's exit code and does not hold back the conversion and evaluation jobs. For the last job of a run the rule
  is therefore applied by the main session: before it records the run's finish it reads `ok` through the
  monitor and runs `rp_runlib.py check` with the run's learning rate, seed and name on the full record, of
  which it reads the exit code only; a run that fails is discarded and rerun, and its evaluation shards are not
  aggregated. The check reads one reward field, the mean reward that the trainer stores in each step record, in
  two ways: a record whose value is missing or outside [0, 1] is an invalid record (an error, shown by the
  monitor as its class and step number only); for a redone step the steps whose two values differ are listed
  in `continuity_check.json` as a warning, which is not a failure and which the monitor does not show. "Reward curve
  continuous" in §11 of v1.0 is read as the continuity of what determines the rewards (data order, seeds,
  optimiser and scheduler state, weights resumed from the f32 save): rollouts are redrawn after a resume and
  are not reproducible token for token (§3.9), so the reward of a redone step is not expected to repeat. No
  reward value enters the pass/fail outcome beyond that range test, and none is displayed; the text of a range
  error holds the offending value (only a missing value or one outside [0, 1] can stand there) and is written
  to the job log when a start is refused and to the errors of `continuity_check.json` at the end of every job.
  The main session reads neither file except through the monitor, which shows the class and step number.

---

## 5 Engineering smokes that informed this version

All jobs ran on the smoke checkpoint, wrote under `runs/eng/`, and were read blind (§0.2). GPU-hours are
sacct elapsed × GPUs. Runbooks: `ops/smoke_20261128/RUNBOOK_R.md`, `RUNBOOK_V.md` (each with an errata
section from its review), `ops/v11/R2_SMOKE_RUNBOOK.md`, `ops/v11/OP_SMOKE_RUNBOOK.md`; reviews in
`ops/smoke_20261128/review_R/`, `review_V/`, `ops/v11/review_R2/`, `review_O/`, `review_P/`. The runbooks
are not frozen files.

| Smoke | Date | GPU jobs | GPU-hours |
|---|---|---|---|
| R (reading sampler, NLL, parity) | 2026-11-28 | 10 | 1.80 |
| V (verl integration) | 2026-11-28 | 15 | 4.567 |
| R2 (hardened readout) | 2026-11-28 | 11 | 1.359 |
| R + V + R2 (sacct sum of 2026-11-29: 7.7261) | | 36 | 7.726 |
| OP (orchestration and RL hardening) | 2026-11-29; J4 retry 2026-11-30 | 5 run (J4 first cancelled unstarted, then run as J4 retry) | 1.045 |
| all smokes = S of §4.3 at the freeze | | | 8.771 |

### 5.1 Smoke R

Jobs 599075, 599102, 599117, 599188, 599415, 599430, 599454, 599555, 599577, 599640.

| Check | Result | Job |
|---|---|---|
| sampling and bookkeeping | pass; 166,400 samples of a full base readout, 34,126 new tokens/s, longest shard 47 s | 599117, 599430 |
| text against the tokenizer's decode | 25,083 of 25,088 identical (§2.2) | 599102 |
| parity HF-f32 vs vLLM-bf16, next token, 64 prompts | max abs dlogp 0.101; top-1 64 of 64; rope scaling honoured | 599102 |
| redraw in the engine's default mode, same seeds | T = 1.0: 98.0–98.5 % of 4,096 samples token-identical; T = 0.4: 100 % | 599102 |
| kill and resume of a stream | pass; no duplicate, no leftover | 599117, 599430 |
| NLL backends hf vs vllm, 6,319 units | per-unit NLL_ms difference: mean −0.0011 and −0.0010, largest 0.167; each backend identical to itself between two jobs | 599430 and others |
| two-GPU data parallel | bookkeeping pass; content differs from the single-GPU draw in the default mode | 599454 |
| batch-invariant probe, before the settings of §2.4 | 6 of 7 engines byte-identical; one engine differed silently (599555) and the difference did not repeat on the same node (599640) | 599415, 599555, 599577, 599640 |
| certificate end to end (CPU) | 166,400 samples, 0 exceptions | CPU 599456 |

Two jobs failed at engine start for environment reasons (599075; 599188, a full `/tmp` on the node) and were
resubmitted under the rule.

### 5.2 Smoke V

Jobs 599066, 599096, 599110, 599170, 599444, 599587, 599657, 599748, 599735, 599815, 599954, 600063, 600199,
600221, 600294.

| Check | Result | Job |
|---|---|---|
| failures that became items of §3 | ROCR variable (599066); attention implementation, D7 (599096); agent-loop constructor, D8 (599110); micro-batch divisor, D9 (599170); HIP variable on 2 GPUs, D11 (600063) | as named |
| reference weights and step-0 export | bf16 reference identical to the base conversion, 113 of 113 tensors; step-0 export identical to the base, 113 of 113 f32 tensors (1 and 2 ranks) | 599110, 600221 |
| learning-rate schedule | every step record on the formula of §3.2 | 599815, 599954, 600221 |
| step time, 1 GPU, 0.36B | unfused 257.5 s (steps 2–6); fused 55.0 s (steps 2–11) | 599444; 599815 |
| start-up to the first rollout | 9 to 15.5 min | all |
| peak memory over the whole trace, and inside the 10-step window; utilisation in the window | 599815: 80.3 GiB, 79.5 GiB, 69.7 %. 599954: 83.2 GiB (reached during the resume), 74.8 GiB, 54.2 % | as named |
| kill after a light save and resume, against a straight run | indices, rates, step seeds and scheduler state equal on all 20 steps | 599735 + 599954 vs 599815 |
| E8 (b), steps drawn from identical weights in two runs | 982 and 980 of 1,024 trajectories identical (§3.9) | 599735, 599815 |
| E9 on the step-0 export, default engine mode | tensors identical; 956 of 1,024 samples identical (§3.10) | 599587 |
| one evaluation, with conversion and one engine start | 496 s (step 0), 410 s (step 20) | 599587, 600199 |
| 2 GPUs: steps, light saves, resume from a 2-rank save | work; data order equal to the 1-GPU run; 35.7 s per step; efficiency 1 → 2 GPUs 0.79–0.80 | 600221, 600294 |
| driver hang after the task runner died | job held an idle GPU 3 min 22 s until cancelled (§3.11) | 599735 |
| fused vs unfused, plain-model layout | forward log-probs bit-identical (599748); gradient 1 − cosine 3.6e-05 against a rerun floor of 4.3e-06, relative norm difference 0.85 % against 0.29 % (599657) — not the engine's layout (§3.5) | 599657, 599748 |
| G0 projection from this size alone | RL about 106 GPU-h (82–132); G0 about 111 (85–140); with the measured 2-GPU efficiency up to about 129 for RL | — |

Not exercised by smoke V: a full save from 2 ranks and its evaluation; the pin and READY repairs (§3.7); the
removal of a step-0 export.

### 5.3 Smoke R2

Jobs 600630, 600637, 600643, 600656, 600675, 600697, 600712, 600738, 600828, 600830, 600832.

| Check | Result | Job |
|---|---|---|
| the engine starts and compiles under the bi settings of §2.4 | pass | 600630 |
| paired canary, bi | 12 engines in 6 jobs on 4 nodes, 9 GPU UUIDs: one pre-canary hash; every post-canary equal to its pre-canary | 600630–600738 |
| shards, bi | 12 files, 3 distinct sha256, one per shard index: byte-identical across engines, jobs, nodes and a resume | 600637, 600643, 600656, 600675, 600738 |
| throughput bi against normal, same node | 34,653 vs 33,680 new tokens/s (ratio 1.03) | 600656, 600712 |
| real canaries in mode normal | 7 comparisons. Two engines, pre against pre: 116 and 119 of 128 identical. One engine, post against its own pre: 106, 106, 110, 110, 111. Six of the seven are below the earlier proposal of 118 (§2.6) | 600656, 600712 |
| deliberate canary mismatch (perturbed weights) | exit 42, no shard, diagnostics kept | 600697 |
| weight check | pass; a perturbed copy refused | CPU 600631, all |
| plain scancel; restart of the stream | whole shards only, each with its post-canary; no lock, no cache left; restart without duplicate | 600675, 600738 |
| second writer; same job name | refused (lock; wrapper) | 600830, 600832 |
| NLL, hf default | pass | 600828 |
| engine start to the first canary | 229–258 s | bi jobs |

Not run: the same-job-id requeue of a reading job (covered by a unit test only). One GPU showed a corrected
ECC error in its health record; its canary and shards were byte-identical to all others.

### 5.4 Smoke OP

Plan `ops/v11/OP_SMOKE_PLAN.md`, with the main session's change of 2026-11-29 that dynamic micro-batching
is not measured (§3.6). Every result in the two tables below, and in the table of §3.5, was typed from
`ops/v11/OP_SMOKE_RUNBOOK.md` into `prereg/v11_opsmoke_values.json` (§1) and filled from there; the test
settings written next to them (the 240 s idle window and the 210 s deadline shortened for the test, 12 steps,
saves 0 and 20) are those of the smoke plan as the runbook records them.

| Job | What | Result | Job id | GPU-hours |
|---|---|---|---|---|
| CPU preparation | real-verl tests, composition; the bench's CPU self-check (waived, below) | pass (prep 3 on its 3rd run); bench CPU self-check impossible, waived | — | 0 |
| J1 | bench in the engine layout: fused vs unfused (§3.5); GPU trace written line by line | pass | 602297 | 0.061 |
| J2 | one 1-GPU RL job, fixed micro-batches, fused kernels: 12 steps, the projection file through the real path, then a killed task runner and the idle rule | pass (12 steps; ended by the idle rule as intended) | 602371 | 0.483 |
| J3 | one evaluation job over two saves (steps 0 and 20), one engine per save | pass, in two jobs (step 0; step 20 after a SIGTERM and a resubmission) | 602295 and 602431 | 0.227 |
| J4 | 4 GPUs: 4-rank preflight with device_id, ended by the start-up deadline (shortened for the test); run after package Q, on the code frozen here | pass: 4-rank preflight ok, start-up deadline fired at 210 s, exit 71 | 610530 | 0.274 |

| Quantity | Value |
|---|---|
| J2 mean step time, steps 2–11 (s); smoke V measured 55.0 | 55.0 |
| J2 start-up, trainer start to job start (min) | 11.6 |
| J2 projection file written after step 10, complete | yes |
| J2 process groups that got a device id / created | 1 / 1 |
| J2 idle rule: seconds from the task runner's death to the kill (window 240 s in this test); exit code | 251.9; 70 |
| J3 engine start, step 0 and step 20 (s) | 263; 309 |
| J4 4-rank preflight (s); seconds waited by the deadline rule (210 s in this test); exit code | 23.9; 210.0; 71 |

Notes on these jobs.

- **The bench's CPU self-check was waived, once.** The smoke plan made a CPU run of the bench a condition of
  its GPU run. It cannot be met: torch 2.11's FSDP cannot be constructed on a node without an accelerator, so
  the bench's code path does not run on a CPU node at all (CPU job 602272 ended with that error; not a defect
  of the bench). The main session waived the condition for J1 with that reason, which J1's output prints.
  The self-check is therefore not a condition of anything in this document; the bench wrapper keeps the
  waiver as its stated second path.
- **J3 ran as two jobs.** The first was signalled before its second save (the time limit had not allowed for
  the wrapper's signal lead, §4.1); the resubmission skipped the completed save without an engine start and
  drew the second.
- **J2's trainer ended with code 134** (an abort inside the driver after the watchdog's TERM; no core file).
  The launcher reported the watchdog kill with exit code 70 as designed. Recorded; no action.
- **The projection file that J2 wrote is not a gate reading.** It extrapolates from the smoke checkpoint on
  one GPU (all runs 125.4 GPU-hours; 111.9 under the budget rule; smoke excluded). It shows that the file is
  written through the real path; the gate projection is the one of §4.2, measured at 3.4B.
- **J4 did not start in the first pass** (it waited 64 minutes on the account's GPU limit and was cancelled
  unstarted, 0 GPU-hours). It was run again after package Q had been deployed, under the resubmission rule,
  with the CPU dry run of its exact arguments first and `--signal` given on the command line
  (`ops/v11/J4_RETRY_PLAN.md`, not a frozen file); its row and the last row of the second table are filled
  from that run. It waited 34 minutes on the same limit, then ran on the listing frozen here (`rl/SHA256SUMS.rl`
  and `cluster/sbatch/rp_g0_SHA256SUMS` verified on the node). Within the 210 s deadline the trainer had not
  yet put the model on the GPUs, so J4 shows the 4-rank preflight and the deadline rule, not a 4-rank start of
  the trainer; its trainer ended with code 134 after the TERM, as J2's did.

Numbers of smoke OP that stand in the running text of this template and therefore do not pass through the
values file and its `--check`: in §3.5 the ratios 2.7 to 2.8 and 1.65 to 1.68 and the two pass times (4.4 s;
"32 s" rounds the runbook's two unfused passes, 33.09 s and 31.65 s); in §4.1 the 180 to 240 s and the signal
after 7 min 54 s of an 11-minute limit (J3); in the notes above 125.4, 111.9, 64 minutes, 34 minutes, 210 s
and 134; in §4.3 the 125.4 and 111.9 again, with the rounded sums 134 and 121 made from them and S. The 12,288
and the 54 of §2.2 come from `ops/v11/Q_e4/e4_textcheck_job608036.out` (CPU job 608036) and likewise do not
pass through the values file. The numbers of smoke OP were typed
from `ops/v11/OP_SMOKE_RUNBOOK.md` (its sha256 is in the values file). Those written before J4 (2.7 to 2.8,
1.65 to 1.68, 4.4 s and 32 s, 7 min 54 s, 125.4, 111.9, 64 minutes) were compared with it again in the review
of package Q (`ops/v11/review_Q/prereg_lens_notes.md`, F11); 180 to 240 s, 34 minutes, 210 s and 134 were
entered by the main session on 2026-11-30 and compared with the runbook in the review before the freeze
(`ops/v11/review_v11_final/`).

Not shown by any smoke, and first met by a registered job: a 4-rank worker group and a 4-rank step; the
2-GPU path with the device_id wrapper; any timing or memory at 1.4B or 3.4B; a full save at 3.4B; the paired
canary inside a multi-save evaluation job; the stop request on a GPU; a preemption of any job, and with it
the launcher's resume of an RL job restarted under its job id (§4.7); the E9 redraw (§3.10); bi identity at
hidden sizes 1,792 and 2,560; bi identity across shard compositions (§3.10). Not confirmed by any check: the
equality of the reward's text and the reading text as the week-1 file's E4 words it (§2.2).

---

## 6 Storage, and deletions that need the user's confirmation

| Kept until the G0 decision | Size |
|---|---|
| the bf16 copy of each evaluated save (`<run>/bf16/step_SSS`) | 2 bytes per parameter |
| the last light save of each run, after the full save of step 60 | 12 bytes per parameter |
| every full save (20, 40, 60) | 16 bytes per parameter |
| the step-0 export of each run | 8 bytes per parameter |
| all rollout dumps, including the superseded copies of redone steps | — |
| every engineering output of the smokes under `runs/eng/` | — |

Nothing is deleted without the user's confirmation, given on an itemised list with sizes. The step-0 export
is removed only by the hook's removal command, after the step-0 marker and both identity checks of §3.10
(in the fallback mode: the tensor identity plus a recorded count), and only on the user's word. This
replaces the week-1 file's automatic removal after the step-0 evaluation (V18).

## 7 What v1.2 will add

- The certificate decision. When the audit v2 labels are complete, the sha256 of the label file is
  published before the frozen scorer is run on it (§4.2 of v1.0); the scorer's decision ("default",
  "implicit" or "fail") is written by `src/rp_cert_decision.py` into `s0/audit_v2/certificate_decision.json`;
  that file, its sha256 and the certificate variant in force enter v1.2, before any certificate readout is
  computed on a main-protocol sample. G0 sampling does not wait for it; G0 aggregation of certificate
  readouts does.
- The engine mode in force for G0 (§2.6), the gate projection and the budget decision (§4.4), each with the
  file that records it.
- Any change of a constant or file of §1 made after this freeze, with its reason and what had been seen.
- The E2 analysis script and its tests, before any E2 RL evaluation is read (§7 of v1.0), enter the version
  current at that time.
