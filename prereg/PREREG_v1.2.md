# Preregistration v1.2 — Route Progress Below the Floor

**Changelog and addendum to v1.1: the Python environment is read once onto node-local disk; preflight stages; submitter gate and fixes; third-party notice**

- Status: version 1.2. This document is written with its values (no template, no fill script). The frozen
  `prereg/freeze.py` of v1.0 is run with `--manifest prereg/freeze_manifest_v1.2.txt --sums
  prereg/FREEZE_SHA256SUMS_v1.2 --filled prereg/PREREG_v1.2.md --template ''`; with an empty template it skips the
  template comparison and still verifies the sha256 this document cites in the table of §1 and in the inline
  citation of §6 against the files (the archive's sha256 in §1 is the value of `rl/rp_env.lock`, a listed file),
  then writes `prereg/FREEZE_SHA256SUMS_v1.2`. The sha256 of that listing is posted as
  release `prereg-v1.2` of the public repository by `prereg/publish_v12.py`; the release's server time is the time
  of the v1.2 freeze and is recorded in `prereg/FREEZE_RECORD.md`.
- Freeze procedure, in this order, each exit code read directly and written into `prereg/FREEZE_RECORD.md`
  (A = the four arguments above; `--force` is never used):

  | Step | Command (from the project root, `/usr/bin/python3 -I`) | Required |
  |---|---|---|
  | 1 | `prereg/freeze.py --root . --check` (the v1.0 listing) | exit 0 |
  | 2 | `python3 -m pytest -q tests/test_freeze_v11.py` (the v1.1 listing on the tree with its originals put back, against the posted hash) | exit 0 |
  | 3 | `prereg/freeze.py --root . A --dry-run` | exit 0 |
  | 4 | `prereg/freeze.py --root . A` | exit 0 |
  | 5 | `prereg/freeze.py --root . A --check`, steps 1 and 2 again | exit 0, three times |

- v1.0 and v1.1 stay in force except where a numbered item of §0.4 says otherwise. No file of the v1.0 listing
  changes. v1.2 changes 12 files of the v1.1 listing (§1); their v1.1 bytes are kept in
  `ops/v12/v11_originals/` (not posted; several hold cluster paths), so the v1.1 listing remains checkable file by
  file against its posted hash (`tests/test_freeze_v11.py`). Every other file of the v1.1 listing is unchanged.
- Revision history (times from `date`, +08:00): 2026-11-30 about 18:20 the account owner chose to prepare v1.2 (§0.3); 18:20 to 18:50 W1 to W4 written and the environment archive built and tested on CPU nodes (§2.3); 18:49 to 19:04 the GPU smoke of W1 (§2.4); 18:50 to 19:00 the v1.1 bytes of the changed files kept (Status); 19:05 to 19:20 an adversarial review of the code (three refute-first lenses and a verifier; 16 of 18 findings confirmed, one major: the G0 decisions file was taken out of the listing, §6); its code findings fixed and its other findings written into §2.5, §3 and §5 (19:20 to 19:30); 19:20 to 19:58 the test suites updated and run on the Mac and, for the tests that need torch, on CPU nodes with the staged interpreter (§1); two changes of `rl/rp_stage_env.sh` came out of that work (19:23 and about 19:47): a `tee` ended by SIGPIPE (tar stopped early) now gives exit 5 instead of 3, and the refusal message for a wrong archive layout lists the entries in C collation (`LC_ALL=C ls -A`), the same on every node; four tests of the submitter skip where `ops/g0/g0_plan.json` is absent (it exists on the Mac only). The final `rl/rp_stage_env.sh` staged the real archive in CPU jobs 616184 and 616185 (it was not run on a GPU node; the GPU smoke of §2.4 ran the version before these two changes). 20:12 a first freeze, not posted: the pre-publication check (three refute-first reviews: privacy, integrity, accuracy; all three "publish") found wording that overstated the preflight and other small inaccuracies, and the upstream NOTICE of verl 0.9.1, which §5 now carries; that listing was set aside unposted and the version frozen again after the corrections; the time of this freeze and the release's server time are in `prereg/FREEZE_RECORD.md`
- "§x of v1.1" points into `prereg/PREREG_v1.1.filled.md`; a bare "§x" points into this document.

---

## 0 Scope, what had been seen, and the decisions behind this version

### 0.1 Scope

v1.2 was not planned at this point. v1.1 §7 expected v1.2 to carry the certificate decision and the gate's
budget decision; both are still open. It was made now because the gate RL job could not start under v1.1: its
second attempt (job 613968) spent half an hour importing Python packages from the shared file system and was
killed by the start-up deadline before it had loaded its weights (§2.1). v1.2 does five things:

1. W1: every RL job and every reading job copies the project's Python environment (interpreter and packages) to
   node-local disk in one sequential read before anything imports from it; the archive it copies is pinned by
   sha256 (§2).
2. W2: the all-reduce preflight reports its stages as it goes, and a wait for the ranks ends with its result
   before the launcher's 45 s timeout (§3).
3. W3: the submitter's check that the protocol is frozen and posted learns about v1.2 (§4).
4. W4: two defects of the submitter found during the gate attempts are fixed (§4).
5. W5: the third-party licence notice that the account owner deferred to v1.2 is added (§5).

It also records, as v1.1 §7 asked, the engine mode in force for G0 (§6), and states what happens next in G0
(§7). It changes no recipe file, no gate criterion, no prediction, no budget rule, and neither value of the
start-up deadline.

### 0.2 What had been seen when this version was written

Everything below happened after the v1.1 freeze (release created 2026-11-29T23:57:33Z).

| Item | State at the time of writing |
|---|---|
| G0 jobs on registered bases | two canary-only reading jobs (wave 0, D-R5): 611242 (3.4B base, server43, 1,158 s, COMPLETED) and 611243 (1.4B base, server46, 888 s, COMPLETED); two attempts of the gate RL job on the 3.4B base: 611312 (FAILED, launcher exit 6: the preflight was ended by `timeout 45`; the job ran 47 s, on server53) and 613968 (FAILED, launcher exit 71, start-up deadline, server36, 40 min 43 s) |
| Quantities read from the canary-only jobs | the canary decision of each engine pair (pass, reference established), the canary hash, the number of requests (128) and of new tokens (7,401 and 7,666); wall times and the engine log's phase times; the read rate of the 3.4B weights (§2.5). No sample of the main protocol was drawn (canary-only jobs write no shard) |
| Quantities read from the gate RL attempts | the launcher's `.out` and `.err` (head and tail, through a filter that withholds any line with a reward, score or label word); the job directory through `cluster/rp_g0_monitor.py` (process snapshots, GPU memory and utilisation trace, `watchdog.json`, `continuity_check.json`, `timing.json`, the line count of `train.log` and its count of traceback and metric lines, never its content). Neither attempt reached its first step: no step record, no rollout, no reward exists |
| Engineering work for this version | CPU jobs 614358 (size of the shared venv), 615719 (failed at once: no space in `/tmp` of its node), 615744 (built and tested the archive), 615864 (staged the archive from `/public` on another node, preflight self-test), 616067 (staging after the review fixes, the launcher's dry run of the gate retry's arguments), 616114, 616137, 616156, 616184 and 616185 (the tests that need torch, with the staged interpreter, each after staging the real archive; §1); the GPU smoke 615900 on the smoke checkpoint (§2.4). Their quantities: sizes, file counts, seconds, sha256, exit codes, test counts, process states; for the GPU smoke also the bookkeeping fields of its job-start, step and timing records (job ids, code sha256, learning rate, index hashes, per-phase seconds), the step-0 tensor comparison and one exception line of its `train.log`, read through a filter for exception lines only (§2.4) |
| Quantities never read | reward, score, accuracy, pass rate, G, any certificate quantity, any audit label |
| Audit v2 labels | not rechecked since v1.1 |
| G0 decisions recorded | the engine mode (§6); no budget decision (the gate has not run) |

### 0.3 Decisions of the user (verbatim)

| Date (+08) | Decision, verbatim | Consequence in this document |
|---|---|---|
| 2026-11-30 about 10:40, licence notice (option label) | "留到 v1.2" | the notice of §5 is part of this version and of its post, not of v1.1's |
| 2026-11-30 about 18:20, after job 613968 (option label) | "Prepare v1.2 staging" | the answer to the question whether to prepare v1.2 with the environment on node-local disk or to stop G0 at that point: this version (W1 to W5) |
| 2026-11-27, before the v1.0 freeze | "继续推进。你可以直接在 lixuan27 的 github 上创建新仓库，预注册冻结后要公开发布" | v1.2 is posted like v1.0 and v1.1 (§1) |
| 2026-11-28 about 23:20, budget (option label) | "保持 100，超了就停" | unchanged: the cap is 100 GPU-hours including the smoke tests; the GPU-hours of the failed gate attempts and of the smoke of §2.4 count (§7) |
| 2026-11-28 about 23:20, cards (option label) | "稳定卡优先，可用 overflow（推荐）" | unchanged (§7) |

The question of 18:20 offered two answers: prepare v1.2 with the environment on node-local disk (recommended), or
stop G0 at that point; the message before it also described a third way, only lengthening the start-up deadline.
The account owner chose the first answer.

### 0.4 Numbered departures from v1.1

Class as in v1.1: P = plumbing (how something is run; what is computed is unchanged), X = execution and
accounting of G0, I = integrity rule.

| No. | Class | Departure | Section |
|---|---|---|---|
| W1 | P | RL and reading jobs run the Python environment from a node-local copy of a pinned archive, staged before the preflight; a staging failure is a new launcher / wrapper exit code 8; the node scratch of a job needs 19.7 GiB free instead of 8 GiB | §2 |
| W2 | P | the preflight writes its stages to stderr, stops at the first worker error, and its budget is 38 s plus one 3 s join deadline (was 40 s plus up to 4 × 2 s) | §3 |
| W3 | I | the submitter's frozen-and-posted check (a') follows the chain v1.1 → v1.2 instead of `freeze.py --check` on the v1.1 listing, which can no longer pass on the tree | §4 |
| W4 | X | the submitter no longer crashes when the sacct read of `--retry-of` fails, and accepts `--exclude-node` for a resubmission | §4 |
| W5 | I | third-party licence notice for the part of `rl/rp_trainer.py` adapted from verl 0.9.1 | §5 |

---

## 1 Files entering v1.2

Every file below is hashed into `prereg/FREEZE_SHA256SUMS_v1.2`; the authoritative list is
`prereg/freeze_manifest_v1.2.txt`. This document is in the listing and cannot state its own hash.
"changed" marks the 12 files of the v1.1 listing that v1.2 changes; their v1.1 bytes are under
`ops/v12/v11_originals/`.

| File and role | sha256 |
|---|---|
| prereg/freeze_manifest_v1.2.txt (list of the files frozen by v1.2) | a7c7af695c80cf5bd8e66730264aab4cf8bdfa3cfa9d0b266bb6f7f3e2859980 |
| prereg/publish_v12.py (publisher of v1.2: stages the upload set, pre-publish scans, one commit on the existing repository that adds the new files and updates the files of the v1.1 post that v1.2 changes, release prereg-v1.2) | 0d63ad5a11f772318640f2844fe45676a4f5583efb640fa2e31cd13d8791fe0a |
| tests/test_publish_v12.py (tests of that publisher against a fake API and a local repository) | a03119099214e8d5b4b1b85ab41de827754ae9fe9e1fb477588e5e22d6104640 |
| tests/test_freeze_v11.py (checks of the frozen state: v1.0 against its posted hash; v1.1 on the tree with its originals put back, against its posted hash; the chain v1.1 to v1.2) (changed) | d90b7c374cecef70c4395da74031883811ca9a734df13dbc0a6c6edbc9b81818 |
| THIRD_PARTY_NOTICES.md (third-party notice for the part of rl/rp_trainer.py adapted from verl 0.9.1 (W5)) | bd9f2b1d1c475fd33c854ef54ce2bd0c0fb708209a0dc68fed37212942ad7c7f |
| licenses/verl-0.9.1-LICENSE.txt (the Apache License 2.0 text of verl 0.9.1, copied unchanged from the installed distribution (W5)) | cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 |
| licenses/verl-0.9.1-Notice.txt (the attribution notice of verl 0.9.1 (Notice.txt of its source repository at tag v0.9.1), copied unchanged (W5)) | f40ed94400d2b9636afb1f8019ab817255b19892d426c40eebe0c60d4850a1c9 |
| rl/rp_stage_env.sh (stages the pinned environment archive on node-local disk and checks the staged interpreter (W1)) | 51d70e63b451b88aff9185e4a524b4d19c957f98c4642d5ecaf292d5327e4835 |
| rl/rp_env.lock (pins the environment archive: path, sha256, sizes, member count, Python version (W1)) | 111ec84d09ca5163771c1babaffdda4fc46c7eac23ad88f12ebbc69750cabc34 |
| env/rp_env_20261130.packages.txt (names and versions of the 256 distributions in the environment archive (W1)) | e52be0b0c4ec6e589669ecd2750f3cda2188473caf6c595b7f07ab9e878d893b |
| cluster/rp_build_env.sh (built the environment archive from the project .venv and its interpreter, and tested it (W1)) | e2bbdd5ef6979a88af047358fb72ff572e71b756fce2bbbfc2f415470a5919ac |
| rl/rp_runlib.py (launch plan with the staged interpreter, the environment lock and the staging budget (W1)) (changed) | 35931f5b6e363f28ca339d67af1882678766b0a4162fb07a5e5173db268f8b26 |
| rl/launch_rl.sh (launcher of one RL job: stages the environment before the preflight, exit 8 (W1)) (changed) | 8020c6fb53beaf5b67c6673b4c8671107b47fbca75462e0d9e5812425d5dd4db |
| rl/SHA256SUMS.rl (node-side listing of rl/, now 18 files with rp_stage_env.sh and rp_env.lock (W1)) (changed) | bddcf18dcf0f9dd7b570f1aadf2c7c43e617513e7ca95284928655696499c9e5 |
| cluster/sbatch/rp_g0_readout.sbatch (registered wrapper for reading jobs: stages the environment before the first phase, exit 8 (W1)) (changed) | 41133f8e245bd6054eef7842325f750fc6215255b93796144f4a74e77ec88c38 |
| cluster/sbatch/rp_g0_SHA256SUMS (node-side listing of the wrappers and the reading code, now with rl/rp_stage_env.sh and rl/rp_env.lock (W1)) (changed) | d6a40b4d75a610cabc7ab36fa022ed1e1f9e622ed8547cc4f66c1364a8937756 |
| rl/rp_preflight.py (all-reduce preflight with stage lines, early stop at the first worker error, budget 38 s + 3 s joins (W2)) (changed) | 1b29c6580c47de82bd193f03cf7f0ab1ec3852f27892d262a61419d2a40b609c |
| cluster/rp_g0_submit.py (submitter: v1.2 gate (a'), retry record fix, --exclude-node with --retry-of (W3, W4)) (changed) | ffde8aac757fc2ec01512162a4f7a98340e9b7d884098a5eb980f669990d3364 |
| tests/test_v12_package.py (tests of W1 to W4) | f98116ebe9d565d9c95d79a19c5f9ae047e06b51ae886fc1bbccf253bca9feef |
| tests/test_rl_integration.py (tests of the RL integration, updated for the staged environment) (changed) | b34e1bd51beecc3149cb6a986fcd6ba79a6ae2fd0f58340bbd285ada7b34c28c |
| tests/test_o_package.py (tests of package O, updated for the staged environment and the v1.2 gate) (changed) | ddec3ed3991d4e762e88fd71aaa0af42a93304547e505fa13adf95455c34170f |
| tests/test_p_package.py (tests of package P, updated for the staged environment) (changed) | 6b0d6e8a229aee9e272b28ed8a5deaa2e802506a172e344194470e80935a0b60 |
| tests/test_readout_pipeline.py (tests of the reading pipeline, updated for the staged reading wrapper) (changed) | 6d59f291a7c05550557b6f7994c76ee7d62a86cef07d68704a5a83be58463bb2 |

The environment archive itself (`env/rp_env_20261130.tar`, 10,476,789,760 bytes) is not in the listing and is
not posted: it holds third-party binaries (CUDA libraries, PyTorch, vLLM) under their own licences. It is pinned by
its sha256, 16bc7d8b0ba7fd0cd7ae1800ef10435d59397192633b61a50a04bca7a1e5308b, written in `rl/rp_env.lock` (listed above, and in both node-side listings
`rl/SHA256SUMS.rl` and `cluster/sbatch/rp_g0_SHA256SUMS`), and every job checks the sha256 of the bytes it extracts
against that value before it uses them. The names and versions of its 256 installed distributions are in
`env/rp_env_20261130.packages.txt` (listed and posted).

Publication: the files above are posted except those that hold cluster paths or cluster identifiers, withheld for
the reasons v1.1 gives (§1 of v1.1): `cluster/rp_build_env.sh`, `cluster/rp_g0_submit.py`, `cluster/sbatch/rp_g0_readout.sbatch`, `rl/launch_rl.sh`, `rl/rp_runlib.py`, `tests/test_o_package.py`, `tests/test_p_package.py`, `tests/test_readout_pipeline.py`. Their sha256 is posted in the listing. Files of the v1.1 post that
v1.2 changes are updated in place in the v1.2 commit; their v1.1 contents stay at tag `prereg-v1.1`.

Earlier tests that now fail by construction, left unchanged: the two tests of `tests/test_freeze.py` named in v1.1
§3.13, and `tests/test_fill_prereg_v11.py::test_real_node_side_listings_match_their_files`, which counts the
node-side listings of the working tree as v1.1 had them (16 + 6 files; with v1.2, 18 + 8). The v1.1 listing is
checked instead by `tests/test_freeze_v11.py`, on a copy of the tree with the v1.1 originals put back.

---

## 2 W1 — the Python environment on node-local disk

### 2.1 Why

| Observation | Source |
|---|---|
| the project's `.venv` on `/public`: 9,823 MiB in 85,568 files; a metadata walk of it (`du`) took 283 s, `find` 29 s | CPU job 614358, 2026-11-30 16:52 |
| gate attempt 613968 (server36, no earlier job of this project on that node): preflight passed in 28.6 s; the trainer then sat in state D at `epc_proc_wait_request` (the `/public` client) for its imports; its first own directory appeared 29.4 min after it started; GPU memory first rose at 35.0 min; at 40.0 min (2,400 s) the start-up deadline killed it with the 3.4B weights not yet on the GPUs | job directory, process snapshots, GPU trace |
| `import torch` alone from `/public`: 8.88 s in a parent and 9.42 to 9.50 s in each of 4 children at once (server53, 13:46); 10.78 s and 10.1 s in the health probes of 15:32 and 15:45 | CPU probes 612537, 613450, 613678 |
| the shared file system had episodes of trouble the same day: 08:01 to 08:11 (the two canary-only jobs, on two nodes, logged nothing from their weight checks to 08:11:20, for about 10 and 6 min, and every later engine phase of both carries the same timestamps; a stall of the shared file system is the likely cause, not diagnosed), 14:05 to 15:20 (submissions refused with I/O errors, probe jobs failed) | G0 run log |

v1.1 §3.11 set the start-up deadline at 2.6 times the longest start-up measured at 0.36B (15.5 min); those
start-ups imported from `/public` without such an episode. A 3.4B start has not been measured to its end; 613968
shows that the package reads alone can take most of the 2,400 s. Lengthening the deadline would have kept every
start exposed to that rate (and to the cost of a killed start, about 4 GPU-hours at 60 min on 4 GPUs); W1 removes the
many small reads instead, and leaves the deadline as it is.

### 2.2 What a job does now

- The archive `env/rp_env_20261130.tar` holds two trees, byte for byte as they were on `/public` when it was built
  (CPU job 615744, 2026-11-30 18:35 to 18:43): `python/` = the uv-managed CPython 3.12.13 the venv was created from,
  `venv/` = the project `.venv`. 98,784 members, 10,370,540,947 bytes unpacked.
- `rl/rp_stage_env.sh` (called by `rl/launch_rl.sh` and by `cluster/sbatch/rp_g0_readout.sbatch`): refuses unless
  the target does not exist and its file system has the unpacked size plus 2 GiB plus a reserve of 8 GiB for the
  job's own caches free; its FIFO and the stream's sha256 sit in a work directory next to the target, removed on exit; reads the archive once,
  sending the same bytes to `sha256sum` (through a FIFO) and to `tar -x`; removes the copy unless the sha256 equals
  the pinned one; points `venv/bin/python` at the staged interpreter and rewrites the `home` line of
  `venv/pyvenv.cfg` (the two places through which the interpreter finds itself; console scripts in `venv/bin`
  still name the shared venv in their first line, and no job starts one); then starts the staged interpreter with `-I` and
  requires `sys.prefix`, `sys.base_prefix`, the standard library and the packages torch, vllm, ray, verl,
  transformers and triton to resolve inside the copy (nothing is imported in that check). Exit codes 2 to 6 name
  the failing step.
- RL jobs (`rl/launch_rl.sh`): staging runs after the job directory is created and before the preflight, under
  `timeout -k 15 1200` (`ENV_STAGE_TIMEOUT_S` in `rl/rp_runlib.py`), as a background child with an interruptible
  wait, so that a SIGTERM from the scheduler ends it at once (exit 143). The copy is the `env/` directory of the
  job's node scratch (`/tmp/rp_<job>`, `/dev/shm/rp_<job>` if `/tmp` lacks room), removed with the scratch at
  the end of the job. The preflight, the trainer and every process they start (Ray workers and vLLM engine
  processes start `sys.executable`), the watchdog and the launcher's tail run the staged interpreter. A failure or
  a timeout ends the job with exit code 8 (new) before the preflight; at most 20 min × the job's GPUs are spent on
  it. The launch plan names the staged interpreter, the archive, its sha256 and the budget (`env_stage`), and
  refuses a job whose lock is invalid or whose archive is missing or has the wrong size; the node scratch must have
  8 GiB + the unpacked size + 2 GiB free (about 19.7 GiB; the CPU dry run of a job's arguments does not require it,
  since it runs on another node).
- Reading jobs (`cluster/sbatch/rp_g0_readout.sbatch`, section 3b): the same staging before the first phase, into
  the first node cache base with room (`<base>/rp_readout_<job>_env`, removed by the wrapper's exit handler);
  exit 8 if it fails. The evaluation jobs of the gate (§4.1 of v1.1) are reading jobs.
- The start-up deadline (2,400 s for a fresh start, 3,600 s for a resume; v1.1 §3.11) is unchanged and still
  counts from the trainer's start, i.e. after staging. The projection's start-up term (v1.1 §4.3) is measured from
  the launch plan's time, before staging, so it includes the staging time.

### 2.3 Measurements before the freeze

| Measurement | Value | Job, node |
|---|---|---|
| tar of the venv and the interpreter read from `/public` (85,568 + interpreter files) | 363.3 s | 615744, server12 |
| archive size; members; unpacked size | 10,476,789,760 bytes; 98,784; 10,370,540,947 bytes | 615744 |
| staging from a node-local copy of the archive (read, sha256, extract) | 43.0 s | 615744, server12 |
| imports from the staged copy: torch, transformers, ray, vllm, verl's trainer module (two runs) | 5.66 s and 5.44 s in total (torch 1.2 s) | 615744, server12 |
| copy of the archive to `/public`, read back for its sha256 | 40.6 s (246 MiB/s) | 615744, server12 |
| staging from `/public` on a node that had not read it (read, sha256, extract) | 154.6 s (about 68 MB/s) | 615864, server01 |
| the same imports from that staged copy | 6.31 s | 615864, server01 |
| preflight self-test with the staged interpreter (gloo, 2 processes) | ok, 3.6 s, every stage line present | 615864, server01 |
| GPU smoke: staging from `/public` on a GPU node (read, sha256, extract) | 113.1 s | 615900, server30 |
| GPU smoke: preflight with the staged interpreter (1 GPU, NCCL) | ok, 4.1 s | 615900, server30 |
| GPU smoke: trainer start to its job-start record | 150 s (smoke OP's J2 under v1.1: 697 s; 0.36B start-ups under v1.1: 9 to 15.5 min) | 615900, server30 |

At the 45 MB/s floor that the start-up deadlines already assume (v1.1 §3.11), staging takes about 233 s;
the budget of 1,200 s covers a read rate down to about 9 MB/s.

### 2.4 GPU smoke of W1 (engineering, smoke checkpoint)

Job 615900 (`rp_eng_O_v12stage`, smoke checkpoint, 1 GPU, the preemptible QoS, server30; 2026-11-30 18:54:05 to 19:03:38, 573 s, 0.159 GPU-hours, counted as smoke), arguments `--eng v12stage --stop-after 20 --die-at-step 2 --watchdog-s 240`, on the deployed v1.2 code before the review fixes of §2.2 (the stager's reserve and work directory, the dry run's space rule, the preflight's error print; the staging path itself is the same). Staging 113.1 s, interpreter check ok; preflight ok in 4.1 s with every stage line; trainer started 18:56:05 and wrote its job-start record 150 s later, with every Ray worker reporting the code sha256 the launcher had verified; the step-0 export was identical to the base; step 1 took 70.55 s and step 2 57.47 s (smoke OP's J2 under v1.1: 122.3 s and a 54.98 s mean for steps 2 to 11). Quantities read: timing, process states, the job-start and step records' bookkeeping fields and the exception line below; no reward, score or rollout.

The injected death at the start of step 3 (DIED_AT_2, 19:00:44) ended the task runner; this time Ray raised `ActorUnavailableError` in the driver after 171 s and the trainer exited with rc 1 (sacct FAILED 1:0), before the 240 s idle window of the watchdog. In smoke OP's J2 the same injection left the driver blocked and the watchdog fired (exit 70). Both are endings of an injected fault; neither depends on W1.

### 2.5 What W1 does not change, and residual risks

- Unchanged: the interpreter and the installed packages (the same files, now read from a copy whose sha256 is
  checked), the project code under `rl/` and `src/`, the recipe, the model weights and data (still read from `/public`; the 3.4B weights were read at about 836 MB/s per worker by the
  canary jobs' weight check, 2026-11-30 08:01 and 08:05), every protocol constant.
- New dependency: the archive on `/public` must stay as built (`chmod a-w`; any change of its bytes is refused by
  every job). A rebuild of the environment is a new archive, a new lock and a new v1.x.
- Not staged: the CPU stages of the evaluation chain (`cluster/sbatch/rp_eval_cpu.sbatch`: conversion, marker,
  comparison jobs) and the launcher's first steps before staging (listing check, launch plan) still run the
  shared `.venv` on `/public`, as in v1.1, and the project code under `rl/` and `src/` is still read from `/public`
  (a few dozen files). The shared `.venv` must therefore stay as built as well; nothing compares it with the lock.
- The node scratch is chosen as one directory for the staged environment, the compile caches, Ray's session
  directory and `TMPDIR`: on a node whose `/tmp` has less than about 19.7 GiB free, all of it goes to `/dev/shm`
  (memory, charged to the job), where v1.1 kept the caches on `/tmp` down to 8 GiB.
- Two jobs of this project that stage on one node at the same moment each check the free space for themselves; in
  a narrow band of free space the second can find less room for its caches than the rule above intends. The
  nodes seen so far had several hundred GB free in `/tmp`, or none.
- A node whose `/tmp` and `/dev/shm` both lack about 20 GB refuses the job at the plan (before staging).
- A job killed with SIGKILL can leave its node scratch, now about 10 GB larger, in `/tmp` (or `/dev/shm`): the
  launcher removes it at its very end, after its tail, and a cancel leaves 30 s before SIGKILL, which a slow tail
  can exceed. Nothing removes such a leftover automatically; it is listed and removed by hand, with the user's
  confirmation like any deletion.
- Exit code 8 means "environment staging failed" for the RL launcher and the reading wrapper, but "listing
  mismatch" for the CPU evaluation wrapper `cluster/sbatch/rp_eval_cpu.sbatch` (unchanged): the job name tells which.
  Two unchanged frozen files keep comments that v1.2 makes stale: the exit-code list in the header of
  `cluster/sbatch/rp_g0_rl.sbatch` (no 8) and the interpreter path in the header of `rl/rp_trainer.py`.
- The staging read itself goes through the same file system: during an episode like 08:01 to 08:11 it is slower;
  the 1,200 s budget bounds the cost.

---

## 3 W2 — preflight stages

Job 611312 ended with `timeout 45` (rc 124) and an empty `preflight.json` and `preflight.err`: v1.1's preflight
printed one JSON at the very end, and its budget (40 s from before `import torch`) plus its joins (up to 4 × 2 s)
could exceed the launcher's 45 s, so a hang anywhere looked the same. `rl/rp_preflight.py` now:
- writes every stage to stderr at once (flush), with the seconds since it started: the parent's `import torch`,
  the CUDA device count, the spawn, and per rank its start, `import torch`, device, `init_process_group` and the
  all-reduce rounds (`preflight.err` in the job directory);
- prints the first worker error when it arrives and stops waiting for the other ranks;
- has a budget of 38 s and one shared join deadline of 3 s for all children, then KILL, so that a wait for the ranks
  ends with its JSON before the launcher's `timeout 45`; the budget is checked in that wait only, so a stall in the
  parent's own `import torch`, CUDA initialisation or spawn still ends at `timeout 45` without JSON, and the stage
  lines then show where it stopped;
- adds `missing_ranks` to its JSON;
- and the launcher prints the last 60 lines of `preflight.err` into the job's output when the preflight fails.
The check itself (device, matmul, all-reduce sums with `device_id`) is unchanged.

---

## 4 W3, W4 — submitter

- W3. `cluster/rp_g0_submit.py` check (a') required the v1.1 listing to verify on the tree (`freeze.py --check`).
  v1.2 changes files of that listing, so that check can no longer pass. Once `prereg/FREEZE_SHA256SUMS_v1.2`
  exists, (a') is the chain: every file of the v1.1 listing has its v1.1 sha256 in the tree, or is listed again in
  v1.2 with its current sha256 (a v1.1 file changed without a v1.2 entry is refused); the three pinned files
  (`rl/SHA256SUMS.rl`, `cluster/sbatch/rp_g0_SHA256SUMS`, `s0/data/checkpoint_sha256.txt`) have the sha256 of the
  latest listing that names them; `freeze.py --check` passes on the v1.2 listing; and both releases are posted (the
  records `prereg/publish_result_v1.1.json` and `prereg/publish_result_v1.2.json` name their listings as they are).
  Check (a) (the v1.0 listing) is unchanged.
- W4 a. When the sacct read of the job given to `--retry-of` failed, `retry_check` returned a short record and the
  emit crashed (`KeyError: 'name'`, nothing emitted; 2026-11-30 15:49 and 15:50). The short record now carries every
  key, the emit completes and reports NOT SUBMITTABLE.
- W4 b. `--exclude-node <node>` was accepted only for the E9 redraw; the resubmission 613968 needed `--exclude=server53`
  added to the emitted line by hand. It is now also accepted with `--retry-of` (one node name), and the emitted line
  carries `--exclude=<node>` after the GPU request. The reason belongs in `--change`.

---

## 5 W5 — third-party notice

`rl/rp_trainer.py` (posted since v1.1) contains a task runner adapted from `verl.trainer.main_ppo.TaskRunnerV1` of
verl 0.9.1 (Apache License 2.0). `THIRD_PARTY_NOTICES.md` names the adapted part and the changes made to it, and
`licenses/verl-0.9.1-LICENSE.txt` is the licence text copied unchanged from the installed distribution. The
installed distribution has no NOTICE file, but verl's source repository has one at tag v0.9.1 (`Notice.txt`, one
copyright line); Apache-2.0 §4(d) asks that its attribution notice go with a derivative work, so it is copied
unchanged into `licenses/verl-0.9.1-Notice.txt` and quoted in `THIRD_PARTY_NOTICES.md`. All three are posted with
v1.2. `rl/rp_trainer.py` itself is unchanged: it is frozen, every Ray worker checks its sha256, and its
section comment already names the verl class it adapts; a change notice inside the file waits for the next version
that has to change the file for another reason.

---

## 6 Engine mode in force for G0

`ops/g0/decisions.json` (sha256 ff3b120826d04e2a2f121abb7ee80dd1f2dce178cade66c7bcd3987466d7bc80 at this freeze) records the engine mode decided after the two
canary-only jobs of wave 0: `bi`, decided 2026-11-30 08:22:03 by `cluster/rp_g0_submit.py decide --engine-mode bi`,
on canary jobs 611242 and 611243 (both canaries passed and established their references). The file is not in the
v1.2 listing: the submitter rewrites it with every later decision (the gate's budget decision is the next), and a
listed file would then fail the listing check of every later submission. This is the first of the two G0 decisions v1.1 §7
expected in v1.2; the budget decision at the gate is not made yet (§7).

---

## 7 What happens next in G0

- The gate RL job is resubmitted once v1.2 is posted, as `_retry2` under the resubmission rule (v1.1 §4; root
  cause: 613968 was killed at the start-up deadline while importing from `/public`; change: W1). The gate wave then
  proceeds as v1.1 §4.1 to §4.5 state; nothing of the gate rule changes.
- GPU-hours so far (sacct; all count toward the cap of 100):

| Item | GPU-hours |
|---|---|
| smoke tests before G0 (S of v1.1 §4.3) | 8.771 |
| GPU smoke of W1, job 615900 (smoke) | 0.159 |
| canary-only job 611242 (3.4B) | 0.643 |
| canary-only job 611243 (1.4B) | 0.493 |
| gate RL attempts 611312 and 613968 | 2.767 |
| total (cap 100) | 12.834 |

The rows are rounded to 0.001 GPU-hours; the total is the sum of the unrounded values (12.8339; `cluster/rp_g0_submit.py
account`, 2026-11-30 19:21:14).

## 8 What v1.3 will add

The items of v1.1 §7 that this version does not settle: the certificate decision (before any certificate readout
of a main-protocol sample is computed), the gate projection and the budget decision with the files that record
them, the E2 analysis script and its tests (before any E2 RL evaluation is read), and any later change of a
frozen constant or file, with its reason and what had been seen.
