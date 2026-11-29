#!/usr/bin/env python3
"""RouteProgress G0 monitor: the ONLY way to look at a running or finished RL job (package O, item 9).

Blind by construction (PREREG section 11; smoke brief rule 2). Every sub-command prints from an ANCHORED
WHITELIST of timing / memory / throughput / lr / step keys. There is no blacklist mode and no "show
everything" switch: a key that is not on the whitelist is not printed, whatever its name. The whitelist is
closed in every place: metric keys are an explicit enumeration matched with fullmatch (no wildcard after
timing_s/); the VALUE of a whitelisted key is printed only if it has the listed shape (a number, a short
one-line string, a list of those, or a nested object whose own keys are listed), otherwise a placeholder;
free-text error messages of continuity_check.json are reduced to counts per fixed message template.
Not on the whitelist although they are not rewards: response_length/*, prompt_length/*, global_seqlen/* and
perf/total_num_tokens (each gives the mean response length, the prompts being fixed). perf/throughput stays
(tokens per second: item 9 of the spec names throughput).

    train.log (runs/{rl,eng}/<run>/jobs/<job>/train.log) holds verl's console metric lines
    ("step:N - critic/score/mean:... - ..."), i.e. rewards and scores, and can hold decoded samples.
    It must NEVER be tailed, grepped, cat-ed or copied raw. `metrics` below prints the whitelisted
    keys of its metric lines and nothing else; `log-stats` prints counts only.
    The rollout dumps (jobs/<job>/rollouts/<step>.jsonl: gts, input, output, score) are never opened here.

    rp_g0_monitor.py cont <continuity.jsonl> [--job ID] [--restart K] [--kind K] [--last N]
        continuity records, whitelisted keys per record kind (never mean_reward, signal_groups, kl_loss, grad_norm)
    rp_g0_monitor.py metrics <train.log> [--last N]      whitelisted keys of verl's per-step metric lines
    rp_g0_monitor.py log-stats <train.log>               line counts and file times only, no content
    rp_g0_monitor.py tb <tensorboard dir> [--tags]       whitelisted scalar tags of the job's event file
    rp_g0_monitor.py gpu <gpu_trace.csv> [--expect-gpus N] [--last-rows N]
        per-GPU utilisation and memory, and their balance across the GPUs (item 7: 4-GPU path)
    rp_g0_monitor.py job <job dir>                       timing.json, g0_projection.json, watchdog.json, preflight,
                                                         continuity check (counts per error template), file sizes
    rp_g0_monitor.py pair <continuity A> <continuity B>  per-step equality of indices / lr / step_seed (no values)

Standard library only (`tb` needs the tensorboard package of the project environment). Exit code 0, or 3
when a stated expectation fails (`gpu --expect-gpus`, `pair`).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import sys

# ---- whitelists (closed: explicit enumerations, matched with fullmatch) -----------------------------------
TIMING_KEYS = ("gen", "reward", "old_log_prob", "ref", "adv", "update_actor", "update_weights", "save_checkpoint")
#   ("reward" here is verl's timing phase: the seconds the reward function took, never a reward)
TOKEN_TIMING_KEYS = ("gen", "old_log_prob", "ref", "adv", "update_actor")
METRIC_OK = re.compile(
    r"(?:"
    r"timing_s/(?:" + "|".join(TIMING_KEYS + ("step",)) + r")"
    r"|timing_per_token_ms/(?:" + "|".join(TOKEN_TIMING_KEYS) + r")"
    r"|perf/(?:time_per_step|throughput|max_memory_allocated_gb|max_memory_reserved_gb|cpu_memory_used_gb)"
    r"|perf/mfu/(?:actor|actor_infer)"
    r"|actor/perf/(?:max_memory_allocated_gb|max_memory_reserved_gb|cpu_memory_used_gb)"
    r"|actor/lr"
    r"|training/(?:global_step|epoch)"
    r")")
METRIC_LINE = re.compile(r"(?:^|\s)step:\s*(\d+)\s+-\s+\S+:")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

# value shapes: S a number / bool / null / one-line string of at most 300 characters; SL that or a list of
# such; NUM a number / bool / null; TXT a string of at most 8,000 characters; ("list", shape);
# ("map", key pattern, shape); {key: shape} a nested object of which only the listed keys are shown.
S, SL, NUM, TXT = "S", "SL", "NUM", "TXT"
WITHHELD = "[withheld: value not of the whitelisted shape]"
BY_GPU = ("map", r"\d{1,3}", NUM)
SIZE = r"\d+(?:\.\d+)?B"
HASHES = ("map", r"[A-Za-z0-9_]{1,40}\.py", ("hex", 64))
CONT_KEYS = {
    "step": ("kind", "step", "slurm_job", "lr", "lr_after", "sched_updates", "n_traj", "step_seed", "seed_rule",
             "elapsed_s", "time", "t_unix", "run", "rl_seed", "restart_count"),
    "job_start": ("kind", "slurm_job", "resume_step", "retry", "root_cause", "registered", "rl_seed", "lr", "host",
                  "seed_rule", "light_interval_s", "stop_after_step", "torn_lines", "pinned_repaired", "ready_repaired",
                  "n_workers", "time", "t_unix", "run", "restart_count", "scheduler_restart", "launch_t_unix"),
    "full": ("kind", "step", "dir", "slurm_job", "light", "time", "repaired"),
    "light": ("kind", "step", "dir", "slurm_job", "light", "time", "repaired"),
    "step0": ("kind", "step", "export", "saved_by_this_job", "seconds", "slurm_job", "time", "t_unix", "restart_count"),
    "job_end": ("kind", "last_step", "reason", "slurm_job", "time", "t_unix", "stop_file", "restart_count"),
    "timing": ("kind", "step", "slurm_job", "light_save_s", "step_wall_s", "time", "t_unix", "restart_count"),
    "step0_removed": ("kind", "run", "dir", "time", "engine_mode", "condition", "n_identical", "n"),
}
CONT_NESTED = {
    ("job_start", "decision"): ("action", "resume_step", "reason", "torn_lines", "from_step0_export"),
    ("job_start", "probe"): ("rank", "lr", "sched_updates", "optimizer", "master_dtype", "autocast_dtype", "ref_dtype",
                             "save_contents", "betas", "eps", "weight_decay", "host", "pid"),
    ("job_start", "ref_compare"): ("identical", "common", "equal", "n_only_file", "n_only_model", "dtype_pairs", "dir"),
    ("step0", "compare"): ("identical", "common", "equal", "max_abs_diff", "elements", "dtype_pairs", "n_only_a", "n_only_b"),
    ("timing", "timing_s"): TIMING_KEYS,
}
CONT_SHAPED = {      # keys of a record whose value is a structure with its own listed keys
    ("job_start", "code_sha256"): {"task_runner": HASHES, "expected": S, "workers": ("list", HASHES)},
    ("job_start", "pg"): ("list", {"calls": NUM, "device_id_added": NUM, "last_backend": S}),
}
CHECK_KEYS = ("ok", "last_step", "n_step_records", "redone_steps", "save_steps", "n_jobs", "torn_lines")
ERROR_TEMPLATES = (      # messages of rp_runlib.verify_continuity; an error is shown as its class and step number only
    ("step_without_record", r"step \d+: no record"),
    ("prompt_index_count", r"step \d+: needs \d+ distinct prompt indices"),
    ("prompt_index_range", r"step \d+: prompt index outside 0\.\.\d+"),
    ("redone_step_indices_differ", r"step \d+: redone step has different prompt indices"),
    ("redone_step_lr_differs", r"step \d+: redone step has a different lr"),
    ("redone_step_seed_differs", r"step \d+: redone step has a different step seed"),
    ("step_seed_rule", r"step \d+: step seed is not rp-seed-v1 step_seed\(.{0,40}\)"),
    ("record_of_another_run", r"step \d+: record of run .{0,200}, expected .{0,200}"),
    ("lr_off_schedule", r"step \d+: (?:logged )?lr \S+ is not (?:the schedule value )?\S+"),
    ("optimizer_update_count", r"step \d+: -?\d+ optimizer updates before the step, expected -?\d+"),
    ("step_value_outside_unit_interval", r"step \d+: mean reward .{0,40} outside \[0, 1\]"),
    ("prompt_index_reused", r"step \d+: prompt index \d+ already used by step \d+"),
    ("full_save_record_missing", r"step \d+: no full-save record"),
    ("resume_without_save_record", r"job \S+: resumed from step \d+, which has no save record"),
    ("resume_beyond_last_step", r"job \S+: resumed from step \d+ beyond the last recorded step \d+"),
)
PHASES = {k: NUM for k in ("gen", "old_log_prob", "ref", "update_actor", "update_weights", "reward", "adv")}
PER_SIZE = {k: NUM for k in ("hidden_size", "gpus", "step_gpu_s", "step_wall_s", "trainer_gpu_s", "gen_gpu_s", "other_gpu_s",
                             "steps_gpu_h", "startup_gpu_h", "saves_gpu_h", "evals_gpu_h", "run_gpu_h", "train_job_wall_h",
                             "eval_gpu_h_each", "identity_gpu_h", "rl_job_gpu_h", "rl_job_gpu_h_exact", "run_gpu_h_exact")}
# rl/rp_runlib.py PROJECTION_ASSUMPTIONS plus the derived total "readouts_gpu_h" (package P: the readout cost is
# kept per job kind; the total is written into the file's assumptions)
ASSUMPTION_KEYS = ("steps", "evals_per_run", "eval_gpu_h_3.4B", "eval_gpu_h_1.4B", "eval_gpu_h_0.36B",
                   "identity_gpu_h_per_run", "readout_gpu_h_per_base", "nll_gpu_h_per_base", "canary_gpu_h_per_job",
                   "readouts_gpu_h", "full_saves", "light_interval_s", "full_over_step0_bytes", "light_over_step0_bytes")
INCARNATION = {"steps": ("list", NUM), "n_step_records": NUM, "consecutive": NUM}     # one start of a job: step numbers, counts
TERM = r"[A-Za-z0-9_.]{1,40}"          # name of a cost term of the projection (a GPU-hour figure, never a reading)
JOB_FILES = {      # files of a job directory written by rl/rp_runlib.py from timing and memory only
    "timing.json": {"ok": S, "reason": S, "steps": ("list", NUM), "seconds_per_step_mean": NUM, "seconds_per_step_max": NUM,
                    "seconds_per_step_min": NUM, "gpus": NUM, "projected_hours_100_steps": NUM,
                    "projected_gpu_hours_100_steps": NUM, "projected_gpu_hours_60_steps": NUM,
                    "sm_util_mean_by_gpu": BY_GPU, "peak_mem_GiB_by_gpu": BY_GPU, "sm_util_mean": NUM, "sm_util_ge_60": NUM},
    "g0_projection.json": {
        "ok": S, "reason": S, "kind": S, "job_id": S, "gpus": NUM, "hidden_size": NUM, "measured_size": S,
        "measured": {"steps": ("list", NUM), "step_wall_s_mean": NUM, "step_wall_s_min": NUM, "step_wall_s_max": NUM,
                     "phase_s_mean": PHASES, "per_phase_records": NUM, "light_save_s": ("list", NUM), "step0_export_s": NUM,
                     "startup_wall_s": NUM, "gpu_seconds_per_step": NUM, "sm_util_mean": NUM, "sm_util_mean_by_gpu": BY_GPU,
                     "peak_mem_GiB_by_gpu": BY_GPU, "sm_util_ge_60": NUM},
        "per_size": ("map", SIZE, PER_SIZE),
        "g0": {"runs": ("map", SIZE, NUM), "rl_gpu_h_all_runs": NUM, "rl_gpu_h_budget_rule": NUM, "readouts_gpu_h": NUM,
               "total_gpu_h_all_runs": NUM, "total_gpu_h_budget_rule": NUM, "total_gpu_h_all_runs_exact": NUM,
               "total_gpu_h_budget_rule_exact": NUM, "total_gpu_h_all_runs_range_of_assumed_terms": ("list", NUM),
               "assumed_terms_gpu_h_all_runs": NUM, "budget_rule": S, "excludes": S},
        "not_measured": ("list", S),
        "assumed_terms": ("map", TERM, {"gpu_h": NUM, "range": ("list", NUM), "assumed": NUM, "overridden_by_hand": NUM}),
        "measured_terms": ("map", TERM, {"gpu_h": NUM, "source": S, "replaces_assumed": NUM, "assumed_range": ("list", NUM),
                                         "derived": NUM}),
        "assumptions": {k: NUM for k in ASSUMPTION_KEYS}, "formula": TXT,
        "extrapolated": NUM, "time": S, "blind": S,
        # package Q (item 7): which incarnation of the job was measured, and where the one-off cost came from
        "restart_count": NUM, "steps_consecutive": NUM, "n_steps": NUM, "incarnation_rule": TXT,
        "incarnations": ("map", r"\d{1,3}", INCARNATION),
        "one_off": {"job_id": S, "restart_count": NUM, "startup_wall_s": NUM, "step0_export_s": NUM, "launch_from": S},
        # review_Q C2 / F3 / F4: whether this is the file the incarnation rule gives, and the table it is checked on
        "chosen_by_rule": NUM, "assumptions_changed_by_hand": ("list", S),
        "rule": {"job_id": S, "restart_count": NUM, "one_off_job_id": S},
        "run_jobs": ("list", {"job_id": S, "incarnations": ("map", r"\d{1,3}", INCARNATION)})},
    # the watchdog's marker: the idle rule (kind "idle") or the start-up deadline (kind "startup_deadline")
    "watchdog.json": {k: S for k in ("fired", "kind", "exit_code", "time", "t_unix", "job_id", "pgid", "window_s",
                                     "start_deadline_s", "started_t_unix", "idle_s", "waited_s", "group_seen", "armed_t_unix",
                                     "continuity_bytes", "trace_stale_s", "polls_with_rows", "polls_without_rows",
                                     "trace_stale_for_the_whole_window", "grace_s", "rule", "kill_sent", "ended_t_unix",
                                     "restart_count")},
    "preflight.json": {k: S for k in ("ok", "gpus", "backend", "seconds")},
}


def metric_key_ok(k):
    return isinstance(k, str) and METRIC_OK.fullmatch(k) is not None


def whitelisted_tags(tags):
    """The scalar tags `tb` may read: the metric whitelist, nothing else."""
    return sorted(t for t in tags if metric_key_ok(t))


def _num(v):
    return v is None or isinstance(v, (bool, int, float))


def _scalar(v):
    return _num(v) or (isinstance(v, str) and len(v) <= 300 and "\n" not in v and "\r" not in v)


def view(v, shape):
    """`v` as far as it has the whitelisted shape; WITHHELD in place of anything else (never the value)."""
    if shape == NUM:
        return v if _num(v) else WITHHELD
    if shape == S:
        return v if _scalar(v) else WITHHELD
    if shape == SL:
        if isinstance(v, list):
            return [x if _scalar(x) else WITHHELD for x in v[:64]]
        return v if _scalar(v) else WITHHELD
    if shape == TXT:
        return v if isinstance(v, str) and len(v) <= 8000 else WITHHELD
    if isinstance(shape, dict):
        return {k: view(v[k], sh) for k, sh in shape.items() if k in v} if isinstance(v, dict) else WITHHELD
    if shape[0] == "hex":
        return v if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{%d}" % shape[1], v) else WITHHELD
    if shape[0] == "list":
        return [view(x, shape[1]) for x in v[:256]] if isinstance(v, list) else WITHHELD
    if shape[0] == "map":
        if not isinstance(v, dict):
            return WITHHELD
        return {k: view(x, shape[2]) for k, x in v.items() if isinstance(k, str) and re.fullmatch(shape[1], k)}
    raise ValueError(f"unknown shape {shape!r}")


def filter_metric_line(line):
    """(step, {whitelisted key: number}) of one verl console metric line, or None if it is not one. The
    line itself is never returned."""
    m = METRIC_LINE.search(line)
    if not m:
        return None
    out = {}
    for part in line[m.start():].split(" - "):
        k, sep, v = part.strip().partition(":")
        k, v = k.strip(), v.strip()
        if sep and metric_key_ok(k) and NUMBER.fullmatch(v):
            out[k] = float(v)
    return int(m.group(1)), out


def filter_record(r):
    """Whitelisted view of one continuity record: listed keys, values of the listed shape. Unknown kinds show
    their kind only."""
    kind = r.get("kind")
    if not isinstance(kind, str) or kind not in CONT_KEYS:
        return {"kind": kind if _scalar(kind) else WITHHELD, "note": "record kind not on the whitelist: keys withheld"}
    out = {k: view(r[k], S) for k in CONT_KEYS[kind] if k in r}
    for (kd, name), keys in CONT_NESTED.items():
        if kd == kind and isinstance(r.get(name), dict):
            out[name] = view(r[name], {k: (NUM if name == "timing_s" else SL) for k in keys})
    for (kd, name), shape in CONT_SHAPED.items():
        if kd == kind and name in r:
            out[name] = view(r[name], shape)
    if kind == "step" and isinstance(r.get("indices"), list):
        idx = r["indices"]
        out["n_indices"], out["n_distinct"] = len(idx), len(set(map(str, idx)))
        out["indices_sha1"] = hashlib.sha1(json.dumps(idx).encode()).hexdigest()[:16]
    return out


def classify_errors(errs):
    """Counts of continuity-check errors per fixed message template, with the step numbers of the messages
    (digits taken from the 'step N:' prefix). The message text is never printed: it can quote a value."""
    out = {}
    for e in errs:
        name = "other"
        if isinstance(e, str):
            for cls, pat in ERROR_TEMPLATES:
                if re.fullmatch(pat, e):
                    name = cls
                    break
        d = out.setdefault(name, {"n": 0, "steps": []})
        d["n"] += 1
        m = re.match(r"step (\d+): ", e) if isinstance(e, str) else None
        if m and name != "other" and len(d["steps"]) < 20:
            d["steps"].append(int(m.group(1)))
    return out


def read_json_lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError:
                yield {"kind": "[torn line]"}


def cmd_cont(a):
    # Q item 18: a job that has not written its first record yet has no continuity file; say so (no traceback)
    if not os.path.isfile(a.path):
        print(f"RP_MONITOR: {a.path} does not exist (yet): the run has written no continuity record -- before its first "
              "job_start that is normal; check the path otherwise", file=sys.stderr)
        return 3
    restart = getattr(a, "restart", None)
    rows = [filter_record(r) for r in read_json_lines(a.path) if isinstance(r, dict)
            and (a.job is None or str(r.get("slurm_job")) == a.job) and (a.kind is None or r.get("kind") == a.kind)
            and (restart is None or int(r.get("restart_count") or 0) == restart)]
    for r in (rows[-a.last:] if a.last else rows):
        print(json.dumps(r, sort_keys=True))
    return 0


def cmd_metrics(a):
    rows = []
    with open(a.path, encoding="utf-8", errors="replace") as f:
        for line in f:
            got = filter_metric_line(line)
            if got is not None:
                rows.append(got)
    for step, kv in (rows[-a.last:] if a.last else rows):
        print(json.dumps(dict(kv, step=step), sort_keys=True))
    return 0


def cmd_log_stats(a):
    n = n_metric = n_trace = n_rp = 0
    with open(a.path, encoding="utf-8", errors="replace") as f:
        for line in f:
            n += 1
            n_metric += bool(METRIC_LINE.search(line))
            n_trace += line.startswith("Traceback (most recent call last)")
            n_rp += line.startswith("RP_")
    st = os.stat(a.path)
    print(json.dumps({"lines": n, "metric_lines": n_metric, "traceback_lines": n_trace, "rp_marker_lines": n_rp,
                      "bytes": st.st_size, "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                      "note": "counts only; the content of train.log is never printed"}, sort_keys=True))
    return 0


def cmd_tb(a, accumulator=None):
    """`accumulator`: the EventAccumulator class (injected in tests; the tensorboard package otherwise)."""
    if accumulator is None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as accumulator
    acc = accumulator(a.path, size_guidance={"scalars": 0})
    acc.Reload()
    all_tags = acc.Tags().get("scalars", [])
    tags = whitelisted_tags(all_tags)                       # a tag that is not whitelisted is never read
    if a.tags:
        print(json.dumps({"whitelisted": tags, "n_other_tags_not_read": len(all_tags) - len(tags)}, indent=1))
        return 0
    steps = {}
    for t in tags:
        for e in acc.Scalars(t):
            steps.setdefault(int(e.step), {})[t] = float(e.value)       # full precision (actor/lr is ~1e-6)
    for s in sorted(steps):
        print(json.dumps(dict(steps[s], step=s), sort_keys=True))
    return 0


def gpu_stats(rows, last_rows=None):
    per = {}
    for row in rows:
        try:
            g, u, m = int(row[1]), float(row[2]), float(row[3])
        except (ValueError, IndexError):
            continue
        per.setdefault(g, []).append((u, m))
    if last_rows:
        per = {g: v[-last_rows:] for g, v in per.items()}
    out = {}
    for g, v in sorted(per.items()):
        us, ms = [x[0] for x in v], [x[1] for x in v]
        out[str(g)] = {"readings": len(v), "util_mean": round(sum(us) / len(us), 1), "util_max": max(us),
                       "util_zero_share": round(sum(1 for x in us if x == 0) / len(us), 3),
                       "mem_peak_GiB": round(max(ms) / 1024.0, 1), "mem_last_GiB": round(ms[-1] / 1024.0, 1)}
    rep = {"gpus": len(out), "per_gpu": out}
    if out:
        um = [d["util_mean"] for d in out.values()]
        mp = [d["mem_peak_GiB"] for d in out.values()]
        rep.update({"util_mean_all": round(sum(um) / len(um), 1), "util_mean_spread": round(max(um) - min(um), 1),
                    "mem_peak_spread_GiB": round(max(mp) - min(mp), 1),
                    "mem_peak_min_over_max": round(min(mp) / max(mp), 3) if max(mp) > 0 else None})
    return rep


def cmd_gpu(a):
    with open(a.path, newline="", encoding="utf-8") as f:
        rep = gpu_stats(list(csv.reader(f)), a.last_rows)
    rc = 0
    if a.expect_gpus is not None:
        rep["expect_gpus"] = a.expect_gpus
        # balanced = every GPU carries a rank: memory within 15 % of the fullest card, mean utilisation within 20 points
        rep["balanced"] = bool(rep["gpus"] == a.expect_gpus and rep.get("mem_peak_min_over_max") is not None
                               and rep["mem_peak_min_over_max"] >= 0.85 and rep["util_mean_spread"] <= 20.0
                               and all(d["util_max"] > 0 for d in rep["per_gpu"].values()))
        rc = 0 if rep["balanced"] else 3
    print(json.dumps(rep, indent=1, sort_keys=True))
    return rc


def cmd_job(a):
    d = os.path.abspath(a.path)
    rep = {"job_dir": d, "files": {}}
    for fn in sorted(os.listdir(d)):
        p = os.path.join(d, fn)
        rep["files"][fn] = os.path.getsize(p) if os.path.isfile(p) else "dir"
    for fn, shape in JOB_FILES.items():
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                text = f.read()
            obj = json.loads(text[text.index("{"):])            # NCCL banner lines can precede preflight's JSON
        except (ValueError, OSError):
            rep[fn] = "unreadable"
            continue
        rep[fn] = view(obj, shape)
    p = os.path.join(d, "continuity_check.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                obj = json.load(f)
            chk = {k: view(obj.get(k), ("list", NUM) if k in ("redone_steps", "save_steps") else S) for k in CHECK_KEYS}
            errs = obj.get("errors") if isinstance(obj.get("errors"), list) else []
            chk["n_errors"] = len(errs)
            chk["error_classes"] = classify_errors(errs)        # counts per template; no message text
            rep["continuity_check.json"] = chk
        except (ValueError, OSError):
            rep["continuity_check.json"] = "unreadable"
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


def cmd_pair(a):
    def steps(p):
        out = {}
        for r in read_json_lines(p):
            if isinstance(r, dict) and r.get("kind") == "step":
                out.setdefault(int(r["step"]), []).append(r)
        return out
    A, B = steps(a.a), steps(a.b)
    rep = {"steps_a": len(A), "steps_b": len(B), "n_common": len(set(A) & set(B)), "diff": []}
    for s in sorted(set(A) & set(B)):
        for ra in A[s]:
            for rb in B[s]:
                for k in ("indices", "lr", "lr_after", "step_seed", "sched_updates", "n_traj"):
                    if ra.get(k) != rb.get(k):
                        rep["diff"].append({"step": s, "key": k, "job_a": ra.get("slurm_job"), "job_b": rb.get("slurm_job")})
    rep["equal"] = not rep["diff"] and sorted(A) == sorted(B)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["equal"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description="RouteProgress G0 monitor (whitelists only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cont")
    p.add_argument("path")
    p.add_argument("--job", default=None)
    p.add_argument("--restart", type=int, default=None, help="with --job: one incarnation (restart count) only")
    p.add_argument("--kind", default=None)
    p.add_argument("--last", type=int, default=0)
    p = sub.add_parser("metrics")
    p.add_argument("path")
    p.add_argument("--last", type=int, default=0)
    p = sub.add_parser("log-stats")
    p.add_argument("path")
    p = sub.add_parser("tb")
    p.add_argument("path")
    p.add_argument("--tags", action="store_true")
    p = sub.add_parser("gpu")
    p.add_argument("path")
    p.add_argument("--expect-gpus", type=int, default=None)
    p.add_argument("--last-rows", type=int, default=None)
    p = sub.add_parser("job")
    p.add_argument("path")
    p = sub.add_parser("pair")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args(argv)
    return {"cont": cmd_cont, "metrics": cmd_metrics, "log-stats": cmd_log_stats, "tb": cmd_tb, "gpu": cmd_gpu,
            "job": cmd_job, "pair": cmd_pair}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
