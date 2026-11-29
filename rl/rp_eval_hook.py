#!/usr/bin/env python3
"""RouteProgress: evaluation of one RL save with the reading sampler (E9; PREREG sections 4.3 and 5).

NOT verl validation. A save is evaluated by a separate job that samples from the exported weights
with package R's reading sampler src/rp_readout.py. This file plans and drives those calls; it
contains no sampling code.

Pipeline of one (run, step)
  1. the save must carry READY (written by rp_trainer after a full save) and PINNED (rp_ckpt);
  2. convert   the f32 HuggingFace export -> bf16 directory with the frozen src/rp_f32_to_bf16.py
               (round to nearest even = what the rollout engine did to the f32 master; CPU);
               the reading sampler accepts only a bf16 directory;
  3. step 0    the conversion of the step-0 export must equal, tensor for tensor, the bf16
               conversion of the base in models_bf16/<base> (compare-bf16; CPU);
  4. readout   python -I src/rp_readout.py --model <bf16 dir> --prompts-dir data/prompts
                   --out-root <runs root> --mode eval --run <run> --step <step> --sets <a,b[,c]>
                   --job-id job<id> [--other-runs r1,r2] [--engineering]
               (the CLI of package R as installed on 2026-11-28; the work-package contract named
               --set / --out, the installed script takes --sets / --out-root). Output:
               <runs root>/eval/<run>/step_<SSS>/<set>/job<id>/shard_<kkkk>.jsonl.gz + .done
  5. a hook-level marker <run dir>/evals/step_<SSS>.done.json once the sampler reports no shard left.
The sampler derives every seed from (run, step): sampler seed eval_seed(run, step) (rp-seed-v1).

Sets per save (PREREG 4.3 "per RL save"; week1 E9)
    every evaluated step (0, 20, 40, 60, 80, 100)   sym_instances (5,000 x 8), sym_originals (100 x 64)
    step 100, and every step with --gsm8k-every-save (E3 bases)   gsm8k_test (1,319 x 64)
Runs root: registered <root>/runs ; engineering <root>/runs/eng (and --engineering).

Step-0 sample identity (E9): `plan-identity` gives the check-only draw of the first 1,024 samples
(sym_instances, 128 units x 8) from models_bf16/<base> under the run's own step-0 seed, written under
runs/eng/step0_identity/; `identity` compares it with the run's step-0 evaluation.

Sub-commands: plan | run | compare (f32 export vs base) | compare-bf16 | plan-identity | identity | rm-step0
(`run` = everything in one GPU job: engineering runs of week 1, kept working.)

Registered evaluations (ops/v11/O_SPEC.md D-O4) are split into three jobs; no GPU job converts or compares:
  cpu-stage   CPU job (cluster/sbatch/rp_eval_cpu.sbatch): READY / PINNED, convert, compare-bf16 for step 0,
              <run>/evals/step_SSS.convert.done.json with the sha256 of CONVERT.json;
  gpu-stage   prints the environment of the GPU job = cluster/sbatch/rp_g0_readout.sbatch, RP_MODE=eval, 2 engines,
              --engine-mode / --shard-token-budget / --other-runs explicit (engines, canaries, sampling only);
  mark        CPU job or login node, after the GPU job: --plan-only must show no shard left, then the hook marker
              <run>/evals/step_SSS.done.json is written with the canary decision records of the writing jobs.
E9 through the same wrapper: `identity-stage` prints the environment of the check-only draw (engineering mode of
the wrapper, one engine, the engine mode of the run's step-0 evaluation); `identity --engine-mode bi` requires
exact identity, `--engine-mode normal` (D-R5 fallback) reports the count without a threshold.
E9 failure in bi mode (ops/v11/Q_TODO.md item 8, review_v11 F5): the check-only draw is made ONCE more, on a
different node, into its own out-root runs/eng/step0_identity_redraw (`identity-stage --redraw`), and compared
again with `identity --first-result <the first comparison's json>`. If it is identical the record says so; if it
still differs the run's step-0 evaluation is KEPT AS DRAWN, the record holds both counts and `e9_flag` true, and
the G0 report lists the run (`e9-flags`). There is no third draw. E9 gates no G0 analysis: the second comparison
exits 0 in both cases.

Package P (ops/v11/P_SPEC.md):
  D-P1  in normal mode (the D-R5 fallback only) canaries are record-only. `mark` then accepts the writers'
        decisions with result "record_only" (never "pass", which only a bi engine can earn) and writes the canary
        identity counts into the marker; E9 in normal mode is the identity count without a threshold; `rm-step0
        --engine-mode normal` needs the TENSOR identity of the step-0 export with the base (compare-bf16) and a
        recorded count, not sample identity. bi mode is unchanged: exact identity everywhere.
  D-P3  `gpu-stage-run` prints the environment of ONE GPU job per RL run that evaluates all its saves in sequence
        (cluster/sbatch/rp_g0_readout.sbatch, RP_MODE=evalrun, RP_STEPS=0:20:40:60): per save its own model,
        stream, fresh engines and canary decision; a save whose stream is complete is skipped without an engine
        start, so every save stays separately resumable. `mark` runs per save, as before.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import rp_runlib as L

EVAL_STEPS = (0, 20, 40, 60, 80, 100)
SET_SIZES = {"sym_instances": (5000, 8), "sym_originals": (100, 64), "gsm8k_test": (1319, 64)}
IDENTITY_SAMPLES = 1024
IDENTITY_SET, IDENTITY_UNITS = "sym_instances", 128          # 128 units x 8 samples = 1,024
ENGINE_MODES = ("bi", "normal")                               # src/rp_readout.py ENGINE_MODES (R2 spec D-R1)
REGISTERED_ENGINE_MODE = "bi"
E9_ROOT, E9_REDRAW_ROOT = "step0_identity", "step0_identity_redraw"      # out-roots under runs/eng/ of the two E9 draws
# canary decision results `mark` accepts per engine mode (src/rp_readout.py CANARY_GATE; ops/v11/P_SPEC.md D-P1)
CANARY_RESULT_OK = {"bi": "pass", "normal": "record_only"}
SHARD_TOKEN_BUDGET = 3000000                                  # R2 spec D-R3, every G0 stream


def sets_for_step(step, gsm8k_every_save=False):
    if int(step) not in EVAL_STEPS:
        raise ValueError(f"step {step} is not an evaluated step {EVAL_STEPS}")
    sets = ["sym_instances", "sym_originals"]
    if int(step) == 100 or gsm8k_every_save:
        sets.append("gsm8k_test")
    return sets


def job_label(job_id):
    j = str(job_id)
    return j if j.startswith("job") else "job" + j


def runs_root(root, run):
    return os.path.join(root, "runs", "eng") if L.is_eng_run(run) else os.path.join(root, "runs")


def stream_dir(root, run, step, set_name):
    """Directory of one sample stream as rp_readout.py lays it out (one sub-directory per job)."""
    return os.path.join(runs_root(root, run), "eval", run, "step_%03d" % int(step), set_name)


def export_dir(root, run, step):
    d = L.run_dirs(root, run, "x")
    return os.path.join(L.step_dir(d["checkpoints"], step), "actor", "huggingface")


def bf16_dir(root, run, step):
    return os.path.join(L.run_dirs(root, run, "x")["out"], "bf16", "step_%03d" % int(step))


def done_marker(root, run, step):
    return os.path.join(L.run_dirs(root, run, "x")["out"], "evals", "step_%03d.done.json" % int(step))


def check_ready(root, run, step):
    """A save is evaluable when the trainer wrote READY, the callback PINNED, and the export has weights."""
    d = L.run_dirs(root, run, "x")
    sd = L.step_dir(d["checkpoints"], step)
    problems = []
    ready = None
    for marker in ("READY", "PINNED"):
        if not os.path.exists(os.path.join(sd, marker)):
            problems.append(f"{marker} missing in {sd}")
    if not problems:
        with open(os.path.join(sd, "READY"), encoding="utf-8") as f:
            ready = json.load(f)
        if ready.get("run") != run or int(ready.get("step", -1)) != int(step):
            problems.append(f"READY belongs to {ready.get('run')} step {ready.get('step')}")
        if int(ready.get("eval_seed", -1)) != L.rp_seed.eval_seed(run, int(step)):
            problems.append("READY carries a different evaluation seed")
    hf = os.path.join(sd, "actor", "huggingface")
    if not (os.path.isdir(hf) and os.path.exists(os.path.join(hf, "config.json"))
            and any(f.endswith(".safetensors") for f in os.listdir(hf))):
        problems.append(f"no HuggingFace export in {hf}")
    return {"ok": not problems, "problems": problems, "ready": ready, "export": hf, "step_dir": sd}


def convert_cmd(root, src, dst):
    return [os.path.join(root, ".venv", "bin", "python"), "-I", os.path.join(root, "src", "rp_f32_to_bf16.py"),
            "--src", src, "--dst", dst]


def readout_cmd(root, model, run, step, sets, job_id, out_root, other_runs=(), engineering=False, extra=()):
    cmd = [os.path.join(root, ".venv", "bin", "python"), "-I", os.path.join(root, "src", "rp_readout.py"),
           "--model", model, "--prompts-dir", os.path.join(root, "data", "prompts"), "--out-root", out_root,
           "--mode", "eval", "--run", run, "--step", str(int(step)), "--sets", ",".join(sets),
           "--job-id", job_label(job_id)]
    if other_runs:
        cmd += ["--other-runs", ",".join(other_runs)]
    if engineering:
        cmd.append("--engineering")
    return cmd + list(extra)


def other_runs_of_base(root, run):
    """Names of the other runs of the same base (their step-0 seeds must differ from this run's seed)."""
    me = L.parse_run_name(run)
    out = []
    for kind in ("rl", "eng"):
        d = os.path.join(root, "runs", kind)
        if not os.path.isdir(d):
            continue
        for other in sorted(os.listdir(d)):
            try:
                o = L.parse_run_name(other)
            except ValueError:
                continue
            if o["base"] == me["base"] and other != run:
                out.append(other)
    return out


def plan_eval(root, run, step, job_id, gsm8k_every_save=False, readout_extra=(), base_readout_seeds=(),
              require_ready=True):
    L.parse_run_name(run)
    eng = L.is_eng_run(run)
    seed = L.rp_seed.eval_seed(run, int(step))
    ready = check_ready(root, run, step) if require_ready else {"ok": True, "problems": [], "export": export_dir(root, run, step)}
    if not ready["ok"]:
        raise RuntimeError("save not evaluable: " + "; ".join(ready["problems"]))
    others = other_runs_of_base(root, run)
    seeds = {o: L.rp_seed.eval_seed(o, 0) for o in others}
    seeds.update({f"base_readout_{i}": int(s) for i, s in enumerate(base_readout_seeds)})
    clash = sorted(k for k, v in seeds.items() if v == seed)
    if clash:
        raise RuntimeError(f"sampler seed of {run} step {step} equals that of {clash}")
    sets = sets_for_step(step, gsm8k_every_save)
    out_root, model = runs_root(root, run), bf16_dir(root, run, step)
    if not eng:
        L.assert_not_eng_path(out_root + "/")
    base = L.parse_run_name(run)["base"]
    return {"run": run, "step": int(step), "job_id": job_label(job_id), "export": ready["export"],
            "sampler_seed": seed, "seed_rule": L.rp_seed.RULE_VERSION, "engineering_only": eng,
            "sets": [{"set": s, "units": SET_SIZES[s][0], "samples_per_unit": SET_SIZES[s][1],
                      "stream_dir": stream_dir(root, run, step, s),
                      "job_dir": os.path.join(stream_dir(root, run, step, s), job_label(job_id))} for s in sets],
            "convert": {"src": ready["export"], "dst": model, "cmd": convert_cmd(root, ready["export"], model),
                        "skip_if_exists": os.path.join(model, "CONVERT.json")},
            "step0_compare": ({"base_bf16": os.path.join(root, "models_bf16", base), "bf16": model,
                               "out": os.path.join(model, "STEP0_IDENTITY.json")} if int(step) == 0 else None),
            "readout": {"cmd": readout_cmd(root, model, run, step, sets, job_id, out_root, others, eng, readout_extra),
                        "cwd": root, "out_root": out_root,
                        "job_body_env": {"RP_MODE": "eval", "RP_MODEL": model, "RP_OUT_ROOT": out_root, "RP_RUN": run,
                                         "RP_STEP": str(int(step)), "RP_SETS": ",".join(sets),
                                         "RP_OTHER_RUNS": ",".join(others), "RP_ENGINEERING": "1" if eng else "0"}},
            "other_step0_seeds": seeds, "done_marker": done_marker(root, run, step)}


def plan_identity(root, run, job_id, bf16_root=None, readout_extra=()):
    """E9: the run's step-0 export and the bf16 conversion of the base, sampled with the SAME seed
    eval_seed(run, 0), must give identical first 1,024 samples. The draw from the conversion is a
    check-only draw: written under runs/eng/, never a readout, never analysed. With --limit-units 128
    the single shard holds positions 0..1023 with the request seeds h63("eval:{run}:0:0:{pos}"), the
    same seeds as the first 1,024 requests of shard 0 of the run's own step-0 evaluation."""
    base = L.parse_run_name(run)["base"]
    conv = os.path.join(bf16_root or os.path.join(root, "models_bf16"), base)
    out_root = os.path.join(root, "runs", "eng", "step0_identity")
    extra = ["--limit-units", str(IDENTITY_UNITS)] + list(readout_extra)
    return {"run": run, "conversion": conv, "sampler_seed": L.rp_seed.eval_seed(run, 0),
            "n_samples": IDENTITY_SAMPLES, "convert_json": os.path.join(conv, "CONVERT.json"),
            "check_dir": os.path.join(out_root, "eval", run, "step_000", IDENTITY_SET, job_label(job_id)),
            "run_stream_dir": stream_dir(root, run, 0, IDENTITY_SET),
            "cmd": readout_cmd(root, conv, run, 0, [IDENTITY_SET], job_id, out_root, (), True, extra)}


# ------------------------------------------------------------------------------------------------
# comparisons (CPU)
# ------------------------------------------------------------------------------------------------
def _safetensors_files(d):
    fs = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    if not fs:
        raise FileNotFoundError(f"no .safetensors in {d}")
    return [os.path.join(d, f) for f in fs]


def compare_safetensors_dirs(a_dir, b_dir, max_report=10):
    """Tensor-by-tensor comparison of two HuggingFace weight directories (names, shapes, dtypes, bits).
    Reads one tensor at a time. `identical` means: same names, every tensor equal bit for bit."""
    import torch
    from safetensors import safe_open

    def index(d):
        idx = {}
        for p in _safetensors_files(d):
            with safe_open(p, framework="pt") as f:
                for k in f.keys():
                    idx[k] = p
        return idx

    ia, ib = index(a_dir), index(b_dir)
    only_a, only_b = sorted(set(ia) - set(ib)), sorted(set(ib) - set(ia))
    diff, dtypes, n_equal, max_abs, n_el = [], {}, 0, 0.0, 0
    handles = {}

    def get(p, k):
        if p not in handles:
            handles[p] = safe_open(p, framework="pt")
        return handles[p].get_tensor(k)

    for k in sorted(set(ia) & set(ib)):
        ta, tb = get(ia[k], k), get(ib[k], k)
        dtypes[str(ta.dtype) + "|" + str(tb.dtype)] = dtypes.get(str(ta.dtype) + "|" + str(tb.dtype), 0) + 1
        n_el += ta.numel()
        if ta.shape == tb.shape and ta.dtype == tb.dtype and torch.equal(ta, tb):
            n_equal += 1
            continue
        d = float("inf")
        if ta.shape == tb.shape:
            d = float((ta.double() - tb.double()).abs().max())
        max_abs = max(max_abs, d)
        if len(diff) < max_report:
            diff.append({"name": k, "shape_a": list(ta.shape), "shape_b": list(tb.shape),
                         "dtype_a": str(ta.dtype), "dtype_b": str(tb.dtype), "max_abs": d})
    n_common = len(set(ia) & set(ib))
    return {"a": a_dir, "b": b_dir, "tensors_a": len(ia), "tensors_b": len(ib), "common": n_common,
            "equal": n_equal, "only_a": only_a[:max_report], "only_b": only_b[:max_report], "n_only_a": len(only_a),
            "n_only_b": len(only_b), "different": diff, "max_abs_diff": max_abs, "elements": n_el,
            "dtype_pairs": dtypes,
            "identical": bool(n_common and n_equal == n_common and not only_a and not only_b)}


def compare_state_dict_with_dir(state_dict, weights_dir, max_report=10):
    """A model's full state dict (in memory) against a HuggingFace weight directory, tensor by tensor
    (names, shapes, dtypes, bits). Used for the frozen KL reference: its tensors must be the bf16
    conversion of the base (week1 E7)."""
    import torch
    from safetensors import safe_open
    seen, diff, n_equal, dtypes = set(), [], 0, {}
    for p in _safetensors_files(weights_dir):
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                seen.add(k)
                if k not in state_dict:
                    continue
                a, b = state_dict[k].detach().cpu(), f.get_tensor(k)
                dtypes[str(a.dtype) + "|" + str(b.dtype)] = dtypes.get(str(a.dtype) + "|" + str(b.dtype), 0) + 1
                if a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b):
                    n_equal += 1
                elif len(diff) < max_report:
                    diff.append({"name": k, "dtype_model": str(a.dtype), "dtype_file": str(b.dtype),
                                 "shape_model": list(a.shape), "shape_file": list(b.shape)})
    only_file = sorted(seen - set(state_dict))
    only_model = sorted(set(state_dict) - seen)
    common = len(seen & set(state_dict))
    return {"dir": weights_dir, "common": common, "equal": n_equal, "n_only_file": len(only_file),
            "n_only_model": len(only_model), "only_file": only_file[:max_report], "only_model": only_model[:max_report],
            "different": diff, "dtype_pairs": dtypes,
            "identical": bool(common and n_equal == common and not only_file and not only_model)}


def load_samples(d, n):
    """First n samples of shard 0 of a stream, in request order. `d` is a job directory holding
    shard_0000.jsonl.gz (package R's layout), or a stream directory with exactly one such job
    directory. A sample is (unit_id, sample_index, seed, token_ids)."""
    import gzip
    cands = [os.path.join(d, "shard_0000.jsonl.gz")]
    if not os.path.exists(cands[0]):
        cands = sorted(os.path.join(d, j, "shard_0000.jsonl.gz") for j in os.listdir(d)
                       if os.path.exists(os.path.join(d, j, "shard_0000.done")))
    if len(cands) != 1 or not os.path.exists(cands[0]):
        raise FileNotFoundError(f"{d}: expected exactly one finished shard_0000.jsonl.gz, found {len(cands)}")
    out = []
    with gzip.open(cands[0], "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.append((str(r["unit_id"]), int(r["sample_index"]), str(r["seed"]), [int(t) for t in r["token_ids"]]))
                if len(out) >= n:
                    break
    return out, cands[0]


def compare_samples(dir_a, dir_b, n=IDENTITY_SAMPLES):
    a, pa = load_samples(dir_a, n)
    b, pb = load_samples(dir_b, n)
    if len(a) < n or len(b) < n:
        return {"identical": False, "reason": f"fewer than {n} samples ({len(a)}, {len(b)})", "a": pa, "b": pb}
    bad_req = [i for i in range(n) if a[i][:3] != b[i][:3]]
    bad = [i for i in range(n) if a[i] != b[i]]
    return {"identical": not bad, "n": n, "n_different": len(bad), "first_different": bad[:10],
            "requests_differ": len(bad_req), "a": pa, "b": pb}


def remove_step0_export(root, run, compare_json, identity_json, engine_mode=None):
    """Delete global_step_0 of a run. Requires: the tensor comparison says identical, the step-0 evaluation
    has its done marker, a later save is the resume point, and
      engine_mode None or "bi"   the sample-identity check says identical (exact identity);
      engine_mode "normal"       (the D-R5 fallback, ops/v11/P_SPEC.md D-P1) the sample-identity file is the
                                 record of a normal-mode comparison (both draws carry mode normal, a count is
                                 recorded); the count gates nothing. The condition is then the TENSOR identity
                                 of the step-0 export with the base, which `compare_json` must be: a
                                 compare-bf16 result whose two sides are the base conversion and this run's
                                 bf16 step-0 directory."""
    d = L.run_dirs(root, run, "x")
    sd = L.step_dir(d["checkpoints"], 0)
    if engine_mode not in (None,) + ENGINE_MODES:
        raise ValueError(f"engine mode must be one of {ENGINE_MODES}")
    with open(compare_json, encoding="utf-8") as f:
        cmp_ = json.load(f)
    if not cmp_.get("identical"):
        raise RuntimeError(f"{compare_json} does not say identical")
    with open(identity_json, encoding="utf-8") as f:
        ident = json.load(f)
    if engine_mode == "normal":
        base = L.parse_run_name(run)["base"]
        want = (os.path.normpath(os.path.join(root, "models_bf16", base)), os.path.normpath(bf16_dir(root, run, 0)))
        got = (os.path.normpath(str(cmp_.get("a"))), os.path.normpath(str(cmp_.get("b"))))
        if got != want:
            raise RuntimeError(f"{compare_json} is not the bf16 tensor comparison of this run's step-0 export with "
                               f"its base (it compares {got}, expected {want})")
        modes = (ident.get("engine_mode"), ident.get("engine_mode_a"), ident.get("engine_mode_b"))
        if modes != ("normal", "normal", "normal") or not isinstance(ident.get("n_identical"), int):
            raise RuntimeError(f"{identity_json} is not the record of a normal-mode identity count "
                               f"(engine modes {modes}, n_identical {ident.get('n_identical')!r})")
    elif not ident.get("identical"):
        raise RuntimeError(f"{identity_json} does not say identical")
    elif engine_mode == "bi" and ident.get("engine_mode") not in (None, "bi"):
        raise RuntimeError(f"{identity_json} was made in engine mode {ident.get('engine_mode')!r}")
    if not os.path.exists(done_marker(root, run, 0)):
        raise RuntimeError(f"step-0 evaluation incomplete: {done_marker(root, run, 0)} missing")
    tr = L.read_tracker(d["checkpoints"])
    if tr in (None, 0):
        raise RuntimeError("the step-0 export is still the newest save of the run; it is kept")
    if not os.path.isdir(sd):
        return {"removed": False, "reason": "already gone"}
    shutil.rmtree(sd)
    L.append_record(d["continuity"], {"kind": "step0_removed", "run": run, "dir": sd, "time": L.now_iso(),
                                      "engine_mode": engine_mode,
                                      "condition": "tensor identity (bf16) + recorded sample count" if engine_mode == "normal"
                                      else "tensor identity + exact sample identity",
                                      "n_identical": ident.get("n_identical"), "n": ident.get("n")})
    return {"removed": True, "dir": sd, "engine_mode": engine_mode}


# ------------------------------------------------------------------------------------------------
# registered pipeline (ops/v11/O_SPEC.md D-O4): CPU stage -> GPU stage (R2 wrapper) -> marker stage
# ------------------------------------------------------------------------------------------------
def convert_done_path(root, run, step):
    return os.path.join(L.run_dirs(root, run, "x")["out"], "evals", "step_%03d.convert.done.json" % int(step))


def identity_out_path(root, run):
    return os.path.join(L.run_dirs(root, run, "x")["out"], "evals", "step0_sample_identity.json")


def _write_json_atomic(path, obj):
    L.write_text_atomic(path, json.dumps(obj, indent=1, sort_keys=True) + "\n")


def eval_job_name(run, step, stage="eval"):
    """Job names of the stages of one evaluation. The GPU stage's name is fixed by the R2 wrapper
    (rp_g0_eval__<run>__step<step>; engineering: rp_eng_<anything>); the CPU stages use tags that can
    never equal it, so the wrapper's second-job check does not see them."""
    tag = {"eval": "eval", "cpu": "evalcpu", "mark": "evalmark"}[stage]
    if L.is_eng_run(run):
        return f"rp_eng_O_{tag}__{run}__step{int(step)}"
    return f"rp_g0_{tag}__{run}__step{int(step)}"


def evalrun_job_name(run):
    """Job name of the per-run GPU job that evaluates all saves of a run (R2 wrapper, RP_MODE=evalrun)."""
    return f"rp_eng_OP_evalrun__{run}" if L.is_eng_run(run) else f"rp_g0_evalrun__{run}"


def cpu_stage(root, run, step, job_id, call=subprocess.call, compare=None):
    """CPU stage of one evaluation: READY / PINNED check, f32 export -> bf16 with the frozen converter,
    for step 0 the tensor comparison with models_bf16/<base>, then <run>/evals/step_SSS.convert.done.json
    with the sha256 of the conversion's CONVERT.json. No GPU, no engine. Idempotent."""
    plan = plan_eval(root, run, step, job_id)
    conv = plan["convert"]
    converted_now = False
    if not os.path.exists(conv["skip_if_exists"]):
        if os.path.exists(conv["dst"]):
            raise RuntimeError(f"{conv['dst']} exists without CONVERT.json (interrupted conversion): remove it by hand")
        rc = call(conv["cmd"], cwd=root)
        if rc != 0 or not os.path.exists(conv["skip_if_exists"]):
            raise RuntimeError(f"bf16 conversion failed rc={rc}")
        converted_now = True
    c0, step0 = plan["step0_compare"], None
    if c0 is not None:
        res = (compare or compare_safetensors_dirs)(c0["base_bf16"], c0["bf16"])
        _write_json_atomic(c0["out"], res)
        if not res["identical"]:
            raise RuntimeError(f"step-0 export (bf16) differs from the bf16 conversion of the base: {c0['out']}")
        step0 = {"identical": True, "file": c0["out"], "sha256": L.sha256_file(c0["out"]), "base_bf16": c0["base_bf16"],
                 "tensors": res.get("common"), "max_abs_diff": res.get("max_abs_diff")}
    conv_py = conv["cmd"][2]
    rec = {"run": run, "step": int(step), "export": conv["src"], "bf16": conv["dst"], "convert_json": conv["skip_if_exists"],
           "convert_json_sha256": L.sha256_file(conv["skip_if_exists"]), "converted_by_this_job": converted_now,
           "converter": conv_py, "converter_sha256": L.sha256_file(conv_py) if os.path.exists(conv_py) else None,
           "step0_tensor_identity": step0, "job_id": job_label(job_id), "time": L.now_iso(),
           "engineering_only": L.is_eng_run(run)}
    _write_json_atomic(convert_done_path(root, run, step), rec)
    return rec


def wrapper_readout_cmd(root, model, run, step, sets, job_id, out_root, engine_mode, budget, other_runs=(),
                        engineering=False, extra=()):
    """The command cluster/sbatch/rp_g0_readout.sbatch builds for RP_MODE=eval (same flags, same order)."""
    cmd = [os.path.join(root, ".venv", "bin", "python"), "-I", os.path.join(root, "src", "rp_readout.py"),
           "--model", model, "--prompts-dir", os.path.join(root, "data", "prompts"), "--out-root", out_root,
           "--mode", "eval", "--run", run, "--step", str(int(step)), "--sets", ",".join(sets),
           "--job-id", job_label(job_id), "--engine-mode", engine_mode, "--shard-token-budget", str(int(budget))]
    if other_runs:
        cmd += ["--other-runs", ",".join(other_runs)]
    if engineering:
        cmd.append("--engineering")
    return cmd + list(extra)


def gpu_stage(root, run, step, engine_mode=REGISTERED_ENGINE_MODE, budget=SHARD_TOKEN_BUDGET, other_runs=None,
              gsm8k_every_save=False, gpu_name=None, code_sums_sha256=None, extra=""):
    """Environment and job name of the GPU stage: cluster/sbatch/rp_g0_readout.sbatch with RP_MODE=eval
    (2 engines; it starts engines, runs canaries and samples; no conversion, no comparison). `other_runs`:
    the other runs of the base (the G0 plan knows them before their directories exist); None = scan runs/."""
    L.parse_run_name(run)
    if engine_mode not in ENGINE_MODES:
        raise ValueError(f"engine mode must be one of {ENGINE_MODES}")
    eng = L.is_eng_run(run)
    sets = sets_for_step(step, gsm8k_every_save)
    others = other_runs_of_base(root, run) if other_runs is None else [r for r in other_runs if r != run]
    seed = L.rp_seed.eval_seed(run, int(step))
    clash = sorted(o for o in others if L.rp_seed.eval_seed(o, 0) == seed)
    if clash:
        raise RuntimeError(f"sampler seed of {run} step {step} equals that of {clash}")
    env = {"RP_MODE": "eval", "RP_MODEL": bf16_dir(root, run, step), "RP_OUT_ROOT": runs_root(root, run),
           "RP_RUN": run, "RP_STEP": str(int(step)), "RP_SETS": ":".join(sets), "RP_OTHER_RUNS": ":".join(others),
           "RP_ENGINE_MODE": engine_mode, "RP_SHARD_TOKEN_BUDGET": str(int(budget)), "RP_ROOT": root}
    if gpu_name:
        env["RP_GPU_NAME"] = gpu_name
    if code_sums_sha256:
        env["RP_CODE_SUMS_SHA256"] = code_sums_sha256
    if eng:
        env["RP_ENGINEERING"] = "1"
        if extra:
            env["RP_EXTRA"] = extra
    elif extra:
        raise ValueError("extra readout arguments are engineering-only")
    return {"run": run, "step": int(step), "job_name": eval_job_name(run, step, "eval"), "env": env, "gpus": 2,
            "wrapper": os.path.join(root, "cluster", "sbatch", "rp_g0_readout.sbatch"), "sets": sets,
            "needs": convert_done_path(root, run, step), "sampler_seed": seed, "other_runs": others}


def gpu_stage_run(root, run, steps, engine_mode=REGISTERED_ENGINE_MODE, budget=SHARD_TOKEN_BUDGET, other_runs=None,
                  gpu_name=None, code_sums_sha256=None, extra=""):
    """Environment and job name of ONE GPU job that evaluates the given saves of a run in sequence
    (ops/v11/P_SPEC.md D-P3, item 5 b): cluster/sbatch/rp_g0_readout.sbatch with RP_MODE=evalrun. For every
    step the wrapper runs exactly what RP_MODE=eval runs for that step (same command, flags and order, see
    wrapper_readout_cmd): its own model directory <run>/bf16/step_SSS, its own stream, fresh engines, its own
    canary decision and plan check. The steps of one job share the OS page cache of the node, nothing else.
    All steps take the same sets (gsm8k_every_save is not offered here: step 100 is not a G0 step)."""
    steps = [int(x) for x in steps]
    if not steps or len(set(steps)) != len(steps) or sorted(steps) != steps:
        raise ValueError("steps must be an increasing list without repeats")
    per = [gpu_stage(root, run, st, engine_mode, budget, other_runs, False, gpu_name, code_sums_sha256, extra)
           for st in steps]
    if len({tuple(g["sets"]) for g in per}) != 1:
        raise ValueError("the saves of one evalrun job must take the same sets")
    env = dict(per[0]["env"])
    for k in ("RP_MODEL", "RP_STEP"):
        env.pop(k)
    env.update({"RP_MODE": "evalrun", "RP_STEPS": ":".join(str(x) for x in steps),
                "RP_MODEL_DIR": os.path.dirname(per[0]["env"]["RP_MODEL"])})
    return {"run": run, "steps": steps, "job_name": evalrun_job_name(run), "env": env, "gpus": 2,
            "wrapper": per[0]["wrapper"], "sets": per[0]["sets"], "needs": [g["needs"] for g in per],
            "models": [g["env"]["RP_MODEL"] for g in per], "sampler_seeds": [g["sampler_seed"] for g in per],
            "other_runs": per[0]["other_runs"],
            "single_step_job_names": [g["job_name"] for g in per]}


def _plan_only_rows(cmd, cwd, run_cmd=None):
    run_cmd = run_cmd or (lambda c, d: subprocess.run(c, cwd=d, stdout=subprocess.PIPE, universal_newlines=True))
    res = run_cmd(cmd, cwd)
    rows = []
    for line in res.stdout.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and "set" in d and "todo" in d:
            rows.append(d)
    return res.returncode, rows


def canary_decisions(out_root, jobs):
    """Decision records of the canary registry (<out-root>/canary/<model fingerprint>.jsonl, written by
    src/rp_readout.py) taken by the given jobs. Token ids and hashes only."""
    d = os.path.join(out_root, "canary")
    out = []
    if not os.path.isdir(d):
        return out
    keep = ("rid", "job", "mode", "result", "gate", "reference", "reference_rid", "refusal", "reason", "n_engines",
            "distinct_gpus", "canary_only", "hashes", "engines", "gpu_uuids", "engine_sha256", "canary_key",
            "min_identical", "time", "pairwise", "vs_reference")
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("kind") == "decision" and r.get("job") in jobs:
                    out.append(dict({k: r.get(k) for k in keep}, model_fingerprint=fn[:-len(".jsonl")]))
    return out


def canary_post_counts(out_root, jobs, fingerprints=()):
    """Post-canary records of the given jobs: per engine the identity counts against its own pre-canary
    (token-id counts and status only). Used for the normal-mode report of D-P1."""
    d = os.path.join(out_root, "canary")
    out = {}
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".jsonl") or (fingerprints and fn[:-len(".jsonl")] not in fingerprints):
            continue
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("kind") == "engine" and r.get("phase") == "post" and r.get("job") in jobs:
                    e = out.setdefault(str(r.get("engine_id")), {"job": r.get("job"), "n_post": 0, "identical_to_pre": [],
                                                                  "status": [], "n_requests": r.get("n_requests")})
                    e["n_post"] += 1
                    e["identical_to_pre"].append(r.get("identical_to_pre"))
                    if r.get("status") not in e["status"]:
                        e["status"].append(r.get("status"))
    return out


def writer_fingerprints(stream_dirs, jobs):
    """Model fingerprints named by the shard markers of the given writer jobs (one job may write the streams of
    several saves, i.e. several models: the canary records of THIS stream are those of its own model)."""
    fps = set()
    for sdir in stream_dirs:
        for j in sorted(jobs):
            jd = os.path.join(sdir, j)
            if not os.path.isdir(jd):
                continue
            for x in sorted(os.listdir(jd)):
                if x.startswith("shard_") and x.endswith(".done"):
                    try:
                        with open(os.path.join(jd, x), encoding="utf-8") as f:
                            fp = json.load(f).get("model_fingerprint")
                    except (OSError, ValueError, AttributeError):
                        fp = None
                    if fp:
                        fps.add(str(fp))
    return fps


def mark_stage(root, run, step, job_id, engine_mode=REGISTERED_ENGINE_MODE, budget=SHARD_TOKEN_BUDGET,
               other_runs=None, gsm8k_every_save=False, extra=(), run_cmd=None):
    """Marker stage (CPU or login node), after the GPU stage: `rp_readout.py ... --plan-only` must show no
    shard left for every set; then the hook marker evals/step_SSS.done.json is written, with the canary
    decision records of the jobs that wrote the stream. The marker stays the authority for "this save is
    evaluated". Returns (exit code, marker or diagnosis): 0 written; 3 shards left; 5 the CPU stage's
    record is missing or stale; 6 canary records missing or failing."""
    g = gpu_stage(root, run, step, engine_mode, budget, other_runs, gsm8k_every_save,
                  extra=" ".join(extra) if L.is_eng_run(run) else "")
    eng, out_root, model = L.is_eng_run(run), g["env"]["RP_OUT_ROOT"], g["env"]["RP_MODEL"]
    cdone = convert_done_path(root, run, step)
    if not os.path.exists(cdone):
        return 5, {"problem": f"{cdone} missing: the CPU stage has not run"}
    with open(cdone, encoding="utf-8") as f:
        conv = json.load(f)
    cj = os.path.join(model, "CONVERT.json")
    if not os.path.exists(cj) or L.sha256_file(cj) != conv.get("convert_json_sha256"):
        return 5, {"problem": f"{cj} is not the conversion recorded by the CPU stage"}
    if int(step) == 0 and not (conv.get("step0_tensor_identity") or {}).get("identical"):
        return 5, {"problem": "the CPU stage recorded no step-0 tensor identity"}
    cmd = wrapper_readout_cmd(root, model, run, step, g["sets"], job_id, out_root, engine_mode, budget,
                              g["other_runs"], eng, list(extra) if eng else ()) + ["--plan-only"]
    rc, rows = _plan_only_rows(cmd, root, run_cmd)
    todo = {r["set"]: r["todo"] for r in rows}
    if rc != 0 or sorted(todo) != sorted(g["sets"]) or any(v != 0 for v in todo.values()):
        return 3, {"problem": "shards left or plan-only failed", "plan_only_rc": rc, "todo": todo, "sets": g["sets"]}
    jobs, sdirs = set(), []
    for r in rows:
        sdir = r.get("dir") or stream_dir(root, run, step, r["set"])
        sdirs.append(sdir)
        for j in (sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []):
            jd = os.path.join(sdir, j)
            if os.path.isdir(jd) and any(x.startswith("shard_") and x.endswith(".done") for x in os.listdir(jd)):
                jobs.add(j)
    # a job that evaluates several saves (RP_MODE=evalrun) holds one decision per model: keep this stream's own
    fps = writer_fingerprints(sdirs, jobs)
    decisions = [d for d in canary_decisions(out_root, jobs) if not fps or d.get("model_fingerprint") in fps]
    want = CANARY_RESULT_OK[engine_mode]
    problems = []
    for j in sorted(jobs):
        mine = [d for d in decisions if d["job"] == j and not d.get("canary_only")]
        if not mine:
            problems.append(f"{j}: no canary decision record")
        elif any(d.get("mode") != engine_mode for d in mine):
            problems.append(f"{j}: canary decision in another engine mode than {engine_mode}")
        elif not all(d.get("result") == want for d in mine):
            # bi: every decision is an exact-identity pass. normal (D-P1): the decision gates nothing on the
            # identity count and says "record_only"; "pass" there would be a record of the old threshold rule
            problems.append(f"{j}: a canary decision is not {want}")
        elif not eng and not all((d.get("n_engines") or 0) >= 2 and d.get("distinct_gpus") for d in mine):
            problems.append(f"{j}: decision not taken by 2 engines on different GPUs")
    if not jobs:
        problems.append("no job directory with a finished shard")
    if problems and not (eng and all("no canary decision record" in p for p in problems)):
        return 6, {"problem": "canary records", "details": problems, "writer_jobs": sorted(jobs)}
    marker = {"run": run, "step": int(step), "job_id": job_label(job_id), "sampler_seed": g["sampler_seed"],
              "seed_rule": L.rp_seed.RULE_VERSION, "engineering_only": eng, "time": L.now_iso(), "todo": todo,
              "sets": [{"set": r["set"], "units": r.get("units"), "samples_per_unit": r.get("n_samples"),
                        "shards": r.get("shards"), "plan_id": r.get("plan_id"), "stream_dir": r.get("dir")} for r in rows],
              "engine_mode": engine_mode, "shard_token_budget": int(budget), "other_runs": g["other_runs"],
              "writer_jobs": sorted(jobs), "canary_decisions": decisions, "canary_notes": problems,
              "canary_gate": {"bi": "exact identity (pre vs partner and reference, every post vs pre)",
                              "normal": "record-only: counts are reported, nothing is gated (ops/v11/P_SPEC.md D-P1); "
                                        "integrity rests on the weight check, the GPU health records and the "
                                        "aggregator's checks - weaker than bi"}[engine_mode],
              "canary_counts": ({"pre_pairwise_identical": [[p.get("identical"), p.get("n_requests")] for d in decisions
                                                            for p in (d.get("pairwise") or [])],
                                 "pre_vs_reference_identical": [[p.get("identical"), p.get("n_requests")] for d in decisions
                                                                for p in (d.get("vs_reference") or [])],
                                 "post_vs_own_pre": canary_post_counts(out_root, jobs, fps)}
                                if engine_mode == "normal" else None),
              "model_fingerprints": sorted(fps),
              "convert": {"file": cdone, "sha256": L.sha256_file(cdone), "convert_json_sha256": conv["convert_json_sha256"],
                          "step0_tensor_identity": conv.get("step0_tensor_identity")},
              "written_by": "rp_eval_hook.py mark (pipeline: evalcpu -> rp_g0_readout.sbatch eval -> mark)"}
    _write_json_atomic(done_marker(root, run, step), marker)
    return 0, marker


def identity_stage(root, run, engine_mode=REGISTERED_ENGINE_MODE, budget=SHARD_TOKEN_BUDGET, gpu_name=None,
                   code_sums_sha256=None, bf16_root=None, redraw=False):
    """E9 step-0 sample identity, drawn through the R2 wrapper as well: the check-only draw of the first
    1,024 samples from models_bf16/<base> under the run's own step-0 seed. It is an engineering stream
    (out-root runs/eng/step0_identity, --limit-units 128), so the wrapper runs it in its engineering mode
    with ONE engine in the SAME engine mode as the run's step-0 evaluation. Never a readout, never analysed.
    `redraw` (Q item 8): the one redraw after a failed bi comparison -- the same draw into its own out-root
    runs/eng/step0_identity_redraw (the first draw's stream is complete and would be skipped), submitted on a
    different node (sbatch --exclude=<node of the first draw>) under the retry rule."""
    if engine_mode not in ENGINE_MODES:
        raise ValueError(f"engine mode must be one of {ENGINE_MODES}")
    if redraw and engine_mode != "bi":
        raise ValueError("the E9 redraw exists in bi mode only (normal mode reports a count without a threshold)")
    p = plan_identity(root, run, "x", bf16_root)
    env = {"RP_MODE": "eval", "RP_MODEL": p["conversion"],
           "RP_OUT_ROOT": os.path.join(root, "runs", "eng", E9_REDRAW_ROOT if redraw else E9_ROOT),
           "RP_RUN": run, "RP_STEP": "0", "RP_SETS": IDENTITY_SET, "RP_ENGINE_MODE": engine_mode,
           "RP_SHARD_TOKEN_BUDGET": str(int(budget)), "RP_ENGINEERING": "1",
           "RP_EXTRA": f"--limit-units {IDENTITY_UNITS}", "RP_ROOT": root}
    if gpu_name:
        env["RP_GPU_NAME"] = gpu_name
    if code_sums_sha256:
        env["RP_CODE_SUMS_SHA256"] = code_sums_sha256
    return {"run": run, "job_name": f"rp_g0_identity__{run}", "env": env, "gpus": 1,
            "wrapper": os.path.join(root, "cluster", "sbatch", "rp_g0_readout.sbatch"),
            "check_stream_dir": os.path.join(env["RP_OUT_ROOT"], "eval", run, "step_000", IDENTITY_SET),
            "run_stream_dir": p["run_stream_dir"], "out": identity_out_path(root, run), "redraw": bool(redraw),
            "criterion": identity_criterion(engine_mode), "sampler_seed": p["sampler_seed"], "n_samples": IDENTITY_SAMPLES}


def identity_criterion(engine_mode):
    """bi: both draws come from the same batch-invariant engine mode, so the check is EXACT identity of the
    1,024 samples. normal (the D-R5 fallback only): the count of identical samples is reported, without a
    threshold (the engine does not reproduce a draw in that mode; the tensor identity is the check)."""
    return {"bi": "exact", "normal": "count_reported_no_threshold"}[engine_mode]


def shard0_engine_mode(d):
    """engine_mode of the marker of shard 0 of a stream (or job) directory; None if the marker has none."""
    _, path = load_samples(d, 0)
    with open(path[:-len(".jsonl.gz")] + ".done", encoding="utf-8") as f:
        try:
            m = json.load(f)
        except ValueError:
            return None
    return m.get("engine_mode") if isinstance(m, dict) else None


def shard0_host(d):
    """`host` of the marker of shard 0 of a stream (or job) directory: the node that drew it; None if unknown."""
    _, path = load_samples(d, 0)
    try:
        with open(path[:-len(".jsonl.gz")] + ".done", encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None
    return m.get("host") if isinstance(m, dict) and isinstance(m.get("host"), str) else None


E9_RULE = ("E9 in bi mode: exact identity of the first 1,024 samples. If the comparison fails, the check-only draw is "
           "made once more on a different node and compared again. If it still differs, the run's step-0 evaluation is "
           "kept as drawn, both counts are recorded and the run is flagged in the G0 report. E9 gates no G0 analysis.")


def _attempt_view(res):
    return {k: res.get(k) for k in ("n", "n_identical", "n_different", "identical", "requests_differ", "a", "b", "host_a",
                                    "host_b", "engine_mode", "time")}


def identity_check(dir_a, dir_b, n=IDENTITY_SAMPLES, engine_mode=None, first_result=None):
    """compare_samples plus the criterion of the engine mode. Returns (exit code, result): 0 the criterion
    holds (bi: identical; normal: always, the count is the result); 3 bi and not identical (first comparison:
    redraw once on a different node); 5 the two draws were not made in the stated mode / in one mode, or the
    redraw is not a valid redraw.
    `first_result` (Q item 8): the result of the first, failed bi comparison. This call is then the comparison
    with the ONE redraw: the redraw must be another draw on another node; the result holds both attempts, and
    the exit code is 0 whether or not it is identical (`e9_flag` true = still different: kept as drawn, flagged)."""
    res = compare_samples(dir_a, dir_b, n)
    if engine_mode is None:                                   # engineering call of week 1: exact, as before
        return (0 if res["identical"] else 3), res
    ma, mb = shard0_engine_mode(dir_a), shard0_engine_mode(dir_b)
    res.update({"engine_mode": engine_mode, "engine_mode_a": ma, "engine_mode_b": mb,
                "criterion": identity_criterion(engine_mode), "host_a": shard0_host(dir_a), "host_b": shard0_host(dir_b),
                "time": L.now_iso(),
                "n_identical": None if "n_different" not in res else res["n"] - res["n_different"]})
    if ma != engine_mode or mb != engine_mode:
        res["criterion_met"] = False
        res["problem"] = f"the draws carry engine modes {ma!r} and {mb!r}, the check was asked for {engine_mode!r}"
        return 5, res
    if first_result is not None:
        bad = None
        if engine_mode != "bi" or first_result.get("engine_mode") != "bi":
            bad = "a redraw comparison exists in bi mode only"
        elif first_result.get("attempts") or first_result.get("attempt") not in (None, 1):
            bad = "the first result already is a redraw comparison: there is one redraw, no third draw"
        elif first_result.get("criterion_met") is not False or first_result.get("identical") is not False:
            bad = "the first comparison did not fail: no redraw is due"
        elif os.path.normpath(str(first_result.get("a"))) != os.path.normpath(str(res.get("a"))):
            bad = "the first comparison was made against another step-0 evaluation shard"
        elif os.path.normpath(str(first_result.get("b"))) == os.path.normpath(str(res.get("b"))):
            bad = "the redraw is the first check-only draw itself (same shard file)"
        elif not res.get("host_b") or not first_result.get("host_b"):
            bad = "the node of a check-only draw is not recorded in its shard marker: the redraw cannot be shown to be on another node"
        elif res["host_b"] == first_result["host_b"]:
            bad = f"the redraw ran on the node of the first draw ({res['host_b']}): redraw on a different node"
        if bad:
            res.update(criterion_met=False, problem=bad)
            return 5, res
        still = not res["identical"]
        res.update({"attempt": 2, "attempts": [_attempt_view(first_result), _attempt_view(res)],
                    "criterion_met": bool(res["identical"]), "e9_flag": bool(still), "rule": E9_RULE,
                    "kept": "the run's step-0 evaluation as drawn", "gates": "nothing: E9 gates no G0 analysis",
                    "first_differed": True})
        return 0, res
    res["attempt"] = 1
    if engine_mode == "bi":
        res["criterion_met"] = bool(res["identical"])
        if not res["identical"]:
            res.update(rule=E9_RULE, next="redraw the check-only draw once on a different node (identity-stage --redraw, "
                                          "sbatch --exclude=%s), then `identity --first-result <this file>`" % (res["host_b"] or "<node>"))
        return (0 if res["identical"] else 3), res
    res["criterion_met"] = None                               # normal mode: a count, no pass / fail
    return 0, res


def e9_flags(root):
    """Runs under runs/rl whose step-0 sample-identity record carries a flag or a failed first comparison: what the
    G0 report must list (Q item 8). Counts and run names only."""
    out, base = [], os.path.join(root, "runs", "rl")
    for run in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        p = identity_out_path(root, run)
        if not os.path.exists(p):
            out.append({"run": run, "record": None})
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        out.append({"run": run, "engine_mode": r.get("engine_mode"), "attempt": r.get("attempt", 1), "identical": r.get("identical"),
                    "e9_flag": bool(r.get("e9_flag")), "first_differed": bool(r.get("first_differed")),
                    "counts": [(a.get("n_identical"), a.get("n")) for a in (r.get("attempts") or [r])]})
    return {"runs": out, "flagged": [x["run"] for x in out if x.get("e9_flag")],
            "awaiting_redraw": [x["run"] for x in out if x.get("identical") is False and x.get("attempt") == 1
                                and x.get("engine_mode") == "bi"],
            "no_record": [x["run"] for x in out if "record" in x], "rule": E9_RULE}


def run_eval(plan, root):
    """Execute one evaluation plan. Needs a GPU for step 4; steps 1-3 are CPU."""
    conv = plan["convert"]
    if not os.path.exists(conv["skip_if_exists"]):
        if os.path.exists(conv["dst"]):
            raise RuntimeError(f"{conv['dst']} exists without CONVERT.json (interrupted conversion): remove it by hand")
        rc = subprocess.call(conv["cmd"], cwd=root)
        if rc != 0 or not os.path.exists(conv["skip_if_exists"]):
            raise RuntimeError(f"bf16 conversion failed rc={rc}")
    c0 = plan["step0_compare"]
    if c0 is not None:
        res = compare_safetensors_dirs(c0["base_bf16"], c0["bf16"])
        with open(c0["out"], "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, sort_keys=True)
        if not res["identical"]:
            raise RuntimeError(f"step-0 export (bf16) differs from the bf16 conversion of the base: {c0['out']}")
    rd = plan["readout"]
    rc = subprocess.call(rd["cmd"], cwd=rd["cwd"])
    if rc != 0:
        return rc
    left = subprocess.run(rd["cmd"] + ["--plan-only"], cwd=rd["cwd"], stdout=subprocess.PIPE, universal_newlines=True)
    todo = {}
    for line in left.stdout.splitlines():
        try:
            d = json.loads(line)
            todo[d.get("set")] = d.get("todo")
        except ValueError:
            continue
    if left.returncode == 0 and todo and all(v == 0 for v in todo.values()) and len(todo) == len(plan["sets"]):
        os.makedirs(os.path.dirname(plan["done_marker"]), exist_ok=True)
        tmp = plan["done_marker"] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({k: plan[k] for k in ("run", "step", "job_id", "sampler_seed", "sets", "engineering_only")}
                      | {"time": L.now_iso(), "todo": todo}, f, indent=1, sort_keys=True)
        os.replace(tmp, plan["done_marker"])
        return 0
    print(f"RP_EVAL_INCOMPLETE: shards left {todo} (resubmit: finished shards are skipped)", file=sys.stderr)
    return 3


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--step", type=int, required=True)
        p.add_argument("--root", default=L.RP_ROOT_DEFAULT)
        p.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID"))
        p.add_argument("--gsm8k-every-save", action="store_true", help="E3 bases: GSM8K test at every save")
        p.add_argument("--readout-extra", default="", help="extra arguments appended to the rp_readout.py call")
        p.add_argument("--base-readout-seed", type=int, action="append", default=[])
        p.add_argument("--no-ready-check", action="store_true", help="plan only: do not require the save to exist")
    for name in ("compare", "compare-bf16"):
        c = sub.add_parser(name)
        c.add_argument("--base", required=True)
        c.add_argument("--export", required=True)
        c.add_argument("--out", default=None)
    for name in ("cpu-stage", "gpu-stage", "mark", "gpu-stage-run"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        if name == "gpu-stage-run":
            p.add_argument("--steps", required=True, help="colon- or comma-separated save steps, e.g. 0:20:40:60")
        else:
            p.add_argument("--step", type=int, required=True)
        p.add_argument("--root", default=L.RP_ROOT_DEFAULT)
        p.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID"))
        p.add_argument("--gsm8k-every-save", action="store_true")
        if name != "cpu-stage":
            p.add_argument("--engine-mode", required=True, choices=list(ENGINE_MODES))
            p.add_argument("--shard-token-budget", type=int, default=SHARD_TOKEN_BUDGET)
            p.add_argument("--other-runs", default=None,
                           help="comma- or colon-separated run names of the same base (default: scan runs/)")
            p.add_argument("--readout-extra", default="", help="engineering runs only")
        if name in ("gpu-stage", "gpu-stage-run"):
            p.add_argument("--gpu-name", default=None)
            p.add_argument("--code-sums-sha256", default=None)
            p.add_argument("--format", default="json", choices=["json", "shell"])
    ist = sub.add_parser("identity-stage")
    ist.add_argument("--run", required=True)
    ist.add_argument("--root", default=L.RP_ROOT_DEFAULT)
    ist.add_argument("--engine-mode", required=True, choices=list(ENGINE_MODES))
    ist.add_argument("--shard-token-budget", type=int, default=SHARD_TOKEN_BUDGET)
    ist.add_argument("--gpu-name", default=None)
    ist.add_argument("--code-sums-sha256", default=None)
    ist.add_argument("--format", default="json", choices=["json", "shell"])
    ist.add_argument("--redraw", action="store_true", help="bi mode: the one redraw after a failed comparison (own out-root)")
    ef = sub.add_parser("e9-flags", help="runs whose E9 record is flagged, awaits its redraw or is missing (for the G0 report)")
    ef.add_argument("--root", default=L.RP_ROOT_DEFAULT)
    i = sub.add_parser("identity")
    i.add_argument("--a", required=True)
    i.add_argument("--b", required=True)
    i.add_argument("--n", type=int, default=IDENTITY_SAMPLES)
    i.add_argument("--out", default=None)
    i.add_argument("--engine-mode", default=None, choices=list(ENGINE_MODES),
                   help="bi: exact identity required; normal: the count is reported, no threshold")
    i.add_argument("--first-result", default=None,
                   help="bi: json of the first, failed comparison; this call compares the ONE redraw (another node) and "
                        "records both counts; exit 0 also when it still differs (flagged, kept as drawn)")
    ip = sub.add_parser("plan-identity")
    ip.add_argument("--run", required=True)
    ip.add_argument("--root", default=L.RP_ROOT_DEFAULT)
    ip.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID"))
    r = sub.add_parser("rm-step0")
    r.add_argument("--run", required=True)
    r.add_argument("--root", default=L.RP_ROOT_DEFAULT)
    r.add_argument("--compare-json", required=True)
    r.add_argument("--identity-json", required=True)
    r.add_argument("--engine-mode", default=None, choices=list(ENGINE_MODES),
                   help="normal (D-R5 fallback): tensor identity + a recorded count instead of sample identity")
    a = ap.parse_args(argv)

    def emit(obj, out=None):
        text = json.dumps(obj, indent=1, sort_keys=True)
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        print(text)

    if a.cmd in ("plan", "run"):
        if not a.job_id:
            ap.error("--job-id (or SLURM_JOB_ID) is required")
        try:
            plan = plan_eval(a.root, a.run, a.step, a.job_id, a.gsm8k_every_save, a.readout_extra.split(),
                             a.base_readout_seed, require_ready=not (a.cmd == "plan" and a.no_ready_check))
        except (RuntimeError, ValueError) as e:
            print(f"RP_EVAL_REFUSED: {e}", file=sys.stderr)
            return 4
        if a.cmd == "plan":
            emit(plan)
            return 0
        if not os.path.exists(os.path.join(a.root, "src", "rp_readout.py")):
            print("RP_EVAL_REFUSED: src/rp_readout.py (package R) is not installed", file=sys.stderr)
            return 5
        try:
            return run_eval(plan, a.root)
        except RuntimeError as e:
            print(f"RP_EVAL_FAILED: {e}", file=sys.stderr)
            return 6
    if a.cmd in ("compare", "compare-bf16"):
        res = compare_safetensors_dirs(a.base, a.export)
        emit(res, a.out)
        return 0 if res["identical"] else 3
    if a.cmd == "identity":
        first = None
        if a.first_result:
            with open(a.first_result, encoding="utf-8") as f:
                first = json.load(f)
        rc, res = identity_check(a.a, a.b, a.n, a.engine_mode, first)
        if a.out and os.path.exists(a.out):
            # review_Q C6: the record of the comparison with the redraw (attempt 2: both counts, the flag) is final.
            # No later call -- a plain comparison of a resubmitted job, or the redraw comparison once more -- may
            # replace it: the flag and the two counts would be lost and the run listed as awaiting a redraw again.
            try:
                with open(a.out, encoding="utf-8") as f:
                    prev = json.load(f)
            except (OSError, ValueError):
                prev = None
            if isinstance(prev, dict) and (prev.get("attempt") == 2 or prev.get("attempts")):
                emit(res, None)
                print(f"RP_E9_REDRAW_REFUSED: {a.out} already holds the comparison with the redraw (attempt 2): there "
                      "is one redraw, no third draw; the record is final and is not overwritten", file=sys.stderr)
                return 5
        if first is not None and rc == 5:                     # an invalid redraw never overwrites the first record
            emit(res, None)
            print(f"RP_E9_REDRAW_REFUSED: {res.get('problem')}", file=sys.stderr)
            return rc
        emit(res, a.out)
        if res.get("e9_flag"):
            print(f"RP_E9_FLAG: the step-0 sample identity still differs after the redraw ({res['n_identical']} of {res['n']} "
                  f"identical; first comparison {res['attempts'][0]['n_identical']}): kept as drawn, flagged for the G0 report",
                  file=sys.stderr)
        return rc
    if a.cmd == "e9-flags":
        emit(e9_flags(a.root))
        return 0

    def others(x):
        return None if x is None else [r for r in x.replace(":", ",").split(",") if r]

    def shell(env):
        return "\n".join(f"export {k}={L.shell_quote(v)}" for k, v in sorted(env.items())) + "\n"

    if a.cmd == "cpu-stage":
        if not a.job_id:
            ap.error("--job-id (or SLURM_JOB_ID) is required")
        try:
            emit(cpu_stage(a.root, a.run, a.step, a.job_id))
        except (RuntimeError, ValueError) as e:
            print(f"RP_EVAL_CPU_FAILED: {e}", file=sys.stderr)
            return 4 if "not evaluable" in str(e) else 6
        return 0
    if a.cmd == "gpu-stage":
        try:
            g = gpu_stage(a.root, a.run, a.step, a.engine_mode, a.shard_token_budget, others(a.other_runs),
                          a.gsm8k_every_save, a.gpu_name, a.code_sums_sha256, a.readout_extra)
        except (RuntimeError, ValueError) as e:
            print(f"RP_EVAL_REFUSED: {e}", file=sys.stderr)
            return 4
        print(shell(g["env"]) if a.format == "shell" else json.dumps(g, indent=1, sort_keys=True))
        return 0
    if a.cmd == "gpu-stage-run":
        try:
            g = gpu_stage_run(a.root, a.run, [int(x) for x in a.steps.replace(":", ",").split(",") if x], a.engine_mode,
                              a.shard_token_budget, others(a.other_runs), a.gpu_name, a.code_sums_sha256, a.readout_extra)
        except (RuntimeError, ValueError) as e:
            print(f"RP_EVAL_REFUSED: {e}", file=sys.stderr)
            return 4
        print(shell(g["env"]) if a.format == "shell" else json.dumps(g, indent=1, sort_keys=True))
        return 0
    if a.cmd == "mark":
        if not a.job_id:
            ap.error("--job-id (or SLURM_JOB_ID) is required")
        try:
            rc, res = mark_stage(a.root, a.run, a.step, a.job_id, a.engine_mode, a.shard_token_budget,
                                 others(a.other_runs), a.gsm8k_every_save, a.readout_extra.split())
        except (RuntimeError, ValueError) as e:
            print(f"RP_EVAL_REFUSED: {e}", file=sys.stderr)
            return 4
        emit(res)
        if rc != 0:
            print(f"RP_EVAL_MARK_REFUSED rc={rc}: {res.get('problem')}", file=sys.stderr)
        return rc
    if a.cmd == "identity-stage":
        g = identity_stage(a.root, a.run, a.engine_mode, a.shard_token_budget, a.gpu_name, a.code_sums_sha256, redraw=a.redraw)
        print(shell(g["env"]) if a.format == "shell" else json.dumps(g, indent=1, sort_keys=True))
        return 0
    if a.cmd == "plan-identity":
        emit(plan_identity(a.root, a.run, a.job_id))
        return 0
    if a.cmd == "rm-step0":
        try:
            emit(remove_step0_export(a.root, a.run, a.compare_json, a.identity_json, a.engine_mode))
        except (RuntimeError, ValueError) as e:
            print(f"RP_EVAL_REFUSED: {e}", file=sys.stderr)
            return 4
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(_main())
