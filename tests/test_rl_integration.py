"""CPU tests of the verl 0.9.1 integration of the fixed GRPO recipe (package V; rl/*.py, rl/launch_rl.sh).

Mac  : /usr/bin/python3 -m pytest -q -p no:cacheprovider routeprog/tests/test_rl_integration.py; echo rc=$?
       (standard library + numpy; the verl / torch tests are skipped)
Node : srun ... $RP/.venv/bin/python -m pytest -q -p no:cacheprovider $RP/tests/test_rl_integration.py; echo rc=$?
       (all tests; needs verl 0.9.1 of the project environment, no GPU, no Ray cluster)
Section 12 (package O, ops/v11/O_SPEC.md): watchdog and SIGTERM supervision of launch_rl.sh with a fake trainer,
launch record, worker patches (D11, device_id), evaluation stages, E12 projection, rollout-dump rule; the
rp_trainer additions run against stub modules where verl is not installed.
"""
import asyncio
import importlib
import importlib.util
import inspect
import json
import os
import random
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.abspath(os.path.join(HERE, "..", "rl"))
RECIPE_LOCAL = os.path.abspath(os.path.join(HERE, "..", "s0", "rl_recipe"))
for d in (RL, RECIPE_LOCAL):
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)

import rp_runlib as L          # noqa: E402
import rp_eval_hook as H       # noqa: E402

HAVE_VERL = importlib.util.find_spec("verl") is not None and importlib.util.find_spec("ray") is not None
HAVE_TORCH = importlib.util.find_spec("torch") is not None
needs_verl = pytest.mark.skipif(not HAVE_VERL, reason="verl / ray not installed (cluster environment only)")
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="torch not installed")

B1E21 = "delphi-1e21-3.4Bparams-46.3Btokens"
SMOKE = "delphi-3e18-358Mparams-1.6Btokens"
LR_TABLE = L.find_recipe_file("lr_table.csv")
GPU_PLAN = L.find_recipe_file("gpu_memory_plan.csv")


# ------------------------------------------------------------------------------------------------
# helpers: a simulated run
# ------------------------------------------------------------------------------------------------
def data_order(rl_seed, n=L.TRAIN_ROWS):
    order = list(range(n))
    random.Random(rl_seed).shuffle(order)
    return order


def sim_step(run, rl_seed, lr, step, order, reward=None, job="1"):
    idx = order[(step - 1) * 64: step * 64]
    r = (step % 7) / 16.0 if reward is None else reward
    return L.step_record(run, rl_seed, step, idx, L.lr_applied(lr, step), L.lr_after(lr, step), r,
                         sched_updates=step - 1, n_traj=1024, job_id=job)


def save_rec(step, job="1"):
    return {"kind": "full" if step % 20 == 0 else "light", "step": step, "dir": f"x/global_step_{step}",
            "slurm_job": job, "light": step % 20 != 0, "time": L.now_iso()}


def sim_run(run, rl_seed, lr, upto, light_at=(), job="1", order=None):
    order = order or data_order(rl_seed)
    recs = [{"kind": "job_start", "resume_step": 0, "retry": 0, "slurm_job": job, "t_unix": 1000.0}]
    for s in range(1, upto + 1):
        recs.append(sim_step(run, rl_seed, lr, s, order, job=job))
        if s % 20 == 0 or s in light_at:
            recs.append(save_rec(s, job))
    return recs, order


def make_save(ckpt, step, full=None, pinned=True, data=True, weights=True, tracker=True):
    full = (step % 20 == 0) if full is None else full
    d = os.path.join(ckpt, f"global_step_{step}")
    hf = os.path.join(d, "actor", "huggingface")
    os.makedirs(hf, exist_ok=True)
    with open(os.path.join(hf, "config.json"), "w") as f:
        f.write("{}")
    if full and weights:
        with open(os.path.join(hf, "model.safetensors"), "wb") as f:
            f.write(b"x")
    if data:
        with open(os.path.join(d, "data.pt"), "wb") as f:
            f.write(b"x")
    if full and pinned:
        with open(os.path.join(d, "PINNED"), "w") as f:
            f.write("t\n")
    if tracker:
        with open(os.path.join(ckpt, L.TRACKER), "w") as f:
            f.write(str(step))
    return d


def write_records(path, recs):
    for r in recs:
        L.append_record(path, r)


# ------------------------------------------------------------------------------------------------
# 1. run names and directories
# ------------------------------------------------------------------------------------------------
def test_run_name_rule():
    assert L.run_name(B1E21, "x1", 0) == B1E21 + "__lrx1__s0"
    assert L.run_name(B1E21 + "-seed42", "x1over3", 1) == B1E21 + "-seed42__lrx1over3__s1"
    assert L.parse_run_name(L.run_name(B1E21, "x3", 1)) == {"label": None, "base": B1E21, "lr_tag": "x3", "rl_seed": 1}
    for bad in [("a__b", "x1", 0), (B1E21, "x2", 0), (B1E21, "x1", -1), (B1E21, "x1", 0.5), ("a b", "x1", 0)]:
        with pytest.raises(ValueError):
            L.run_name(*bad)
    # the name must be usable in the evaluation-seed rule (no ':')
    assert L.rp_seed.eval_seed(L.run_name(B1E21, "x1", 0), 0) == L.rp_seed.h63(f"eval:{B1E21}__lrx1__s0:0")


def test_eng_run_name_and_isolation():
    r = L.eng_run_name("smoke20", SMOKE)
    assert r == f"eng_smoke20__{SMOKE}__lrx1__s0" and L.is_eng_run(r)
    assert L.parse_run_name(r)["label"] == "smoke20" and L.parse_run_name(r)["base"] == SMOKE
    with pytest.raises(ValueError):
        L.eng_run_name("eng_x", SMOKE)
    d = L.run_dirs("/R", r, "77")
    assert d["out"] == f"/R/runs/eng/{r}" and "/eng/" in d["checkpoints"]
    with pytest.raises(ValueError):
        L.assert_not_eng_path(d["rollouts"])
    assert L.assert_not_eng_path("/R/runs/rl/x/evals") == "/R/runs/rl/x/evals"


def test_directory_rules_carry_the_job_id():
    run = L.run_name(B1E21)
    a, b = L.run_dirs("/R", run, "600001"), L.run_dirs("/R", run, "600002")
    assert a["out"] == b["out"] == f"/R/runs/rl/{run}"
    # run-level state survives a preemption
    assert a["checkpoints"] == b["checkpoints"] == a["out"] + "/checkpoints"
    assert a["continuity"] == b["continuity"] == a["out"] + "/continuity.jsonl"
    # every other output is per job (PREREG section 11, output isolation)
    for k in ("job_dir", "rollouts", "tensorboard", "hydra", "composed", "plan", "log"):
        assert "/jobs/600001" in a[k] and "/jobs/600002" in b[k] and a[k] != b[k]
    with pytest.raises(ValueError):
        L.run_dirs("/R", run, "a/b")


# ------------------------------------------------------------------------------------------------
# 2. frozen tables
# ------------------------------------------------------------------------------------------------
def test_lr_rule_reproduces_the_frozen_table():
    rows = L.read_csv(LR_TABLE)
    assert len(rows) == 70 or len(rows) >= 55
    n = 0
    for r in rows:
        d = int(r["hidden_size"])
        mult = {"x1": 1.0, "x1/3": 1.0 / 3.0, "x3": 3.0}[r["lr_variant"]]
        if r["lr_variant"] == "x1":
            assert float(r["lr_rl"]) == L.lr_rule(d), r["checkpoint"]
            n += 1
        else:
            assert abs(float(r["lr_rl"]) / (L.lr_rule(d) * mult) - 1) < 2e-3, r["checkpoint"]
    assert n >= 54
    assert L.lr_rule(2560) == 1e-6 and L.lr_rule(5376) == 6.901e-07 and L.lr_rule(768) == 1.826e-06


def test_lookup_lr_and_gpu_plan_for_g0_bases():
    row = L.lookup_lr(LR_TABLE, B1E21, "x1")
    assert row["lr"] == 1e-6 and row["hidden_size"] == 2560
    plan = L.lookup_gpu_plan(GPU_PLAN, row["hidden_size"])
    assert plan == dict(plan, gpus=4, micro_bsz=10, rollout_tp=1, grad_ckpt=False, exact=True)
    small = L.lookup_lr(LR_TABLE, "delphi-3e20-1.4Bparams-35.2Btokens", "x1over3")
    assert small["lr"] == 3.983e-07 and L.lookup_gpu_plan(GPU_PLAN, small["hidden_size"])["gpus"] == 2
    with pytest.raises(KeyError):
        L.lookup_lr(LR_TABLE, SMOKE, "x1")                # the smoke checkpoint is not a registered base
    with pytest.raises(KeyError):
        L.lookup_lr(LR_TABLE, B1E21, "x3")                # 1e21 orig has no pair-end variant
    assert not L.is_registered_base(LR_TABLE, SMOKE) and L.is_registered_base(LR_TABLE, B1E21)
    # a width without its own row takes the next LARGER row (more memory per sequence, never less)
    p = L.lookup_gpu_plan(GPU_PLAN, 896)
    assert p["plan_hidden_size"] == 1024 and p["gpus"] == 1 and not p["exact"]
    big = L.lookup_gpu_plan(GPU_PLAN, 5376)
    assert big["gpus"] == 8 and big["rollout_tp"] == 8 and big["grad_ckpt"]
    with pytest.raises(KeyError):
        L.lookup_gpu_plan(GPU_PLAN, 9999)


def test_schedule_functions():
    lr = 1e-6
    assert L.lr_applied(lr, 1) == 0.0 and L.lr_applied(lr, 2) == lr * 0.1
    assert L.lr_applied(lr, 10) == lr * 0.9 and L.lr_applied(lr, 11) == lr == L.lr_applied(lr, 100)
    assert L.lr_after(lr, 1) == lr * 0.1 and L.lr_after(lr, 10) == lr == L.lr_after(lr, 57)
    for s in range(1, 100):
        assert L.lr_after(lr, s) == L.lr_applied(lr, s + 1)
    assert [s for s in range(1, 101) if L.is_full_step(s)] == [20, 40, 60, 80, 100]


# ------------------------------------------------------------------------------------------------
# 3. seed rule usage
# ------------------------------------------------------------------------------------------------
def test_step_record_uses_the_frozen_seed_rule():
    assert L.rp_seed.RULE_VERSION == "rp-seed-v1"
    # vectors of week1_engineering.yaml
    assert L.rp_seed.step_seed(0, 1) == 0x6f134f2a180ba05d and L.rp_seed.step_seed(1, 0) == 0x26685f3b62d57bfc
    order = data_order(0)
    r = sim_step("r__lrx1__s0", 0, 1e-6, 1, order)
    assert r["step_seed"] == 0x6f134f2a180ba05d and r["seed_rule"] == "rp-seed-v1"
    r1 = sim_step("r__lrx1__s1", 1, 1e-6, 1, order)
    assert r1["step_seed"] == L.rp_seed.step_seed(1, 1) != r["step_seed"]
    # the record survives JSON (63-bit integers) and the step seed never depends on the job
    assert json.loads(json.dumps(r))["step_seed"] == r["step_seed"]
    assert sim_step("r__lrx1__s0", 0, 1e-6, 1, order, job="999")["step_seed"] == r["step_seed"]
    # request seeds of one step: 1,024 distinct values, none equal to the step seed
    reqs = {L.rp_seed.request_seed(0, 1, i, s) for i in r["indices"] for s in range(16)}
    assert len(reqs) == 1024 and r["step_seed"] not in reqs


# ------------------------------------------------------------------------------------------------
# 4. continuity record
# ------------------------------------------------------------------------------------------------
RUN0 = L.run_name(B1E21)


def test_continuity_of_a_straight_run(tmp_path):
    recs, _ = sim_run(RUN0, 0, 1e-6, 60, light_at=(13, 27, 41, 55))
    p = str(tmp_path / "continuity.jsonl")
    write_records(p, recs)
    back, torn = L.read_records(p)
    assert torn == 0 and len(back) == len(recs)
    v = L.verify_continuity(back, lr=1e-6, rl_seed=0, run=RUN0)
    assert v["ok"], v["errors"]
    assert v["last_step"] == 60 and v["redone_steps"] == [] and v["n_step_records"] == 60
    assert [s for s in v["save_steps"] if s % 20 == 0] == [20, 40, 60]
    s1 = [r for r in back if r["kind"] == "step"][0]
    assert set(("step", "indices", "lr", "mean_reward", "step_seed")) <= set(s1) and len(s1["indices"]) == 64


def test_continuity_after_kill_and_resume():
    recs, order = sim_run(RUN0, 0, 1e-6, 9, light_at=(5,))            # killed during step 10, last save 5
    recs.append({"kind": "job_start", "resume_step": 5, "retry": 1, "slurm_job": "2", "t_unix": 5000.0})
    for s in range(6, 21):
        recs.append(sim_step(RUN0, 0, 1e-6, s, order, job="2"))
    recs.append(save_rec(20, "2"))
    v = L.verify_continuity(recs, lr=1e-6, rl_seed=0, run=RUN0)
    assert v["ok"], v["errors"]
    assert v["redone_steps"] == [6, 7, 8, 9] and v["last_step"] == 20 and v["n_jobs"] == 2 and not v["reward_mismatch"]


def test_continuity_violations_are_errors():
    base, order = sim_run(RUN0, 0, 1e-6, 20)

    def errs(recs, **kw):
        return L.verify_continuity(recs, lr=kw.get("lr", 1e-6), rl_seed=0, run=RUN0)["errors"]

    assert errs(base) == []
    gap = [r for r in base if not (r["kind"] == "step" and r["step"] == 7)]
    assert any("step 7: no record" in e for e in errs(gap))
    redo = list(base) + [dict(sim_step(RUN0, 0, 1e-6, 12, order), indices=order[6400:6464])]
    assert any("redone step has different prompt indices" in e for e in errs(redo))
    wrong_lr = [dict(r, lr=1e-6) if r["kind"] == "step" and r["step"] == 3 else r for r in base]
    assert any("step 3: lr" in e for e in errs(wrong_lr))
    assert any("schedule" in e for e in errs(base, lr=2e-6))
    wrong_seed = [dict(r, step_seed=r["step_seed"] ^ 1) if r["kind"] == "step" and r["step"] == 4 else r for r in base]
    assert any("step 4: step seed" in e for e in errs(wrong_seed))
    dup = [dict(r, indices=order[0:64]) if r["kind"] == "step" and r["step"] == 9 else r for r in base]
    assert any("already used by step 1" in e for e in errs(dup))
    short = [dict(r, indices=r["indices"][:63]) if r["kind"] == "step" and r["step"] == 5 else r for r in base]
    assert any("step 5: needs 64 distinct" in e for e in errs(short))
    cnt = [dict(r, sched_updates=11) if r["kind"] == "step" and r["step"] == 11 else r for r in base]
    assert any("optimizer updates" in e for e in errs(cnt))
    ghost = list(base) + [{"kind": "job_start", "resume_step": 13, "slurm_job": "9"}]
    assert any("resumed from step 13, which has no save record" in e for e in errs(ghost))
    more, _ = sim_run(RUN0, 0, 1e-6, 45, order=order)
    nosave = [r for r in more if not (r.get("kind") == "full" and r["step"] == 20)]
    assert any("step 20: no full-save record" in e for e in errs(nosave))
    other_run = [dict(r, run="x__lrx1__s0") if r["kind"] == "step" and r["step"] == 2 else r for r in base]
    assert any("record of run" in e for e in errs(other_run))
    # the save of the newest step may still be missing (kill between the step record and the save)
    last_nosave = [r for r in base if r.get("kind") != "full"]
    v = L.verify_continuity(last_nosave, lr=1e-6, rl_seed=0, run=RUN0)
    assert v["ok"] and any("step 20: no full-save record" in w for w in v["warnings"])
    # a different reward on a redone step is reported, not an error
    rew = list(base) + [sim_step(RUN0, 0, 1e-6, 12, order, reward=0.5)]
    v = L.verify_continuity(rew, lr=1e-6, rl_seed=0, run=RUN0)
    assert v["ok"] and v["reward_mismatch"] == [12]


def test_torn_last_line_is_dropped_not_fatal(tmp_path):
    recs, _ = sim_run(RUN0, 0, 1e-6, 3)
    p = str(tmp_path / "c.jsonl")
    write_records(p, recs)
    with open(p, "a") as f:
        f.write('{"kind": "step", "step": 4, "indi')
    back, torn = L.read_records(p)
    assert torn == 1 and len(back) == len(recs)
    with open(p, "w") as f:
        f.write('{"kind": "step"\n{"kind": "job_start"}\n{"kind": "x"}\n')
    with pytest.raises(ValueError):
        L.read_records(p)


def test_reward_stats():
    keys = [f"u{g}_{s}_0" for g in range(4) for s in range(16)]
    scores = [0.0] * 16 + [1.0] * 16 + [1.0] * 4 + [0.0] * 12 + [0.0] * 15 + [1.0]
    st = L.reward_stats(keys, scores)
    assert st == {"mean_reward": 21 / 64, "n_traj": 64, "n_groups": 4, "signal_groups": 2, "group_sizes": [16]}
    st = L.reward_stats(keys + ["pad_0_0"], scores + [0.0], [True] * 64 + [False])
    assert st["n_traj"] == 64
    with pytest.raises(ValueError):
        L.reward_stats(keys, [0.5] * 64)


def test_timing_report_and_rollout_diff(tmp_path):
    import datetime
    recs, order = sim_run(RUN0, 0, 1e-6, 12)
    t0 = 1795000000.0
    for r in recs:
        if r["kind"] == "step":
            r["t_unix"] = t0 + 300.0 + 90.0 * r["step"]                 # 90 s per step after a 390 s first step
    rows = [["timestamp", "index", "utilization.gpu [%]", "memory.used [MiB]", "memory.total [MiB]"]]
    for i in range(0, 1500, 10):
        ts = datetime.datetime.fromtimestamp(t0 + i).strftime("%Y/%m/%d %H:%M:%S.000")
        for g in range(4):
            rows.append([ts, f" {g}", " 80" if t0 + i >= t0 + 390 else " 5", f" {60000 + 1000 * g}", " 143771"])
    rep = L.timing_report(recs, 4, rows)
    assert rep["ok"] and rep["steps"] == list(range(1, 11)) and rep["seconds_per_step_mean"] == 90.0
    assert rep["projected_gpu_hours_100_steps"] == 10.0 and rep["projected_gpu_hours_60_steps"] == 6.0
    assert rep["sm_util_mean"] == 80.0 and rep["sm_util_ge_60"] and rep["peak_mem_GiB_by_gpu"]["3"] == 61.5
    assert not L.timing_report(recs[:2], 4)["ok"]
    a, b = str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")
    lines = [{"input": f"prompt {g}", "output": f"out {g} {s}", "score": float(s == 3), "step": 14, "uid": f"x{g}_{s}_0"}
             for g in range(64) for s in range(16)]
    with open(a, "w") as f:
        f.write("\n".join(json.dumps(x) for x in lines) + "\n")
    with open(b, "w") as f:                                             # other uids, other group order
        f.write("\n".join(json.dumps(dict(x, uid="y")) for x in reversed([lines[i:i + 16] for i in range(0, 1024, 16)])
                          for x in x) + "\n")
    r = L.rollout_diff(a, b)
    assert r["identical"] and r["trajectories"] == 1024 and r["group_sizes"] == [16]
    lines[100]["output"] += "!"
    with open(a, "w") as f:
        f.write("\n".join(json.dumps(x) for x in lines) + "\n")
    r = L.rollout_diff(a, b)
    assert not r["identical"] and r["different"] == 1 and r["groups_with_difference"] == 1
    assert L._main(["rollout-diff", a, b]) == 3


# ------------------------------------------------------------------------------------------------
# 5. light rolling checkpoint
# ------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run_policy(step_seconds, steps=100, interval=900.0, save_seconds=0.0):
    """The trainer's order: step, full save if due by step number, then the light-save check."""
    clock = Clock()
    pol = L.LightSavePolicy(interval, clock)
    light, full, gaps, last = [], [], [], 0.0
    for s in range(1, steps + 1):
        clock.t += step_seconds(s) if callable(step_seconds) else step_seconds
        if L.is_full_step(s):
            clock.t += save_seconds
            pol.note_save(s)
            full.append(s)
            last = clock.t
        if pol.due(s):
            gaps.append(clock.t - last)
            pol.note_save(s)
            light.append(s)
            last = clock.t
    return light, full, gaps


def test_light_save_timing():
    clock = Clock()
    pol = L.LightSavePolicy(900.0, clock)
    clock.t = 899.9
    assert not pol.due(1)
    clock.t = 900.0
    assert pol.due(1)
    pol.note_save(1)
    assert not pol.due(1) and not pol.due(2)
    clock.t = 1800.0
    assert pol.due(2)
    pol.note_save(20)                                    # a full save at this step boundary
    clock.t = 99999.0
    assert not pol.due(20) and pol.due(21)
    with pytest.raises(ValueError):
        L.LightSavePolicy(0)


def test_light_saves_over_a_run():
    # 70 s per step: 13 steps = 910 s >= 900 s; full saves reset the clock
    light, full, gaps = run_policy(70.0)
    assert full == [20, 40, 60, 80, 100]
    assert light == [13, 33, 53, 73, 93]
    assert all(g >= 900.0 for g in gaps)
    # fast steps (20 s): 20 steps = 400 s between full saves, never a light save
    assert run_policy(20.0)[0] == []
    # slow steps (30 min): a light save at every non-full step boundary, never two saves at one boundary
    light, full, gaps = run_policy(1800.0)
    assert sorted(light + full) == list(range(1, 101)) and not set(light) & set(full)
    # irregular steps: every light save is >= 15 min after the previous save
    rng = random.Random(1)
    light, full, gaps = run_policy(lambda s: rng.uniform(30, 400))
    assert light and all(g >= 900.0 for g in gaps) and not set(light) & set(full)


# ------------------------------------------------------------------------------------------------
# 6. start decision, pins, retry gate
# ------------------------------------------------------------------------------------------------
def test_decide_start(tmp_path):
    out = tmp_path / "run"
    ckpt, cont = str(out / "checkpoints"), str(out / "continuity.jsonl")
    assert L.decide_start(ckpt, cont)["action"] == "fresh"                       # first launch
    os.makedirs(ckpt)
    d = L.decide_start(ckpt, cont)                                               # foreign checkpoint dir
    assert d["action"] == "refuse" and "without a continuity record" in d["reason"]
    recs, order = sim_run(RUN0, 0, 1e-6, 3)
    write_records(cont, recs)
    assert L.decide_start(ckpt, cont)["action"] == "fresh"                       # killed before the first save
    make_save(ckpt, 0)
    d = L.decide_start(ckpt, cont)                                               # only the step-0 export
    assert d["action"] == "fresh" and d["resume_step"] == 0 and d["from_step0_export"]
    for s in range(4, 8):
        L.append_record(cont, sim_step(RUN0, 0, 1e-6, s, order))
    make_save(ckpt, 7)
    L.append_record(cont, save_rec(7))
    d = L.decide_start(ckpt, cont)
    assert d == dict(d, action="resume", resume_step=7)
    make_save(ckpt, 9)                                # tracker written, kill before callback and step record
    d = L.decide_start(ckpt, cont)
    assert d["action"] == "refuse" and "unknown to the continuity record" in d["reason"]
    for s in (8, 9):
        L.append_record(cont, sim_step(RUN0, 0, 1e-6, s, order))
    assert L.decide_start(ckpt, cont)["resume_step"] == 9                         # step recorded: accepted
    os.remove(os.path.join(ckpt, "global_step_9", "data.pt"))
    assert "no data.pt" in L.decide_start(ckpt, cont)["reason"]
    shutil.rmtree(os.path.join(ckpt, "global_step_9"))
    d = L.decide_start(ckpt, cont)                                               # tracker -> missing directory
    assert d["action"] == "refuse" and "inspect by hand" in d["reason"]
    shutil.rmtree(ckpt)
    assert L.decide_start(ckpt, cont)["action"] == "refuse"                       # saves recorded, directory gone


def test_pin_repair(tmp_path):
    ckpt = str(tmp_path / "checkpoints")
    make_save(ckpt, 20, pinned=False)                 # complete full save whose PINNED was never written
    make_save(ckpt, 27)                               # light
    make_save(ckpt, 40, pinned=False, data=False)     # incomplete full save
    make_save(ckpt, 60, pinned=True)
    assert L.pin_full_saves(ckpt) == ["global_step_20"]
    assert os.path.exists(os.path.join(ckpt, "global_step_20", "PINNED"))
    assert not os.path.exists(os.path.join(ckpt, "global_step_27", "PINNED"))
    assert not os.path.exists(os.path.join(ckpt, "global_step_40", "PINNED"))
    assert L.pin_full_saves(ckpt) == [] and L.pin_full_saves(str(tmp_path / "none")) == []


def test_retry_gate():
    recs, _ = sim_run(RUN0, 0, 1e-6, 5)
    last = max(r["t_unix"] for r in recs if "t_unix" in r)
    assert L.retry_gate([], 0, "")["ok"]
    assert not L.retry_gate(recs, 0, "", now=last + 3600)["ok"]                              # needs --retry
    assert not L.retry_gate(recs, 1, "", now=last + 3600)["ok"]                              # needs a root cause
    assert not L.retry_gate(recs, 1, "node gpu12 preempted by a higher QoS", now=last + 599)["ok"]   # < 10 min
    assert L.retry_gate(recs, 1, "node gpu12 preempted by a higher QoS", now=last + 601)["ok"]
    recs2 = recs + [{"kind": "job_start", "resume_step": 0, "retry": 1, "t_unix": last + 700}]
    assert not L.retry_gate(recs2, 1, "node gpu12 preempted by a higher QoS", now=last + 9000)["ok"]  # retry must grow
    assert L.retry_gate(recs2, 2, "node gpu12 preempted by a higher QoS", now=last + 9000)["ok"]
    done = recs + [{"kind": "job_end", "last_step": 60, "reason": "stop_after_step", "t_unix": last + 5}]
    assert L.retry_gate(done, 0, "", now=last + 6)["ok"]                                     # planned continuation


# ------------------------------------------------------------------------------------------------
# 7. launch plan and launcher
# ------------------------------------------------------------------------------------------------
def ov(plan):
    out = {}
    for x in plan["cmd"]:
        if "=" in x:
            k, v = x.split("=", 1)
            out[k.lstrip("+")] = v
    return out


def test_plan_registered_run():
    p = L.plan_launch(B1E21, "x1", 1, job_id="600123", check_fs=False, stop_after=60, cpus=48, job_name="rp_x")
    o = ov(p)
    assert p["run"] == B1E21 + "__lrx1__s1" and p["registered"] and p["gpus"] == 4
    assert o["rp.base"] == B1E21 and float(o["rp.lr"]) == 1e-6 and o["rp.rl_seed"] == "1"
    assert o["rp.gpus"] == "4" and o["rp.micro_bsz"] == "8" and o["rp.rollout_tp"] == "1" and o["rp.grad_ckpt"] == "false"
    assert "rp.run" not in o and "rp.out" not in o                     # registered runs keep the frozen name rule
    assert o["trainer.rollout_data_dir"].endswith(f"/runs/rl/{p['run']}/jobs/600123/rollouts")
    assert o["rp_rt.stop_after_step"] == "60" and o["rp_rt.registered"] == "true" and o["rp_rt.light_interval_s"] == "900.0"
    assert o["rp_rt.die_at_step"] == "null" and o["ray_kwargs.ray_init.num_cpus"] == "48"
    assert p["cmd"][1].endswith("/rl/rp_trainer.py") and p["cmd"][2:6] == [
        "--config-path", L.RP_ROOT_DEFAULT + "/rl/config", "--config-name", "rp_grpo_gsm8k"]
    e = p["env"]
    assert e["NCCL_DEBUG"] == "WARN" and e["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1" and e["PYTHONSAFEPATH"] == "1"
    assert o["actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu"] == o["rp.micro_bsz"]
    for k in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "RAY_TMPDIR", "TMPDIR"):
        assert e[k].startswith("/tmp/rp_600123/")                     # node-local, keyed by the job id
    assert e["PYTHONPATH"].split(":")[0].endswith("/rl") and e["HF_HUB_OFFLINE"] == "1"
    assert p["preflight"][:2] == ["timeout", "45"] and p["preflight"][-2:] == ["--gpus", "4"]
    assert p["first_step_seed"] == L.rp_seed.step_seed(1, 1)
    assert set(p["recipe_sha256"]) >= {"rp_grpo_gsm8k.yaml", "rp_agent_loop.py", "rp_ckpt.py", "rp_seed.py"}
    sh = L.plan_to_shell(p)
    assert "export NCCL_DEBUG=WARN" in sh and "RP_CMD=(" in sh and "RP_PREFLIGHT=(timeout 45" in sh
    assert "RP_PLAN_JSON_TEXT='" in sh


def test_plan_engineering_run_and_refusals():
    p = L.plan_launch(SMOKE, eng="smoke20", job_id="7", check_fs=False, light_interval_s=120, die_at_step=7,
                      stop_after=20)
    o = ov(p)
    assert p["run"].startswith("eng_smoke20__") and not p["registered"] and p["lr"] == L.lr_rule(896) == 1.69e-06
    assert "/runs/eng/" in o["rp.out"] and o["rp.run"] == p["run"] and "/runs/eng/" in o["trainer.rollout_data_dir"]
    assert o["rp_rt.registered"] == "false" and o["rp_rt.die_at_step"] == "7" and o["rp_rt.light_interval_s"] == "120.0"
    with pytest.raises(ValueError):          # no engineering run on a registered base
        L.plan_launch(B1E21, eng="timing", job_id="7", check_fs=False)
    with pytest.raises(ValueError):          # no registered run on the smoke checkpoint
        L.plan_launch(SMOKE, job_id="7", check_fs=False)
    with pytest.raises(ValueError):          # engineering knobs on a registered run
        L.plan_launch(B1E21, job_id="7", check_fs=False, die_at_step=7)
    with pytest.raises(ValueError):
        L.plan_launch(B1E21, job_id="7", check_fs=False, light_interval_s=60)
    with pytest.raises(ValueError):
        L.plan_launch(B1E21, job_id="7", check_fs=False, gpus_override=1)
    with pytest.raises(ValueError):          # a stop must coincide with a full save
        L.plan_launch(B1E21, job_id="7", check_fs=False, stop_after=50)
    with pytest.raises(ValueError):
        L.plan_launch(B1E21, job_id="", check_fs=False)
    with pytest.raises(KeyError):
        L.plan_launch(B1E21, "x3", job_id="7", check_fs=False)


# PREREG v1.2 (W1): a job stages its Python environment from one archive under <root>/env/ that rl/rp_env.lock pins.
# The fake archive holds the two top-level trees python/ and venv/; its "interpreter" is a shell script.
ENV_PYTHON_VERSION = "3.12.13"


def fake_env_shim(tmp_path, body=""):
    """The stand-in for the staged interpreter: it answers the check of rl/rp_stage_env.sh, a preflight and (when
    <tmp_path>/fake_trainer.py exists) a trainer; everything else is run by the interpreter of the tests ("$REAL").
    `body` (bash) sees the arguments first, after the staging check."""
    return f"""#!/bin/bash
REAL={sys.executable}
case "$*" in *find_spec*) echo '{{"ok": true, "fake": true}}'; exit 0 ;; esac
{body}
case "$*" in
  *os.setpgid*) exec "$REAL" "$@" ;;
  *rp_preflight.py*) echo '{{"ok": true, "fake": true}}'; exit 0 ;;
  *rp_trainer.py*) if [ -f {tmp_path}/fake_trainer.py ]; then exec "$REAL" {tmp_path}/fake_trainer.py "$@"; fi ;;
esac
exec "$REAL" "$@"
"""


def restage_fake_env(root, tmp_path, body):
    """Replace the environment archive of a fake root by one whose interpreter runs `body` first (PREREG v1.2: the
    trainer's start line runs the staged interpreter, not RP_PYTHON), with its lock and the listing line."""
    make_fake_env(root, fake_env_shim(tmp_path, body))
    with open(os.path.join(root, "rl", L.SUMS_NAME), "w") as f:
        f.write(fake_listing(root))


def make_env_archive(path, shim_text, python=ENV_PYTHON_VERSION, top=("python", "venv"), cfg="home = /shared/python/bin\n"):
    """A tar with <top[0]>/bin/python3.<minor> (the shim), <top[1]>/bin/python (a link that names a shared path, as
    in the real archive) and <top[1]>/pyvenv.cfg. Returns (sha256, bytes, members, unpacked bytes)."""
    import io
    import tarfile
    minor = ".".join(python.split(".")[:2])
    cfg = (cfg + f"version = {python}\n").encode()
    shim = shim_text.encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with tarfile.open(path, "w", format=tarfile.GNU_FORMAT) as tf:
        def add(name, kind=tarfile.DIRTYPE, data=b"", mode=0o755, link=""):
            ti = tarfile.TarInfo(name)
            ti.type, ti.mode, ti.size, ti.linkname, ti.mtime = kind, mode, len(data), link, 1796000000
            tf.addfile(ti, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
        for name in (top[0], f"{top[0]}/bin", top[1], f"{top[1]}/bin"):
            add(name)
        add(f"{top[0]}/bin/python{minor}", tarfile.REGTYPE, shim)
        add(f"{top[1]}/bin/python", tarfile.SYMTYPE, link=f"/shared/python/bin/python{minor}")
        add(f"{top[1]}/pyvenv.cfg", tarfile.REGTYPE, cfg, mode=0o644)
        n = 7
    return L.sha256_file(path), os.path.getsize(path), n, len(shim) + len(cfg)


def write_env_lock(root, archive_rel, sha, size, members, unpacked, python=ENV_PYTHON_VERSION):
    lock = os.path.join(root, "rl", L.ENV_LOCK_NAME)
    with open(lock, "w") as f:
        f.write("# test lock\nformat=rp_env_lock_v1\n"
                f"archive={archive_rel}\nsha256={sha}\nbytes={size}\nmembers={members}\nunpacked_bytes={unpacked}\npython={python}\n")
    return lock


def make_fake_env(root, shim_text, archive_rel="env/rp_env_test.tar", **kw):
    """Archive + lock under a fake root. Returns the path of the lock."""
    sha, size, members, unpacked = make_env_archive(os.path.join(root, archive_rel), shim_text, **kw)
    return write_env_lock(root, archive_rel, sha, size, members, unpacked, python=kw.get("python", ENV_PYTHON_VERSION))


def fake_listing(root, from_root=(L.ENV_LOCK_NAME,)):
    """rl/SHA256SUMS.rl of a fake root: the repository's listing lines (build_sums() hashes the repository's
    files), with the lines of `from_root` (rl/rp_env.lock; a file a test replaced) hashed in the fake root."""
    out = []
    for line in L.build_sums().splitlines():
        want, rel = line.split(None, 1)
        if rel in from_root:
            want = L.sha256_file(os.path.join(root, "rl", rel))
        out.append(f"{want}  {rel}")
    return "\n".join(out) + "\n"


def fake_root(tmp_path):
    """A root that looks like the cluster mirror: rl/ with the new and the frozen recipe files, a base."""
    root = tmp_path / "RP"
    rl = root / "rl"
    os.makedirs(rl / "config")
    for f in os.listdir(RL):
        if f.endswith((".py", ".sh")):
            shutil.copy(os.path.join(RL, f), rl / f)
    for f in ("rp_seed.py", "rp_stop.py", "rp_agent_loop.py", "rp_ckpt.py", "rp_reward_gsm8k.py", "lr_table.csv",
              "gpu_memory_plan.csv"):
        shutil.copy(L.find_recipe_file(f), rl / f)
    for f in ("rp_grpo_gsm8k.yaml", "rp_agent_loops.yaml", "rp_agent_loops_rt.yaml"):
        shutil.copy(L.find_recipe_file(f), rl / "config" / f)
    # PREREG v1.2: the root holds an environment archive, rl/rp_env.lock names it, and the listing line of the lock
    # is the sha256 of THIS lock (build_sums() hashes the repository's files)
    make_fake_env(str(root), fake_env_shim(tmp_path))
    (rl / L.SUMS_NAME).write_text(fake_listing(str(root)))
    models = tmp_path / "models"
    for b, d in ((B1E21, 2560), (SMOKE, 896)):
        os.makedirs(models / b)
        (models / b / "config.json").write_text(json.dumps({"hidden_size": d}))
        (models / b / "model.safetensors").write_bytes(b"x")
    return str(root), str(models)


def test_plan_with_filesystem(tmp_path):
    root, models = fake_root(tmp_path)
    kw = dict(root=root, model_root=models, cache_candidates=(str(tmp_path),), job_name="")
    p = L.plan_launch(B1E21, job_id="1", **kw)
    assert p["start"]["action"] == "fresh" and f"rp.root={root}" in p["cmd"] and f"rp.base_path={models}/{B1E21}" in p["cmd"]
    d = p["dirs"]
    os.makedirs(d["checkpoints"])
    with pytest.raises(RuntimeError, match="without a continuity record"):       # the registered-run refusal
        L.plan_launch(B1E21, job_id="2", **kw)
    recs, order = sim_run(p["run"], 0, 1e-6, 27, light_at=(13, 27))
    write_records(d["continuity"], recs)
    make_save(d["checkpoints"], 20)
    make_save(d["checkpoints"], 27)
    last = max(r["t_unix"] for r in recs if "t_unix" in r)
    with pytest.raises(RuntimeError, match="--retry"):
        L.plan_launch(B1E21, job_id="2", now=last + 5000, **kw)
    with pytest.raises(RuntimeError, match="wait"):
        L.plan_launch(B1E21, job_id="2", retry=1, root_cause="preempted by the scheduler at step 28", now=last + 60, **kw)
    with pytest.raises(RuntimeError, match="_retry1"):
        L.plan_launch(B1E21, job_id="2", retry=1, root_cause="preempted by the scheduler at step 28", now=last + 5000,
                      **dict(kw, job_name="rp_run"))
    q = L.plan_launch(B1E21, job_id="2", retry=1, root_cause="preempted by the scheduler at step 28", now=last + 5000,
                      **dict(kw, job_name="rp_run_retry1"))
    assert q["start"] == dict(q["start"], action="resume", resume_step=27) and "+rp_rt.resume_step=27" in q["cmd"]
    assert q["env"]["RP_ROOT_CAUSE"].startswith("preempted") and "+rp_rt.retry=1" in q["cmd"]
    os.makedirs(q["dirs"]["job_dir"])
    with pytest.raises(RuntimeError, match="already exists"):
        L.plan_launch(B1E21, job_id="2", retry=1, root_cause="preempted by the scheduler at step 28", now=last + 5000, **kw)
    # a void record refuses the launch
    L.append_record(d["continuity"], dict(sim_step(p["run"], 0, 1e-6, 12, order), indices=order[6400:6464]))
    with pytest.raises(RuntimeError, match="fails verification"):
        L.plan_launch(B1E21, job_id="3", retry=1, root_cause="preempted by the scheduler at step 28", now=last + 5000, **kw)
    shutil.rmtree(os.path.join(models, SMOKE))
    with pytest.raises((RuntimeError, FileNotFoundError)):                        # smoke checkpoint unavailable
        L.plan_launch(SMOKE, eng="smoke20", job_id="4", **kw)


def launcher(root, args, env_extra=None):
    env = dict(os.environ, RP_ROOT=root, RP_PYTHON=sys.executable)
    for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_CPUS_PER_TASK"):
        env.pop(k, None)
    env.update(env_extra or {})
    return subprocess.run(["bash", os.path.join(root, "rl", "launch_rl.sh")] + args, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=120)


def test_launcher_dry_run_and_argument_parsing(tmp_path):
    root, models = fake_root(tmp_path)
    r = launcher(root, ["--base", B1E21, "--rl-seed", "1", "--stop-after", "60", "--model-root", models, "--dry-run"])
    assert r.returncode == 0, r.stderr + r.stdout
    assert "RP_DRY_RUN_OK" in r.stdout and "rp_trainer.py" in r.stdout and "rp.rl_seed=1" in r.stdout
    assert "+rp_rt.stop_after_step=60" in r.stdout and "NCCL_DEBUG=WARN" in r.stdout and "timeout 45" in r.stdout
    assert f"{B1E21}__lrx1__s1/jobs/dryrun" in r.stdout
    assert not os.path.exists(os.path.join(root, "runs"))                        # a dry run creates nothing
    r = launcher(root, ["--base", SMOKE, "--eng", "smoke20", "--stop-after", "20", "--light-interval-s", "120",
                        "--die-at-step", "7", "--model-root", models, "--dry-run"], {"SLURM_JOB_ID": "4242"})
    assert r.returncode == 0, r.stderr + r.stdout
    assert "/runs/eng/eng_smoke20__" in r.stdout and "jobs/4242" in r.stdout and "+rp_rt.die_at_step=7" in r.stdout
    assert launcher(root, ["--base", B1E21, "--bogus", "1", "--dry-run"]).returncode == 4
    assert launcher(root, ["--base"]).returncode == 4
    r = launcher(root, ["--base", B1E21, "--model-root", models])                 # not a dry run, no job id
    assert r.returncode == 4 and "not inside a SLURM job" in r.stderr
    r = launcher(root, ["--base", B1E21, "--eng", "timing", "--model-root", models, "--dry-run"])
    assert r.returncode == 4 and "RP_PLAN_REFUSED" in r.stderr
    os.makedirs(os.path.join(root, "runs", "rl", f"{B1E21}__lrx1__s0", "checkpoints"))
    r = launcher(root, ["--base", B1E21, "--model-root", models, "--dry-run"])
    assert r.returncode == 4 and "without a continuity record" in r.stderr
    # a file that differs from the listing (stale or zero-padded view on a compute node) refuses the launch
    shutil.rmtree(os.path.join(root, "runs"))
    assert L.verify_sums(os.path.join(root, "rl", L.SUMS_NAME))["ok"]
    with open(os.path.join(root, "rl", "rp_trainer.py"), "ab") as f:
        f.write(b"\x00" * 16)
    v = L.verify_sums(os.path.join(root, "rl", L.SUMS_NAME))
    assert not v["ok"] and [b["file"] for b in v["bad"]] == ["rp_trainer.py"]
    r = launcher(root, ["--base", B1E21, "--model-root", models, "--dry-run"])
    assert r.returncode == 4 and "differ from rl/SHA256SUMS.rl" in r.stderr


def test_sums_listing_pins_the_frozen_recipe_files():
    """rl/SHA256SUMS.rl carries, for the deployed copies of the frozen recipe files, exactly the
    hashes of the preregistration's s0/rl_recipe/SHA256SUMS (where that listing is available)."""
    lines = dict(reversed(l.split(None, 1)) for l in L.build_sums().splitlines())
    lines = {k.strip(): v for k, v in lines.items()}
    assert set(lines) == set(L.NEW_FILES + L.RECIPE_FILES)
    frozen = os.path.join(RECIPE_LOCAL, "SHA256SUMS")
    if not os.path.exists(frozen):
        pytest.skip("s0/rl_recipe/SHA256SUMS not on this machine")
    want = {}
    for l in open(frozen):
        h, pth = l.split(None, 1)
        want[os.path.basename(pth.strip())] = h
    for rel in L.RECIPE_FILES:
        if os.path.basename(rel) in want:
            assert lines[rel] == want[os.path.basename(rel)], rel
    assert sum(os.path.basename(r) in want for r in L.RECIPE_FILES) >= 8
    deployed = os.path.join(RL, L.SUMS_NAME)
    if os.path.exists(deployed):
        assert open(deployed).read() == L.build_sums()                     # the listing is current


# ------------------------------------------------------------------------------------------------
# 8. evaluation hook
# ------------------------------------------------------------------------------------------------
def ready_save(root, run, step):
    d = L.run_dirs(root, run, "x")
    sd = make_save(d["checkpoints"], step, full=True)
    with open(os.path.join(sd, "READY"), "w") as f:
        json.dump({"run": run, "step": step, "eval_seed": L.rp_seed.eval_seed(run, step)}, f)
    return sd


def test_eval_sets_and_plan(tmp_path):
    assert H.sets_for_step(0) == ["sym_instances", "sym_originals"] == H.sets_for_step(60)
    assert H.sets_for_step(100) == ["sym_instances", "sym_originals", "gsm8k_test"] == H.sets_for_step(20, True)
    with pytest.raises(ValueError):
        H.sets_for_step(30)
    assert H.SET_SIZES == {"sym_instances": (5000, 8), "sym_originals": (100, 64), "gsm8k_test": (1319, 64)}
    root = str(tmp_path)
    run = L.run_name(B1E21, "x1", 0)
    with pytest.raises(RuntimeError, match="READY missing"):
        H.plan_eval(root, run, 20, "9")
    sd = ready_save(root, run, 20)
    p = H.plan_eval(root, run, 20, "9")
    assert p["sampler_seed"] == L.rp_seed.eval_seed(run, 20) and [c["set"] for c in p["sets"]] == ["sym_instances", "sym_originals"]
    bf16 = f"{root}/runs/rl/{run}/bf16/step_020"
    assert p["convert"]["cmd"][1:] == ["-I", f"{root}/src/rp_f32_to_bf16.py", "--src",
                                       os.path.join(sd, "actor", "huggingface"), "--dst", bf16]
    assert p["convert"]["skip_if_exists"] == bf16 + "/CONVERT.json" and p["step0_compare"] is None
    # the CLI of the installed reading sampler (package R)
    assert p["readout"]["cmd"][1:] == ["-I", f"{root}/src/rp_readout.py", "--model", bf16, "--prompts-dir",
                                       f"{root}/data/prompts", "--out-root", f"{root}/runs", "--mode", "eval",
                                       "--run", run, "--step", "20", "--sets", "sym_instances,sym_originals",
                                       "--job-id", "job9"]
    assert p["sets"][0]["job_dir"] == f"{root}/runs/eval/{run}/step_020/sym_instances/job9"
    assert p["readout"]["job_body_env"] == dict(p["readout"]["job_body_env"], RP_MODE="eval", RP_MODEL=bf16,
                                                RP_OUT_ROOT=f"{root}/runs", RP_RUN=run, RP_STEP="20", RP_ENGINEERING="0")
    assert p["done_marker"] == f"{root}/runs/rl/{run}/evals/step_020.done.json"
    os.remove(os.path.join(sd, "PINNED"))
    with pytest.raises(RuntimeError, match="PINNED missing"):
        H.plan_eval(root, run, 20, "9")
    p = H.plan_eval(root, run, 100, "job9", require_ready=False)
    assert p["readout"]["cmd"][p["readout"]["cmd"].index("--sets") + 1] == "sym_instances,sym_originals,gsm8k_test"
    assert p["job_id"] == "job9"
    with open(os.path.join(sd, "READY"), "w") as f:
        json.dump({"run": "other", "step": 20, "eval_seed": 1}, f)
    with open(os.path.join(sd, "PINNED"), "w") as f:
        f.write("t")
    with pytest.raises(RuntimeError, match="READY belongs to"):
        H.plan_eval(root, run, 20, "9")


def test_step0_seeds_are_independent_between_runs(tmp_path):
    root = str(tmp_path)
    runs = [L.run_name(B1E21, "x1", 0), L.run_name(B1E21, "x1", 1), L.run_name(B1E21 + "-seed42", "x1", 0)]
    for r in runs:
        ready_save(root, r, 0)
    p = H.plan_eval(root, runs[0], 0, "5", base_readout_seeds=[12345])
    assert set(p["other_step0_seeds"]) == {runs[1], "base_readout_0"}            # same base only
    cmd = p["readout"]["cmd"]
    assert cmd[cmd.index("--other-runs") + 1] == runs[1]
    assert p["step0_compare"]["base_bf16"] == f"{root}/models_bf16/{B1E21}"
    seeds = [L.rp_seed.eval_seed(r, 0) for r in runs]
    assert len(set(seeds)) == 3 and p["sampler_seed"] == seeds[0] != p["other_step0_seeds"][runs[1]]
    assert len({L.rp_seed.eval_seed(runs[0], s) for s in H.EVAL_STEPS}) == 6
    with pytest.raises(RuntimeError, match="equals that of"):
        H.plan_eval(root, runs[0], 0, "5", base_readout_seeds=[seeds[0]])
    # engineering runs: outputs under runs/eng/, flagged for the sampler
    eng = L.eng_run_name("smoke20", SMOKE)
    ready_save(root, eng, 0)
    pe = H.plan_eval(root, eng, 0, "6")
    assert pe["engineering_only"] and all("/runs/eng/" in c["job_dir"] for c in pe["sets"])
    assert pe["readout"]["cmd"][-1] == "--engineering" and pe["readout"]["out_root"] == f"{root}/runs/eng"
    assert "/runs/eng/" in pe["convert"]["dst"]
    pi = H.plan_identity(root, runs[0], "6")
    assert "/runs/eng/step0_identity/" in pi["check_dir"] and pi["sampler_seed"] == seeds[0] and pi["n_samples"] == 1024
    c = pi["cmd"]
    assert c[c.index("--model") + 1] == f"{root}/models_bf16/{B1E21}" and c[c.index("--step") + 1] == "0"
    assert c[c.index("--sets") + 1] == "sym_instances" and c[-3:] == ["--engineering", "--limit-units", "128"]
    assert pi["run_stream_dir"] == f"{root}/runs/eval/{runs[0]}/step_000/sym_instances"


def write_shard(job_dir, samples, done=True):
    import gzip
    os.makedirs(job_dir)
    with gzip.open(os.path.join(job_dir, "shard_0000.jsonl.gz"), "wt") as f:
        for i, s in enumerate(samples):
            f.write(json.dumps({"unit_id": f"u{i // 8}", "sample_index": i % 8, "seed": str(1000 + i), "token_ids": s}) + "\n")
    if done:
        open(os.path.join(job_dir, "shard_0000.done"), "w").write("{}")


def test_sample_identity_comparison(tmp_path):
    rng = random.Random(0)
    samples = [[rng.randrange(128000) for _ in range(rng.randrange(1, 40))] for _ in range(1100)]
    stream_a, job_b, job_c = str(tmp_path / "a"), str(tmp_path / "b" / "job1"), str(tmp_path / "c" / "job2")
    write_shard(os.path.join(stream_a, "job7"), samples)                  # a stream directory with one job
    write_shard(job_b, samples[:1024])                                    # the check-only draw: 1,024 samples
    changed = [list(s) for s in samples]
    changed[1023][0] ^= 1
    write_shard(job_c, changed)
    r = H.compare_samples(stream_a, job_b)
    assert r["identical"] and r["n"] == 1024 and r["requests_differ"] == 0
    r = H.compare_samples(stream_a, job_c)
    assert not r["identical"] and r["first_different"] == [1023] and r["requests_differ"] == 0
    assert H.compare_samples(stream_a, job_c, n=1023)["identical"]
    assert not H.compare_samples(stream_a, job_b, n=1100)["identical"]    # fewer samples than asked
    write_shard(os.path.join(stream_a, "job8"), samples)                  # two finished copies: ambiguous
    with pytest.raises(FileNotFoundError):
        H.load_samples(stream_a, 4)
    with pytest.raises(FileNotFoundError):
        H.load_samples(str(tmp_path), 4)                                  # no finished shard here


def test_remove_step0_export_conditions(tmp_path):
    root = str(tmp_path)
    run = L.run_name(B1E21)
    sd = ready_save(root, run, 0)
    ok, bad = str(tmp_path / "ok.json"), str(tmp_path / "bad.json")
    json.dump({"identical": True}, open(ok, "w"))
    json.dump({"identical": False}, open(bad, "w"))
    with pytest.raises(RuntimeError, match="identical"):
        H.remove_step0_export(root, run, ok, bad)
    with pytest.raises(RuntimeError, match="incomplete"):
        H.remove_step0_export(root, run, ok, ok)
    os.makedirs(os.path.dirname(H.done_marker(root, run, 0)))
    open(H.done_marker(root, run, 0), "w").write("{}")
    with pytest.raises(RuntimeError, match="newest save"):                       # tracker still at 0
        H.remove_step0_export(root, run, ok, ok)
    make_save(L.run_dirs(root, run, "x")["checkpoints"], 20)
    assert H.remove_step0_export(root, run, ok, ok)["removed"] and not os.path.exists(sd)
    assert H.remove_step0_export(root, run, ok, ok) == {"removed": False, "reason": "already gone"}


@needs_verl
def test_eval_hook_matches_the_installed_reading_sampler():
    """The hook's call against the argument parser of package R's src/rp_readout.py (if installed)."""
    path = os.path.abspath(os.path.join(HERE, "..", "src", "rp_readout.py"))
    if not os.path.exists(path):
        pytest.skip("src/rp_readout.py not installed")
    spec = importlib.util.spec_from_file_location("rp_readout", path)
    R = importlib.util.module_from_spec(spec)
    sys.modules["rp_readout"] = R
    spec.loader.exec_module(R)
    run = L.run_name(B1E21, "x1", 1)
    p = H.plan_eval("/R", run, 100, "600321", require_ready=False)
    args = R.build_parser().parse_args(p["readout"]["cmd"][3:])
    ctx, sets = R.validate_args(args)
    assert ctx.mode == "eval" and ctx.run == run and ctx.step == 100 and sets == ["sym_instances", "sym_originals", "gsm8k_test"]
    assert [ctx.n_samples(s) for s in sets] == [H.SET_SIZES[s][1] for s in sets]
    assert [R.SETS[s].n_units for s in sets] == [H.SET_SIZES[s][0] for s in sets]
    assert R.eval_seed(run, 100) == p["sampler_seed"] == L.rp_seed.eval_seed(run, 100)
    assert R.set_dir(args.out_root, ctx.key(), "sym_instances") == p["sets"][0]["stream_dir"]
    assert R.EVAL_STEPS == H.EVAL_STEPS
    eng = L.eng_run_name("smoke20", SMOKE)
    pe = H.plan_eval("/R", eng, 0, "7", require_ready=False)
    ctx, _ = R.validate_args(R.build_parser().parse_args(pe["readout"]["cmd"][3:]))      # /eng/ + --engineering
    assert ctx.run == eng
    pi = H.plan_identity("/R", run, "8")
    a = R.build_parser().parse_args(pi["cmd"][3:])
    ctx, sets = R.validate_args(a)
    assert a.limit_units == 128 and sets == ["sym_instances"] and ctx.n_samples("sym_instances") * 128 == 1024
    assert R.set_dir(a.out_root, ctx.key(), "sym_instances") + "/job8" == pi["check_dir"]
    # request seeds of the check-only draw = those of the first 1,024 requests of the run's own shard 0
    assert R.eval_request_seed(run, 0, R.EVAL_SHARD_BASE["sym_instances"] + 0, 5) == L.rp_seed.h63(f"eval:{run}:0:0:5")


@needs_torch
def test_compare_safetensors_dirs(tmp_path):
    import torch
    from safetensors.torch import save_file
    a, b, c = (str(tmp_path / x) for x in "abc")
    for d in (a, b, c):
        os.makedirs(d)
    w = {"model.w": torch.randn(8, 4), "model.g": torch.ones(4)}
    save_file(w, os.path.join(a, "model.safetensors"))
    save_file({"model.w": w["model.w"].clone()}, os.path.join(b, "model-00001-of-00002.safetensors"))
    save_file({"model.g": w["model.g"].clone()}, os.path.join(b, "model-00002-of-00002.safetensors"))
    r = H.compare_safetensors_dirs(a, b)
    assert r["identical"] and r["equal"] == 2 and r["elements"] == 36
    w2 = {k: v.clone() for k, v in w.items()}
    w2["model.w"][3, 1] = torch.nextafter(w2["model.w"][3, 1], torch.tensor(9.0))       # one ulp
    save_file(w2, os.path.join(c, "model.safetensors"))
    r = H.compare_safetensors_dirs(a, c)
    assert not r["identical"] and r["different"][0]["name"] == "model.w" and 0 < r["max_abs_diff"] < 1e-6
    save_file({k: v.to(torch.bfloat16) for k, v in w.items()}, os.path.join(c, "model.safetensors"))
    assert not H.compare_safetensors_dirs(a, c)["identical"]                     # a bf16 export is not the f32 base
    save_file({"model.w": w["model.w"]}, os.path.join(c, "model.safetensors"))
    assert H.compare_safetensors_dirs(a, c)["n_only_a"] == 1
    # the in-memory variant used for the KL reference
    bf = {k: v.to(torch.bfloat16) for k, v in w.items()}
    save_file(bf, os.path.join(c, "model.safetensors"))
    assert H.compare_state_dict_with_dir({k: v.clone() for k, v in bf.items()}, c)["identical"]
    r = H.compare_state_dict_with_dir(w, c)                               # an f32 reference is not the conversion
    assert not r["identical"] and r["dtype_pairs"] == {"torch.float32|torch.bfloat16": 2}
    assert H.compare_state_dict_with_dir({"model.w": bf["model.w"]}, c)["n_only_file"] == 1


# ------------------------------------------------------------------------------------------------
# 9. against the installed verl 0.9.1 (project environment, CPU)
# ------------------------------------------------------------------------------------------------
def composed(overrides=()):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    cfg_dir = os.path.dirname(L.find_recipe_file("rp_grpo_gsm8k.yaml"))
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        return compose(config_name="rp_grpo_gsm8k", overrides=[
            f"rp.base={B1E21}", "rp.lr=1e-06", "rp.gpus=4", "rp.micro_bsz=8"]
            + [x for x in ["actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8"]      # the launcher always sets it (D1)
               if not any(str(o).startswith("actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=") for o in overrides)]
            + list(overrides))


@needs_verl
def test_trainer_subclasses_match_the_installed_verl():
    import verl
    T = importlib.import_module("rp_trainer")
    from verl.single_controller.base.decorator import MAGIC_ATTR
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
    from verl.workers.engine_workers import ActorRolloutRefWorker
    assert verl.__version__ == "0.9.1"
    assert issubclass(T.RPTrainerSync, PPOTrainerSync) and issubclass(T.RPActorRolloutRefWorker, ActorRolloutRefWorker)
    for name in ("_init_resource_pool_mgr", "_load_checkpoint", "_save_checkpoint", "on_step_end", "on_step_begin",
                 "_next_train_batch", "step", "fit", "_shutdown_dump_executor", "get_llm_client",
                 "get_teacher_client", "get_reward_handles", "init"):
        assert callable(getattr(PPOTrainer, name)), name
    for name in ("_load_checkpoint", "_save_checkpoint", "on_step_end", "on_step_begin", "_next_train_batch", "step", "fit"):
        a = list(inspect.signature(getattr(PPOTrainerSync, name)).parameters)
        b = list(inspect.signature(getattr(T.RPTrainerSync, name)).parameters)
        assert a == b, (name, a, b)
    for name in ("rp_set_save_contents", "rp_state_probe", "rp_ref_compare"):
        assert hasattr(getattr(T.RPActorRolloutRefWorker, name), MAGIC_ATTR), name
    # the facts of the v1 loop this integration relies on
    src = inspect.getsource(PPOTrainer.fit)
    assert "self.global_steps += 1" in src and "self._save_checkpoint()" in src
    assert src.index("self._save_checkpoint()") < src.index("self.on_step_end()") < src.index("self._compute_metrics(")
    assert "self.step(metrics, self.timing_raw)" in src and "self.on_step_begin()" in src
    assert "tu.assign_non_tensor_data(batch, \"global_steps\", self.global_steps)" in inspect.getsource(PPOTrainer._next_train_batch)
    save = inspect.getsource(PPOTrainer._save_checkpoint)
    assert save.index("latest_checkpointed_iteration.txt") < save.rindex("self.checkpoint_callback.on_save(")
    assert "data.pt" in save and "data.pt" in inspect.getsource(PPOTrainer._load_checkpoint)
    from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager
    assert "checkpoint_save_contents" in inspect.getsource(BaseCheckpointManager.should_save_hf_model.fget)
    from verl.trainer.main_ppo import TaskRunnerV1
    run_src = inspect.getsource(TaskRunnerV1.__ray_actor_class__.run)
    for piece in ("tq.init(config.transfer_queue)", "self.trainer.init()", "tracking.finish(", "tq.close()"):
        assert piece in run_src and piece in inspect.getsource(T.RPTaskRunner.__ray_actor_class__.run), piece


@needs_verl
def test_recipe_invariants_on_the_composed_config():
    T = importlib.import_module("rp_trainer")
    cfg = composed()
    rt = T.rt_knobs(cfg)
    assert rt["light_interval_s"] == 900.0 and rt["registered"] and rt["stop_after_step"] is None
    T.check_recipe_invariants(cfg, rt)
    assert cfg.rp.run == L.run_name(B1E21) and cfg.trainer.default_local_dir.endswith(f"/runs/rl/{cfg.rp.run}/checkpoints")
    p = L.plan_launch(B1E21, job_id="9", check_fs=False, stop_after=60, cpus=32)
    cfg = composed([x for x in p["cmd"][6:] if not x.startswith("hydra.")])
    rt = T.rt_knobs(cfg)
    assert rt["stop_after_step"] == 60 and rt["job_id"] == 9 or str(rt["job_id"]) == "9"
    T.check_recipe_invariants(cfg, rt)
    assert cfg.trainer.rollout_data_dir.endswith("/jobs/9/rollouts") and cfg.ray_kwargs.ray_init.num_cpus == 32
    e = L.plan_launch(SMOKE, eng="smoke20", job_id="9", check_fs=False, light_interval_s=120, die_at_step=7, stop_after=20)
    cfg = composed([x for x in e["cmd"][6:] if not x.startswith(("hydra.", "rp.base=", "rp.lr=", "rp.gpus=", "rp.micro_bsz="))]
                   + [f"rp.base={SMOKE}", "rp.lr=1.69e-06", "rp.gpus=1", "rp.micro_bsz=32"])
    T.check_recipe_invariants(cfg, T.rt_knobs(cfg))
    assert "/runs/eng/" in cfg.trainer.default_local_dir and cfg.trainer.experiment_name.startswith("eng_smoke20__")
    for bad in (["trainer.save_freq=10"], ["actor_rollout_ref.actor.ppo_epochs=2"], ["data.train_batch_size=32"],
                ["trainer.resume_mode=disable"], ["rp.run=other"], ["+rp_rt.die_at_step=7"],
                ["+rp_rt.light_interval_s=60"], ["+rp_rt.stop_after_step=50"], ["rp.out=/somewhere/else"],
                ["actor_rollout_ref.rollout.seed=5"], ["+rp_rt.registered=false"],
                ["trainer.checkpoint_callback_class=null"], ["actor_rollout_ref.actor.optim.lr_warmup_steps=0"],
                ["+rp_rt.ref_check=false"], ["+rp_rt.step0_export=false"],
                ["actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=true"]):       # D-O2 / F4
        c = composed(bad)
        with pytest.raises(ValueError):
            T.check_recipe_invariants(c, T.rt_knobs(c))
    with pytest.raises(ValueError, match="unknown rp_rt"):
        T.rt_knobs(composed(["+rp_rt.typo=1"]))


DYN_KEYS = ("actor_rollout_ref.actor.use_dynamic_bsz", "actor_rollout_ref.actor.ppo_max_token_len_per_gpu",
            "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz", "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu",
            "actor_rollout_ref.ref.log_prob_use_dynamic_bsz", "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu")


def swap_override(overrides, key, value):
    """The override list with `key` set to `value` (replaced in place: one override per key)."""
    hit = [i for i, x in enumerate(overrides) if x.lstrip("+").split("=", 1)[0] == key.lstrip("+")]
    assert len(hit) == 1, (key, hit)
    out = list(overrides)
    out[hit[0]] = f"{overrides[hit[0]].split('=', 1)[0]}={value}"
    return out


@needs_verl
def test_dynamic_micro_batching_on_the_composed_config():
    """review_P TA-P1 (node only, real verl 0.9.1 + hydra): the six overrides of plan_launch(dynamic_bsz=True) carry
    no `+`, so every key must already exist in the composed recipe; the composition passes the invariant check
    as ONE switch with ONE cap, and each single departure is refused. Before this test the first execution of
    these lines on real verl was a GPU job."""
    from omegaconf import OmegaConf
    T = importlib.import_module("rp_trainer")
    # the keys exist in verl's schema with dynamic micro-batching off (what the frozen yaml composes to)
    off = composed()
    for k in DYN_KEYS:
        assert OmegaConf.select(off, k, default="MISSING") != "MISSING", k
    assert [OmegaConf.select(off, k) for k in DYN_KEYS[0::2]] == [False, False, False]
    rt = T.rt_knobs(off)
    assert rt["dynamic_bsz"] is False and rt["token_cap"] is None
    # an engineering run with the switch on, exactly as the launcher composes it
    e = L.plan_launch(SMOKE, eng="dyn", job_id="9", check_fs=False, job_name="", dynamic_bsz=True)
    skip = ("hydra.", "rp.base=", "rp.lr=", "rp.gpus=", "rp.micro_bsz=")
    base = [x for x in e["cmd"][6:] if not x.startswith(skip)] + [f"rp.base={SMOKE}", "rp.lr=1.69e-06", "rp.gpus=1", "rp.micro_bsz=32"]
    assert all(any(x.startswith(k + "=") for x in base) for k in DYN_KEYS)       # without a `+`: the key must exist
    cfg = composed(base)
    cap = e["gpu_plan"]["token_cap"]
    assert cap == L.dynamic_token_cap(e["gpu_plan"]["micro_bsz_plan"]) == 31200
    assert [OmegaConf.select(cfg, k) for k in DYN_KEYS] == [True, cap, True, cap, True, cap]
    rt = T.rt_knobs(cfg)
    assert rt["dynamic_bsz"] is True and int(rt["token_cap"]) == cap and not rt["registered"]
    T.check_recipe_invariants(cfg, rt)
    # verl's own requirement next to ours: the fixed micro-batch keys stay valid
    assert cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 32
    # each single departure from "one switch, one cap" is refused
    for key, value, msg in ((DYN_KEYS[1], 16384, "one token cap"), (DYN_KEYS[3], 16384, "one token cap"),
                            (DYN_KEYS[5], 16384, "one token cap"), (DYN_KEYS[0], "false", "dynamic micro-batching is on"),
                            (DYN_KEYS[2], "false", "dynamic micro-batching is on"),
                            (DYN_KEYS[4], "false", "dynamic micro-batching is on"),
                            ("rp_rt.token_cap", 16384, "one token cap"),
                            ("rp_rt.dynamic_bsz", "false", "dynamic micro-batching is off")):
        c = composed(swap_override(base, key, value))
        with pytest.raises(ValueError, match=msg):
            T.check_recipe_invariants(c, T.rt_knobs(c))
    low = base
    for k in DYN_KEYS[1::2] + ("rp_rt.token_cap",):
        low = swap_override(low, k, 2000)
    c = composed(low)
    with pytest.raises(ValueError, match="below one full-length sequence"):
        T.check_recipe_invariants(c, T.rt_knobs(c))
    # a registered run: off, and the switch refused while it is not adopted
    assert L.DYNAMIC_BSZ_ADOPTED is False
    p = L.plan_launch(B1E21, job_id="9", check_fs=False, job_name="")
    reg = [x for x in p["cmd"][6:] if not x.startswith("hydra.")]
    assert not any(x.startswith(k + "=") for x in reg for k in DYN_KEYS)
    c = composed(reg)
    T.check_recipe_invariants(c, T.rt_knobs(c))
    on = swap_override(swap_override(reg, "rp_rt.dynamic_bsz", "true"), "rp_rt.token_cap", 8666)
    on += [f"{k}={'true' if i % 2 == 0 else 8666}" for i, k in enumerate(DYN_KEYS)]
    c = composed(on)
    with pytest.raises(ValueError, match="a registered run takes dynamic micro-batching off"):
        T.check_recipe_invariants(c, T.rt_knobs(c))


@needs_verl
def test_verl_warmup_schedule_is_the_recorded_one():
    """E6 on CPU: verl's constant-with-warm-up scheduler with lr_warmup_steps 10, stepped once per update."""
    import torch
    from verl.utils.torch_functional import get_constant_schedule_with_warmup
    lr = 1.195e-06
    w = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([w], lr=lr, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8)
    sched = get_constant_schedule_with_warmup(optimizer=opt, num_warmup_steps=10)
    before = w.detach().clone()
    for step in range(1, 15):
        assert sched.last_epoch == step - 1                               # optimizer updates so far
        assert L._close(opt.param_groups[0]["lr"], L.lr_applied(lr, step)), step
        opt.zero_grad()
        (w.sum() * 3.0).backward()
        opt.step()
        if step == 1:
            assert torch.equal(w.detach(), before)                        # the first update runs at lr 0
        sched.step()
        assert L._close(sched.get_last_lr()[0], L.lr_after(lr, step)), step
    assert not torch.equal(w.detach(), before)


@needs_verl
def test_frozen_callback_and_pin_repair(tmp_path):
    """rp_ckpt (frozen) prunes every unpinned directory at a light save: a full save whose PINNED
    was lost (kill between tracker and callback) is deleted unless rp_runlib.pin_full_saves ran."""
    from rp_ckpt import RPCheckpointCallback
    cb = RPCheckpointCallback(config=None)
    for repair in (False, True):
        ckpt = str(tmp_path / f"run{int(repair)}" / "checkpoints")
        make_save(ckpt, 20, pinned=False)
        d27 = make_save(ckpt, 27)
        if repair:                                        # the trainer repairs pins before every light save
            assert L.pin_full_saves(ckpt) == ["global_step_20"]
        cb.on_save(trainer=None, global_step=27, checkpoint_dir=d27)
        d33 = make_save(ckpt, 33)
        cb.on_save(trainer=None, global_step=33, checkpoint_dir=d33)
        left = sorted(d for d in os.listdir(ckpt) if d.startswith("global_step_"))
        assert left == (["global_step_20", "global_step_33"] if repair else ["global_step_33"])
        d40 = make_save(ckpt, 40, pinned=False)
        cb.on_save(trainer=None, global_step=40, checkpoint_dir=d40)
        assert os.path.exists(os.path.join(d40, "PINNED"))
        recs, _ = L.read_records(os.path.join(os.path.dirname(ckpt), "continuity.jsonl"))
        assert [(r["step"], r["kind"]) for r in recs] == [(27, "light"), (33, "light"), (40, "full")]


class FakeTokenizer:
    """Enough of a tokenizer for the agent loop: one token per character, ids offset by 1000."""

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [1000 + ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i - 1000) if i >= 1000 else "<s>" for i in ids)


@needs_verl
def test_frozen_agent_loop_against_the_installed_verl():
    """E3 / E8(a) on CPU: the frozen RawCompletionAgentLoop.run with the kwargs that verl 0.9.1's v1
    worker passes, against the installed LLMServerClient / TokenOutput / AgentLoopOutput classes."""
    from omegaconf import OmegaConf
    import rp_agent_loop as A
    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, _agent_loop_registry
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
    from verl.workers.rollout.llm_server import LLMServerClient
    from verl.workers.rollout.replica import TokenOutput
    assert _agent_loop_registry["rp_raw_completion"]["_target_"] == "rp_agent_loop.RawCompletionAgentLoop"
    sig = inspect.signature(LLMServerClient.generate)
    assert {"request_id", "prompt_ids", "sampling_params"} <= set(sig.parameters)
    assert any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())      # priority=...
    assert {"token_ids", "log_probs", "num_preempted", "extra_fields"} <= set(TokenOutput.model_fields)
    wsrc = inspect.getsource(AgentLoopWorkerTQ.__ray_actor_class__)
    assert "session_id=i" in wsrc and 'batch["global_steps"], batch["index"]' in wsrc
    from verl.utils.dataset.rl_dataset import RLHFDataset
    assert 'row_dict["index"] = index' in inspect.getsource(RLHFDataset.__getitem__)
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer  # noqa: F401
    gsrc = inspect.getsource(sys.modules["verl.workers.rollout.vllm_rollout.vllm_async_server"])
    assert "SamplingParams(max_tokens=max_tokens, **sampling_params)" in gsrc           # a request seed reaches vLLM

    calls = []

    class FakeServer:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            calls.append({"prompt_ids": prompt_ids, "sampling_params": dict(sampling_params), "kwargs": kwargs})
            text = " 4 + 4 = 8\n#### 8\n\nQuestion: next one"
            return TokenOutput(token_ids=[1000 + ord(c) for c in text], log_probs=None, stop_reason="completed",
                               num_preempted=0, extra_fields={"global_steps": 3, "min_global_steps": 3,
                                                              "max_global_steps": 3})

    loop = object.__new__(A.RawCompletionAgentLoop)
    loop.rollout_config = OmegaConf.create({"prompt_length": 1536, "response_length": 512, "seed": 1})
    loop.tokenizer, loop.server_manager = FakeTokenizer(), FakeServer()
    loop.prompt_length, loop.response_length = 1536, 512
    shared = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "logprobs": False}
    kw = dict(raw_prompt=[{"role": "user", "content": "Question: q\nAnswer:"}], index=4711, global_steps=3,
              session_id=5, uid="u", data_source="gsm8k_rp", reward_model={"ground_truth": "8"}, extra_info={})
    out = asyncio.run(loop.run(shared, **kw))
    assert isinstance(out, AgentLoopOutput)
    assert out.prompt_ids[0] == 128000 and out.prompt_ids[1:] == [1000 + ord(c) for c in "Question: q\nAnswer:"]
    seed = L.rp_seed.request_seed(1, 3, 4711, 5)
    assert calls[0]["sampling_params"]["seed"] == seed and "seed" not in shared      # the shared dict is not mutated
    assert calls[0]["kwargs"] == {"priority": 0} and out.extra_fields["rp_seed"] == str(seed)
    text = FakeTokenizer().decode(out.response_ids)
    assert text.endswith("Question:") and out.extra_fields["rp_terminated"] == "stop"   # terminating token kept
    assert out.response_mask == [1] * len(out.response_ids) and out.response_logprobs is None
    assert out.extra_fields["min_global_steps"] == 3 and out.extra_fields["max_global_steps"] == 3
    d = out.as_dict()
    assert d["prompts"].tolist() == out.prompt_ids and d["responses"].shape[0] == len(out.response_ids)
    # 16 sessions of one prompt: 16 different seeds; a missing field is an error, never an unseeded draw
    seeds = set()
    for s in range(16):
        asyncio.run(loop.run(shared, **dict(kw, session_id=s)))
        seeds.add(calls[-1]["sampling_params"]["seed"])
    assert len(seeds) == 16
    with pytest.raises(KeyError):
        asyncio.run(loop.run(shared, **{k: v for k, v in kw.items() if k != "global_steps"}))
    with pytest.raises(ValueError):
        asyncio.run(loop.run(shared, **dict(kw, raw_prompt=[{"role": "user", "content": "x" * 1600}])))


@needs_verl
def test_preflight_script_self_test():
    """The all-reduce preflight on CPU (gloo, 2 processes): same code path except the device."""
    r = subprocess.run([sys.executable, os.path.join(RL, "rp_preflight.py"), "--gpus", "2", "--backend", "gloo"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["ok"] and len(res["results"]) == 2 and all(x["all_reduce_ok"] for x in res["results"])


# ------------------------------------------------------------------------------------------------
# 10. the trainer subclass, driven on CPU with verl's heavy methods replaced by file-level fakes
# ------------------------------------------------------------------------------------------------
class Killed(Exception):
    pass


class FakeWG:
    """Stands in for the actor worker group: optimizer-update counter and save contents."""

    def __init__(self, lr, full_contents):
        self.lr, self.updates, self.contents = lr, 0, list(full_contents)

    def rp_set_save_contents(self, contents):
        prev, self.contents = self.contents, list(contents)
        return [prev]

    def rp_state_probe(self):
        return [{"rank": 0, "lr": L.lr_applied(self.lr, self.updates + 1), "sched_updates": self.updates,
                 "master_dtype": "torch.float32", "optimizer": "AdamW",
                 "code_sha256": {n: L.sha256_file(os.path.join(RL, n)) for n in L.CODE_FILES}, "pg": dict(L.PG_STATE)}]

    def rp_ref_compare(self, bf16_dir):
        self.ref_checked = bf16_dir
        return [{"identical": True, "dir": bf16_dir}, None]


class FakeBatch:
    def __init__(self):
        self.keys = [f"uid{g}_{s}_0" for g in range(64) for s in range(16)]
        self.tags = [{} for _ in self.keys]
        self.partition_id = "train"


def install_fakes(monkeypatch, T, order, saved):
    from rp_ckpt import RPCheckpointCallback
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    def init(self, config):
        self.config = config
        self.checkpoint_callback = RPCheckpointCallback(config=config)
        self.total_training_steps = 100
        self.actor_rollout_wg = FakeWG(float(config.rp.lr), config.actor_rollout_ref.actor.checkpoint.save_contents)

    def load(self):
        ck = self.config.trainer.default_local_dir
        n = L.read_tracker(ck) if os.path.isdir(ck) else None
        self.global_steps = n if n is not None and os.path.isdir(L.step_dir(ck, n)) else 0
        self.actor_rollout_wg.updates = self.cursor = self.global_steps

    def save(self):
        ck, n = self.config.trainer.default_local_dir, int(self.global_steps)
        make_save(ck, n, full=True, pinned=False, weights="hf_model" in self.actor_rollout_wg.contents)
        saved.append((n, list(self.actor_rollout_wg.contents)))
        self.checkpoint_callback.on_save(trainer=self, global_step=n, checkpoint_dir=L.step_dir(ck, n), async_save=False)

    def next_batch(self, num_prompts=None):
        idx = order[self.cursor * 64:(self.cursor + 1) * 64]
        self.cursor += 1
        return {"index": idx}

    def step(self, metrics, timing_raw):
        self._next_train_batch()
        self.actor_rollout_wg.updates += 1
        metrics["actor/lr"] = L.lr_after(self.actor_rollout_wg.lr, self.global_steps)
        return FakeBatch()

    monkeypatch.setattr(PPOTrainerSync, "__init__", init)
    monkeypatch.setattr(PPOTrainer, "_load_checkpoint", load)
    monkeypatch.setattr(PPOTrainer, "_save_checkpoint", save)
    monkeypatch.setattr(PPOTrainer, "_next_train_batch", next_batch)
    monkeypatch.setattr(PPOTrainer, "step", step)
    monkeypatch.setattr(PPOTrainer, "on_step_begin", lambda self: None)
    monkeypatch.setattr(PPOTrainerSync, "on_step_end", lambda self: None)
    monkeypatch.setattr(PPOTrainer, "_shutdown_dump_executor", lambda self: None)
    monkeypatch.setattr(T.RPTrainerSync, "_rp_step_stats", lambda self, batch: L.reward_stats(
        batch.keys, [1.0 if (i * 7 + self.global_steps) % 16 == 0 else 0.0 for i in range(1024)]))
    monkeypatch.setattr(H, "compare_safetensors_dirs", lambda a, b: {"identical": True, "a": a, "b": b})


def drive(t, clock, kill_after_step=None, seconds_per_step=70.0):
    """The order of verl's PPOTrainer.fit: load, then per step begin / step / save / end."""
    t.rp_policy = L.LightSavePolicy(float(t.rp_rt["light_interval_s"]), clock)
    t._load_checkpoint()
    t.global_steps += 1
    while t.global_steps <= t.total_training_steps:
        t.on_step_begin()
        clock.t += seconds_per_step
        t.step({}, {})
        if kill_after_step == t.global_steps:
            raise Killed()
        if L.is_full_step(t.global_steps):
            t._save_checkpoint()
        t.on_step_end()
        t.global_steps += 1


@needs_verl
def test_trainer_subclass_kill_resume_and_saves_on_cpu(tmp_path, monkeypatch):
    T = importlib.import_module("rp_trainer")
    root = str(tmp_path / "RP")
    order, saved, clock = data_order(0), [], Clock()
    install_fakes(monkeypatch, T, order, saved)

    def trainer(job, retry=0, stop_after=20, cause=""):
        p = L.plan_launch(SMOKE, eng="smoke20", job_id=job, root=root, check_fs=False, stop_after=stop_after,
                          retry=retry, root_cause=cause, job_name="")
        # (check_fs=False plans resume_step 0; the launcher's real plan carries the tracker's step)
        skip = ("hydra.", "rp.base=", "rp.lr=", "rp.gpus=", "rp.micro_bsz=", "+rp_rt.resume_step=")
        cfg = composed([x for x in p["cmd"][6:] if not x.startswith(skip)]
                       + [f"rp.base={SMOKE}", "rp.lr=1.69e-06", "rp.gpus=1", "rp.micro_bsz=32"])
        monkeypatch.setenv("RP_ROOT_CAUSE", cause)
        return T.RPTrainerSync(cfg), p

    os.makedirs(os.path.join(root, "models_bf16", SMOKE))
    with open(os.path.join(root, "models_bf16", SMOKE, "CONVERT.json"), "w") as f:
        f.write("{}")
    # job 1: fresh start, step-0 export, light save at step 13 (13 x 70 s >= 900 s), killed after step 17
    t, p = trainer("1")
    ck, cont = p["dirs"]["checkpoints"], p["dirs"]["continuity"]
    with pytest.raises(Killed):
        drive(t, clock, kill_after_step=17)
    assert saved[0][0] == 0 and "hf_model" in saved[0][1]                 # step-0 export through the save path
    assert saved[1] == (13, ["model", "optimizer", "extra"])              # light save: no HF export
    assert t.actor_rollout_wg.contents == saved[0][1]                     # contents restored after the light save
    assert L.read_tracker(ck) == 13 and os.path.exists(os.path.join(ck, "global_step_0", "READY"))
    assert not os.path.exists(os.path.join(ck, "global_step_13", "READY"))
    recs, _ = L.read_records(cont)
    assert [r["kind"] for r in recs[:4]] == ["full", "step0", "job_start", "step"] or \
        [r["kind"] for r in recs[:4]] == ["job_start", "full", "step0", "step"]
    assert max(r["step"] for r in recs if r["kind"] == "step") == 17

    # job 2: without --retry the plan would refuse; the trainer resumes from the light save of step 13
    t, _ = trainer("2", retry=1, cause="engineering kill after step 17 (resume test)")
    with pytest.raises(T.RPCleanStop):
        drive(t, clock)
    recs, _ = L.read_records(cont)
    v = L.verify_continuity(recs, lr=1.69e-06, rl_seed=0, run=p["run"])
    assert v["ok"], v["errors"]
    assert v["redone_steps"] == [14, 15, 16, 17] and v["last_step"] == 20 and not v["reward_mismatch"]
    js = [r for r in recs if r["kind"] == "job_start"]
    assert [j["resume_step"] for j in js] == [0, 13] and js[1]["retry"] == 1 and "resume test" in js[1]["root_cause"]
    assert all(j["ref_compare"]["identical"] for j in js) and t.actor_rollout_wg.ref_checked.endswith("/models_bf16/" + SMOKE)
    assert recs[-1]["kind"] == "job_end" and recs[-1]["last_step"] == 20 and recs[-1]["reason"] == "stop_after_step"
    assert saved[-1][0] == 20 and "hf_model" in saved[-1][1]
    d20 = os.path.join(ck, "global_step_20")
    assert os.path.exists(os.path.join(d20, "PINNED")) and os.path.exists(os.path.join(d20, "actor", "huggingface", "model.safetensors"))
    ready = json.load(open(os.path.join(d20, "READY")))
    assert ready["run"] == p["run"] and ready["step"] == 20 and ready["eval_seed"] == L.rp_seed.eval_seed(p["run"], 20)
    assert H.check_ready(root, p["run"], 20)["ok"] and H.check_ready(root, p["run"], 0)["ok"]
    steps = {r["step"]: r for r in recs if r["kind"] == "step"}
    assert steps[1]["lr"] == 0.0 and L._close(steps[11]["lr"], 1.69e-06) and steps[5]["indices"] == order[256:320]
    assert steps[3]["step_seed"] == L.rp_seed.step_seed(0, 3) and steps[3]["sched_updates"] == 2

    # job 3: planned continuation after the clean stop (no retry needed), 21 .. 40
    assert L.retry_gate(recs, 0, "")["ok"]
    t, _ = trainer("3", stop_after=40)
    with pytest.raises(T.RPCleanStop):
        drive(t, clock, seconds_per_step=20.0)                             # fast steps: no light save
    recs, _ = L.read_records(cont)
    v = L.verify_continuity(recs, lr=1.69e-06, rl_seed=0, run=p["run"])
    assert v["ok"] and v["last_step"] == 40 and [s for s, c in saved if "hf_model" in c] == [0, 20, 40]
    assert sorted(d for d in os.listdir(ck) if d.startswith("global_step_")) == [
        "global_step_0", "global_step_13", "global_step_20", "global_step_40"]

    # a foreign checkpoint directory (no continuity record) is refused by the trainer as well
    os.remove(cont)
    t, _ = trainer("4", stop_after=60)
    with pytest.raises(RuntimeError, match="start refused"):
        drive(t, clock)


@needs_verl
def test_stop_request_on_the_real_trainer_class(tmp_path, monkeypatch):
    """review_P TA-P1 (node only): the stop request of D-P2 on the real RPTrainerSync (verl 0.9.1's PPOTrainerSync
    underneath). The file is ignored until a step whose previous step has a save of this job; then the job ends
    cleanly with job_end reason stop_request, nothing is deleted, and the next plan refuses while the file exists."""
    T = importlib.import_module("rp_trainer")
    root = str(tmp_path / "RP")
    order, saved, clock = data_order(0), [], Clock()
    install_fakes(monkeypatch, T, order, saved)
    assert "STOP_REQUEST_FILE" in inspect.getsource(T.RPTrainerSync.on_step_begin)
    p = L.plan_launch(SMOKE, eng="stopreq", job_id="1", root=root, check_fs=False, stop_after=20, job_name="")
    skip = ("hydra.", "rp.base=", "rp.lr=", "rp.gpus=", "rp.micro_bsz=", "+rp_rt.resume_step=")
    cfg = composed([x for x in p["cmd"][6:] if not x.startswith(skip)]
                   + [f"rp.base={SMOKE}", "rp.lr=1.69e-06", "rp.gpus=1", "rp.micro_bsz=32"])
    monkeypatch.setenv("RP_ROOT_CAUSE", "")
    os.makedirs(os.path.join(root, "models_bf16", SMOKE))
    with open(os.path.join(root, "models_bf16", SMOKE, "CONVERT.json"), "w") as f:
        f.write("{}")
    t = T.RPTrainerSync(cfg)
    assert p["stop_request_file"] == os.path.join(str(cfg.rp.out), L.STOP_REQUEST_FILE)
    os.makedirs(str(cfg.rp.out), exist_ok=True)
    with open(p["stop_request_file"], "w"):
        pass                                                               # on file from the first step on
    with pytest.raises(T.RPCleanStop, match="stop request honoured after the save of step 13"):
        drive(t, clock)                                                    # 70 s per step: light save at step 13
    recs, _ = L.read_records(p["dirs"]["continuity"])
    end = [r for r in recs if r["kind"] == "job_end"]
    assert len(end) == 1 and end[0]["reason"] == "stop_request" and end[0]["last_step"] == 13
    assert end[0]["stop_file"] == p["stop_request_file"]
    assert [r["step"] for r in recs if r["kind"] == "step"] == list(range(1, 14))      # steps 1..12 ignored the file
    assert saved[-1] == (13, ["model", "optimizer", "extra"]) and L.read_tracker(p["dirs"]["checkpoints"]) == 13
    assert os.path.exists(p["stop_request_file"])                          # the job deletes nothing
    assert L.verify_continuity(recs, lr=1.69e-06, rl_seed=0, run=p["run"])["ok"]


# ------------------------------------------------------------------------------------------------
# 11. defects found by the verification pass of 2026-11-28 (each test fails on the pre-fix files)
# ------------------------------------------------------------------------------------------------
def test_retry_gate_ignores_records_not_written_by_a_job():
    """rp_eval_hook rm-step0 appends "step0_removed" after the clean stop at step 60; the continuation
    60 -> 100 is still a planned continuation, not a retry."""
    recs, _ = sim_run(RUN0, 0, 1e-6, 60)
    last = max(r["t_unix"] for r in recs if "t_unix" in r)
    done = recs + [{"kind": "job_end", "last_step": 60, "reason": "stop_after_step", "t_unix": last + 5},
                   {"kind": "step0_removed", "run": RUN0, "dir": "x/global_step_0", "time": L.now_iso()}]
    assert L.retry_gate(done, 0, "", now=last + 6)["ok"]
    killed = recs + [{"kind": "step0_removed", "run": RUN0, "dir": "x/global_step_0", "time": L.now_iso()}]
    assert not L.retry_gate(killed, 0, "", now=last + 3600)["ok"]          # an unclean end still needs --retry


def test_plan_puts_the_datasets_cache_on_the_node(tmp_path):
    """verl's dataset takes a FileLock in HF_DATASETS_CACHE; the default is on /public (flock -> ENOLCK)."""
    p = L.plan_launch(B1E21, "x1", 0, job_id="600123", check_fs=False, job_name="")
    assert p["env"]["HF_DATASETS_CACHE"] == "/tmp/rp_600123/hf_datasets"
    # verl asserts that the micro-batch divides each rank's share of the 1,024 trajectories (job 599170)
    assert [L.runnable_micro_bsz(m, g) for m, g in ((36, 1), (45, 1), (32, 1), (36, 2), (10, 4), (31, 2), (3, 8))] == \
        [32, 32, 32, 32, 8, 16, 2]
    assert p["gpu_plan"]["micro_bsz_plan"] == 10 and p["gpu_plan"]["micro_bsz"] == 8 and "rp.micro_bsz=8" in p["cmd"]
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8" in p["cmd"]
    # the unfused log-prob path of verl loops over tokens in Python without flash-attn (jobs 599444 / 599657)
    assert "actor_rollout_ref.model.use_fused_kernels=true" in p["cmd"]
    assert "actor_rollout_ref.model.fused_kernel_options.impl_backend=torch" in p["cmd"]
    # verl's default attention implementation needs flash-attn, which the environment does not have (job 599096)
    assert "+actor_rollout_ref.model.override_config.attn_implementation=sdpa" in p["cmd"]
    # verl 0.9.1 cannot construct the frozen agent loop on a Delphi checkpoint (job 599110): constructor-only subclass
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=rp_raw_completion_rt" in p["cmd"]
    assert any(c.startswith("actor_rollout_ref.rollout.agent.agent_loop_config_path=") and c.endswith(
        "/rl/config/rp_agent_loops_rt.yaml") for c in p["cmd"])
    rt = open(os.path.join(RL, "rp_agent_loop_rt.py")).read()
    assert "class RawCompletionAgentLoopRT(RawCompletionAgentLoop)" in rt and "async def run" not in rt   # run() is inherited
    assert "export HF_DATASETS_CACHE=/tmp/rp_600123/hf_datasets" in L.plan_to_shell(p)
    root, models = fake_root(tmp_path)
    r = launcher(root, ["--base", B1E21, "--model-root", models, "--dry-run"])
    assert r.returncode == 0 and "HF_DATASETS_CACHE=" in r.stdout and "/hf_datasets" in r.stdout
    src = open(os.path.join(RL, "launch_rl.sh")).read()
    assert '"$HF_DATASETS_CACHE"' in src.split("mkdir -p \"$TMPDIR\"")[1].split("\n")[0]      # created with the other caches


def test_launcher_drops_rocr_visible_devices(tmp_path):
    """SLURM exports ROCR_VISIBLE_DEVICES next to CUDA_VISIBLE_DEVICES; verl 0.9.1 refuses to create a
    worker when both are set (GPU smoke job 599066). The job body unsets it before anything runs."""
    root, models = fake_root(tmp_path)
    r = launcher(root, ["--base", B1E21, "--model-root", models, "--dry-run"],
                 {"ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "0"})
    assert r.returncode == 0, r.stderr + r.stdout
    lines = [l.strip() for l in r.stdout.splitlines()]
    assert "ROCR_VISIBLE_DEVICES=" in lines and "CUDA_VISIBLE_DEVICES=0" in lines


@needs_verl
def test_trainer_repairs_ready_and_step0_comparison_after_a_kill(tmp_path, monkeypatch):
    """Kill windows of a save: (a) after verl's tracker write, before READY of a full save;
    (b) after READY of the step-0 export, before its comparison with the base was recorded."""
    T = importlib.import_module("rp_trainer")
    root = str(tmp_path / "RP")
    order, saved, clock = data_order(0), [], Clock()
    install_fakes(monkeypatch, T, order, saved)
    compares = []
    monkeypatch.setattr(H, "compare_safetensors_dirs", lambda a, b: compares.append((a, b)) or {"identical": True})

    def trainer(job, retry=0, stop_after=20, cause=""):
        p = L.plan_launch(SMOKE, eng="smoke20", job_id=job, root=root, check_fs=False, stop_after=stop_after,
                          retry=retry, root_cause=cause, job_name="")
        skip = ("hydra.", "rp.base=", "rp.lr=", "rp.gpus=", "rp.micro_bsz=", "+rp_rt.resume_step=")
        cfg = composed([x for x in p["cmd"][6:] if not x.startswith(skip)]
                       + [f"rp.base={SMOKE}", "rp.lr=1.69e-06", "rp.gpus=1", "rp.micro_bsz=32"])
        monkeypatch.setenv("RP_ROOT_CAUSE", cause)
        return T.RPTrainerSync(cfg), p

    os.makedirs(os.path.join(root, "models_bf16", SMOKE))
    with open(os.path.join(root, "models_bf16", SMOKE, "CONVERT.json"), "w") as f:
        f.write("{}")
    # (b) job 1 dies after step 3; its "step0" record is lost (as if the kill fell before the comparison)
    t, p = trainer("1")
    ck, cont = p["dirs"]["checkpoints"], p["dirs"]["continuity"]
    with pytest.raises(Killed):
        drive(t, clock, kill_after_step=3, seconds_per_step=20.0)
    assert len(compares) == 1 and [s for s, _ in saved] == [0]
    lines = [l for l in open(cont).read().splitlines() if json.loads(l)["kind"] != "step0"]
    with open(cont, "w") as f:
        f.write("\n".join(lines) + "\n")
    t, _ = trainer("2", retry=1, cause="engineering kill after step 3 (step-0 comparison test)")
    with pytest.raises(T.RPCleanStop):
        drive(t, clock, seconds_per_step=20.0)
    recs, _ = L.read_records(cont)
    s0 = [r for r in recs if r["kind"] == "step0"]
    assert len(compares) == 2 and len(s0) == 1 and s0[0]["saved_by_this_job"] is False     # compared, not re-saved
    assert [s for s, _ in saved] == [0, 20]
    assert L.verify_continuity(recs, lr=1.69e-06, rl_seed=0, run=p["run"])["ok"]
    # (a) the full save of step 20 exists with tracker, but READY is gone and the job did not end cleanly
    d20 = os.path.join(ck, "global_step_20")
    os.remove(os.path.join(d20, "READY"))
    lines = [l for l in open(cont).read().splitlines() if json.loads(l)["kind"] != "job_end"]
    with open(cont, "w") as f:
        f.write("\n".join(lines) + "\n")
    assert not H.check_ready(root, p["run"], 20)["ok"]
    t, _ = trainer("3", retry=2, stop_after=40, cause="engineering kill between tracker and READY (test)")
    with pytest.raises(T.RPCleanStop):
        drive(t, clock, seconds_per_step=20.0)
    ready = json.load(open(os.path.join(d20, "READY")))
    assert ready["repaired"] is True and ready["step"] == 20 and ready["eval_seed"] == L.rp_seed.eval_seed(p["run"], 20)
    assert H.check_ready(root, p["run"], 20)["ok"] and H.check_ready(root, p["run"], 40)["ok"]
    recs, _ = L.read_records(cont)
    js = [r for r in recs if r["kind"] == "job_start"]
    assert [j["ready_repaired"] for j in js] == [False, False, True] and [j["resume_step"] for j in js] == [0, 0, 20]
    assert len(compares) == 2                                                               # no step-0 work on a resume > 0
    assert L.verify_continuity(recs, lr=1.69e-06, rl_seed=0, run=p["run"])["ok"]


# ------------------------------------------------------------------------------------------------
# 12. package O (ops/v11/O_SPEC.md): watchdog, launch record, evaluation stages, projection, rollout rule
# ------------------------------------------------------------------------------------------------
FAKE_TRAINER = r'''
import json, os, signal, subprocess, sys, time
mode = os.environ["FAKE_MODE"]
job_dir = [a.split("=", 1)[1] for a in sys.argv if a.startswith("+rp_rt.job_dir=")][0]
job = [a.split("=", 1)[1] for a in sys.argv if a.startswith("+rp_rt.job_id=")][0]
cont = os.path.join(os.path.dirname(os.path.dirname(job_dir)), "continuity.jsonl")
def rec(kind, **kw):
    with open(cont, "a") as f:
        f.write(json.dumps(dict(kind=kind, slurm_job=job, t_unix=time.time(), **kw)) + "\n")
print("step:1 - critic/score/mean:0.777 - timing_s/gen:1.5")          # what verl's console logger writes
open(os.path.join(job_dir, "pgid.txt"), "w").write("%d %d" % (os.getpid(), os.getpgid(0)))
if mode == "crash_before_start":
    sys.exit(9)
if mode == "no_start":                            # alive, but never reaches its job_start record (package P: start-up deadline)
    time.sleep(300)
if mode in ("hang_ignore_term", "term_ignore"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == "term":
    def h(sig, frm):
        open(os.path.join(job_dir, "got_term"), "w").write("x")
        sys.exit(0)
    signal.signal(signal.SIGTERM, h)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])      # an "actor" of the same group
open(os.path.join(job_dir, "child.pid"), "w").write(str(child.pid))
rec("job_start", resume_step=0, retry=0)
if mode == "clean":
    rec("job_end", last_step=0, reason="test")
    child.kill()
    sys.exit(0)
if mode == "clean_leak":                          # the driver ends, an actor of its group is still alive
    rec("job_end", last_step=0, reason="test")
    sys.exit(0)
if mode == "busy":                                # records keep coming: never idle for a whole window
    t0 = time.time()
    while time.time() - t0 < float(os.environ.get("FAKE_BUSY_S", "4")):
        rec("timing", step=1)
        time.sleep(0.3)
    child.kill()
    sys.exit(0)
time.sleep(300)                                   # hang / term / term_ignore: the "driver" blocks
'''


# PREREG v1.2: `timeout -k 15 <seconds> command...` (the staging call of launch_rl.sh) and `timeout 45 command...`
FAKE_TIMEOUT = """#!/bin/bash
while [ $# -gt 0 ]; do
  case "$1" in
    -k|-s) shift 2 ;;
    --kill-after=*|--signal=*|--foreground|--preserve-status|-v|--verbose) shift ;;
    *) break ;;
  esac
done
shift
exec "$@"
"""


def fake_gpu_root(tmp_path, ngpu=1):
    """fake_root plus what a job body needs on a machine without GPUs: an interpreter shim that runs a fake
    trainer and a fake preflight, a fake nvidia-smi (utilisation read from a file) and `timeout`."""
    root, models = fake_root(tmp_path)
    bindir, util = tmp_path / "bin", tmp_path / "util.txt"
    os.makedirs(bindir)
    os.makedirs(os.path.join(root, ".venv", "bin"))
    util.write_text("0")
    (tmp_path / "fake_trainer.py").write_text(FAKE_TRAINER)
    # PREREG v1.2: the trainer and the preflight run the STAGED interpreter (fake_env_shim, in the archive of
    # fake_root); this shim stays as the shared interpreter of the root
    shim = os.path.join(root, ".venv", "bin", "python")
    with open(shim, "w") as f:
        f.write(f"""#!/bin/bash
case "$*" in
  *rp_preflight.py*) echo '{{"ok": true, "fake": true}}'; exit 0 ;;
  *rp_trainer.py*) exec {sys.executable} {tmp_path}/fake_trainer.py "$@" ;;
esac
exec {sys.executable} "$@"
""")
    with open(bindir / "nvidia-smi", "w") as f:
        f.write(f"""#!/bin/bash
case "$*" in
  *--query-gpu=index*) for g in $(seq 0 {ngpu - 1}); do echo $g; done; exit 0 ;;
  *-l*) while :; do for g in $(seq 0 {ngpu - 1}); do echo "2026/11/28 19:55:21.123, $g, $(cat {util}), 100, 1000"; done; sleep 0.2; done ;;
esac
""")
    with open(bindir / "timeout", "w") as f:
        f.write(FAKE_TIMEOUT)               # PREREG v1.2: the launcher calls `timeout -k 15 <budget> ...`
    for p in (shim, bindir / "nvidia-smi", bindir / "timeout"):
        os.chmod(p, 0o755)
    return root, models, {"PATH": f"{bindir}:{os.environ['PATH']}"}, str(util)


def start_job(root, models, env, mode, job, extra=(), env_extra=None, label="wd"):
    e = dict(os.environ, RP_ROOT=root, RP_PYTHON=sys.executable, FAKE_MODE=mode, RP_TERM_WAIT_S="2", **env)
    for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_CPUS_PER_TASK"):
        e.pop(k, None)
    e.update(env_extra or {})
    args = ["--base", SMOKE, "--eng", label, "--model-root", models, "--job-id", job] + list(extra)
    return subprocess.Popen(["bash", os.path.join(root, "rl", "launch_rl.sh")] + args, env=e,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)


def job_dir_of(root, job, label="wd"):
    return L.run_dirs(root, L.eng_run_name(label, SMOKE), job)["job_dir"]


def pid_gone(pid):
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def wait_gone(pid, seconds=5.0):
    import time
    t = time.time()
    while time.time() - t < seconds and not pid_gone(pid):
        time.sleep(0.1)
    return pid_gone(pid)


def test_watchdog_decision_rule():
    """Both conditions for the whole window; armed only after job_start; a poll without a trace row is not
    activity (package P: a stale trace counts as idle)."""
    w = L.Watchdog(100.0)
    assert not w.armed and not w.observe(1e9, 5, [0.0])                    # not armed: never fires
    w.arm(0.0, 10)
    assert not w.observe(50.0, 10, [0.0, 0.0])                             # idle, but only 50 s
    assert not w.observe(99.9, 10, [0.0])
    assert w.observe(100.0, 10, [0.0, 0.0])                                # 100 s idle on every GPU, no record
    w = L.Watchdog(100.0)
    w.arm(0.0, 10)
    assert not w.observe(90.0, 11, [0.0])                                  # the continuity record grew
    assert w.last_reason == "continuity record grew" and not w.observe(180.0, 11, [0.0])
    assert w.observe(190.0, 11, [0.0])
    w = L.Watchdog(100.0)
    w.arm(0.0, 10)
    assert not w.observe(90.0, 10, [0.0, 3.0])                             # one GPU above 0 %
    assert not w.observe(150.0, 10, []) and w.last_reason.startswith("no new GPU trace row")   # not activity any more
    assert not w.observe(189.9, 10, [0.0]) and w.observe(190.0, 10, [0.0]) and w.idle_s(190.0) == 100.0
    w = L.Watchdog(100.0)
    w.arm(0.0, 10)
    assert not w.observe(99.0, 10, [0.0, 1.0]) and w.last_reason == "GPU utilisation above 0"     # 1 % is activity
    assert not w.observe(150.0, 10, [0.0, 0.0]) and not w.observe(198.9, 10, [0.0]) and w.observe(199.0, 10, [0.0])
    with pytest.raises(ValueError):
        L.Watchdog(0)
    assert L.WATCHDOG_S == 1200.0 and L.WATCHDOG_EXIT == 70 and L.WATCHDOG_GRACE_S == 60.0
    # registered runs take the fixed window; --watchdog-s is an engineering knob
    with pytest.raises(ValueError, match="engineering-only"):
        L.plan_launch(B1E21, job_id="1", check_fs=False, job_name="", watchdog_s=60)
    p = L.plan_launch(SMOKE, eng="wd", job_id="1", check_fs=False, job_name="", watchdog_s=240)
    assert p["watchdog"]["window_s"] == 240.0 and "RP_WATCHDOG_S=240.0" in L.plan_to_shell(p)
    assert L.plan_launch(B1E21, job_id="1", check_fs=False, job_name="")["watchdog"]["window_s"] == 1200.0


def test_trace_tail_reads_complete_rows_once(tmp_path):
    p = tmp_path / "gpu_trace.csv"
    t = L.TraceTail(str(p))
    assert t.read() == []
    p.write_text("timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
                 "2026/11/28 19:55:21.123, 0, 0, 100, 1000\n2026/11/28 19:55:21.123, 1, 37, 1")
    assert t.read() == [0.0]                                               # header skipped, torn last line left
    with open(p, "a") as f:
        f.write("00, 1000\n2026/11/28 19:55:31.123, 0, 5, 100, 1000\n")
    assert t.read() == [37.0, 5.0] and t.read() == []
    assert not L.has_job_start(str(tmp_path / "none.jsonl"), "7")
    write_records(str(tmp_path / "c.jsonl"), [{"kind": "job_start", "slurm_job": "6"}, {"kind": "step", "slurm_job": "7"}])
    assert L.has_job_start(str(tmp_path / "c.jsonl"), 6) and not L.has_job_start(str(tmp_path / "c.jsonl"), "7")


def test_launcher_watchdog_kills_a_hung_trainer_and_runs_the_tail(tmp_path):
    """F9: the driver blocks after job_start with idle GPUs and no new record -> TERM to the process group,
    KILL after the grace period, exit 70, and the launcher's tail (continuity check, timing) still runs."""
    root, models, env, util = fake_gpu_root(tmp_path)
    job = f"wdh{os.getpid()}"
    r = start_job(root, models, env, "hang_ignore_term", job, ["--watchdog-s", "2"])    # grace = min(60, W) = 2 s
    out, err = r.communicate(timeout=90)
    jd = job_dir_of(root, job)
    assert r.returncode == L.WATCHDOG_EXIT == 70, out + err
    assert "RP_WATCHDOG_KILL" in out and "-- continuity check rc=" in out and "-- timing report rc=" in out
    assert "rl/SHA256SUMS.rl ok n=18" in out                               # the listing check leaves a line (INT-V3); PREREG v1.2: 18 files
    wd = json.load(open(os.path.join(jd, "watchdog.json")))
    assert wd["fired"] and wd["window_s"] == 2.0 and wd["idle_s"] >= 2.0 and wd["kill_sent"] is True   # TERM was ignored
    assert os.path.exists(os.path.join(jd, "continuity_check.json")) and os.path.exists(os.path.join(jd, "timing.json"))
    pid, pgid = (int(x) for x in open(os.path.join(jd, "pgid.txt")).read().split())
    assert pid == pgid                                                     # the trainer leads its own process group
    assert wait_gone(pid) and wait_gone(int(open(os.path.join(jd, "child.pid")).read()))   # the "actor" died with it
    log = open(os.path.join(jd, "watchdog.log")).read()
    assert "RP_WATCHDOG armed" in log and "fired" in log
    assert "critic/score" not in out + err                                 # train.log content is never echoed
    assert not os.path.exists(f"/tmp/rp_{job}")                            # node scratch removed by the EXIT trap


def test_launcher_watchdog_term_is_enough_for_a_trainer_that_handles_it(tmp_path):
    """TA-9: the first step of the kill sequence. A hung trainer that still handles SIGTERM is ended by TERM alone,
    inside the grace period, with its whole process group; KILL is not sent."""
    root, models, env, util = fake_gpu_root(tmp_path)
    job = f"wdt{os.getpid()}"
    r = start_job(root, models, env, "term", job, ["--watchdog-s", "3"], label="wdt")      # grace = 3 s
    out, err = r.communicate(timeout=90)
    jd = job_dir_of(root, job, "wdt")
    assert r.returncode == 70 and "RP_WATCHDOG_KILL" in out and "SIGTERM received" not in out, out + err
    assert os.path.exists(os.path.join(jd, "got_term"))                    # the trainer's own handler ran
    wd = json.load(open(os.path.join(jd, "watchdog.json")))
    assert wd["fired"] and wd["kill_sent"] is False and wd["grace_s"] == 3.0
    assert wd["ended_t_unix"] - wd["t_unix"] < 3.0                         # ended by TERM, before the grace period was over
    assert wait_gone(int(open(os.path.join(jd, "child.pid")).read()))      # TERM went to the group, not to the leader only
    assert "KILL sent = False" in open(os.path.join(jd, "watchdog.log")).read()


def test_launcher_exit_code_after_watchdog_then_sigterm_and_leftover_actor(tmp_path):
    """TA-9: a SIGTERM that arrives after the watchdog fired does not turn exit 70 into 143 (the marker decides);
    an actor left behind by a trainer that ended by itself is killed by the launcher."""
    import time
    root, models, env, util = fake_gpu_root(tmp_path)
    job = f"wds{os.getpid()}"
    r = start_job(root, models, env, "hang_ignore_term", job, ["--watchdog-s", "3"], {"RP_TERM_WAIT_S": "1"}, label="wds")
    jd = job_dir_of(root, job, "wds")
    t0 = time.time()
    while time.time() - t0 < 60 and not os.path.exists(os.path.join(jd, "watchdog.json")):
        time.sleep(0.05)
    assert os.path.exists(os.path.join(jd, "watchdog.json")) and r.poll() is None      # fired; the grace period runs
    r.terminate()
    out, err = r.communicate(timeout=60)
    assert r.returncode == 70 and "RP_WATCHDOG_KILL" in out and "SIGTERM received" in out and "RP_SIGTERM:" not in out, out + err
    assert "-- continuity check rc=" in out and "-- timing report rc=" in out
    assert wait_gone(int(open(os.path.join(jd, "child.pid")).read()))
    job = f"wdl{os.getpid()}"
    r = start_job(root, models, env, "clean_leak", job, ["--watchdog-s", "30"], label="wdl")
    out, err = r.communicate(timeout=60)
    jd = job_dir_of(root, job, "wdl")
    assert r.returncode == 0 and "trainer end rc=0" in out, out + err
    assert wait_gone(int(open(os.path.join(jd, "child.pid")).read()))      # nothing of the trainer outlives the job body
    src = open(os.path.join(RL, "launch_rl.sh")).read()
    assert "${RP_TERM_WAIT_S:-10}" in src and "RP_TERM_WAIT_S:-20" not in src       # F-7: KillWait is 30 s on a scancel


def run_watchdog_on_group(tmp_path, ignore_term, window=100.0, grace=30.0):
    """rp_runlib.watchdog_main in this process, on a real process group (leader + grandchild), with an injected
    clock: every sleep(x) advances it by x, appends an idle row to the GPU trace and waits 50 ms of real time."""
    import threading
    import time
    import types
    ign = "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_term else ""
    code = ("import os, signal, subprocess, sys, time\nos.setpgid(0, 0)\n" + ign +
            "c = subprocess.Popen([sys.executable, '-c', 'import time; print(1, flush=True); time.sleep(300)'], stdout=subprocess.PIPE)\n"
            "c.stdout.readline()\nprint(c.pid, flush=True)\ntime.sleep(300)\n")
    leader = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, universal_newlines=True)
    grand = int(leader.stdout.readline())
    threading.Thread(target=leader.wait, daemon=True).start()              # reap it at once, as the launcher's `wait` does
    cont, trace, mark = (str(tmp_path / x) for x in ("continuity.jsonl", "gpu_trace.csv", "watchdog.json"))
    write_records(cont, [{"kind": "job_start", "slurm_job": "5"}])
    open(trace, "w").write("timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n")
    t = [1000.0]

    def sleep(x):
        t[0] += x
        with open(trace, "a") as f:
            f.write("2026/11/29 10:00:00.000, 0, 0, 100, 1000\n")
        time.sleep(0.05)

    a = types.SimpleNamespace(window_s=window, grace_s=grace, poll_s=10.0, pgid=leader.pid, continuity=cont, gpu_trace=trace,
                              job_id="5", marker=mark)
    try:
        rc = L.watchdog_main(a, clock=lambda: t[0], sleep=sleep)
        gone = wait_gone(leader.pid) and wait_gone(grand)
    finally:
        for pid in (leader.pid, grand):
            try:
                os.kill(pid, 9)
            except OSError:
                pass
    return rc, json.load(open(mark)), gone


def test_watchdog_kill_sequence_term_grace_kill_on_the_process_group(tmp_path):
    """TA-9: each layer of the kill sequence on its own. (a) TERM goes to the whole group and is enough when it is
    obeyed; (b) a group that ignores TERM gets the full grace period, then KILL, and no member survives."""
    rc, info, gone = run_watchdog_on_group(tmp_path / "a", ignore_term=False) if os.makedirs(tmp_path / "a") is None else None
    assert rc == L.WATCHDOG_EXIT and info["fired"] and info["idle_s"] >= 100.0 and gone
    assert info["kill_sent"] is False and info["ended_t_unix"] - info["t_unix"] < 30.0       # TERM alone, to leader AND grandchild
    os.makedirs(tmp_path / "b")
    rc, info, gone = run_watchdog_on_group(tmp_path / "b", ignore_term=True)
    assert rc == L.WATCHDOG_EXIT and info["kill_sent"] is True and gone    # the grandchild ignored TERM as well: KILL reached it
    assert info["ended_t_unix"] - info["t_unix"] >= 30.0                   # not before the grace period was over


def test_launcher_watchdog_leaves_working_and_unstarted_jobs_alone(tmp_path):
    root, models, env, util = fake_gpu_root(tmp_path)
    # (a) GPUs idle but the continuity record keeps growing: not a hang
    job = f"wdb{os.getpid()}"
    r = start_job(root, models, env, "busy", job, ["--watchdog-s", "2"], {"FAKE_BUSY_S": "5"})
    out, err = r.communicate(timeout=90)
    assert r.returncode == 0 and "RP_WATCHDOG_KILL" not in out, out + err
    assert not os.path.exists(os.path.join(job_dir_of(root, job), "watchdog.json"))
    # (b) no new record but a GPU is busy: not a hang (ended by SIGTERM from outside after 5 s)
    open(util, "w").write("55")
    job = f"wdg{os.getpid()}"
    r = start_job(root, models, env, "hang", job, ["--watchdog-s", "2"], label="wdg")
    import time
    time.sleep(8)
    assert r.poll() is None, r.communicate()                               # still running: the watchdog did not fire
    r.terminate()
    out, err = r.communicate(timeout=60)
    assert r.returncode == 143 and "RP_SIGTERM" in out and "RP_WATCHDOG_KILL" not in out, out + err
    assert not os.path.exists(os.path.join(job_dir_of(root, job, "wdg"), "watchdog.json"))
    # (c) a trainer that dies before job_start: its own exit code, the watchdog was never armed
    open(util, "w").write("0")
    job = f"wdc{os.getpid()}"
    r = start_job(root, models, env, "crash_before_start", job, ["--watchdog-s", "1"], label="wdc")
    out, err = r.communicate(timeout=60)
    assert r.returncode == 9 and "-- timing report rc=" in out, out + err
    assert "armed" not in open(os.path.join(job_dir_of(root, job, "wdc"), "watchdog.log")).read()
    # (d) a clean end: exit 0, no marker
    job = f"wdk{os.getpid()}"
    r = start_job(root, models, env, "clean", job, ["--watchdog-s", "2"], label="wdk")
    out, err = r.communicate(timeout=60)
    assert r.returncode == 0 and "trainer end rc=0" in out, out + err
    assert L.plan_launch(SMOKE, eng="wd", job_id="1", check_fs=False, job_name="", watchdog_s=2)["watchdog"]["grace_s"] == 2.0


def test_launcher_forwards_sigterm_to_the_trainer(tmp_path):
    """Slurm signals the batch shell (the wrapper execs the launcher): the trap forwards SIGTERM to the trainer's
    own handler; a trainer that ignores it is killed with its process group after RP_TERM_WAIT_S; the tail runs."""
    import time
    root, models, env, util = fake_gpu_root(tmp_path)
    open(util, "w").write("40")
    for mode, tag in (("term", "t"), ("term_ignore", "i")):
        job = f"wd{tag}{os.getpid()}"
        r = start_job(root, models, env, mode, job, ["--watchdog-s", "30"], label="wd" + tag)
        jd = job_dir_of(root, job, "wd" + tag)
        t0 = time.time()
        while time.time() - t0 < 30 and not os.path.exists(os.path.join(jd, "child.pid")):
            time.sleep(0.1)
        time.sleep(0.5)
        r.terminate()
        out, err = r.communicate(timeout=60)
        assert r.returncode == 143 and "SIGTERM received" in out and "-- timing report rc=" in out, out + err
        assert os.path.exists(os.path.join(jd, "got_term")) == (mode == "term")
        assert ("KILL to process group" in out) == (mode == "term_ignore")
        assert wait_gone(int(open(os.path.join(jd, "pgid.txt")).read().split()[0]))
        assert wait_gone(int(open(os.path.join(jd, "child.pid")).read()))
    src = open(os.path.join(RL, "launch_rl.sh")).read()
    assert "export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1" in src and "os.setpgid(0, 0)" in src
    wrap = open(os.path.join(HERE, "..", "cluster", "sbatch", "rp_g0_rl.sbatch")).read()
    assert 'exec bash "$RP/rl/launch_rl.sh" "$@"' in wrap and "#SBATCH --signal=B:TERM@180" in wrap
    assert "#SBATCH --nodes=1" in wrap and "export PYTHONDONTWRITEBYTECODE=1" in wrap
    for v in ("NCCL_SOCKET_IFNAME", "NCCL_IB_DISABLE=1", "NCCL_DEBUG=WARN", "TORCH_NCCL_BLOCKING_WAIT=1",
              "TORCH_NCCL_ASYNC_ERROR_HANDLING=1"):
        assert v in wrap


def test_plan_records_what_the_job_loads_and_the_listing_line(tmp_path):
    """F7 / INT-V1 / INT-V3: the plan's recipe hashes include the files the job really loads (the _rt agent loop),
    the plan carries the sha256 of the rl/ code and of the listing, and the launcher prints `ok n=18`
    (PREREG v1.2: 18 files, with rp_stage_env.sh and rp_env.lock)."""
    p = L.plan_launch(B1E21, job_id="1", check_fs=False, job_name="")
    assert set(p["recipe_sha256"]) == set(L.PLAN_RECIPE_FILES) and len(L.PLAN_RECIPE_FILES) == 11
    assert set(L.PLAN_RECIPE_FILES) == {      # the nine frozen recipe files and the two the job really loads (F7)
        "rp_grpo_gsm8k.yaml", "rp_agent_loops.yaml", "rp_agent_loop.py", "rp_ckpt.py", "rp_seed.py", "rp_stop.py",
        "rp_reward_gsm8k.py", "lr_table.csv", "gpu_memory_plan.csv", "rp_agent_loop_rt.py", "rp_agent_loops_rt.yaml"}
    # the frozen recipe files sit in s0/rl_recipe on the Mac and next to rp_runlib.py (rl/) on the cluster
    rdir = os.path.join(HERE, "..", "s0", "rl_recipe")
    for n in ("rp_grpo_gsm8k.yaml", "rp_agent_loop.py", "rp_ckpt.py", "rp_seed.py", "rp_reward_gsm8k.py", "lr_table.csv"):
        src = os.path.join(rdir, n) if os.path.isdir(rdir) else L.find_recipe_file(n)
        assert p["recipe_sha256"][n] == L.sha256_file(src), n
    assert p["recipe_sha256"]["rp_agent_loop_rt.py"] == L.sha256_file(os.path.join(RL, "rp_agent_loop_rt.py"))
    assert p["recipe_sha256"]["rp_agent_loops_rt.yaml"] == L.sha256_file(os.path.join(RL, "config", "rp_agent_loops_rt.yaml"))
    assert p["code_sha256"] == {n: L.sha256_file(os.path.join(RL, n)) for n in ("rp_runlib.py", "rp_trainer.py")}
    assert json.loads(p["env"]["RP_CODE_SHA256"]) == p["code_sha256"] and "export RP_CODE_SHA256=" in L.plan_to_shell(p)
    assert p["env"]["PYTHONDONTWRITEBYTECODE"] == "1" and p["planned_t_unix"] > 0
    assert p["rl_listing_sha256"] == L.sha256_file(os.path.join(RL, L.SUMS_NAME))
    # a process that imported other files than the launcher verified is refused
    assert L.code_sha_problems(p["code_sha256"], p["env"]["RP_CODE_SHA256"]) == []
    bad = L.code_sha_problems(dict(p["code_sha256"], **{"rp_runlib.py": "0" * 64}), p["env"]["RP_CODE_SHA256"])
    assert len(bad) == 1 and bad[0].startswith("rp_runlib.py: imported 000")
    assert L.code_sha_problems({}, "") == [] and len(L.code_sha_problems({}, p["env"]["RP_CODE_SHA256"])) == 2
    assert L.imported_code_sha256([L])["rp_runlib.py"] == p["code_sha256"]["rp_runlib.py"]
    root, models = fake_root(tmp_path)
    py = [sys.executable, "-I", os.path.join(root, "rl", "rp_runlib.py"), "sums", os.path.join(root, "rl", L.SUMS_NAME), "--brief"]
    r = subprocess.run(py, stdout=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok n=18"              # PREREG v1.2: + rp_stage_env.sh, rp_env.lock
    r = launcher(root, ["--base", B1E21, "--model-root", models, "--dry-run"])
    assert r.returncode == 0 and "rl/SHA256SUMS.rl ok n=18" in r.stdout and '"rl_listing_sha256"' in r.stdout      # PREREG v1.2: 18 files
    assert "RP_CODE_SHA256=" in r.stdout and "-- watchdog:   window 1200.0 s, grace 60.0 s, exit code 70" in r.stdout
    with open(os.path.join(root, "rl", "rp_preflight.py"), "ab") as f:
        f.write(b"\n")
    r = subprocess.run(py, stdout=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 8 and r.stdout.strip() == "BAD n=18 differ=rp_preflight.py"      # PREREG v1.2: 18 files


def test_hip_workaround_unit(monkeypatch):
    """D11 (INT-V4), without verl: HIP_VISIBLE_DEVICES is dropped right before verl's consistency check on a CUDA
    build of torch, left alone on a ROCm build; CUDA_VISIBLE_DEVICES is never touched."""
    seen = []

    def verl_check(self):                      # verl 0.9.1 Worker._setup_env_cuda_visible_devices, the part that failed
        hip, cuda = os.environ.get("HIP_VISIBLE_DEVICES"), os.environ.get("CUDA_VISIBLE_DEVICES")
        seen.append((hip, cuda))
        if hip is not None and cuda is not None:
            assert hip == cuda, f"inconsistant values found: {hip} and {cuda}"
        return "done"

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")      # what importing vllm.platforms.rocm left in a Ray worker
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")       # what Ray gave the second actor
    with pytest.raises(AssertionError, match="inconsistant"):
        verl_check(None)                                   # job 600063
    wrapped = L.hip_dropping_setup(verl_check, lambda: True)
    assert wrapped._rp_wrapped is True and wrapped(None) == "done"
    assert seen[-1] == (None, "1") and "HIP_VISIBLE_DEVICES" not in os.environ and os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")      # a ROCm build: the variable is meaningful, not dropped
    with pytest.raises(AssertionError):
        L.hip_dropping_setup(verl_check, lambda: False)(None)
    assert os.environ["HIP_VISIBLE_DEVICES"] == "0,1"
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")        # one GPU: both "0", nothing to fix, still dropped on CUDA
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert L.hip_dropping_setup(verl_check, lambda: True)(None) == "done" and seen[-1] == (None, "0")


def test_init_process_group_device_id_wrapper(monkeypatch):
    """F8: verl 0.9.1 calls init_process_group without device_id; the wrapper adds it for NCCL groups only."""
    calls = []

    def orig(*args, **kwargs):
        calls.append((args, dict(kwargs)))

    monkeypatch.delenv("RP_PG_DEVICE_ID", raising=False)
    monkeypatch.setitem(L.PG_STATE, "calls", 0)
    monkeypatch.setitem(L.PG_STATE, "device_id_added", 0)
    w = L.device_id_init_process_group(orig, lambda: "cuda:0")
    assert w._rp_wrapped is True
    w(backend="cpu:gloo,cuda:nccl", rank=1, world_size=4, timeout=None, init_method=None)      # verl's call
    assert calls[-1][1]["device_id"] == "cuda:0" and calls[-1][1]["rank"] == 1
    w(backend="cpu:gloo", rank=0, world_size=2)                                               # checkpoint engine
    assert "device_id" not in calls[-1][1]
    w("nccl", rank=0, world_size=1, device_id="cuda:3")                                       # already given
    assert calls[-1][1]["device_id"] == "cuda:3" and calls[-1][0] == ("nccl",)
    w()                                                                                       # default backend
    assert calls[-1][1] == {"device_id": "cuda:0"}
    assert L.PG_STATE["calls"] == 4 and L.PG_STATE["device_id_added"] == 2
    monkeypatch.setenv("RP_PG_DEVICE_ID", "0")                                                # switched off
    w(backend="cpu:gloo,cuda:nccl", rank=0, world_size=4)
    assert "device_id" not in calls[-1][1]
    monkeypatch.delenv("RP_PG_DEVICE_ID")
    L.device_id_init_process_group(orig, lambda: None)(backend="nccl")                        # no CUDA device (CPU node)
    assert "device_id" not in calls[-1][1]


def test_authoritative_rollout_dump_of_a_redone_step(tmp_path):
    """F10: a step redone after a preemption has one dump per job; the copy of the LAST step record counts."""
    run_dir = str(tmp_path / "run")
    recs = [{"kind": "step", "step": s, "slurm_job": "11"} for s in (1, 2, 3, 4)]
    recs += [{"kind": "light", "step": 2}, {"kind": "job_start", "slurm_job": "12", "resume_step": 2}]
    recs += [{"kind": "step", "step": s, "slurm_job": "12"} for s in (3, 4, 5)]
    for job, steps in (("11", (1, 2, 3, 4)), ("12", (3, 4))):
        os.makedirs(os.path.join(run_dir, "jobs", job, "rollouts"))
        for s in steps:
            open(os.path.join(run_dir, "jobs", job, "rollouts", f"{s}.jsonl"), "w").close()
    r = L.authoritative_rollouts(recs, run_dir)
    assert r["counted"]["2"].endswith("/jobs/11/rollouts/2.jsonl") and r["counted"]["3"].endswith("/jobs/12/rollouts/3.jsonl")
    assert r["superseded"] == {"3": [os.path.join(run_dir, "jobs", "11", "rollouts", "3.jsonl")],
                               "4": [os.path.join(run_dir, "jobs", "11", "rollouts", "4.jsonl")]}
    assert "last step record" in r["rule"]
    # F-9: step 5 is the last step job 12 recorded and job 12 wrote no job_end: it was killed between the step's
    # record / save and verl's dump (or is still running). Nothing will ever write that dump: listed apart, not an error
    assert r["lost_at_job_end"] == [5] and r["missing"] == []
    cont = str(tmp_path / "continuity.jsonl")
    write_records(cont, recs)
    cli = [sys.executable, "-I", os.path.join(RL, "rp_runlib.py"), "rollouts", cont, "--run-dir", run_dir]
    out = subprocess.run(cli, stdout=subprocess.PIPE, universal_newlines=True)
    assert out.returncode == 0 and json.loads(out.stdout)["lost_at_job_end"] == [5]
    # a dump absent although its job went on to later steps, or ended cleanly, is an error (exit 3)
    more = recs + [{"kind": "job_start", "slurm_job": "13", "resume_step": 5}] + [{"kind": "step", "step": s, "slurm_job": "13"} for s in (6, 7)]
    os.makedirs(os.path.join(run_dir, "jobs", "13", "rollouts"))
    r = L.authoritative_rollouts(more, run_dir)
    assert r["missing"] == [6] and r["lost_at_job_end"] == [5, 7]
    r = L.authoritative_rollouts(more + [{"kind": "job_end", "slurm_job": "13", "last_step": 7}], run_dir)
    assert r["missing"] == [6, 7] and r["lost_at_job_end"] == [5]
    write_records(cont, more)
    assert subprocess.run(cli, stdout=subprocess.DEVNULL).returncode == 3
    assert "lost_at_job_end" in L.__doc__ and "AFTER the step record and the save" in L.__doc__
    doc = L.__doc__
    # package Q item 7: the directory of a dump is the job LABEL (the job id, with _r<k> for a scheduler restart)
    assert "jobs/<job label>/rollouts/<step>.jsonl" in doc and "NOT deleted after a full save" in doc
    assert "never be tailed" in doc


def sim_timing(job, step, light=None, t=None, **phases):
    base = dict(gen=10.0, old_log_prob=6.0, ref=6.0, update_actor=14.0, update_weights=1.0, reward=0.5, adv=0.1)
    base.update(phases)
    return {"kind": "timing", "step": step, "slurm_job": job, "timing_s": base, "light_save_s": light, "t_unix": t}


def test_g0_projection_from_timing_only():
    """E12 inside a job / PREREG 6: per-phase times -> per-run and G0 GPU-hours, with the review's scaling model."""
    recs = [{"kind": "job_start", "slurm_job": "9", "t_unix": 1000.0},
            {"kind": "step0", "slurm_job": "9", "seconds": 40.0, "t_unix": 1001.0}]
    for s in range(1, 12):                                   # step s recorded at 1100 + 40 s: 40 s per step
        recs.append({"kind": "step", "step": s, "slurm_job": "9", "t_unix": 1100.0 + 40.0 * s, "mean_reward": 0.5})
        recs.append(sim_timing("9", s, t=1100.0 + 40.0 * s + 2))
    # another job: ignored. (review_Q F3: a LATER job of the run -- an earlier one with a step record would be the
    # run's first job and give the one-off cost)
    recs.append({"kind": "step", "step": 1, "slurm_job": "8", "t_unix": 5000.0})
    p = L.g0_projection(recs, "9", gpus=4, hidden_size=2560, launch_t_unix=400.0)
    assert p["ok"] and p["measured"]["steps"] == list(range(1, 11)) and p["measured"]["step_wall_s_mean"] == 40.0
    assert p["measured"]["phase_s_mean"]["update_actor"] == 14.0 and p["measured"]["per_phase_records"] is True
    assert p["measured"]["gpu_seconds_per_step"] == 160.0 and not p["extrapolated"] and p["not_measured"] == []
    big, small = p["per_size"]["3.4B"], p["per_size"]["1.4B"]
    assert big["step_gpu_s"] == 160.0 and big["trainer_gpu_s"] == 104.0 and big["gen_gpu_s"] == 40.0 and big["other_gpu_s"] == 16.0
    # start-up: launch 400 -> first step record 1140, minus step 1's own phases (37.6 s) = 702.4 s wall x 4 GPUs
    assert big["startup_gpu_h"] == round(702.4 * 4 / 3600, 2)
    # saves: 3 full saves of 2 x 40 s, light saves floor(60 x 40 / 900) = 2 of 1.5 x 40 s, x 4 GPUs
    assert big["saves_gpu_h"] == round((3 * 80 + 2 * 60) * 4 / 3600, 2)
    assert big["evals_gpu_h"] == 1.44 and big["steps_gpu_h"] == round(60 * 160 / 3600, 2)
    want_big = (60 * 160 + 702.4 * 4 + 360 * 4) / 3600 + 4 * 0.36 + 0.10
    assert abs(big["run_gpu_h"] - want_big) < 0.006
    # 1.4B from the 3.4B measurement: trainer by the FLOP ratio 4.64 / 12.10, generation and the rest by parameters
    assert small["gpus"] == 2 and abs(small["trainer_gpu_s"] - 104.0 * 4.64 / 12.10) < 0.06
    assert abs(small["gen_gpu_s"] - 40.0 * 1.385 / 3.383) < 0.06
    g = p["g0"]
    assert g["runs"] == {"3.4B": 8, "1.4B": 2}
    assert abs(g["rl_gpu_h_all_runs"] - (8 * big["run_gpu_h"] + 2 * small["run_gpu_h"])) < 0.06
    assert abs(g["rl_gpu_h_budget_rule"] - (7 * big["run_gpu_h"] + 2 * small["run_gpu_h"])) < 0.06     # one 3.4B run less
    assert g["total_gpu_h_all_runs"] == round(g["rl_gpu_h_all_runs"] + 6.0, 1) and "smoke" in g["excludes"]
    assert "never a 1e21 run" in g["budget_rule"] and "flop_T / flop_M" in p["formula"]
    assert "mean_reward" not in json.dumps(p) and p["blind"].startswith("timing")
    # a measured light save replaces the estimate and is taken out of the step time
    recs2 = [dict(r, light_save_s=30.0) if r["kind"] == "timing" and r["step"] == 5 else r for r in recs]
    q = L.g0_projection(recs2, "9", 4, 2560, launch_t_unix=400.0)
    assert q["measured"]["light_save_s"] == [30.0] and q["measured"]["gpu_seconds_per_step"] == round((40 - 30 / 9) * 4, 1)
    assert q["per_size"]["3.4B"]["saves_gpu_h"] == round((3 * 80 + 2 * 30) * 4 / 3600, 2)
    # what is not measured is said, never guessed; assumptions can be overridden but not invented
    r = L.g0_projection([x for x in recs if x["kind"] != "step0"], "9", 4, 2560)
    assert r["ok"] and len(r["not_measured"]) == 2 and r["per_size"]["3.4B"]["saves_gpu_h"] is None
    r = L.g0_projection([x for x in recs if x["kind"] != "timing"], "9", 4, 2560, launch_t_unix=400.0)
    assert r["per_size"]["3.4B"]["trainer_gpu_s"] == 160.0 and any("per-phase" in m for m in r["not_measured"])
    assert L.g0_projection(recs, "9", 4, 2560, assumptions={"eval_gpu_h_3.4B": 0.5})["per_size"]["3.4B"]["evals_gpu_h"] == 2.0
    with pytest.raises(ValueError, match="unknown assumptions"):
        L.g0_projection(recs, "9", 4, 2560, assumptions={"typo": 1})
    assert not L.g0_projection(recs, "9", 4, 1024)["ok"] and not L.g0_projection(recs[:4], "9", 4, 2560)["ok"]
    smoke = L.g0_projection(recs, "9", 1, 896, launch_t_unix=400.0)        # an engineering job: extrapolated, flagged
    assert smoke["extrapolated"] and smoke["per_size"]["3.4B"]["trainer_gpu_s"] == round(26.0 * 12.10, 1)


# ---- rp_trainer on a machine without verl: stub modules stand in for verl / ray / hydra / omegaconf / torch ----
class AttrDict(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    __setattr__ = dict.__setitem__


def attrify(x):
    if isinstance(x, dict):
        return AttrDict({k: attrify(v) for k, v in x.items()})
    if isinstance(x, list):
        return [attrify(v) for v in x]
    return x


class StubOmegaConf:
    @staticmethod
    def select(cfg, key, default=None):
        cur = cfg
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    @staticmethod
    def to_container(node, resolve=True):
        return json.loads(json.dumps(node))

    @staticmethod
    def to_yaml(cfg, resolve=True):
        return json.dumps(cfg)

    @staticmethod
    def resolve(cfg):
        return None


def stub_trainer_module(monkeypatch, saved, order):
    """Import rl/rp_trainer.py against stubs. The stub PPOTrainerSync does what verl's does at the points the
    subclass hooks (the same substitutions as install_fakes on the node)."""
    import types
    mods = {}

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        mods[name] = m
        return m

    class Worker:
        def _setup_env_cuda_visible_devices(self):
            hip, cuda = os.environ.get("HIP_VISIBLE_DEVICES"), os.environ.get("CUDA_VISIBLE_DEVICES")
            if hip is not None and cuda is not None:
                assert hip == cuda, f"inconsistant values found: {hip} and {cuda}"
                os.environ.pop("HIP_VISIBLE_DEVICES", None)

    class CheckpointCallback:
        def __init__(self, config=None):
            self.config = config

    class PPOTrainerSync:
        def __init__(self, config):
            from rp_ckpt import RPCheckpointCallback
            self.config, self.total_training_steps, self.global_steps, self.timing_raw = config, 100, 0, {}
            self.checkpoint_callback = RPCheckpointCallback(config=config)
            self.actor_rollout_wg = FakeWG(float(config.rp.lr), config.actor_rollout_ref.actor.checkpoint.save_contents)
            self.role_worker_mapping = {}

        def _init_resource_pool_mgr(self):
            pass

        def _load_checkpoint(self):
            ck = self.config.trainer.default_local_dir
            n = L.read_tracker(ck) if os.path.isdir(ck) else None
            self.global_steps = n if n is not None and os.path.isdir(L.step_dir(ck, n)) else 0
            self.actor_rollout_wg.updates = self.cursor = self.global_steps

        def _save_checkpoint(self):
            ck, n = self.config.trainer.default_local_dir, int(self.global_steps)
            make_save(ck, n, full=True, pinned=False, weights="hf_model" in self.actor_rollout_wg.contents)
            saved.append((n, list(self.actor_rollout_wg.contents)))
            self.checkpoint_callback.on_save(trainer=self, global_step=n, checkpoint_dir=L.step_dir(ck, n), async_save=False)

        def _next_train_batch(self, num_prompts=None):
            idx = order[self.cursor * 64:(self.cursor + 1) * 64]
            self.cursor += 1
            return {"index": idx}

        def step(self, metrics, timing_raw):
            self._next_train_batch()
            self.actor_rollout_wg.updates += 1
            metrics["actor/lr"] = L.lr_after(self.actor_rollout_wg.lr, self.global_steps)
            metrics["critic/score/mean"] = 0.123                         # must never reach a timing record
            timing_raw.update({"gen": 10.0, "reward": 0.5, "old_log_prob": 6.0, "ref": 6.0, "adv": 0.1,
                               "update_actor": 14.0, "dump_rollout_generations": 0.2})
            return FakeBatch()

        def on_step_begin(self):
            pass

        def on_step_end(self):
            self.timing_raw["update_weights"] = 1.0

        def _shutdown_dump_executor(self):
            pass

        def fit(self, agent_loop_manager):
            pass

    pg_calls = []
    dist = mod("torch.distributed", init_process_group=lambda *a, **k: pg_calls.append((a, k)))
    mod("torch", distributed=dist, version=types.SimpleNamespace(hip=None),
        cuda=types.SimpleNamespace(is_available=lambda: False, current_device=lambda: 0), device=lambda *a: a)
    mod("hydra", main=lambda **kw: (lambda f: f))
    mod("ray", remote=lambda *a, **kw: (a[0] if a and callable(a[0]) else (lambda c: c)))
    mod("omegaconf", OmegaConf=StubOmegaConf, open_dict=None)
    for name in ("verl", "verl.single_controller", "verl.single_controller.base", "verl.trainer", "verl.trainer.ppo",
                 "verl.trainer.ppo.v1", "verl.utils", "verl.workers"):
        mod(name)
    mod("verl.single_controller.base.decorator", Dispatch=types.SimpleNamespace(ONE_TO_ALL=1),
        register=lambda **kw: (lambda f: f))
    mod("verl.single_controller.base.worker", Worker=Worker)
    mod("verl.trainer.main_ppo", run_ppo=lambda *a, **k: None)
    mod("verl.trainer.ppo.utils", need_critic=lambda c: False, need_reference_policy=lambda c: True)
    mod("verl.trainer.ppo.v1.trainer_sync", PPOTrainerSync=PPOTrainerSync)
    mod("verl.trainer.ppo.checkpoint_callback", CheckpointCallback=CheckpointCallback)
    mod("verl.utils.config", validate_config=lambda **k: None)
    mod("verl.utils.device", auto_set_device=lambda c: None)
    mod("verl.workers.engine_workers", ActorRolloutRefWorker=type("ActorRolloutRefWorker", (), {}))
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, m)
    for name in ("rp_trainer", "rp_ckpt"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    T = importlib.import_module("rp_trainer")
    monkeypatch.setattr(T.RPTrainerSync, "_rp_step_stats", lambda self, batch: L.reward_stats(
        batch.keys, [1.0 if (i * 7 + self.global_steps) % 16 == 0 else 0.0 for i in range(1024)]))
    monkeypatch.setattr(H, "compare_safetensors_dirs", lambda a, b: {"identical": True, "a": a, "b": b})
    return T, Worker, dist, pg_calls


def composed_from_frozen_yaml(root=None):
    """The composition of the frozen recipe that S0 stored (a registered run of the 0.447B base), with the one
    key the launcher always adds (D1) and, optionally, the paths moved under a temporary root."""
    import yaml
    with open(os.path.join(RECIPE_LOCAL, "cluster_results", "rp_grpo_gsm8k.composed_r2.yaml")) as f:
        cfg = attrify(yaml.safe_load(f))
    cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu = 32
    if root is not None:
        run = cfg.rp.run
        cfg.rp.root, cfg.rp.out = root, os.path.join(root, "runs", "rl", run)
        cfg.rp.base_path = os.path.join(root, "models", cfg.rp.base)
        cfg.trainer.default_local_dir = os.path.join(cfg.rp.out, "checkpoints")
    return cfg


@pytest.mark.skipif(HAVE_VERL, reason="stub test for machines without verl (the node runs the real-verl tests)")
def test_rp_trainer_against_stub_verl(tmp_path, monkeypatch):
    """Package O's additions to rl/rp_trainer.py, exercised without verl: the two worker patches installed at
    import, the imported-code hashes (INT-V1), the no_sync invariant (F4), per-step timing records and the
    g0_projection.json after the tenth step of a job (E12)."""
    pytest.importorskip("yaml")
    order, saved, clock = data_order(0), [], Clock()
    monkeypatch.setitem(L.PG_STATE, "calls", 0)
    monkeypatch.setitem(L.PG_STATE, "device_id_added", 0)
    T, Worker, dist, pg_calls = stub_trainer_module(monkeypatch, saved, order)
    # (1) patches installed by the import, once
    assert getattr(Worker._setup_env_cuda_visible_devices, "_rp_wrapped", False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    Worker()._setup_env_cuda_visible_devices()                           # job 600063's assert does not fire
    assert "HIP_VISIBLE_DEVICES" not in os.environ and os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert getattr(dist.init_process_group, "_rp_wrapped", False)
    before = Worker._setup_env_cuda_visible_devices
    T._patch_worker_visible_devices()
    T._patch_init_process_group()
    assert Worker._setup_env_cuda_visible_devices is before              # idempotent
    dist.init_process_group(backend="cpu:gloo,cuda:nccl", rank=0, world_size=1)
    assert "device_id" not in pg_calls[-1][1] and L.PG_STATE["calls"] == 1    # no CUDA device on this machine: untouched
    # (2) the hashes of what was imported
    assert T.RP_IMPORTED_CODE == {n: L.sha256_file(os.path.join(RL, n)) for n in ("rp_runlib.py", "rp_trainer.py")}
    # (3) invariants on the composition of the frozen yaml
    cfg = composed_from_frozen_yaml()
    T.check_recipe_invariants(cfg, T.rt_knobs(cfg))
    assert cfg.actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation is False
    cfg.actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation = True
    with pytest.raises(ValueError, match="use_no_sync_for_gradient_accumulation must be false"):
        T.check_recipe_invariants(cfg, T.rt_knobs(cfg))
    del cfg.actor_rollout_ref.actor.fsdp_config["use_no_sync_for_gradient_accumulation"]   # verl would default to TRUE
    with pytest.raises(ValueError, match="use_no_sync_for_gradient_accumulation must be false, got None"):
        T.check_recipe_invariants(cfg, T.rt_knobs(cfg))
    # (4) a job: timing records, projection after step 10, code hashes in job_start
    root = str(tmp_path / "RP")
    cfg = composed_from_frozen_yaml(root)
    job_dir = os.path.join(cfg.rp.out, "jobs", "77")
    os.makedirs(job_dir)
    os.makedirs(cfg.rp.base_path)
    json.dump({"hidden_size": 2560}, open(os.path.join(cfg.rp.base_path, "config.json"), "w"))
    os.makedirs(os.path.join(root, "models_bf16", cfg.rp.base))
    open(os.path.join(root, "models_bf16", cfg.rp.base, "CONVERT.json"), "w").write("{}")
    json.dump({"planned_t_unix": 1.0}, open(os.path.join(job_dir, "launch_plan.json"), "w"))
    cfg["rp_rt"] = AttrDict(job_id="77", job_dir=job_dir, registered=True, stop_after_step=20)
    monkeypatch.setenv("RP_CODE_SHA256", json.dumps(T.RP_IMPORTED_CODE))
    t = T.RPTrainerSync(cfg)
    t.actor_rollout_wg.rp_state_probe = lambda wg=t.actor_rollout_wg: [{
        "rank": 0, "lr": L.lr_applied(wg.lr, wg.updates + 1), "sched_updates": wg.updates, "master_dtype": "torch.float32",
        "optimizer": "AdamW", "code_sha256": dict(T.RP_IMPORTED_CODE), "pg": {"calls": 1, "device_id_added": 1}}]
    t.rp_policy = L.LightSavePolicy(900.0, clock)
    t._load_checkpoint()
    t.global_steps += 1
    while t.global_steps <= 12:
        t.timing_raw = {}
        t.on_step_begin()
        clock.t += 80.0
        t.step({}, t.timing_raw)
        t.on_step_end()
        t.global_steps += 1
    recs, _ = L.read_records(os.path.join(cfg.rp.out, "continuity.jsonl"))
    js = [r for r in recs if r["kind"] == "job_start"][0]
    assert js["code_sha256"]["task_runner"] == T.RP_IMPORTED_CODE == js["code_sha256"]["workers"][0]
    assert json.loads(js["code_sha256"]["expected"]) == T.RP_IMPORTED_CODE and js["n_workers"] == 1
    assert js["pg"] == [{"calls": 1, "device_id_added": 1}]
    tim = [r for r in recs if r["kind"] == "timing"]
    assert [r["step"] for r in tim] == list(range(1, 13)) and all(r["slurm_job"] == "77" for r in tim)
    assert set(tim[0]["timing_s"]) == {"gen", "reward", "old_log_prob", "ref", "adv", "update_actor", "update_weights"}
    assert set(tim[0]["timing_s"]) <= set(L.TIMING_KEYS) and tim[0]["step_wall_s"] is not None
    assert [r["step"] for r in tim if r["light_save_s"] is not None] == [12]          # 12 x 80 s >= 900 s
    assert saved[-1] == (12, ["model", "optimizer", "extra"])
    assert "critic" not in json.dumps(tim) and "0.123" not in json.dumps(tim)
    proj = json.load(open(os.path.join(job_dir, "g0_projection.json")))               # written after step 10
    assert proj["ok"] and proj["measured"]["steps"] == list(range(1, 11)) and proj["hidden_size"] == 2560
    assert proj["measured"]["phase_s_mean"]["update_actor"] == 14.0 and proj["gpus"] == int(cfg.rp.gpus)
    assert proj["measured"]["startup_wall_s"] is not None and proj["per_size"]["3.4B"]["run_gpu_h"] > 0
    assert L.verify_continuity(recs, lr=float(cfg.rp.lr), rl_seed=0, run=cfg.rp.run)["ok"]   # timing records are inert
    assert L.retry_gate(recs, 1, "the test job stopped after step 12 without a job_end", now=1e12)["ok"]
    # (5) a worker that imported another file than the launcher verified: the job refuses before job_start
    root2 = str(tmp_path / "RP2")
    cfg2 = composed_from_frozen_yaml(root2)
    os.makedirs(os.path.join(root2, "models_bf16", cfg2.rp.base))
    open(os.path.join(root2, "models_bf16", cfg2.rp.base, "CONVERT.json"), "w").write("{}")
    cfg2["rp_rt"] = AttrDict(job_id="78", job_dir=None, registered=True)
    t2 = T.RPTrainerSync(cfg2)
    t2.actor_rollout_wg.rp_state_probe = lambda: [{"rank": 0, "lr": 0.0, "sched_updates": 0, "master_dtype": "torch.float32",
                                                   "optimizer": "AdamW", "code_sha256": dict(T.RP_IMPORTED_CODE, **{"rp_runlib.py": "f" * 64})}]
    with pytest.raises(RuntimeError, match="rl/ code changed between the launcher's check and the import"):
        t2._load_checkpoint()
    assert not os.path.exists(os.path.join(cfg2.rp.out, "continuity.jsonl"))
    # (6) the task runner itself imported another file than the launcher verified (every worker is fine): refused too
    root3 = str(tmp_path / "RP3")
    cfg3 = composed_from_frozen_yaml(root3)
    os.makedirs(os.path.join(root3, "models_bf16", cfg3.rp.base))
    open(os.path.join(root3, "models_bf16", cfg3.rp.base, "CONVERT.json"), "w").write("{}")
    cfg3["rp_rt"] = AttrDict(job_id="79", job_dir=None, registered=True)
    t3 = T.RPTrainerSync(cfg3)
    verified = dict(T.RP_IMPORTED_CODE, **{"rp_trainer.py": "e" * 64})     # what the launcher verified
    t3.actor_rollout_wg.rp_state_probe = lambda: [{"rank": 0, "lr": 0.0, "sched_updates": 0, "master_dtype": "torch.float32",
                                                   "optimizer": "AdamW", "code_sha256": dict(verified)}]   # the worker agrees with it
    monkeypatch.setenv("RP_CODE_SHA256", json.dumps(verified))
    assert L.code_sha_problems(verified) == [] and len(L.code_sha_problems(T.RP_IMPORTED_CODE)) == 1
    with pytest.raises(RuntimeError, match="rl/ code changed between the launcher's check and the import"):
        t3._load_checkpoint()
    assert not os.path.exists(os.path.join(cfg3.rp.out, "continuity.jsonl"))


# ---- evaluation pipeline of registered runs (D-O4): CPU stage -> GPU stage (R2 wrapper) -> marker stage ----
def fake_convert(cmd, cwd=None):
    """Stands in for src/rp_f32_to_bf16.py: writes a bf16 directory with a CONVERT.json."""
    dst = cmd[cmd.index("--dst") + 1]
    os.makedirs(dst)
    json.dump({"dtype": "bfloat16"}, open(os.path.join(dst, "config.json"), "w"))
    open(os.path.join(dst, "model.safetensors"), "wb").write(b"w")
    json.dump({"src": cmd[cmd.index("--src") + 1], "sha256": {"model.safetensors": "00"}}, open(os.path.join(dst, "CONVERT.json"), "w"))
    return 0


def test_eval_cpu_stage_converts_compares_and_records(tmp_path):
    root = str(tmp_path)
    run = L.run_name(B1E21, "x1", 0)
    with pytest.raises(RuntimeError, match="not evaluable"):               # no READY: afterany released us too early
        H.cpu_stage(root, run, 20, "600001", call=fake_convert)
    ready_save(root, run, 20)
    ready_save(root, run, 0)
    calls = []
    rec = H.cpu_stage(root, run, 20, "600001", call=lambda c, cwd=None: calls.append(c) or fake_convert(c))
    done = H.convert_done_path(root, run, 20)
    assert done == f"{root}/runs/rl/{run}/evals/step_020.convert.done.json" and json.load(open(done)) == rec
    assert rec["convert_json_sha256"] == L.sha256_file(os.path.join(H.bf16_dir(root, run, 20), "CONVERT.json"))
    assert rec["converted_by_this_job"] and rec["step0_tensor_identity"] is None and rec["job_id"] == "job600001"
    assert calls[0][1:3] == ["-I", f"{root}/src/rp_f32_to_bf16.py"] and len(calls) == 1
    again = H.cpu_stage(root, run, 20, "600002", call=lambda c, cwd=None: 1 / 0)          # idempotent: no second conversion
    assert not again["converted_by_this_job"] and again["convert_json_sha256"] == rec["convert_json_sha256"]
    # step 0: the tensor comparison with models_bf16/<base> is part of the CPU stage and must say identical
    seen = []
    r0 = H.cpu_stage(root, run, 0, "600003", call=fake_convert,
                     compare=lambda a, b: seen.append((a, b)) or {"identical": True, "common": 113, "max_abs_diff": 0.0})
    assert seen == [(f"{root}/models_bf16/{B1E21}", H.bf16_dir(root, run, 0))]
    assert r0["step0_tensor_identity"]["identical"] and r0["step0_tensor_identity"]["tensors"] == 113
    assert os.path.exists(os.path.join(H.bf16_dir(root, run, 0), "STEP0_IDENTITY.json"))
    shutil.rmtree(H.bf16_dir(root, run, 0))
    os.remove(H.convert_done_path(root, run, 0))
    with pytest.raises(RuntimeError, match="differs from the bf16 conversion of the base"):
        H.cpu_stage(root, run, 0, "600004", call=fake_convert, compare=lambda a, b: {"identical": False})
    assert not os.path.exists(H.convert_done_path(root, run, 0))           # no record without the identity
    ready_save(root, run, 60)                                              # the converter failed although it left a CONVERT.json
    with pytest.raises(RuntimeError, match="bf16 conversion failed rc=3"):
        H.cpu_stage(root, run, 60, "600006", call=lambda c, cwd=None: fake_convert(c) or 3)
    assert not os.path.exists(H.convert_done_path(root, run, 60))
    os.makedirs(H.bf16_dir(root, run, 40))                                 # an interrupted conversion is not reused
    ready_save(root, run, 40)
    with pytest.raises(RuntimeError, match="interrupted conversion"):
        H.cpu_stage(root, run, 40, "600005", call=fake_convert)


def test_eval_gpu_stage_is_the_r2_wrapper_in_eval_mode(tmp_path):
    root = str(tmp_path)
    r0, r1 = L.run_name(B1E21, "x1", 0), L.run_name(B1E21, "x1", 1)
    g = H.gpu_stage(root, r0, 20, "bi", other_runs=[r0, r1], gpu_name="NVIDIA H200", code_sums_sha256="ab" * 32)
    assert g["job_name"] == f"rp_g0_eval__{r0}__step20" and g["gpus"] == 2 and g["wrapper"].endswith("/cluster/sbatch/rp_g0_readout.sbatch")
    assert g["env"] == {"RP_MODE": "eval", "RP_MODEL": f"{root}/runs/rl/{r0}/bf16/step_020", "RP_OUT_ROOT": f"{root}/runs",
                        "RP_RUN": r0, "RP_STEP": "20", "RP_SETS": "sym_instances:sym_originals", "RP_OTHER_RUNS": r1,
                        "RP_ENGINE_MODE": "bi", "RP_SHARD_TOKEN_BUDGET": "3000000", "RP_ROOT": root,
                        "RP_GPU_NAME": "NVIDIA H200", "RP_CODE_SUMS_SHA256": "ab" * 32}
    assert "RP_ENGINEERING" not in g["env"] and "RP_EXTRA" not in g["env"]        # registered: no engineering switch
    assert g["needs"] == H.convert_done_path(root, r0, 20) and g["sampler_seed"] == L.rp_seed.eval_seed(r0, 20)
    with pytest.raises(ValueError, match="engineering-only"):
        H.gpu_stage(root, r0, 20, "bi", other_runs=[r1], extra="--limit-units 4")
    with pytest.raises(ValueError):
        H.gpu_stage(root, r0, 20, "fast", other_runs=[r1])
    # the sampler seed of a stream must differ from the step-0 seed of every other run of the base (their base
    # samples are shared in step 0); a clash is refused, not sampled
    real_seed = L.rp_seed.eval_seed
    L.rp_seed.eval_seed = lambda run, step: 4242 if (run, step) in ((r0, 20), (r1, 0)) else real_seed(run, step)
    try:
        with pytest.raises(RuntimeError, match="sampler seed of .* step 20 equals that of"):
            H.gpu_stage(root, r0, 20, "bi", other_runs=[r0, r1])
        assert H.gpu_stage(root, r0, 40, "bi", other_runs=[r0, r1])["sampler_seed"] == real_seed(r0, 40)
    finally:
        L.rp_seed.eval_seed = real_seed
    # the wrapper's own job-name and stream convention (read from the R2 file, not edited)
    wrap = open(os.path.join(HERE, "..", "cluster", "sbatch", "rp_g0_readout.sbatch")).read()
    assert 'STREAM="${RP_RUN}__step${RP_STEP}"' in wrap and '"rp_g0_${TAG}__${STREAM}"' in wrap
    assert H.eval_job_name(r0, 0, "cpu") == f"rp_g0_evalcpu__{r0}__step0" != g["job_name"]
    assert H.eval_job_name(r0, 0, "mark") == f"rp_g0_evalmark__{r0}__step0"
    cmd = H.wrapper_readout_cmd(root, g["env"]["RP_MODEL"], r0, 20, g["sets"], "600009", f"{root}/runs", "bi", 3000000, [r1])
    assert cmd[3:] == ["--model", g["env"]["RP_MODEL"], "--prompts-dir", f"{root}/data/prompts", "--out-root", f"{root}/runs",
                       "--mode", "eval", "--run", r0, "--step", "20", "--sets", "sym_instances,sym_originals",
                       "--job-id", "job600009", "--engine-mode", "bi", "--shard-token-budget", "3000000", "--other-runs", r1]
    eng = L.eng_run_name("o4g", SMOKE)
    ge = H.gpu_stage(root, eng, 0, "bi", extra="--limit-units 64")
    assert ge["env"]["RP_ENGINEERING"] == "1" and ge["env"]["RP_OUT_ROOT"] == f"{root}/runs/eng" and ge["job_name"].startswith("rp_eng_O_eval__")
    # the CPU wrapper and the launcher never hold a GPU for conversion; syntax of the new wrappers
    for f in ("rp_eval_cpu.sbatch", "rp_g0_rl.sbatch"):
        p = os.path.join(HERE, "..", "cluster", "sbatch", f)
        assert subprocess.run(["bash", "-n", p]).returncode == 0
    cpu = open(os.path.join(HERE, "..", "cluster", "sbatch", "rp_eval_cpu.sbatch")).read()
    assert 'CUDA_VISIBLE_DEVICES=""' in cpu and "PYTHONDONTWRITEBYTECODE=1" in cpu and "--gres" not in cpu
    assert "44910ebf1055de33ef88a53d90ca65cc8f83d1ca535d7b2a6d66f0e9dcd7179c" in cpu


def decision(job, result="pass", n=2, distinct=True, mode="bi", canary_only=False):
    return {"kind": "decision", "job": job, "result": result, "n_engines": n, "distinct_gpus": distinct, "mode": mode,
            "canary_only": canary_only, "reference": "established", "hashes": ["h", "h"], "rid": f"r-{job}"}


def test_eval_marker_stage_needs_no_shard_left_and_canary_decisions(tmp_path):
    root = str(tmp_path)
    r0, r1 = L.run_name(B1E21, "x1", 0), L.run_name(B1E21, "x1", 1)
    todo = {"sym_instances": 1, "sym_originals": 0}

    def plan_only(cmd, cwd):
        assert cmd[-1] == "--plan-only" and cmd[cmd.index("--engine-mode") + 1] == "bi" and "--other-runs" in cmd
        assert cmd[cmd.index("--shard-token-budget") + 1] == "3000000" and "--engineering" not in cmd
        out = "\n".join(json.dumps({"set": s, "todo": n, "units": 1, "n_samples": 8, "shards": 3, "plan_id": "p",
                                    "dir": H.stream_dir(root, r0, 20, s)}) for s, n in todo.items())
        return __import__("types").SimpleNamespace(returncode=0, stdout="log line\n" + out + "\n")

    kw = dict(engine_mode="bi", other_runs=[r0, r1], run_cmd=plan_only)
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 5 and "CPU stage has not run" in res["problem"]
    ready_save(root, r0, 20)
    H.cpu_stage(root, r0, 20, "600010", call=fake_convert)
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 3 and res["todo"] == todo and not os.path.exists(H.done_marker(root, r0, 20))      # a shard is left
    todo["sym_instances"] = 0
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 6 and "no job directory" in res["details"][0]
    for s in todo:                                                         # two GPU jobs wrote the stream (one retry)
        for j in ("job600011", "job600012"):
            os.makedirs(os.path.join(H.stream_dir(root, r0, 20, s), j))
            open(os.path.join(H.stream_dir(root, r0, 20, s), j, "shard_0000.done"), "w").write("{}")
    reg = os.path.join(root, "runs", "canary")
    os.makedirs(reg)
    with open(os.path.join(reg, "fp1.jsonl"), "w") as f:
        f.write(json.dumps(decision("job600011")) + "\n" + json.dumps({"kind": "engine", "job": "job600011"}) + "\n")
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 6 and res["details"] == ["job600012: no canary decision record"]
    with open(os.path.join(reg, "fp1.jsonl"), "a") as f:
        f.write(json.dumps(decision("job600012", n=1, distinct=False)) + "\n")
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 6 and "2 engines" in res["details"][0]                    # a registered stream needs the paired check
    with open(os.path.join(reg, "fp1.jsonl"), "w") as f:
        f.write(json.dumps(decision("job600011")) + "\n" + json.dumps(decision("job600012")) + "\n"
                + json.dumps(decision("job600099", result="fail")) + "\n")                # another stream's job: ignored
    rc, m = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 0 and json.load(open(H.done_marker(root, r0, 20))) == m
    assert m["todo"] == {"sym_instances": 0, "sym_originals": 0} and m["writer_jobs"] == ["job600011", "job600012"]
    assert [d["job"] for d in m["canary_decisions"]] == ["job600011", "job600012"] and m["engine_mode"] == "bi"
    assert m["convert"]["convert_json_sha256"] == L.sha256_file(os.path.join(H.bf16_dir(root, r0, 20), "CONVERT.json"))
    assert m["sampler_seed"] == L.rp_seed.eval_seed(r0, 20) and m["shard_token_budget"] == 3000000
    # a conversion that changed after the CPU stage is refused; so is a normal-mode decision under --engine-mode bi
    with open(os.path.join(H.bf16_dir(root, r0, 20), "CONVERT.json"), "a") as f:
        f.write(" ")
    assert H.mark_stage(root, r0, 20, "600021", **kw)[0] == 5
    # rm-step0 still keys on the hook marker: the marker stays the authority
    assert H.done_marker(root, r0, 20).endswith("/evals/step_020.done.json")


def mark_fixture(tmp_path, run, step, decisions, writers=("job600011",), rows_rc=0, drop_set=None):
    """A stream that is completely written (no shard left) by `writers`, the CPU stage done, the canary registry
    holding `decisions`. Returns (root, kwargs for mark_stage)."""
    root = str(tmp_path)
    sets = H.sets_for_step(step)

    def plan_only(cmd, cwd):
        out = "\n".join(json.dumps({"set": s, "todo": 0, "units": 1, "n_samples": 8, "shards": 3, "plan_id": "p",
                                    "dir": H.stream_dir(root, run, step, s)}) for s in sets if s != drop_set)
        return __import__("types").SimpleNamespace(returncode=rows_rc, stdout=out + "\n")

    if not os.path.exists(H.convert_done_path(root, run, step)):
        ready_save(root, run, step)
        H.cpu_stage(root, run, step, "600010", call=fake_convert,
                    compare=lambda a, b: {"identical": True, "common": 113, "max_abs_diff": 0.0})
    for s in sets:
        for j in writers:
            os.makedirs(os.path.join(H.stream_dir(root, run, step, s), j), exist_ok=True)
            open(os.path.join(H.stream_dir(root, run, step, s), j, "shard_0000.done"), "w").write("{}")
    reg = os.path.join(H.runs_root(root, run), "canary")
    os.makedirs(reg, exist_ok=True)
    with open(os.path.join(reg, "fp1.jsonl"), "w") as f:
        f.write("".join(json.dumps(d) + "\n" for d in decisions))
    return root, dict(engine_mode="bi", other_runs=[], run_cmd=plan_only)


def test_eval_marker_is_not_written_unless_every_guarantee_holds(tmp_path):
    """TA-5: the marker evals/step_SSS.done.json says "this save is evaluated". One case per guarantee; in each the
    writing job's stream is complete, and the marker must not appear."""
    r0 = L.run_name(B1E21, "x1", 0)
    w = "job600011"
    cases = [      # (name, decisions of the registry, expected exit code, piece of the diagnosis)
        ("the writing job's decision is not pass", [decision(w, result="fail")], 6, "not pass"),
        ("one of the writing job's decisions is not pass", [decision(w), decision(w, result="fail")], 6, "not pass"),
        ("decision in another engine mode", [decision(w, mode="normal")], 6, "another engine mode"),
        ("only a canary-only decision", [decision(w, canary_only=True)], 6, "no canary decision record"),
        ("one engine only", [decision(w, n=1)], 6, "2 engines"),
        ("two engines on one GPU", [decision(w, distinct=False)], 6, "2 engines"),
        ("the decision of another job", [decision("job600099")], 6, "no canary decision record"),
    ]
    for i, (name, decs, want, piece) in enumerate(cases):
        root, kw = mark_fixture(tmp_path / f"c{i}", r0, 20, decs)
        rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
        assert rc == want and piece in json.dumps(res), (name, rc, res)
        assert not os.path.exists(H.done_marker(root, r0, 20)), name
    # the same fixture with a passing 2-engine bi decision IS marked (the cases above fail for their reason only);
    # a canary-only decision next to it changes nothing
    root, kw = mark_fixture(tmp_path / "ok", r0, 20, [decision(w), decision(w, canary_only=True, result="fail")])
    rc, m = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 0 and os.path.exists(H.done_marker(root, r0, 20)) and len(m["canary_decisions"]) == 2
    # the engine mode asked for must be the one of the decisions. Normal mode (the D-R5 fallback, package P D-P1):
    # canaries are record-only, so the decision says "record_only", never "pass"; the counts go into the marker
    nd = dict(decision(w, mode="normal", result="record_only"),
              pairwise=[{"a": "e0", "b": "e1", "identical": 116, "n_requests": 128, "agree": True}])
    root, kw = mark_fixture(tmp_path / "nm", r0, 20, [nd])
    rc, m = H.mark_stage(root, r0, 20, "600020", **dict(kw, engine_mode="normal"))
    assert rc == 0 and m["canary_counts"]["pre_pairwise_identical"] == [[116, 128]] and "record-only" in m["canary_gate"]
    assert "weaker than bi" in m["canary_gate"]
    root, kw = mark_fixture(tmp_path / "nm2", r0, 20, [decision(w, mode="normal")])           # "pass" in normal mode: old rule
    rc, res = H.mark_stage(root, r0, 20, "600020", **dict(kw, engine_mode="normal"))
    assert rc == 6 and "not record_only" in json.dumps(res) and not os.path.exists(H.done_marker(root, r0, 20))
    root, kw = mark_fixture(tmp_path / "nm3", r0, 20, [decision(w, result="record_only")])    # never accepted for bi
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 6 and "not pass" in json.dumps(res) and not os.path.exists(H.done_marker(root, r0, 20))
    root, kw = mark_fixture(tmp_path / "nm4", r0, 20, [decision(w, mode="normal", result="fail")])   # a refusal stays one
    assert H.mark_stage(root, r0, 20, "600020", **dict(kw, engine_mode="normal"))[0] == 6
    root, kw = mark_fixture(tmp_path / "bi2", r0, 20, [decision(w)])
    rc, m = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 0 and m["canary_counts"] is None and m["canary_gate"].startswith("exact identity")
    # plan-only: its exit code and one row per set
    root, kw = mark_fixture(tmp_path / "rc", r0, 20, [decision(w)], rows_rc=1)
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 3 and res["plan_only_rc"] == 1 and not os.path.exists(H.done_marker(root, r0, 20))
    root, kw = mark_fixture(tmp_path / "set", r0, 20, [decision(w)], drop_set="sym_originals")
    rc, res = H.mark_stage(root, r0, 20, "600020", **kw)
    assert rc == 3 and sorted(res["todo"]) == ["sym_instances"] and not os.path.exists(H.done_marker(root, r0, 20))
    # step 0: the CPU stage's record must carry the tensor identity with the base
    root, kw = mark_fixture(tmp_path / "s0", r0, 0, [decision(w)])
    cdone = H.convert_done_path(root, r0, 0)
    good = json.load(open(cdone))
    assert good["step0_tensor_identity"]["identical"] is True
    for bad in (None, {"identical": False}, {}):
        json.dump(dict(good, step0_tensor_identity=bad), open(cdone, "w"))
        rc, res = H.mark_stage(root, r0, 0, "600020", **kw)
        assert rc == 5 and "step-0 tensor identity" in res["problem"] and not os.path.exists(H.done_marker(root, r0, 0)), bad
    json.dump(good, open(cdone, "w"))
    rc, m = H.mark_stage(root, r0, 0, "600020", **kw)
    assert rc == 0 and m["convert"]["step0_tensor_identity"]["identical"] is True
    # engineering streams: a missing decision is tolerated (noted in the marker), a failing one is not
    eng = L.eng_run_name("o4m", SMOKE)
    root, kw = mark_fixture(tmp_path / "e1", eng, 20, [])
    rc, m = H.mark_stage(root, eng, 20, "600020", **kw)
    assert rc == 0 and m["engineering_only"] and m["canary_notes"] == [f"{w}: no canary decision record"]
    root, kw = mark_fixture(tmp_path / "e2", eng, 20, [decision(w, result="fail", n=1)])
    rc, res = H.mark_stage(root, eng, 20, "600020", **kw)
    assert rc == 6 and not os.path.exists(H.done_marker(root, eng, 20))
    root, kw = mark_fixture(tmp_path / "e3", eng, 20, [decision(w, n=1, distinct=False)])       # one engine is enough there
    assert H.mark_stage(root, eng, 20, "600020", **kw)[0] == 0


def write_shard_mode(job_dir, samples, mode):
    write_shard(job_dir, samples)
    json.dump({"engine_mode": mode}, open(os.path.join(job_dir, "shard_0000.done"), "w"))


def test_step0_identity_is_exact_in_bi_mode_and_a_count_in_normal_mode(tmp_path):
    """E9 through the R2 wrapper: bi = exact identity of the 1,024 samples; normal (D-R5 fallback) = a count."""
    root = "/R"
    run = L.run_name(B1E21, "x1", 1)
    st = H.identity_stage(root, run, "bi", gpu_name="NVIDIA H200")
    assert st["criterion"] == "exact" and H.identity_criterion("normal") == "count_reported_no_threshold"
    e = st["env"]
    assert e["RP_MODE"] == "eval" and e["RP_ENGINEERING"] == "1" and e["RP_EXTRA"] == "--limit-units 128"
    assert e["RP_MODEL"] == f"/R/models_bf16/{B1E21}" and e["RP_OUT_ROOT"] == "/R/runs/eng/step0_identity"
    assert e["RP_RUN"] == run and e["RP_STEP"] == "0" and e["RP_SETS"] == "sym_instances" and e["RP_ENGINE_MODE"] == "bi"
    assert st["job_name"] == f"rp_g0_identity__{run}" and st["gpus"] == 1       # O_patches/0001, applied in package P
    assert st["check_stream_dir"] == f"/R/runs/eng/step0_identity/eval/{run}/step_000/sym_instances"
    assert st["run_stream_dir"] == f"/R/runs/eval/{run}/step_000/sym_instances" and st["out"].endswith("/evals/step0_sample_identity.json")
    rng = random.Random(1)
    samples = [[rng.randrange(128000) for _ in range(rng.randrange(1, 30))] for _ in range(1024)]
    changed = [list(s) for s in samples]
    for i in (5, 700):
        changed[i][0] ^= 1
    a, b, c, n1, n2 = (str(tmp_path / x) for x in ("a", "b", "c", "n1", "n2"))
    write_shard_mode(os.path.join(a, "job1"), samples, "bi")
    write_shard_mode(os.path.join(b, "job2"), samples, "bi")
    write_shard_mode(os.path.join(c, "job3"), changed, "bi")
    write_shard_mode(os.path.join(n1, "job4"), samples, "normal")
    write_shard_mode(os.path.join(n2, "job5"), changed, "normal")
    rc, r = H.identity_check(a, b, 1024, "bi")
    assert rc == 0 and r["criterion"] == "exact" and r["criterion_met"] is True and r["n_identical"] == 1024
    rc, r = H.identity_check(a, c, 1024, "bi")
    assert rc == 3 and r["criterion_met"] is False and r["n_different"] == 2 and r["first_different"] == [5, 700]
    rc, r = H.identity_check(n1, n2, 1024, "normal")                       # reported, no threshold, no failure
    assert rc == 0 and r["criterion"] == "count_reported_no_threshold" and r["criterion_met"] is None and r["n_identical"] == 1022
    rc, r = H.identity_check(a, n1, 1024, "bi")                            # draws of two modes are not comparable
    assert rc == 5 and "engine modes" in r["problem"]
    assert H.identity_check(a, c, 1024)[0] == 3 and H.identity_check(a, b, 1024)[0] == 0      # week-1 call: unchanged
    out = str(tmp_path / "id.json")
    env = dict(os.environ, PYTHONPATH=RL, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, os.path.join(RL, "rp_eval_hook.py"), "identity", "--a", a, "--b", c,
                        "--engine-mode", "bi", "--out", out], env=env, stdout=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 3 and json.load(open(out))["criterion"] == "exact"
    r = subprocess.run([sys.executable, os.path.join(RL, "rp_eval_hook.py"), "gpu-stage", "--run", run, "--step", "0",
                        "--engine-mode", "bi", "--other-runs", L.run_name(B1E21), "--root", "/R", "--format", "shell"],
                       env=env, stdout=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 0 and "export RP_SETS=sym_instances:sym_originals" in r.stdout and "export RP_ENGINE_MODE=bi" in r.stdout
