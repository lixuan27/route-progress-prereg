"""Mac-only tests of package Q (ops/v11/Q_TODO.md): the last code change before the PREREG v1.1 freeze.

    /usr/bin/python3 -m pytest -q -p no:cacheprovider tests/test_q_package.py; echo rc=$?

Item 1   the gate wave holds the gate run's step-0 evaluation (plan, dependencies, emit gates)
Item 2   no mid-G0 drop: the PREREG 6 rule is applied once, at the gate
Item 3   / 11  the cap is exactly 100 GPU-h for registered work
Item 6   the gate's evaluation cost rule (measured 3.4B term, derived 1.4B term, nothing by hand)
Item 7   a scheduler restart under the same job id is a resume; the projection uses ONE incarnation
Item 8   E9 failure in bi mode: one redraw on another node, then keep, record both counts and flag
Item 10  the E4 rollout-text check reads token ids and response text only
Item 16  every time limit of the plan includes the wrapper's signal lead
Item 17  _retryN names and the launcher's retry gate
Item 18  `rp_g0_monitor.py cont` on a missing file
Standard library + pytest. Nothing here touches the cluster or a GPU. Blind: counts, times, hashes, token ids.
Every test of this file fails on the code as deployed before package Q (rl/rp_runlib.py 5a229667...,
cluster/rp_g0_submit.py 5a54857b..., cluster/rp_g0_monitor.py 91850ef6..., rl/rp_eval_hook.py b7298110...).
"""
import json
import os
import subprocess
import sys
import threading
import time
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LROOT = os.path.abspath(os.path.join(HERE, ".."))
RL = os.path.join(LROOT, "rl")
for d in (HERE, RL, os.path.join(LROOT, "s0", "rl_recipe")):
    if d not in sys.path:
        sys.path.insert(0, d)
import rp_runlib as L          # noqa: E402
import rp_eval_hook as H       # noqa: E402
import test_rl_integration as TR      # noqa: E402  (fixtures only)
import test_o_package as TO           # noqa: E402
import test_p_package as TPK          # noqa: E402

S = TO.S
B1E21, C_SMALL, C_LARGE, SMOKE = TO.B1E21, TO.C_SMALL, TO.C_LARGE, TO.SMOKE
GATE_RUN = f"{B1E21}__lrx1__s0"
FIRST = f"rl__{GATE_RUN}"


# ------------------------------------------------------------------------------------------------
# item 7: incarnations
# ------------------------------------------------------------------------------------------------
def unclean_run(tmp_path, job="77", upto=27):
    """A registered run whose job `job` wrote `upto` steps, a full save at 20 and a light save at 27, and no job_end."""
    root, models = TR.fake_root(tmp_path)
    kw = dict(root=root, model_root=models, cache_candidates=(str(tmp_path),), job_name="rp_g0_rl__" + GATE_RUN)
    p = L.plan_launch(B1E21, job_id=job, restart_count=0, **kw)
    d = p["dirs"]
    os.makedirs(d["job_dir"])
    os.makedirs(d["checkpoints"])
    recs, order = TR.sim_run(p["run"], 0, 1e-6, upto, light_at=(13, upto), job=job)
    TR.write_records(d["continuity"], recs)
    TR.make_save(d["checkpoints"], 20)
    TR.make_save(d["checkpoints"], upto)
    return root, models, kw, p, max(r["t_unix"] for r in recs if "t_unix" in r)


def test_a_scheduler_restart_under_the_same_job_id_is_planned_as_a_resume(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    root, models, kw, p, last = unclean_run(tmp_path)
    assert p["incarnation"] == dict(p["incarnation"], job_id="77", restart_count=0, label="77", scheduler_restart=False)
    assert p["dirs"]["job_dir"].endswith("/jobs/77") and p["env"]["RP_RESTART_COUNT"] == "0"
    # before Q: the same job id again met "job directory already exists" and the retry gate. Now, 5 s after the
    # last record, with the arguments of the submission (no --retry, the same job name): a resume from step 27
    q = L.plan_launch(B1E21, job_id="77", restart_count=1, now=last + 5, **kw)
    assert q["start"]["action"] == "resume" and q["start"]["resume_step"] == 27
    assert q["incarnation"] == dict(q["incarnation"], job_id="77", restart_count=1, label="77_r1", scheduler_restart=True)
    assert q["dirs"]["job_dir"].endswith("/jobs/77_r1") and q["dirs"]["rollouts"].endswith("/jobs/77_r1/rollouts")
    assert q["retry_gate"]["ok"] and q["retry_gate"]["scheduler_restart"] is True and q["retry"] == 0
    assert "+rp_rt.restart_count=1" in q["cmd"] and "+rp_rt.job_id=77" in q["cmd"] and "+rp_rt.resume_step=27" in q["cmd"]
    assert q["env"]["RP_RESTART_COUNT"] == "1" and q["env"]["RP_JOB_ID"] == "77" and "rp_77_r1" in q["local_scratch"]
    assert float(q["env"]["RP_LAUNCH_T_UNIX"]) == q["planned_t_unix"]
    assert q["watchdog"]["start_deadline_s"] == L.WATCHDOG_START_RESUME_S          # a resume reads the save back
    sh = L.plan_to_shell(q)
    assert "RP_RESTART=1\n" in sh and "RP_JOB_LABEL=77_r1\n" in sh
    # the restart count comes from Slurm's own variable when it is not given
    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    assert L.plan_launch(B1E21, job_id="77", now=last + 5, **kw)["incarnation"]["label"] == "77_r2"
    monkeypatch.setenv("SLURM_RESTART_COUNT", "two")
    with pytest.raises(ValueError, match="bad restart count"):
        L.plan_launch(B1E21, job_id="77", now=last + 5, **kw)
    monkeypatch.delenv("SLURM_RESTART_COUNT")
    for bad in ("-1", "1.0", "01"):
        with pytest.raises(ValueError):
            L.restart_count_of(bad)
    assert L.restart_count_of("") == 0 and L.restart_count_of("3") == 3 and L.job_label("5", 0) == "5"
    # ANOTHER job id is a resubmission of ours and still needs the retry rule
    with pytest.raises(RuntimeError, match="--retry"):
        L.plan_launch(B1E21, job_id="78", restart_count=0, now=last + 5000, **kw)
    # a second start of the SAME incarnation is refused: by its directory, and by its job_start record
    os.makedirs(q["dirs"]["job_dir"])
    with pytest.raises(RuntimeError, match=r"already exists \(restart 1 of job 77 was started before\)"):
        L.plan_launch(B1E21, job_id="77", restart_count=1, now=last + 5, **kw)
    os.rmdir(q["dirs"]["job_dir"])
    L.append_record(q["dirs"]["continuity"], {"kind": "job_start", "slurm_job": "77", "restart_count": 1, "resume_step": 27,
                                              "retry": 0, "t_unix": last + 9})
    with pytest.raises(RuntimeError, match="already holds a job_start of job 77 restart 1"):
        L.plan_launch(B1E21, job_id="77", restart_count=1, now=last + 20, **kw)
    assert L.plan_launch(B1E21, job_id="77", restart_count=2, now=last + 20, **kw)["retry_gate"][
        "earlier_incarnations_with_job_start"] == [0, 1]
    # a restart does not get around the other refusals: a stop request on file, a void record
    open(q["stop_request_file"], "w").close()
    with pytest.raises(RuntimeError, match="a stop request is on file"):
        L.plan_launch(B1E21, job_id="77", restart_count=2, now=last + 20, **kw)
    os.remove(q["stop_request_file"])
    order = TR.data_order(0)
    L.append_record(q["dirs"]["continuity"], dict(TR.sim_step(p["run"], 0, 1e-6, 12, order), indices=order[6400:6464]))
    with pytest.raises(RuntimeError, match="fails verification"):
        L.plan_launch(B1E21, job_id="77", restart_count=2, now=last + 20, **kw)


def test_retry_gate_of_a_restart_and_records_carry_the_incarnation(monkeypatch):
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    recs = [{"kind": "job_start", "slurm_job": "9", "retry": 0, "t_unix": 100.0}]
    assert not L.retry_gate(recs, 0, "", now=101.0)["ok"]                          # a resubmission: refused as before
    g = L.retry_gate(recs, 0, "", now=101.0, restart_count=1, job_id="9")
    assert g["ok"] and g["scheduler_restart"] and "not a resubmission" in g["reason"]
    assert L.retry_gate([], 0, "", now=1.0, restart_count=1, job_id="9")["ok"]     # preempted before its first record
    assert L.record_incarnation({"slurm_job": 9}) == ("9", 0)                       # records written before Q
    assert L.record_incarnation({"slurm_job": "9", "restart_count": 2}) == ("9", 2)
    r = L.step_record("run", 0, 1, list(range(64)), 0.0, 1e-7, 0.5, job_id="9", restart_count="3")
    assert r["restart_count"] == 3 and r["slurm_job"] == "9"
    monkeypatch.setenv("SLURM_RESTART_COUNT", "4")
    assert L.step_record("run", 0, 1, list(range(64)), 0.0, 1e-7, 0.5, job_id="9")["restart_count"] == 4


def test_watchdog_arms_on_the_job_start_of_its_own_incarnation(tmp_path):
    cont = str(tmp_path / "continuity.jsonl")
    TR.write_records(cont, [{"kind": "job_start", "slurm_job": "5"}])               # incarnation 0 (a record without a count)
    assert L.has_job_start(cont, "5") and L.has_job_start(cont, "5", 0) and not L.has_job_start(cont, "5", 1)
    TR.write_records(cont, [{"kind": "job_start", "slurm_job": "5", "restart_count": 1}])
    assert L.has_job_start(cont, "5", 1) and not L.has_job_start(cont, "5", 2) and not L.has_job_start(cont, "6", 1)
    # through the main loop: the restarted job's watchdog is NOT armed by the first incarnation's record, so a start
    # that never reaches its own job_start meets the start-up deadline (exit 71), not the idle rule (exit 70)
    leader = subprocess.Popen([sys.executable, "-c", "import os, time\nos.setpgid(0, 0)\nprint(1, flush=True)\ntime.sleep(300)\n"],
                              stdout=subprocess.PIPE, universal_newlines=True)
    leader.stdout.readline()
    threading.Thread(target=leader.wait, daemon=True).start()
    cont2, trace, mark = (str(tmp_path / x) for x in ("c2.jsonl", "gpu_trace.csv", "watchdog.json"))
    TR.write_records(cont2, [{"kind": "job_start", "slurm_job": "5"}])
    open(trace, "w").write("timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n")
    t = [1000.0]

    def sleep(x):
        t[0] += x
        time.sleep(0.005)

    a = types.SimpleNamespace(window_s=50.0, grace_s=1.0, poll_s=10.0, pgid=leader.pid, continuity=cont2, gpu_trace=trace,
                              job_id="5", marker=mark, start_s=200.0, restart_count=1)
    try:
        rc = L.watchdog_main(a, clock=lambda: t[0], sleep=sleep)
    finally:
        try:
            os.kill(leader.pid, 9)
        except OSError:
            pass
    info = json.load(open(mark))
    assert rc == L.WATCHDOG_START_EXIT == 71 and info["kind"] == "startup_deadline" and info["restart_count"] == 1
    assert 200.0 <= info["waited_s"] <= 215.0


def steps_of(job, steps, t0, dt, restart=None, light=None):
    out = []
    for i, s in enumerate(steps):
        r = {"kind": "step", "step": s, "slurm_job": job, "t_unix": t0 + dt * (i + 1)}
        tm = TR.sim_timing(job, s, gen=dt * 0.25, old_log_prob=dt * 0.15, ref=dt * 0.15, update_actor=dt * 0.35,
                           update_weights=1.0, reward=0.5, adv=0.1)
        if restart is not None:
            r["restart_count"] = tm["restart_count"] = restart
        out += [r, tm]
    return out


def requeued_gate_job():
    """review_P PF-3: steps 1..6 at 150 s, a 1,500 s requeue gap, then the restart redoes 5 and goes on at 180 s."""
    recs = [{"kind": "job_start", "slurm_job": "9", "restart_count": 0, "launch_t_unix": 400.0, "t_unix": 900.0},
            {"kind": "step0", "slurm_job": "9", "restart_count": 0, "seconds": 40.0, "t_unix": 950.0}]
    recs += steps_of("9", range(1, 7), 1000.0, 150.0, restart=0)
    recs += [{"kind": "job_start", "slurm_job": "9", "restart_count": 1, "launch_t_unix": 3000.0, "t_unix": 3400.0}]
    recs += steps_of("9", range(5, 17), 3400.0, 180.0, restart=1)
    return recs


def test_projection_uses_ten_consecutive_steps_of_one_incarnation():
    recs = requeued_gate_job()
    p = L.g0_projection(recs, "9", 4, 2560)
    # before Q: ok with steps [1..6, 5, 6, 7, 8] and a step wall that contains the requeue gap
    assert p["ok"] and p["restart_count"] == 1 and p["measured"]["steps"] == list(range(5, 15)) and p["n_steps"] == 10
    assert p["steps_consecutive"] is True and p["measured"]["step_wall_s_mean"] == 180.0
    assert p["incarnations"] == {"0": {"steps": [1, 2, 3, 4, 5, 6], "n_step_records": 6, "consecutive": False},
                                 "1": {"steps": list(range(5, 15)), "n_step_records": 12, "consecutive": True}}
    assert "ONE incarnation" in p["incarnation_rule"] and "20 steps" in p["incarnation_rule"]
    # the one-off cost of a run's first job comes from the FIRST incarnation: its launch time, its first step, the
    # step-0 export it wrote -- not from the restart's launch
    one = p["one_off"]
    assert one == {"job_id": "9", "restart_count": 0, "launch_from": "job_start record", "step0_export_s": 40.0,
                   "startup_wall_s": round(1150.0 - 400.0 - (150.0 * 0.9 + 1.6), 1)}
    assert p["measured"]["startup_wall_s"] == one["startup_wall_s"] and p["measured"]["step0_export_s"] == 40.0
    assert p["not_measured"] == []
    # no incarnation has ten consecutive steps yet: not a gate projection; the gate waits for the latest one
    short = [r for r in recs if not (r.get("restart_count") == 1 and r.get("kind") in ("step", "timing") and r["step"] > 9)]
    q = L.g0_projection(short, "9", 4, 2560)
    assert not q["ok"] and "waits for the latest incarnation's first 10 consecutive steps" in q["reason"]
    assert q["incarnations"]["1"]["n_step_records"] == 5
    # the first incarnation that has them is taken, also when a later one has them too
    both = [{"kind": "job_start", "slurm_job": "9", "restart_count": 0, "launch_t_unix": 400.0, "t_unix": 900.0}]
    both += steps_of("9", range(1, 13), 1000.0, 150.0, restart=0) + steps_of("9", range(11, 23), 9000.0, 300.0, restart=1)
    b = L.g0_projection(both, "9", 4, 2560)
    assert b["restart_count"] == 0 and b["measured"]["steps"] == list(range(1, 11)) and b["measured"]["step_wall_s_mean"] == 150.0
    # a named incarnation is that one and no other (the trainer measures its own)
    own = L.g0_projection(both, "9", 4, 2560, restart_count=1)
    assert own["restart_count"] == 1 and own["measured"]["steps"] == list(range(11, 21))
    assert not L.g0_projection(both, "9", 4, 2560, restart_count=5)["ok"]
    # step records that are not consecutive steps are refused (a mixed or damaged record)
    gap = steps_of("8", [1, 2, 3, 5, 6, 7, 8, 9, 10, 11], 0.0, 100.0)
    g = L.g0_projection(gap, "8", 4, 2560)
    assert not g["ok"] and "not consecutive" in g["reason"]
    # records written before Q (no restart count, no launch time in job_start): unchanged behaviour
    old = TPK.real_projection()
    assert old["ok"] and old["restart_count"] == 0 and old["measured"]["steps"] == list(range(1, 11))
    assert old["one_off"]["launch_from"] == "launch plan (given)" and old["measured"]["startup_wall_s"] is not None
    # the gate run's ten steps come from a LATER job of the run (a resubmission): the first job gives the one-off cost
    later = [r for r in recs if r.get("restart_count") == 0] + steps_of("12", range(7, 19), 20000.0, 170.0)
    # review_Q F3: named as its own one-off job, job 12 has no launch and no step-0 record: not measured, and not the rule's file
    own12 = L.g0_projection(later, "12", 4, 2560, one_off_job_id="12")
    assert own12["not_measured"] and own12["chosen_by_rule"] is False
    lt = L.g0_projection(later, "12", 4, 2560, one_off_job_id="9")
    assert lt["ok"] and lt["not_measured"] == [] and lt["one_off"]["job_id"] == "9" and lt["measured"]["steps"] == list(range(7, 17))
    # ... and without --one-off-job the tool takes the rule's one-off job (the run's first job with a step record) itself
    dflt = L.g0_projection(later, "12", 4, 2560)
    assert dflt["one_off"] == lt["one_off"] and dflt["not_measured"] == [] and dflt["chosen_by_rule"] is True
    assert dflt["rule"] == {"job_id": "12", "restart_count": 0, "one_off_job_id": "9"}
    assert [j["job_id"] for j in dflt["run_jobs"]] == ["9", "12"]
    # review_Q C2 / F4 / PB-4: only the start the rule gives says chosen_by_rule; a named other start, a changed
    # assumption (also one that is no cost term: steps) do not
    assert b["chosen_by_rule"] is True and b["rule"] == {"job_id": "9", "restart_count": 0, "one_off_job_id": "9"}
    assert own["chosen_by_rule"] is False and own["rule"]["restart_count"] == 0
    assert L.g0_projection(both, "9", 4, 2560, restart_count=0)["chosen_by_rule"] is True      # the trainer's own file of that start
    hand = L.g0_projection(both, "9", 4, 2560, assumptions={"steps": 30.0})
    assert hand["chosen_by_rule"] is False and hand["assumptions_changed_by_hand"] == ["steps"]
    assert L.g0_projection(both, "9", 4, 2560, assumptions={"steps": 60.0})["chosen_by_rule"] is True


def test_projection_cli_incarnation_arguments(tmp_path, capsys):
    cont, out = str(tmp_path / "continuity.jsonl"), str(tmp_path / "p.json")
    TR.write_records(cont, requeued_gate_job())
    assert L._main(["projection", cont, "--job-id", "9", "--gpus", "4", "--hidden-size", "2560", "--out", out]) == 0
    assert json.load(open(out))["restart_count"] == 1
    plan0 = str(tmp_path / "plan0.json")
    json.dump({"job_id": "9", "planned_t_unix": 400.0, "incarnation": {"job_id": "9", "restart_count": 0}}, open(plan0, "w"))
    capsys.readouterr()
    assert L._main(["projection", cont, "--job-id", "9", "--gpus", "4", "--hidden-size", "2560", "--plan-json", plan0]) == 4
    assert "is the launch plan of job 9 restart 0, the measured incarnation is job 9 restart 1" in capsys.readouterr().err
    assert L._main(["projection", cont, "--job-id", "9", "--gpus", "4", "--hidden-size", "2560", "--restart-count", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["n_steps"] == 6                      # readable, never a gate projection
    assert L._main(["timing", cont, "--gpus", "4", "--job-id", "9", "--restart-count", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["steps"] == list(range(5, 15))


def test_rollout_dump_of_a_restarted_job_is_looked_up_in_its_own_directory(tmp_path):
    run_dir = str(tmp_path)
    recs = [{"kind": "step", "step": 1, "slurm_job": "9"}, {"kind": "step", "step": 2, "slurm_job": "9"},
            {"kind": "step", "step": 2, "slurm_job": "9", "restart_count": 1}, {"kind": "step", "step": 3, "slurm_job": "9", "restart_count": 1},
            {"kind": "job_end", "slurm_job": "9", "restart_count": 1}]
    for lab, s in (("9", 1), ("9", 2), ("9_r1", 2), ("9_r1", 3)):
        os.makedirs(os.path.join(run_dir, "jobs", lab, "rollouts"), exist_ok=True)
        open(os.path.join(run_dir, "jobs", lab, "rollouts", f"{s}.jsonl"), "w").close()
    rep = L.authoritative_rollouts(recs, run_dir)
    assert rep["counted"] == {"1": os.path.join(run_dir, "jobs", "9", "rollouts", "1.jsonl"),
                              "2": os.path.join(run_dir, "jobs", "9_r1", "rollouts", "2.jsonl"),
                              "3": os.path.join(run_dir, "jobs", "9_r1", "rollouts", "3.jsonl")}
    assert rep["superseded"] == {"2": [os.path.join(run_dir, "jobs", "9", "rollouts", "2.jsonl")]}
    assert rep["missing"] == [] and rep["lost_at_job_end"] == []


Q_FAKE_TRAINER = r'''
import json, os, sys, time
kv = dict(a[1:].split("=", 1) for a in sys.argv if a.startswith("+rp_rt.") or a.startswith("rp.out="))
cont = os.path.join(kv["p.out"], "continuity.jsonl")
os.setpgid(0, 0) if os.getpgid(0) != os.getpid() else None
if os.environ.get("FAKE_MODE") != "no_start":
    with open(cont, "a") as f:
        f.write(json.dumps({"kind": "job_start", "slurm_job": kv["rp_rt.job_id"], "restart_count": int(kv["rp_rt.restart_count"]),
                            "launch_t_unix": float(os.environ["RP_LAUNCH_T_UNIX"]), "resume_step": 0, "retry": 0,
                            "t_unix": time.time()}) + "\n")
time.sleep(300)
'''


def test_launcher_runs_a_restarted_job_instead_of_refusing_it(tmp_path):
    """End to end on the real launch_rl.sh with a fake trainer: SLURM_RESTART_COUNT=1, the directory and the unclean
    job_start of the first incarnation on disk. Before Q: exit 4 (job directory exists / --retry required)."""
    root, models, env, util = TR.fake_gpu_root(tmp_path)
    (tmp_path / "fake_trainer.py").write_text(Q_FAKE_TRAINER)
    job = f"q{os.getpid()}"
    out_dir = L.run_dirs(root, L.eng_run_name("qre", SMOKE), job)["out"]
    os.makedirs(os.path.join(out_dir, "jobs", job))
    TR.write_records(os.path.join(out_dir, "continuity.jsonl"),
                     [{"kind": "job_start", "slurm_job": job, "resume_step": 0, "retry": 0, "t_unix": time.time()}])
    e = {"SLURM_RESTART_COUNT": "1"}
    r = TR.start_job(root, models, env, "hang", job, ["--watchdog-s", "2"], env_extra=e, label="qre")
    out, err = r.communicate(timeout=90)
    jd = os.path.join(out_dir, "jobs", f"{job}_r1")
    assert r.returncode == L.WATCHDOG_EXIT, out + err                               # it ran; the idle rule ended the hang
    assert f"restart_count=1  label={job}_r1" in out and '"scheduler_restart": true' in out
    assert os.path.exists(os.path.join(jd, "launch_plan.json")) and os.path.exists(os.path.join(jd, "timing.json"))
    assert json.load(open(os.path.join(jd, "watchdog.json")))["restart_count"] == 1
    assert "RP_WATCHDOG armed" in open(os.path.join(jd, "watchdog.log")).read()
    assert "SLURM_RESTART_COUNT=1" in out and "RP_RESTART_COUNT=1" in out
    assert not os.path.exists(f"/tmp/rp_{job}_r1")
    # restart 2 never writes its own job_start: the two earlier job_start records do not arm its watchdog
    r = TR.start_job(root, models, env, "no_start", job, ["--watchdog-s", "2", "--startup-deadline-s", "3"],
                     env_extra={"SLURM_RESTART_COUNT": "2"}, label="qre")
    out, err = r.communicate(timeout=90)
    assert r.returncode == L.WATCHDOG_START_EXIT, out + err
    assert "RP_WATCHDOG_KILL: start-up deadline" in out
    # the same incarnation a second time is refused
    r = TR.start_job(root, models, env, "hang", job, ["--watchdog-s", "2"], env_extra=e, label="qre")
    out, err = r.communicate(timeout=60)
    assert r.returncode == 4 and "restart 1 of job" in err


@pytest.mark.skipif(TR.HAVE_VERL, reason="stub test for machines without verl")
def test_trainer_records_the_restart_count_and_measures_its_own_incarnation(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    order, saved, clock = TR.data_order(0), [], TR.Clock()
    T, Worker, dist, pg_calls = TR.stub_trainer_module(monkeypatch, saved, order)
    root = str(tmp_path / "RP")
    cfg = TR.composed_from_frozen_yaml(root)
    job_dir = os.path.join(cfg.rp.out, "jobs", "77_r1")
    os.makedirs(job_dir)
    os.makedirs(cfg.rp.base_path)
    json.dump({"hidden_size": 2560}, open(os.path.join(cfg.rp.base_path, "config.json"), "w"))
    os.makedirs(os.path.join(root, "models_bf16", cfg.rp.base))
    open(os.path.join(root, "models_bf16", cfg.rp.base, "CONVERT.json"), "w").write("{}")
    cfg["rp_rt"] = TR.AttrDict(job_id="77", job_dir=job_dir, registered=True, stop_after_step=20, restart_count=1)
    assert T.rt_knobs(cfg)["restart_count"] == 1
    monkeypatch.setenv("RP_CODE_SHA256", json.dumps(T.RP_IMPORTED_CODE))
    monkeypatch.setenv("RP_LAUNCH_T_UNIX", "12.5")
    t = T.RPTrainerSync(cfg)
    t.actor_rollout_wg.rp_state_probe = lambda wg=t.actor_rollout_wg: [{
        "rank": 0, "lr": L.lr_applied(wg.lr, wg.updates + 1), "sched_updates": wg.updates, "master_dtype": "torch.float32",
        "optimizer": "AdamW", "code_sha256": dict(T.RP_IMPORTED_CODE), "pg": {"calls": 1, "device_id_added": 1}}]
    t.rp_policy = L.LightSavePolicy(900.0, clock)
    t._load_checkpoint()
    t.global_steps += 1
    while t.global_steps <= 11:
        t.timing_raw = {}
        t.on_step_begin()
        clock.t += 80.0
        t.step({}, t.timing_raw)
        t.on_step_end()
        t.global_steps += 1
    recs, _ = L.read_records(os.path.join(cfg.rp.out, "continuity.jsonl"))
    js = [r for r in recs if r["kind"] == "job_start"][0]
    assert js["restart_count"] == 1 and js["scheduler_restart"] is True and js["launch_t_unix"] == 12.5
    mine = [r for r in recs if r["kind"] in ("step", "timing", "step0", "job_start")]
    assert mine and all(r["restart_count"] == 1 and r["slurm_job"] == "77" for r in mine)
    pfile = os.path.join(job_dir, "g0_projection.json")
    proj = json.load(open(pfile))
    assert proj["ok"] and proj["restart_count"] == 1 and proj["measured"]["steps"] == list(range(1, 11))
    assert proj["one_off"]["launch_from"] == "job_start record" and L.verify_continuity(recs, lr=float(cfg.rp.lr), rl_seed=0, run=cfg.rp.run)["ok"]
    assert proj["chosen_by_rule"] is True                              # the only start with step records: the rule's
    # review_Q T-3: with ten consecutive step records of an EARLIER start of the same job id in the record (restart 0,
    # another pace: 300 s per step), the trainer of restart 1 still measures ITS OWN start, not the one the rule picks
    # -- and its file then says that it is not the rule's (the gate takes restart 0's)
    own_pace = proj["measured"]["step_wall_s_mean"]
    earlier = [{"kind": "job_start", "slurm_job": "77", "restart_count": 0, "launch_t_unix": -9000.0, "t_unix": -8990.0}]
    earlier += steps_of("77", range(1, 11), -8000.0, 300.0, restart=0)
    os.remove(os.path.join(cfg.rp.out, "continuity.jsonl"))
    TR.write_records(os.path.join(cfg.rp.out, "continuity.jsonl"), earlier + recs)
    os.remove(pfile)
    t._rp_write_projection()
    again = json.load(open(pfile))
    assert again["ok"] and again["restart_count"] == 1 and again["measured"]["step_wall_s_mean"] == own_pace != 300.0
    assert again["rule"]["restart_count"] == 0 and again["chosen_by_rule"] is False and again["one_off"]["restart_count"] == 0
    cfg["rp_rt"]["restart_count"] = "x"
    with pytest.raises(ValueError, match="bad restart count"):
        T.rt_knobs(cfg)


# ------------------------------------------------------------------------------------------------
# items 1, 6: the gate wave holds the gate run's step-0 evaluation; its sacct GPU-hours are the measured term
# ------------------------------------------------------------------------------------------------
C0, EG, M0 = f"evalcpu__{GATE_RUN}__step0", f"evalgate__{GATE_RUN}", f"evalmark__{GATE_RUN}__step0"
FID = {FIRST: {"job_id": 700200}}


def test_gate_wave_is_the_rl_gate_and_then_its_step0_evaluation(tmp_path):
    plan = S.load_plan(TO.PLAN)
    assert sorted(j["key"] for j in plan["jobs"] if j["wave"] == S.GATE_WAVE) == sorted([FIRST, C0, EG, M0])
    assert plan["gate"]["measured_term"] == "eval_gpu_h_3.4B" and plan["gate"]["derived_terms"] == {"eval_gpu_h_1.4B": "eval_gpu_h_3.4B"}
    # the RL gate job is still submitted alone: the whole wave in one batch is refused
    rc, rep, _ = TO.emit(tmp_path, ["--wave", "1"])
    assert rc == 4 and any("submitted alone" in p for p in rep["problems"])
    # its step-0 evaluation: no projection needed (it is part of the gate), but the gate RL job must be recorded
    keys = ",".join([C0, EG, M0])
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", keys])
    assert rc == 4 and any("gate wave (Q item 1)" in p and "must be recorded" in p for p in rep["problems"])
    rc, rep, out = TO.emit(tmp_path, ["--jobs", keys], ids=FID)
    assert rc == 0 and rep["submittable"] and rep["budget"] is None, rep["problems"]
    cpu, gpu, mark = (l["line"] for l in rep["lines"])
    assert "--dependency" not in cpu and "-p cpu" in cpu and "cpu-stage --run" in cpu and "--signal" not in cpu
    assert f"--job-name=rp_g0_eval__{GATE_RUN}__step0" in gpu and "--gres=gpu:NVIDIAH200:2" in gpu and "--time=01:30:00" in gpu
    assert "RP_MODE=eval" in gpu and "RP_STEP=0" in gpu and "RP_ENGINE_MODE=bi" in gpu and "--signal=B:TERM@180" in gpu
    assert f"--dependency=afterok:<JOBID:{C0}>" in gpu and f"'--dependency=afterany:<JOBID:{EG}>'" in mark
    assert any(c["item"].startswith("gate wave (Q item 1): step-0 export") and c["ok"] for c in rep["checks"])
    # the step-0 export must exist (READY) before the CPU stage is written out; an unreadable cluster refuses too
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", keys], TO.FakeCluster(ready=set()), ids=FID)
    assert rc == 4 and any("step-0 export is not there yet" in p and "global_step_0/READY" in p for p in rep["problems"])
    assert TO.emit(tmp_path, ["--jobs", keys], TO.FakeCluster(ready_rc=1), ids=FID)[0] == 4
    # the gate run's later saves go through its per-run job, which no longer holds step 0
    run_line = [j for j in plan["jobs"] if j["key"] == f"evalrun__{GATE_RUN}"][0]
    assert run_line["env"]["RP_STEPS"] == "20:40:60" and run_line["wave"] == 4 and run_line["exclusive_output"] is None
    # cost model: 1 + 3 evaluations for the gate run, 4 for every other run -- the sum is the projection's own total
    p = TPK.real_projection()
    cost = {j["key"]: S.job_cost(j, plan, p)[0] for j in plan["jobs"]}
    assert cost[EG] == 0.36 and abs(cost[f"evalrun__{GATE_RUN}"] - 3 * 0.36) < 1e-12
    assert abs(sum(cost.values()) - p["g0"]["total_gpu_h_all_runs_exact"]) < 1e-9


def test_gate_terms_come_from_sacct_and_decide_needs_the_gate_projection(tmp_path, capsys):
    ids = str(tmp_path / "ids.json")
    dec = str(tmp_path / "dec.json")
    json.dump(dict(TO.CANARY_IDS, **FID), open(ids, "w"))
    gt = ["gate-terms", "--ids", ids]
    assert S.main(gt, remote=TO.FakeCluster(gate_s=648)) == 3 and "is not recorded" in capsys.readouterr().err
    json.dump(dict(TO.CANARY_IDS, **FID, **TO.GATE_IDS), open(ids, "w"))
    running = {str(TO.GATE_EVAL_JOB): [("rp_g0_eval__x__step0", "RUNNING", 300, 2)]}
    assert S.main(gt, remote=TO.FakeCluster(reg=running)) == 3 and "not COMPLETED" in capsys.readouterr().err
    assert S.main(gt, remote=TO.FakeCluster(reg_rc=1)) == 4
    capsys.readouterr()
    assert S.main(gt, remote=TO.FakeCluster(gate_s=612)) == 0                          # 612 s x 2 GPUs = 0.34 GPU-h
    out = capsys.readouterr().out
    arg = f"eval_gpu_h_3.4B=0.340000:sacct job {TO.GATE_EVAL_JOB} ({EG}; 1 record(s))"
    assert f"--measured '{arg}'" in out and '"not_entered": "the canary-only jobs\' engine start-up' in out
    # a requeued evaluation job: every incarnation counts (sacct -D), the last record must be COMPLETED
    twice = {str(TO.GATE_EVAL_JOB): [("e", "PREEMPTED", 180, 2), ("e", "COMPLETED", 612, 2)]}
    assert S.main(gt, remote=TO.FakeCluster(reg=twice)) == 0 and "eval_gpu_h_3.4B=0.440000:" in capsys.readouterr().out
    # the argument goes into the projection as printed; the 1.4B term follows by the fixed ratio
    cont = str(tmp_path / "continuity.jsonl")
    recs = [{"kind": "job_start", "slurm_job": "700200", "restart_count": 0, "launch_t_unix": 400.0, "t_unix": 900.0},
            {"kind": "step0", "slurm_job": "700200", "seconds": 40.0, "t_unix": 950.0}] + steps_of("700200", range(1, 12), 1000.0, 100.0, restart=0)
    TR.write_records(cont, recs)
    pj = str(tmp_path / "g0_projection.json")
    base = ["projection", cont, "--job-id", "700200", "--gpus", "4", "--hidden-size", "2560", "--out", pj]
    assert L._main(base + ["--measured", arg]) == 0
    proj = json.load(open(pj))
    assert proj["measured_terms"]["eval_gpu_h_3.4B"]["gpu_h"] == 0.34 and proj["assumptions"]["eval_gpu_h_3.4B"] == 0.34
    assert abs(proj["assumptions"]["eval_gpu_h_1.4B"] - 0.34 * 0.22 / 0.36) < 1e-12 and proj["measured_terms"]["eval_gpu_h_1.4B"]["derived"]
    assert L._main(base + ["--measured", "eval_gpu_h_1.4B=0.2:by hand"]) == 4          # nothing by hand
    capsys.readouterr()
    # decide: the projection as the trainer wrote it (no measured term) is NOT the gate projection
    d = ["decide", "--ids", ids, "--decisions", dec, "--cap-gpu-h", "100", "--spent-gpu-h", "8"]
    raw = str(tmp_path / "raw.json")
    assert L._main(["projection", cont, "--job-id", "700200", "--gpus", "4", "--hidden-size", "2560", "--out", raw]) == 0
    capsys.readouterr()
    assert S.main(d + ["--projection", raw], remote=TO.FakeCluster(smoke=8, gate_s=612)) == 3
    assert "not the gate projection" in capsys.readouterr().err and "has no measured eval_gpu_h_3.4B" not in open(raw).read()
    assert not os.path.exists(dec)
    # the entered value must be the job's sacct GPU-hours, and the job must have finished
    assert S.main(d + ["--projection", pj], remote=TO.FakeCluster(smoke=8, gate_s=648)) == 3
    assert "sacct shows 0.36" in capsys.readouterr().err
    assert S.main(d + ["--projection", pj], remote=TO.FakeCluster(smoke=8, reg=running)) == 3
    assert "has not finished" in capsys.readouterr().err and not os.path.exists(dec)
    assert S.main(d + ["--projection", pj], remote=TO.FakeCluster(smoke=8, gate_s=612)) == 0
    b = json.load(open(dec))["budget"]
    assert b["action"] in ("all", "drop") and b["measured_terms"]["eval_gpu_h_3.4B"]["gpu_h"] == 0.34
    # a projection whose steps are not consecutive steps of one incarnation is refused by the rule itself
    bad = dict(proj, measured=dict(proj["measured"], steps=[1, 2, 3, 4, 5, 6, 5, 6, 7, 8]))
    r = S.budget_decision(bad, 100, 8)
    assert r["action"] == "refuse" and "consecutive" in r["reason"]


# ------------------------------------------------------------------------------------------------
# item 2: no mid-G0 drop; items 3, 11: the cap is exactly 100
# ------------------------------------------------------------------------------------------------
def test_the_budget_rule_is_applied_once_at_the_gate(tmp_path, capsys):
    ids, dec, pj = str(tmp_path / "i.json"), str(tmp_path / "d.json"), str(tmp_path / "g0_projection.json")
    json.dump(TO.projection(95.0, 86.0), open(pj, "w"))
    at_gate = dict(TO.CANARY_IDS, **FID, **TO.GATE_IDS)
    json.dump(at_gate, open(ids, "w"))

    def decide(spent, *extra):
        capsys.readouterr()
        rc = S.main(["decide", "--ids", ids, "--decisions", dec, "--projection", pj, "--cap-gpu-h", "100", "--spent-gpu-h", str(spent)]
                    + list(extra), remote=TO.FakeCluster(smoke=spent))
        return rc, capsys.readouterr().err
    assert decide(4)[0] == 0 and json.load(open(dec))["budget"]["action"] == "all"            # 4 + 95 = 99
    # still AT the gate (nothing of waves 2-4 recorded): the decision can be corrected with a reason, as before
    rc, err = decide(8, "--supersede", "the smoke sum was 8, not 4")
    assert rc == 0 and json.load(open(dec))["budget"]["action"] == "drop"
    rc, err = decide(4, "--supersede", "back: the smoke sum is 4 after all")
    assert rc == 0 and json.load(open(dec))["budget"]["action"] == "all"
    # a job of wave 2 is recorded: the gate is over
    json.dump(dict(at_gate, **{f"readout__{B1E21}": {"job_id": 700500}}), open(ids, "w"))
    plan = S.load_plan(TO.PLAN)
    assert S.gate_is_over(plan, json.load(open(ids))) == [f"readout__{B1E21}"] and S.gate_is_over(plan, at_gate) == []
    before = open(dec).read()
    for extra in ((), ("--supersede", "preemption losses: drop pair C's second seed now")):
        rc, err = decide(8, *extra)                                                      # 8 + 95 = 103: "drop" by the rule
        assert rc == 3 and "no mid-G0 change of the budget decision (Q item 2)" in err and "RP_G0_PAUSE" in err, extra
        assert "with or without --supersede" in err and open(dec).read() == before
    # the same action again is not a change (more spent hours, same file): recorded
    assert decide(4.5)[0] == 0 and json.load(open(dec))["budget"]["action"] == "all"
    # over the cap even by the rule: that is a STOP, recorded as before, and it goes to the user
    rc, err = decide(16)
    assert rc == 3 and "RP_G0_STOP" in err and json.load(open(dec))["budget_stop"]["over_cap"] is True
    assert json.load(open(dec))["budget"]["action"] == "all"
    # `account` is what finds an overrun mid-G0: exit 3 = pause (nothing is dropped by the tool)
    capsys.readouterr()
    json.dump({"budget": {"action": "all"}}, open(dec, "w"))
    rc = S.main(["account", "--cap-gpu-h", "100", "--spent-gpu-h", "8", "--projection", pj, "--ids", ids, "--decisions", dec],
                remote=TO.FakeCluster(smoke=8))
    assert rc == 3 and "RP_G0_PAUSE" in capsys.readouterr().err


def test_the_cap_is_exactly_100_for_every_command(tmp_path, capsys):
    assert S.cap_problem(100) is None and S.cap_problem(100.0) is None and S.PREREG_CAP_GPU_H == 100.0
    for bad in (99, 99.99, 100.01, 101, 120, 60, 0, -100, float("inf"), float("nan"), "abc", None):
        assert S.cap_problem(bad) and "exactly 100" in S.cap_problem(bad) or "not a number" in S.cap_problem(bad), bad
    pj = str(tmp_path / "p.json")
    json.dump(TO.projection(80.0, 71.0), open(pj, "w"))
    ids = str(tmp_path / "ids.json")
    json.dump(dict(TO.CANARY_IDS, **FID, **TO.GATE_IDS), open(ids, "w"))
    dec = str(tmp_path / "dec.json")
    cl = TO.FakeCluster(smoke=8)
    for cap in ("99", "101"):                              # 99 was accepted before Q ("lower is the user's to choose")
        assert S.main(["budget", "--projection", pj, "--cap-gpu-h", cap, "--spent-gpu-h", "8", "--offline"]) == 4
        assert S.main(["decide", "--ids", ids, "--decisions", dec, "--projection", pj, "--cap-gpu-h", cap, "--spent-gpu-h", "8"], remote=cl) == 4
        assert S.main(["account", "--ids", ids, "--decisions", dec, "--projection", pj, "--cap-gpu-h", cap, "--spent-gpu-h", "8"], remote=cl) == 4
        rc, rep, _ = TO.emit(tmp_path, ["--wave", "0"], qos=S.STABLE_QOS[0], cap=cap)
        assert rc == 4 and any("exactly 100 GPU-h" in p for p in rep["problems"])
    assert cl.calls == [] and not os.path.exists(dec)
    src = open(os.path.join(LROOT, "cluster", "rp_g0_submit.py")).read()
    assert "--accept-cap" not in src and "--confirm-cap" not in src           # no confirmation flag exists


# ------------------------------------------------------------------------------------------------
# item 16: time limits hold the wrapper's signal lead
# ------------------------------------------------------------------------------------------------
def test_every_gpu_time_limit_holds_the_signal_lead(tmp_path, monkeypatch):
    assert (S.WRAPPER_SIGNAL, S.SIGNAL_LEAD_S, S.TIME_MARGIN) == ("B:TERM@180", 240, 1.25)
    for w in ("rp_g0_readout.sbatch", "rp_g0_rl.sbatch"):                     # the lead the rule accounts for is the wrappers' own
        assert "#SBATCH --signal=B:TERM@180\n" in open(os.path.join(LROOT, "cluster", "sbatch", w)).read()
    assert "--signal" not in open(os.path.join(LROOT, "cluster", "sbatch", "rp_eval_cpu.sbatch")).read()
    # the OP smoke's J3 (job 602295): two saves at 0.36B under an 11-minute limit -- SIGTERM came after 7 min 54 s
    r = S.time_rule("evalrun", 2, "00:11:00", "0.36B", 2)
    assert not r["ok"] and r["usable_s"] == 660 - 240 and r["needed_s"] == 1.25 * 2 * 0.20 / 2 * 3600 + 240
    assert S.time_rule("evalrun", 2, "00:19:00", "0.36B", 2)["ok"]
    plan = S.load_plan(TO.PLAN)
    for j in plan["jobs"]:
        t = j["time_rule"]
        assert t["ok"] and t["limit_s"] == S.time_to_s(j["time"]), j["key"]
        if j["gpus"]:
            assert j["signal"] == "B:TERM@180" and t["signal_lead_s"] == 240 and t["usable_s"] == t["limit_s"] - 240
            assert t["limit_s"] >= 1.25 * t["expected_wall_high_s"] + 240 and t["expected_wall_high_s"] > 0, j["key"]
        else:
            assert j["signal"] is None and t["signal_lead_s"] == 0
    by = {j["key"]: j for j in plan["jobs"]}
    assert by[FIRST]["time_rule"]["expected_wall_high_s"] == 4.9 * 3600 and by[EG]["time_rule"]["expected_wall_high_s"] == 0.50 / 2 * 3600
    assert by[f"evalrun__{B1E21}__lrx1__s1"]["time_rule"]["expected_wall_high_s"] == 4 * 0.50 / 2 * 3600
    assert plan["time_limits"] == {"wrapper_signal": "B:TERM@180", "signal_lead_s": 240, "margin": 1.25, "rule": plan["time_limits"]["rule"]}
    # a limit that ignores the lead does not build
    monkeypatch.setitem(S.RES, "evalgate", dict(S.RES["evalgate"], time="00:20:00"))    # needs 1,365 s
    with pytest.raises(ValueError, match="evalgate__.*signal lead"):
        S.build_plan()
    with pytest.raises(ValueError):
        S.time_to_s("90:00")
    # the emitted GPU line states the signal; a CPU line has none
    rc, rep, out = TO.emit(tmp_path, ["--wave", "0"])
    assert rc == 0 and all("--signal=B:TERM@180" in l["line"] and l["signal"] == "B:TERM@180" for l in rep["lines"])
    assert "SIGTERM 180-240 s before it" in open(out).read()


# ------------------------------------------------------------------------------------------------
# item 17: _retryN names and the launcher's retry gate
# ------------------------------------------------------------------------------------------------
def test_rl_resubmission_lines_and_the_cpu_dry_run(tmp_path):
    key, name = f"rl__{C_SMALL}__lrx1__s0", f"rp_g0_rl__{C_SMALL}__lrx1__s0"
    pj = str(tmp_path / "g0_projection.json")
    json.dump(TO.projection(84.0, 75.0), open(pj, "w"))
    cause = "preempted at step 31 (the preemptible QoS, requeue lost)"
    base = ["--jobs", key, "--projection", pj, "--retry-of", "700400", "--root-cause", cause, "--change", "none: scheduler preemption"]
    rc, rep, out = TO.emit(tmp_path, base, TO.FakeCluster(sacct=f"{name}|PREEMPTED|2026-12-02T03:00:00"), ids=FID)
    assert rc == 0, rep["problems"]
    l = rep["lines"][0]
    # the RL line: name _retry1 <-> --retry 1 --root-cause, always together
    assert f"--job-name={name}_retry1" in l["line"] and f"--retry 1 --root-cause '{cause}'" in l["line"]
    # the CPU dry run of the same arguments: the CPU job's own name has NO retry suffix, the RL name goes to the launcher
    dry = l["dry_run_line"]
    head, tail = dry.split("bash rl/launch_rl.sh")
    assert "srun" in head and "-p cpu" in head and f"--job-name={S.DRY_RUN_JOB_NAME}" in head and "_retry" not in head
    assert "--gres" not in dry and dry.endswith("< /dev/null")
    assert tail.strip().startswith(f"--base {C_SMALL} --rl-seed 0 --stop-after 60 --retry 1 --root-cause '{cause}' --dry-run "
                                   f"--job-name {name}_retry1")
    assert "first, on a CPU node" in open(out).read() and dry in open(out).read()
    # a first submission: no retry arguments in either line; a non-RL job has no dry run
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", TO.GATE_RL])
    l = rep["lines"][0]
    assert rc == 0 and "--retry" not in l["line"] and "--retry" not in l["dry_run_line"] and "--job-name rp_g0_rl__" in l["dry_run_line"]
    rc, rep, _ = TO.emit(tmp_path, ["--wave", "0"])
    assert all(x["dry_run_line"] is None for x in rep["lines"])
    # the launcher itself: a CPU job whose OWN name ends in _retryN (the resubmission rule gave it one) dry-runs an
    # RL job's arguments under --job-name. Before Q: `unknown argument --job-name`, and without it the CPU job's
    # suffix was taken for the RL job's ("carries a retry suffix but --retry is 0", OP smoke prep 3 retry 1)
    root, models = TR.fake_root(tmp_path)
    cpu = {"SLURM_JOB_ID": "4242", "SLURM_JOB_NAME": "rp_eng_OP_prep3_rlint_retry2"}
    args = ["--base", B1E21, "--model-root", models, "--dry-run"]
    r = TR.launcher(root, args, cpu)
    assert r.returncode == 4 and "carries a retry suffix but --retry is 0" in r.stderr           # the name it would read
    r = TR.launcher(root, args + ["--job-name", f"rp_g0_rl__{GATE_RUN}"], cpu)
    assert r.returncode == 0 and "RP_DRY_RUN_OK" in r.stdout, r.stderr
    # the RL job's name and its retry arguments must agree, in both directions
    r = TR.launcher(root, args + ["--job-name", f"rp_g0_rl__{GATE_RUN}_retry1"], cpu)
    assert r.returncode == 4 and "carries a retry suffix but --retry is 0" in r.stderr
    r = TR.launcher(root, args + ["--job-name", f"rp_g0_rl__{GATE_RUN}", "--retry", "1", "--root-cause", "a cause of one line"], cpu)
    assert r.returncode == 4 and "must end with _retry1" in r.stderr
    r = TR.launcher(root, args + ["--job-name", f"rp_g0_rl__{GATE_RUN}_retry1", "--retry", "1", "--root-cause", "a cause of one line"], cpu)
    assert r.returncode == 0 and "RP_DRY_RUN_OK" in r.stdout, r.stderr
    # --job-name is a dry-run argument only: a real job is checked against its own Slurm name
    r = TR.launcher(root, ["--base", B1E21, "--model-root", models, "--job-name", "x"], cpu)
    assert r.returncode == 4 and "--job-name is for --dry-run only" in r.stderr


# ------------------------------------------------------------------------------------------------
# item 18: monitor `cont` before the first record
# ------------------------------------------------------------------------------------------------
def test_monitor_cont_on_a_missing_file_gives_a_message_not_a_traceback(tmp_path):
    mon = os.path.join(LROOT, "cluster", "rp_g0_monitor.py")
    r = subprocess.run([sys.executable, "-I", mon, "cont", str(tmp_path / "runs" / "continuity.jsonl")],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 3 and r.stdout == "" and "Traceback" not in r.stderr and "FileNotFoundError" not in r.stderr
    assert r.stderr.startswith("RP_MONITOR: ") and "does not exist (yet)" in r.stderr and len(r.stderr.splitlines()) == 1
    # and with a file: one incarnation can be read alone
    cont = str(tmp_path / "continuity.jsonl")
    TR.write_records(cont, [{"kind": "job_start", "slurm_job": "9", "restart_count": 0, "launch_t_unix": 1.0, "scheduler_restart": False},
                            {"kind": "job_start", "slurm_job": "9", "restart_count": 1, "launch_t_unix": 2.0, "scheduler_restart": True,
                             "mean_reward": 0.5}])
    r = subprocess.run([sys.executable, "-I", mon, "cont", cont, "--job", "9", "--restart", "1"], stdout=subprocess.PIPE,
                       universal_newlines=True)
    rows = [json.loads(x) for x in r.stdout.splitlines()]
    assert r.returncode == 0 and len(rows) == 1 and rows[0]["restart_count"] == 1 and rows[0]["scheduler_restart"] is True
    assert rows[0]["launch_t_unix"] == 2.0 and "mean_reward" not in rows[0]
    r = subprocess.run([sys.executable, "-I", mon, "cont", cont, "--job", "9"], stdout=subprocess.PIPE, universal_newlines=True)
    assert len(r.stdout.splitlines()) == 2
    # the projection of a restarted job passes its own whitelist completely
    M = TO.M
    real = json.loads(json.dumps(L.g0_projection(requeued_gate_job(), "9", 4, 2560,
                                                 measured={"eval_gpu_h_3.4B": (0.3, "sacct job 1")})))
    assert real["ok"] and M.view(real, M.JOB_FILES["g0_projection.json"]) == real and M.WITHHELD not in json.dumps(real)


# ------------------------------------------------------------------------------------------------
# item 8: E9 failure in bi mode -- one redraw on another node, then keep, record both counts, flag
# ------------------------------------------------------------------------------------------------
def shard(job_dir, samples, mode, host):
    TR.write_shard(job_dir, samples)
    json.dump({"engine_mode": mode, "host": host}, open(os.path.join(job_dir, "shard_0000.done"), "w"))


def test_e9_failure_is_redrawn_once_on_another_node_then_kept_and_flagged(tmp_path, capsys):
    import random
    rng = random.Random(3)
    samples = [[rng.randrange(128000) for _ in range(rng.randrange(1, 20))] for _ in range(1024)]
    changed = [list(s) for s in samples]
    for i in (5, 700, 701):
        changed[i][0] ^= 1
    a, b1, b2, b3, same = (str(tmp_path / x) for x in ("run", "check", "redraw_diff", "redraw_ok", "redraw_same_node"))
    shard(os.path.join(a, "job1"), samples, "bi", "node05")
    shard(os.path.join(b1, "job2"), changed, "bi", "node11")
    shard(os.path.join(b2, "job3"), samples, "bi", "node12")
    shard(os.path.join(b3, "job4"), samples, "bi", "node12")
    shard(os.path.join(same, "job5"), samples, "bi", "node11")
    out = str(tmp_path / "evals" / "step0_sample_identity.json")
    hook = [sys.executable, os.path.join(RL, "rp_eval_hook.py"), "identity", "--a", a, "--engine-mode", "bi", "--out", out]
    env = dict(os.environ, PYTHONPATH=RL, PYTHONDONTWRITEBYTECODE="1")

    def run(*extra):
        return subprocess.run(hook + list(extra), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    r = run("--b", b1)
    first = json.load(open(out))
    assert r.returncode == 3 and first["attempt"] == 1 and first["n_identical"] == 1021 and first["host_b"] == "node11"
    assert "redraw the check-only draw once on a different node" in first["next"] and "--exclude=node11" in first["next"]
    first_text = open(out).read()
    # a redraw on the SAME node, or the first draw again, is not a redraw: refused, the first record stays
    for bad, why in ((same, "ran on the node of the first draw"), (b1, "is the first check-only draw itself")):
        r = run("--b", bad, "--first-result", out)
        assert r.returncode == 5 and "RP_E9_REDRAW_REFUSED" in r.stderr and why in r.stderr and open(out).read() == first_text
    # the redraw still differs: exit 0 (E9 gates nothing), kept as drawn, both counts recorded, flagged
    shard(os.path.join(str(tmp_path / "redraw_bad"), "job6"), [list(s) for s in changed[:6]] + samples[6:], "bi", "node12")
    r = run("--b", str(tmp_path / "redraw_bad"), "--first-result", out)
    rec = json.load(open(out))
    assert r.returncode == 0 and "RP_E9_FLAG" in r.stderr and rec["e9_flag"] is True and rec["attempt"] == 2
    assert [x["n_identical"] for x in rec["attempts"]] == [1021, 1023] and [x["host_b"] for x in rec["attempts"]] == ["node11", "node12"]
    assert rec["kept"] == "the run's step-0 evaluation as drawn" and rec["gates"].startswith("nothing") and rec["identical"] is False
    # there is no third draw
    r = run("--b", b3, "--first-result", out)
    assert r.returncode == 5 and "no third draw" in r.stderr and json.load(open(out)) == rec
    # review_Q C6: nor does a plain comparison (a resubmitted idcmp job without --first-result) replace the record of
    # the redraw: both counts and the flag stay, whichever draw it is given
    for other in (b1, b3):
        r = run("--b", other)
        assert r.returncode == 5 and "RP_E9_REDRAW_REFUSED" in r.stderr and "is final and is not overwritten" in r.stderr
        assert json.load(open(out)) == rec
    # the other outcome: the redraw is identical -> recorded with both counts, no flag
    open(out, "w").write(first_text)
    r = run("--b", b3, "--first-result", out)
    rec2 = json.load(open(out))
    assert r.returncode == 0 and rec2["e9_flag"] is False and rec2["identical"] is True and rec2["first_differed"] is True
    assert [x["n_identical"] for x in rec2["attempts"]] == [1021, 1024] and "RP_E9_FLAG" not in r.stderr
    # a redraw is only due after a FAILED bi comparison
    rc, ok = H.identity_check(a, b3, 1024, "bi")
    assert rc == 0 and ok["attempt"] == 1 and "next" not in ok
    rc, res = H.identity_check(a, b2, 1024, "bi", first_result=ok)
    assert rc == 5 and "did not fail" in res["problem"]
    # the redraw stage: its own out-root (the first draw's stream is complete), bi only; the wrapper accepts that root
    run_name = L.run_name(B1E21, "x1", 1)
    st, rd = H.identity_stage("/R", run_name, "bi"), H.identity_stage("/R", run_name, "bi", redraw=True)
    assert st["env"]["RP_OUT_ROOT"] == "/R/runs/eng/step0_identity" and rd["env"]["RP_OUT_ROOT"] == "/R/runs/eng/step0_identity_redraw"
    assert rd["redraw"] and rd["job_name"] == st["job_name"] and rd["out"] == st["out"]
    assert rd["check_stream_dir"] == f"/R/runs/eng/step0_identity_redraw/eval/{run_name}/step_000/sym_instances"
    with pytest.raises(ValueError, match="bi mode only"):
        H.identity_stage("/R", run_name, "normal", redraw=True)
    wr = open(os.path.join(LROOT, "cluster", "sbatch", "rp_g0_readout.sbatch")).read()
    assert "*/runs/eng/step0_identity|*/runs/eng/step0_identity_redraw) ;;" in wr
    # what the G0 report lists
    root = str(tmp_path / "RP")
    for name, text in (("r_flag", json.dumps(rec)), ("r_ok", json.dumps(rec2)), ("r_wait", first_text)):
        os.makedirs(os.path.join(root, "runs", "rl", name, "evals"))
        open(os.path.join(root, "runs", "rl", name, "evals", "step0_sample_identity.json"), "w").write(text)
    os.makedirs(os.path.join(root, "runs", "rl", "r_none"))
    f = H.e9_flags(root)
    assert f["flagged"] == ["r_flag"] and f["awaiting_redraw"] == ["r_wait"] and f["no_record"] == ["r_none"]
    assert [x["counts"] for x in f["runs"] if x["run"] == "r_flag"] == [[(1021, 1024), (1023, 1024)]]


def test_emit_writes_the_e9_redraw_as_a_resubmission_on_another_node(tmp_path):
    run = f"{C_SMALL}__lrx1__s1"
    pj = str(tmp_path / "g0_projection.json")
    json.dump(TO.projection(84.0, 75.0), open(pj, "w"))
    common = ["--projection", pj, "--retry-of", "700600", "--root-cause", "E9: 1,021 of 1,024 samples identical on node11",
              "--change", "the one redraw on a different node (Q item 8)", "--e9-redraw"]
    ids = dict(FID, **{f"identity__{run}": {"job_id": 700600}, f"idcmp__{run}": {"job_id": 700601},
                       f"evalmark__{run}__step0": {"job_id": 700602}})
    cl = lambda name: TO.FakeCluster(sacct=f"{name}|COMPLETED|2026-12-02T03:00:00")           # noqa: E731
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", f"identity__{run}"] + common + ["--exclude-node", "node11"], cl(f"rp_g0_identity__{run}"), ids=ids)
    assert rc == 0, rep
    line = rep["lines"][0]["line"]
    assert f"--job-name=rp_g0_identity__{run}_retry1" in line and "--exclude=node11" in line
    assert f"RP_OUT_ROOT={S.RP}/runs/eng/step0_identity_redraw " in line and "RP_EXTRA='--limit-units 128'" in line
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", f"idcmp__{run}"] + common, cl(f"rp_g0_idcmp__{run}"), ids=dict(ids, **{f"identity__{run}": {"job_id": 700610, "history": [700600]}}))
    assert rc == 0, rep
    line = rep["lines"][0]["line"]
    assert f"--b {S.RP}/runs/eng/step0_identity_redraw/eval/{run}/step_000/sym_instances" in line
    assert f"--first-result {S.RP}/runs/rl/{run}/evals/step0_sample_identity.json" in line and f"--job-name=rp_g0_idcmp__{run}_retry1" in line
    # the draw without a node to avoid, another job kind, no --retry-of, --exclude-node alone -- all refused
    assert TO.emit(tmp_path, ["--jobs", f"identity__{run}"] + common, cl("x"), ids=ids)[0] == 2
    # (that there is ONE redraw is enforced by the hook on the result file: see the test above, "no third draw")
    assert TO.emit(tmp_path, ["--jobs", f"readout__{B1E21}"] + common, cl("x"), ids=ids)[0] == 2
    assert TO.emit(tmp_path, ["--jobs", f"identity__{run}", "--projection", pj, "--exclude-node", "node11"], cl("x"), ids=ids)[0] == 2


# ------------------------------------------------------------------------------------------------
# item 10: the E4 text check reads the stored text and token ids, nothing else
# ------------------------------------------------------------------------------------------------
class CharTok:
    def encode(self, t, add_special_tokens=False):
        return [ord(c) for c in t]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i != 0)


def test_e4_text_check_counts_without_reading_a_score(tmp_path, capsys):
    E = TO.load("rp_rl_e4_textcheck", "cluster/rp_rl_e4_textcheck.py")
    d = tmp_path / "jobs" / "602371" / "rollouts"
    os.makedirs(d)
    lines = [{"output": "abc #### 5", "score": 987654.25, "gts": "GTS-SENTINEL", "input": "INPUT-SENTINEL", "step": 1, "uid": "u"},
             {"output": "ab� Question: z", "score": 1.0, "gts": "GTS-SENTINEL"},
             {"output": "q Question: z�", "score": 0.0},
             {"output": "ids", "score": 0.0, "response_ids": [105, 100, 115, 0]},
             {"output": "idx", "score": 0.0, "response_ids": [105, 100, 115]}]
    with open(d / "1.jsonl", "w") as f:
        f.write("".join(json.dumps(x) + "\n" for x in lines))
    got = list(E.read_dump(str(d / "1.jsonl")))
    assert all(set(r) == {"output", "ids"} for r in got) and got[3]["ids"] == [105, 100, 115, 0]
    assert E.ALLOWED_KEYS == ("output", "response_ids", "output_ids", "token_ids") and "score" not in E.ALLOWED_KEYS
    out = str(tmp_path / "counts.json")
    assert E.main(["--rollouts", str(d), "--root", LROOT, "--out", out], tokenizer=CharTok()) == 0
    printed = capsys.readouterr().out
    for secret in ("987654", "GTS-SENTINEL", "INPUT-SENTINEL", "abc ####", "Question: z"):
        assert secret not in printed and secret not in open(out).read(), secret
    rep = json.load(open(out))
    assert rep["total"] == {"n": 5, "no_text": 0, "with_token_ids": 2, "decode_differs": 1, "roundtrip_differs": 0,
                            "replacement_char": 2, "replacement_char_before_stop": 1, "empty_text": 0}
    assert rep["stops"] == ["Question:", "</s>", "<|im_end|>"] and "NOT evaluable" in rep["e4_as_written"]
    assert list(rep["per_file"]) == ["602371/1.jsonl"]
    # a dump as verl 0.9.1 writes it (no token ids at all): the comparison of ids with text is reported as not evaluable
    with open(d / "2.jsonl", "w") as f:
        f.write(json.dumps({"output": "x", "score": 1.0}) + "\n")
    assert E.main(["--rollouts", str(d / "2.jsonl"), "--root", LROOT], tokenizer=CharTok()) == 0
    one = json.loads(capsys.readouterr().out)
    assert one["total"]["with_token_ids"] == 0 and one["total"]["decode_differs"] is None and "0 of 1 rollouts carry token ids" in one["e4_as_written"]
    assert E.main(["--rollouts", str(tmp_path / "none")], tokenizer=CharTok()) == 3      # a file that cannot be read
    os.makedirs(tmp_path / "empty")
    assert E.main(["--rollouts", str(tmp_path / "empty")], tokenizer=CharTok()) == 2     # no dump file at all
    src = open(os.path.join(LROOT, "cluster", "rp_rl_e4_textcheck.py")).read()
    assert '["score"]' not in src and '.get("score")' not in src and '"gts"]' not in src


# ================================================================================================
# review_Q fixes (ops/v11/review_Q): each test below fails on the code of the Q implementer's hand-over
# (cluster/rp_g0_submit.py 1961413c..., rl/rp_runlib.py 36c9d6f6..., rl/rp_eval_hook.py 03401f3d...)
# ================================================================================================
READOUT_W2 = f"readout__{B1E21}"


def _finished_gate(seconds):
    """ids: gate over (a wave-2 job recorded), the gate RL job finished (finish record); sacct: it ran `seconds` on 4 GPUs."""
    ids = dict(TO.GATE_IDS, **{FIRST: {"job_id": 700200, "finished": {"job_id": 700200, "reason": "last_step", "last_step": 60}},
                               READOUT_W2: {"job_id": 700500}})
    return ids, {"700200": [("rp_g0_rl__x", "COMPLETED", seconds, 4)]}


def test_after_the_gate_emit_takes_the_recorded_action_and_never_recomputes_it(tmp_path):
    """C1 / F5. A "drop" recorded at the gate, then the gate job ends cheaper than projected and the 10-run total falls
    back under the cap: before the fix emit recomputed "all", refused every batch for contradicting the record, and
    decide refused to change the record -- G0 stood still under the cap. Now the recorded action stands."""
    pj = str(tmp_path / "g0_projection.json")
    json.dump(TO.projection(93.5, 84.5), open(pj, "w"))                    # 8 + 93.5 = 101.5: "drop" at the gate
    ids, reg = _finished_gate(5400)                                        # 6.0 GPU-h instead of the projected 8.9
    assert S.gate_is_over(S.load_plan(TO.PLAN), ids) == [READOUT_W2]
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", f"nll__{B1E21}", "--projection", pj], TO.FakeCluster(reg=reg), ids=ids)
    b = rep["budget"]
    assert rc == 0, rep["problems"]
    assert b["action"] == "drop" and b["after_gate"] is True and b["recomputed_action"] == "all" and b["within_cap"] is True
    assert abs(b["compared_all_runs"] - 98.6) < 1e-6 and abs(b["compared_decided_design"] - 89.6) < 1e-6
    # the dropped run does not come back: its jobs are still not emitted
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", f"rl__{C_LARGE}__lrx1__s1", "--projection", pj], TO.FakeCluster(reg=reg), ids=ids)
    assert rc == 4 and any("dropped by the budget rule, not submitted" in p for p in rep["problems"])
    # the other direction: "all" recorded, the gate job burnt 15 GPU-h: over the cap with 10 runs (104.1), under it
    # without the droppable run (95.1). Nothing is dropped and nobody is sent to `decide --supersede` (which refuses):
    # it is a pause. The same when even 9 runs are over the cap (21.3 GPU-h burnt: 110.4 / 101.4).
    json.dump(TO.projection(90.0, 81.0), open(pj, "w"))                    # 8 + 90 = 98: "all" at the gate
    for seconds, total, again in ((13500, 104.1, "drop"), (19170, 110.4, "refuse")):
        ids, reg = _finished_gate(seconds)
        rc, rep, out = TO.emit(tmp_path, ["--jobs", f"nll__{B1E21}", "--projection", pj], TO.FakeCluster(reg=reg), ids=ids)
        b = rep["budget"]
        assert rc == 4 and not rep["submittable"] and b["action"] == "all" and b["recomputed_action"] == again and b["within_cap"] is False
        assert abs(b["compared_decided_design"] - total) < 1e-6 and "# NOT SUBMITTABLE" in open(out).read()
        pause = [p for p in rep["problems"] if "RP_G0_PAUSE" in p]
        assert len(pause) == 1 and "No run is dropped" in pause[0] and "send the numbers to the user" in pause[0]
        assert not any("decide --supersede" in p or "contradicts the recorded one" in p for p in rep["problems"])
    # after the gate the projection file of the decision is the recorded one: another file is not a new decision
    other = str(tmp_path / "other.json")
    json.dump(TO.projection(80.0, 71.0), open(other, "w"))
    dec = json.load(open(str(tmp_path / "decisions.json")))
    ids, reg = _finished_gate(5400)
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", f"nll__{B1E21}", "--projection", other], TO.FakeCluster(reg=reg), ids=ids, decisions=dec)
    assert rc == 4 and any("projection_sha256" in p and "stay the ones recorded" in p for p in rep["problems"])
    # while the gate is OPEN (no job of waves 2-4 recorded) the action is still recomputed and compared, as before
    ids_open = dict(TO.GATE_IDS, **{FIRST: ids[FIRST]})
    json.dump(TO.projection(93.5, 84.5), open(pj, "w"))
    rc, rep, _ = TO.emit(tmp_path, ["--jobs", f"nll__{B1E21}", "--projection", pj], TO.FakeCluster(reg=reg), ids=ids_open)
    assert rc == 4 and any("contradicts the recorded one" in p and "the gate is still open" in p for p in rep["problems"])


def test_no_mid_g0_change_holds_in_both_directions(tmp_path, capsys):
    """T-1 (Q item 2). A recorded "drop" is not turned back into "all" after the gate, with or without --supersede."""
    ids, dec, pj = str(tmp_path / "i.json"), str(tmp_path / "d.json"), str(tmp_path / "g0_projection.json")
    json.dump(TO.projection(93.5, 84.5), open(pj, "w"))
    json.dump(dict(TO.CANARY_IDS, **FID, **TO.GATE_IDS), open(ids, "w"))
    d = ["decide", "--ids", ids, "--decisions", dec, "--projection", pj, "--cap-gpu-h", "100", "--spent-gpu-h", "8"]
    assert S.main(d, remote=TO.FakeCluster(smoke=8)) == 0 and json.load(open(dec))["budget"]["action"] == "drop"
    after, reg = _finished_gate(5400)
    json.dump(dict(TO.CANARY_IDS, **after), open(ids, "w"))
    before = open(dec).read()
    for extra in ([], ["--supersede", "the gate job was cheaper: bring the tenth run back"]):
        capsys.readouterr()
        assert S.main(d + extra, remote=TO.FakeCluster(smoke=8, reg=reg)) == 3, extra
        o = capsys.readouterr()
        assert "no mid-G0 change of the budget decision (Q item 2)" in o.err and "action 'all' is not taken" in o.err
        assert '"action": "all"' in o.out and open(dec).read() == before
    # `account` agrees with emit: the decided design (9 runs) is within the cap
    capsys.readouterr()
    assert S.main(["account", "--cap-gpu-h", "100", "--spent-gpu-h", "8", "--projection", pj, "--ids", ids, "--decisions", dec],
                  remote=TO.FakeCluster(smoke=8, reg=reg)) == 0


def _gate_files(tmp_path, capsys, recs, job="700200"):
    """continuity + the ids of the gate wave + the `gate-terms` argument (612 s x 2 GPUs = 0.34 GPU-h)."""
    cont = str(tmp_path / "continuity.jsonl")
    TR.write_records(cont, recs)
    arg = f"eval_gpu_h_3.4B=0.340000:sacct job {TO.GATE_EVAL_JOB} ({EG}; 1 record(s))"
    base = ["projection", cont, "--job-id", job, "--gpus", "4", "--hidden-size", "2560", "--measured", arg]

    def make(name, *extra, rc=0):
        out = str(tmp_path / (name + ".json"))
        assert L._main(base + ["--out", out] + list(extra)) == rc, name
        capsys.readouterr()
        return out
    return make


def _decide(tmp_path, capsys, pj, ids, spent="8"):
    dec = str(tmp_path / "dec.json")
    if os.path.exists(dec):
        os.remove(dec)
    rc = S.main(["decide", "--ids", ids, "--decisions", dec, "--projection", pj, "--cap-gpu-h", "100", "--spent-gpu-h", spent],
                remote=TO.FakeCluster(smoke=float(spent), gate_s=612))
    return rc, capsys.readouterr().err, os.path.exists(dec)


def test_decide_takes_only_the_projection_the_incarnation_rule_gives(tmp_path, capsys):
    """C2 / F4 / PB-4. A restarted gate job leaves one g0_projection.json per start; before the fix decide recorded a
    decision on any of them (restart 1: 60 s per step instead of 100)."""
    recs = [{"kind": "job_start", "slurm_job": "700200", "restart_count": 0, "launch_t_unix": 400.0, "t_unix": 900.0},
            {"kind": "step0", "slurm_job": "700200", "seconds": 40.0, "t_unix": 950.0}]
    recs += steps_of("700200", range(1, 13), 1000.0, 100.0, restart=0)
    recs += [{"kind": "job_start", "slurm_job": "700200", "restart_count": 1, "launch_t_unix": 5000.0, "t_unix": 5400.0}]
    recs += steps_of("700200", range(13, 25), 6000.0, 60.0, restart=1)
    make = _gate_files(tmp_path, capsys, recs)
    ids = str(tmp_path / "ids.json")
    json.dump(dict(TO.CANARY_IDS, **FID, **TO.GATE_IDS), open(ids, "w"))
    rule, other = make("rule"), make("restart1", "--restart-count", "1")
    pr, po = json.load(open(rule)), json.load(open(other))
    assert pr["restart_count"] == 0 and pr["chosen_by_rule"] is True and po["restart_count"] == 1 and po["chosen_by_rule"] is False
    assert po["g0"]["total_gpu_h_all_runs_exact"] < pr["g0"]["total_gpu_h_all_runs_exact"] - 10       # the cheaper file
    rc, err, written = _decide(tmp_path, capsys, other, ids)
    assert rc == 3 and "not the gate projection" in err and "chosen_by_rule" in err and not written
    # a file that claims the flag is checked again on its own table of the run's starts
    forged = str(tmp_path / "forged.json")
    json.dump(dict(po, chosen_by_rule=True), open(forged, "w"))
    rc, err, written = _decide(tmp_path, capsys, forged, ids)
    assert rc == 3 and "the rule gives job 700200 restart 0" in err and not written
    json.dump({k: v for k, v in pr.items() if k != "run_jobs"}, open(forged, "w"))
    rc, err, written = _decide(tmp_path, capsys, forged, ids)
    assert rc == 3 and "no run_jobs table" in err and not written
    rc, err, written = _decide(tmp_path, capsys, rule, ids)
    assert rc == 0 and written, err
    assert S.projection_rule_problems(pr, ["700200"]) == [] and S.projection_assumption_problems(pr) == []


def test_decide_takes_the_one_off_cost_from_the_runs_first_job(tmp_path, capsys):
    """F3 / F4 across job ids. The gate job died after 4 steps and was resubmitted; the resubmitted job has the ten
    steps. The rule: the measured job is the first, in order, with ten consecutive steps; the one-off cost (fresh
    start-up, step-0 export) comes from the run's FIRST job with a step record, not from the resume."""
    recs = [{"kind": "job_start", "slurm_job": "700200", "restart_count": 0, "launch_t_unix": 1500.0, "t_unix": 2400.0},
            {"kind": "step0", "slurm_job": "700200", "seconds": 80.0, "t_unix": 2450.0}]
    recs += steps_of("700200", range(1, 5), 2500.0, 100.0, restart=0)
    recs += [{"kind": "job_start", "slurm_job": "700260", "restart_count": 0, "launch_t_unix": 9450.0, "t_unix": 9480.0}]
    recs += steps_of("700260", range(5, 17), 9500.0, 100.0, restart=0)
    make = _gate_files(tmp_path, capsys, recs, job="700260")
    ids = str(tmp_path / "ids.json")
    two = dict(TO.CANARY_IDS, **TO.GATE_IDS, **{FIRST: {"job_id": 700260, "history": [700200]}})
    json.dump(two, open(ids, "w"))
    dflt, own = make("default"), make("own", "--one-off-job", "700260")
    pd, pown = json.load(open(dflt)), json.load(open(own))
    assert pd["one_off"]["job_id"] == "700200" and pd["chosen_by_rule"] is True and pd["not_measured"] == []
    assert pd["measured"]["step0_export_s"] == 80.0 and pd["measured"]["startup_wall_s"] > 900.0      # the fresh start
    assert pown["one_off"]["job_id"] == "700260" and pown["chosen_by_rule"] is False and pown["not_measured"]
    assert pown["measured"]["startup_wall_s"] < 100.0                                                 # the resume: cheaper
    rc, err, written = _decide(tmp_path, capsys, own, ids, spent="2")
    assert rc == 3 and "chosen_by_rule" in err and "one-off job 700200" in err and not written
    rc, err, written = _decide(tmp_path, capsys, dflt, ids, spent="2")
    assert rc == 0 and written, err
    # a job in the run's continuity record that the ids file does not know: not the recorded gate run
    json.dump(dict(two, **{FIRST: {"job_id": 700260}}), open(ids, "w"))
    rc, err, written = _decide(tmp_path, capsys, dflt, ids, spent="2")
    assert rc == 3 and "['700200'] that are not recorded jobs of the gate run" in err and not written


def test_decide_refuses_assumptions_changed_by_hand_and_other_measured_terms(tmp_path, capsys):
    """C2 / F1. PREREG v1.1 section 4.3: at the gate only the evaluation terms are replaced. --assume steps=30 took
    the total from 97.8 to 66.8 and was recorded; a hand-typed "measured" readout term likewise."""
    recs = [{"kind": "job_start", "slurm_job": "700200", "restart_count": 0, "launch_t_unix": 400.0, "t_unix": 900.0},
            {"kind": "step0", "slurm_job": "700200", "seconds": 40.0, "t_unix": 950.0}] + steps_of("700200", range(1, 12), 1000.0, 100.0, restart=0)
    make = _gate_files(tmp_path, capsys, recs)
    ids = str(tmp_path / "ids.json")
    json.dump(dict(TO.CANARY_IDS, **FID, **TO.GATE_IDS), open(ids, "w"))
    good = make("good")
    for name, extra, why in (
            ("steps30", ["--assume", "steps=30"], "['steps'] differ from the constants"),
            ("evals1", ["--assume", "evals_per_run=1"], "['evals_per_run'] differ from the constants"),
            ("readout0", ["--assume", "readout_gpu_h_per_base=0.0"], "['readout_gpu_h_per_base'] differ from the constants"),
            ("readout_typed", ["--measured", "readout_gpu_h_per_base=0.01:typed by hand"], "['readout_gpu_h_per_base'] are not replaced at the gate"),
            ("e9_typed", ["--measured", "identity_gpu_h_per_run=0.0:typed by hand"], "['identity_gpu_h_per_run'] are not replaced at the gate")):
        rc, err, written = _decide(tmp_path, capsys, make(name, *extra), ids)
        assert rc == 3 and "not the gate projection" in err and why in err and not written, (name, err)
    # the same edits made in the file itself, with the flags left as they were
    p = json.load(open(good))
    for name, edit, why in (
            ("f_steps", lambda q: q["assumptions"].update(steps=30.0), "['steps'] differ from the constants"),
            ("f_unknown", lambda q: q["assumptions"].update(discount=0.5), "unknown assumption(s) ['discount']"),
            ("f_eval", lambda q: q["assumptions"].update({"eval_gpu_h_3.4B": 0.01}), "assumptions.eval_gpu_h_3.4B is not the measured value"),
            ("f_derived", lambda q: q["assumptions"].update({"eval_gpu_h_1.4B": 0.01}), "eval_gpu_h_1.4B is not the measured eval_gpu_h_3.4B x"),
            ("f_readouts", lambda q: q["assumptions"].update(readouts_gpu_h=1.0), "readouts_gpu_h is not the sum"),
            ("f_hand", lambda q: q["assumed_terms"]["nll_gpu_h_per_base"].update(overridden_by_hand=True), "['nll_gpu_h_per_base'] were changed by hand")):
        q = json.loads(json.dumps(p))
        edit(q)
        f = str(tmp_path / (name + ".json"))
        json.dump(q, open(f, "w"))
        rc, err, written = _decide(tmp_path, capsys, f, ids)
        assert rc == 3 and why in err and not written, (name, err)
    rc, err, written = _decide(tmp_path, capsys, good, ids)
    assert rc == 0 and written, err
    # T-2: the measured term must name the recorded evaluation job, and the derived 1.4B term must be there
    q = json.loads(json.dumps(p))
    q["measured_terms"]["eval_gpu_h_3.4B"]["source"] = "sacct job 999999 (another job)"
    f = str(tmp_path / "src.json")
    json.dump(q, open(f, "w"))
    rc, err, written = _decide(tmp_path, capsys, f, ids)
    assert rc == 3 and f"does not name the recorded job {TO.GATE_EVAL_JOB}" in err and not written
    q = json.loads(json.dumps(p))
    del q["measured_terms"]["eval_gpu_h_1.4B"]
    json.dump(q, open(f, "w"))
    rc, err, written = _decide(tmp_path, capsys, f, ids)
    assert rc == 3 and "has no derived eval_gpu_h_1.4B" in err and not written


def test_gate_terms_sum_every_recorded_job_id_of_the_evaluation_job(tmp_path, capsys):
    """T-2: a resubmitted step-0 evaluation job -- both recorded ids count (sacct), the current one must be COMPLETED."""
    ids = str(tmp_path / "ids.json")
    json.dump(dict(TO.CANARY_IDS, **FID, **{EG: {"job_id": 700211, "history": [TO.GATE_EVAL_JOB]}}), open(ids, "w"))
    reg = {str(TO.GATE_EVAL_JOB): [("e", "FAILED", 180, 2)], "700211": [("e", "COMPLETED", 612, 2)]}
    assert S.main(["gate-terms", "--ids", ids], remote=TO.FakeCluster(reg=reg)) == 0
    out = capsys.readouterr().out
    assert f"eval_gpu_h_3.4B=0.440000:sacct job 700211+{TO.GATE_EVAL_JOB} ({EG}; 2 record(s))" in out      # 0.10 + 0.34
    plan = S.load_plan(TO.PLAN)
    rows, _ = S.parse_sacct("".join(TO.FakeCluster().sacct_row(j, *r) for j, rs in reg.items() for r in rs))
    t = S.gate_terms(plan, json.load(open(ids)), rows)
    assert t["ok"] and abs(t["gpu_h"] - 0.44) < 1e-9 and t["records"] == 2 and t["job_ids"] == ["700211", str(TO.GATE_EVAL_JOB)]


def test_decide_offline_records_nothing_and_emit_wants_an_accounted_decision(tmp_path, capsys):
    """C3 / F2. `decide --offline` skipped "the evaluation job has finished" and "its value is sacct's" and still wrote
    the decision; emit then only compared fingerprints."""
    ids, dec, pj = str(tmp_path / "i.json"), str(tmp_path / "d.json"), str(tmp_path / "g0_projection.json")
    p = TO.projection(84.0, 75.0)
    p["measured_terms"]["eval_gpu_h_3.4B"]["gpu_h"] = 0.0                 # any typed value passes offline
    json.dump(p, open(pj, "w"))
    json.dump(dict(TO.CANARY_IDS, **FID, **TO.GATE_IDS), open(ids, "w"))
    d = ["decide", "--ids", ids, "--decisions", dec, "--projection", pj, "--cap-gpu-h", "100", "--spent-gpu-h", "8"]
    assert S.main(d + ["--offline"]) == 3
    o = capsys.readouterr()
    assert "RP_G0_DECIDE_NOT_RECORDED" in o.err and '"action": "all"' in o.out and not os.path.exists(dec)
    assert S.main(d, remote=TO.FakeCluster(smoke=8)) == 0 and json.load(open(dec))["budget"]["accounting"] is not None
    # a decision on file without the accounting (written by hand, or by the old --offline) releases nothing
    b = S.budget_decision(p, 100, 8.0)
    assert b["action"] == "all" and b["accounting"] is None
    bare = {"engine_mode": {"value": "bi"}, "budget": dict(b, projection_sha256=L.sha256_file(pj))}
    rc, rep, _ = TO.emit(tmp_path, ["--wave", "2", "--projection", pj], ids=dict(FID, **TO.GATE_IDS), decisions=bare)
    assert rc == 4 and any("carries no sacct accounting" in x for x in rep["problems"])
    rc, rep, _ = TO.emit(tmp_path, ["--wave", "2", "--projection", pj], ids=dict(FID, **TO.GATE_IDS))
    assert rc == 0, rep["problems"]


def test_a_restart_before_any_job_start_takes_the_ordinary_retry_gate():
    """C4. Job B was submitted without --retry after job A ended uncleanly and was preempted before its first start
    wrote a record: its restart is not a "scheduler restart of a job that passed the gate"."""
    recs = [{"kind": "job_start", "slurm_job": "A", "retry": 0, "t_unix": 50.0},
            {"kind": "step", "step": 1, "slurm_job": "A", "t_unix": 70.0}]
    assert not L.retry_gate(recs, 0, "", now=100.0, restart_count=0, job_id="B")["ok"]
    g = L.retry_gate(recs, 0, "", now=100.0, restart_count=1, job_id="B")
    assert not g["ok"] and "--retry N (larger than before) is required" in g["reason"]
    # with the arguments of a proper resubmission the restart passes the ordinary gate, gap included
    cause = "node preempted by a higher QoS at step 1"
    assert not L.retry_gate(recs, 1, cause, now=100.0, restart_count=1, job_id="B")["ok"]            # 30 s since the last record
    assert L.retry_gate(recs, 1, cause, now=700.0, restart_count=1, job_id="B")["ok"]
    # an earlier start of B that wrote its job_start: the restart is free, as Q item 7 says
    recs_b = recs + [{"kind": "job_start", "slurm_job": "B", "restart_count": 0, "retry": 1, "t_unix": 800.0}]
    g = L.retry_gate(recs_b, 1, cause, now=805.0, restart_count=1, job_id="B")
    assert g["ok"] and g["scheduler_restart"] is True and g["earlier_incarnations_with_job_start"] == [0]
    g = L.retry_gate(recs_b, 1, cause, now=805.0, restart_count=2, job_id="B")                       # restart 1 wrote nothing
    assert g["ok"] and g["scheduler_restart"] is True
