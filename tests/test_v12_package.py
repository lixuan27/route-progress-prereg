"""PREREG v1.2 (W1 node-local Python environment, W3 the v1.2 gate, W4 submitter fixes): local tests.

  W1  rl/rp_env.lock + rl/rp_stage_env.sh: a job reads its Python environment once, as one archive pinned by sha256,
      onto node-local disk; rl/rp_runlib.py plans it, rl/launch_rl.sh and cluster/sbatch/rp_g0_readout.sbatch run it
      before anything imports a package, and every later program of the job runs the staged interpreter.
  W3  cluster/rp_g0_submit.py prereg_v12_gate / prereg_gate / prereg_gate_label.
  W4  cluster/rp_g0_submit.py: retry_check on an unreadable sacct answer, --exclude-node with --retry-of.

No GPU, no cluster, no torch: the environment archive is a stand-in (two small trees, the "interpreter" is a shell
script), `timeout` / `nvidia-smi` / `squeue` are stand-ins on PATH. The launcher tests write under /tmp/rp_<job id>
(the launcher refuses any other scratch) and the registered wrapper test under /tmp/rp_readout_job<id>_env; both
are removed by the scripts' own exit handlers, which the tests check.

Run:  python3 -m pytest -q -p no:cacheprovider tests/test_v12_package.py; echo rc=$?
"""
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LROOT = os.path.abspath(os.path.join(HERE, ".."))
RL = os.path.join(LROOT, "rl")
for d in (RL, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

import rp_runlib as L          # noqa: E402
import test_rl_integration as TR      # noqa: E402  (fixtures only)
import test_o_package as TO           # noqa: E402
import test_readout_pipeline as TP    # noqa: E402

S = TO.S
B1E21, SMOKE, C_SMALL = TR.B1E21, TR.SMOKE, TO.C_SMALL
STAGE = os.path.join(RL, "rp_stage_env.sh")
GOOD_LOCK = {"format": "rp_env_lock_v1", "archive": "env/rp_env_test.tar", "sha256": "ab" * 32, "bytes": "20480",
             "members": "7", "unpacked_bytes": "4096", "python": "3.12.13"}


def lock_text(vals, head="# a comment line\n", order=None):
    return head + "".join(f"{k}={vals[k]}\n" for k in (order or vals))


# ------------------------------------------------------------------------------------------------
# 1. rl/rp_env.lock: read_env_lock
# ------------------------------------------------------------------------------------------------
def test_read_env_lock_accepts_exactly_the_seven_keys(tmp_path):
    p = tmp_path / "rp_env.lock"
    p.write_text(lock_text(GOOD_LOCK))
    got = L.read_env_lock(str(p))
    assert got == dict(GOOD_LOCK, bytes=20480, members=7, unpacked_bytes=4096)
    assert list(got) == list(L._LOCK_KEYS) and set(L._LOCK_KEYS) == set(GOOD_LOCK)
    assert all(isinstance(got[k], int) for k in ("bytes", "members", "unpacked_bytes"))
    # comment lines and empty lines are ignored, wherever they are; the order of the keys is free
    p.write_text("# first\n\n" + lock_text(GOOD_LOCK, head="", order=reversed(list(GOOD_LOCK))) + "# sha256=" + "0" * 64 + "\n\n")
    assert L.read_env_lock(str(p)) == got
    # the lock of the repository itself is of this form (its values are not looked at)
    assert set(L.read_env_lock(os.path.join(RL, L.ENV_LOCK_NAME))) == set(GOOD_LOCK)
    assert L.ENV_LOCK_NAME == "rp_env.lock" and L.ENV_SCRIPT == "rp_stage_env.sh"
    assert {"rp_stage_env.sh", "rp_env.lock"} <= set(L.NEW_FILES) and len(L.NEW_FILES + L.RECIPE_FILES) == 18


@pytest.mark.parametrize("key", list(GOOD_LOCK))
def test_read_env_lock_refuses_a_missing_or_a_repeated_key(tmp_path, key):
    p = tmp_path / "rp_env.lock"
    p.write_text(lock_text({k: v for k, v in GOOD_LOCK.items() if k != key}))
    with pytest.raises(ValueError, match=rf"needs exactly one {key}= line \(found 0\)"):
        L.read_env_lock(str(p))
    p.write_text(lock_text(GOOD_LOCK) + f"{key}={GOOD_LOCK[key]}\n")                # twice, even with the same value
    with pytest.raises(ValueError, match=rf"needs exactly one {key}= line \(found 2\)"):
        L.read_env_lock(str(p))


BAD_VALUES = [
    ("format", "rp_env_lock_v2"), ("format", ""),
    ("archive", "/abs/rp_env.tar"), ("archive", "env/../x.tar"), ("archive", "env/sub/x.tar"), ("archive", "env/x.tgz"),
    ("archive", "other/x.tar"), ("archive", "env/x y.tar"),
    ("sha256", "ab" * 31), ("sha256", "AB" * 32), ("sha256", "zz" * 32), ("sha256", "ab" * 32 + " "),
    ("bytes", "0"), ("bytes", "-1"), ("bytes", "1e3"), ("bytes", "012"), ("bytes", ""),
    ("members", "0"), ("members", "seven"),
    ("unpacked_bytes", "0"), ("unpacked_bytes", "4096.0"),
    ("python", "3.12"), ("python", "2.7.18"), ("python", "3.12.13rc1"), ("python", "python3.12.13"),
]


@pytest.mark.parametrize("key,value", BAD_VALUES, ids=[f"{k}={v!r}" for k, v in BAD_VALUES])
def test_read_env_lock_refuses_malformed_values(tmp_path, key, value):
    p = tmp_path / "rp_env.lock"
    p.write_text(lock_text(dict(GOOD_LOCK, **{key: value})))
    with pytest.raises(ValueError, match=f"{key}="):
        L.read_env_lock(str(p))


def test_read_env_lock_refuses_other_lines(tmp_path):
    p = tmp_path / "rp_env.lock"
    p.write_text(lock_text(GOOD_LOCK) + "a line without the sign\n")
    with pytest.raises(ValueError, match="line without '='"):
        L.read_env_lock(str(p))
    p.write_text(lock_text(GOOD_LOCK).replace("sha256=", " sha256="))               # an indented key is another key
    with pytest.raises(ValueError, match=r"needs exactly one sha256= line \(found 0\)"):
        L.read_env_lock(str(p))
    p.write_text(lock_text(GOOD_LOCK).replace("bytes=20480", "bytes = 20480"))
    with pytest.raises(ValueError):
        L.read_env_lock(str(p))
    with pytest.raises(OSError):
        L.read_env_lock(str(tmp_path / "no_such.lock"))


# ------------------------------------------------------------------------------------------------
# 2. the launch plan
# ------------------------------------------------------------------------------------------------
def test_plan_without_filesystem_names_the_staged_interpreter(tmp_path):
    p = L.plan_launch(B1E21, "x1", 1, job_id="600123", check_fs=False, job_name="")
    staged = "/tmp/rp_600123/env/venv/bin/python"
    assert p["cmd"][0] == staged and p["preflight"][:3] == ["timeout", "45", staged]
    assert p["cmd"][1] == L.RP_ROOT_DEFAULT + "/rl/rp_trainer.py" and p["preflight"][3] == L.RP_ROOT_DEFAULT + "/rl/rp_preflight.py"
    es = p["env_stage"]
    assert set(es) == {"lock", "lock_sha256", "archive", "sha256", "bytes", "unpacked_bytes", "python_version", "dest",
                       "python", "script", "timeout_s", "exit_code", "shared_python", "rule",
                       "reserve_gb", "scratch_need_gb", "scratch_space_checked"}
    # the room the staging script leaves for the job's own caches; nothing was measured without the file system
    assert es["reserve_gb"] == int(L.NODE_CACHE_MIN_GB) == 8 and es["scratch_space_checked"] is False
    assert es["dest"] == "/tmp/rp_600123/env" == os.path.join(p["local_scratch"], L.ENV_DIRNAME) and es["python"] == staged
    assert es["lock"] == L.RP_ROOT_DEFAULT + "/rl/rp_env.lock" and es["script"] == L.RP_ROOT_DEFAULT + "/rl/rp_stage_env.sh"
    assert es["timeout_s"] == L.ENV_STAGE_TIMEOUT_S == 1200.0 and es["exit_code"] == L.ENV_STAGE_EXIT == 8
    assert es["shared_python"] == L.RP_ROOT_DEFAULT + "/.venv/bin/python" and es["shared_python"] not in p["cmd"] + p["preflight"]
    assert "PREREG v1.2 W1" in es["rule"]
    if not os.path.exists(es["lock"]):                  # no lock at the default root on this machine: nothing to read
        assert [es[k] for k in ("lock_sha256", "archive", "sha256", "bytes", "unpacked_bytes", "python_version")] == [None] * 6
    # the staging directory is one of the node caches of the job: under the scratch the exit trap removes
    assert all(p["env"][k].startswith(p["local_scratch"] + "/") for k in ("TMPDIR", "RAY_TMPDIR", "VLLM_CACHE_ROOT"))
    sh = L.plan_to_shell(p).splitlines()
    for line in ("RP_ENV_DEST=/tmp/rp_600123/env", "RP_ENV_PY=" + staged, "RP_ENV_LOCK=" + es["lock"],
                 "RP_ENV_SCRIPT=" + es["script"], "RP_ENV_STAGE_TIMEOUT_S=1200", "RP_ENV_STAGE_EXIT=8", "RP_ENV_RESERVE_GB=8"):
        assert line in sh, line
    assert [l for l in sh if l.startswith("RP_CMD=(")][0].startswith(f"RP_CMD=({staged} ")
    assert [l for l in sh if l.startswith("RP_PREFLIGHT=(")][0].startswith(f"RP_PREFLIGHT=(timeout 45 {staged} ")
    # a restart of the job by the scheduler stages into its own scratch
    q = L.plan_launch(B1E21, job_id="600123", check_fs=False, job_name="", restart_count=2)
    assert q["env_stage"]["dest"] == "/tmp/rp_600123_r2/env" and q["cmd"][0] == "/tmp/rp_600123_r2/env/venv/bin/python"
    # an engineering run takes the same path
    e = L.plan_launch(SMOKE, eng="v12", job_id="9", check_fs=False, job_name="")
    assert e["cmd"][0] == e["preflight"][2] == "/tmp/rp_9/env/venv/bin/python"
    # a root with a lock: its values are in the plan also without the file system checks (the archive is not looked at)
    root, models = TR.fake_root(tmp_path)
    lock = L.read_env_lock(os.path.join(root, "rl", L.ENV_LOCK_NAME))
    os.remove(os.path.join(root, lock["archive"]))
    r = L.plan_launch(B1E21, job_id="5", check_fs=False, job_name="", root=root, model_root=models)["env_stage"]
    assert r["archive"] == os.path.join(root, lock["archive"]) and r["sha256"] == lock["sha256"] and r["bytes"] == lock["bytes"]
    assert r["unpacked_bytes"] == lock["unpacked_bytes"] and r["python_version"] == TR.ENV_PYTHON_VERSION
    assert r["lock_sha256"] == L.sha256_file(r["lock"]) and r["script"] == os.path.join(root, "rl", "rp_stage_env.sh")
    with open(r["lock"], "a") as f:
        f.write("python=3.12.13\n")
    with pytest.raises(RuntimeError, match=r"launch refused: environment lock: .*needs exactly one python= line \(found 2\)"):
        L.plan_launch(B1E21, job_id="5", check_fs=False, job_name="", root=root, model_root=models)


def test_plan_with_filesystem_checks_the_lock_and_the_archive(tmp_path, monkeypatch):
    root, models = TR.fake_root(tmp_path)
    cache = tmp_path / "node"
    os.makedirs(cache)
    kw = dict(root=root, model_root=models, cache_candidates=(str(cache),), job_name="")
    lock_path = os.path.join(root, "rl", L.ENV_LOCK_NAME)
    lock = L.read_env_lock(lock_path)
    archive = os.path.join(root, lock["archive"])
    p = L.plan_launch(B1E21, job_id="1", **kw)
    staged = f"{cache}/rp_1/env/venv/bin/python"
    assert p["cmd"][0] == staged == p["preflight"][2] == p["env_stage"]["python"] and p["local_scratch"] == f"{cache}/rp_1"
    es = p["env_stage"]
    assert es["archive"] == archive and es["bytes"] == os.path.getsize(archive) and es["sha256"] == L.sha256_file(archive)
    assert es["lock"] == lock_path and es["lock_sha256"] == L.sha256_file(lock_path) and es["dest"] == f"{cache}/rp_1/env"
    assert es["unpacked_bytes"] == lock["unpacked_bytes"] and es["python_version"] == TR.ENV_PYTHON_VERSION
    assert es["shared_python"] == os.path.join(root, ".venv", "bin", "python")
    assert not os.path.exists(f"{cache}/rp_1")                                      # planning creates nothing
    # the lock is one of the listed files: a changed lock is a listing mismatch for the launcher
    assert L.verify_sums(os.path.join(root, "rl", L.SUMS_NAME)) == {"ok": True, "n": 18, "bad": []}
    # ---- the node must have room for the caches AND the unpacked environment (+ the staging margin)
    asked = []

    def fake_cache_root(job_id, candidates=None, min_free_gb=None):
        asked.append((job_id, tuple(candidates), min_free_gb))
        return f"{cache}/rp_{job_id}"
    monkeypatch.setattr(L, "local_cache_root", fake_cache_root)
    L.plan_launch(B1E21, job_id="1", **kw)
    assert asked[-1][:2] == ("1", (str(cache),))
    assert asked[-1][2] == pytest.approx(L.NODE_CACHE_MIN_GB + lock["unpacked_bytes"] / 2 ** 30 + L.ENV_STAGE_MARGIN_GB)
    big = dict(lock, unpacked_bytes=3 * 2 ** 30)
    TR.write_env_lock(root, big["archive"], big["sha256"], big["bytes"], big["members"], big["unpacked_bytes"])
    L.plan_launch(B1E21, job_id="1", **kw)
    assert asked[-1][2] == pytest.approx(8.0 + 3.0 + 2.0) and (L.NODE_CACHE_MIN_GB, L.ENV_STAGE_MARGIN_GB) == (8.0, 2.0)
    es3 = L.plan_launch(B1E21, job_id="1", **kw)["env_stage"]
    assert es3["scratch_need_gb"] == 13.0 and es3["scratch_space_checked"] is True and es3["reserve_gb"] == 8
    # space_check=False (the launcher's dry run on a CPU node): the scratch path is chosen, no room is required
    es0 = L.plan_launch(B1E21, job_id="1", space_check=False, **kw)["env_stage"]
    assert asked[-1] == ("1", (str(cache),), 0.0)
    assert es0["scratch_space_checked"] is False and es0["scratch_need_gb"] == 13.0 and es0["dest"] == es3["dest"]
    n = len(asked)
    L.plan_launch(B1E21, job_id="1", check_fs=False, **kw)                           # no file system check: /tmp is assumed
    assert len(asked) == n
    monkeypatch.undo()
    # the real rule on a real directory: an environment that cannot fit leaves no candidate
    huge = dict(lock, unpacked_bytes=10 ** 18)
    TR.write_env_lock(root, huge["archive"], huge["sha256"], huge["bytes"], huge["members"], huge["unpacked_bytes"])
    with pytest.raises(RuntimeError, match="no writable node-local directory"):
        L.plan_launch(B1E21, job_id="1", **kw)
    assert L.plan_launch(B1E21, job_id="1", space_check=False, **kw)["local_scratch"] == f"{cache}/rp_1"
    with pytest.raises(RuntimeError, match="no writable node-local directory"):      # still a writable directory
        L.plan_launch(B1E21, job_id="1", space_check=False, **dict(kw, cache_candidates=(str(tmp_path / "absent"),)))
    assert L.local_cache_root("7", candidates=(str(cache),), min_free_gb=0.001) == f"{cache}/rp_7"
    TR.write_env_lock(root, lock["archive"], lock["sha256"], lock["bytes"], lock["members"], lock["unpacked_bytes"])
    assert L.plan_launch(B1E21, job_id="1", **kw)["cmd"][0] == staged
    # ---- refusals
    with open(archive, "ab") as f:
        f.write(b"\0" * 512)
    with pytest.raises(RuntimeError, match=rf"launch refused: environment archive .*: {lock['bytes'] + 512} bytes, the lock says {lock['bytes']}"):
        L.plan_launch(B1E21, job_id="1", **kw)
    os.remove(archive)
    with pytest.raises(RuntimeError, match="launch refused: environment archive .*rp_env_test.tar: missing"):
        L.plan_launch(B1E21, job_id="1", **kw)
    os.makedirs(archive)                                                             # a directory is not the archive
    with pytest.raises(RuntimeError, match="environment archive .*: missing"):
        L.plan_launch(B1E21, job_id="1", **kw)
    for text, why in ((lock_text(dict(GOOD_LOCK, sha256="short")), "sha256="),
                      (lock_text({k: v for k, v in GOOD_LOCK.items() if k != "archive"}), "needs exactly one archive= line"),
                      ("", "needs exactly one format= line")):
        open(lock_path, "w").write(text)
        with pytest.raises(RuntimeError, match="launch refused: environment lock: .*" + why):
            L.plan_launch(B1E21, job_id="1", **kw)
    os.remove(lock_path)
    with pytest.raises(RuntimeError, match="launch refused: environment lock: "):   # with the file system: a lock is required
        L.plan_launch(B1E21, job_id="1", **kw)
    # the refusal is listed with the others, not instead of them
    os.makedirs(p["dirs"]["checkpoints"])
    with pytest.raises(RuntimeError, match=r"without a continuity record.* \| environment lock: "):
        L.plan_launch(B1E21, job_id="1", **kw)


def test_launcher_dry_run_shows_the_staging_and_creates_nothing(tmp_path):
    root, models = TR.fake_root(tmp_path)
    r = TR.launcher(root, ["--base", B1E21, "--model-root", models, "--dry-run"], {"SLURM_JOB_ID": "4243"})
    assert r.returncode == 0 and "RP_DRY_RUN_OK" in r.stdout, r.stderr + r.stdout
    line = [l for l in r.stdout.splitlines() if l.startswith("-- env stage:")][0]
    assert f"{root}/rl/rp_stage_env.sh --lock {root}/rl/rp_env.lock -> " in line and "/rp_4243/env (budget 1200 s, exit code 8)" in line
    assert line.endswith("/rp_4243/env/venv/bin/python") and '"env_stage"' in r.stdout
    assert "/rp_4243/env/venv/bin/python" in [l for l in r.stdout.splitlines() if l.startswith("-- preflight:")][0]
    assert "rl/SHA256SUMS.rl ok n=18" in r.stdout
    assert not os.path.exists("/tmp/rp_4243/env") and not os.path.exists(os.path.join(root, "runs"))
    # the dry run plans without the free-space requirement (it runs on a CPU node): an environment far larger than
    # this machine's disk is planned by --dry-run, and refused by the planner of a real job
    assert '"scratch_space_checked": false' in r.stdout
    root3, models3 = TR.fake_root(tmp_path / "third")
    lk = L.read_env_lock(os.path.join(root3, "rl", L.ENV_LOCK_NAME))
    TR.write_env_lock(root3, lk["archive"], lk["sha256"], lk["bytes"], lk["members"], 10 ** 18)
    open(os.path.join(root3, "rl", L.SUMS_NAME), "w").write(TR.fake_listing(root3))
    r3 = TR.launcher(root3, ["--base", B1E21, "--model-root", models3, "--dry-run"])
    assert r3.returncode == 0 and "RP_DRY_RUN_OK" in r3.stdout and '"scratch_space_checked": false' in r3.stdout, r3.stderr
    plan_cmd = [sys.executable, "-I", os.path.join(root3, "rl", "rp_runlib.py"), "plan", "--base", B1E21, "--model-root", models3,
                "--root", root3, "--job-id", "77", "--format", "shell"]
    r3 = subprocess.run(plan_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert r3.returncode != 0 and "no writable node-local directory" in r3.stderr
    r3 = subprocess.run(plan_cmd + ["--no-space-check"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert r3.returncode == 0 and "RP_ENV_RESERVE_GB=8" in r3.stdout.splitlines(), r3.stderr
    src = open(os.path.join(RL, "launch_rl.sh")).read()
    assert 'SPACE_ARGS=(); [ "$DRY" = 1 ] && SPACE_ARGS=(--no-space-check)' in src
    # --help prints the whole header comment, and nothing else
    h = TR.launcher(root, ["--help"])
    assert h.returncode == 0 and all(l.startswith("#") for l in h.stdout.splitlines()) and h.stdout.count("\n") > 40
    assert "# Exit codes:" in h.stdout and "8 environment staging failed or timed out" in h.stdout and "set -u" not in h.stdout
    # a lock that is not the listed one refuses the launch before the plan
    with open(os.path.join(root, "rl", L.ENV_LOCK_NAME), "a") as f:
        f.write("# edited\n")
    r = TR.launcher(root, ["--base", B1E21, "--model-root", models, "--dry-run"])
    assert r.returncode == 4 and "differ from rl/SHA256SUMS.rl" in r.stderr and "rp_env.lock" in r.stderr + r.stdout
    # an archive that is not there refuses the plan
    root2, models2 = TR.fake_root(tmp_path / "second")
    os.remove(os.path.join(root2, "env", "rp_env_test.tar"))
    r = TR.launcher(root2, ["--base", B1E21, "--model-root", models2, "--dry-run"])
    assert r.returncode == 4 and "environment archive" in r.stderr and "missing" in r.stderr


# ------------------------------------------------------------------------------------------------
# 3. rl/rp_stage_env.sh on a stand-in archive
# ------------------------------------------------------------------------------------------------
OK_SHIM = """#!/bin/bash
case "$*" in *find_spec*) echo '{"ok": true, "fake": true}'; exit 0 ;; esac
echo "shim $*"
"""
BAD_SHIM = """#!/bin/bash
case "$*" in *find_spec*) echo '{"ok": false, "problems": ["torch is not found in the staged venv"]}'; exit 1 ;; esac
echo "shim $*"
"""


def env_root(tmp_path, shim=OK_SHIM, name="R", **kw):
    """A root with rl/rp_env.lock and env/rp_env_test.tar. Returns (root, lock path, archive path, a free dest)."""
    root = str(tmp_path / name)
    os.makedirs(os.path.join(root, "rl"))
    lock = TR.make_fake_env(root, shim, **kw)
    return root, lock, os.path.join(root, "env", "rp_env_test.tar"), str(tmp_path / name / "node" / "scratch" / "env")


def stage(*args):
    return subprocess.run(["bash", STAGE] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, timeout=120)


def left_behind(dest):
    """<dest> and the script's work directory <dest>.stage (the FIFO and the stream's sha256)."""
    return [p for p in (dest, dest + ".stage", dest + ".fifo", dest + ".sha256") if os.path.lexists(p)]


def relock(lock, **changes):
    """Rewrite single values of a lock."""
    vals = L.read_env_lock(lock)
    vals.update(changes)
    open(lock, "w").write(lock_text(vals))


def test_stage_env_script_is_valid_bash_and_states_its_exit_codes():
    assert subprocess.call(["bash", "-n", STAGE]) == 0
    src = open(STAGE).read()
    for piece in ("0 staged; 2 bad call", "3 archive missing / unreadable / sha256 differs", "4 <dest> exists or not enough free space",
                  "5 extraction failed", "6 the staged interpreter fails", "importlib.util.find_spec", '"$DEST/venv/bin/python" -I -c'):
        assert piece in src, piece


def test_stage_env_stages_relinks_and_reports(tmp_path):
    root, lock, archive, dest = env_root(tmp_path)
    report = str(tmp_path / "stage_env.json")
    r = stage("--lock", lock, "--root", root, "--dest", dest, "--report", report)
    assert r.returncode == 0, r.stdout + r.stderr
    # the two places that named the shared file system
    link = os.path.join(dest, "venv", "bin", "python")
    assert os.path.islink(link) and os.readlink(link) == "../../python/bin/python3.12"            # relative: inside <dest>
    assert os.path.realpath(link) == os.path.realpath(os.path.join(dest, "python", "bin", "python3.12"))
    cfg = open(os.path.join(dest, "venv", "pyvenv.cfg")).read().splitlines()
    assert [l for l in cfg if l.startswith("home")] == [f"home = {dest}/python/bin"]
    assert f"version = {TR.ENV_PYTHON_VERSION}" in cfg and len(cfg) == 2                           # the other lines are kept
    assert not os.path.exists(os.path.join(dest, "venv", "pyvenv.cfg.new"))
    assert sorted(os.listdir(dest)) == ["python", "venv"]
    # the staged interpreter runs from the destination
    out = subprocess.run([link, "-c", "pass"], stdout=subprocess.PIPE, universal_newlines=True).stdout
    assert out.strip() == "shim -c pass"
    # the record: one line on stdout, the same object in --report
    lines = [l for l in r.stdout.splitlines() if l.startswith("RP_ENV_STAGED ")]
    assert len(lines) == 1 and r.stdout.splitlines()[-1] == lines[0]
    rec = json.loads(lines[0][len("RP_ENV_STAGED "):])
    assert rec == json.load(open(report))
    assert rec["dest"] == dest and rec["archive"] == archive and rec["archive_bytes"] == os.path.getsize(archive)
    assert rec["sha256"] == L.sha256_file(archive) and rec["sha256_ok"] is True and rec["python"] == TR.ENV_PYTHON_VERSION
    assert rec["python_exe"] == link and rec["free_kb_before"] > 2 * 1024 * 1024 and rec["staged_kb"] >= 0
    assert set(rec) == {"dest", "archive", "archive_bytes", "sha256", "sha256_ok", "python", "python_exe", "host", "fs_type",
                        "free_kb_before", "staged_kb", "seconds_read_extract", "seconds_check", "finished"}
    assert "staged interpreter check rc=0" in r.stdout and '"fake": true' in r.stdout
    assert left_behind(dest) == [dest]                                                # the work directory is gone
    # the archive and the lock were only read
    assert L.read_env_lock(lock)["sha256"] == L.sha256_file(archive)
    # a second staging into the same place is refused and leaves the first alone (exit 4)
    r2 = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r2.returncode == 4 and "RP_ENV_STAGE_REFUSED: the destination" in r2.stderr and "exists already" in r2.stderr
    assert os.path.islink(link) and "RP_ENV_STAGED" not in r2.stdout
    # a trailing slash names the same destination; without --report only the line is written
    dest2 = dest + "2"
    r3 = stage("--lock", lock, "--root", root + "/", "--dest", dest2 + "/")
    assert r3.returncode == 0 and json.loads(r3.stdout.splitlines()[-1].split(" ", 1)[1])["dest"] == dest2, r3.stdout + r3.stderr


def test_stage_env_build_form_takes_archive_sha_and_version(tmp_path):
    root, lock, archive, dest = env_root(tmp_path)
    sha = L.sha256_file(archive)
    r = stage("--archive", archive, "--sha256", sha, "--python-version", TR.ENV_PYTHON_VERSION, "--dest", dest)
    assert r.returncode == 0 and "RP_ENV_STAGED" in r.stdout, r.stdout + r.stderr
    assert os.readlink(os.path.join(dest, "venv", "bin", "python")) == "../../python/bin/python3.12"
    for args in (["--archive", archive, "--sha256", sha], ["--archive", archive, "--python-version", "3.12.13"],
                 ["--sha256", sha, "--python-version", "3.12.13"],
                 ["--lock", lock, "--root", root, "--archive", archive], ["--lock", lock, "--root", root, "--sha256", sha]):
        r = stage(*args, "--dest", dest + "x")
        assert r.returncode == 2 and "RP_ENV_STAGE_REFUSED" in r.stderr and left_behind(dest + "x") == [], args


def test_stage_env_exit_3_archive_missing_wrong_size_or_wrong_sha256(tmp_path):
    root, lock, archive, dest = env_root(tmp_path)
    good = L.read_env_lock(lock)
    # the stream's sha256 differs from the pinned one: nothing half-staged stays
    relock(lock, sha256="0" * 64)
    r = stage("--lock", lock, "--root", root, "--dest", dest, "--report", str(tmp_path / "rep.json"))
    assert r.returncode == 3 and f"the archive's sha256 is {good['sha256']}, pinned {'0' * 64}" in r.stderr, r.stdout + r.stderr
    assert left_behind(dest) == [] and not os.path.exists(tmp_path / "rep.json") and "RP_ENV_STAGED" not in r.stdout
    assert os.path.isdir(os.path.dirname(dest))                                       # only <dest> itself is removed
    # same size, other bytes (what a damaged copy looks like to the planner)
    relock(lock, sha256=good["sha256"])
    data = bytearray(open(archive, "rb").read())
    data[600] ^= 0xFF
    open(archive, "wb").write(bytes(data))
    assert os.path.getsize(archive) == good["bytes"]
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 3 and "pinned " + good["sha256"] in r.stderr and left_behind(dest) == []
    # another size than the lock says: refused before anything is created
    relock(lock, bytes=good["bytes"] + 1)
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 3 and f"has {good['bytes']} bytes, the lock says {good['bytes'] + 1}" in r.stderr and left_behind(dest) == []
    # no archive
    relock(lock, bytes=good["bytes"])
    os.remove(archive)
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 3 and "is missing or unreadable" in r.stderr and left_behind(dest) == []
    os.makedirs(archive)                                                              # a directory of that name
    assert stage("--lock", lock, "--root", root, "--dest", dest).returncode == 3
    r = stage("--archive", str(tmp_path / "nope.tar"), "--sha256", "0" * 64, "--python-version", "3.12.13", "--dest", dest)
    assert r.returncode == 3 and left_behind(dest) == []


def test_stage_env_exit_4_destination_exists_or_no_room(tmp_path):
    root, lock, archive, dest = env_root(tmp_path)
    os.makedirs(dest)
    open(os.path.join(dest, "keep"), "w").write("x")
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 4 and "exists already" in r.stderr and os.listdir(dest) == ["keep"]       # never touched
    shutil.rmtree(dest)
    open(dest, "w").write("a file of that name")
    assert stage("--lock", lock, "--root", root, "--dest", dest).returncode == 4 and os.path.isfile(dest)
    os.remove(dest)
    # not enough free space for the unpacked size + 2 GiB: nothing is created
    relock(lock, unpacked_bytes=10 ** 18)
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 4 and "KiB free, staging needs" in r.stderr and "(unpacked size + 2 GiB + reserve 0 GiB)" in r.stderr
    need = int(r.stderr.split("staging needs ")[1].split()[0])
    assert need == 10 ** 18 // 1024 + 2 * 1024 * 1024 and left_behind(dest) == []
    # --reserve-gb G: room kept for the job's own caches on top (the launcher and the wrapper pass 8)
    relock(lock, unpacked_bytes=4096)
    r = stage("--lock", lock, "--root", root, "--dest", dest, "--reserve-gb", "900000000")
    assert r.returncode == 4 and "+ reserve 900000000 GiB)" in r.stderr and left_behind(dest) == []
    assert int(r.stderr.split("staging needs ")[1].split()[0]) == 4096 // 1024 + (2 + 900000000) * 1024 * 1024
    for bad in ("8.5", "-1", "x", ""):
        r = stage("--lock", lock, "--root", root, "--dest", dest, "--reserve-gb", bad)
        assert r.returncode == 2 and "--reserve-gb must be a whole number of GiB" in r.stderr and left_behind(dest) == [], bad
    # a work directory left by something else: refused, both left alone
    os.makedirs(dest + ".stage")
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 4 and "the work directory" in r.stderr and left_behind(dest) == [dest + ".stage"]
    os.rmdir(dest + ".stage")
    r = stage("--lock", lock, "--root", root, "--dest", dest, "--reserve-gb", "0")
    assert r.returncode == 0 and left_behind(dest) == [dest], r.stderr
    shutil.rmtree(dest)
    # a parent that cannot be created
    blocker = str(tmp_path / "blocker")
    open(blocker, "w").write("x")
    r = stage("--lock", lock, "--root", root, "--dest", os.path.join(blocker, "sub", "env"))
    assert r.returncode == 4 and "cannot create" in r.stderr


BAD_CALLS = [
    ("no_dest", lambda lock, root, dest: ["--lock", lock, "--root", root], "--dest is required"),
    ("relative_dest", lambda lock, root, dest: ["--lock", lock, "--root", root, "--dest", "relative/env"], "absolute path"),
    ("no_root", lambda lock, root, dest: ["--lock", lock, "--dest", dest], "--lock needs --root"),
    ("unknown_argument", lambda lock, root, dest: ["--lock", lock, "--root", root, "--dest", dest, "--force"], "unknown argument --force"),
    ("value_missing", lambda lock, root, dest: ["--lock", lock, "--root", root, "--dest"], "--dest needs a value"),
    ("no_lock_file", lambda lock, root, dest: ["--lock", lock + ".none", "--root", root, "--dest", dest], "cannot read the lock"),
    ("nothing", lambda lock, root, dest: ["--dest", dest], "give --lock and --root, or --archive"),
]


@pytest.mark.parametrize("case", BAD_CALLS, ids=[c[0] for c in BAD_CALLS])
def test_stage_env_exit_2_bad_call(tmp_path, case):
    root, lock, archive, dest = env_root(tmp_path)
    r = stage(*case[1](lock, root, dest))
    assert r.returncode == 2 and "RP_ENV_STAGE_REFUSED" in r.stderr and case[2] in r.stderr, r.stderr
    assert left_behind(dest) == [] and r.stdout == ""


BAD_LOCKS = [
    ("format_unknown", lambda t: t.replace("format=rp_env_lock_v1", "format=rp_env_lock_v0"), "unknown lock format"),
    ("format_missing", lambda t: t.replace("format=rp_env_lock_v1\n", ""), "no single format= line"),
    ("archive_missing", lambda t: "".join(l for l in t.splitlines(True) if not l.startswith("archive=")), "no single archive= line"),
    ("sha256_twice", lambda t: t + "sha256=" + "1" * 64 + "\n", "no single sha256= line"),
    ("python_twice", lambda t: t + "python=3.12.13\n", "no single python= line"),
    ("unpacked_missing", lambda t: "".join(l for l in t.splitlines(True) if not l.startswith("unpacked_bytes=")), "no single unpacked_bytes= line"),
    ("bytes_missing", lambda t: "".join(l for l in t.splitlines(True) if not l.startswith("bytes=")), "no single bytes= line"),
    ("bytes_not_a_number", lambda t: t.replace("\nbytes=", "\nbytes=x"), "bytes= is not a number"),
    ("archive_absolute", lambda t: t.replace("archive=env/", "archive=/env/"), "relative to the root"),
    ("archive_dotdot", lambda t: t.replace("archive=env/", "archive=env/../env/"), "relative to the root"),
    ("sha256_upper_case", lambda t: t.replace("sha256=", "sha256=AB").replace("\nbytes", "\nbytes"), "64 lower-case hex digits"),
    ("python_two_parts", lambda t: t.replace("python=3.12.13", "python=3.12"), "is not x.y.z"),
    ("unpacked_not_a_number", lambda t: t.replace("unpacked_bytes=", "unpacked_bytes=n"), "unpacked_bytes= is not a number"),
    ("empty", lambda t: "", "no single format= line"),
]


@pytest.mark.parametrize("case", BAD_LOCKS, ids=[c[0] for c in BAD_LOCKS])
def test_stage_env_exit_2_bad_lock(tmp_path, case):
    root, lock, archive, dest = env_root(tmp_path)
    text = case[1](open(lock).read())
    open(lock, "w").write(text)
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 2 and case[2] in r.stderr, r.stderr
    assert left_behind(dest) == [] and not os.path.exists(os.path.dirname(dest))      # refused before anything is created
    # the planner refuses the same lock (one rule, two readers)
    with pytest.raises(ValueError):
        L.read_env_lock(lock)


WRONG_ARCHIVES = [
    ("second_tree_has_another_name", dict(top=("python", "venv2")), "must hold exactly python/ and venv/"),
    ("first_tree_has_another_name", dict(top=("cpython", "venv")), "must hold exactly python/ and venv/"),
    ("no_home_line", dict(cfg="include-system-site-packages = false\n"), "exactly one home line"),
    ("two_home_lines", dict(cfg="home = /a\nhome = /b\n"), "exactly one home line"),
]


@pytest.mark.parametrize("case", WRONG_ARCHIVES, ids=[c[0] for c in WRONG_ARCHIVES])
def test_stage_env_exit_5_wrong_archive_layout(tmp_path, case):
    root, lock, archive, dest = env_root(tmp_path, **case[1])
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 5 and case[2] in r.stderr, r.stdout + r.stderr
    assert left_behind(dest) == [] and "RP_ENV_STAGED" not in r.stdout


def test_stage_env_exit_5_other_interpreter_extra_entry_or_no_archive_at_all(tmp_path):
    # the archive holds python3.11, the lock pins 3.12.13
    root, lock, archive, dest = env_root(tmp_path, python="3.11.9")
    relock(lock, python="3.12.13")
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 5 and "no interpreter python/bin/python3.12 in the archive" in r.stderr and left_behind(dest) == []
    # a third top-level entry
    import io
    import tarfile
    root, lock, archive, dest = env_root(tmp_path, name="R2")
    with tarfile.open(archive, "a") as tf:
        ti = tarfile.TarInfo("README")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"x\n"))
    relock(lock, sha256=L.sha256_file(archive), bytes=os.path.getsize(archive))
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 5 and "holds: README python venv" in r.stderr and left_behind(dest) == []
    # the pinned bytes are not a tar archive: the sha256 agrees, the extraction fails
    root, lock, archive, dest = env_root(tmp_path, name="R3")
    open(archive, "wb").write(b"this is not a tar archive\n" * 40)
    relock(lock, sha256=L.sha256_file(archive), bytes=os.path.getsize(archive))
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 5 and "tar -x failed" in r.stderr and left_behind(dest) == [], r.stdout + r.stderr


@pytest.mark.parametrize("tee_rc,want,piece", [(141, 5, "tar -x stopped before the end of the archive (tar rc=2, tee rc=141)"),
                                              (1, 3, "failed (tee rc=1)"), (2, 3, "failed (tee rc=2)")])
def test_stage_env_tells_a_tar_that_stopped_early_from_a_read_failure(tmp_path, tee_rc, want, piece):
    """tee ended by SIGPIPE (141) means tar stopped reading: an extraction failure (5), whatever the sha256 of the
    part that was read. Any other tee failure is a read failure (3). Stand-ins on PATH: a `tar` that reads nothing
    and a `tee` that copies everything and then ends with the wanted status."""
    root, lock, archive, dest = env_root(tmp_path)
    bindir = tmp_path / "bin"
    os.makedirs(bindir)
    real_tee = shutil.which("tee")
    (bindir / "tar").write_text("#!/bin/bash\nexit 2\n")
    (bindir / "tee").write_text(f'#!/bin/bash\n{real_tee} "$@" 2>/dev/null\nexit {tee_rc}\n')
    for name in ("tar", "tee"):
        os.chmod(bindir / name, 0o755)
    r = subprocess.run(["bash", STAGE, "--lock", lock, "--root", root, "--dest", dest],
                       env=dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}"),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
    assert r.returncode == want and piece in r.stderr, r.stdout + r.stderr
    assert f"tee rc={tee_rc} tar rc=2" in r.stdout and left_behind(dest) == [] and "RP_ENV_STAGED" not in r.stdout


def test_stage_env_exit_6_the_staged_interpreter_fails_its_check(tmp_path):
    root, lock, archive, dest = env_root(tmp_path, shim=BAD_SHIM)
    report = str(tmp_path / "rep.json")
    r = stage("--lock", lock, "--root", root, "--dest", dest, "--report", report)
    assert r.returncode == 6 and "the staged interpreter does not run from" in r.stderr and "(rc=1)" in r.stderr, r.stdout + r.stderr
    assert "staged interpreter check rc=1" in r.stdout and "torch is not found in the staged venv" in r.stdout
    assert left_behind(dest) == [] and not os.path.exists(report) and "RP_ENV_STAGED" not in r.stdout
    # an interpreter that cannot be executed at all
    root, lock, archive, dest = env_root(tmp_path, shim="#!/no/such/interpreter\n", name="R2")
    r = stage("--lock", lock, "--root", root, "--dest", dest)
    assert r.returncode == 6 and left_behind(dest) == []


# ------------------------------------------------------------------------------------------------
# 4. rl/launch_rl.sh: staging before the preflight
# ------------------------------------------------------------------------------------------------
def scratch_of(job):
    return f"/tmp/rp_{job}"


def test_launcher_stages_then_runs_everything_with_the_staged_interpreter(tmp_path):
    root, models, env, util = TR.fake_gpu_root(tmp_path)
    by = tmp_path / "ran_by.txt"
    # every program the staged interpreter is asked to run leaves its own path ($0) and what it was asked for
    TR.restage_fake_env(root, tmp_path, 'case "$*" in\n'
                        f'  *rp_trainer.py*) echo "trainer $0" >> {by} ;;\n  *rp_preflight.py*) echo "preflight $0" >> {by} ;;\n'
                        f'  *rp_runlib.py*) echo "runlib $0 $3" >> {by} ;;\nesac')
    job = f"v12a{os.getpid()}"
    staged = f"{scratch_of(job)}/env/venv/bin/python"
    # "busy": the trainer writes records for 2 s and ends with 0 (long enough for the watchdog to be started)
    r = TR.start_job(root, models, env, "busy", job, ["--watchdog-s", "30"], {"FAKE_BUSY_S": "2"}, label="v12a")
    out, err = r.communicate(timeout=120)
    jd = TR.job_dir_of(root, job, "v12a")
    assert r.returncode == 0 and "trainer end rc=0" in out and "watchdog pid=" in out, out + err
    # the staging record and its log are in the job directory; the log is echoed
    rec = json.load(open(os.path.join(jd, "stage_env.json")))
    assert rec["dest"] == f"{scratch_of(job)}/env" and rec["python_exe"] == staged and rec["sha256_ok"] is True
    assert rec["archive"] == os.path.join(root, "env", "rp_env_test.tar")
    log = open(os.path.join(jd, "stage_env.log")).read()
    assert "RP_ENV_STAGED " in log and log in out
    # order: staging, then the preflight, then the trainer
    assert out.index("-- environment staging") < out.index("RP_ENV_STAGED") < out.index("-- preflight (45 s budget)") < out.index("-- trainer start")
    assert "(budget 1200 s)" in out and "RP_ENV_STAGE_FAILED" not in err
    plan = json.load(open(os.path.join(jd, "launch_plan.json")))
    assert plan["cmd"][0] == staged == plan["preflight"][2] == plan["env_stage"]["python"]
    assert json.load(open(os.path.join(jd, "preflight.json"))) == {"ok": True, "fake": True}
    ran = open(by).read().splitlines()
    assert "preflight " + staged in ran and ran.count("trainer " + staged) == 2          # the start line, then the trainer itself
    assert ran.index("preflight " + staged) < ran.index("trainer " + staged)
    # the watchdog and the tail (continuity check, timing report) run the staged interpreter as well
    assert {l.split()[2] for l in ran if l.startswith("runlib ")} == {"watchdog", "check", "timing"}
    assert all(l.split()[1] == staged for l in ran)
    assert os.path.exists(os.path.join(jd, "timing.json")) and os.path.exists(os.path.join(jd, "continuity_check.json"))
    assert f"RP_ENV_PY={staged}" not in open(os.path.join(jd, "env.txt")).read()         # launcher variables are not exported
    assert not os.path.exists(scratch_of(job))                                           # removed with the node scratch


def test_launcher_ends_with_8_when_staging_fails_and_starts_nothing(tmp_path):
    root, models, env, util = TR.fake_gpu_root(tmp_path)
    archive = os.path.join(root, "env", "rp_env_test.tar")
    data = bytearray(open(archive, "rb").read())
    data[600] ^= 0xFF                                    # the size the planner checks is unchanged, the sha256 is not
    open(archive, "wb").write(bytes(data))
    job = f"v12b{os.getpid()}"
    r = TR.start_job(root, models, env, "clean", job, ["--watchdog-s", "30"], label="v12b")
    out, err = r.communicate(timeout=120)
    jd = TR.job_dir_of(root, job, "v12b")
    assert r.returncode == L.ENV_STAGE_EXIT == 8, out + err
    assert "RP_ENV_STAGE_FAILED rc=3" in err and "stage_env.log" in err
    assert "RP_ENV_STAGE_REFUSED: the archive's sha256 is" in out                        # the log is on the job's output
    for name in ("trainer.pid", "preflight.json", "stage_env.json", "gpu_trace.csv", "watchdog.log", "timing.json", "pgid.txt"):
        assert not os.path.exists(os.path.join(jd, name)), name
    assert "-- preflight (45 s budget)" not in out and "-- trainer start" not in out
    assert os.path.exists(os.path.join(jd, "stage_env.log")) and os.path.exists(os.path.join(jd, "launch_plan.json"))
    assert not os.path.exists(scratch_of(job))
    # the staged interpreter fails its check: the same exit code, the script's code in the message
    TR.restage_fake_env(root, tmp_path, "")
    shim = TR.fake_env_shim(tmp_path).replace("""echo '{"ok": true, "fake": true}'; exit 0 ;; esac""",
                                              """echo '{"ok": false}'; exit 1 ;; esac""", 1)
    assert shim != TR.fake_env_shim(tmp_path)
    TR.make_fake_env(root, shim)
    open(os.path.join(root, "rl", L.SUMS_NAME), "w").write(TR.fake_listing(root))
    job = f"v12c{os.getpid()}"
    r = TR.start_job(root, models, env, "clean", job, ["--watchdog-s", "30"], label="v12c")
    out, err = r.communicate(timeout=120)
    jd = TR.job_dir_of(root, job, "v12c")
    assert r.returncode == 8 and "RP_ENV_STAGE_FAILED rc=6" in err, out + err
    assert not os.path.exists(os.path.join(jd, "trainer.pid")) and not os.path.exists(os.path.join(jd, "preflight.json"))
    assert not os.path.exists(scratch_of(job))
    # staging passed, the preflight fails: exit 6, and its stage lines (preflight.err) are on the job's output
    TR.restage_fake_env(root, tmp_path, 'case "$*" in *rp_preflight.py*) echo "rp_preflight +  0.1s rank 1: stand-in stage line" >&2; exit 1 ;; esac')
    job = f"v12p{os.getpid()}"
    r = TR.start_job(root, models, env, "clean", job, ["--watchdog-s", "30"], label="v12p")
    out, err = r.communicate(timeout=120)
    jd = TR.job_dir_of(root, job, "v12p")
    assert r.returncode == 6 and "RP_PREFLIGHT_FAILED rc=1" in err and "RP_ENV_STAGE_FAILED" not in err, out + err
    assert "-- preflight.err (last 60 lines):" in out and "rank 1: stand-in stage line" in out
    assert os.path.exists(os.path.join(jd, "stage_env.json")) and not os.path.exists(os.path.join(jd, "trainer.pid"))
    assert not os.path.exists(scratch_of(job))
    # a staging script that ends like a timeout (rc 124) is reported with its code
    with open(os.path.join(root, "rl", "rp_stage_env.sh"), "w") as f:
        f.write("#!/bin/bash\necho 'stand-in: the budget ran out'\nexit 124\n")
    open(os.path.join(root, "rl", L.SUMS_NAME), "w").write(TR.fake_listing(root, (L.ENV_LOCK_NAME, L.ENV_SCRIPT)))
    job = f"v12d{os.getpid()}"
    r = TR.start_job(root, models, env, "clean", job, ["--watchdog-s", "30"], label="v12d")
    out, err = r.communicate(timeout=120)
    assert r.returncode == 8 and "RP_ENV_STAGE_FAILED rc=124 (124 = the 1200 s budget ran out)" in err, out + err
    assert not os.path.exists(os.path.join(TR.job_dir_of(root, job, "v12d"), "trainer.pid"))


def test_launcher_sigterm_while_staging_ends_with_143_and_removes_the_scratch(tmp_path):
    root, models, env, util = TR.fake_gpu_root(tmp_path)
    started, args = tmp_path / "stage_started", tmp_path / "stage_args"
    # a staging that takes long: it creates its destination, says so, and waits
    with open(os.path.join(root, "rl", "rp_stage_env.sh"), "w") as f:
        f.write(f'#!/bin/bash\necho "$*" > {args}\nwhile [ $# -gt 0 ]; do [ "$1" = --dest ] && DEST=$2; shift; done\n'
                f'mkdir -p "$DEST/half"\necho "$$" > {started}\necho "stand-in staging started"\nexec sleep 120\n')
    open(os.path.join(root, "rl", L.SUMS_NAME), "w").write(TR.fake_listing(root, (L.ENV_LOCK_NAME, L.ENV_SCRIPT)))
    job = f"v12t{os.getpid()}"
    r = TR.start_job(root, models, env, "clean", job, ["--watchdog-s", "30"], label="v12t")
    t0 = time.time()
    while time.time() - t0 < 60 and not os.path.exists(started):
        time.sleep(0.05)
    assert os.path.exists(started) and r.poll() is None, r.communicate()
    assert os.path.isdir(f"{scratch_of(job)}/env/half")                                  # the job is staging
    stage_pid = int(open(started).read())
    t1 = time.time()
    r.terminate()
    out, err = r.communicate(timeout=60)
    jd = TR.job_dir_of(root, job, "v12t")
    assert r.returncode == 143, out + err
    assert time.time() - t1 < 30                                                         # at once, not after the staging budget
    assert "SIGTERM received" in out and "-- SIGTERM during environment staging" in out and "stand-in staging started" in out
    assert "RP_ENV_STAGE_FAILED" not in err                                              # a signal is not a staging failure (exit 8)
    assert TR.wait_gone(stage_pid) and not os.path.exists(scratch_of(job))
    for name in ("trainer.pid", "preflight.json", "stage_env.json"):
        assert not os.path.exists(os.path.join(jd, name)), name
    assert "-- preflight (45 s budget)" not in out and "-- trainer start" not in out
    # what the launcher asked the script for
    a = open(args).read().split()
    assert a == ["--lock", f"{root}/rl/rp_env.lock", "--root", root, "--dest", f"{scratch_of(job)}/env", "--reserve-gb", "8",
                 "--report", f"{jd}/stage_env.json"]
    src = open(os.path.join(RL, "launch_rl.sh")).read()
    assert 'timeout -k 15 "$RP_ENV_STAGE_TIMEOUT_S" bash "$RP_ENV_SCRIPT" --lock "$RP_ENV_LOCK" --root "$RP" --dest "$RP_ENV_DEST"' in src
    assert src.index('timeout -k 15 "$RP_ENV_STAGE_TIMEOUT_S"') < src.index('"${RP_PREFLIGHT[@]}" >') and "PY=$RP_ENV_PY" in src
    assert src.index('cd "$RP_CWD"') < src.index('timeout -k 15 "$RP_ENV_STAGE_TIMEOUT_S"')


def test_fake_timeout_stand_in_takes_the_options_the_scripts_use(tmp_path):
    """The stand-in for `timeout` of these suites: options before the duration are skipped, the command runs."""
    for text, name in ((TR.FAKE_TIMEOUT, "t1"), (TP._FAKE_TIMEOUT, "t2")):
        path = str(tmp_path / name)
        open(path, "w").write(text)
        os.chmod(path, 0o755)
        for opts in (["45"], ["-k", "15", "1200"], ["--kill-after=15", "1200"], ["-s", "TERM", "-k", "15", "1200.0"]):
            r = subprocess.run([path] + opts + ["bash", "-c", 'echo "ran $*"; exit 7', "x", "-k", "a b"],
                               stdout=subprocess.PIPE, universal_newlines=True)
            assert r.returncode == 7 and r.stdout == "ran -k a b\n", opts


# ------------------------------------------------------------------------------------------------
# 5. cluster/sbatch/rp_g0_readout.sbatch: section 3b
# ------------------------------------------------------------------------------------------------
def reg_wrapper(t):
    """TP._reg_wrapper with the two files its fake tools read and a job id of this process."""
    env, bind, root, wr = TP._reg_wrapper(t.d)
    for name, text in (("smi.out", "NVIDIA H200\nNVIDIA H200\n"), ("squeue.out", "")):
        open(os.path.join(bind, name), "w").write(text)
    env["SLURM_JOB_ID"] = "8%07d" % (os.getpid() % 10 ** 7)
    return env, bind, root, wr


def calls_of(env):
    log = env["RP_FAKE_LOG"]
    return open(log).read().splitlines() if os.path.exists(log) else []


def test_readout_wrapper_registered_job_stages_and_runs_the_staged_interpreter():
    with TP.Tmp() as t:
        env, bind, root, wr = reg_wrapper(t)
        dest = "/tmp/rp_readout_job%s_env" % env["SLURM_JOB_ID"]
        staged = dest + "/venv/bin/python"
        rc, out = TP._run_wrapper(env)
        assert rc == 0, out
        assert "== PHASE stage_env(/tmp) start" in out and "== PHASE stage_env(/tmp) end rc=0 termed=0" in out
        assert "RP_ENV_STAGED " in out and "environment staged: programs run " + staged in out
        rec = json.loads([l for l in out.splitlines() if l.startswith("RP_ENV_STAGED ")][0].split(" ", 1)[1])
        assert rec["dest"] == dest and rec["archive"] == os.path.join(root, "env", "rp_env_test.tar") and rec["sha256_ok"] is True
        # the program and the plan check are started with the staged interpreter, flag for flag as before
        cmd = [l for l in out.splitlines() if l.startswith("command: ")][0]
        assert cmd.startswith("command: %s -I src/rp_readout.py --model /m " % staged) and ".venv/bin/python" not in cmd
        calls = calls_of(env)
        assert len(calls) == 2 and "--plan-only" in calls[1] and "--job-id job" + env["SLURM_JOB_ID"] in calls[0]
        assert not any("find_spec" in c for c in calls)                    # the staging check is not a program call
        assert out.index("stream pre-check:") < out.index("PHASE stage_env") < out.index("== PHASE main start")
        # staged under a node cache base of this job: removed by the wrapper's exit handler
        assert "node cache removed by the wrapper: " + dest in out and not os.path.exists(dest)
        # ---- the listing names the staging script and the lock: a changed lock is a code mismatch (exit 3)
        listed = [x.split("  ", 1)[1] for x in open(os.path.join(root, "cluster", "sbatch", "rp_g0_SHA256SUMS")).read().splitlines()]
        assert {"rl/rp_stage_env.sh", "rl/rp_env.lock"} <= set(listed)
        os.remove(env["RP_FAKE_LOG"])
        lock = os.path.join(root, "rl", "rp_env.lock")
        keep = open(lock).read()
        open(lock, "a").write("# edited after the listing was written\n")
        rc, out = TP._run_wrapper(env)
        assert rc == 3 and "code sha256 mismatch" in out and "PHASE stage_env" not in out and calls_of(env) == []
        open(lock, "w").write(keep)
        # ---- staging failure: exit 8, no program is started, nothing is left on the node
        archive = os.path.join(root, "env", "rp_env_test.tar")
        data = bytearray(open(archive, "rb").read())
        data[600] ^= 0xFF
        open(archive, "wb").write(bytes(data))
        rc, out = TP._run_wrapper(env)
        assert rc == 8, out
        assert "== PHASE stage_env(/tmp) end rc=3" in out and "environment staging failed (rc=3;" in out
        assert "PHASE stage_env(/dev/shm)" not in out                      # only "no room" (4) goes on to the next base
        assert calls_of(env) == [] and "== PHASE main" not in out and "command: " not in out
        assert "wrapper: exit rc=8" in out and not os.path.exists(dest)
        src = open(os.path.join(LROOT, "cluster", "sbatch", "rp_g0_readout.sbatch")).read()
        assert 'ENV_DEST="$base/rp_readout_${JOB}_env"' in src and "RP_ENV_STAGE_TIMEOUT_S=%d" % L.ENV_STAGE_TIMEOUT_S in src
        assert 'timeout -k 15 "$RP_ENV_STAGE_TIMEOUT_S" bash rl/rp_stage_env.sh' in src and "8 the Python environment could not be staged" in src
        assert "RP_ENV_RESERVE_GB=%d " % L.NODE_CACHE_MIN_GB in src and '--dest "$ENV_DEST" --reserve-gb "$RP_ENV_RESERVE_GB"' in src


def test_readout_wrapper_takes_the_next_cache_base_when_one_has_no_room():
    """rc 4 of the staging script (the destination exists, or no room) is the only code that tries the next base.
    An engineering run without the RP_PY hook stages like a registered one, into RP_CACHE_BASES."""
    with TP.Tmp() as t:
        env, bind, root, wr = reg_wrapper(t)
        a, b = os.path.join(t.d, "cache_a"), os.path.join(t.d, "cache_b")
        os.makedirs(a)
        os.makedirs(b)
        job = "job" + env["SLURM_JOB_ID"]
        taken = os.path.join(a, "rp_readout_%s_env" % job)
        os.makedirs(taken)                                                 # the first base cannot take the environment
        eng = dict(env, RP_ENGINEERING="1", SLURM_JOB_NAME=None, RP_JOB_NAME="rp_eng_v12_stage",
                   RP_OUT_ROOT=os.path.join(t.d, "eng", "x"), RP_CACHE_BASES=a + " " + b)
        rc, out = TP._run_wrapper(eng)
        assert rc == 0, out
        staged = os.path.join(b, "rp_readout_%s_env" % job, "venv", "bin", "python")
        assert "== PHASE stage_env(%s) end rc=4" % a in out and "== PHASE stage_env(%s) end rc=0" % b in out
        assert "environment staged: programs run " + staged in out and "environment staging skipped" not in out
        assert "command: %s -I src/rp_readout.py" % staged in out and "--engineering" in calls_of(eng)[0]
        assert not os.path.exists(os.path.dirname(os.path.dirname(os.path.dirname(staged))))         # removed at the end
        # no base with room at all: exit 8 before any program
        os.remove(eng["RP_FAKE_LOG"])
        os.makedirs(taken, exist_ok=True)
        os.makedirs(os.path.join(b, "rp_readout_%s_env" % job))
        rc, out = TP._run_wrapper(eng)
        assert rc == 8 and "environment staging found no node cache base with room among: %s %s" % (a, b) in out, out
        assert calls_of(eng) == [] and "== PHASE main" not in out


def test_readout_wrapper_sigterm_while_staging_ends_with_143_before_any_program():
    with TP.Tmp() as t:
        env, bind, root, wr = reg_wrapper(t)
        started = os.path.join(t.d, "stage_started")
        with open(os.path.join(root, "rl", "rp_stage_env.sh"), "w") as f:          # a staging that takes long
            f.write('#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = --dest ] && DEST=$2; shift; done\n'
                    'mkdir -p "$DEST/half"\necho started > %s\nexec sleep 120\n' % started)
        listing = os.path.join(root, "cluster", "sbatch", "rp_g0_SHA256SUMS")
        TP._relist(root, listing, ("rl/rp_stage_env.sh",))
        env["RP_CODE_SUMS_SHA256"] = TP.R.sha256_file(listing)
        dest = "/tmp/rp_readout_job%s_env" % env["SLURM_JOB_ID"]
        t0 = time.time()
        rc, out = TP._run_wrapper(env, term_when=started)
        assert rc == 143, out
        assert time.time() - t0 < 60 and "SIGTERM received; forwarding to child" in out
        assert "== PHASE stage_env(/tmp) end rc=" in out and "termed=1" in out
        assert "environment staged" not in out and "environment staging failed" not in out          # a signal, not exit 8
        assert calls_of(env) == [] and "== PHASE main" not in out
        assert "node cache removed by the wrapper: " + dest in out and not os.path.exists(dest)     # the half-staged tree


def test_readout_wrapper_skips_staging_only_for_an_engineering_run_with_the_interpreter_hook():
    with TP.Tmp() as t:
        root, wr, listing, py = TP._wrapper_tree(t.d)                       # no rl/, no archive, no `timeout`
        env = TP._wrapper_env(t.d, root, listing, py, __wrapper=wr)
        rc, out = TP._run_wrapper(env)
        assert rc == 0, out
        assert "environment staging skipped: engineering run with the RP_PY test hook (%s)" % py in out
        assert "PHASE stage_env" not in out and "environment staged" not in out
        assert "command: %s -I src/rp_readout.py" % py in out and len(calls_of(env)) == 2
        # the hook is engineering-only: a registered run with it is refused before anything runs
        os.remove(env["RP_FAKE_LOG"])
        rc, out = TP._run_wrapper(dict(env, RP_ENGINEERING=None, SLURM_JOB_ID="99999018", SLURM_JOB_NAME="rp_g0_readout__smoke"))
        assert rc == 2 and "engineering-only" in out and calls_of(env) == []
        # an engineering run WITHOUT the hook stages (here: there is nothing to stage from -> exit 8, no program)
        cache = os.path.join(t.d, "cache")
        os.makedirs(os.path.join(root, ".venv", "bin"))
        shutil.copy(py, os.path.join(root, ".venv", "bin", "python"))
        bind = os.path.join(t.d, "tbin")
        os.makedirs(bind)
        open(os.path.join(bind, "timeout"), "w").write(TP._FAKE_TIMEOUT)
        os.chmod(os.path.join(bind, "timeout"), 0o755)
        rc, out = TP._run_wrapper(dict(env, RP_PY=None, PATH=bind + os.pathsep + os.environ.get("PATH", "")))
        assert rc == 8 and "== PHASE stage_env(%s) start" % cache in out and "environment staging failed (rc=" in out, out
        assert "environment staging skipped" not in out and calls_of(env) == []


# ------------------------------------------------------------------------------------------------
# 5b. rl/rp_preflight.py (W2): stage lines, one join deadline, the ranks that did not report
# ------------------------------------------------------------------------------------------------
def test_preflight_writes_its_first_stage_line_before_it_imports_torch():
    pre = os.path.join(RL, "rp_preflight.py")
    r = subprocess.run([sys.executable, "-I", pre, "--gpus", "2", "--backend", "gloo"], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
    first = r.stderr.splitlines()[0]
    assert first.startswith("rp_preflight +") and "start pid=" in first and "gpus=2 backend=gloo budget=38s join=3s" in first
    if TR.HAVE_TORCH:
        assert r.returncode == 0, r.stdout + r.stderr
        res = json.loads(r.stdout.strip().splitlines()[-1])
        assert res["ok"] and res["missing_ranks"] == [] and len(res["results"]) == 2
        assert "import torch" in r.stderr and "rank 0: " in r.stderr and "rank 1: " in r.stderr and "2 worker(s) spawned" in r.stderr
    else:
        # no torch here: the stage line is on stderr before the import fails (a job that hangs in the import shows it)
        assert r.returncode != 0 and "torch" in r.stderr and r.stderr.index(first) < r.stderr.index("Traceback")
    h = subprocess.run([sys.executable, "-I", pre, "--help"], stdout=subprocess.PIPE, universal_newlines=True).stdout
    assert "--join-s" in h and "--budget" in h
    src = open(pre).read()
    assert 'ap.add_argument("--budget", type=float, default=38.0' in src and 'ap.add_argument("--join-s", type=float, default=3.0' in src
    assert '"missing_ranks"' in src and "not waiting for the others" in src
    # budget + join deadline stay below the launcher's `timeout 45`
    assert 38.0 + 3.0 < float(L.plan_launch(B1E21, job_id="1", check_fs=False, job_name="")["preflight"][1])


# ------------------------------------------------------------------------------------------------
# 6. cluster/rp_g0_submit.py: the v1.2 gate (W3)
# ------------------------------------------------------------------------------------------------
PINNED = ("rl/SHA256SUMS.rl", "cluster/sbatch/rp_g0_SHA256SUMS", "s0/data/checkpoint_sha256.txt")
V11_FILES = PINNED + ("prereg/x", "rl/a.py", "rl/b.sh")


class Tree:
    """A stand-in project tree with a v1.1 listing of V11_FILES and both posting records."""

    def __init__(self, tmp_path, name="L"):
        self.root = tmp_path / name
        for rel in V11_FILES:
            os.makedirs(self.root / os.path.dirname(rel), exist_ok=True)
            (self.root / rel).write_text("v1.1 content of " + rel)
        self.s11 = self.root / S.V11["sums"]
        self.s12 = self.root / S.V12["sums"]
        self.r11 = self.root / S.V11["publish_result"]
        self.r12 = self.root / S.V12["publish_result"]
        self.s11.write_text("".join(f"{self.sha(rel)}  {rel}\n" for rel in V11_FILES))
        self.calls = []

    def sha(self, rel):
        return L.sha256_file(str(self.root / rel))

    def freeze_ok(self, cmd):
        self.calls.append(cmd)
        return 0

    def list12(self, rels, wrong=()):
        self.s12.write_text("".join(f"{'0' * 64 if rel in wrong else self.sha(rel)}  {rel}\n" for rel in rels))

    def post(self, v11=True, v12=True, **over):
        if v11:
            self.r11.write_text(json.dumps({"tag": "prereg-v1.1", "release_created_at": "2026-12-01T00:00:00Z",
                                            "freeze_sums_v11_sha256": L.sha256_file(str(self.s11))}))
        if v12:
            self.r12.write_text(json.dumps(dict({"tag": "prereg-v1.2", "release_created_at": "2026-12-02T00:00:00Z",
                                                 "freeze_sums_v12_sha256": L.sha256_file(str(self.s12))}, **over)))

    def gate(self, freeze=None):
        return S.prereg_v12_gate(str(self.root), freeze or self.freeze_ok)


def test_v12_constants():
    assert S.V11_PINNED == PINNED
    assert S.V12 == {"sums": "prereg/FREEZE_SHA256SUMS_v1.2", "manifest": "prereg/freeze_manifest_v1.2.txt",
                     "filled": "prereg/PREREG_v1.2.md", "template": "", "publish_result": "prereg/publish_result_v1.2.json",
                     "tag": "prereg-v1.2"}
    assert S.V11["sums"] == "prereg/FREEZE_SHA256SUMS_v1.1" and S.V11["publish_result"] == "prereg/publish_result_v1.1.json"


def test_v12_gate_needs_both_listings(tmp_path):
    t = Tree(tmp_path)
    ok, why = t.gate()
    assert not ok and why == "prereg/FREEZE_SHA256SUMS_v1.2 does not exist: PREREG v1.2 is not frozen" and not t.calls
    t.list12(["prereg/x"])
    os.remove(t.s11)
    ok, why = t.gate()
    assert not ok and "prereg/FREEZE_SHA256SUMS_v1.1 does not exist" in why and "continues a v1.1 that is not there" in why
    assert not t.calls


def test_v12_gate_chain_a_changed_v11_file_must_be_listed_again(tmp_path):
    t = Tree(tmp_path)
    (t.root / "prereg" / "y_new").write_text("new in v1.2")
    t.list12(["prereg/y_new"])
    t.post()
    assert t.gate()[0] and len(t.calls) == 1                               # nothing of v1.1 changed: the chain holds
    # ---- a v1.1 file changed, v1.2 does not name it: refused, freeze.py is not even asked
    old = t.sha("rl/a.py")
    (t.root / "rl" / "a.py").write_text("changed for v1.2")
    ok, why = t.gate()
    assert not ok and len(t.calls) == 1
    assert why == f"rl/a.py: v1.1 {old[:16]}..., on the Mac now {t.sha('rl/a.py')[:16]}..., not listed in v1.2"
    # ---- named in v1.2, but at another sha256 than the file has now: refused
    t.list12(["prereg/y_new", "rl/a.py"], wrong=("rl/a.py",))
    ok, why = t.gate()
    assert not ok and "rl/a.py: v1.1 " in why and "v1.2 lists 0000000000000000..." in why and len(t.calls) == 1
    # ---- named in v1.2 at its current sha256: the chain holds, the gate goes on to freeze.py and the records
    t.list12(["prereg/y_new", "rl/a.py"])
    t.post()
    ok, why = t.gate()
    assert ok and len(t.calls) == 2, why
    assert L.sha256_file(str(t.s12)) in why and "(1 v1.1 files listed again in v1.2, every other v1.1 file unchanged)" in why
    assert "posted: release prereg-v1.1 created 2026-12-01T00:00:00Z; release prereg-v1.2 created 2026-12-02T00:00:00Z" in why
    # ---- changed once more after the v1.2 freeze: neither listing has it
    (t.root / "rl" / "a.py").write_text("changed after v1.2")
    ok, why = t.gate()
    assert not ok and "rl/a.py" in why and "v1.2 lists" in why and len(t.calls) == 2
    (t.root / "rl" / "a.py").write_text("changed for v1.2")
    assert t.gate()[0]
    # ---- a v1.1 file that is gone
    os.remove(t.root / "rl" / "b.sh")
    ok, why = t.gate()
    assert not ok and "rl/b.sh: v1.1 " in why and "on the Mac now missing..., not listed in v1.2" in why
    # ---- several at once: all are named (up to eight, then a count)
    for rel in V11_FILES:
        if (t.root / rel).exists():
            (t.root / rel).write_text("all changed " + rel)
    ok, why = t.gate()
    assert not ok and all(rel + ": " in why for rel in V11_FILES)
    assert len(why.split("; ")) == 9 and why.endswith("; and 1 more")       # 6 chain + 3 pinned = 9 findings


def test_v12_gate_pinned_files_follow_the_latest_listing_that_names_them(tmp_path):
    t = Tree(tmp_path)
    # the lock of v1.2 changes rl/SHA256SUMS.rl: it is listed again and pinned at the v1.2 value
    (t.root / "rl" / "SHA256SUMS.rl").write_text("the v1.2 listing of rl/")
    t.list12(["rl/SHA256SUMS.rl"])
    t.post()
    ok, why = t.gate()
    assert ok and "pins " + ", ".join(PINNED) + " at their current sha256" in why, why
    # v1.2 names a pinned file that still has its v1.1 content, at another value: the chain rule passes it
    # (unchanged since v1.1), the pin does not (the latest listing that names it decides)
    t.list12(["rl/SHA256SUMS.rl", "s0/data/checkpoint_sha256.txt"], wrong=("s0/data/checkpoint_sha256.txt",))
    t.post()
    n = len(t.calls)
    ok, why = t.gate()
    assert not ok and len(t.calls) == n
    assert why == f"s0/data/checkpoint_sha256.txt: frozen 0000000000000000..., on the Mac now {t.sha('s0/data/checkpoint_sha256.txt')[:16]}..."
    # a pinned file that neither listing names
    t.list12(["rl/SHA256SUMS.rl"])
    t.s11.write_text("".join(l for l in t.s11.read_text().splitlines(True) if not l.endswith("  cluster/sbatch/rp_g0_SHA256SUMS\n")))
    ok, why = t.gate()
    assert not ok and why == "cluster/sbatch/rp_g0_SHA256SUMS is in neither listing"
    # named only by v1.2 is enough
    t.list12(["rl/SHA256SUMS.rl", "cluster/sbatch/rp_g0_SHA256SUMS"])
    t.post()
    assert t.gate()[0]
    (t.root / "cluster" / "sbatch" / "rp_g0_SHA256SUMS").write_text("changed after the v1.2 freeze")
    ok, why = t.gate()
    assert not ok and "cluster/sbatch/rp_g0_SHA256SUMS: frozen " in why and "on the Mac now" in why


def test_v12_gate_asks_freeze_py_for_the_v12_listing(tmp_path):
    t = Tree(tmp_path)
    (t.root / "rl" / "a.py").write_text("changed for v1.2")
    t.list12(["rl/a.py"])
    t.post()
    for rc in (1, 2, 3):
        ok, why = t.gate(lambda cmd, rc=rc: rc)
        assert not ok and why == f"freeze.py --check on prereg/FREEZE_SHA256SUMS_v1.2 rc={rc}"
    assert t.gate()[0]
    cmd = t.calls[-1]
    assert cmd[:3] == ["/usr/bin/python3", "-I", str(t.root / "prereg" / "freeze.py")] and cmd[-1] == "--check"
    assert cmd[cmd.index("--root") + 1] == str(t.root)
    assert cmd[cmd.index("--sums") + 1] == "prereg/FREEZE_SHA256SUMS_v1.2"
    assert cmd[cmd.index("--manifest") + 1] == "prereg/freeze_manifest_v1.2.txt"
    assert cmd[cmd.index("--filled") + 1] == "prereg/PREREG_v1.2.md" and cmd[cmd.index("--template") + 1] == ""
    assert "prereg/FREEZE_SHA256SUMS_v1.1" not in cmd                       # the v1.1 listing is checked by the chain, not by freeze.py


def test_v12_gate_needs_both_releases_posted(tmp_path):
    t = Tree(tmp_path)
    (t.root / "rl" / "a.py").write_text("changed for v1.2")
    t.list12(["rl/a.py"])
    # ---- neither record
    ok, why = t.gate()
    assert not ok and "prereg/publish_result_v1.1.json does not exist: prereg-v1.1 is frozen but not posted" in why
    assert len(t.calls) == 1                                                # asked after freeze.py passed
    # ---- v1.1 posted, v1.2 not
    t.post(v12=False)
    ok, why = t.gate()
    assert not ok and "prereg/publish_result_v1.2.json does not exist: prereg-v1.2 is frozen but not posted" in why
    # ---- v1.2 posted, v1.1 not
    os.remove(t.r11)
    t.post(v11=False)
    ok, why = t.gate()
    assert not ok and "publish_result_v1.1.json does not exist" in why
    t.post()
    assert t.gate()[0]
    good11, good12 = json.loads(t.r11.read_text()), json.loads(t.r12.read_text())
    # ---- a record that is not the record of its release
    bad11 = (dict(good11, tag="prereg-v1.2"), dict(good11, tag="prereg-v1.0"), dict(good11, release_created_at=""),
             dict(good11, freeze_sums_v11_sha256="0" * 64), dict(good11, freeze_sums_v11_sha256=good12["freeze_sums_v12_sha256"]),
             {k: v for k, v in good11.items() if k != "freeze_sums_v11_sha256"}, ["a", "list"], None)
    for bad in bad11:
        t.r11.write_text(json.dumps(bad))
        ok, why = t.gate()
        assert not ok, bad
        assert why == ("prereg/publish_result_v1.1.json is not the record of release prereg-v1.1 of the current listing (tag, "
                       "release_created_at and freeze_sums_v11_sha256 must match)")
    t.r11.write_text("not json")
    ok, why = t.gate()
    assert not ok and "prereg/publish_result_v1.1.json cannot be read" in why
    t.r11.write_text(json.dumps(good11))
    bad12 = (dict(good12, tag="prereg-v1.1"), dict(good12, release_created_at=None), dict(good12, freeze_sums_v12_sha256="0" * 64),
             dict(good12, freeze_sums_v12_sha256=good11["freeze_sums_v11_sha256"]),
             {"tag": "prereg-v1.2", "release_created_at": "2026-12-02T00:00:00Z", "freeze_sums_v11_sha256": good12["freeze_sums_v12_sha256"]})
    for bad in bad12:
        t.r12.write_text(json.dumps(bad))
        ok, why = t.gate()
        assert not ok, bad
        assert why == ("prereg/publish_result_v1.2.json is not the record of release prereg-v1.2 of the current listing (tag, "
                       "release_created_at and freeze_sums_v12_sha256 must match)")
    t.r12.write_text("{")
    ok, why = t.gate()
    assert not ok and "prereg/publish_result_v1.2.json cannot be read" in why
    t.r12.write_text(json.dumps(good12))
    assert t.gate()[0]
    # ---- the v1.2 listing rewritten after the release was posted: its record no longer names it
    t.s12.write_text(t.s12.read_text() + f"{t.sha('prereg/x')}  prereg/x\n")
    ok, why = t.gate()
    assert not ok and "publish_result_v1.2.json is not the record" in why
    # ---- and the same for v1.1 (its listing must stay as posted)
    t.post()
    assert t.gate()[0]
    t.s11.write_text(t.s11.read_text() + "\n")
    ok, why = t.gate()
    assert not ok and "publish_result_v1.1.json is not the record" in why


def test_prereg_gate_dispatch_and_label(tmp_path):
    t = Tree(tmp_path)
    lroot = str(t.root)
    # v1.2 does not exist: the v1.1 gate and its label
    assert S.prereg_gate_label(lroot) == "(a') PREREG v1.1 frozen"
    t.post(v12=False)
    ok, why = S.prereg_gate(lroot, t.freeze_ok)
    assert ok and why == S.prereg_v11_gate(lroot, t.freeze_ok)[1] and "prereg/FREEZE_SHA256SUMS_v1.1 sha256" in why
    assert t.calls[-1][t.calls[-1].index("--sums") + 1] == "prereg/FREEZE_SHA256SUMS_v1.1"
    # the v1.2 listing exists: the v1.2 gate and its label, also when it refuses
    (t.root / "rl" / "a.py").write_text("changed for v1.2")
    assert not S.prereg_v11_gate(lroot, lambda cmd: 1)[0]                   # what v1.1 alone can no longer pass
    t.list12(["rl/a.py"])
    assert S.prereg_gate_label(lroot) == "(a') PREREG v1.2 frozen"
    ok, why = S.prereg_gate(lroot, t.freeze_ok)
    assert not ok and "publish_result_v1.2.json does not exist" in why
    t.post()
    ok, why = S.prereg_gate(lroot, t.freeze_ok)
    assert ok and why == S.prereg_v12_gate(lroot, t.freeze_ok)[1] and "prereg/FREEZE_SHA256SUMS_v1.2 sha256" in why
    assert t.calls[-1][t.calls[-1].index("--sums") + 1] == "prereg/FREEZE_SHA256SUMS_v1.2"
    # a directory of that name is not a listing
    os.remove(t.s12)
    os.makedirs(t.s12)
    assert S.prereg_gate_label(lroot) == "(a') PREREG v1.1 frozen"
    # the label of the project tree is one of the two, by the same rule
    here = os.path.isfile(os.path.join(LROOT, S.V12["sums"]))
    assert S.prereg_gate_label() == ("(a') PREREG v1.2 frozen" if here else "(a') PREREG v1.1 frozen")


# PREREG v1.2: the submitter runs on the Mac; ops/g0/g0_plan.json is not deployed to the cluster
MAC_ONLY = pytest.mark.skipif(not os.path.exists(TO.PLAN), reason="needs ops/g0/g0_plan.json (the submitter runs on the Mac)")


@MAC_ONLY
def test_emit_asks_the_dispatching_gate_and_labels_the_item(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(S, "prereg_gate", lambda: (seen.append("gate") or False, "the dispatching gate was asked"))
    monkeypatch.setattr(S, "prereg_v11_gate", lambda *a: (_ for _ in ()).throw(AssertionError("v1.1 gate called directly")))
    monkeypatch.setattr(S, "prereg_gate_label", lambda: "(a') PREREG vX frozen")
    rc, rep, out = TO.emit(tmp_path, ["--wave", "0"], v11=None)
    assert rc == 4 and seen == ["gate"] and not rep["submittable"]
    assert rep["problems"] == ["(a') PREREG vX frozen: the dispatching gate was asked"]
    assert [c["item"] for c in rep["checks"]][2] == "(a') PREREG vX frozen" and "# NOT SUBMITTABLE" in open(out).read()
    # an injected check still replaces the gate (the label stays the tree's)
    rc, rep, _ = TO.emit(tmp_path, ["--wave", "0"], v11=(True, "injected"))
    assert rc == 0 and seen == ["gate"] and [c for c in rep["checks"] if c["item"] == "(a') PREREG vX frozen"][0]["detail"] == "injected"


# ------------------------------------------------------------------------------------------------
# 7. cluster/rp_g0_submit.py: resubmission fixes (W4)
# ------------------------------------------------------------------------------------------------
RKEY, RNAME = f"rl__{C_SMALL}__lrx1__s0", f"rp_g0_rl__{C_SMALL}__lrx1__s0"
CAUSE = "the trainer was killed at the start-up deadline before it loaded its weights"
CHANGE = "the environment is staged on node-local disk first"
FID = {f"rl__{B1E21}__lrx1__s0": {"job_id": 700200}}


def retry_args(tmp_path, *extra):
    pj = str(tmp_path / "g0_projection.json")
    json.dump(TO.projection(84.0, 75.0), open(pj, "w"))
    return ["--jobs", RKEY, "--projection", pj, "--retry-of", "700400", "--root-cause", CAUSE, "--change", CHANGE] + list(extra)


def emit_ns(*args):
    """The namespace of `emit` as the tool's own parser builds it (its required arguments filled in)."""
    return TO.argparse_ns(["emit", "--qos", S.STABLE_QOS[0], "--cap-gpu-h", "100", "--spent-gpu-h", "8", "--engine-mode", "bi"]
                          + list(args))


def test_retry_check_on_an_unreadable_sacct_answer_has_every_key():
    good = S.retry_check(f"{RNAME}|FAILED|2026-12-02T03:00:00", 5000, 1000, CAUSE, CHANGE, RNAME)
    assert good["ok"] and good["retry"] == 1 and good["name"] == RNAME + "_retry1"
    for line in ("", None, "\n", "   ", "sacct: error: slurm_persist_conn_open", f"{RNAME}|FAILED", "a|"):
        r = S.retry_check(line, 5000, 1000, CAUSE, CHANGE, RNAME)
        assert set(r) == set(good), line                                    # the same keys as a readable answer
        assert r == {"ok": False, "problems": ["sacct shows no such job (or could not be read)"], "gap_s": None,
                     "retry": None, "name": None, "earlier": None}, line
        json.dumps(r)


@MAC_ONLY
def test_render_and_dry_run_line_take_an_unreadable_retry(tmp_path):
    a = emit_ns("--jobs", RKEY, "--retry-of", "700400", "--root-cause", CAUSE, "--change", CHANGE)
    job = [j for j in S.load_plan(TO.PLAN)["jobs"] if j["key"] == RKEY][0]
    sums = {"rl": "1" * 64, "g0": "2" * 64}
    short = S.retry_check("", 5000, None, CAUSE, CHANGE, job["name"])
    line, missing, name = S.render(job, a, {}, "/logs", sums, short)        # was: KeyError 'name'
    plain = S.render(job, a, {}, "/logs", sums, None)
    assert (line, missing, name) == plain and name == RNAME                 # no retry is applied: the first job's own line
    assert "--retry" not in line and "_retry" not in line
    dry = S.dry_run_line(job, a, name, short)
    assert dry == S.dry_run_line(job, a, name, None) and "--retry" not in dry and dry.endswith("< /dev/null")
    # a readable answer still gives the pair: name _retryN and --retry N --root-cause
    good = S.retry_check(f"{RNAME}_retry1|FAILED|x", 5000, 1000, CAUSE, CHANGE, RNAME)
    line, _, name = S.render(job, a, {}, "/logs", sums, good)
    assert name == RNAME + "_retry2" and f"--job-name={RNAME}_retry2" in line and f"--retry 2 --root-cause '{CAUSE}'" in line
    assert f"--retry 2 --root-cause '{CAUSE}' --dry-run --job-name {RNAME}_retry2" in S.dry_run_line(job, a, name, good)
    # a job that is not an RL job has no dry run, with any retry
    other = [j for j in S.load_plan(TO.PLAN)["jobs"] if j["kind"] != "rl"][0]
    assert S.dry_run_line(other, a, other["name"], short) is None


class SacctDown(TO.FakeCluster):
    """sacct of the job being resubmitted cannot be read (rc != 0)."""

    def __call__(self, cmd):
        if cmd.startswith("sacct -X -n -P -j "):
            self.calls.append(cmd)
            return 1, "sacct: error: the accounting storage does not answer\n"
        return TO.FakeCluster.__call__(self, cmd)


@MAC_ONLY
def test_emit_with_an_unreadable_sacct_is_not_submittable_and_does_not_crash(tmp_path):
    for cluster in (TO.FakeCluster(sacct=""), SacctDown(), SacctDown(sacct=f"{RNAME}|FAILED|2026-12-02T03:00:00"),
                    TO.FakeCluster(sacct=f"{RNAME}|FAILED")):
        rc, rep, out = TO.emit(tmp_path, retry_args(tmp_path), cluster, ids=FID)
        assert rc == 4 and not rep["submittable"], rep
        assert len(rep["problems"]) == 1 and rep["problems"][0].startswith("(d) resubmission rule: ")
        assert "sacct shows no such job (or could not be read)" in rep["problems"][0]
        assert rep["retry"] == {"ok": False, "problems": ["sacct shows no such job (or could not be read)"], "gap_s": None,
                                "retry": None, "name": None, "earlier": None}
        # the line is still written, as a first submission's, under NOT SUBMITTABLE
        l = rep["lines"][0]
        assert l["name"] == RNAME and "--retry" not in l["line"] and "--retry" not in l["dry_run_line"]
        text = open(out).read()
        assert "# NOT SUBMITTABLE: (d) resubmission rule" in text and "# SUBMITTABLE" not in text
        assert json.load(open(out + ".json"))["retry"]["name"] is None
    # with a readable answer the same call is submittable
    rc, rep, out = TO.emit(tmp_path, retry_args(tmp_path), TO.FakeCluster(sacct=f"{RNAME}|FAILED|2026-12-02T03:00:00"), ids=FID)
    assert rc == 0 and rep["submittable"] and rep["lines"][0]["name"] == RNAME + "_retry1", rep["problems"]


@MAC_ONLY
def test_exclude_node_goes_with_a_resubmission(tmp_path):
    ok_cluster = lambda: TO.FakeCluster(sacct=f"{RNAME}|FAILED|2026-12-02T03:00:00")
    rc, rep, out = TO.emit(tmp_path, retry_args(tmp_path, "--exclude-node", "node53"), ok_cluster(), ids=FID)
    assert rc == 0 and rep["submittable"], rep.get("problems", rep)
    line = rep["lines"][0]["line"]
    words = line.split()
    assert words.count("--exclude=node53") == 1 and "--exclude=node53" in open(out).read()
    gres = [i for i, w in enumerate(words) if w.startswith("--gres=")]
    sig = [i for i, w in enumerate(words) if w.startswith("--signal=")]
    assert len(gres) == 1 and len(sig) == 1 and gres[0] + 1 == words.index("--exclude=node53") == sig[0] - 1
    assert f"--job-name={RNAME}_retry1" in line and f"--retry 1 --root-cause '{CAUSE}'" in line
    assert "--exclude" not in rep["lines"][0]["dry_run_line"]               # the CPU dry run is not kept off the node
    # without the option: no --exclude
    rc, rep, _ = TO.emit(tmp_path, retry_args(tmp_path), ok_cluster(), ids=FID)
    assert rc == 0 and "--exclude" not in rep["lines"][0]["line"]
    # names with the characters of a host name
    for node in ("gpu-node-07", "n1.cluster.example", "A_b-3"):
        rc, rep, _ = TO.emit(tmp_path, retry_args(tmp_path, "--exclude-node", node), ok_cluster(), ids=FID)
        assert rc == 0 and f"--exclude={node}" in rep["lines"][0]["line"].split(), node
    # ---- one node name only
    for bad in ("node53,node54", "node 53", ".node", "_node", "node53;id", "node[53-54]", "$(id)", "node53 --qos=x"):
        cl = ok_cluster()
        rc, rep, _ = TO.emit(tmp_path, retry_args(tmp_path, "--exclude-node", bad), cl, ids=FID)
        assert rc == 2 and rep == {"refused": "--exclude-node takes one node name"}, bad
        assert cl.calls == []                                               # refused before the cluster is asked
    # ---- not for a first submission: neither a wave nor a single job
    for first in (["--wave", "0"], ["--jobs", TO.GATE_RL]):
        cl = TO.FakeCluster()
        rc, rep, _ = TO.emit(tmp_path, first + ["--exclude-node", "node53"], cl)
        assert rc == 2 and rep == {"refused": "--exclude-node is for --e9-redraw or a resubmission (--retry-of)"}, first
        assert cl.calls == []
    # ---- an unreadable sacct answer with the option: not submittable, and no half-applied resubmission
    rc, rep, _ = TO.emit(tmp_path, retry_args(tmp_path, "--exclude-node", "node53"), SacctDown(), ids=FID)
    assert rc == 4 and not rep["submittable"] and rep["lines"][0]["name"] == RNAME
    a = emit_ns("--jobs", RKEY, "--retry-of", "700400", "--exclude-node", "node53")
    assert a.exclude_node == "node53" and emit_ns("--wave", "0").exclude_node is None
